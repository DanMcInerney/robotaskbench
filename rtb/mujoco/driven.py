"""What moves by itself: a place's driven fixtures (turntable, shuttle track, pendulum cradle, wave deck), by
torque-limited joint forces and not by actuators, so every robot's action space stays as it is; and loose objects that
drive themselves (`ObjectSpec.motion`), by traction only while upright on a surface.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from ..core.case import Case, ObjectSpec
from ..core.placement import objects_present
from ..core.rng import rng_stream
from ..core.world import WorldMap
from ..places.schema import DRIVEN_KINDS, PropSpec

Target = Callable[[float], tuple[float, float]]  # where a joint should be at a time, and how fast it should go


def _smoothstep(u: float) -> tuple[float, float]:
    """C1-smooth ramp `s(u)` in [0, 1] and derivative `ds/du`."""
    if u <= 0.0:
        return 0.0, 0.0
    if u >= 1.0:
        return 1.0, 0.0
    return u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u)


def _ramp(t: float, ramp_s: float) -> tuple[float, float]:
    per_s = 1.0 / max(ramp_s, 1e-3)
    r, dr = _smoothstep(t * per_s)
    return r, dr * per_s


def _swing(amp: float, w: float, phase: float, ramp_s: float) -> Target:
    def at(t: float) -> tuple[float, float]:
        r, dr = _ramp(t, ramp_s)
        s, c = math.sin(w * t + phase), math.cos(w * t + phase)
        return r * amp * s, amp * (dr * s + r * w * c)

    return at


def _swell(amp: float, waves: list[tuple[float, float, float]], ramp_s: float) -> Target:
    """`waves`: each one's weight, rad/s and phase."""
    def at(t: float) -> tuple[float, float]:
        r, dr = _ramp(t, ramp_s)
        s = ds = 0.0
        for weight, w, phase in waves:
            s += weight * math.sin(w * t + phase)
            ds += weight * w * math.cos(w * t + phase)
        return r * amp * s, amp * (dr * s + r * ds)

    return at


@dataclass
class _Motor:
    """A joint's, which holds it to its target with a force of at most `most`, beside what bears its load."""

    qpos: int
    dof: int
    target: Target
    kp: float
    kd: float
    most: float

    def force(self, data: mujoco.MjData) -> float:
        q, qd = self.target(float(data.time))
        f = (self.kp * (q - float(data.qpos[self.qpos])) + self.kd * (qd - float(data.qvel[self.dof]))
             + float(data.qfrc_bias[self.dof]))
        return float(np.clip(f, -self.most, self.most))


class _Fixture:
    """Reads a driven prop's parameters and draws its chances, in an order that is part of the seed."""

    def __init__(self, model: mujoco.MjModel, prop: PropSpec, rng: np.random.Generator):
        self.model, self.prop, self.rng = model, prop, rng
        self.motors: list[_Motor] = getattr(self, "_" + prop.kind)()

    def get(self, key: str, otherwise: float) -> float:
        return float(self.prop.params.get(key, otherwise))

    def near_1(self, share: float) -> float:
        return float(self.rng.uniform(1.0 - share, 1.0 + share)) if share > 0.0 else 1.0

    def either_way(self) -> float:
        return -1.0 if self.prop.params.get("randomize_dir", True) and float(self.rng.random()) >= 0.5 else 1.0

    def phase(self) -> float:
        return float(self.rng.uniform(0.0, math.tau))

    def motor(self, joint: str, target: Target, kp: float, kd: float, most: float) -> _Motor:
        j = self.model.joint(f"articulated/{self.prop.name}/{joint}")
        return _Motor(int(j.qposadr[0]), int(j.dofadr[0]), target, kp, kd, most)

    def _turntable(self) -> list[_Motor]:
        omega = self.get("omega_rad_s", 0.35) * self.near_1(self.get("speed_jitter_frac", 0.15)) * self.either_way()
        ramp_s = max(self.get("ramp_s", 0.8), 1e-3)
        return [self.motor("spin", lambda t: (0.0, _smoothstep(t / ramp_s)[0] * omega), 0.0, self.get("kv", 0.45),
                           self.get("tau_max", 2.0))]

    def _shuttle_track(self) -> list[_Motor]:
        amp = 0.5 * self.get("travel_m", max(0.16, self.prop.size[0] - 0.18))
        speed = self.get("speed_mps", 0.085) * self.near_1(self.get("speed_jitter_frac", 0.15))
        target = _swing(self.either_way() * amp, speed / max(amp, 1e-3), 0.0, self.get("ramp_s", 0.9))
        return [self.motor("slide", target, self.get("kp", 160.0), self.get("kd", 24.0), self.get("f_max", 28.0))]

    def _pendulum_cradle(self) -> list[_Motor]:
        jitter = self.get("speed_jitter_frac", 0.12)
        speeds = self.near_1(jitter), self.near_1(jitter)
        amps = [self.get("amp_x_rad", 0.34) * self.near_1(0.08), self.get("amp_y_rad", 0.24) * self.near_1(0.08)]
        for i in range(2):
            if self.prop.params.get("randomize_dir", True) and float(self.rng.random()) < 0.5:
                amps[i] = -amps[i]
        hz = self.get("freq_x_hz", 0.26) * speeds[0], self.get("freq_y_hz", 0.17) * speeds[1]
        phases = (self.phase(), self.phase()) if self.prop.params.get("randomize_phase", True) else (0.0, math.pi * 0.5)
        return [self.motor(joint, _swing(amp, math.tau * f, phase, self.get("ramp_s", 1.8)), self.get("kp", 20.0),
                           self.get("kd", 2.8), self.get("tau_max", 6.5))
                for joint, amp, f, phase in zip(("swing_x", "swing_y"), amps, hz, phases)]

    def _wave_deck(self) -> list[_Motor]:
        scale = self.near_1(0.10 if self.get("speed_jitter_frac", 0.10) > 0 else 0.0)
        rot = self.get("rot_kp", 10.0), self.get("rot_kd", 0.65), self.get("rot_tau_max", 5.0)

        def swell(name: str, amp: float, hz: float, weights, faster) -> Target:
            w = math.tau * (self.get(f"{name}_freq_hz", hz) * scale)
            return _swell(amp, [(weight, w * f, self.phase()) for weight, f in zip(weights, faster)],
                          self.get("ramp_s", 1.8))

        return [
            self.motor("heave", swell("heave", self.get("heave_amp_m", 0.044), 0.30, (0.58, 0.28, 0.14), (1, 1.47, 2.13)),
                       self.get("heave_kp", 280.0), self.get("heave_kd", 32.0), self.get("heave_f_max", 55.0)),
            self.motor("pitch", swell("pitch", self.get("pitch_amp_rad", 0.18), 0.23, (0.60, 0.26, 0.14), (1, 1.61, 2.29)),
                       *rot),
            self.motor("roll", swell("roll", self.get("roll_amp_rad", 0.20), 0.19, (0.56, 0.30, 0.14), (1, 1.53, 2.37)),
                       *rot),
        ]


class _Vehicle:
    """A loose object that drives itself: a wander that never repeats, steered away from its bay's edges and bollards."""

    def __init__(self, model: mujoco.MjModel, o: ObjectSpec, body: int, rng: np.random.Generator):
        self.motion, self.body = o.motion, body
        self.dof = int(model.jnt_dofadr[model.body_jntadr[body]])
        self.mass = float(model.body_mass[body])
        jitter = o.motion.speed_jitter_frac
        self.speed = o.motion.speed_mps * (float(rng.uniform(1.0 - jitter, 1.0 + jitter)) if jitter > 0.0 else 1.0)
        self.freqs = float(rng.uniform(0.45, 0.72)), float(rng.uniform(0.95, 1.45))
        self.phases = float(rng.uniform(0.0, math.tau)), float(rng.uniform(0.0, math.tau))
        self.amp = float(rng.uniform(0.55, 0.95))

    def _away(self, px: float, py: float) -> tuple[float, float]:
        """The push away from what is near."""
        x, y = 0.0, 0.0
        if self.motion.bounds is not None:
            x0, y0, x1, y1 = self.motion.bounds
            margin = 0.060
            x += max(0.0, (margin - (px - x0)) / margin)
            x -= max(0.0, (margin - (x1 - px)) / margin)
            y += max(0.0, (margin - (py - y0)) / margin)
            y -= max(0.0, (margin - (y1 - py)) / margin)
        for ax, ay, radius in self.motion.avoid_points:
            dx, dy = px - ax, py - ay
            dist, near = math.hypot(dx, dy), radius + 0.065
            if 1e-4 < dist < near:
                s = (near - dist) / near
                x += (dx / dist) * (1.8 * s)
                y += (dy / dist) * (1.8 * s)
        return x, y

    def _in_its_bay(self, px: float, py: float) -> bool:
        if self.motion.bounds is None:
            return True
        x0, y0, x1, y1 = self.motion.bounds
        pad = 0.025
        return x0 - pad <= px <= x1 + pad and y0 - pad <= py <= y1 + pad

    def wrench(self, data: mujoco.MjData) -> np.ndarray | None:
        """Its tyres' on its body, which stands on something; None where it can't drive."""
        rot, (px, py) = data.xmat[self.body].reshape(3, 3), map(float, data.xpos[self.body][:2])
        if float(rot[2, 2]) < 0.78 or not self._in_its_bay(px, py):
            return None
        t, m, turn = float(data.time), self.mass, self.motion.turn_rate_rad_s
        fwd = np.array([float(rot[0, 0]), float(rot[1, 0])])
        fwd /= float(np.linalg.norm(fwd))
        lat = np.array([-fwd[1], fwd[0]])
        v_des = _smoothstep(t / max(self.motion.ramp_s, 1e-3))[0] * self.speed
        w_cmd = self.amp * (0.65 * math.sin(self.freqs[0] * t + self.phases[0])
                            + 0.35 * math.sin(self.freqs[1] * t + self.phases[1]))
        x, y = self._away(px, py)
        if math.hypot(x, y) > 0.05:
            err = math.atan2(y, x) - math.atan2(fwd[1], fwd[0])
            err = math.atan2(math.sin(err), math.cos(err))
            w_cmd = 2.6 * err
            if abs(err) > 0.9:  # slower in sharp turns, so stacked cargo stays put
                v_des *= 0.45
        w_cmd = float(np.clip(w_cmd, -turn, turn))
        v = np.array([float(data.qvel[self.dof]), float(data.qvel[self.dof + 1])])
        # tyre drive limited by traction, and sideways grip: no vertical or tilting wrench
        f = fwd * (m * 42.0 * (v_des - float(np.dot(v, fwd)))) + lat * (-m * 28.0 * float(np.dot(v, lat)))
        size, most = float(np.linalg.norm(f)), 0.65 * m * 9.81
        if size > most:
            f *= most / size
        most = 0.04 * m * 9.81
        tau = float(np.clip(m * 0.11 * (w_cmd - float(data.qvel[self.dof + 5])), -most, most))
        return np.array([f[0], f[1], 0.0, 0.0, 0.0, tau])


class DrivenDynamics:
    def __init__(self, model: mujoco.MjModel, case: Case, world: WorldMap, seed: int, object_bodies: dict[str, int]):
        rng = rng_stream(seed, "driven")
        props = [p for p in world.extra["place"].get("props") or () if p.get("kind") in DRIVEN_KINDS]
        self.motors = [motor for p in props for motor in _Fixture(model, PropSpec.model_validate(p), rng).motors]
        self.vehicles = [_Vehicle(model, o, object_bodies[o.name], rng) for o in objects_present(case, seed) if o.motion]
        self._applied: list[tuple[np.ndarray, int, float | np.ndarray]] = []  # to `data`'s array, at its index

    @property
    def active(self) -> bool:
        return bool(self.motors or self.vehicles)

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData, contacts) -> None:
        self._applied = [(data.qfrc_applied, motor.dof, motor.force(data)) for motor in self.motors]
        if self.vehicles and data.ncon:
            geoms = data.contact.geom[:data.ncon]
            body, still = model.geom_bodyid[geoms], contacts.geom_entity[geoms] < 0
            for car in self.vehicles:
                stands = (((body[:, 0] == car.body) & still[:, 1]) | ((body[:, 1] == car.body) & still[:, 0])).any()
                if stands and (wrench := car.wrench(data)) is not None:
                    self._applied.append((data.xfrc_applied, car.body, wrench))
        for forces, i, force in self._applied:
            forces[i] += force

    def after_step(self) -> None:
        for forces, i, force in self._applied:
            forces[i] -= force
        self._applied = []
