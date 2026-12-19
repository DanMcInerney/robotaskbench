"""Driven articulated fixture servos & self-propelled ground-contact objects (`rtb/mujoco/driven.py`).

Drives moving manipulation fixtures (`turntable`, `shuttle_track`, `pendulum_cradle`, `wave_deck`) via
compliant, torque-limited generalized joint forces (`data.qfrc_applied`) without adding actuators to
`model.nu` (keeping every robot's action space and backlash indexing untouched).

Drives self-propelled loose objects (`ObjectSpec.motion`, e.g. autonomous tabletop micro-AGVs) via
horizontal traction force + yaw steering torque applied strictly while upright and grounded on a
supporting surface (`contacts.object_static[name]`): lifting the object cleanly cuts propulsion to zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ..core.case import Case, ObjectMotion
from ..core.placement import objects_present
from ..core.rng import rng_stream
from ..core.world import WorldMap
from ..places.schema import DRIVEN_ARTICULATED_KINDS


def _smoothstep(u: float) -> tuple[float, float]:
    """C1-smooth ramp `s(u)` in [0, 1] and derivative `ds/du` for `u = t / ramp_s`."""
    if u <= 0.0:
        return 0.0, 0.0
    if u >= 1.0:
        return 1.0, 0.0
    return u * u * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u)


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class _TurntableDrive:
    dof: int
    omega_rad_s: float
    ramp_s: float
    kv: float
    tau_max: float


@dataclass
class _ShuttleDrive:
    qadr: int
    dof: int
    amp_m: float
    omega_rad_s: float
    direction: float
    ramp_s: float
    kp: float
    kd: float
    f_max: float


@dataclass
class _PendulumDrive:
    qadr_x: int
    dof_x: int
    qadr_y: int
    dof_y: int
    amp_x: float
    omega_x: float
    phase_x: float
    amp_y: float
    omega_y: float
    phase_y: float
    ramp_s: float
    kp: float
    kd: float
    tau_max: float


@dataclass
class _WaveAxis:
    qadr: int
    dof: int
    amp: float
    freqs: tuple[float, float, float]
    weights: tuple[float, float, float]
    phases: tuple[float, float, float]
    kp: float
    kd: float
    f_max: float


@dataclass
class _WaveDeckDrive:
    axes: tuple[_WaveAxis, ...]
    ramp_s: float


@dataclass
class _SelfPropelled:
    name: str
    body_id: int
    dof_adr: int
    mass: float
    motion: ObjectMotion
    speed_mps: float
    wander_freqs: tuple[float, float]
    wander_phases: tuple[float, float]
    wander_amp: float


class DrivenDynamics:
    """Deterministic per-step physics driver for motorized Place fixtures and self-propelled objects."""

    def __init__(
        self,
        model: mujoco.MjModel,
        case: Case,
        world: WorldMap,
        seed: int,
        object_bodies: dict[str, int],
    ):
        rng = rng_stream(seed, "driven")
        self._turntables: list[_TurntableDrive] = []
        self._shuttles: list[_ShuttleDrive] = []
        self._pendulums: list[_PendulumDrive] = []
        self._wave_decks: list[_WaveDeckDrive] = []
        self._propelled: list[_SelfPropelled] = []
        self._applied_dofs: list[tuple[int, float]] = []
        self._applied_xfrc: list[tuple[int, np.ndarray]] = []

        place = world.extra.get("place")
        props = place.get("props") if isinstance(place, dict) else None
        if isinstance(props, list):
            for prop in props:
                if not isinstance(prop, dict):
                    continue
                kind = prop.get("kind")
                if kind not in DRIVEN_ARTICULATED_KINDS:
                    continue
                name = str(prop.get("name", ""))
                params = prop.get("params") or {}
                size = prop.get("size") or (0.3, 0.3, 0.03)
                if kind == "turntable":
                    self._add_turntable(model, name, params, rng)
                elif kind == "shuttle_track":
                    self._add_shuttle(model, name, params, size, rng)
                elif kind == "pendulum_cradle":
                    self._add_pendulum(model, name, params, rng)
                elif kind == "wave_deck":
                    self._add_wave_deck(model, name, params, rng)

        for o in objects_present(case, seed):
            if o.motion is None or o.name not in object_bodies:
                continue
            bid = int(object_bodies[o.name])
            jid = int(model.body_jntadr[bid])
            if jid < 0 or int(model.jnt_type[jid]) != int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            dof_adr = int(model.jnt_dofadr[jid])
            jitter = float(o.motion.speed_jitter_frac)
            scale = float(rng.uniform(1.0 - jitter, 1.0 + jitter)) if jitter > 0.0 else 1.0
            self._propelled.append(
                _SelfPropelled(
                    name=o.name,
                    body_id=bid,
                    dof_adr=dof_adr,
                    mass=float(model.body_mass[bid]),
                    motion=o.motion,
                    speed_mps=float(o.motion.speed_mps) * scale,
                    wander_freqs=(float(rng.uniform(0.45, 0.72)), float(rng.uniform(0.95, 1.45))),
                    wander_phases=(float(rng.uniform(0.0, math.tau)), float(rng.uniform(0.0, math.tau))),
                    wander_amp=float(rng.uniform(0.55, 0.95)),
                )
            )

    @property
    def active(self) -> bool:
        return bool(self._turntables or self._shuttles or self._pendulums or self._wave_decks or self._propelled)

    def _joint_addrs(self, model: mujoco.MjModel, jname: str) -> tuple[int, int] | None:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid < 0:
            return None
        return int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])

    def _add_turntable(self, model: mujoco.MjModel, name: str, params: dict[str, Any], rng) -> None:
        addrs = self._joint_addrs(model, f"articulated/{name}/spin")
        if addrs is None:
            return
        _, dof = addrs
        omega = float(params.get("omega_rad_s", 0.35))
        jitter = float(params.get("speed_jitter_frac", 0.15))
        if jitter > 0.0:
            omega *= float(rng.uniform(1.0 - jitter, 1.0 + jitter))
        if params.get("randomize_dir", True):
            omega *= 1.0 if float(rng.random()) < 0.5 else -1.0
        self._turntables.append(
            _TurntableDrive(
                dof=dof,
                omega_rad_s=omega,
                ramp_s=float(params.get("ramp_s", 0.8)),
                kv=float(params.get("kv", 0.45)),
                tau_max=float(params.get("tau_max", 2.0)),
            )
        )

    def _add_shuttle(self, model: mujoco.MjModel, name: str, params: dict[str, Any], size, rng) -> None:
        addrs = self._joint_addrs(model, f"articulated/{name}/slide")
        if addrs is None:
            return
        qadr, dof = addrs
        travel = float(params.get("travel_m", max(0.16, float(size[0]) - 0.18)))
        amp = 0.5 * travel
        peak_v = float(params.get("speed_mps", 0.085))
        jitter = float(params.get("speed_jitter_frac", 0.15))
        if jitter > 0.0:
            peak_v *= float(rng.uniform(1.0 - jitter, 1.0 + jitter))
        omega = peak_v / max(amp, 1e-3)
        direction = (1.0 if float(rng.random()) < 0.5 else -1.0) if params.get("randomize_dir", True) else 1.0
        self._shuttles.append(
            _ShuttleDrive(
                qadr=qadr,
                dof=dof,
                amp_m=amp,
                omega_rad_s=omega,
                direction=direction,
                ramp_s=float(params.get("ramp_s", 0.9)),
                kp=float(params.get("kp", 160.0)),
                kd=float(params.get("kd", 24.0)),
                f_max=float(params.get("f_max", 28.0)),
            )
        )

    def _add_pendulum(self, model: mujoco.MjModel, name: str, params: dict[str, Any], rng) -> None:
        ax = self._joint_addrs(model, f"articulated/{name}/swing_x")
        ay = self._joint_addrs(model, f"articulated/{name}/swing_y")
        if ax is None or ay is None:
            return
        jitter = float(params.get("speed_jitter_frac", 0.12))
        s_x = float(rng.uniform(1.0 - jitter, 1.0 + jitter)) if jitter > 0.0 else 1.0
        s_y = float(rng.uniform(1.0 - jitter, 1.0 + jitter)) if jitter > 0.0 else 1.0
        amp_x = float(params.get("amp_x_rad", 0.34)) * float(rng.uniform(0.92, 1.08))
        amp_y = float(params.get("amp_y_rad", 0.24)) * float(rng.uniform(0.92, 1.08))
        if params.get("randomize_dir", True) and float(rng.random()) < 0.5:
            amp_x = -amp_x
        if params.get("randomize_dir", True) and float(rng.random()) < 0.5:
            amp_y = -amp_y
        freq_x = float(params.get("freq_x_hz", 0.26)) * s_x
        freq_y = float(params.get("freq_y_hz", 0.17)) * s_y
        phase_x = float(rng.uniform(0.0, math.tau)) if params.get("randomize_phase", True) else 0.0
        phase_y = float(rng.uniform(0.0, math.tau)) if params.get("randomize_phase", True) else math.pi * 0.5
        self._pendulums.append(
            _PendulumDrive(
                qadr_x=ax[0],
                dof_x=ax[1],
                qadr_y=ay[0],
                dof_y=ay[1],
                amp_x=amp_x,
                omega_x=math.tau * freq_x,
                phase_x=phase_x,
                amp_y=amp_y,
                omega_y=math.tau * freq_y,
                phase_y=phase_y,
                ramp_s=float(params.get("ramp_s", 1.8)),
                kp=float(params.get("kp", 20.0)),
                kd=float(params.get("kd", 2.8)),
                tau_max=float(params.get("tau_max", 6.5)),
            )
        )

    def _add_wave_deck(self, model: mujoco.MjModel, name: str, params: dict[str, Any], rng) -> None:
        ah = self._joint_addrs(model, f"articulated/{name}/heave")
        ap = self._joint_addrs(model, f"articulated/{name}/pitch")
        ar = self._joint_addrs(model, f"articulated/{name}/roll")
        if ah is None or ap is None or ar is None:
            return
        scale = float(rng.uniform(0.90, 1.10)) if float(params.get("speed_jitter_frac", 0.10)) > 0 else 1.0
        heave_f = float(params.get("heave_freq_hz", 0.30)) * scale
        pitch_f = float(params.get("pitch_freq_hz", 0.23)) * scale
        roll_f = float(params.get("roll_freq_hz", 0.19)) * scale

        def _phases():
            return (
                float(rng.uniform(0.0, math.tau)),
                float(rng.uniform(0.0, math.tau)),
                float(rng.uniform(0.0, math.tau)),
            )

        axes = (
            _WaveAxis(
                qadr=ah[0],
                dof=ah[1],
                amp=float(params.get("heave_amp_m", 0.044)),
                freqs=(math.tau * heave_f, math.tau * heave_f * 1.47, math.tau * heave_f * 2.13),
                weights=(0.58, 0.28, 0.14),
                phases=_phases(),
                kp=float(params.get("heave_kp", 280.0)),
                kd=float(params.get("heave_kd", 32.0)),
                f_max=float(params.get("heave_f_max", 55.0)),
            ),
            _WaveAxis(
                qadr=ap[0],
                dof=ap[1],
                amp=float(params.get("pitch_amp_rad", 0.18)),
                freqs=(math.tau * pitch_f, math.tau * pitch_f * 1.61, math.tau * pitch_f * 2.29),
                weights=(0.60, 0.26, 0.14),
                phases=_phases(),
                kp=float(params.get("rot_kp", 10.0)),
                kd=float(params.get("rot_kd", 0.65)),
                f_max=float(params.get("rot_tau_max", 5.0)),
            ),
            _WaveAxis(
                qadr=ar[0],
                dof=ar[1],
                amp=float(params.get("roll_amp_rad", 0.20)),
                freqs=(math.tau * roll_f, math.tau * roll_f * 1.53, math.tau * roll_f * 2.37),
                weights=(0.56, 0.30, 0.14),
                phases=_phases(),
                kp=float(params.get("rot_kp", 10.0)),
                kd=float(params.get("rot_kd", 0.65)),
                f_max=float(params.get("rot_tau_max", 5.0)),
            ),
        )
        self._wave_decks.append(_WaveDeckDrive(axes=axes, ramp_s=float(params.get("ramp_s", 1.8))))

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData, contacts) -> None:
        t = float(data.time)
        self._applied_dofs.clear()
        self._applied_xfrc.clear()

        for tt in self._turntables:
            r, _ = _smoothstep(t / max(tt.ramp_s, 1e-3))
            w_des = r * tt.omega_rad_s
            tau = tt.kv * (w_des - float(data.qvel[tt.dof])) + float(data.qfrc_bias[tt.dof])
            tau = float(np.clip(tau, -tt.tau_max, tt.tau_max))
            data.qfrc_applied[tt.dof] += tau
            self._applied_dofs.append((tt.dof, tau))

        for sh in self._shuttles:
            inv_r = 1.0 / max(sh.ramp_s, 1e-3)
            r, dr = _smoothstep(t * inv_r)
            dr_dt = dr * inv_r
            s_val = math.sin(sh.omega_rad_s * t)
            c_val = math.cos(sh.omega_rad_s * t)
            q_des = r * sh.direction * sh.amp_m * s_val
            qd_des = sh.direction * sh.amp_m * (dr_dt * s_val + r * sh.omega_rad_s * c_val)
            f = (
                sh.kp * (q_des - float(data.qpos[sh.qadr]))
                + sh.kd * (qd_des - float(data.qvel[sh.dof]))
                + float(data.qfrc_bias[sh.dof])
            )
            f = float(np.clip(f, -sh.f_max, sh.f_max))
            data.qfrc_applied[sh.dof] += f
            self._applied_dofs.append((sh.dof, f))

        for pd in self._pendulums:
            inv_r = 1.0 / max(pd.ramp_s, 1e-3)
            r, dr = _smoothstep(t * inv_r)
            dr_dt = dr * inv_r
            for qadr, dof, amp, w, ph in (
                (pd.qadr_x, pd.dof_x, pd.amp_x, pd.omega_x, pd.phase_x),
                (pd.qadr_y, pd.dof_y, pd.amp_y, pd.omega_y, pd.phase_y),
            ):
                s_val = math.sin(w * t + ph)
                c_val = math.cos(w * t + ph)
                q_des = r * amp * s_val
                qd_des = amp * (dr_dt * s_val + r * w * c_val)
                tau = (
                    pd.kp * (q_des - float(data.qpos[qadr]))
                    + pd.kd * (qd_des - float(data.qvel[dof]))
                    + float(data.qfrc_bias[dof])
                )
                tau = float(np.clip(tau, -pd.tau_max, pd.tau_max))
                data.qfrc_applied[dof] += tau
                self._applied_dofs.append((dof, tau))

        for wd in self._wave_decks:
            inv_r = 1.0 / max(wd.ramp_s, 1e-3)
            r, dr = _smoothstep(t * inv_r)
            dr_dt = dr * inv_r
            for ax in wd.axes:
                sig = 0.0
                dsig = 0.0
                for wt, freq, ph in zip(ax.weights, ax.freqs, ax.phases):
                    sig += wt * math.sin(freq * t + ph)
                    dsig += wt * freq * math.cos(freq * t + ph)
                q_des = r * ax.amp * sig
                qd_des = ax.amp * (dr_dt * sig + r * dsig)
                f = (
                    ax.kp * (q_des - float(data.qpos[ax.qadr]))
                    + ax.kd * (qd_des - float(data.qvel[ax.dof]))
                    + float(data.qfrc_bias[ax.dof])
                )
                f = float(np.clip(f, -ax.f_max, ax.f_max))
                data.qfrc_applied[ax.dof] += f
                self._applied_dofs.append((ax.dof, f))

        if self._propelled:
            ncon = int(data.ncon)
            if ncon > 0:
                cg = data.contact.geom[:ncon]
                g1, g2 = cg[:, 0], cg[:, 1]
                b1, b2 = model.geom_bodyid[g1], model.geom_bodyid[g2]
                e1, e2 = contacts.geom_entity[g1], contacts.geom_entity[g2]
            else:
                b1 = b2 = e1 = e2 = None

        for sp in self._propelled:
            if b1 is None:
                continue
            grounded = bool((((b1 == sp.body_id) & (e2 < 0)) | ((b2 == sp.body_id) & (e1 < 0))).any())
            if not grounded:
                continue
            rot = data.xmat[sp.body_id].reshape(3, 3)
            if float(rot[2, 2]) < 0.78:
                continue
            pos = data.xpos[sp.body_id]
            px, py = float(pos[0]), float(pos[1])
            if sp.motion.bounds is not None:
                bx0, by0, bx1, by1 = sp.motion.bounds
                pad = 0.025
                if not (bx0 - pad <= px <= bx1 + pad and by0 - pad <= py <= by1 + pad):
                    continue  # off the powered active workcell bay (e.g. docked in charging bay)
            fwd = np.array([float(rot[0, 0]), float(rot[1, 0])], dtype=float)
            fnorm = float(np.linalg.norm(fwd))
            if fnorm < 1e-6:
                continue
            fwd /= fnorm
            lat = np.array([-fwd[1], fwd[0]], dtype=float)
            yaw = math.atan2(fwd[1], fwd[0])

            r, _ = _smoothstep(t / max(sp.motion.ramp_s, 1e-3))
            v_des = r * sp.speed_mps

            # Organic non-periodic wander curvature + smooth boundary & bollard repulsion
            w_cmd = sp.wander_amp * (
                0.65 * math.sin(sp.wander_freqs[0] * t + sp.wander_phases[0])
                + 0.35 * math.sin(sp.wander_freqs[1] * t + sp.wander_phases[1])
            )
            rep_x, rep_y = 0.0, 0.0
            if sp.motion.bounds is not None:
                x0, y0, x1, y1 = sp.motion.bounds
                margin = 0.060
                if px - x0 < margin:
                    rep_x += (margin - (px - x0)) / margin
                if x1 - px < margin:
                    rep_x -= (margin - (x1 - px)) / margin
                if py - y0 < margin:
                    rep_y += (margin - (py - y0)) / margin
                if y1 - py < margin:
                    rep_y -= (margin - (y1 - py)) / margin
            for ax_pt, ay_pt, arad in sp.motion.avoid_points:
                dx = px - ax_pt
                dy = py - ay_pt
                dist = math.hypot(dx, dy)
                avoid_r = arad + 0.065
                if 1e-4 < dist < avoid_r:
                    s = (avoid_r - dist) / avoid_r
                    rep_x += (dx / dist) * (1.8 * s)
                    rep_y += (dy / dist) * (1.8 * s)

            rep_norm = math.hypot(rep_x, rep_y)
            if rep_norm > 0.05:
                des_yaw = math.atan2(rep_y, rep_x)
                yaw_err = _wrap_angle(des_yaw - yaw)
                w_cmd = float(np.clip(2.6 * yaw_err, -sp.motion.turn_rate_rad_s, sp.motion.turn_rate_rad_s))
                # Slow gently during sharp turns so stacked cargo stays rock-solid
                if abs(yaw_err) > 0.9:
                    v_des *= 0.45
            else:
                w_cmd = float(np.clip(w_cmd, -sp.motion.turn_rate_rad_s, sp.motion.turn_rate_rad_s))

            v_xy = np.array([float(data.qvel[sp.dof_adr]), float(data.qvel[sp.dof_adr + 1])], dtype=float)
            v_fwd = float(np.dot(v_xy, fwd))
            v_lat = float(np.dot(v_xy, lat))
            wz = float(data.qvel[sp.dof_adr + 5])

            # Traction-limited horizontal tire drive & lateral grip damping (zero vertical/tilt wrench!)
            f_max = 0.65 * sp.mass * 9.81
            f_fwd = sp.mass * 42.0 * (v_des - v_fwd)
            f_lat = -sp.mass * 28.0 * v_lat
            f_vec = fwd * f_fwd + lat * f_lat
            f_mag = float(np.linalg.norm(f_vec))
            if f_mag > f_max > 0.0:
                f_vec *= f_max / f_mag

            tau_max = 0.04 * sp.mass * 9.81
            tau_z = float(np.clip(sp.mass * 0.11 * (w_cmd - wz), -tau_max, tau_max))
            wrench = np.array([f_vec[0], f_vec[1], 0.0, 0.0, 0.0, tau_z], dtype=float)
            data.xfrc_applied[sp.body_id] += wrench
            self._applied_xfrc.append((sp.body_id, wrench))

    def after_step(self, data: mujoco.MjData) -> None:
        for dof, val in self._applied_dofs:
            data.qfrc_applied[dof] -= val
        self._applied_dofs.clear()
        for bid, wrench in self._applied_xfrc:
            data.xfrc_applied[bid] -= wrench
        self._applied_xfrc.clear()
