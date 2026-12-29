"""What a case changes of the physics (`perturb`) and its realism (`case.realism`): late commands, backlash, a sagging
battery, a noisy pose and shocks. The noisy pose is taken at 20 Hz; cameras and onboard sensors run on their own clocks.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ..core.case import Case, Realism, ShockSpec
from ..core.rng import rng_stream
from ..core.schedule import Slots
from ..core.world import Region
from .robots.base import Robot


def perturb(model: mujoco.MjModel, case: Case, seed: int) -> float:
    """Puts what the seed drew of `case.perturbations` in the episode's own model, and gives the friction's scale."""
    if case.perturbations is None:
        return 1.0
    drawn = case.perturbations.picked(seed)
    model.body_mass[1:] *= drawn.mass_scale
    model.body_inertia[1:] *= drawn.mass_scale
    if drawn.mass_scale != 1.0:
        mujoco.mj_setConst(model, mujoco.MjData(model))  # what MuJoCo worked out from the masses
    model.geom_friction[:, 0] *= drawn.friction_scale
    model.pair_friction[:, :2] *= drawn.friction_scale
    if any(drawn.wind_mps):
        model.opt.wind[:3] = drawn.wind_mps
        # in a world with no air the wind would do nothing
        model.opt.density = model.opt.density or 1.225
        model.opt.viscosity = model.opt.viscosity or 1.8e-5
    return drawn.friction_scale


@dataclass
class _Shock:
    spec: ShockSpec
    region: Region | None  # where it waits for its body
    since: float | None  # when its `t_s` counts from
    fired: dict[str, Any] | None = None  # what the report says of it

    def wrench(self, model: mujoco.MjModel, t: float, bodies: list[int]) -> np.ndarray:
        """`bodies`: all that it shoves as one."""
        mass = float(sum(model.body_mass[b] for b in bodies))
        force = np.asarray(self.spec.force_n, dtype=float)
        if self.spec.accel_g is not None:
            force = force + np.asarray(self.spec.accel_g, dtype=float) * (mass * 9.81)
        if self.fired is None:
            said = self.spec.model_dump(mode="json", include={"entity", "label", "accel_g", "duration_s"})
            self.fired = {"t_s": round(t, 4), **said, "force_n": [round(float(x), 4) for x in force],
                          "entity_mass_kg": round(mass, 4)}
        return np.concatenate([force, np.zeros(3)])


class RealismEngine:
    def __init__(self, realism: Realism, case: Case, seed: int, regions: dict | None = None):
        """`regions`: the world's, by name, for the shocks that wait in one."""
        self.spec = realism
        self.cfg = realism.numbers()
        self.limit_s = max(1.0, float(case.limit_s))
        self.seed = seed
        self.delay_s = float(self.cfg["control_delay_ms"]) / 1000.0
        self.sag_frac = float(self.cfg["battery_sag_pct"]) / 100.0
        self.backlash_rad = float(self.cfg["backlash_rad"])
        self.pose_noise_m = float(self.cfg["pose_noise_m"])
        self.yaw_noise_rad = math.radians(float(self.cfg["yaw_noise_deg"]))

        self._waiting: deque[tuple[float, Robot, dict]] = deque()  # the commands held back, and until when
        self._geared: tuple[np.ndarray, np.ndarray] | None = None  # the angular controls, and what their joints follow
        self._slots = Slots(20)  # ROS state link and default Episode control rate
        self._noisy: dict[str, dict] = {}  # each robot's newest observation, where the noise is on
        self._shocks = [_Shock(s, regions[s.region] if s.region else None, None if s.region else 0.0)
                        for s in realism.shocks]
        self._shoved: dict[int, np.ndarray] = {}  # by body, in this step
        self.commands_delayed = 0
        self.elapsed = 0.0

    def before_control(self, t: float, adapters: dict[str, Robot]) -> None:
        """Before any robot's controls run this tick: they may be split or threaded."""
        while self._waiting and self._waiting[0][0] <= t + 1e-9:
            _, robot, cmd = self._waiting.popleft()
            robot.command(cmd, t)
        if self.sag_frac:
            self.elapsed = min(1.0, max(0.0, t / self.limit_s))
            for robot in adapters.values():
                robot.set_supply(1.0 - self.sag_frac * self.elapsed)

    def delay(self, t: float, robot: Robot, cmd: dict) -> bool:
        """Whether the command is held back, for `delay_s`."""
        if not self.delay_s:
            return False
        self._waiting.append((t + self.delay_s, robot, copy.deepcopy(cmd)))
        self.commands_delayed += 1
        return True

    def before_step(self, model: mujoco.MjModel, data: mujoco.MjData, adapters: dict[str, Robot],
                    object_bodies: dict[str, int]) -> None:
        t = float(data.time)
        if self.backlash_rad:
            if self._geared is None:
                turned = np.array([a for r in adapters.values() for a in r.angular_controls()], dtype=np.intp)
                self._geared = turned, data.ctrl[turned]
            turned, followed = self._geared
            asked = data.ctrl[turned]
            data.ctrl[turned] = followed[:] = np.where(np.abs(asked - followed) >= self.backlash_rad, asked, followed)
        for shock in self._shocks:
            spec = shock.spec
            if spec.entity in adapters:
                view = adapters[spec.entity].view
                root, bodies = view.root, view.bodies
            elif spec.entity in object_bodies:
                root = object_bodies[spec.entity]
                bodies = [root]
            else:
                continue  # an object that isn't there on this seed
            if shock.since is None and shock.region.contains(data.xpos[root]):
                shock.since = t
            if shock.since is not None and spec.t_s <= t - shock.since <= spec.t_s + spec.duration_s:
                wrench = shock.wrench(model, t, bodies)
                data.xfrc_applied[root] += wrench
                self._shoved[root] = self._shoved.get(root, 0.0) + wrench

    def after_step(self, data: mujoco.MjData) -> None:
        for body, wrench in self._shoved.items():
            data.xfrc_applied[body] -= wrench
        self._shoved.clear()

    def publish(self, t: float, adapters: dict[str, Robot], *, reset: bool = False) -> None:
        """On its own clock, whoever reads and when."""
        if reset:
            self._slots.n = 0
            self._noisy.clear()
        if self._slots.due(t):
            self._slots.take(t)
            if self.pose_noise_m or self.yaw_noise_rad:
                for robot in adapters.values():
                    self._noisy[robot.noise_stream] = self._with_noise(robot.noise_stream, {"t": t, **robot.observe()})

    def _with_noise(self, robot: str, obs: dict[str, Any]) -> dict[str, Any]:
        if "pose" in obs:
            rng = rng_stream(self.seed, "pose", robot, round(obs["t"] * 1e9))
            pose = np.array(obs["pose"], dtype=float)
            pose[:2] += rng.normal(0, self.pose_noise_m, size=2)
            if len(pose) >= 4:
                pose[3] += rng.normal(0, self.yaw_noise_rad)
            noisy = pose if isinstance(obs["pose"], np.ndarray) else pose.tolist()
            if obs.get("state", {}).get("pose") is obs["pose"]:
                obs = {**obs, "state": {**obs["state"], "pose": noisy}}
            return {**obs, "pose": noisy}
        return obs

    def observation(self, robot: str) -> dict[str, Any] | None:
        return copy.deepcopy(self._noisy.get(robot))

    def report(self) -> dict[str, Any]:
        return {
            "profile": self.spec.profile or "custom",
            "control_delay_ms": self.cfg["control_delay_ms"],
            "battery_remaining_pct": None,  # charge is not measured
            "forced_voltage_drop_pct": round(100.0 * self.sag_frac * self.elapsed, 2),
            "commands_delayed": self.commands_delayed,
            "shocks_fired": sorted((s.fired for s in self._shocks if s.fired), key=lambda fired: fired["t_s"]),
        }
