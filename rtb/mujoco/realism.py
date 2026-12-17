"""Real-world physics realism engine: actuator lag, backlash, battery sag, sensor noise/dropout & shocks (Phase 8.2).

Instantiated inside `MujocoPlant` ONLY when `case.realism.physics_active` is True (zero overhead on default
cases). The state link samples one packet per robot at 20 Hz. Cameras and onboard sensors
run on their own clocks.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any

import mujoco
import numpy as np

from ..core.case import Case, Realism
from ..core.rng import rng_stream
from ..core.schedule import Slots


class RealismEngine:
    """Applies realistic actuator dynamics, sensor degradation, and mid-episode physical shocks inside MuJoCo."""

    def __init__(self, realism: Realism, case: Case, seed: int):
        self.spec = realism
        self.cfg = realism.resolved()
        self.limit_s = max(1.0, float(case.limit_s))
        self.seed = seed
        self.delay_s = float(self.cfg["control_delay_ms"]) / 1000.0
        self.sag_frac = float(self.cfg["battery_sag_pct"]) / 100.0
        self.backlash_rad = float(self.cfg["backlash_rad"])
        self.pose_noise_m = float(self.cfg["pose_noise_m"])
        self.yaw_noise_rad = math.radians(float(self.cfg["yaw_noise_deg"]))
        self.dropout_prob = float(self.cfg["obs_dropout_prob"])

        self._cmd_queue: deque[tuple[float, str, dict]] = deque()
        self._last_ctrl: np.ndarray | None = None
        self._slots = Slots(20)  # ROS state link and default Episode control rate
        self._packets: dict[str, tuple[float, dict]] = {}
        self._shocks_fired: list[dict[str, Any]] = []
        self._shock_logged: set[int] = set()
        self.commands_delayed: int = 0
        self.obs_dropouts: int = 0
        self.elapsed = 0.0
        self._prev_shock_xfrc: dict[int, np.ndarray] = {}
        self._backlash_idx: np.ndarray | None = None

    def before_control(self, t: float, adapters: dict[str, Any]) -> None:
        """Publish inputs before *any* robot starts this tick, including split and threaded control."""
        self.flush_commands(t, adapters)
        if self.sag_frac:
            self.elapsed = min(1.0, max(0.0, t / self.limit_s))
            for robot in adapters.values():
                robot.set_supply(1.0 - self.sag_frac * self.elapsed)

    def enqueue_command(self, t: float, robot: str, cmd: dict) -> bool:
        """If control delay is enabled, buffer `(deliver_t, robot, cmd)` and return True; else False."""
        if self.delay_s <= 1e-6:
            return False
        self._cmd_queue.append((t + self.delay_s, robot, copy.deepcopy(cmd)))
        self.commands_delayed += 1
        return True

    def flush_commands(self, t: float, adapters: dict[str, Any]) -> None:
        """Deliver any queued commands whose transport/actuator delay has elapsed."""
        while self._cmd_queue and self._cmd_queue[0][0] <= t + 1e-9:
            _, entity, cmd = self._cmd_queue.popleft()
            adapter = adapters.get(entity)
            if adapter is not None:
                adapter.command(cmd, t)

    def before_step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        adapters: dict[str, Any],
        object_bodies: dict[str, int],
    ) -> None:
        """Apply declared setpoint deadbands and external wrenches before `mj_step`."""
        t = float(data.time)
        if self.backlash_rad:
            if self._backlash_idx is None:
                self._backlash_idx = np.array([a for r in adapters.values() for a in r.angular_controls()], dtype=np.intp)
                self._last_ctrl = data.ctrl[self._backlash_idx]
            elif self._backlash_idx.size:
                current = data.ctrl[self._backlash_idx]
                moved = np.abs(current - self._last_ctrl) >= self.backlash_rad
                self._last_ctrl[moved] = current[moved]
                data.ctrl[self._backlash_idx] = self._last_ctrl

        for idx, sh in enumerate(self.spec.shocks):
            if sh.t_s <= t <= sh.t_s + sh.duration_s:
                body_id: int | None = None
                entity_mass = 0.0
                if sh.entity in adapters:
                    ad = adapters[sh.entity]
                    body_id = int(ad.view.root)
                    entity_mass = float(sum(model.body_mass[b] for b in ad.view.bodies))
                elif sh.entity in object_bodies:
                    body_id = int(object_bodies[sh.entity])
                    entity_mass = float(model.body_mass[body_id])
                if body_id is not None:
                    f_vec = np.asarray(sh.force_n, dtype=float).copy()
                    if sh.accel_g is not None and entity_mass > 0.0:
                        f_vec += np.asarray(sh.accel_g, dtype=float) * (entity_mass * 9.81)
                    t_vec = np.asarray(sh.torque_nm, dtype=float)
                    wrench = np.concatenate([f_vec, t_vec])
                    data.xfrc_applied[body_id] += wrench
                    if body_id in self._prev_shock_xfrc:
                        self._prev_shock_xfrc[body_id] += wrench
                    else:
                        self._prev_shock_xfrc[body_id] = wrench.copy()
                    if idx not in self._shock_logged:
                        self._shock_logged.add(idx)
                        self._shocks_fired.append({
                            "t_s": round(t, 4),
                            "entity": sh.entity,
                            "label": sh.label,
                            "force_n": [round(float(x), 4) for x in f_vec],
                            "accel_g": list(sh.accel_g) if sh.accel_g is not None else None,
                            "entity_mass_kg": round(entity_mass, 4),
                            "torque_nm": list(sh.torque_nm),
                            "duration_s": sh.duration_s,
                        })

    def after_step(self, data: mujoco.MjData, model: mujoco.MjModel | None = None) -> None:
        """Remove only this tick's external wrenches after `mj_step`."""
        for bid, prev in self._prev_shock_xfrc.items():
            if 0 <= bid < len(data.xfrc_applied):
                data.xfrc_applied[bid] -= prev
        self._prev_shock_xfrc.clear()

    def publish(self, t: float, adapters: dict[str, Any], *, reset: bool = False) -> None:
        """A missed poll cannot stop the state link. A lost packet holds both value and timestamp."""
        if reset:
            self._slots.n = 0
            self._packets.clear()
        if self._slots.due(t):
            self._slots.take(t)
            for robot in adapters.values():
                self.publish_state(t, robot)

    def publish_state(self, t: float, robot) -> None:
        """One scheduled packet or an asynchronous status change, such as a receiver losing lock."""
        if self.dropout_prob or self.pose_noise_m or self.yaw_noise_rad:
            delivered = self.corrupt_obs(robot.noise_stream, {"t": t, **robot.observe()})
            if not delivered.get("obs_dropped") and hasattr(robot, "packet_samples"):
                robot.packet_samples = robot.samples.copy()

    def corrupt_obs(self, robot: str, obs: dict[str, Any]) -> dict[str, Any]:
        """Separate streams make loss independent of pose quality and robot order."""
        t = float(obs["t"])
        previous = self._packets.get(robot)
        if previous is not None and previous[0] == t:
            return previous[1]
        tick = round(t * 1e9)
        if (previous is not None and self.dropout_prob
                and rng_stream(self.seed, "loss", robot, tick).random() < self.dropout_prob):
            self.obs_dropouts += 1
            obs = {**previous[1], "obs_dropped": True}
        elif "pose" in obs and (self.pose_noise_m or self.yaw_noise_rad):
            rng = rng_stream(self.seed, "pose", robot, tick)
            pose = np.array(obs["pose"], dtype=float)
            pose[:2] += rng.normal(0, self.pose_noise_m, size=2)
            if len(pose) >= 4:
                pose[3] += rng.normal(0, self.yaw_noise_rad)
            noisy = pose if isinstance(obs["pose"], np.ndarray) else pose.tolist()
            if obs.get("state", {}).get("pose") is obs["pose"]:
                obs = {**obs, "state": {**obs["state"], "pose": noisy}}
            obs = {**obs, "pose": noisy}
        self._packets[robot] = t, obs
        return obs

    def observation(self, robot: str) -> dict[str, Any] | None:
        packet = self._packets.get(robot)
        return copy.deepcopy(packet[1]) if packet is not None else None

    def report(self) -> dict[str, Any]:
        return {
            "profile": self.cfg["profile"],
            "control_delay_ms": self.cfg["control_delay_ms"],
            "battery_remaining_pct": None,  # charge is not measured
            "forced_voltage_drop_pct": round(100.0 * self.sag_frac * self.elapsed, 2),
            "commands_delayed": self.commands_delayed,
            "obs_dropouts": self.obs_dropouts,
            "shocks_fired": list(self._shocks_fired),
        }
