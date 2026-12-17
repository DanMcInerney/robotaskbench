"""Trait-composed reference skills (`rtb/author/trait_skills.py`).

Synthesizes reusable reference controllers directly from any robot's `RobotTraits` so newly imported vehicles
and manipulators (diff, omni, Ackermann, rotor, VTOL, marine, fixed arm, mobile manipulator) can prove tasks
and pass Qualification Ladder Rungs 2–4 with zero per-robot controller boilerplate.
"""

from __future__ import annotations

import math
from enum import Enum, auto
from typing import Any

import numpy as np

from ..core.agents import Agent
from ..moves import no_move
from ..robots.traits import RobotTraits


class TraitDriveSkill(Agent):
    """Drives any planar ground/marine robot (`diff`, `omni`, `legged`, `marine`) to a target `(x, y)` waypoint."""

    name = "trait-drive"

    def __init__(self, target_xy: tuple[float, float], *, traits: RobotTraits, tol_m: float = 0.25):
        self.target = np.asarray(target_xy[:2], dtype=float)
        self.traits = traits
        self.tol_m = float(tol_m)
        self._sent = False

    def reset(self, case, world, obs) -> None:
        self._sent = False

    def act(self, obs, state=None):
        pos = np.asarray(obs["pose"][:2], dtype=float)
        if float(np.linalg.norm(self.target - pos)) <= self.tol_m:
            return [{"verb": "stop"}]
        if not self._sent:
            self._sent = True
            return [{"verb": "move_to_point", "x": float(self.target[0]), "y": float(self.target[1])}]
        return []


class AckermannSkill(Agent):
    """Pure-pursuit Ackermann car controller driving to a target `(x, y)` waypoint via `drive_ackermann`."""

    name = "trait-ackermann"

    def __init__(self, target_xy: tuple[float, float], *, traits: RobotTraits, tol_m: float = 0.30):
        self.target = np.asarray(target_xy[:2], dtype=float)
        self.traits = traits
        self.tol_m = float(tol_m)

    def act(self, obs, state=None):
        pose = obs["pose"]
        dx, dy = float(self.target[0] - pose[0]), float(self.target[1] - pose[1])
        dist = math.hypot(dx, dy)
        if dist <= self.tol_m:
            return [{"verb": "stop"}]
        yaw = float(pose[3])
        alpha = math.remainder(math.atan2(dy, dx) - yaw, math.tau)
        wb = float(self.traits.locomotion.wheelbase_m or 0.32)
        max_steer = float(self.traits.locomotion.max_steer_rad or 0.55)
        max_v = float(self.traits.locomotion.max_speed_mps or 2.0)
        lookahead = max(0.5, min(2.0, dist))
        steer = float(np.clip(math.atan2(2.0 * wb * math.sin(alpha), lookahead), -max_steer, max_steer))
        speed = min(max_v * 0.75, max(0.4, 1.2 * dist)) * (1.0 if abs(alpha) < 1.5 else -0.5)
        return [{"verb": "drive_ackermann", "speed": speed, "steer": steer, "ttl_s": 0.3}]


class FlightPhase(Enum):
    """Explicit vertical-takeoff -> waypoint-cruise -> land/hold phases for `FlightSkill`."""

    CLIMB = auto()
    CRUISE = auto()
    LAND = auto()
    HOLD = auto()


_FLIGHT_NEXT: dict[FlightPhase, frozenset[FlightPhase]] = {
    FlightPhase.CLIMB: frozenset({FlightPhase.CRUISE}),
    FlightPhase.CRUISE: frozenset({FlightPhase.LAND, FlightPhase.HOLD}),
    FlightPhase.LAND: frozenset(),
    FlightPhase.HOLD: frozenset(),
}


class FlightSkill(Agent):
    """3D flight controller for `rotor` and `vtol` vehicles: vertical takeoff, waypoint cruise, optional landing."""

    name = "trait-flight"

    def __init__(
        self,
        target_xyz: tuple[float, float, float],
        *,
        traits: RobotTraits,
        tol_m: float = 0.30,
        land_at_end: bool = False,
    ):
        self.target = np.asarray(target_xyz[:3], dtype=float)
        self.traits = traits
        self.tol_m = float(tol_m)
        self.land_at_end = bool(land_at_end)
        self._phase: FlightPhase = FlightPhase.CLIMB

    def _to(self, phase: FlightPhase) -> None:
        if phase not in _FLIGHT_NEXT[self._phase]:
            raise no_move("FlightSkill", self._phase, phase)
        self._phase = phase

    def reset(self, case, world, obs) -> None:
        self._phase = FlightPhase.CLIMB

    def act(self, obs, state=None):
        pose = obs["pose"]
        pos = np.asarray(pose[:3], dtype=float)
        cruise_z = float(self.target[2])
        if self._phase is FlightPhase.CLIMB:
            if pos[2] >= cruise_z - 0.15:
                self._to(FlightPhase.CRUISE)
            else:
                return [{"verb": "move_to_point", "x": float(pos[0]), "y": float(pos[1]), "z": cruise_z}]
        if self._phase is FlightPhase.CRUISE:
            d_xy = float(np.linalg.norm(self.target[:2] - pos[:2]))
            if d_xy <= self.tol_m:
                self._to(FlightPhase.LAND if self.land_at_end else FlightPhase.HOLD)
                return [{"verb": "land" if self.land_at_end else "hold"}]
            return [{"verb": "move_to_point", "x": float(self.target[0]), "y": float(self.target[1]), "z": cruise_z}]
        return []


class ArmReachSkill(Agent):
    """Manipulator skill moving an arm's end-effector to `target_xyz` (or commanding `joint_targets`) + optional grip."""

    name = "trait-arm"

    def __init__(
        self,
        *,
        traits: RobotTraits,
        target_xyz: tuple[float, float, float] | None = None,
        joint_targets: dict[str, float] | None = None,
        close_gripper: bool | None = None,
    ):
        self.traits = traits
        self.target_xyz = None if target_xyz is None else np.asarray(target_xyz[:3], dtype=float)
        self.joint_targets = dict(joint_targets or {})
        self.close_gripper = close_gripper
        self._sent = False

    def reset(self, case, world, obs) -> None:
        self._sent = False

    def act(self, obs, state=None):
        if self._sent:
            return []
        self._sent = True
        cmds: list[dict[str, Any]] = []
        if self.target_xyz is not None:
            cmds.append({
                "verb": "move_hand_to",
                "x": float(self.target_xyz[0]),
                "y": float(self.target_xyz[1]),
                "z": float(self.target_xyz[2]),
            })
        elif self.joint_targets:
            cmds.append({"verb": "set_joints", "joints": dict(self.joint_targets)})
        if self.close_gripper is not None:
            cmds.append({"verb": "grip", "close": self.close_gripper})
        return cmds


def skill_for_traits(
    traits: RobotTraits,
    *,
    target_xyz: tuple[float, float, float] | None = None,
    joint_targets: dict[str, float] | None = None,
    tol_m: float = 0.30,
) -> Agent:
    """Compose the right reference skill purely from `traits` (locomotion + manipulators)."""
    loc = traits.locomotion.kind
    if loc == "ackermann":
        assert target_xyz is not None
        return AckermannSkill((target_xyz[0], target_xyz[1]), traits=traits, tol_m=tol_m)
    if loc in ("rotor", "vtol"):
        assert target_xyz is not None
        z = target_xyz[2] if len(target_xyz) >= 3 and target_xyz[2] > 0.1 else float(traits.locomotion.cruise_z_m or 0.8)
        return FlightSkill((target_xyz[0], target_xyz[1], z), traits=traits, tol_m=tol_m)
    if loc in ("diff", "omni", "legged", "marine"):
        assert target_xyz is not None
        return TraitDriveSkill((target_xyz[0], target_xyz[1]), traits=traits, tol_m=tol_m)
    if traits.manipulators:
        return ArmReachSkill(traits=traits, target_xyz=target_xyz, joint_targets=joint_targets)
    raise ValueError(f"cannot synthesize reference skill for robot {traits.name!r} with locomotion={loc!r} and no manipulators")
