"""Shared static pose probing, teleportation, and Referee evaluation helpers for MuJoCo plants.

Used by `rtb.author.see` and `rtb.author.audit` without circular imports between them.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import replace
from typing import Any, Iterator

import mujoco

from ..core.case import Case
from ..core.checks.stl import leaf_margins
from ..core.referee import Referee
from ..core.world import WorldMap


def default_entity(plant, entity: str | None = None) -> str | None:
    """Resolve `entity` (or `"robot"`, or the first registered adapter) on `plant`."""
    if entity and entity in plant.adapters:
        return entity
    if "robot" in plant.adapters:
        return "robot"
    return next(iter(plant.adapters), None)


def find_robot_freejoint_qpos_adr(plant, entity: str | None = None) -> int | None:
    """Return `qpos` start index for `entity`'s root `mjJNT_FREE` joint, or None for fixed/bolted robots."""
    ent = default_entity(plant, entity)
    if ent is None:
        return None
    adapter = plant.adapters.get(ent)
    if adapter is None or getattr(adapter, "fixed", False):
        return None
    m = plant.model
    bodies = set(getattr(adapter.view, "bodies", ()) or ())
    root_id = getattr(adapter.view, "root", None)
    if root_id is not None:
        bodies.add(int(root_id))
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) and int(m.jnt_bodyid[j]) in bodies:
            return int(m.jnt_qposadr[j])
    return None


@contextlib.contextmanager
def preserved_state(plant) -> Iterator[None]:
    """Snapshot `plant.data` (`qpos`, `qvel`, `ctrl`, `time`) and restore it on exit."""
    d = plant.data
    qpos = d.qpos.copy()
    qvel = d.qvel.copy()
    ctrl = d.ctrl.copy()
    t0 = float(d.time)
    try:
        yield
    finally:
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        d.ctrl[:] = ctrl
        d.time = t0
        mujoco.mj_forward(plant.model, d)
        plant.invalidate_sights()


def teleport_robot(
    plant,
    x: float,
    y: float,
    yaw_deg: float,
    *,
    z: float | None = None,
    entity: str | None = None,
) -> bool:
    """Teleport any free-joint robot entity to `(x, y, z)` facing `yaw_deg` (CCW from +x) and run `mj_forward`."""
    qadr = find_robot_freejoint_qpos_adr(plant, entity=entity)
    if qadr is None:
        return False
    d = plant.data
    cur_z = float(d.qpos[qadr + 2]) if z is None else float(z)
    yaw_rad = math.radians(float(yaw_deg))
    d.qpos[qadr : qadr + 3] = [float(x), float(y), cur_z]
    d.qpos[qadr + 3 : qadr + 7] = [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]
    d.qvel[:] = 0.0
    mujoco.mj_forward(plant.model, d)
    plant.invalidate_sights()
    return True


def evaluate_checks_at_current_state(
    plant,
    case: Case,
    world: WorldMap,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate the real `Referee` (including `in_view` lines of sight and STL leaf margins) at `plant.data`."""
    ref = Referee(case, world, seed)
    if ref.sighted:
        plant.look_for(ref.sighted)
    truth = plant.truth()
    ref.update(truth)
    truth2 = replace(truth, t=truth.t + 0.1)
    ref.update(truth2)

    raw_leaves = leaf_margins(ref.success, truth2)
    leaves_out: dict[str, dict[str, Any]] = {}
    for lname, margin in raw_leaves.items():
        mval = float(margin)
        leaves_out[str(lname)] = {"margin": round(mval, 4), "satisfied": mval >= 0.0}

    milestones_out = [
        {
            "name": ms.get("name"),
            "achieved": bool(ms.get("achieved")),
            "credit": round(float(ms.get("credit", 0.0)), 3),
        }
        for ms in ref.partial.summary(ref.progress(), ref.motion.moved).get("milestones", [])
    ]

    sight_summary: dict[str, Any] = {}
    sight_data = truth.extra.get("sight") or {}
    for target, info in sight_data.items():
        sight_summary[target] = {
            "span": [round(float(v), 3) for v in info.get("span", ())],
            "clear": info.get("clear", {}),
        }

    poses = {
        ent: [round(float(v), 3) for v in truth.pos[ent]]
        for ent in plant.adapters
        if ent in truth.pos
    }
    primary = default_entity(plant)
    return {
        "basis_holding": bool(ref.basis_holding),
        "holding": bool(ref.holding),
        "leaves": leaves_out,
        "milestones": milestones_out,
        "sight": sight_summary,
        "poses": poses,
        "robot_pos": poses.get(primary, [0.0, 0.0, 0.0]) if primary else [0.0, 0.0, 0.0],
    }
