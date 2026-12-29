"""Putting a robot somewhere in a built plant and asking the referee what it makes of it, for `rtb.author`."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import mujoco

from ..core.case import Case
from ..core.checks.stl import leaf_margins
from ..core.referee import Referee
from ..core.world import WorldMap


def default_entity(plant, entity: str | None = None) -> str | None:
    if entity and entity in plant.adapters:
        return entity
    if "robot" in plant.adapters:
        return "robot"
    return next(iter(plant.adapters), None)


def teleport_robot(
    plant,
    x: float,
    y: float,
    yaw_deg: float,
    *,
    z: float | None = None,
    entity: str | None = None,
) -> bool:
    """Puts a robot at `(x, y, z)` facing `yaw_deg` (CCW from +x). False for one bolted down."""
    ent = default_entity(plant, entity)
    if ent is None or plant.adapters[ent].fixed:
        return False
    d, qadr = plant.data, plant.adapters[ent].view.qadr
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
    """What the real `Referee` makes of the plant as it stands, lines of sight included."""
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
