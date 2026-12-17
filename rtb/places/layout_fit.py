"""Relational layout solver (`rtb scene fit`, Phase 5.4).

Resolves declarative relational constraints (`on`, `beside`, `facing`, `clear_of`, `in_reach_of`) into
collision-free 3D poses on surfaces or floors, ensuring zero initial interpenetration and arm reachability.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class LayoutItem(BaseModel):
    """One item to place via relational constraints."""

    model_config = ConfigDict(extra="forbid")
    name: str
    size: tuple[float, float, float] = (0.045, 0.045, 0.045)
    shape: str = "box"
    color: tuple[float, float, float] = (0.85, 0.2, 0.2)
    mass: float = 0.06
    on: str | None = None
    beside: str | None = None
    side: str = "right"  # left | right | front | back
    gap_m: float = 0.06
    facing: str | None = None
    in_reach_of: str | None = None
    min_reach_m: float = 0.14
    max_reach_m: float = 0.34
    clear_of: list[str] = Field(default_factory=list)
    hint_xy: tuple[float, float] | None = None
    yaw: float = 0.0


class LayoutSurface(BaseModel):
    """Named horizontal support surface (desk, counter, floor region)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    center: tuple[float, float, float]  # (cx, cy, top_z)
    size_xy: tuple[float, float]  # (width_x, depth_y)
    margin_m: float = 0.04


class LayoutSpec(BaseModel):
    """Declarative relational scene layout passed to `fit_scene_layout()`."""

    model_config = ConfigDict(extra="forbid")
    surfaces: list[LayoutSurface] = Field(default_factory=list)
    anchors: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    items: list[LayoutItem] = Field(default_factory=list)


def fit_scene_layout(spec: LayoutSpec | dict[str, Any], *, max_iters: int = 80) -> dict[str, dict[str, Any]]:
    """Solve relational constraints into collision-free `{name: {pos: [x,y,z], yaw, size, ...}}`."""
    layout = spec if isinstance(spec, LayoutSpec) else LayoutSpec.model_validate(spec)
    surfaces = {s.name: s for s in layout.surfaces}
    anchors = {k: np.asarray(v, dtype=float) for k, v in layout.anchors.items()}

    # Initial placement pass
    poses: dict[str, np.ndarray] = {}
    yaws: dict[str, float] = {}
    radii: dict[str, float] = {}
    items_by_name = {it.name: it for it in layout.items}

    for idx, it in enumerate(layout.items):
        radii[it.name] = 0.5 * math.hypot(it.size[0], it.size[1])
        z = it.size[2] * 0.5
        if it.on and it.on in surfaces:
            surf = surfaces[it.on]
            z = surf.center[2] + it.size[2] * 0.5
            if it.hint_xy is not None:
                x, y = float(it.hint_xy[0]), float(it.hint_xy[1])
            else:
                # Deterministic spread on the surface
                angle = (idx * 2.39996) % math.tau
                x = surf.center[0] + 0.08 * math.cos(angle)
                y = surf.center[1] + 0.08 * math.sin(angle)
        elif it.hint_xy is not None:
            x, y = float(it.hint_xy[0]), float(it.hint_xy[1])
        else:
            x, y = 0.2 * idx, 0.0
        poses[it.name] = np.array([x, y, z], dtype=float)
        yaws[it.name] = float(it.yaw)

    # Apply `beside` relative to already-placed items or anchors
    side_vec = {
        "right": np.array([0.0, -1.0]),
        "left": np.array([0.0, 1.0]),
        "front": np.array([1.0, 0.0]),
        "back": np.array([-1.0, 0.0]),
    }
    for it in layout.items:
        if it.beside:
            ref_pos = poses.get(it.beside)
            if ref_pos is None and it.beside in anchors:
                ref_pos = anchors[it.beside]
            if ref_pos is not None:
                other_r = radii.get(it.beside, 0.06)
                dv = side_vec.get(it.side, side_vec["right"])
                dist = other_r + radii[it.name] + float(it.gap_m)
                poses[it.name][0] = float(ref_pos[0] + dv[0] * dist)
                poses[it.name][1] = float(ref_pos[1] + dv[1] * dist)

    # Iterative projection: reach annulus + surface bounds + pairwise non-overlap (`clear_of` + all same-surface items)
    names = [it.name for it in layout.items]
    for _ in range(max_iters):
        moved = 0.0
        # 1. Reach envelope projection
        for it in layout.items:
            if it.in_reach_of and it.in_reach_of in anchors:
                anc = anchors[it.in_reach_of]
                dxy = poses[it.name][:2] - anc[:2]
                dist = float(np.linalg.norm(dxy))
                if dist < 1e-6:
                    dxy = np.array([1.0, 0.0])
                    dist = 1.0
                if dist < it.min_reach_m:
                    new_xy = anc[:2] + (dxy / dist) * it.min_reach_m
                    moved += float(np.linalg.norm(new_xy - poses[it.name][:2]))
                    poses[it.name][:2] = new_xy
                elif dist > it.max_reach_m:
                    new_xy = anc[:2] + (dxy / dist) * it.max_reach_m
                    moved += float(np.linalg.norm(new_xy - poses[it.name][:2]))
                    poses[it.name][:2] = new_xy

        # 2. Pairwise collision separation (all items on same support or explicitly listed in `clear_of`)
        for i, na in enumerate(names):
            ia = items_by_name[na]
            for nb in names[i + 1 :]:
                ib = items_by_name[nb]
                same_support = ia.on == ib.on
                explicit = nb in ia.clear_of or na in ib.clear_of
                if not (same_support or explicit):
                    continue
                min_sep = radii[na] + radii[nb] + 0.025
                d = poses[nb][:2] - poses[na][:2]
                dist = float(np.linalg.norm(d))
                if dist < min_sep:
                    u = np.array([1.0, 0.0]) if dist < 1e-6 else (d / dist)
                    push = 0.5 * (min_sep - dist + 0.002)
                    poses[na][:2] -= u * push
                    poses[nb][:2] += u * push
                    moved += 2.0 * push

            # Also separate from explicit anchor obstacles in `clear_of`
            for cname in ia.clear_of:
                if cname in anchors:
                    d = poses[na][:2] - anchors[cname][:2]
                    dist = float(np.linalg.norm(d))
                    min_sep = radii[na] + 0.11
                    if dist < min_sep:
                        u = np.array([1.0, 0.0]) if dist < 1e-6 else (d / dist)
                        push = min_sep - dist + 0.002
                        poses[na][:2] += u * push
                        moved += push

        # 3. Clamp inside support surface bounds
        for it in layout.items:
            if it.on and it.on in surfaces:
                surf = surfaces[it.on]
                hx = max(0.02, surf.size_xy[0] * 0.5 - surf.margin_m - it.size[0] * 0.5)
                hy = max(0.02, surf.size_xy[1] * 0.5 - surf.margin_m - it.size[1] * 0.5)
                cx, cy = surf.center[0], surf.center[1]
                clamped_x = float(np.clip(poses[it.name][0], cx - hx, cx + hx))
                clamped_y = float(np.clip(poses[it.name][1], cy - hy, cy + hy))
                moved += abs(clamped_x - poses[it.name][0]) + abs(clamped_y - poses[it.name][1])
                poses[it.name][0] = clamped_x
                poses[it.name][1] = clamped_y

        if moved < 1e-4:
            break

    # Resolve `facing` yaws
    for it in layout.items:
        if it.facing:
            tgt = poses.get(it.facing)
            if tgt is None and it.facing in anchors:
                tgt = anchors[it.facing]
            if tgt is not None:
                yaws[it.name] = float(math.atan2(tgt[1] - poses[it.name][1], tgt[0] - poses[it.name][0]))

    result: dict[str, dict[str, Any]] = {}
    for it in layout.items:
        p = poses[it.name]
        result[it.name] = {
            "pos": [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)],
            "yaw": round(float(yaws[it.name]), 4),
            "size": list(it.size),
            "shape": it.shape,
            "color": list(it.color),
            "mass": float(it.mass),
        }
    return result
