"""The map that a place's shapes give: its spots, its regions and the ways between them."""

from __future__ import annotations

import math
from typing import Any

from .schema import ARTICULATED_KINDS, PlaceDefinition
from .walls import walls


def _polygon_centroid(verts: list[tuple[float, float]]) -> tuple[float, float]:
    """By area, or the vertices' mean where there is none."""
    n = len(verts)
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = verts[i]
        x1, y1 = verts[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area2) < 1e-6:
        return (
            sum(v[0] for v in verts) / n,
            sum(v[1] for v in verts) / n,
        )
    return (cx / (3.0 * area2), cy / (3.0 * area2))


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])

    # Ignore shared endpoints.
    if min(math.hypot(a1[0] - b1[0], a1[1] - b1[1]), math.hypot(a1[0] - b2[0], a1[1] - b2[1]),
           math.hypot(a2[0] - b1[0], a2[1] - b1[1]), math.hypot(a2[0] - b2[0], a2[1] - b2[1])) < 0.05:
        return False
    return (ccw(a1, b1, b2) != ccw(a2, b1, b2)) and (ccw(a1, a2, b1) != ccw(a1, a2, b2))


def derive_nav_graph(place: PlaceDefinition) -> dict[str, Any]:
    spots: dict[str, tuple[float, float, float]] = {}
    regions: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str]] = []

    door_spots: list[str] = []
    room_doors: dict[str, list[str]] = {}
    for room in place.rooms:
        cx, cy = _polygon_centroid(room.vertices)
        spots[room.name] = (round(cx, 3), round(cy, 3), round(room.floor_z, 3))
        xs = [v[0] for v in room.vertices]
        ys = [v[1] for v in room.vertices]
        regions[room.name] = {
            "min": [round(min(xs), 3), round(min(ys), 3)],
            "max": [round(max(xs), 3), round(max(ys), 3)],
        }
        room_doors[room.name] = []

    standing = walls(place)
    names = {id(op): op.name or f"door_{i}" for i, op in enumerate(place.openings)}
    for wall in standing:
        for _, _, op in wall.cuts:
            name = names[id(op)]
            if op.sill_m > 0 or name in room_doors.get(wall.owner, ()):  # nobody goes through a window
                continue
            spots[name] = (round(op.at[0], 3), round(op.at[1], 3), round(wall.base, 3))
            if name not in door_spots:
                door_spots.append(name)
            if wall.owner in room_doors:
                edges.append((wall.owner, name))
                room_doors[wall.owner].append(name)

    # Doorways near one another with no wall between.
    solid = [(wall.at(lo), wall.at(hi)) for wall in standing for lo, hi in wall.solid()]
    for i, a in enumerate(door_spots):
        pa = (spots[a][0], spots[a][1])
        for b in door_spots[i + 1 :]:
            pb = (spots[b][0], spots[b][1])
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= 6.0:
                if not any(_segments_intersect(pa, pb, w0, w1) for w0, w1 in solid):
                    edges.append((a, b))

    for ramp in place.ramps:
        s0, s1 = f"{ramp.name}_start", f"{ramp.name}_end"
        spots[s0] = (round(ramp.start[0], 3), round(ramp.start[1], 3), round(ramp.z0, 3))
        spots[s1] = (round(ramp.end[0], 3), round(ramp.end[1], 3), round(ramp.z1, 3))
        edges.append((s0, s1))
        lo_x = min(ramp.start[0], ramp.end[0]) - ramp.width_m * 0.5
        hi_x = max(ramp.start[0], ramp.end[0]) + ramp.width_m * 0.5
        lo_y = min(ramp.start[1], ramp.end[1]) - ramp.width_m * 0.5
        hi_y = max(ramp.start[1], ramp.end[1]) + ramp.width_m * 0.5
        regions[ramp.name] = {"min": [round(lo_x, 3), round(lo_y, 3)], "max": [round(hi_x, 3), round(hi_y, 3)]}

    for st in place.stairs:
        s0, s1 = f"{st.name}_bottom", f"{st.name}_top"
        spots[s0] = (round(st.start[0], 3), round(st.start[1], 3), round(st.z0, 3))
        spots[s1] = (round(st.end[0], 3), round(st.end[1], 3), round(st.z1, 3))
        edges.append((s0, s1))

    for surf in place.surfaces:
        sx, sy, sz = surf.pos
        wx, wy, _ = surf.size
        regions[surf.name] = {
            "min": [round(sx - wx * 0.5, 3), round(sy - wy * 0.5, 3), round(sz - 0.03, 3)],
            "max": [round(sx + wx * 0.5, 3), round(sy + wy * 0.5, 3), round(sz + 0.30, 3)],
        }
        spots[f"{surf.name}_front"] = (round(sx, 3), round(sy - wy * 0.5 - 0.6, 3), 0.0)

    for prop in place.props:
        if prop.visual_only:
            continue
        if prop.kind in ARTICULATED_KINDS:
            px, py, _ = prop.pos
            fx = px + math.cos(prop.yaw) * (prop.size[0] * 0.5 + 0.55)
            fy = py + math.sin(prop.yaw) * (prop.size[0] * 0.5 + 0.55)
            spots[f"{prop.name}_front"] = (round(fx, 3), round(fy, 3), 0.0)
            regions[prop.name] = {
                "min": [round(px - prop.size[0] * 0.5 - 0.25, 3), round(py - prop.size[1] * 0.5 - 0.25, 3)],
                "max": [round(px + prop.size[0] * 0.5 + 0.25, 3), round(py + prop.size[1] * 0.5 + 0.25, 3)],
            }

    if not spots:
        spots["origin"] = (round(place.size[0] * 0.5, 3), round(place.size[1] * 0.5, 3), 0.0)
    if "arena" not in regions:
        regions["arena"] = {"min": [0.0, 0.0], "max": [round(place.size[0], 3), round(place.size[1], 3)]}

    return {"spots": spots, "regions": regions, "edges": edges}
