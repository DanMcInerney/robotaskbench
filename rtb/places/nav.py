"""Derived names, spots, regions, navigation graphs, and arm reachability from `PlaceDefinition` (Phase 5.1)."""

from __future__ import annotations

import math
from typing import Any

from .schema import PlaceDefinition, PolygonRoom, WallOpening


def _polygon_centroid(verts: list[tuple[float, float]]) -> tuple[float, float]:
    """Area-weighted 2D polygon centroid (falls back to vertex average if degenerate)."""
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


def _opening_point(room: PolygonRoom, op: WallOpening) -> tuple[float, float]:
    n = len(room.vertices)
    idx = op.edge_index % n
    x0, y0 = room.vertices[idx]
    x1, y1 = room.vertices[(idx + 1) % n]
    seg_len = math.hypot(x1 - x0, y1 - y0)
    if seg_len < 1e-6:
        return (x0, y0)
    off = (seg_len * 0.5) if op.offset_m is None else min(max(op.offset_m, 0.0), seg_len)
    t = off / seg_len
    return (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])

    # Ignore shared endpoints
    if min(math.hypot(a1[0] - b1[0], a1[1] - b1[1]), math.hypot(a1[0] - b2[0], a1[1] - b2[1]),
           math.hypot(a2[0] - b1[0], a2[1] - b1[1]), math.hypot(a2[0] - b2[0], a2[1] - b2[1])) < 0.05:
        return False
    return (ccw(a1, b1, b2) != ccw(a2, b1, b2)) and (ccw(a1, a2, b1) != ccw(a1, a2, b2))


def _wall_segments(place: PlaceDefinition) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Return every solid wall segment (with openings punched out) for line-of-sight graph checks."""
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for room in place.rooms:
        n = len(room.vertices)
        open_by_edge: dict[int, list[WallOpening]] = {}
        for op in room.openings:
            open_by_edge.setdefault(op.edge_index % n, []).append(op)
        for i in range(n):
            p0 = room.vertices[i]
            p1 = room.vertices[(i + 1) % n]
            L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if L < 1e-6:
                continue
            dx, dy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
            cuts: list[tuple[float, float]] = []
            for op in open_by_edge.get(i, []):
                mid = L * 0.5 if op.offset_m is None else op.offset_m
                cuts.append((max(0.0, mid - op.width_m * 0.5), min(L, mid + op.width_m * 0.5)))
            cuts.sort()
            cur = 0.0
            for lo, hi in cuts:
                if lo > cur + 0.02:
                    segs.append(((p0[0] + dx * cur, p0[1] + dy * cur), (p0[0] + dx * lo, p0[1] + dy * lo)))
                cur = max(cur, hi)
            if cur < L - 0.02:
                segs.append(((p0[0] + dx * cur, p0[1] + dy * cur), p1))
    return segs


def derive_nav_graph(place: PlaceDefinition) -> dict[str, Any]:
    """Derive named spots, regions, and obstacle-free walkable edges directly from `PlaceDefinition` geometry."""
    spots: dict[str, tuple[float, float, float]] = {}
    regions: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str]] = []

    # 1. Rooms -> room center spot + bounding region + opening doorway spots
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
        for idx, op in enumerate(room.openings):
            ox, oy = _opening_point(room, op)
            dname = op.name or f"{room.name}_door_{idx}"
            spots[dname] = (round(ox, 3), round(oy, 3), round(room.floor_z, 3))
            edges.append((room.name, dname))
            door_spots.append(dname)
            room_doors[room.name].append(dname)

    # Connect nearby doorway spots (between adjacent rooms) and visible room/door pairs
    walls = _wall_segments(place)
    for i, a in enumerate(door_spots):
        pa = (spots[a][0], spots[a][1])
        for b in door_spots[i + 1 :]:
            pb = (spots[b][0], spots[b][1])
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= 6.0:
                if not any(_segments_intersect(pa, pb, w0, w1) for w0, w1 in walls):
                    edges.append((a, b))

    # 2. Ramps & stairs -> bottom/top spots connected by traversable edge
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

    # 3. Roads -> waypoint chain + start/end regions
    road_endpoints: list[str] = []
    for road in place.roads:
        prev: str | None = None
        for idx, (rx, ry) in enumerate(road.points):
            sname = f"{road.name}_{idx}"
            spots[sname] = (round(rx, 3), round(ry, 3), 0.0)
            if prev is not None:
                edges.append((prev, sname))
            prev = sname
            if idx == 0 or idx == len(road.points) - 1:
                road_endpoints.append(sname)
                regions[sname] = {
                    "min": [round(rx - road.width_m * 0.5, 3), round(ry - road.width_m * 0.5, 3)],
                    "max": [round(rx + road.width_m * 0.5, 3), round(ry + road.width_m * 0.5, 3)],
                }

    # Connect nearby road endpoints (intersections)
    for i, a in enumerate(road_endpoints):
        pa = (spots[a][0], spots[a][1])
        for b in road_endpoints[i + 1 :]:
            pb = (spots[b][0], spots[b][1])
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= 3.5:
                edges.append((a, b))

    # 4. Surfaces -> top surface region + optional tray region + front approach spot
    for surf in place.surfaces:
        sx, sy, sz = surf.pos
        wx, wy, _ = surf.size
        regions[surf.name] = {
            "min": [round(sx - wx * 0.5, 3), round(sy - wy * 0.5, 3), round(sz - 0.03, 3)],
            "max": [round(sx + wx * 0.5, 3), round(sy + wy * 0.5, 3), round(sz + 0.30, 3)],
        }
        spots[f"{surf.name}_front"] = (round(sx, 3), round(sy - wy * 0.5 - 0.6, 3), 0.0)
        if surf.tray_pos is not None:
            tx, ty = sx + surf.tray_pos[0], sy + surf.tray_pos[1]
            tw, td = surf.tray_size
            regions[f"{surf.name}_tray"] = {
                "min": [round(tx - tw * 0.5, 3), round(ty - td * 0.5, 3), round(sz - 0.01, 3)],
                "max": [round(tx + tw * 0.5, 3), round(ty + td * 0.5, 3), round(sz + 0.14, 3)],
            }
            spots[f"{surf.name}_tray"] = (round(tx, 3), round(ty, 3), round(sz, 3))

    # 5. Articulated props -> front interaction spot (skip purely visual clutter!)
    for prop in place.props:
        if prop.visual_only:
            continue
        if prop.kind in ("drawer_cabinet", "lidded_bin", "hinged_door", "push_button", "lever_switch"):
            px, py, _ = prop.pos
            fx = px + math.cos(prop.yaw) * (prop.size[0] * 0.5 + 0.55)
            fy = py + math.sin(prop.yaw) * (prop.size[0] * 0.5 + 0.55)
            spots[f"{prop.name}_front"] = (round(fx, 3), round(fy, 3), 0.0)
            regions[prop.name] = {
                "min": [round(px - prop.size[0] * 0.5 - 0.25, 3), round(py - prop.size[1] * 0.5 - 0.25, 3)],
                "max": [round(px + prop.size[0] * 0.5 + 0.25, 3), round(py + prop.size[1] * 0.5 + 0.25, 3)],
            }

    # Ensure at least one default origin spot & world region exist
    if not spots:
        spots["origin"] = (round(place.size[0] * 0.5, 3), round(place.size[1] * 0.5, 3), 0.0)
    if "arena" not in regions:
        regions["arena"] = {"min": [0.0, 0.0], "max": [round(place.size[0], 3), round(place.size[1], 3)]}

    return {"spots": spots, "regions": regions, "edges": edges}


def arm_reach_envelope(
    mount_xyz: tuple[float, float, float],
    *,
    min_reach_m: float = 0.08,
    max_reach_m: float = 0.36,
    points: dict[str, tuple[float, float, float]],
) -> dict[str, bool]:
    """Return whether each named 3D point lies within an arm's horizontal/3D reach annulus around `mount_xyz`."""
    mx, my, mz = mount_xyz
    out: dict[str, bool] = {}
    for name, pt in points.items():
        d = math.sqrt((pt[0] - mx) ** 2 + (pt[1] - my) ** 2 + (pt[2] - mz) ** 2)
        out[name] = (min_reach_m <= d <= max_reach_m)
    return out
