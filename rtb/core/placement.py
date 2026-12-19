"""Seeded placement of a case's loose objects: which are there on a seed, and where each starts.

Every engine, the referee and the scripted references ask these two functions, so they agree on what is there.
Each draws from its own generator keyed by the seed (13 for presence, 11 for jitter, 17 for choosing among spots, 19
for the velocity an object is released with), so adding a draw to one never reshuffles the others.

No two objects start on one spot or in one another, on any seed: a spot listed among several is drawn only where every
object there still has one of its own, and a seed that leaves no room is refused by name (`object_starts`), as
`load_case` finds for a case's own seeds. Two objects that each list one spot may share it, standing apart by their
offsets. An engine given two bodies in one another throws them apart at its first step.
"""

from __future__ import annotations

import math

import numpy as np

from .case import Case, ObjectSpec
from .world import WorldMap


def objects_present(case: Case, seed: int | None) -> list[ObjectSpec]:
    """The case's objects that are there on this seed (each with its `chance`), in case order; all of them without a
    seed. The plant, the referee and the reference all ask this, so they agree."""
    if seed is None:
        return list(case.objects)
    rng = np.random.default_rng([seed, 13])
    draws = rng.random(len(case.objects))  # one draw per object, so adding one never reshuffles the others
    return [o for o, u in zip(case.objects, draws) if u < o.chance]


def _order_objects(present: list[ObjectSpec]) -> list[ObjectSpec]:
    """Order objects so base objects precede `on_top_of` dependents, then non-jittered before jittered."""
    by_name = {o.name: o for o in present}
    base = sorted(present, key=lambda o: any(o.jitter))
    if not any(o.on_top_of for o in present):
        return base
    ordered: list[ObjectSpec] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(o: ObjectSpec) -> None:
        if o.name in visited:
            return
        if o.name in visiting:
            raise ValueError(f"object {o.name}: cyclic `on_top_of` dependency")
        visiting.add(o.name)
        if o.on_top_of is not None:
            if o.on_top_of not in by_name:
                raise ValueError(f"object {o.name}: `on_top_of` references unknown or absent object {o.on_top_of!r}")
            visit(by_name[o.on_top_of])
        visiting.remove(o.name)
        visited.add(o.name)
        ordered.append(o)

    for o in base:
        visit(o)
    return ordered


def object_starts(case: Case, world: WorldMap, seed: int) -> dict[str, tuple[float, float, float, float]]:
    """Each present object's start for this seed, (x, y, z of its position, `ObjectSpec.rest_z`, yaw in radians): its
    spot (when it lists several, one no other object has, that leaves each object still to place one of its own) moved
    by its offset and shifted within its jitter, resting on the spot's height (or cleanly on top of `on_top_of` +
    `z_offset`). Objects without jitter are placed first; a draw that comes near an object already placed at the same
    vertical band is drawn again (up to 50 times). Every engine places objects from this, so they agree."""
    rng = np.random.default_rng([seed, 11])
    pick = np.random.default_rng([seed, 17])
    out: dict[str, tuple[float, float, float, float]] = {}
    placed: list[tuple[float, float, float, float, float]] = []  # (x, y, r, zlo, zhi)
    taken: set[str] = set()
    drawn: dict[str, int] = {}  # each object's place in its own list of spots, for one drawn with it (`with_spot_of`)
    present = objects_present(case, seed)
    by_name = {o.name: o for o in present}
    taken |= {o.spots()[0] for o in present if len(o.spots()) == 1 and o.with_spot_of is None}  # it has no other
    ordered = _order_objects(present)
    for i, o in enumerate(ordered):
        spots = o.spots()
        if o.with_spot_of is not None:
            if o.with_spot_of not in drawn or len(spots) != len(next(p for p in present
                                                                    if p.name == o.with_spot_of).spots()):
                raise ValueError(f"object {o.name}: with_spot_of names {o.with_spot_of}, which must come before it, be "
                                 "there, and list as many spots")
            spots = [spots[drawn[o.with_spot_of]]]
        elif len(spots) > 1:
            later = [q.spots() for q in ordered[i + 1:] if len(q.spots()) > 1 and q.with_spot_of is None]
            free = [s for s in spots if s not in taken and _each_has_one(later, taken | {s})]
            if not free:
                raise ValueError(f"object {o.name}: no spot of its own on seed {seed}: the case's other objects need "
                                 f"its spots ({', '.join(spots)}); give it another spot")
            spots = [free[int(pick.integers(len(free)))]]
        taken.add(spots[0])
        drawn[o.name] = o.spots().index(spots[0])
        p = world.spot(spots[0])
        p[:2] += o.offset_at(spots[0])
        base_z = float(p[2])
        if o.on_top_of is not None:
            under = by_name[o.on_top_of]
            _, under_hi = under.zspan(out[o.on_top_of][2])
            base_z = float(under_hi) + 0.0005  # tiny 0.5mm settling clearance to prevent initial interpenetration
        z_final = base_z + o.rest_z() + float(o.z_offset)
        zlo, zhi = o.zspan(z_final)
        ex = o.extent()
        r = 0.5 * math.hypot(ex[0], ex[1])
        dx, dy, dyaw = o.jitter
        x, y, turn = float(p[0]), float(p[1]), 0.0
        if dx or dy or dyaw:
            best = -math.inf
            best_ok = False
            for _ in range(50):  # the first draw clear of same-elevation peers, else the clearest non-overlapping draw
                u = rng.uniform(-1.0, 1.0, 3)
                cx, cy = float(p[0] + u[0] * dx), float(p[1] + u[1] * dy)
                cturn = float(u[2] * dyaw)
                cand_pose = (cx, cy, z_final, math.radians(o.yaw + cturn))
                same_band = [(px, py, pr) for px, py, pr, qlo, qhi in placed if min(zhi, qhi) - max(zlo, qlo) > 1e-6]
                clear = min((math.hypot(cx - px, cy - py) - r - pr for px, py, pr in same_band), default=math.inf)
                ok_obb = not any(_overlap(o, cand_pose, q, out[q.name]) for q in ordered[:i])
                if (ok_obb and not best_ok) or (ok_obb == best_ok and clear > best):
                    best, best_ok, x, y, turn = clear, ok_obb, cx, cy, cturn
                if ok_obb and clear > 0.01:
                    break
        # Re-sample terrain heightfield elevation at final jittered (x, y) so hill spawns never clip underground!
        if o.on_top_of is None:
            hf_z = _sample_place_heightfield_z(world, x, y)
            if hf_z is not None and hf_z > base_z:
                z_final = hf_z + o.rest_z() + float(o.z_offset) + 0.002
                zlo, zhi = o.zspan(z_final)
        out[o.name] = (x, y, z_final, math.radians(o.yaw + turn))
        for q in ordered[:i]:
            if _overlap(o, out[o.name], q, out[q.name]):
                raise ValueError(f"object {o.name}: no room for it at {spots[0]} on seed {seed}: it would start in "
                                 f"{q.name}; give one of them another spot, or an offset that sets them apart")
        placed.append((x, y, r, zlo, zhi))
    return {o.name: out[o.name] for o in present}


def _each_has_one(lists: list[list[str]], taken: set[str]) -> bool:
    """Whether each list can have a spot of its own, none of them taken (a matching, by augmenting paths)."""
    owner: dict[str, int] = {}

    def give(i: int, tried: set[str]) -> bool:
        for spot in lists[i]:
            if spot not in taken and spot not in tried:
                tried.add(spot)
                if spot not in owner or give(owner[spot], tried):
                    owner[spot] = i
                    return True
        return False

    return all(give(i, set()) for i in range(len(lists)))


def _overlap(a: ObjectSpec, at_a, b: ObjectSpec, at_b, slack: float = 1e-6) -> bool:
    """Whether two objects standing upright at their starts are in one another: their heights overlap, and so do their
    outlines from above, with no line between them along a side of either. Touching is not overlapping."""
    (low_a, high_a), (low_b, high_b) = a.zspan(at_a[2]), b.zspan(at_b[2])
    if min(high_a, high_b) - max(low_a, low_b) <= slack:
        return False
    outlines = [_outline(a, at_a), _outline(b, at_b)]
    for outline in outlines:
        for side in np.roll(outline, -1, axis=0) - outline:
            across = np.array([-side[1], side[0]]) / np.linalg.norm(side)
            one, other = (o @ across for o in outlines)
            if min(one.max(), other.max()) - max(one.min(), other.min()) <= slack:
                return False
    return True


def _outline(o: ObjectSpec, at) -> np.ndarray:
    """An object's outline from above at its start: a box's or a knife's stand's four corners, turned by its yaw, or
    24 points of a round thing's edge."""
    x, y, _, yaw = at
    across, along, _ = o.extent()
    if o.shape in ("box", "knife", "cutlery", "fork", "spoon", "dinner_knife", "agv_shuttle", "mesh"):
        points = 0.5 * np.array([[across, along], [-across, along], [-across, -along], [across, -along]])
    else:
        turns = np.linspace(0.0, math.tau, 24, endpoint=False)
        points = 0.5 * across * np.stack([np.cos(turns), np.sin(turns)], axis=1)
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + (x, y)


def _sample_place_heightfield_z(world: WorldMap, x: float, y: float) -> float | None:
    """Bilinearly sample the highest Place heightfield elevation at world `(x, y)` (matches MuJoCo hfield layout)."""
    raw = world.extra.get("place")
    if not isinstance(raw, dict):
        return None
    hfs = raw.get("heightfields") or ()
    if not hfs:
        return None
    best: float | None = None
    for hf in hfs:
        heights = hf.get("heights")
        if not heights:
            continue
        grid = np.asarray(heights, dtype=float)
        if grid.ndim != 2 or grid.shape[0] < 2 or grid.shape[1] < 2:
            continue
        rows, cols = grid.shape
        gmin, gmax = float(grid.min()), float(grid.max())
        if gmin >= 0.0 and gmax <= 1.0:
            norm = grid
        elif gmax > gmin:
            norm = (grid - gmin) / (gmax - gmin)
        else:
            norm = np.zeros_like(grid)
        pos = hf.get("pos", (0.0, 0.0, 0.0))
        size_xy = hf.get("size_xy", (1.0, 1.0))
        max_z = float(hf.get("max_z", 1.0))
        hx, hy = float(size_xy[0]) * 0.5, float(size_xy[1]) * 0.5
        if hx <= 1e-6 or hy <= 1e-6:
            continue
        u = (x - (float(pos[0]) - hx)) / (2.0 * hx)
        v = (y - (float(pos[1]) - hy)) / (2.0 * hy)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            continue
        c_f = u * (cols - 1)
        r_f = v * (rows - 1)
        c0 = min(cols - 2, max(0, int(c_f)))
        r0 = min(rows - 2, max(0, int(r_f)))
        dc, dr = c_f - c0, r_f - r0
        h00 = norm[r0, c0]
        h10 = norm[r0, c0 + 1]
        h01 = norm[r0 + 1, c0]
        h11 = norm[r0 + 1, c0 + 1]
        h = (1 - dr) * ((1 - dc) * h00 + dc * h10) + dr * ((1 - dc) * h01 + dc * h11)
        z_surf = float(pos[2]) + float(h) * max_z
        if best is None or z_surf > best:
            best = z_surf
    return best


def object_velocities(case: Case, seed: int) -> dict[str, tuple[float, float]]:
    """The velocity each present object is released with on this seed (`ObjectSpec.velocity`: the seed picks among
    several), by name; an object that is never set going is not in it. One draw per object of the case, so adding one
    never reshuffles the others."""
    draws = np.random.default_rng([seed, 19]).random(len(case.objects))
    present = {o.name for o in objects_present(case, seed)}
    out = {}
    for o, u in zip(case.objects, draws):
        choices = o.velocities()
        if choices and o.name in present:
            out[o.name] = tuple(float(v) for v in choices[min(len(choices) - 1, int(u * len(choices)))])
    return out
