"""Where a case's loose objects start on a seed, and which are there: every engine, the referee and the references ask
here.

Each draw has a generator of its own, keyed by the seed and a number (13 presence, 11 jitter, 17 the spot, 19 the
release velocity), so adding one reshuffles nothing. No two objects start in one another, which an engine would throw
apart: a seed that leaves no room is refused. Two may share a spot, set apart by their offsets.
"""

from __future__ import annotations

import math

import numpy as np

from .case import Case, ObjectSpec
from .world import WorldMap

SLACK = 1e-6  # m two objects may be in one another, for rounding


def objects_present(case: Case, seed: int | None) -> list[ObjectSpec]:
    """The case's objects that are there on this seed, each with its `chance`; all of them without a seed."""
    if seed is None:
        return list(case.objects)
    rng = np.random.default_rng([seed, 13])
    draws = rng.random(len(case.objects))  # one an object, so adding one reshuffles nothing
    return [o for o, u in zip(case.objects, draws) if u < o.chance]


def _order_objects(present: list[ObjectSpec]) -> list[ObjectSpec]:
    """An object after the one it stands on, and one without jitter before one with it."""
    by_name = {o.name: o for o in present}
    ordered: dict[str, ObjectSpec] = {}

    def add(o: ObjectSpec, above: tuple[str, ...] = ()) -> None:
        if o.name in above:
            raise ValueError(f"object {o.name}: cyclic `on_top_of` dependency")
        if o.on_top_of is not None:
            if o.on_top_of not in by_name:
                raise ValueError(f"object {o.name}: `on_top_of` references unknown or absent object {o.on_top_of!r}")
            add(by_name[o.on_top_of], (*above, o.name))
        ordered.setdefault(o.name, o)

    for o in sorted(present, key=lambda o: any(o.jitter)):
        add(o)
    return list(ordered.values())


def may_start(case: Case, world: WorldMap) -> dict[str, list[tuple[float, float]]]:
    """Each object's x and y at every spot it has, whatever the seed. Its jitter is not in it."""
    return {o.name: [(x + dx, y + dy) for spot in o.spots() for (x, y), (dx, dy) in [(world.spot(spot)[:2], o.offset_at(spot))]]
            for o in case.objects}


def object_starts(case: Case, world: WorldMap, seed: int) -> dict[str, tuple[float, float, float, float]]:
    """Each present object's start: x, y, z (`ObjectSpec.rest_z`) and yaw in radians. Of several spots it gets one that
    leaves each other object one; then its offset and its jitter, drawn again, up to 50 times, near another at its
    height."""
    rng = np.random.default_rng([seed, 11])
    pick = np.random.default_rng([seed, 17])
    out: dict[str, tuple[float, float, float, float]] = {}
    drawn: dict[str, int] = {}  # its place in its own list of spots, for one placed with it (`with_spot_of`)
    present = objects_present(case, seed)
    by_name = {o.name: o for o in present}
    taken = {o.spots()[0] for o in present if len(o.spots()) == 1 and o.with_spot_of is None}  # it has no other
    ordered = _order_objects(present)
    for i, o in enumerate(ordered):
        spots, before = o.spots(), ordered[:i]
        if o.with_spot_of is not None:
            if o.with_spot_of not in drawn or len(spots) != len(by_name[o.with_spot_of].spots()):
                raise ValueError(f"object {o.name}: with_spot_of names {o.with_spot_of}, which must come before it, be "
                                 "there, and list as many spots")
            spot = spots[drawn[o.with_spot_of]]
        elif len(spots) > 1:
            later = [q.spots() for q in ordered[i + 1:] if len(q.spots()) > 1 and q.with_spot_of is None]
            free = [s for s in spots if s not in taken and _each_has_one(later, taken | {s})]
            if not free:
                raise ValueError(f"object {o.name}: no spot of its own on seed {seed}: the case's other objects need "
                                 f"its spots ({', '.join(spots)}); give it another spot")
            spot = free[int(pick.integers(len(free)))]
        else:
            spot = spots[0]
        taken.add(spot)
        drawn[o.name] = spots.index(spot)
        x0, y0, ground = (float(v) for v in world.spot(spot) + (*o.offset_at(spot), 0.0))
        if o.on_top_of is not None:
            top = by_name[o.on_top_of].zspan(out[o.on_top_of][2])[1]
            ground = top + 0.0005  # half a millimetre, so that they don't start in one another
        at = (x0, y0, ground + o.rest_z() + o.z_offset, math.radians(o.yaw))
        best = (False, -math.inf)
        for _ in range(50 if any(o.jitter) else 0):  # the first draw clear of the others, else the clearest
            dx, dy, turn = rng.uniform(-1.0, 1.0, 3) * o.jitter
            tried = (float(x0 + dx), float(y0 + dy), at[2], math.radians(o.yaw + float(turn)))
            clear = min((_gap(o, tried, q, out[q.name]) for q in before), default=math.inf)
            apart = not any(_overlap(o, tried, q, out[q.name]) for q in before)
            if (apart, clear) > best:
                best, at = (apart, clear), tried
            if apart and clear > 0.01:
                break
        if o.on_top_of is None and (hill := _hill(world, *at[:2])) > ground:  # where the jitter put it
            at = (*at[:2], hill + o.rest_z() + o.z_offset + 0.002, at[3])
        for q in before:
            if _overlap(o, at, q, out[q.name]):
                raise ValueError(f"object {o.name}: no room for it at {spot} on seed {seed}: it would start in "
                                 f"{q.name}; give one of them another spot, or an offset that sets them apart")
        out[o.name] = at
    return {o.name: out[o.name] for o in present}


def _each_has_one(lists: list[list[str]], taken: set[str]) -> bool:
    """Whether each list can have a spot of its own that is not taken (a matching, by augmenting paths)."""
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


def _level(a: ObjectSpec, at_a, b: ObjectSpec, at_b) -> bool:
    """Whether two upright objects' heights overlap."""
    (low_a, high_a), (low_b, high_b) = a.zspan(at_a[2]), b.zspan(at_b[2])
    return min(high_a, high_b) - max(low_a, low_b) > SLACK


def _gap(a: ObjectSpec, at_a, b: ObjectSpec, at_b) -> float:
    """How far apart the circles round two objects are, if they are at one height."""
    if not _level(a, at_a, b, at_b):
        return math.inf
    return (math.hypot(at_a[0] - at_b[0], at_a[1] - at_b[1])
            - 0.5 * math.hypot(*a.extent()[:2]) - 0.5 * math.hypot(*b.extent()[:2]))


def _overlap(a: ObjectSpec, at_a, b: ObjectSpec, at_b) -> bool:
    """Whether two upright objects are in one another: at one height, and no line along a side parts them."""
    if not _level(a, at_a, b, at_b):
        return False
    outlines = [_outline(a, at_a), _outline(b, at_b)]
    for outline in outlines:
        for side in np.roll(outline, -1, axis=0) - outline:
            across = np.array([-side[1], side[0]]) / np.linalg.norm(side)
            one, other = (o @ across for o in outlines)
            if min(one.max(), other.max()) - max(one.min(), other.min()) <= SLACK:
                return False
    return True


def _outline(o: ObjectSpec, at) -> np.ndarray:
    x, y, _, yaw = at
    across, along, _ = o.extent()
    if o.shape == "sphere" or len(o.size) == 2:  # round: its diameter, and its height
        turns = np.linspace(0.0, math.tau, 24, endpoint=False)
        points = 0.5 * across * np.stack([np.cos(turns), np.sin(turns)], axis=1)
    else:
        points = 0.5 * np.array([[across, along], [-across, along], [-across, -along], [across, -along]])
    c, s = math.cos(yaw), math.sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + (x, y)


def _hill(world: WorldMap, x: float, y: float) -> float:
    """The height of the place's highest ground at (x, y), its heightfields laid out as MuJoCo's are; -inf off them."""
    from ..places.schema import HeightfieldSpec

    highest = -math.inf
    for ground in map(HeightfieldSpec.model_validate, (world.extra.get("place") or {}).get("heightfields") or ()):
        grid = ground.shares()
        (x0, y0, z0), (wide, deep), (rows, cols) = ground.pos, ground.size_xy, grid.shape
        across, along = (x - (x0 - wide / 2)) / wide * (cols - 1), (y - (y0 - deep / 2)) / deep * (rows - 1)
        if 0 <= across <= cols - 1 and 0 <= along <= rows - 1:
            c, r = min(int(across), cols - 2), min(int(along), rows - 2)
            near, far = (1 - (across - c)) * grid[r:r + 2, c] + (across - c) * grid[r:r + 2, c + 1]
            share = (1 - (along - r)) * near + (along - r) * far
            highest = max(highest, z0 + float(share) * ground.max_z)
    return highest


def object_velocities(case: Case, seed: int) -> dict[str, tuple[float, float]]:
    """The velocity each present object is released with; one that is never set going is left out."""
    draws = np.random.default_rng([seed, 19]).random(len(case.objects))
    present = {o.name for o in objects_present(case, seed)}
    out = {}
    for o, u in zip(case.objects, draws):
        choices = o.velocities()
        if choices and o.name in present:
            out[o.name] = tuple(float(v) for v in choices[min(len(choices) - 1, int(u * len(choices)))])
    return out
