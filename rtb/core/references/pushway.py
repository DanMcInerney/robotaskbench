"""The push reference's way for its box (rtb/core/references/push.py): legs across the floor that keep the box off walls
and furniture, each pushed from a standing point the robot fits at.

A box pushed straight at its goal, the way each tier-1 Push case's box goes, can meet what is in the way: a bollard on
a kerb, a planter, a wall it is pushed along. And where the box lies beside a wall or a bench, the robot cannot stand
behind it on the line to the goal. So the way is worked out on the floor as a grid (`Floor`, CELL_M a cell): where the
box's centre keeps `box_m` from every footprint (its half diagonal and a margin: it turns as it is pushed), where the
robot's centre keeps `robot_m` (its radius and a margin), and how many cells each free cell of the box's is from the
goal, with the neighbour each steps down to. A floor is worked out once a process, for its layout, its clearances and
its goal (`floor_for`), before the episode's first step: the reference asks for its way each time it sets out, on the
world's thread, and that only reads it (a few ms).

`way` is the box's way from where it lies: the goal alone where the straight line keeps clear of every footprint and
the robot can stand behind the box on it (each tier-1 case's, so its reference pushes as it always did); else down the
grid's steps to the goal, pulled straight into legs that keep clear, as few as it can. Where the robot cannot stand
behind the box for the first of them, the box is first pushed a short way (`NUDGE_M`) from a side the robot fits at, to
a place from which the rest can be pushed: the places of every such side and length are weighed by their length to the
goal, and the shortest whose first leg the robot can stand behind is taken. A goal the box cannot reach (it lies by a
wall) gives way to the free cell nearest it. None of this reads the engine: the layout's footprints
(rtb/core/footprints.py) and the map.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from ..footprints import Footprints, obstacle_polygons

CELL_M = 0.1  # the floor's grid
Z_RANGE = (0.02, 0.6)  # what the box (0.45 m tall) and the robot behind it could hit: a table's top is above both
NUDGE_M = (0.5, 0.8)  # how far a box is first pushed from a side the robot fits at, where it fits behind none on its way
NUDGES = 16  # the sides tried, evenly round the box
SAMPLE_M = 0.05  # a straight leg is tried on the grid at points this far apart
EXACT_EACH = 8  # legs the grid passes are tried exactly this many at a time, the longest first
ASIDE_M = 0.3  # a box lying nearer a wall than its clearance sets out for the free cell nearest it within this

_AROUND = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


@dataclass(frozen=True, eq=False)
class Floor:
    """The floor as a grid of CELL_M cells from `lo` (the corner of cell (0, 0)): `box`, where the box's centre keeps
    its clearance; `robot`, where the robot's does; `steps`, each box cell's count of cells to the goal (-1: none);
    `down`, the cell (a flat index) each steps down to, the neighbour one step nearer that lies nearest the goal (-1 at
    the goal's and where none leads); `end`, where the box's way ends: the goal, or the free cell nearest it where the
    box cannot reach it."""

    lo: np.ndarray
    box: np.ndarray
    robot: np.ndarray
    steps: np.ndarray
    down: np.ndarray
    end: np.ndarray
    solids: Footprints  # the footprints themselves, for a leg's exact clearance

    def cells(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """The cell (i, j) of each point (an Nx2 array), clipped to the grid, and whether it lies on it."""
        ij = np.floor((np.asarray(pts, float)[..., :2] - self.lo) / CELL_M).astype(int)
        shape = np.array(self.box.shape)
        inside = (ij >= 0).all(-1) & (ij < shape).all(-1)
        return np.clip(ij, 0, shape - 1), inside

    def centre(self, flat: int) -> np.ndarray:
        return self.lo + (np.array(np.unravel_index(flat, self.box.shape), float) + 0.5) * CELL_M

    def box_sees(self, a, pts) -> np.ndarray:
        """Whether the box's centre fits all along the straight line from a to each of pts (an Nx2 array), on the
        grid."""
        a, pts = np.asarray(a, float)[:2], np.asarray(pts, float).reshape(-1, 2)
        far = float(np.linalg.norm(pts - a, axis=1).max(initial=0.0))
        t = np.linspace(0.0, 1.0, max(2, int(math.ceil(far / SAMPLE_M)) + 1))
        ij, inside = self.cells(a + t[None, :, None] * (pts - a)[:, None, :])
        return (inside & self.box[ij[..., 0], ij[..., 1]]).all(1)

    def stands(self, pts) -> np.ndarray:
        """Whether the robot's centre fits at each of pts (an Nx2 array), on the grid."""
        ij, inside = self.cells(np.asarray(pts, float).reshape(-1, 2))
        return inside & self.robot[ij[:, 0], ij[:, 1]]

    def steps_at(self, pts) -> np.ndarray:
        ij, inside = self.cells(np.asarray(pts, float).reshape(-1, 2))
        return np.where(inside, self.steps[ij[:, 0], ij[:, 1]], -1)


_FLOORS: dict[tuple, Floor] = {}  # `floor_for`'s, by layout, clearances and goal


def floor_for(case, world, goal, box_m: float, robot_m: float) -> Floor:
    """The floor of the case's world for a box keeping `box_m` and a robot keeping `robot_m`, its steps counted to the
    goal (x, y): once a process for each (footprints.py's own, and 50 to 300 ms of grid on a Spark)."""
    goal = np.asarray(goal, float)[:2]
    key = (json.dumps(world.extra.get("layout"), sort_keys=True), case.options.get("furniture", True),
           float(box_m), float(robot_m), *(float(v) for v in goal))
    floor = _FLOORS.get(key)
    if floor is None:
        floor = _FLOORS[key] = _floor(Footprints(obstacle_polygons(case, world, z_range=Z_RANGE)), goal, box_m,
                                      robot_m)
    return floor


def _floor(solids: Footprints, goal: np.ndarray, box_m: float, robot_m: float) -> Floor:
    lo = np.floor(solids.lo.min(0) / CELL_M) * CELL_M
    hi = np.ceil(solids.hi.max(0) / CELL_M) * CELL_M
    shape = tuple(int(round(n)) for n in (hi - lo) / CELL_M)
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    centres = lo + (np.stack([ii.ravel(), jj.ravel()], 1) + 0.5) * CELL_M
    box = solids.free_each(centres, box_m)
    # a centre keeps the larger clearance only where it keeps the smaller: the robot's is asked where the box's leaves
    # it open (where the box's fits, keeping more; where it does not, keeping less)
    robot, ask = box.copy(), box if robot_m > box_m else ~box
    robot[ask] = solids.free_each(centres[ask], robot_m)
    box, robot = box.reshape(shape), robot.reshape(shape)
    near = np.linalg.norm(centres - goal, axis=1).reshape(shape)  # each cell's centre's distance to the goal
    gi, gj = np.clip(np.floor((goal - lo) / CELL_M).astype(int), 0, np.array(shape) - 1)
    if box[gi, gj]:
        start, end = np.zeros(shape, bool), goal
        start[gi, gj] = True
    else:  # a goal by a wall: the way ends at the free cell nearest it
        d = np.where(box, near, np.inf)
        start = d <= d.min() + 1e-9
        end = centres[int(np.argmin(d))] if np.isfinite(d.min()) else goal
    steps = _count(box, start)
    return Floor(lo, box, robot, steps, _down(steps, near), np.asarray(end, float), solids)


def _count(free: np.ndarray, start: np.ndarray, until: tuple | None = None) -> np.ndarray:
    """Each free cell's count of steps (to any of its 8 neighbours) to a `start` cell, -1 where none leads; with
    `until` (a cell), only as far as the count reaches it."""
    steps = np.full(free.shape, -1, np.int32)
    front, n = start & free, 0
    while front.any() and (until is None or steps[until] < 0):
        steps[front] = n
        grown = front.copy()
        for di, dj in _AROUND:
            grown[_part(di, free.shape[0]), _part(dj, free.shape[1])] |= \
                front[_part(-di, free.shape[0]), _part(-dj, free.shape[1])]
        front = grown & free & (steps < 0)
        n += 1
    return steps


def _part(d: int, n: int) -> slice:
    """The cells of an axis of n whose neighbour d along it is on the grid: with `_part(-d, n)`, the neighbours."""
    return slice(max(0, d), n + min(0, d))


def _down(steps: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Each cell's step down (`Floor.down`): of its neighbours one step nearer the goal, the one nearest it, the first
    of `_AROUND` where two are as near."""
    down = np.full(steps.shape, -1, np.int64)
    best = np.full(steps.shape, np.inf)
    flat = np.arange(steps.size).reshape(steps.shape)
    for di, dj in _AROUND:
        me = (_part(-di, steps.shape[0]), _part(-dj, steps.shape[1]))  # the cells with a neighbour (di, dj) away
        it = (_part(di, steps.shape[0]), _part(dj, steps.shape[1]))  # those neighbours
        better = (steps[me] > 0) & (steps[it] == steps[me] - 1) & (near[it] < best[me])
        best[me] = np.where(better, near[it], best[me])
        down[me] = np.where(better, flat[it], down[me])
    return down


def _descent(floor: Floor, p: np.ndarray) -> list[np.ndarray]:
    """The cells' centres from p's cell down the steps to the goal's. Where p's cell has none (the box lies nearer a
    wall than its clearance), from the cell with steps nearest p, within ASIDE_M of it, that cell first; empty where
    there is none."""
    (i, j), inside = (a[0] for a in floor.cells(p[None, :]))
    out = []
    if not inside or floor.steps[i, j] < 0:
        r = int(math.ceil(ASIDE_M / CELL_M))
        ii, jj = np.meshgrid(np.arange(i - r, i + r + 1), np.arange(j - r, j + r + 1), indexing="ij")
        ok = (ii >= 0) & (jj >= 0) & (ii < floor.box.shape[0]) & (jj < floor.box.shape[1])
        ii, jj = ii[ok], jj[ok]
        ok = floor.steps[ii, jj] >= 0
        if not ok.any():
            return []
        d = np.linalg.norm(floor.lo + (np.stack([ii[ok], jj[ok]], 1) + 0.5) * CELL_M - p, axis=1)
        if d.min() > ASIDE_M:
            return []
        i, j = int(ii[ok][np.argmin(d)]), int(jj[ok][np.argmin(d)])
        out.append(floor.centre(int(np.ravel_multi_index((i, j), floor.box.shape))))
    at = int(np.ravel_multi_index((i, j), floor.box.shape))
    while (at := int(floor.down.flat[at])) >= 0:
        out.append(floor.centre(at))
    return out


def _farthest(floor: Floor, a: np.ndarray, pts: np.ndarray, box_m: float) -> int:
    """The index of the farthest along of pts that the box reaches from a in a straight line keeping `box_m` from every
    footprint (on the grid, then exactly, EXACT_EACH at a time), or -1 where none."""
    seen = np.flatnonzero(floor.box_sees(a, pts))[::-1]
    for k in range(0, len(seen), EXACT_EACH):
        some = seen[k:k + EXACT_EACH]
        ok = floor.solids.clear_each(np.repeat(a[None, :], len(some), 0), pts[some], box_m)
        if ok.any():
            return int(some[int(np.argmax(ok))])
    return -1


def _clear(floor: Floor, a: np.ndarray, b: np.ndarray, box_m: float) -> bool:
    """The box's centre keeps `box_m` from every footprint all along a to b, exactly."""
    return bool(floor.solids.clear_each(a[None, :], b[None, :], box_m)[0])


def _pulled(floor: Floor, p: np.ndarray, cells: list[np.ndarray], box_m: float) -> list[np.ndarray]:
    """The way from p down `cells` to the floor's end, pulled straight: from each corner on to the farthest of the
    cells (or the end) it reaches in a straight line that keeps clear; the corners after p, the end last."""
    pts = np.array([*cells, floor.end], float)
    out, at, k = [], p, 0
    while k < len(pts):
        far = _farthest(floor, at, pts[k:], box_m)
        k += max(far, 0)
        at = pts[k]
        out.append(at)
        k += 1
    out[-1] = floor.end
    return out


def length(p, legs) -> float:
    """The length of the way from p along `legs`."""
    pts = [np.asarray(p, float)[:2], *legs]
    return sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]))


def behind(p, to, behind_m: float) -> np.ndarray:
    """Where the robot stands to push a box at p toward `to` (each an Nx2 array, or a point): `behind_m` back from it
    on that line."""
    p, to = np.asarray(p, float), np.asarray(to, float)
    d = to - p
    return p - d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9) * behind_m


def way(floor: Floor, p, box_m: float, behind_m: float, min_m: float = 0.0) -> list[np.ndarray]:
    """The box's way from p to the floor's goal, the end of each leg in turn, the end last (the module's text), its
    first leg longer than `min_m` (a shorter one the box is at already). Where the floor gives none (the box lies where
    it does not fit, or nothing joins it to the goal), the end alone: the reference pushes straight at it, as it always
    did."""
    p = np.asarray(p, float)[:2]
    end = floor.end
    if floor.stands(behind(p, end, behind_m))[0] and _clear(floor, p, end, box_m):
        return [end]
    cells = _descent(floor, p)
    if not cells:
        return [end]
    legs = _onward(p, _pulled(floor, p, cells, box_m), min_m)
    if floor.stands(behind(p, legs[0], behind_m))[0]:
        return legs
    sides = 2.0 * math.pi * np.arange(NUDGES) / NUDGES
    reach = np.repeat(np.array(NUDGE_M, float)[None, :], NUDGES, 0).ravel()
    q = p + reach[:, None] * np.repeat(np.stack([np.cos(sides), np.sin(sides)], 1), len(NUDGE_M), 0)
    steps = floor.steps_at(q)
    fits = (steps >= 0) & floor.stands(behind(p, q, behind_m)) & floor.box_sees(p, q)
    for n in sorted(np.flatnonzero(fits), key=lambda n: reach[n] + steps[n] * CELL_M):
        if not _clear(floor, p, q[n], box_m):
            continue
        rest = _onward(q[n], _pulled(floor, q[n], _descent(floor, q[n]), box_m), min_m)
        if floor.stands(behind(q[n], rest[0], behind_m))[0]:
            return [q[n], *rest]
    return legs


def _onward(p: np.ndarray, legs: list[np.ndarray], min_m: float) -> list[np.ndarray]:
    """`legs` from the first whose end lies farther than `min_m` from p, or the last."""
    k = next((k for k, q in enumerate(legs) if float(np.linalg.norm(q - p)) > min_m), len(legs) - 1)
    return legs[k:]


def walk(floor: Floor, a, b, box, keep: float, radius: float) -> list[np.ndarray] | None:
    """The robot's way from a to b across the floor, where its centre fits (`Floor.robot`) and keeps `keep` from the
    box's centre `box`: the grid's cells from a's down to b's, pulled straight where a leg keeps the robot's `radius`
    from every footprint, exactly, and `keep` from the box; b last. None where no cells join them (a or b where the
    robot does not fit is taken from the nearest cell, within ASIDE_M, where it does)."""
    a, b, box = (np.asarray(v, float)[:2] for v in (a, b, box))
    ii, jj = np.meshgrid(np.arange(floor.box.shape[0]), np.arange(floor.box.shape[1]), indexing="ij")
    centres = floor.lo + (np.stack([ii, jj], -1) + 0.5) * CELL_M
    free = floor.robot & (np.linalg.norm(centres - box, axis=-1) > keep)
    ends = []
    for p in (a, b):
        d = np.where(free, np.linalg.norm(centres - p, axis=-1), np.inf)
        if not d.min() <= ASIDE_M + CELL_M:
            return None
        ends.append(np.unravel_index(int(np.argmin(d)), free.shape))
    start = np.zeros(free.shape, bool)
    start[ends[1]] = True
    steps = _count(free, start, until=ends[0])
    if steps[ends[0]] < 0:
        return None
    down, at = _down(steps, np.linalg.norm(centres - b, axis=-1)), int(np.ravel_multi_index(ends[0], free.shape))
    cells = []
    while (at := int(down.flat[at])) >= 0:
        cells.append(floor.centre(at))
    pts = np.array([*cells, b], float)
    out, here, k = [], a, 0
    while k < len(pts):  # from each corner on to the farthest of the cells it reaches in a straight line that keeps clear
        k += max(_walks_to(floor, free, here, pts[k:], box, keep, radius), 0)
        here = pts[k]
        out.append(here)
        k += 1
    return out


def _walks_to(floor: Floor, free: np.ndarray, a: np.ndarray, pts: np.ndarray, box: np.ndarray, keep: float,
              radius: float) -> int:
    """The index of the farthest along of pts the robot's centre reaches from a in a straight line through `free`
    cells (on the grid), keeping `radius` from every footprint and `keep` from the box's centre (exactly, EXACT_EACH
    at a time), or -1 where none."""
    far = float(np.linalg.norm(pts - a, axis=1).max(initial=0.0))
    t = np.linspace(0.0, 1.0, max(2, int(math.ceil(far / SAMPLE_M)) + 1))
    ij, inside = floor.cells(a + t[None, :, None] * (pts - a)[:, None, :])
    seen = np.flatnonzero((inside & free[ij[..., 0], ij[..., 1]]).all(1))[::-1]
    for k in range(0, len(seen), EXACT_EACH):
        some = seen[k:k + EXACT_EACH]
        ab = pts[some] - a
        s = np.clip(((box - a) @ ab.T) / np.maximum((ab * ab).sum(1), 1e-18), 0.0, 1.0)
        ok = (np.linalg.norm(box - (a + s[:, None] * ab), axis=1) >= keep) \
            & floor.solids.clear_each(np.repeat(a[None, :], len(some), 0), pts[some], radius)
        if ok.any():
            return int(some[int(np.argmax(ok))])
    return -1
