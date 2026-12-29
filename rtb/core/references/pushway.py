"""The push reference's way for its box: legs that keep it off walls and furniture, each pushed from where the robot
fits.

The floor is a grid (`Floor`), worked out once a process before the first step: the reference then only reads it, on the
world's thread. The way is the goal alone where a straight push keeps clear, else the grid's steps pulled straight.
Where the robot can't stand behind the box, the box is first pushed a short way from a side it fits at."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from ..footprints import Footprints
from ...places.solids import obstacle_polygons

CELL_M = 0.1
Z_RANGE = (0.02, 0.6)  # what the box (0.45 m tall) and the robot could hit: a table's top is above both
NUDGE_M = (0.5, 0.8)  # how far a box is first pushed aside
NUDGES = 16  # the sides tried, evenly round the box
SAMPLE_M = 0.05  # between the points at which a straight leg is tried on the grid
EXACT_EACH = 8  # legs the grid passes are tried exactly this many at a time
ASIDE_M = 0.3  # a box nearer a wall than its clearance sets out for the free cell nearest it within this

_AROUND = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]


@dataclass(frozen=True, eq=False)
class Floor:
    """CELL_M cells from `lo`. `box`, `robot`: where each one's centre keeps its clearance. `steps`: each box cell's
    count of cells to the goal, and `down` the neighbour (a flat index) it steps down to (-1: none). `end`: the goal, or
    the free cell nearest it."""

    lo: np.ndarray
    box: np.ndarray
    robot: np.ndarray
    steps: np.ndarray
    down: np.ndarray
    end: np.ndarray
    solids: Footprints  # for a leg's exact clearance

    def cells(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """The cell (i, j) of each point (an Nx2 array), clipped to the grid, and whether it lies on it."""
        ij = np.floor((np.asarray(pts, float)[..., :2] - self.lo) / CELL_M).astype(int)
        shape = np.array(self.box.shape)
        inside = (ij >= 0).all(-1) & (ij < shape).all(-1)
        return np.clip(ij, 0, shape - 1), inside

    def centre(self, flat: int) -> np.ndarray:
        return self.lo + (np.array(np.unravel_index(flat, self.box.shape), float) + 0.5) * CELL_M

    def sees(self, a: np.ndarray, pts: np.ndarray, free: np.ndarray) -> np.ndarray:
        """Whether the straight line from a to each of pts stays on `free` cells."""
        far = float(np.linalg.norm(pts - a, axis=1).max(initial=0.0))
        t = np.linspace(0.0, 1.0, max(2, int(math.ceil(far / SAMPLE_M)) + 1))
        ij, inside = self.cells(a + t[None, :, None] * (pts - a)[:, None, :])
        return (inside & free[ij[..., 0], ij[..., 1]]).all(1)

    def clear(self, a: np.ndarray, pts: np.ndarray, keep: float) -> np.ndarray:
        """Whether the straight line from a to each of pts stays `keep` from every footprint, exactly."""
        return self.solids.clear_each(np.repeat(a[None, :], len(pts), 0), pts, keep)

    def stands(self, pts) -> np.ndarray:
        ij, inside = self.cells(np.asarray(pts, float).reshape(-1, 2))
        return inside & self.robot[ij[:, 0], ij[:, 1]]

    def steps_at(self, pts) -> np.ndarray:
        ij, inside = self.cells(np.asarray(pts, float).reshape(-1, 2))
        return np.where(inside, self.steps[ij[:, 0], ij[:, 1]], -1)


_FLOORS: dict[tuple, Floor] = {}


def floor_for(case, world, goal, box_m: float, robot_m: float) -> Floor:
    """The case's floor for these clearances and `goal`: 50 to 300 ms of work, once a process."""
    goal = np.asarray(goal, float)[:2]
    key = (json.dumps(world.extra["place"], sort_keys=True), float(box_m), float(robot_m), *(float(v) for v in goal))
    floor = _FLOORS.get(key)
    if floor is None:
        floor = _FLOORS[key] = _floor(Footprints(obstacle_polygons(world, z_range=Z_RANGE)), goal, box_m,
                                      robot_m)
    return floor


def _floor(solids: Footprints, goal: np.ndarray, box_m: float, robot_m: float) -> Floor:
    lo = np.floor(solids.lo.min(0) / CELL_M) * CELL_M
    hi = np.ceil(solids.hi.max(0) / CELL_M) * CELL_M
    shape = tuple(int(round(n)) for n in (hi - lo) / CELL_M)
    ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    centres = lo + (np.stack([ii.ravel(), jj.ravel()], 1) + 0.5) * CELL_M
    box = solids.free_each(centres, box_m)
    # a centre keeps the larger clearance only where it keeps the smaller, so only the open cells are asked
    robot, ask = box.copy(), box if robot_m > box_m else ~box
    robot[ask] = solids.free_each(centres[ask], robot_m)
    box, robot = box.reshape(shape), robot.reshape(shape)
    near = np.linalg.norm(centres - goal, axis=1).reshape(shape)  # from each cell's centre to the goal
    gi, gj = np.clip(np.floor((goal - lo) / CELL_M).astype(int), 0, np.array(shape) - 1)
    if box[gi, gj]:
        start, end = np.zeros(shape, bool), goal
        start[gi, gj] = True
    else:
        d = np.where(box, near, np.inf)
        start = d <= d.min() + 1e-9
        end = centres[int(np.argmin(d))] if np.isfinite(d.min()) else goal
    steps = _count(box, start)
    return Floor(lo, box, robot, steps, _down(steps, near), np.asarray(end, float), solids)


def _count(free: np.ndarray, start: np.ndarray, until: tuple | None = None) -> np.ndarray:
    """Each free cell's count of steps to a `start` cell, -1: none. `until`: a cell to stop at."""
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
    return slice(max(0, d), n + min(0, d))


def _down(steps: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Of a cell's neighbours one step nearer the goal, the one nearest it."""
    down = np.full(steps.shape, -1, np.int64)
    best = np.full(steps.shape, np.inf)
    flat = np.arange(steps.size).reshape(steps.shape)
    for di, dj in _AROUND:
        me = (_part(-di, steps.shape[0]), _part(-dj, steps.shape[1]))  # the cells with a neighbour (di, dj) away
        it = (_part(di, steps.shape[0]), _part(dj, steps.shape[1]))
        better = (steps[me] > 0) & (steps[it] == steps[me] - 1) & (near[it] < best[me])
        best[me] = np.where(better, near[it], best[me])
        down[me] = np.where(better, flat[it], down[me])
    return down


def _descent(floor: Floor, p: np.ndarray) -> list[np.ndarray]:
    """The cells' centres from p's cell, or the nearest with steps within ASIDE_M, down to the goal's."""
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


def _pulled(floor: Floor, a: np.ndarray, pts: np.ndarray, free: np.ndarray, clear) -> list[np.ndarray]:
    """The way from a through pts, pulled straight: each time on to the farthest that it reaches in a straight line, over
    `free` cells first, then by the exact `clear(a, pts)`."""
    out = []
    while len(pts):
        k = 0  # it reaches none: the next
        seen = np.flatnonzero(floor.sees(a, pts, free))[::-1]
        for n in range(0, len(seen), EXACT_EACH):
            some = seen[n:n + EXACT_EACH]
            ok = clear(a, pts[some])
            if ok.any():
                k = int(some[int(np.argmax(ok))])
                break
        a, pts = pts[k], pts[k + 1:]
        out.append(a)
    return out


def length(p, legs) -> float:
    pts = [np.asarray(p, float)[:2], *legs]
    return sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]))


def behind(p, to, behind_m: float) -> np.ndarray:
    p, to = np.asarray(p, float), np.asarray(to, float)
    d = to - p
    return p - d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9) * behind_m


def way(floor: Floor, p, box_m: float, behind_m: float, min_m: float = 0.0) -> list[np.ndarray]:
    """The box's way from p: the end of each leg, the first longer than `min_m`. Where the floor gives none, the goal
    alone."""
    p = np.asarray(p, float)[:2]
    end = floor.end

    def onward(p, cells):
        legs = _pulled(floor, p, np.array([*cells, end], float), floor.box, lambda a, pts: floor.clear(a, pts, box_m))
        return legs[next((k for k, q in enumerate(legs) if float(np.linalg.norm(q - p)) > min_m), len(legs) - 1):]

    if floor.stands(behind(p, end, behind_m))[0] and floor.clear(p, end[None, :], box_m)[0]:
        return [end]
    cells = _descent(floor, p)
    if not cells:
        return [end]
    legs = onward(p, cells)
    if floor.stands(behind(p, legs[0], behind_m))[0]:
        return legs
    sides = 2.0 * math.pi * np.arange(NUDGES) / NUDGES
    reach = np.repeat(np.array(NUDGE_M, float)[None, :], NUDGES, 0).ravel()
    q = p + reach[:, None] * np.repeat(np.stack([np.cos(sides), np.sin(sides)], 1), len(NUDGE_M), 0)
    steps = floor.steps_at(q)
    fits = (steps >= 0) & floor.stands(behind(p, q, behind_m)) & floor.sees(p, q, floor.box)
    for n in sorted(np.flatnonzero(fits), key=lambda n: reach[n] + steps[n] * CELL_M):
        if not floor.clear(p, q[n][None, :], box_m)[0]:
            continue
        rest = onward(q[n], _descent(floor, q[n]))
        if floor.stands(behind(q[n], rest[0], behind_m))[0]:
            return [q[n], *rest]
    return legs


def walk(floor: Floor, a, b, box, keep: float, radius: float) -> list[np.ndarray] | None:
    """The robot's way from a to b, `keep` from the box's centre and `radius` from every footprint, or None."""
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

    def clear(a, pts):
        ab = pts - a
        s = np.clip(((box - a) @ ab.T) / np.maximum((ab * ab).sum(1), 1e-18), 0.0, 1.0)
        return (np.linalg.norm(box - (a + s[:, None] * ab), axis=1) >= keep) & floor.clear(a, pts, radius)

    return _pulled(floor, a, np.array([*cells, b], float), free, clear)
