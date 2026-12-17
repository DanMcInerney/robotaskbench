"""Floor footprints of a layout world, and 2-D distances to them: what a robot or person could hit.

`obstacle_polygons` reads the layout (rtb/core/layout.py) and its models' collision shapes, with numpy only, so the
map's tests and the coverage and track references can ask where the obstacles stand without an engine. A per-seed thing
keeps every place it may take, so a spot or an edge stays clear of all of them. A layout's footprints, at every height,
are worked out once in a process (`_every_footprint`, by the layout's text and whether it has its furniture: the
office's 681 collision hulls take 78 ms) and each ask takes those its heights meet, the same arrays, read-only: a
chain's later task's reference asks as it is given its task, on the world's thread in a run in process. `segment_polygon_distance` is the
distance from a segment to one convex footprint; `Footprints` indexes footprints for the questions a reference asks
every tick, one at a time or many in arrays (`clear_each`, `free_each`), with the same answers.
"""

from __future__ import annotations

import json
import math

import numpy as np

from .case import Case
from .layout import fixture_boxes, wall_boxes
from .world import WorldMap
from .world_layout import asset_shapes, layout_of, resolved_placements

# `Footprints.clear_each` and `free_each`: their distances differ from `segment_polygon_distance`'s in the last bits,
# far less than this, so one this close to `keep` is measured again by it; and the points they test at once.
EACH_MARGIN_M = 1e-6
EACH_POINTS = 32


def obstacle_polygons(case: Case, world: WorldMap, z_range=(0.02, 2.0)) -> list[np.ndarray]:
    """Floor footprints (convex polygons, Nx2, read-only) of everything a robot or person could hit between z_range:
    walls, glass, fixtures and model shapes. For map tests: spots and edges must keep clear of these."""
    lo, hi = z_range
    return [poly for poly, bottom, top in _every_footprint(world, case.options.get("furniture", True))
            if top > lo and bottom < hi]


_EVERY: dict[tuple[str, bool], list[tuple[np.ndarray, float, float]]] = {}  # `_every_footprint`'s, by layout


def _every_footprint(world: WorldMap, furniture: bool) -> list[tuple[np.ndarray, float, float]]:
    """Every footprint of the world's layout, with or without its furniture, each with the bottom and top of what
    casts it: once a process for each layout (the module's text)."""
    key = (json.dumps(world.extra.get("layout"), sort_keys=True), furniture)
    every = _EVERY.get(key)
    if every is None:
        every = _EVERY[key] = _footprints(world, furniture)
    return every


def _footprints(world: WorldMap, furniture: bool) -> list[tuple[np.ndarray, float, float]]:
    layout = layout_of(world)
    out: list[tuple[np.ndarray, float, float]] = []

    def kept(poly: np.ndarray, bottom: float, top: float) -> None:
        poly.setflags(write=False)  # shared by every ask: none may move it
        out.append((poly, bottom, top))

    def box_poly(cx, cy, hx, hy, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[cx + c * dx - s * dy, cy + s * dx + c * dy]
                         for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))])

    boxes = [b for b in wall_boxes(layout) if b.collide]
    if furniture:
        boxes += [b for b in fixture_boxes(layout) if b.collide]
    for b in boxes:
        kept(box_poly(b.centre[0], b.centre[1], b.half[0], b.half[1], b.yaw), b.centre[2] - b.half[2],
             b.centre[2] + b.half[2])
    if not furniture:
        return out
    places, _ = resolved_placements(layout)
    for p in places:
        shapes = asset_shapes(p.asset)
        mode = shapes["collision"]["mode"]
        sx, sy, sz = (v * p.scale for v in shapes["bbox"])
        if mode == "box":
            kept(box_poly(p.x, p.y, sx / 2, sy / 2, p.yaw), p.z, p.z + sz)
        elif mode == "hulls":
            c, s = math.cos(p.yaw), math.sin(p.yaw)
            for hull in shapes["collision"]["hulls"]:
                v = np.asarray(hull, float) * p.scale
                xy = np.stack([p.x + c * v[:, 0] - s * v[:, 1], p.y + s * v[:, 0] + c * v[:, 1]], axis=1)
                kept(_convex_hull(xy), p.z + v[:, 2].min(), p.z + v[:, 2].max())
    return out


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain, for 2D footprints."""
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def segment_polygon_distance(a: np.ndarray, b: np.ndarray, poly: np.ndarray) -> float:
    """Distance from segment ab to a convex polygon (0 if they touch or overlap)."""
    n = len(poly)
    if n == 0:
        return math.inf
    # inside test for the segment's ends
    for p in (a, b):
        if n >= 3 and _inside_convex(p, poly):
            return 0.0
    best = math.inf
    for i in range(n):
        c, d = poly[i], poly[(i + 1) % n] if n > 1 else poly[i]
        if _segments_cross(a, b, c, d):
            return 0.0
        best = min(best, _pt_seg(c, a, b), _pt_seg(d, a, b), _pt_seg(a, c, d), _pt_seg(b, c, d))
    return best


def _inside_convex(p, poly) -> bool:
    sign = 0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cr = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if abs(cr) < 1e-12:
            continue
        if sign == 0:
            sign = 1 if cr > 0 else -1
        elif (cr > 0) != (sign > 0):
            return False
    return True


def _pt_seg(p, a, b) -> float:
    ab = b - a
    L = float(ab @ ab)
    if L < 1e-18:
        return float(np.linalg.norm(p - a))
    t = min(1.0, max(0.0, float((p - a) @ ab) / L))
    return float(np.linalg.norm(p - (a + t * ab)))


def _pt_seg_each(px, py, ax, ay, bx, by) -> np.ndarray:
    """`_pt_seg` over arrays of coordinates (broadcast): the same but for the last bits."""
    abx, aby = bx - ax, by - ay
    length = abx * abx + aby * aby
    short = length < 1e-18
    t = np.where(short, 0.0, np.clip(((px - ax) * abx + (py - ay) * aby) / np.where(short, 1.0, length), 0.0, 1.0))
    return np.hypot(px - (ax + t * abx), py - (ay + t * aby))


def _segments_cross(a, b, c, d) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


class Footprints:
    """Obstacle footprints (convex polygons) with their bounding boxes. A distance test skips every footprint whose box
    lies more than `keep` from the segment's: that footprint is farther than `keep` too, so the answer is the same."""

    def __init__(self, polys: list[np.ndarray]):
        self.polys = polys
        self.lo = np.array([q.min(0) for q in polys], float).reshape(-1, 2)
        self.hi = np.array([q.max(0) for q in polys], float).reshape(-1, 2)
        # every footprint's edges, footprint after footprint, as `segment_polygon_distance` walks them
        n = np.array([len(q) for q in polys], int)
        self._c = np.concatenate([np.asarray(q, float) for q in polys] or [np.zeros((0, 2))]).reshape(-1, 2)
        self._d = np.concatenate([np.roll(np.asarray(q, float), -1, 0) for q in polys] or [np.zeros((0, 2))])
        self._of = np.repeat(np.arange(len(polys)), n)  # the footprint of each edge
        self._ring = n >= 3  # the footprints `_inside_convex` asks about

    def _near(self, a, b, keep) -> list[np.ndarray]:
        lo, hi = np.minimum(a, b) - keep, np.maximum(a, b) + keep
        m = (self.lo[:, 0] <= hi[0]) & (self.hi[:, 0] >= lo[0]) & (self.lo[:, 1] <= hi[1]) & (self.hi[:, 1] >= lo[1])
        return [self.polys[i] for i in np.flatnonzero(m)]

    def clear(self, a, b, keep) -> bool:
        """Every footprint at least `keep` from segment ab."""
        return all(segment_polygon_distance(a, b, q) >= keep for q in self._near(a, b, keep))

    def free(self, p, keep) -> bool:
        """Every footprint more than `keep` from point p."""
        return min((segment_polygon_distance(p, p, q) for q in self._near(p, p, keep)), default=9.0) > keep

    def clear_each(self, a, b, keep) -> np.ndarray:
        """`clear` of each segment a[i] b[i] (two Nx2 arrays): the same answers, in one pass of array arithmetic."""
        a_arr = np.asarray(a, float).reshape(-1, 2)
        b_arr = np.asarray(b, float).reshape(-1, 2)
        if not len(a_arr):
            return np.zeros(0, bool)
        return self._each(a_arr, b_arr, keep, False)

    def free_each(self, p, keep) -> np.ndarray:
        """`free` of each point p[i] (an Nx2 array): the same answers, in one pass of array arithmetic a run of
        `EACH_POINTS` of them."""
        p = np.asarray(p, float).reshape(-1, 2)
        return np.concatenate([self._each(p[i:i + EACH_POINTS], None, keep, True)
                               for i in range(0, len(p), EACH_POINTS)] or [np.zeros(0, bool)])

    def _each(self, a, b, keep, free) -> np.ndarray:
        """`free` of each point a[i] (b None), or `clear` of each segment a[i] b[i]. Whether an end is inside a
        footprint or the segment crosses an edge is `segment_polygon_distance`'s arithmetic, so its answer; a distance
        may differ from its in the last bits, so one within `EACH_MARGIN_M` of `keep` is asked of it."""
        b_ = a if b is None else b
        lo, hi = np.minimum(a, b_) - keep, np.maximum(a, b_) + keep  # `_near`'s boxes, each segment's
        some = np.flatnonzero((self.lo[:, 0] <= hi[:, 0].max()) & (self.hi[:, 0] >= lo[:, 0].min())
                              & (self.lo[:, 1] <= hi[:, 1].max()) & (self.hi[:, 1] >= lo[:, 1].min()))
        none = 9.0 > keep if free else True  # with no footprint near: `free`'s default distance, `clear`'s all([])
        if not len(some):
            return np.full(len(a), none)
        near = ((self.lo[some, 0] <= hi[:, 0, None]) & (self.hi[some, 0] >= lo[:, 0, None])
                & (self.lo[some, 1] <= hi[:, 1, None]) & (self.hi[some, 1] >= lo[:, 1, None]))  # segment x footprint
        mine = np.zeros(len(self.polys), bool)
        mine[some] = True
        e = np.flatnonzero(mine[self._of])  # their edges, footprint after footprint
        starts = np.searchsorted(self._of[e], some)
        cx, cy, dx, dy = self._c[e, 0], self._c[e, 1], self._d[e, 0], self._d[e, 1]
        ax, ay = a[:, 0, None], a[:, 1, None]
        ends = [(dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)]  # `_inside_convex`'s cr, a's
        if b is None:  # a point: it crosses no edge, and its distance to one is no more than to the edge's ends
            zero = np.zeros((len(a), len(some)), bool)
            dist = _pt_seg_each(ax, ay, cx, cy, dx, dy)
        else:
            bx, by = b[:, 0, None], b[:, 1, None]
            o1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)  # `_segments_cross`'s orient(a, b, c)
            o2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
            ends.append((dx - cx) * (by - cy) - (dy - cy) * (bx - cx))  # its orient(c, d, b), and b's cr
            zero = np.logical_or.reduceat((o1 * o2 < 0) & (ends[0] * ends[1] < 0), starts, axis=1)
            dist = np.minimum(np.minimum(_pt_seg_each(cx, cy, ax, ay, bx, by), _pt_seg_each(dx, dy, ax, ay, bx, by)),
                              np.minimum(_pt_seg_each(ax, ay, cx, cy, dx, dy), _pt_seg_each(bx, by, cx, cy, dx, dy)))
        for cr in ends:  # an end inside a footprint of 3 corners or more
            counted = ~(np.abs(cr) < 1e-12)
            pos = np.logical_or.reduceat(counted & (cr > 0), starts, axis=1)
            neg = np.logical_or.reduceat(counted & ~(cr > 0), starts, axis=1)
            zero |= ~(pos & neg) & self._ring[some]
        dist = np.where(zero, 0.0, np.minimum.reduceat(dist, starts, axis=1))
        ok = dist > keep if free else dist >= keep
        for i, j in zip(*np.nonzero(near & ~zero & (np.abs(dist - keep) <= EACH_MARGIN_M))):
            exact = segment_polygon_distance(a[i], b_[i], self.polys[some[j]])
            ok[i, j] = exact > keep if free else exact >= keep
        return (ok | ~near).all(1) & (near.any(1) | none)
