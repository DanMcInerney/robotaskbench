"""What a robot or person could hit, as convex polygons on the floor (rtb/places/solids.py), and how far it is."""

from __future__ import annotations

import math

import numpy as np

# `_each` may differ from `segment_polygon_distance` in the last bits: this close to `keep`, that one is asked.
EACH_MARGIN_M = 1e-6
EACH_POINTS = 32  # tested at once


def convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain."""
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
    """0 if they touch or overlap."""
    n = len(poly)
    if n == 0:
        return math.inf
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
    """Convex footprints. A test skips those whose bounding box is more than `keep` from the segment's."""

    def __init__(self, polys: list[np.ndarray]):
        self.polys = polys
        self.lo = np.array([q.min(0) for q in polys], float).reshape(-1, 2)
        self.hi = np.array([q.max(0) for q in polys], float).reshape(-1, 2)
        # every edge, footprint after footprint, as `segment_polygon_distance` walks them
        n = np.array([len(q) for q in polys], int)
        self._c = np.concatenate([np.asarray(q, float) for q in polys] or [np.zeros((0, 2))]).reshape(-1, 2)
        self._d = np.concatenate([np.roll(np.asarray(q, float), -1, 0) for q in polys] or [np.zeros((0, 2))])
        self._of = np.repeat(np.arange(len(polys)), n)  # each edge's footprint
        self._ring = n >= 3  # those `_inside_convex` asks about

    def _near(self, a, b, keep) -> list[np.ndarray]:
        lo, hi = np.minimum(a, b) - keep, np.maximum(a, b) + keep
        m = (self.lo[:, 0] <= hi[0]) & (self.hi[:, 0] >= lo[0]) & (self.lo[:, 1] <= hi[1]) & (self.hi[:, 1] >= lo[1])
        return [self.polys[i] for i in np.flatnonzero(m)]

    def clear(self, a, b, keep) -> bool:
        return all(segment_polygon_distance(a, b, q) >= keep for q in self._near(a, b, keep))

    def free(self, p, keep) -> bool:
        return min((segment_polygon_distance(p, p, q) for q in self._near(p, p, keep)), default=9.0) > keep

    def clear_each(self, a, b, keep) -> np.ndarray:
        """`clear` of each segment a[i] b[i], with the same answers."""
        a_arr = np.asarray(a, float).reshape(-1, 2)
        b_arr = np.asarray(b, float).reshape(-1, 2)
        if not len(a_arr):
            return np.zeros(0, bool)
        return self._each(a_arr, b_arr, keep, False)

    def free_each(self, p, keep) -> np.ndarray:
        """`free` of each point p[i], with the same answers."""
        p = np.asarray(p, float).reshape(-1, 2)
        return np.concatenate([self._each(p[i:i + EACH_POINTS], None, keep, True)
                               for i in range(0, len(p), EACH_POINTS)] or [np.zeros(0, bool)])

    def _each(self, a, b, keep, free) -> np.ndarray:
        """`free` of each point a[i] (b None), or `clear` of each segment a[i] b[i]."""
        b_ = a if b is None else b
        lo, hi = np.minimum(a, b_) - keep, np.maximum(a, b_) + keep  # `_near`'s boxes
        some = np.flatnonzero((self.lo[:, 0] <= hi[:, 0].max()) & (self.hi[:, 0] >= lo[:, 0].min())
                              & (self.lo[:, 1] <= hi[:, 1].max()) & (self.hi[:, 1] >= lo[:, 1].min()))
        none = 9.0 > keep if free else True  # with no footprint near, as `free` and `clear` answer
        if not len(some):
            return np.full(len(a), none)
        near = ((self.lo[some, 0] <= hi[:, 0, None]) & (self.hi[some, 0] >= lo[:, 0, None])
                & (self.lo[some, 1] <= hi[:, 1, None]) & (self.hi[some, 1] >= lo[:, 1, None]))  # segment x footprint
        mine = np.zeros(len(self.polys), bool)
        mine[some] = True
        e = np.flatnonzero(mine[self._of])  # their edges
        starts = np.searchsorted(self._of[e], some)
        cx, cy, dx, dy = self._c[e, 0], self._c[e, 1], self._d[e, 0], self._d[e, 1]
        ax, ay = a[:, 0, None], a[:, 1, None]
        ends = [(dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)]  # `_inside_convex`'s cr for a
        if b is None:  # a point crosses no edge, and is no farther from one than from its ends
            zero = np.zeros((len(a), len(some)), bool)
            dist = _pt_seg_each(ax, ay, cx, cy, dx, dy)
        else:
            bx, by = b[:, 0, None], b[:, 1, None]
            o1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)  # `_segments_cross`'s o1
            o2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
            ends.append((dx - cx) * (by - cy) - (dy - cy) * (bx - cx))  # its o4, and b's cr
            zero = np.logical_or.reduceat((o1 * o2 < 0) & (ends[0] * ends[1] < 0), starts, axis=1)
            dist = np.minimum(np.minimum(_pt_seg_each(cx, cy, ax, ay, bx, by), _pt_seg_each(dx, dy, ax, ay, bx, by)),
                              np.minimum(_pt_seg_each(ax, ay, cx, cy, dx, dy), _pt_seg_each(bx, by, cx, cy, dx, dy)))
        for cr in ends:  # an end inside a footprint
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
