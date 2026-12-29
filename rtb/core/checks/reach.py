"""The leaves that ask a body to get to a place or a thing, and their progress.

For a robot, its hand or a mover it is the share gone of the way at its start, to where the target is now and along the
map between rooms (`WorldMap.travel_m`). For an object it is the mean of reaching it (1 once handled), carrying it, and
placing it (1 while the leaf holds). A step already true at the start is left out."""

from __future__ import annotations

import math

import numpy as np

from .leaves import Check, length
from .trackers import touch_for

EPS_M = 0.05  # a body has moved, and a way is a way, from this far


class _Reach(Check):
    graded = True

    def __init__(self, world, mover, ctx):
        self.world, self.mover = world, mover
        ctx = ctx if ctx is not None else {}
        self.is_object = mover in ctx.get("objects", {})
        self.touch = touch_for(ctx)
        self.start: np.ndarray | None = None
        self.carriers: dict[str, np.ndarray] = {}  # where the robot and its hand started
        self.touched_at_start = False

    def remaining(self, s, p) -> float:  # pragma: no cover - interface
        """How far a body at `p` is from this leaf holding, with the target where it is in `s`."""
        raise NotImplementedError

    def gap_remaining(self, s, p, a: str, b: str, d: float, xy: bool) -> float:
        """How far past `d` the gap from a body at `p`, in `a`'s stead, to `b` is, the way across a floor being the
        map's."""
        h = self.world.travel_m(p, s.pos[b]) - s.radius.get(a, 0.0) - s.radius.get(b, 0.0)
        v = 0.0
        if not xy and a in s.zspan and b in s.zspan:
            (alo, ahi), (blo, bhi) = s.zspan[a], s.zspan[b]
            v = max(0.0, blo - ahi, alo - bhi)
        return max(0.0, (v if h <= 0.0 else math.hypot(h, v)) - d)

    def _baseline(self, s):
        self.start = np.array(s.pos[self.mover], dtype=float)
        if self.is_object:
            self.carriers = {n: np.array(s.pos[n], dtype=float) for n in self.touch.carriers if n in s.pos}
            self.touched_at_start = self.mover in self.touch.touched

    def _open(self, s):
        if not self.is_object:
            return self._distance(s, self.start, s.pos[self.mover])
        steps = [] if self.touched_at_start else [self._reach(s)]
        return (sum(steps) + self._distance(s, self.start, s.pos[self.mover])) / (len(steps) + 2)  # carry; placed is 0

    def _distance(self, s, start, now) -> float:
        before = self.remaining(s, start)
        if before <= EPS_M:
            return 0.0
        return 1.0 - min(1.0, self.remaining(s, now) / before)

    def _reach(self, s) -> float:
        if self.mover in self.touch.handled:
            return 1.0
        here = s.pos[self.mover]

        def gap(p, who):
            return max(0.0, self.world.travel_m(p, here) - s.radius.get(who, 0.0))

        before = min((gap(p, who) for who, p in self.carriers.items()), default=0.0)
        if before <= EPS_M:
            return 0.0
        return 0.5 - 0.5 * min(1.0, min(gap(s.pos[who], who) for who in self.carriers) / before)


class _Inside(_Reach):
    """True while `entity` is inside `region`, and in the height band `z` where given. With `with_offset` the region
    moves by the entity's start offset: each side of a race has a goal as far from its start."""

    op = "inside"
    names = ("entity",)

    def __init__(self, world, entity, region, z=None, with_offset=False, ctx=None):
        super().__init__(world, entity, ctx)
        self.entity, self.name, self.region = entity, region, world.region(region)
        offsets = None if ctx is None else ctx.get("offsets")
        if with_offset and offsets is not None:
            if entity not in offsets:
                raise ValueError(f"inside: with_offset moves the region by a robot's start offset, and {entity!r} is "
                                 f"no robot of the case ({sorted(offsets)})")
            self.region = self.region.moved(*offsets[entity])
        self.z = None if z is None else (float(z[0]), float(z[1]))
        if self.z is not None and not self.z[0] <= self.z[1]:
            raise ValueError(f"inside: z band {z!r} must be [lo, hi] with lo <= hi")

    def _eval(self, s):
        p = s.pos[self.entity]
        if self.z is not None and not (len(p) > 2 and self.z[0] <= float(p[2]) <= self.z[1]):
            return False
        return self.region.contains(p)

    def remaining(self, s, p):
        return self.world.travel_m(p, self.region, self.z)

    def margin(self, s):
        p, lo, hi = np.asarray(s.pos[self.entity], dtype=float), self.region.lo(), self.region.hi()
        past = np.maximum(lo[:2] - p[:2], p[:2] - hi[:2])  # how far beyond its sides, across and along
        across = -float(past.max() if past.max() <= 0.0 else np.linalg.norm(np.maximum(0.0, past)))
        if len(p) < 3:
            return across if self.z is None else min(across, -1.0)
        low, high = self.z or (-math.inf, math.inf)
        return float(min(across, p[2] - max(lo[2], low), min(hi[2], high) - p[2]))

    def label(self):
        return f"inside({self.entity},{self.name})"

    def need(self):
        return f"{self.entity} inside {self.name}" + (f", {self.z[0]:g} to {self.z[1]:g} m up" if self.z else "")

    def reached(self, margin):
        return f"{length(abs(margin))} {'inside' if margin >= 0 else 'outside'}"


class _Near(_Reach):
    """True while the surface gap between `a` and `b` is at most `d`; with `xy`, across only."""

    op = "near"
    names = ("a", "b")

    def __init__(self, world, a, b, d, xy=False, ctx=None):
        super().__init__(world, a, ctx)
        self.a, self.b, self.d, self.xy = a, b, float(d), bool(xy)

    def _eval(self, s):
        return self.margin(s) >= 0.0

    def remaining(self, s, p):
        return self.gap_remaining(s, p, self.a, self.b, self.d, self.xy)

    def margin(self, s):
        return self.d - (s.gap_xy(self.a, self.b) if self.xy else s.gap(self.a, self.b))

    def label(self):
        return f"near({self.a},{self.b}<={self.d:g})"

    def need(self):
        return f"{self.a} within {self.d:g} m of {self.b}"

    def reached(self, margin):
        return f"{length(self.d - margin)} away"


class _Relative(_Reach):
    """True while `pos[a][axis] - pos[b][axis]` lies within `[min_m, max_m]`."""

    op = "relative"
    names = ("a", "b")

    _AXES = {"x": 0, "y": 1, "z": 2, 0: 0, 1: 1, 2: 2}

    def __init__(self, world, a, b, axis="x", min_m=None, max_m=None, ctx=None):
        super().__init__(world, a, ctx)
        if axis not in self._AXES:
            raise ValueError(f"relative: axis must be 'x', 'y', or 'z', got {axis!r}")
        if min_m is None and max_m is None:
            raise ValueError("relative: provide at least one of `min_m` or `max_m`")
        self.a, self.b, self.axis = a, b, self._AXES[axis]
        self.min_m = -math.inf if min_m is None else float(min_m)
        self.max_m = math.inf if max_m is None else float(max_m)

    def _eval(self, s):
        return self.margin(s) >= 0.0

    def _apart(self, s, p) -> float:
        return float(p[self.axis]) - float(s.pos[self.b][self.axis])

    def remaining(self, s, p):
        apart = self._apart(s, p)
        return max(0.0, self.min_m - apart, apart - self.max_m)

    def margin(self, s):
        apart = self._apart(s, s.pos[self.a])
        return min(apart - self.min_m, self.max_m - apart)

    def label(self):
        asked = [f"{sign}{m:g}" for sign, m in ((">=", self.min_m), ("<=", self.max_m)) if math.isfinite(m)]
        return f"relative({self.a}-{self.b}.{'xyz'[self.axis]}{','.join(asked)})"

    def reached(self, margin):
        return f"off by {-margin:.3g}"


class _Meets(_Reach):
    """Of two bodies that are to touch."""

    def __init__(self, world, mover, other, ctx):
        super().__init__(world, mover, ctx)
        self.other = other

    def remaining(self, s, p):
        return self.gap_remaining(s, p, self.mover, self.other, 0.0, False)

    def margin(self, s):
        return 1.0 if self._eval(s) else -max(s.gap(self.mover, self.other), 1e-4)

    def label(self):
        return f"{self.op}({self.mover},{self.other})"


class _Contact(_Meets):
    op = "contact"
    names = ("a", "b")

    def __init__(self, world, a, b, ctx=None):
        super().__init__(world, a, b, ctx)
        self.a, self.b = a, b

    def _eval(self, s):
        return s.touching(self.a, self.b)

    def need(self):
        return f"{self.a} touching {self.b}"

    def reached(self, margin):
        return "touching" if margin >= 0 else f"{length(-margin)} away"


def touches(s, by: str, entity: str) -> bool:
    """By its gripper, or by its body where the engine reports no gripper contacts."""
    held = s.extra.get("gripper_contacts", {}).get(by)
    return s.touching(by, entity) if held is None else entity in held


def holds(s, by: str, entity: str) -> bool:
    """Whether the robot alone holds the object: nothing static bears it, directly or through a stack."""
    return touches(s, by, entity) and not s.object(entity, "touching_static")


class _Held(_Meets):
    """True while the robot `by` holds `entity`. Its progress has two steps: coming up to it, then taking its weight."""

    op = "held"
    names = ("by", "entity")

    def __init__(self, world, by, entity, ctx=None):
        super().__init__(world, by, entity, ctx)
        self.by, self.entity = by, entity

    def _eval(self, s):
        return holds(s, self.by, self.entity)

    def _open(self, s):
        return 0.5 if touches(s, self.by, self.entity) else 0.5 * super()._open(s)

    def need(self):
        return f"{self.by} holding {self.entity}"

    def reached(self, margin):
        return "holding it" if margin >= 0 else f"{length(-margin)} away"


class _OnTop(_Reach):
    """True while `entity` sits on `base`: within `xy_m` across, and `height` above it, give or take `z_m`."""

    op = "on_top"
    names = ("entity", "base")

    def __init__(self, world, entity, base, height, xy_m=0.012, z_m=0.006, ctx=None):
        super().__init__(world, entity, ctx)
        self.entity, self.base = entity, base
        self.height, self.xy_m, self.z_m = float(height), float(xy_m), float(z_m)

    def _eval(self, s):
        return self.margin(s) >= 0.0

    def remaining(self, s, p):
        base = np.asarray(s.pos[self.base], dtype=float)
        return self.world.travel_m(p[:2], base) + abs(float(p[2]) - (float(base[2]) + self.height))

    def margin(self, s):
        d = np.asarray(s.pos[self.entity], float) - np.asarray(s.pos[self.base], float)
        return float(min(self.xy_m - float(np.hypot(d[0], d[1])), self.z_m - abs(float(d[2]) - self.height)))

    def label(self):
        return f"on_top({self.entity},{self.base})"

    def reached(self, margin):
        return f"off by {-margin:.3g}"
