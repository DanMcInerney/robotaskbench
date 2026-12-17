"""The leaves that ask a body to get to a place or a thing: inside, near, contact, held and on_top, with the two
patterns that turn "how far" into progress.

**Distance**, for a robot, its hand or a mover that must get there: one minus the share of the way still to go,
`1 - remaining(now) / remaining(at its start)`, both measured to where the target is now (a dog that walks up to a still
robot leaves the robot's progress at 0), along the map between rooms and straight within one (`WorldMap.travel_m`).
A target that began within EPS_M of the start, or has come within it, gives 0: there was no way to go.

**Object**, for a case object that must get there: the mean of three steps. *Reach*: 1 once the robot or its hand has
touched it (`TouchTracker`), else the distance pattern from the nearer of the two to the object. *Carry*: the distance
pattern on the object. *Placed*: 1 while the leaf holds, so here, where it does not, 0. A step already true at the
start is left out."""

from __future__ import annotations

import math

import numpy as np

from .leaves import Check
from .trackers import touch_for

EPS_M = 0.05  # a body has moved, and a way is a way, from this far (also the referee's motion gate and collateral)


class _Reach(Check):
    """A leaf that asks `mover` to get somewhere. Subclasses say how far it still has to go (`remaining`)."""

    def __init__(self, world, mover, ctx):
        self.world, self.mover = world, mover
        ctx = ctx if ctx is not None else {}
        self.is_object = mover in ctx.get("objects", {})
        self.touch = touch_for(ctx)
        self.start: np.ndarray | None = None
        self.carriers: dict[str, np.ndarray] = {}  # where the robot and its hand started (an object's reach)
        self.touched_at_start = False

    def remaining(self, s, p) -> float:  # pragma: no cover - interface
        """How far a body of the mover's at `p` is from this leaf holding, the target where it is in `s`: 0 once it does."""
        raise NotImplementedError

    def gap_remaining(self, s, p, a: str, b: str, d: float, xy: bool) -> float:
        """How far past `d` the surface gap between a body at `p` (standing in for `a`) and `b` is, as `State.gap` (or
        `gap_xy`) measures it, but the way across a floor being the map's."""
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
        return (sum(steps) + self._distance(s, self.start, s.pos[self.mover])) / (len(steps) + 2)  # carry; placed: 0

    def _distance(self, s, start, now) -> float:
        before = self.remaining(s, start)
        if before <= EPS_M:
            return 0.0
        return 1.0 - min(1.0, self.remaining(s, now) / before)

    def _reach(self, s) -> float:
        """The object's first step: touched, else the nearer of the robot and its hand coming up to it."""
        if self.mover in self.touch.touched:
            return 1.0
        here = s.pos[self.mover]

        def gap(p, who):
            return max(0.0, self.world.travel_m(p, here) - s.radius.get(who, 0.0))

        before = min((gap(p, who) for who, p in self.carriers.items()), default=0.0)
        if before <= EPS_M:
            return 0.0
        return 1.0 - min(1.0, min(gap(s.pos[who], who) for who in self.carriers) / before)


class _Inside(_Reach):
    """True while `entity` is inside `region` (and in the band `z`, where given). With `with_offset`, the region moved
    by the entity's start offset (`RobotSpec.offset`, in ctx["offsets"] from the referee), as a route reference's goal
    is: each side of a race set off along its way has a goal of its own, as far from its start as the other's from its,
    and exchanged starts take their goals with them. Compiled without the referee's ctx (a case file's check), the
    region stays where the world has it."""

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
        p = np.asarray(s.pos[self.entity], dtype=float)
        lo, hi = self.region.lo(), self.region.hi()
        dx = min(float(p[0]) - float(lo[0]), float(hi[0]) - float(p[0]))
        dy = min(float(p[1]) - float(lo[1]), float(hi[1]) - float(p[1]))
        if dx >= 0.0 and dy >= 0.0:
            xy_m = min(dx, dy)
        else:
            ox = max(0.0, float(lo[0]) - float(p[0]), float(p[0]) - float(hi[0]))
            oy = max(0.0, float(lo[1]) - float(p[1]), float(p[1]) - float(hi[1]))
            xy_m = -math.hypot(ox, oy)
        z_m = math.inf
        if len(p) > 2:
            zlo = float(lo[2]) if not math.isinf(lo[2]) else -math.inf
            zhi = float(hi[2]) if not math.isinf(hi[2]) else math.inf
            if self.z is not None:
                zlo = max(zlo, self.z[0])
                zhi = min(zhi, self.z[1])
            if not math.isinf(zlo):
                z_m = min(z_m, float(p[2]) - zlo)
            if not math.isinf(zhi):
                z_m = min(z_m, zhi - float(p[2]))
        elif self.z is not None:
            z_m = -1.0
        return float(min(xy_m, z_m))


class _Near(_Reach):
    """True while the surface gap between `a` and `b` is at most `d` (`State.gap`: across, and up and down where both
    have heights). With `xy`, across only: a drone hovering beside a thing on the floor is next to it."""

    def __init__(self, world, a, b, d, xy=False, ctx=None):
        super().__init__(world, a, ctx)
        self.a, self.b, self.d, self.xy = a, b, float(d), bool(xy)

    def _eval(self, s):
        return (s.gap_xy(self.a, self.b) if self.xy else s.gap(self.a, self.b)) <= self.d

    def remaining(self, s, p):
        return self.gap_remaining(s, p, self.a, self.b, self.d, self.xy)

    def margin(self, s):
        gap = s.gap_xy(self.a, self.b) if self.xy else s.gap(self.a, self.b)
        return float(self.d - gap)


class _Separation(_Reach):
    """True while the surface gap between `a` and `b` is at least `min_d` (clearance / avoidance invariant)."""

    def __init__(self, world, a, b, min_d, xy=False, ctx=None):
        super().__init__(world, a, ctx)
        self.a, self.b, self.min_d, self.xy = a, b, float(min_d), bool(xy)

    def _eval(self, s):
        return (s.gap_xy(self.a, self.b) if self.xy else s.gap(self.a, self.b)) >= self.min_d

    def remaining(self, s, p):
        pb = np.asarray(s.pos[self.b], dtype=float)
        pa = np.asarray(p, dtype=float)
        if self.xy:
            d = float(np.linalg.norm(pa[:2] - pb[:2]))
        else:
            d = float(np.linalg.norm(pa - pb))
        gap = max(0.0, d - s.radius.get(self.a, 0.0) - s.radius.get(self.b, 0.0))
        return max(0.0, self.min_d - gap)

    def margin(self, s):
        gap = s.gap_xy(self.a, self.b) if self.xy else s.gap(self.a, self.b)
        return float(gap - self.min_d)


class _Relative(_Reach):
    """True while `pos[a][axis] - pos[b][axis]` lies within `[min_m, max_m]` (e.g. `spoon` right of `knife`).

    Supports `axis` in `('x', 'y', 'z')` (or integer `0, 1, 2`) and optional `min_m` / `max_m` (at least one).
    Provides continuous STL margins and monotonic partial-credit progress for relational spatial tasks.
    """

    _AXES = {"x": 0, "y": 1, "z": 2, 0: 0, 1: 1, 2: 2}

    def __init__(self, world, a, b, axis="x", min_m=None, max_m=None, ctx=None):
        super().__init__(world, a, ctx)
        if axis not in self._AXES:
            raise ValueError(f"relative: axis must be 'x', 'y', or 'z', got {axis!r}")
        if min_m is None and max_m is None:
            raise ValueError("relative: provide at least one of `min_m` or `max_m`")
        self.a, self.b = a, b
        self.axis_idx = self._AXES[axis]
        self.axis_name = ("x", "y", "z")[self.axis_idx]
        self.min_m = None if min_m is None else float(min_m)
        self.max_m = None if max_m is None else float(max_m)

    def _delta(self, s) -> float:
        return float(s.pos[self.a][self.axis_idx]) - float(s.pos[self.b][self.axis_idx])

    def _eval(self, s):
        d = self._delta(s)
        if self.min_m is not None and d < self.min_m:
            return False
        if self.max_m is not None and d > self.max_m:
            return False
        return True

    def remaining(self, s, p):
        pb = float(s.pos[self.b][self.axis_idx])
        pa = float(p[self.axis_idx]) if len(p) > self.axis_idx else 0.0
        d = pa - pb
        rem = 0.0
        if self.min_m is not None and d < self.min_m:
            rem = max(rem, self.min_m - d)
        if self.max_m is not None and d > self.max_m:
            rem = max(rem, d - self.max_m)
        return rem

    def margin(self, s):
        d = self._delta(s)
        margins: list[float] = []
        if self.min_m is not None:
            margins.append(d - self.min_m)
        if self.max_m is not None:
            margins.append(self.max_m - d)
        return float(min(margins))


class _Contact(_Reach):
    def __init__(self, world, a, b, ctx=None):
        super().__init__(world, a, ctx)
        self.a, self.b = a, b

    def _eval(self, s):
        return s.touching(self.a, self.b)

    def remaining(self, s, p):
        return self.gap_remaining(s, p, self.a, self.b, 0.0, False)

    def margin(self, s):
        if s.touching(self.a, self.b):
            return 1.0
        return -max(float(s.gap(self.a, self.b)), 1e-4)


def touches(s, by: str, entity: str) -> bool:
    """Whether the robot `by` has the object `entity` in hand now, held or not: its gripper/hand touches it, or its
    body where the engine reports no gripper filter."""
    gmap = s.extra.get("gripper_contacts")
    return (entity in gmap[by]) if (isinstance(gmap, dict) and by in gmap) else s.touching(by, entity)


def holds(s, by: str, entity: str) -> bool:
    """Whether the robot `by` holds the object `entity` now: it `touches` it, and nothing static (directly or
    transitively via stacked objects) bears it."""
    return touches(s, by, entity) and not s.object(entity, "touching_static")


class _Held(_Reach):
    """True while the robot `by` holds the object `entity`: the two touch, and nothing static bears the object (no
    floor, wall, furniture or stand: `State.object`'s `touching_static`), so the robot alone does. A knife lying on the
    floor that the robot nudges, one still in its block, one in flight after it was let go, and one that fell onto
    something are not held. Its progress has two steps, as an object's way to a place has its reach before its carry:
    the robot coming up to the object (`contact`'s distance), then taking its weight. Touching an object that still
    rests on its support is the first of the two, so half."""

    def __init__(self, world, by, entity, ctx=None):
        super().__init__(world, by, ctx)
        self.by, self.entity = by, entity

    def _eval(self, s):
        return holds(s, self.by, self.entity)

    def _open(self, s):
        return 0.5 if touches(s, self.by, self.entity) else 0.5 * super()._open(s)

    def remaining(self, s, p):
        return self.gap_remaining(s, p, self.by, self.entity, 0.0, False)

    def margin(self, s):
        if holds(s, self.by, self.entity):
            return 1.0
        return -max(float(s.gap(self.by, self.entity)), 1e-4)


class _OnTop(_Reach):
    """True while `entity` sits on `base`: its centre within `xy_m` of the base's across, and `height` (the two half
    heights) above it, give or take `z_m`. Directional: the base under the top, not the other way round."""

    def __init__(self, world, entity, base, height, xy_m=0.012, z_m=0.006, ctx=None):
        super().__init__(world, entity, ctx)
        self.entity, self.base = entity, base
        self.height, self.xy_m, self.z_m = float(height), float(xy_m), float(z_m)

    def _eval(self, s):
        d = np.asarray(s.pos[self.entity], float) - np.asarray(s.pos[self.base], float)
        return float(np.hypot(d[0], d[1])) <= self.xy_m and abs(float(d[2]) - self.height) <= self.z_m

    def remaining(self, s, p):
        base = np.asarray(s.pos[self.base], dtype=float)
        return self.world.travel_m(p[:2], base) + abs(float(p[2]) - (float(base[2]) + self.height))

    def margin(self, s):
        d = np.asarray(s.pos[self.entity], float) - np.asarray(s.pos[self.base], float)
        return float(min(self.xy_m - float(np.hypot(d[0], d[1])), self.z_m - abs(float(d[2]) - self.height)))
