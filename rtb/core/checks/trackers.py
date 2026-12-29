"""The checks that count over the episode, each with the tracker that the referee updates every tick."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from functools import partial

import numpy as np

from .leaves import Check
from .state import State

CLEAN_MAX_Z = 0.3  # an entity whose centre is higher cleans nothing


def _shared(ctx: dict | None, group: str, tracker: Callable, *asks):
    """The one tracker of all of a referee's checks that ask the same of it."""
    trackers = {} if ctx is None else ctx.setdefault(group, {})
    if asks not in trackers:
        trackers[asks] = tracker(*asks)
    return trackers[asks]


def carriers(entity: str) -> tuple[str, ...]:
    """A robot's base and its hand, by their names in the truth."""
    return ("robot", "hand") if entity == "robot" else (entity, f"{entity}/hand")


class TouchTracker:
    """The case's objects that the robot has touched, those it had hold of for HOLD_S, and where each was at first."""

    HOLD_S = 0.5

    def __init__(self, names: tuple[str, ...], carriers: tuple[str, ...]):
        self.names, self.carriers = names, carriers
        self.touched: set[str] = set()
        self.handled: set[str] = set()
        self._since: dict[str, float] = {}
        self.first: dict[str, np.ndarray] = {}
        self.t = None

    def update(self, s) -> None:
        if self.t == s.t:
            return
        self.t = s.t
        for name in self.names:
            if name not in s.pos:
                continue
            self.first.setdefault(name, np.array(s.pos[name], dtype=float))
            if name in self.handled:
                continue
            if any(c in s.pos and s.touching(c, name) for c in self.carriers):
                self.touched.add(name)
                if s.t - self._since.setdefault(name, s.t) >= self.HOLD_S - 1e-9:
                    self.handled.add(name)
            else:
                self._since.pop(name, None)


def touch_for(ctx: dict) -> TouchTracker:
    return _shared(ctx, "touch", TouchTracker, tuple(ctx.get("objects", ())), ctx.get("carriers", carriers("robot")))


class CoverageTracker:
    """The cells of a region whose centres came within half of `width_m` of the entity's, while between `min_z` and
    `max_z`."""

    def __init__(self, world, entity: str, region: str, width_m: float, cell_m: float, max_z: float, min_z: float):
        r = world.region(region)
        lo, hi = np.array(r.min[:2], float), np.array(r.max[:2], float)
        self.entity, self.region, self.half = entity, region, width_m / 2
        self.max_z, self.min_z = max_z, min_z
        n = np.maximum(1, np.round((hi - lo) / cell_m).astype(int))
        xs = lo[0] + (np.arange(n[0]) + 0.5) * (hi[0] - lo[0]) / n[0]
        ys = lo[1] + (np.arange(n[1]) + 0.5) * (hi[1] - lo[1]) / n[1]
        self.cx, self.cy = np.meshgrid(xs, ys, indexing="ij")
        self.covered = np.zeros(self.cx.shape, bool)
        self.t = None

    def update(self, s) -> None:
        if self.t == s.t or self.entity not in s.pos:
            return
        self.t = s.t
        p = s.pos[self.entity]
        if len(p) > 2 and not self.min_z <= p[2] <= self.max_z:
            return
        self.covered |= (self.cx - p[0]) ** 2 + (self.cy - p[1]) ** 2 <= self.half ** 2

    @property
    def fraction(self) -> float:
        return float(self.covered.mean())

    @property
    def label(self) -> str:
        aerial = f" at {self.min_z:g}-{self.max_z:g} m" if math.isfinite(self.min_z) else ""
        return f"{self.entity} on {self.region}{aerial}"


class _Covered(Check):
    """True for good once the entity has passed over `fraction` of the region's cells."""

    op = "covered"
    names = ("entity",)
    graded = True

    def __init__(self, world, entity, region, fraction, width_m=0.3, cell_m=0.05, max_z=CLEAN_MAX_Z,
                 min_z=-math.inf, ctx=None):
        self.tracker = _shared(ctx, "coverage", partial(CoverageTracker, world), entity, region, float(width_m),
                               float(cell_m), float(max_z), float(min_z))
        self.entity, self.fraction = entity, float(fraction)
        self.f0 = 0.0  # the fraction covered when it started

    def _eval(self, s):
        self.tracker.update(s)
        return self.tracker.fraction >= self.fraction - 1e-9

    def _baseline(self, s):
        self.f0 = self.tracker.fraction

    def _open(self, s):
        denom = self.fraction - self.f0
        if denom <= 1e-12:
            return 1.0
        return min(1.0, max(0.0, (self.tracker.fraction - self.f0) / denom))

    def margin(self, s):
        return float(self.tracker.fraction - self.fraction)

    def label(self):
        return f"covered({self.tracker.label}>={self.fraction:g})"

    def need(self):
        return f"{self.fraction:.0%} of {self.tracker.region} covered by {self.entity}"

    def reached(self, margin):
        return f"{self.fraction + margin:.0%}"


def sight_points(pos, span) -> list[tuple[float, float, float]]:
    """The bottom, middle and top of an entity, which a camera looks for and the engine casts its rays to."""
    lo, hi = float(span[0]), float(span[1])
    x, y = float(pos[0]), float(pos[1])
    return [(x, y, lo), (x, y, 0.5 * (lo + hi)), (x, y, hi)]


def in_field(camera: dict, points, *, margin_frac: float = 0.0) -> list[float]:
    """The distance from the lens to each point, inf outside the field of view. `camera`: its `pose` [x, y, z, r00..r22]
    (columns right, up, backward), and `fovy` (degrees) and `aspect`, or a fisheye's `circle_deg`. It runs every tick,
    and for three points plain arithmetic is ten times quicker than numpy."""
    p = camera["pose"]
    scale = max(0.05, 1.0 - float(margin_frac))
    circle = camera.get("circle_deg")
    if circle is not None:
        cos_half = math.cos(math.radians(float(circle) * scale) / 2)
        tan_v = tan_h = 0.0
    else:
        tan_v = math.tan(math.radians(float(camera["fovy"])) / 2) * scale
        tan_h = tan_v * float(camera["aspect"])
    out = []
    for x, y, z in points:
        dx, dy, dz = x - p[0], y - p[1], z - p[2]
        ahead = -(dx * p[5] + dy * p[8] + dz * p[11])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if circle is not None:
            inside = ahead >= dist * cos_half
        else:
            inside = (ahead > 0.0 and abs(dx * p[4] + dy * p[7] + dz * p[10]) <= ahead * tan_v
                      and abs(dx * p[3] + dy * p[6] + dz * p[9]) <= ahead * tan_h)
        out.append(dist if inside else math.inf)
    return out


def seen(s: State, entity: str, max_m: float, camera: str | None = None, by: str | None = None, full: bool = False,
         min_m: float = 0.0, margin_frac: float = 0.0) -> bool:
    """Whether one of `by`'s cameras (None: any robot's), or `camera`, sees any point of `entity` now, or all with
    `full`."""
    views = s.extra.get("cameras_by_entity") or {by: s.extra.get("cameras")}
    sights = s.extra.get("sight_by_entity") or {by: s.extra.get("sight", {})}
    enough = all if full else any
    for who in views if by is None else (by,):
        if (cameras := views.get(who)) is None:
            continue
        if camera not in (None, *cameras):
            raise ValueError(f"in_view: the robot has no camera {camera!r}; its cameras: {list(cameras)}")
        sight = sights[who].get(entity)
        if sight is None or entity not in s.pos:
            continue
        points = sight_points(s.pos[entity], sight["span"])
        if any(enough(clear and min_m <= d <= max_m for d, clear in
                      zip(in_field(view, points, margin_frac=margin_frac), sight["clear"][name]))
               for name, view in cameras.items() if camera in (None, name)):
            return True
    return False


class SightTracker:
    """When an entity was last in view, and last `noticed`: for NOTICE_S through breaks of up to BLINK_S. `asks`: what
    `seen` takes."""

    NOTICE_S = 1.0  # what crosses a corner of the picture as the robot turns has not been found
    BLINK_S = 0.5

    def __init__(self, entity: str, max_m: float, camera: str | None = None, by: str | None = None, full: bool = False,
                 *framed: float):
        self.entity, self.max_m, self.camera, self.full = entity, max_m, camera, full
        self.asks = entity, max_m, camera, by, full, *framed
        self.t, self.last_seen, self.noticed, self._since = None, None, None, None

    def update(self, s) -> None:
        if self.t == s.t:
            return
        first, self.t = self.t is None, s.t
        if not seen(s, *self.asks):
            if self.last_seen is None or s.t - self.last_seen > self.BLINK_S:
                self._since = None
            return
        self.last_seen = s.t
        if self._since is None:
            self._since = -math.inf if first else s.t
        if s.t - self._since >= self.NOTICE_S - 1e-9:
            self.noticed = s.t


class _InView(Check):
    """True while one of the robot's cameras has noticed the entity, and for `grace_s` after. A wrist camera counts
    too."""

    op = "in_view"
    names = ("entity", "by")

    def __init__(self, world, entity, max_m=3.0, grace_s=0.0, camera=None, by=None, full=False, min_m=0.0,
                 margin_frac=0.0, ctx=None):
        if entity == by or by is None and entity in ("robot", "hand"):
            raise ValueError(f"in_view: the robot's camera looks for another entity, got {entity!r}")
        if not 0 <= float(min_m) < float(max_m) or not float(grace_s) >= 0 or not 0 <= float(margin_frac) < 0.5:
            raise ValueError(f"in_view: 0 <= min_m < max_m, grace_s not negative and margin_frac in [0, 0.5); got min_m "
                             f"{min_m!r}, max_m {max_m!r}, grace_s {grace_s!r}, margin_frac {margin_frac!r}")
        for what, name in (("camera", camera), ("by", by)):
            if name is not None and not (isinstance(name, str) and name):
                raise ValueError(f"in_view: `{what}` is a name, got {name!r}")
        self.entity, self.by, self.grace_s = entity, by, float(grace_s)
        self.tracker = _shared(ctx, "sight", SightTracker, entity, float(max_m), camera, by, bool(full), float(min_m),
                               float(margin_frac))

    def _eval(self, s):
        self.tracker.update(s)
        last = self.tracker.noticed
        return last is not None and s.t - last <= self.grace_s + 1e-9

    def progress(self, s: State) -> float | None:
        """Never earns, since a mover may come into view by itself. Until it's seen, though, what is beside it isn't all."""
        return None if self.now else 0.0

    def margin(self, s):
        last = self.tracker.noticed
        if last is None:
            return -1.0
        return float(self.grace_s - (s.t - last))

    def label(self):
        return f"in_view({self.entity})"

    def need(self):
        return f"{self.entity} in {self.by or 'the robot'}'s view"

    def reached(self, margin):
        return "never seen" if margin <= -1.0 else f"last seen {self.grace_s - margin:.1f} s before"


class FollowTracker:
    """The seconds `b` moved, those that `a` followed it, and the longest run it did not."""

    MOVING_MPS = 0.15  # b moves when faster than this between two ticks
    AHEAD_M = 0.3  # farther than this along b's way, a leads b and does not follow it
    LENS_M = 3.0  # the band is between surfaces, and a lens looks this much farther, to b's middle

    def __init__(self, a: str, b: str, lo: float, hi: float, behind: bool, seen_s: float | None, after_acquire: bool,
                 from_start_m: float, lost_s: float | None):
        """`from_start_m` and `lost_s` are read only with `after_acquire`."""
        self.a, self.b, self.lo, self.hi, self.behind, self.seen_s = a, b, lo, hi, behind, seen_s
        self.after_acquire, self.from_start_m, self.lost_s = after_acquire, from_start_m, lost_s
        self.look_m = None if seen_s is None else self.hi + self.LENS_M
        self.seen_t = -math.inf  # when one of a's cameras last had b in view
        self.start: np.ndarray | None = None  # where a stood at the first tick
        self._acquired = not self.after_acquire
        self.moved_s = self.in_band_s = self.longest_lost_s = 0.0
        self.run_s = 0.0  # the current run out of band
        self.last: tuple[float, np.ndarray] | None = None  # (t, b's position) at the last tick

    def update(self, s) -> None:
        if self.a not in s.pos or self.b not in s.pos or (self.last is not None and self.last[0] == s.t):
            return
        p = np.asarray(s.pos[self.b], dtype=float)
        last, self.last = self.last, (s.t, p.copy())
        in_band = self.lo <= s.gap(self.a, self.b) <= self.hi
        if self.look_m is not None:  # near b without seeing it is not following it
            if seen(s, self.b, self.look_m, by=self.a):
                self.seen_t = s.t
            in_band = in_band and s.t - self.seen_t <= self.seen_s + 1e-9
        if not self._acquired:
            here = np.array(s.pos[self.a][:2], dtype=float)
            self.start = here if self.start is None else self.start
            if in_band and float(np.linalg.norm(here - self.start)) >= self.from_start_m:
                self._acquired = True
            else:
                return
        if last is None or s.t <= last[0] or float(np.linalg.norm(p - last[1])) / (s.t - last[0]) <= self.MOVING_MPS:
            if in_band:
                self.run_s = 0.0
            return
        if self.behind:
            way = (p - last[1])[:2] / float(np.linalg.norm((p - last[1])[:2]) or 1.0)
            lead = float(np.dot(np.asarray(s.pos[self.a], dtype=float)[:2] - p[:2], way))
            in_band = in_band and lead <= self.AHEAD_M  # leading b is not following it
        if in_band:
            self.run_s = 0.0
        dt = s.t - last[0]
        self.moved_s += dt
        if in_band:
            self.in_band_s += dt
        else:
            self.run_s += dt
            self.longest_lost_s = max(self.longest_lost_s, self.run_s)
            if self.after_acquire and self.run_s > self.lost_s + 1e-9:  # lost: a has to find b again
                self._acquired = False
                self.moved_s = self.in_band_s = self.longest_lost_s = self.run_s = 0.0

    @property
    def share(self) -> float:
        return self.in_band_s / self.moved_s if self.moved_s > 0 else 0.0


class _Follows(Check):
    """True once `b` has moved for `min_s` seconds, `a` followed it for `share` of them, and never lost it for `lost_s`.
    Following is a gap within `band` and, unless `behind: false`, not leading b.

    `after_acquire`: the count starts when a first has b, and again when a loses it. `seen_s`: a camera of a's must have
    had b in view so recently. `from_start_m`: the count starts only that far from a's start, where b may come to a by
    itself."""

    op = "follows"
    names = ("a", "b")

    def __init__(self, world, a, b, band, share, min_s, lost_s, behind=True, after_acquire=False, seen_s=None,
                 from_start_m=0.0, ctx=None):
        lo, hi = (float(v) for v in band)
        if not 0.0 <= lo <= hi or not 0.0 <= float(share) <= 1.0 or not float(min_s) > 0 or float(lost_s) < 0:
            raise ValueError(f"follows: band [lo, hi] with 0 <= lo <= hi, share in [0, 1], min_s positive and lost_s "
                             f"not negative; got band {band!r}, share {share!r}, min_s {min_s!r}, lost_s {lost_s!r}")
        if (seen_s is not None and not float(seen_s) >= 0) or not float(from_start_m) >= 0:
            raise ValueError(f"follows: seen_s and from_start_m are not negative; got {seen_s!r}, {from_start_m!r}")
        if from_start_m and not after_acquire:
            raise ValueError("follows: from_start_m says when the clock starts, so it needs after_acquire")
        self.a, self.b = a, b
        self.tracker = _shared(ctx, "follow", FollowTracker, a, b, lo, hi, bool(behind),
                               None if seen_s is None else float(seen_s), bool(after_acquire), float(from_start_m),
                               float(lost_s) if after_acquire else None)
        self.share, self.min_s, self.lost_s = float(share), float(min_s), float(lost_s)
        self.best = 0.0  # with after_acquire: the most of the way any stretch got
        self._begin()

    def _eval(self, s):
        self.tracker.update(s)
        t = self.tracker
        if t.after_acquire:
            self.best = 1.0 if self._stretch() else max(self.best, min(self._way(), 0.999))
            return self.best == 1.0
        return (t.moved_s >= self.min_s - 1e-9 and t.share >= self.share - 1e-9
                and t.longest_lost_s <= self.lost_s + 1e-9)

    def _begin(self) -> None:
        """`starts`: moments since a had b, as the seconds b had moved and how far those followed were over the share.
        `least`: the lowest over before them."""
        self.starts, self.least = deque([(0.0, 0.0)]), math.inf

    def _stretch(self) -> bool:
        """Whether a followed b for the share of some `min_s` or more up to now."""
        t = self.tracker
        over = t.in_band_s - self.share * t.moved_s
        if t.moved_s < self.starts[-1][0]:  # a lost b
            self._begin()
        if t.moved_s > self.starts[-1][0]:
            self.starts.append((t.moved_s, over))
        while self.starts[0][0] <= t.moved_s - self.min_s + 1e-9:
            self.least = min(self.least, self.starts.popleft()[1])
        return over >= self.least - 1e-9

    def _way(self) -> float:
        t = self.tracker
        return (min(1.0, t.share / self.share) if self.share > 0 else 1.0) * min(1.0, t.moved_s / self.min_s)

    def _open(self, s):
        return self.best if self.tracker.after_acquire else self._way()

    def margin(self, s):
        t = self.tracker
        if self.best == 1.0:
            return 0.0
        return float(min(
            t.share - self.share,
            (t.moved_s - self.min_s) / max(self.min_s, 1e-6),
            (self.lost_s - t.longest_lost_s) / max(self.lost_s, 1.0),
        ))

    def label(self):
        return f"follows({self.a},{self.b})"

    def need(self):
        return f"{self.a} following {self.b} for {self.min_s:g} s"


def normal_answer(text: str) -> str:
    """An answer as it is compared: lower case, single spaces, no outer punctuation, no leading "the"."""
    s = " ".join(text.lower().split()).strip(" .,;:!?'\"")
    return s[4:] if s.startswith("the ") else s


class AnswerTracker:
    """The agent's first answer, judged by the world at the last tick before it. `choices`: each answer it may give, and
    the check that makes it right."""

    def __init__(self, choices: dict[str, Check]):
        self.choices = {normal_answer(name): (name, check) for name, check in choices.items()}
        self.true_now: list[str] = []  # the choices whose checks held at the last tick
        self.given: dict | None = None  # when, as given, the choice it is, what held, whether right

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.choices.values()]

    def update(self, s) -> None:
        self.true_now = [name for name, check in self.choices.values() if check(s)]  # each, so its timers stay current

    def give(self, text, t: float) -> str | None:
        """Takes the answer, or says why not. The reason never says whether it is right."""
        if self.given is not None:
            return f"you have already answered {self.given['given']!r}: only the first answer counts"
        if not isinstance(text, str) or normal_answer(text) not in self.choices:
            return f"the answer must be one of: {', '.join(self.names)}"
        name = self.choices[normal_answer(text)][0]
        self.given = {"t": round(t, 3), "given": text, "answer": name, "true": list(self.true_now),
                      "right": name in self.true_now}
        return None


class _Answered(Check):
    op = "answered"

    def __init__(self, world, ctx=None):
        self.tracker = (ctx or {}).get("answer")

    def _eval(self, s):
        given = None if self.tracker is None else self.tracker.given
        return given is not None and given["right"]

    def need(self):
        return "the right answer"
