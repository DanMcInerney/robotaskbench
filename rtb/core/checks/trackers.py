"""The checks that count over the episode: coverage, sight, following and the agent's answer, each with the tracker
the referee updates every tick, and the tracker of what the robot has touched."""

from __future__ import annotations

import math

import numpy as np

from .leaves import Check, _Decides
from .state import State


CLEAN_MAX_Z = 0.3  # `covered`'s default max_z: an entity whose centre is higher cleans nothing
def carriers(entity: str) -> tuple[str, ...]:
    """The bodies of a solver's robot that touch things, by their names in the truth: a lone solver's base and hand
    (`robot`, `hand`), or a named entity's base and optional hand (`<entity>`, `<entity>/hand`)."""
    return ("robot", "hand") if entity == "robot" else (entity, f"{entity}/hand")


class TouchTracker:
    """Which of the case's objects the solver's robot or its hand (`carriers`) has touched at some tick, and where each
    was at the first tick: what the object pattern's reach and the result's collateral are counted from."""

    def __init__(self, names, carriers: tuple[str, ...]):
        self.names, self.carriers = tuple(names), carriers
        self.touched: set[str] = set()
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
            if name not in self.touched and any(c in s.pos and s.touching(c, name) for c in self.carriers):
                self.touched.add(name)


def touch_for(ctx: dict) -> TouchTracker:
    """The episode's one tracker of touched objects (`ctx["touch"]`, by the objects `ctx["objects"]` names), touched by
    the solver whose carriers the referee put in `ctx["carriers"]`; a check compiled outside a referee judges a lone
    solver's."""
    return ctx.setdefault("touch", {}).setdefault("objects", TouchTracker(ctx.get("objects", {}),
                                                                          ctx.get("carriers", carriers("robot"))))


class CoverageTracker:
    """The cells of a region an entity has passed over (see `covered` in the package docstring)."""

    def __init__(self, world, entity, region, width_m=0.3, cell_m=0.05, max_z=CLEAN_MAX_Z, min_z=-math.inf):
        r = world.region(region)
        lo, hi = np.array(r.min[:2], float), np.array(r.max[:2], float)
        self.entity, self.half, self.cell = entity, float(width_m) / 2, float(cell_m)
        self.max_z, self.min_z, self.region = float(max_z), float(min_z), region
        n = np.maximum(1, np.round((hi - lo) / self.cell).astype(int))
        self.lo, self.n = lo, n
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
        """What the result calls this tracker: the entity on the region, and the heights of an aerial pass."""
        aerial = f" at {self.min_z:g}-{self.max_z:g} m" if math.isfinite(self.min_z) else ""
        return f"{self.entity} on {self.region}{aerial}"


class _Covered(Check):
    def __init__(self, world, entity, region, fraction, width_m=0.3, cell_m=0.05, max_z=CLEAN_MAX_Z,
                 min_z=-math.inf, ctx=None):
        key = (entity, region, float(width_m), float(cell_m), float(max_z), float(min_z))
        trackers = (ctx if ctx is not None else {}).setdefault("coverage", {})
        if key not in trackers:
            trackers[key] = CoverageTracker(world, entity, region, width_m, cell_m, max_z, min_z)
        self.tracker, self.fraction = trackers[key], float(fraction)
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


def sight_points(pos, span) -> list[tuple[float, float, float]]:
    """The three points of an entity a camera looks for (`in_view`): the bottom, middle and top of its vertical extent
    `span` (lo, hi), on the vertical through its position. The engine's rays go to these points and the check tests
    the same ones, so the two agree."""
    lo, hi = float(span[0]), float(span[1])
    x, y = float(pos[0]), float(pos[1])
    return [(x, y, lo), (x, y, 0.5 * (lo + hi)), (x, y, hi)]


def in_field(camera: dict, points, *, margin_frac: float = 0.0) -> list[float]:
    """The distance from the lens to each point, inf for a point outside the camera's field of view. `camera` is one
    of the truth's `cameras`: `pose` [x, y, z, r00..r22] (the rotation, row by row, has the columns right, up and
    backward), and either a pinhole's `fovy`, the vertical field (degrees), and `aspect`, the width over the height,
    or a fisheye's `circle_deg`, the field across the circle its picture holds whole (look calibrated's Pupper: a point is in
    it within half that of the lens's axis, behind the lens too past 180). `margin_frac` shrinks the accepted half-FOV
    inward (e.g. `0.04` requires a 4% border margin so objects are cleanly framed, not clipped at pixel edges). Plain
    arithmetic: for three points it is ten times quicker than numpy, and it runs every tick."""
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


def seen(
    s: State,
    entity: str,
    max_m: float,
    camera: str | None = None,
    *,
    by: str | None = None,
    full: bool = False,
    min_m: float = 0.0,
    margin_frac: float = 0.0,
) -> bool:
    """Whether `by`'s cameras (or the primary robot's / any observer's when `by=None`), or the one named `camera`,
    sees `entity` now: any of its points (or ALL when `full=True`) in field (inset by `margin_frac`), within
    `[min_m, max_m]`, with a clear line of sight. False when the truth has no camera or no sight of the entity."""
    cams_by_ent = s.extra.get("cameras_by_entity")
    sight_by_ent = s.extra.get("sight_by_entity")

    if by is not None and isinstance(cams_by_ent, dict):
        cameras = cams_by_ent.get(by)
        sight = (sight_by_ent or {}).get(by, {}).get(entity)
        if cameras is None:
            return False
    elif by is None and isinstance(cams_by_ent, dict) and len(cams_by_ent) > 1:
        # Multi-robot team without explicit `by`: check every camera-equipped observer
        return any(
            seen(s, entity, max_m, camera, by=obs_ent, full=full, min_m=min_m, margin_frac=margin_frac)
            for obs_ent in cams_by_ent
        )
    else:
        cameras = s.extra.get("cameras")
        if cameras is None:
            return False
        sight = s.extra.get("sight", {}).get(entity)

    if camera is not None and camera not in cameras:
        raise ValueError(f"in_view: the robot has no camera {camera!r}; its cameras: {list(cameras)}")
    if sight is None or entity not in s.pos:
        return False
    points = sight_points(s.pos[entity], sight["span"])
    agg = all if full else any
    lo_m = float(min_m)
    hi_m = float(max_m)
    return any(
        agg(clear and lo_m <= d <= hi_m
            for d, clear in zip(in_field(view, points, margin_frac=margin_frac), sight["clear"][name]))
        for name, view in cameras.items()
        if camera in (None, name)
    )


class SightTracker:
    """When `by`'s cameras (or the one named) last saw an entity within `[min_m, max_m]` (see `in_view` in the
    package docstring). When `full=True`, all vertical sight points (bottom, middle, top) must be simultaneously in
    view and unobstructed."""

    def __init__(
        self,
        entity,
        max_m,
        camera=None,
        *,
        by: str | None = None,
        full: bool = False,
        min_m: float = 0.0,
        margin_frac: float = 0.0,
    ):
        self.entity, self.max_m, self.camera, self.by = entity, float(max_m), camera, by
        self.full, self.min_m, self.margin_frac = bool(full), float(min_m), float(margin_frac)
        self.t, self.last_seen = None, None

    def update(self, s) -> None:
        if self.t == s.t:
            return
        self.t = s.t
        if seen(
            s,
            self.entity,
            self.max_m,
            self.camera,
            by=self.by,
            full=self.full,
            min_m=self.min_m,
            margin_frac=self.margin_frac,
        ):
            self.last_seen = s.t


class _InView(_Decides, Check):
    def __init__(
        self,
        world,
        entity,
        max_m=3.0,
        grace_s=0.0,
        camera=None,
        by=None,
        observer=None,
        full=False,
        min_m=0.0,
        margin_frac=0.0,
        ctx=None,
    ):
        obs_by = by if by is not None else observer
        if (obs_by is None and entity in ("robot", "hand")) or (obs_by is not None and entity == obs_by):
            raise ValueError(f"in_view: the robot's camera looks for another entity, got {entity!r}")
        if not float(max_m) > 0 or float(grace_s) < 0:
            raise ValueError(f"in_view: max_m must be positive and grace_s not negative, got {max_m!r}, {grace_s!r}")
        if float(min_m) < 0 or float(min_m) >= float(max_m):
            raise ValueError(f"in_view: min_m must satisfy 0 <= min_m < max_m, got {min_m!r} vs {max_m!r}")
        if not (0.0 <= float(margin_frac) < 0.5):
            raise ValueError(f"in_view: margin_frac must be in [0, 0.5), got {margin_frac!r}")
        if camera is not None and not (isinstance(camera, str) and camera):
            raise ValueError(f"in_view: camera names one of the robot's cameras, got {camera!r}")
        if obs_by is not None and not (isinstance(obs_by, str) and obs_by):
            raise ValueError(f"in_view: by names one of the case's robots, got {obs_by!r}")
        full_b = bool(full)
        min_f = float(min_m)
        margin_f = float(margin_frac)
        key = (
            (entity, float(max_m), camera)
            if (obs_by is None and not full_b and min_f == 0.0 and margin_f == 0.0)
            else (entity, float(max_m), camera, obs_by, full_b, min_f, margin_f)
        )
        trackers = (ctx if ctx is not None else {}).setdefault("sight", {})
        if key not in trackers:
            trackers[key] = SightTracker(
                entity, max_m, camera, by=obs_by, full=full_b, min_m=min_f, margin_frac=margin_f
            )
        self.entity, self.by, self.tracker, self.grace_s = entity, obs_by, trackers[key], float(grace_s)

    def _eval(self, s):
        self.tracker.update(s)
        last = self.tracker.last_seen
        return last is not None and s.t - last <= self.grace_s + 1e-9

    def margin(self, s):
        last = self.tracker.last_seen
        if last is None:
            return -1.0
        return float(self.grace_s - (s.t - last))


class FollowTracker:
    """How well `a` kept within a band of `b` while `b` moved (see `follows` in the package docstring): the seconds b
    moved, those of them with the gap in the band, and the longest run of them out of it."""

    MOVING_MPS = 0.15  # b moves when faster than this between two ticks
    AHEAD_M = 0.3  # a is ahead of b, leading and not following, when farther than this along b's way

    def __init__(self, a, b, band, *, behind: bool = True, after_acquire: bool = False):
        self.a, self.b, self.lo, self.hi = a, b, float(band[0]), float(band[1])
        self.behind = bool(behind)
        self.after_acquire = bool(after_acquire)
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
        if not self._acquired:
            if in_band:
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
            in_band = in_band and lead <= self.AHEAD_M  # in front of b, leading it, is not following it
        if in_band:
            self.run_s = 0.0
        dt = s.t - last[0]
        self.moved_s += dt
        if in_band:
            self.in_band_s += dt
        else:
            self.run_s += dt
            self.longest_lost_s = max(self.longest_lost_s, self.run_s)

    @property
    def share(self) -> float:
        return self.in_band_s / self.moved_s if self.moved_s > 0 else 0.0


class _Follows(Check):
    def __init__(self, world, a, b, band, share, min_s, lost_s, behind=True, after_acquire=False, ctx=None):
        lo, hi = (float(v) for v in band)
        if not 0.0 <= lo <= hi or not 0.0 <= float(share) <= 1.0 or not float(min_s) > 0 or float(lost_s) < 0:
            raise ValueError(f"follows: band [lo, hi] with 0 <= lo <= hi, share in [0, 1], min_s positive and lost_s "
                             f"not negative; got band {band!r}, share {share!r}, min_s {min_s!r}, lost_s {lost_s!r}")
        key = (a, b, lo, hi, bool(behind), bool(after_acquire))
        trackers = (ctx if ctx is not None else {}).setdefault("follow", {})
        if key not in trackers:
            trackers[key] = FollowTracker(a, b, (lo, hi), behind=bool(behind), after_acquire=bool(after_acquire))
        self.a, self.b, self.tracker = a, b, trackers[key]
        self.share, self.min_s, self.lost_s = float(share), float(min_s), float(lost_s)

    def _eval(self, s):
        self.tracker.update(s)
        t = self.tracker
        return (t.moved_s >= self.min_s - 1e-9 and t.share >= self.share - 1e-9
                and t.longest_lost_s <= self.lost_s + 1e-9)

    def _open(self, s):
        t = self.tracker
        return (min(1.0, t.share / self.share) if self.share > 0 else 1.0) * min(1.0, t.moved_s / self.min_s)

    def margin(self, s):
        t = self.tracker
        return float(min(
            t.share - self.share,
            (t.moved_s - self.min_s) / max(self.min_s, 1e-6),
            (self.lost_s - t.longest_lost_s) / max(self.lost_s, 1.0),
        ))


def normal_answer(text: str) -> str:
    """An answer as it is compared with a case's choices: lower case, single spaces, without the punctuation round it or
    a leading "the" ("The Kitchen." is "kitchen")."""
    s = " ".join(text.lower().split()).strip(" .,;:!?'\"")
    return s[4:] if s.startswith("the ") else s


class AnswerTracker:
    """The agent's answer to the question a case asks (`report`), and what was true when it gave it (see `answered` in
    the package docstring). `choices` are the case's `answer`, each compiled: the answer as the case writes it, and the
    check that makes it right. The referee calls `update` every tick, so every choice's check stays current, and `give`
    judges an answer by the last tick's truth. Only the first answer the referee takes counts."""

    def __init__(self, choices: dict[str, Check]):
        self.choices = {normal_answer(name): (name, check) for name, check in choices.items()}
        self.true_now: list[str] = []  # the choices whose checks held at the last tick
        self.given: dict | None = None  # the answer taken: when, as given, the choice it is, what held, whether right

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.choices.values()]

    def update(self, s) -> None:
        self.true_now = [name for name, check in self.choices.values() if check(s)]  # each, so its timers stay current

    def give(self, text, t: float) -> str | None:
        """Take the agent's answer at time t; None once taken, else the reason it is refused (it is not recorded then,
        and the agent may answer again). The reason never says whether an answer is right."""
        if self.given is not None:
            return f"you have already answered {self.given['given']!r}: only the first answer counts"
        if not isinstance(text, str) or normal_answer(text) not in self.choices:
            return f"the answer must be one of: {', '.join(self.names)}"
        name = self.choices[normal_answer(text)][0]
        self.given = {"t": round(t, 3), "given": text, "answer": name, "true": list(self.true_now),
                      "right": name in self.true_now}
        return None


class _Answered(Check):
    """True once the agent's first answer was taken and was right (`AnswerTracker`); without the case's answers (a case
    file being validated), never."""

    def __init__(self, world, ctx=None):
        self.tracker = (ctx or {}).get("answer")

    def _eval(self, s):
        given = None if self.tracker is None else self.tracker.given
        return given is not None and given["right"]
