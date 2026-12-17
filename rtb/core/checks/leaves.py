"""`Check`, the leaves that read a tick's `State` alone and take no part in a place or a thing (at_rest, motors_stopped,
parked, after, hit, loaded, on_pad, fired), and the logical combinators all, any and not."""

from __future__ import annotations

import math

import numpy as np

from .state import State

# The most a leaf that does not hold shows of its progress, and a run whose goal was never met: one step of a record's
# four decimals short of done. A leaf measures how far there is to go with a simpler shape than its verdict uses (two
# footprints meet before the bodies touch), so its measure alone can read as finished.
SHORT_OF_DONE = 1.0 - 1e-4


class Check:
    """A node of a check tree. Called once a tick (never twice, and never outside the referee's tick), it answers
    whether it holds (`_eval`) and keeps that as `now`. On its first known evaluation it also keeps `start_value`, and
    `_baseline` records what its progress is measured from.

    `progress(s)` reads only what was kept, the trackers and the positions in `s`: it moves no verdict. A node is in
    one of three states: *kept* (true at its start and still true: `None`, it earns
    nothing and costs nothing), *broken* (true at its start, false now: 0.0) or *open* (false at its start: 1.0 once
    it holds, else what `_open` says; `None` leaves it out of its parent; a `not` is never open). An open leaf that
    does not hold shows SHORT_OF_DONE at most, whatever its measure says. A combinator (`composed`) shows what its
    parts earned: a part that only decides (a hold's time, a sighting) earns nothing of its own, so the parts that
    earn can be complete while it is not, and the referee keeps a goal that was never met short of done itself
    (`PartialScoreTracker.progress`)."""

    now: bool | None = None
    start_value: bool | None = None
    composed = False  # a combinator: its progress is its parts'

    def __call__(self, s: State) -> bool:
        """A verdict needs positive evidence. Combinators read sample() to distinguish pending from false."""
        return self.sample(s) is True

    def sample(self, s: State) -> bool | None:
        value = self._eval(s)
        self.now = None if value is None else bool(value)
        if self.start_value is None and self.now is not None:
            self.start_value = self.now
            self._baseline(s)
        return self.now

    def _eval(self, s: State) -> bool | None:  # pragma: no cover - interface
        raise NotImplementedError

    def _known(self) -> bool:
        return self.now is not None

    def _baseline(self, s: State) -> None:
        """Called once, at the first known evaluation: record what `_open` measures progress from."""

    def _open(self, s: State) -> float | None:
        """The progress of a node false at its start and not holding: a binary node earns nothing until it holds."""
        return 0.0

    def _held(self, s: State) -> float | None:
        """The progress of a node false at its start and holding now: 1.0, but a combinator holds by what its parts
        earned (`_open`), which a `not` among them does not add to."""
        return 1.0

    def progress(self, s: State) -> float | None:
        if self.start_value is None or self.now is None:
            return None
        if self.start_value:
            return None if self.now else 0.0
        if self.now:
            return self._held(s)
        earned = self._open(s)
        return earned if earned is None or self.composed else min(earned, SHORT_OF_DONE)

    def margin(self, s: State) -> float:
        """Continuous signed Signal Temporal Logic (STL) robustness margin `rho(t) in R`:
        `>= 0` when holding, `< 0` when failing. Never alters binary truth or graded scores."""
        return 1.0 if self.now else -1.0


class _Decides:
    """A check that only decides success: it never earns progress (time passing is not progress, and whether a mover is
    in view at an instant is mostly the world's doing)."""

    def progress(self, s: State) -> float | None:
        return None


class _AtRest(Check):
    """True while the entity moves slower than `speed` (m/s, default 0.02), measured between this tick and the last
    one it was checked on. Pending the first time, and after a gap in checking of more than GAP_S (a later part of a
    `then` is only checked once the ones before it are done). Its start value is True whatever the first ticks say: things
    spawn still, and a plant settling or an agent's first command is not a start that was moving. So it is kept while it
    holds and broken if it fails at the verdict."""

    GAP_S = 0.15

    def __init__(self, world, entity, speed=0.02):
        self.entity, self.speed = entity, float(speed)
        self.last: tuple[float, np.ndarray] | None = None
        self._speed_mps: float | None = None

    def _eval(self, s):
        p = np.asarray(s.pos[self.entity], dtype=float)
        last, self.last = self.last, (s.t, p.copy())
        if last is None or not 0.0 < s.t - last[0] <= self.GAP_S:
            self._speed_mps = None
            return None
        self._speed_mps = float(np.linalg.norm(p - last[1])) / (s.t - last[0])
        return self._speed_mps < self.speed

    def margin(self, s: State) -> float:
        if self._speed_mps is None:
            return -1.0
        return self.speed - self._speed_mps

    def _baseline(self, s):
        self.start_value = True


class _MotorsStopped(Check):
    """True while a robot's motors are off (the truth's `motors_stopped` fact; absent: the body does not fly). The case
    checks that the entity is a robot (`Case.check_names`)."""

    def __init__(self, world, entity):
        self.entity = entity

    def _eval(self, s):
        return bool(s.robot(self.entity, "motors_stopped", False))


class _Parked(_AtRest):
    """`at_rest` for a body that has stopped for good: still, not fallen, and for a flyer (a truth with
    `motors_stopped`) landed with its motors off. A ground body's truth has no `motors_stopped`, so it is parked when it
    is at rest and upright; a hover a hand's breadth up, or a body on its back, is not parked. The case checks that the
    entity is a robot (`Case.check_names`). Its start value is `at_rest`'s: True."""

    def __init__(self, world, entity, speed=0.1):
        super().__init__(world, entity, speed)

    def _eval(self, s):
        still = super()._eval(s)  # always evaluated, since it keeps the last position
        return still and not s.robot(self.entity, "fallen", False) and bool(s.robot(self.entity, "motors_stopped", True))

    def margin(self, s: State) -> float:
        m = super().margin(s)
        if s.robot(self.entity, "fallen", False):
            m = min(m, -1.0)
        if not bool(s.robot(self.entity, "motors_stopped", True)):
            m = min(m, -1.0)
        return m


class _Hit(_Decides, Check):
    """True in a tick in which a pellet the robot `shooter` fired stopped on `target` (the shooter's truth fact
    `struck`: rtb/mujoco/pellets.py), or on one of its attachments (`<target>/<name>`: rtb/mujoco/attachments.py),
    which is the robot as its parts are in a contact (rtb/core/safety.py). It holds for that tick alone, so a goal
    takes it in an `ever`. The case checks that the shooter is a robot (`Case.check_names`)."""

    def __init__(self, world, shooter, target):
        self.shooter, self.target = shooter, target

    def _eval(self, s):
        return any(e.split("/", 1)[0] == self.target for e in s.robot(self.shooter, "struck", ()) or ())


class _Loaded(_Decides, Check):
    """True while the robot's launcher holds a BB (its fact `rounds`: the magazine's and the chambered one; a robot
    without one, never). The hunt's stage after a supply pad."""

    def __init__(self, world, entity):
        self.entity = entity

    def _eval(self, s):
        return int(s.robot(self.entity, "rounds", 0) or 0) > 0

    def margin(self, s: State) -> float:
        return float(int(s.robot(self.entity, "rounds", 0) or 0)) - 0.5


class _OnPad(Check):
    """True while the robot's centre is over one of the match's supply pads, as the pads' service judges it (its fact
    `on_pad`, the pad's name: rtb/mujoco/supply.py's `Supply.on_pad`, the one owner of where a pad is); never on a plant
    without pads. The hunt's first stage, with `motors_stopped`: a drone that stage holds for is one the pad serves.
    The case checks that the entity is a robot and that the match has a `supply` (`Case.check_names`)."""

    def __init__(self, world, entity):
        self.entity = entity

    def _eval(self, s):
        return s.robot(self.entity, "on_pad") is not None


class _Fired(_Decides, Check):
    """True once a BB has left the robot's barrel this episode (its fact `shots`; a dry trip of the hammer is none)."""

    def __init__(self, world, entity):
        self.entity = entity

    def _eval(self, s):
        return int(s.robot(self.entity, "shots", 0) or 0) > 0

    def margin(self, s: State) -> float:
        return float(int(s.robot(self.entity, "shots", 0) or 0)) - 0.5


class _After(_Decides, Check):
    def __init__(self, world, seconds):
        self.seconds = float(seconds)

    def _eval(self, s):
        return s.t >= self.seconds

    def margin(self, s: State) -> float:
        return s.t - self.seconds


class _Upright(Check):
    """True while `entity`'s vertical up-axis z component stays within `max_deg` of vertical (`up_z >= cos(max_deg)`)."""

    def __init__(self, world, entity, max_deg=25.0):
        self.entity = entity
        self.max_deg = float(max_deg)
        if not 0.0 <= self.max_deg <= 180.0:
            raise ValueError(f"upright: max_deg must be in [0, 180], got {max_deg!r}")
        self.min_up_z = math.cos(math.radians(self.max_deg))
        self._start_up_z: float | None = None

    def _baseline(self, s: State) -> None:
        self._start_up_z = self._up_z(s)

    def _open(self, s: State) -> float:
        if self._start_up_z is None:
            return 0.0
        span = self.min_up_z - self._start_up_z
        if span <= 1e-4:
            return 0.0
        return float(min(1.0, max(0.0, (self._up_z(s) - self._start_up_z) / span)))

    def _up_z(self, s: State) -> float:
        val = s.robot(self.entity, "up_z")
        if val is not None:
            return float(val)
        obj_facts = s.extra.get("objects", {}).get(self.entity)
        if isinstance(obj_facts, dict) and "up_z" in obj_facts:
            return float(obj_facts["up_z"])
        extra_up = s.extra.get("up_z", {})
        if isinstance(extra_up, dict) and self.entity in extra_up:
            return float(extra_up[self.entity])
        return -1.0 if s.robot(self.entity, "fallen", False) else 1.0

    def _eval(self, s: State) -> bool:
        return self._up_z(s) >= self.min_up_z - 1e-9

    def margin(self, s: State) -> float:
        return self._up_z(s) - self.min_up_z


class _Aligned(Check):
    """True while `entity`'s planar heading (`yaw`) aligns with `yaw_deg` or `with_entity` (+ `offset_deg`) within `tol_deg`.

    `symmetry_deg` sets rotational equivalence (360 for directional heading, 180 for line-parallel alignment such as
    cutlery or rectangular trays, 90 for square symmetry).
    """

    def __init__(
        self,
        world,
        entity,
        yaw_deg=None,
        with_entity=None,
        offset_deg=0.0,
        tol_deg=20.0,
        symmetry_deg=360.0,
    ):
        self.entity = entity
        self.yaw_deg = None if yaw_deg is None else float(yaw_deg)
        self.with_entity = with_entity
        self.offset_deg = float(offset_deg)
        self.tol_deg = float(tol_deg)
        self.symmetry_deg = float(symmetry_deg)
        if (self.yaw_deg is None) == (self.with_entity is None):
            raise ValueError("aligned: give exactly one of `yaw_deg` or `with_entity`")
        if not 0.0 < self.tol_deg <= 180.0:
            raise ValueError(f"aligned: tol_deg must be in (0, 180], got {tol_deg!r}")
        if not 0.0 < self.symmetry_deg <= 360.0:
            raise ValueError(f"aligned: symmetry_deg must be in (0, 360], got {symmetry_deg!r}")
        self._start_err_deg: float | None = None

    @staticmethod
    def _entity_yaw_deg(s: State, name: str) -> float | None:
        ryaw = s.robot(name, "yaw")
        if ryaw is not None:
            return math.degrees(float(ryaw))
        ofacts = s.extra.get("objects", {}).get(name)
        if isinstance(ofacts, dict) and "yaw" in ofacts:
            return math.degrees(float(ofacts["yaw"]))
        frames = s.extra.get("object_frames", {})
        if isinstance(frames, dict) and name in frames:
            r = frames[name]
            return math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
        return None

    def _error_deg(self, s: State) -> float | None:
        y = self._entity_yaw_deg(s, self.entity)
        if y is None:
            return None
        if self.with_entity is not None:
            ref = self._entity_yaw_deg(s, self.with_entity)
            if ref is None:
                return None
            target = ref + self.offset_deg
        else:
            target = float(self.yaw_deg) + self.offset_deg
        period = self.symmetry_deg
        diff = ((y - target + 0.5 * period) % period) - 0.5 * period
        return abs(float(diff))

    def _baseline(self, s: State) -> None:
        self._start_err_deg = self._error_deg(s)

    def _open(self, s: State) -> float:
        err = self._error_deg(s)
        if err is None or self._start_err_deg is None:
            return 0.0
        before = max(0.0, self._start_err_deg - self.tol_deg)
        if before <= 1e-3:
            return 0.0
        rem = max(0.0, err - self.tol_deg)
        return float(min(1.0, max(0.0, 1.0 - rem / before)))

    def _eval(self, s: State) -> bool:
        err = self._error_deg(s)
        return err is not None and err <= self.tol_deg + 1e-9

    def margin(self, s: State) -> float:
        err = self._error_deg(s)
        if err is None:
            return -1.0
        return float(math.radians(self.tol_deg - err))


class _JointState(Check):
    """True while `entity`'s articulated joint `joint` sits within `[min, max]` or `target +/- tol`."""

    def __init__(self, world, entity, joint, target=None, tol=0.05, min=None, max=None):  # noqa: A002
        self.entity, self.joint = entity, str(joint)
        if target is not None:
            self.lo = float(target) - float(tol)
            self.hi = float(target) + float(tol)
        elif min is not None or max is not None:
            self.lo = -math.inf if min is None else float(min)
            self.hi = math.inf if max is None else float(max)
        else:
            raise ValueError("joint_state: give `target` (with optional `tol`) or `min`/`max` bounds")
        if self.lo > self.hi:
            raise ValueError(f"joint_state: min {self.lo} > max {self.hi}")
        self._start_val: float | None = None

    def _remaining_val(self, val: float) -> float:
        if val < self.lo:
            return float(self.lo - val)
        if val > self.hi:
            return float(val - self.hi)
        return 0.0

    def _baseline(self, s: State) -> None:
        self._start_val = self._value(s)

    def _open(self, s: State) -> float:
        val = self._value(s)
        if val is None or self._start_val is None:
            return 0.0
        before = self._remaining_val(self._start_val)
        if before <= 1e-4:
            return 0.0
        rem = self._remaining_val(val)
        return float(min(1.0, max(0.0, 1.0 - rem / before)))

    def _value(self, s: State) -> float | None:
        rjoints = s.robot(self.entity, "joints")
        if isinstance(rjoints, dict) and self.joint in rjoints:
            return float(rjoints[self.joint])
        ojoints = (s.extra.get("objects", {}).get(self.entity) or {}).get("joints")
        if isinstance(ojoints, dict) and self.joint in ojoints:
            return float(ojoints[self.joint])
        all_j = s.extra.get("joints", {})
        if isinstance(all_j, dict):
            key = f"{self.entity}/{self.joint}"
            if key in all_j:
                return float(all_j[key])
            # Only fall back to unqualified joint names for the default lone robot or single-entity scenes
            if (self.entity == "robot" or not any("/" in k for k in all_j)) and self.joint in all_j:
                return float(all_j[self.joint])
        return None

    def _eval(self, s: State) -> bool:
        val = self._value(s)
        return val is not None and self.lo - 1e-9 <= val <= self.hi + 1e-9

    def margin(self, s: State) -> float:
        val = self._value(s)
        if val is None:
            return -1.0
        lo_m = math.inf if math.isinf(self.lo) else val - self.lo
        hi_m = math.inf if math.isinf(self.hi) else self.hi - val
        return float(min(lo_m, hi_m))


def _at_least(parts, s, n):
    """Always sample every child, even when another one already determines the answer."""
    values = [part.sample(s) for part in parts]
    yes = values.count(True)
    if yes >= n:
        return True
    return False if yes + values.count(None) < n else None


class _All(Check):
    """All of its parts: the mean of the progress of those that earn."""

    composed = True

    def __init__(self, parts):
        self.parts = parts

    def _eval(self, s):
        return _at_least(self.parts, s, len(self.parts))

    def _open(self, s):
        earned = [p for p in (part.progress(s) for part in self.parts) if p is not None]
        return sum(earned) / len(earned) if earned else None

    _held = _open

    def margin(self, s: State) -> float:
        return min((p.margin(s) for p in self.parts), default=1.0)


class _Any(Check):
    """Any of its parts: the best progress of those that earn."""

    composed = True

    def __init__(self, parts):
        self.parts = parts

    def _eval(self, s):
        return _at_least(self.parts, s, 1)

    def _open(self, s):
        earned = [p for p in (part.progress(s) for part in self.parts) if p is not None]
        return max(earned) if earned else None

    _held = _open

    def margin(self, s: State) -> float:
        return max((p.margin(s) for p in self.parts), default=-1.0)


class _Count(Check):
    """True when at least `at_least` of `parts` hold; STL margin is the `at_least`-th largest child margin."""

    composed = True

    def __init__(self, parts, at_least: int):
        self.parts = parts
        self.at_least = int(at_least)
        if self.at_least < 0:
            raise ValueError(f"count: at_least must be >= 0, got {at_least!r}")

    def _eval(self, s):
        return _at_least(self.parts, s, self.at_least)

    def _open(self, s):
        if self.at_least == 0:
            return 1.0
        vals = sorted(((p.progress(s) or 0.0) for p in self.parts), reverse=True)
        top = vals[:self.at_least]
        return sum(top) / self.at_least if top else 0.0

    _held = _open

    def margin(self, s: State) -> float:
        if self.at_least == 0:
            return 1.0
        if len(self.parts) < self.at_least:
            return -1.0
        margins = sorted((p.margin(s) for p in self.parts), reverse=True)
        return float(margins[self.at_least - 1])


class _Not(Check):
    """The part not holding. It is kept (left out) or broken (0) and is never open: an absence is the world's to give,
    and a robot that makes it true (a flyer's `not motors_stopped`, by taking off where it spawned) has earned nothing."""

    def __init__(self, part):
        self.part = part

    def _eval(self, s):
        val = self.part.sample(s)
        return None if val is None else not val

    def progress(self, s):
        return 0.0 if self.start_value and self.now is False else None

    def margin(self, s: State) -> float:
        return -self.part.margin(s)
