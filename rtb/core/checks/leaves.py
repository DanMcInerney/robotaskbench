"""`Check`, the leaves that name no place and no other thing, and all, any, count and not."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np

from .state import State

# The most that an unmet goal shows of its progress: a leaf's measure is simpler than its verdict, and could read as 1.
SHORT_OF_DONE = 1.0 - 1e-4


class Check:
    """A node of a check tree, called exactly once a tick.

    `progress(s)` moves no verdict. A node that was true at its start earns None (left out) while it stays true and 0.0
    once it breaks. One that was false earns 1.0 once it holds, else what `_open` says, for a leaf at most
    SHORT_OF_DONE."""

    op = ""  # a leaf's name in a case file
    parts: Sequence[Check] = ()  # what a combinator is made of
    turns = False  # a combinator that wants its part not to hold
    names: tuple[str, ...] = ()  # the arguments that name an entity
    graded = False  # whether its margin comes nearer as the robot does
    now: bool | None = None
    start_value: bool | None = None

    def nodes(self, wanted: bool = True) -> Iterator[tuple[Check, bool]]:
        """This check and all under it, outermost first, each with whether it is wanted to hold."""
        yield self, wanted
        for part in self.parts:
            yield from part.nodes(wanted != self.turns)

    def __call__(self, s: State) -> bool:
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

    def _baseline(self, s: State) -> None:
        """Called once, at the first known evaluation: records what `_open` measures progress from."""

    def _open(self, s: State) -> float | None:
        return 0.0

    def _held(self, s: State) -> float | None:
        return 1.0

    def progress(self, s: State) -> float | None:
        if self.start_value is None or self.now is None:
            return None
        if self.start_value:
            return None if self.now else 0.0
        if self.now:
            return self._held(s)
        earned = self._open(s)
        return min(earned, SHORT_OF_DONE) if self.op and earned is not None else earned

    def margin(self, s: State) -> float:
        """The signed margin of Signal Temporal Logic, >= 0 when holding. It alters no verdict and no score."""
        return 1.0 if self.now else -1.0

    def label(self) -> str:
        return self.op

    def need(self) -> str:
        return self.label()

    def reached(self, margin: float) -> str:
        return "yes" if margin >= 0 else "no"


class _Nearing(Check):
    """A leaf whose progress is the share gone of what was left to do at its start."""

    graded = True
    first: float | None = None  # what was left then

    def left(self, s: State) -> float | None:  # pragma: no cover - interface
        """None where the world does not say."""
        raise NotImplementedError

    def _baseline(self, s):
        self.first = self.left(s)

    def _open(self, s):
        left = self.left(s)
        if left is None or self.first is None or self.first <= 1e-4:
            return 0.0
        return 1.0 - min(1.0, left / self.first)


def length(m: float) -> str:
    return f"{m * 1000:.1f} mm" if m < 0.01 else f"{m * 100:.3g} cm" if m < 0.995 else f"{m:.2f} m"


class _AtRest(Check):
    """True while the entity moves slower than `speed` (m/s), pending at first and after a gap of more than GAP_S. It
    counts as true at the start: things spawn still, and settle."""

    op = "at_rest"
    names = ("entity",)

    GAP_S = 0.15

    def __init__(self, world, entity, speed=0.02, ctx=None):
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
        return -1.0 if self._speed_mps is None else self.speed - self._speed_mps

    def _baseline(self, s):
        self.start_value = True

    def label(self):
        return f"at_rest({self.entity}<{self.speed:g})"

    def need(self):
        return f"{self.entity} at rest"

    def reached(self, margin):
        return "moving" if margin <= -1.0 else f"moving at {self.speed - margin:.2f} m/s"


class _MotorsStopped(Check):
    """By its kit's own state. False for a body that does not fly."""

    op = "motors_stopped"
    names = ("entity",)

    def __init__(self, world, entity, ctx=None):
        self.entity = entity

    def _eval(self, s):
        return bool(s.robot(self.entity, "motors_stopped", False))

    def label(self):
        return f"motors_stopped({self.entity})"


class _Parked(_AtRest):
    """`at_rest` for a robot that has stopped for good: not fallen, and a flyer landed with its motors off."""

    op = "parked"

    def __init__(self, world, entity, speed=0.1, ctx=None):
        super().__init__(world, entity, speed)

    def _eval(self, s):
        still = super()._eval(s)  # always evaluated: it keeps the last position
        return still and self._stands(s)

    def _stands(self, s) -> bool:
        return not s.robot(self.entity, "fallen", False) and bool(s.robot(self.entity, "motors_stopped", True))

    def margin(self, s: State) -> float:
        return super().margin(s) if self._stands(s) else min(super().margin(s), -1.0)

    def label(self):
        return f"parked({self.entity})"

    def need(self):
        return f"{self.entity} parked"

    def reached(self, margin):
        return "moving, fallen or its motors running" if margin <= -1.0 else super().reached(margin)


class _After(Check):
    op = "after"

    def __init__(self, world, seconds, ctx=None):
        self.seconds = float(seconds)

    def progress(self, s: State) -> float | None:
        return None  # time passes by itself: it only decides success

    def _eval(self, s):
        return s.t >= self.seconds

    def margin(self, s: State) -> float:
        return s.t - self.seconds

    def label(self):
        return f"after({self.seconds:g}s)"


class _Upright(_Nearing):
    op = "upright"
    names = ("entity",)

    def __init__(self, world, entity, max_deg=25.0, ctx=None):
        self.entity = entity
        self.max_deg = float(max_deg)
        if not 0.0 <= self.max_deg <= 180.0:
            raise ValueError(f"upright: max_deg must be in [0, 180], got {max_deg!r}")
        self.min_up_z = math.cos(math.radians(self.max_deg))

    def left(self, s: State) -> float:
        return max(0.0, self.min_up_z - self._up_z(s))

    def _up_z(self, s: State) -> float:
        up_z = s.robot(self.entity, "up_z", s.extra.get("objects", {}).get(self.entity, {}).get("up_z"))
        if up_z is None:
            return -1.0 if s.robot(self.entity, "fallen", False) else 1.0
        return float(up_z)

    def _eval(self, s: State) -> bool:
        return self._up_z(s) >= self.min_up_z - 1e-9

    def margin(self, s: State) -> float:
        return self._up_z(s) - self.min_up_z

    def label(self):
        return f"upright({self.entity}<={self.max_deg:g}deg)"

    def need(self):
        return f"{self.entity} within {self.max_deg:g} degrees of upright"

    def reached(self, margin):
        return f"tilted {math.degrees(math.acos(max(-1.0, min(1.0, margin + self.min_up_z)))):.0f} degrees"


class _Aligned(_Nearing):
    """True while the entity's yaw is within `tol_deg` of `yaw_deg`, or of `with_entity`'s plus `offset_deg`.
    `symmetry_deg` is the turn that changes nothing: 360 for a heading, 180 for a tray, 90 for a square."""

    op = "aligned"
    names = ("entity", "with_entity")

    def __init__(self, world, entity, yaw_deg=None, with_entity=None, offset_deg=0.0, tol_deg=20.0, symmetry_deg=360.0,
                 ctx=None):
        self.entity, self.with_entity = entity, with_entity
        self.yaw_deg = None if yaw_deg is None else float(yaw_deg)
        self.offset_deg, self.tol_deg, self.symmetry_deg = float(offset_deg), float(tol_deg), float(symmetry_deg)
        if (yaw_deg is None) == (with_entity is None):
            raise ValueError("aligned: give exactly one of `yaw_deg` or `with_entity`")
        if not 0.0 < self.tol_deg <= 180.0:
            raise ValueError(f"aligned: tol_deg must be in (0, 180], got {tol_deg!r}")
        if not 0.0 < self.symmetry_deg <= 360.0:
            raise ValueError(f"aligned: symmetry_deg must be in (0, 360], got {symmetry_deg!r}")

    @staticmethod
    def _yaw_deg(s: State, name: str) -> float | None:
        yaw = s.robot(name, "yaw", s.extra.get("objects", {}).get(name, {}).get("yaw"))
        return None if yaw is None else math.degrees(float(yaw))

    def _error_deg(self, s: State) -> float | None:
        yaw = self._yaw_deg(s, self.entity)
        to = self.yaw_deg if self.with_entity is None else self._yaw_deg(s, self.with_entity)
        if yaw is None or to is None:
            return None
        half = 0.5 * self.symmetry_deg
        return abs((yaw - (to + self.offset_deg) + half) % self.symmetry_deg - half)

    def left(self, s: State) -> float | None:
        err = self._error_deg(s)
        return None if err is None else max(0.0, err - self.tol_deg)

    def _eval(self, s: State) -> bool:
        err = self._error_deg(s)
        return err is not None and err <= self.tol_deg + 1e-9

    def margin(self, s: State) -> float:
        err = self._error_deg(s)
        return -1.0 if err is None else math.radians(self.tol_deg - err)

    def label(self):
        to = self.with_entity if self.with_entity is not None else f"{self.yaw_deg:g}deg"
        return f"aligned({self.entity}~{to}+/-{self.tol_deg:g}deg)"

    def need(self):
        to = f"{self.with_entity}'s heading" if self.with_entity else f"a heading of {self.yaw_deg:g} degrees"
        return f"{self.entity} within {self.tol_deg:g} degrees of {to}"

    def reached(self, margin):
        return f"{self.tol_deg - math.degrees(margin):.0f} degrees off"


class _JointState(_Nearing):
    op = "joint_state"
    names = ("entity",)

    def __init__(self, world, entity, joint, target=None, tol=0.05, min=None, max=None, ctx=None):  # noqa: A002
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

    def left(self, s: State) -> float | None:
        at = self._value(s)
        return None if at is None else max(0.0, self.lo - at, at - self.hi)

    def _value(self, s: State) -> float | None:
        thing = s.extra.get("objects", {}).get(self.entity, {}).get("joints", {})
        return {**thing, **s.robot(self.entity, "joints", {})}.get(self.joint)

    def _eval(self, s: State) -> bool:
        at = self._value(s)
        return at is not None and self.lo - 1e-9 <= at <= self.hi + 1e-9

    def margin(self, s: State) -> float:
        at = self._value(s)
        return -1.0 if at is None else min(at - self.lo, self.hi - at)

    def label(self):
        return f"joint_state({self.entity}.{self.joint})"

    def need(self):
        within = (f"at least {self.lo:g}" if math.isinf(self.hi) else f"at most {self.hi:g}" if math.isinf(self.lo)
                  else f"between {self.lo:g} and {self.hi:g}")
        return f"{self.entity} {self.joint} {within}"

    def reached(self, margin):
        if math.isinf(self.lo) or math.isinf(self.hi):
            return f"{self.lo + margin if math.isinf(self.hi) else self.hi - margin:.4g}"
        return f"off by {-margin:.3g}"


def _at_least(parts, s, n):
    """Samples every child, even once the answer is known, so that their timers stay current."""
    values = [part.sample(s) for part in parts]
    yes = values.count(True)
    if yes >= n:
        return True
    return False if yes + values.count(None) < n else None


class _Several(Check):
    """Its progress is made of its parts' own, for as long as it runs."""

    def __init__(self, parts):
        self.parts = parts

    def _earned(self, s) -> list[float]:
        return [p for p in (part.progress(s) for part in self.parts) if p is not None]

    def _held(self, s):
        return self._open(s)


class _All(_Several):
    """Its progress is the mean of the parts that earn."""

    def _eval(self, s):
        return _at_least(self.parts, s, len(self.parts))

    def _open(self, s):
        earned = self._earned(s)
        return sum(earned) / len(earned) if earned else None

    def margin(self, s: State) -> float:
        return min((p.margin(s) for p in self.parts), default=1.0)


class _Any(_Several):
    """Its progress is the best of the parts that earn."""

    def _eval(self, s):
        return _at_least(self.parts, s, 1)

    def _open(self, s):
        return max(self._earned(s), default=None)

    def margin(self, s: State) -> float:
        return max((p.margin(s) for p in self.parts), default=-1.0)


class _Count(_Several):
    """True when at least `at_least` parts hold; its margin is the `at_least`-th largest."""

    def __init__(self, parts, at_least: int):
        super().__init__(parts)
        self.at_least = at_least
        if at_least < 0:
            raise ValueError(f"count: at_least must be >= 0, got {at_least!r}")

    def _eval(self, s):
        return _at_least(self.parts, s, self.at_least)

    def _open(self, s):
        best = sorted(self._earned(s), reverse=True)[:self.at_least]
        return sum(best) / self.at_least if self.at_least else 1.0

    def margin(self, s: State) -> float:
        if self.at_least == 0:
            return 1.0
        if len(self.parts) < self.at_least:
            return -1.0
        return sorted((p.margin(s) for p in self.parts), reverse=True)[self.at_least - 1]


class _Not(Check):
    """Never open: an absence is the world's to give, and a robot that brings it about has earned nothing."""

    turns = True

    def __init__(self, part):
        self.part, self.parts = part, [part]

    def _eval(self, s):
        val = self.part.sample(s)
        return None if val is None else not val

    def progress(self, s):
        return 0.0 if self.start_value and self.now is False else None

    def margin(self, s: State) -> float:
        return -self.part.margin(s)
