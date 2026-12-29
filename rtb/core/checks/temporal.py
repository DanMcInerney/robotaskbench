"""The combinators that remember: then, held_for, ever, always and never."""

from __future__ import annotations

from .leaves import Check


class _Then(Check):
    """Parts that become true one after another; then true while the last holds. A later part counts only once it has
    been false since the one before it held (`arm_last`: the last part too)."""

    def __init__(self, parts, arm_last: bool = True):
        if not parts:
            raise ValueError("then: give at least one check")
        self.parts, self.stage, self.armed = parts, 0, True  # the current part has been false since the last
        self.arm_last = arm_last
        self.stage0 = 0  # the stage it started at
        self.current = parts[0]  # the only part evaluated this tick

    def _eval(self, s):
        if self.stage == len(self.parts):
            self.current = self.parts[-1]
            return self.current.sample(s)
        self.current = self.parts[self.stage]
        ok = self.current.sample(s)
        if ok is None:
            return None
        if not ok:
            self.armed = True
            return False
        if not self.armed and (self.arm_last or self.stage < len(self.parts) - 1):
            return False  # already true when the part before it held: it must become true afterwards
        self.stage += 1
        if self.stage == len(self.parts):
            return True
        self.armed = False
        return False

    def _baseline(self, s):
        self.stage0 = self.stage

    def _open(self, s):
        n = len(self.parts)
        done = min(self.stage, n - 1)  # a finished then whose last part has lapsed is judged on that part
        here = self.parts[done].progress(s)
        return (done - self.stage0 + (here or 0.0)) / (n - self.stage0)

    def margin(self, s):
        return float(self.current.margin(s))


class _HeldFor(Check):
    """True once the part has been true for `seconds` without a break. The hold is time, which earns nothing."""

    def __init__(self, part, seconds):
        self.part, self.parts, self.seconds, self.since = part, [part], float(seconds), None

    @property
    def start_value(self):
        return self.part.start_value

    def _eval(self, s):
        value = self.part.sample(s)
        if value:
            self.since = s.t if self.since is None else self.since
            return s.t - self.since >= self.seconds - 1e-9
        self.since = None
        return value

    def progress(self, s):
        return self.part.progress(s)

    def margin(self, s):
        inner = float(self.part.margin(s))
        if self.since is not None and inner >= -1e-9:
            return float((s.t - self.since) - self.seconds)
        return float(min(-self.seconds, inner))


class _Ever(Check):
    def __init__(self, part):
        self.part, self.parts, self.seen = part, [part], False
        self._max_margin: float | None = None

    @property
    def start_value(self):
        return self.part.start_value

    def _eval(self, s):
        ok = self.part.sample(s)
        if ok is None:
            return True if self.seen else None
        m = float(self.part.margin(s))
        self._max_margin = m if self._max_margin is None else max(self._max_margin, m)
        self.seen = ok or self.seen  # evaluated every tick, so inner timers stay current
        return self.seen

    def progress(self, s):
        return 1.0 if self.seen else self.part.progress(s)

    def margin(self, s):
        if self._max_margin is None:
            return float(self.part.margin(s))
        return self._max_margin


class _Always(Check):
    """`always`, or with `turns` `never`: true until its part is not as it should be, then false for good."""

    def __init__(self, part, turns: bool = False):
        self.part, self.parts, self.turns, self.broken = part, [part], turns, False
        self._min_margin: float | None = None

    def _eval(self, s):
        ok = self.part.sample(s)
        if ok is None:
            return False if self.broken else None
        self._min_margin = self._margin(s) if self._min_margin is None else min(self._min_margin, self._margin(s))
        self.broken = self.broken or ok is self.turns
        return not self.broken

    def _margin(self, s) -> float:
        return float(-self.part.margin(s) if self.turns else self.part.margin(s))

    def margin(self, s):
        return self._margin(s) if self._min_margin is None else self._min_margin
