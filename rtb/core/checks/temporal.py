"""The combinators that keep time: then, held_for, ever and never."""

from __future__ import annotations

from .leaves import Check


class _Then(Check):
    """Parts that become true one after another (see `then` in the package docstring); then true while the last part
    holds. Its progress is the parts done since it started plus the share of the current one, over the parts it had
    left then. `arm_last`: the last part, too, must become true after the one before; a claim's basis's does not
    (`compile_claim_basis`)."""

    composed = True

    def __init__(self, parts, arm_last: bool = True):
        if not parts:
            raise ValueError("then: give at least one check")
        self.parts, self.stage, self.armed = parts, 0, True  # armed: the current part has been false since the last
        self.arm_last = arm_last
        self.stage0 = 0  # the stage it started at
        self.current = parts[0]  # the part evaluated last (only the current one is)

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
    """True once the inner check has been true continuously for `seconds`. Its start value and its progress are the
    inner check's: the hold is time, which earns nothing."""

    def __init__(self, part, seconds):
        self.part, self.seconds, self.since = part, float(seconds), None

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
    """True from the first tick the inner check holds, for the rest of the episode. Its start value is the inner
    check's; its progress is 1 once latched, else the inner check's."""

    def __init__(self, part):
        self.part, self.seen = part, False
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


class _Never(Check):
    """True until the inner check first holds; false from then on."""

    def __init__(self, part):
        self.part, self.broken = part, False
        self._min_neg: float | None = None

    def _eval(self, s):
        hit = self.part.sample(s)
        if hit is None:
            return False if self.broken else None
        neg = -float(self.part.margin(s))
        self._min_neg = neg if self._min_neg is None else min(self._min_neg, neg)
        self.broken = hit or self.broken
        return not self.broken

    def margin(self, s):
        if self._min_neg is None:
            return -float(self.part.margin(s))
        return self._min_neg


class _Always(Check):
    """STL Global invariant (`always: <check>`): true while `part` has held on every tick; false forever once violated."""

    def __init__(self, part):
        self.part, self.broken = part, False
        self._min_margin: float | None = None

    def _eval(self, s):
        ok = self.part.sample(s)
        if ok is None:
            return False if self.broken else None
        m = float(self.part.margin(s))
        self._min_margin = m if self._min_margin is None else min(self._min_margin, m)
        self.broken = (not ok) or self.broken
        return not self.broken

    def margin(self, s):
        if self._min_margin is None:
            return float(self.part.margin(s))
        return self._min_margin


class _If(Check):
    """Conditional branch (`if: {cond, then, else?, latch?}`): evaluates `then` if `cond` holds, else `else` (or
    vacuously True when `else` is omitted). When `latch=True` (default), `cond` is latched on the first measurement so moving
    an object does not flip the branch mid-task."""

    def __init__(self, cond: Check, then_part: Check, else_part: Check | None = None, latch: bool = True):
        self.cond = cond
        self.then_part = then_part
        self.else_part = else_part
        self.latch = bool(latch)
        self.taken: bool | None = None  # True -> then_part, False -> else_part
        self.parts = [p for p in (cond, then_part, else_part) if p is not None]

    def _eval(self, s):
        if self.taken is None or not self.latch:
            self.taken = self.cond.sample(s)
        if self.taken is None:
            return None
        branch = self.then_part if self.taken else self.else_part
        return True if branch is None else branch.sample(s)

    def progress(self, s):
        if self.taken is None:
            return None
        branch = self.then_part if self.taken else self.else_part
        return None if branch is None else branch.progress(s)

    def margin(self, s):
        if self.latch:
            if self.taken is None:
                c_margin = float(self.cond.margin(s))
                branch = self.then_part if c_margin >= 0.0 else self.else_part
                return -c_margin if branch is None else float(branch.margin(s))
            branch = self.then_part if self.taken else self.else_part
            return -float(self.cond.margin(s)) if branch is None else float(branch.margin(s))
        mc = float(self.cond.margin(s))
        mt = float(self.then_part.margin(s))
        me = -mc if self.else_part is None else float(self.else_part.margin(s))
        return float(max(min(mc, mt), min(-mc, me)))


class _Fallback(Check):
    """Ordered fallback (`fallback: [primary, secondary, ...]`): succeeds if any option succeeds, tracking which
    fallback index matched (`active_index`)."""

    def __init__(self, parts: list[Check]):
        if not parts:
            raise ValueError("fallback: give at least one check")
        self.parts = parts
        self.active_index: int = 0

    def _eval(self, s):
        results = [p.sample(s) for p in self.parts]
        for i, ok in enumerate(results):
            if ok:
                self.active_index = i
                return True
        return None if None in results else False

    def progress(self, s):
        vals = [p.progress(s) for p in self.parts]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    def margin(self, s):
        margins = [float(p.margin(s)) for p in self.parts]
        return max(margins) if margins else -1.0


class _On(Check):
    """Reactive event trigger (`on: {event, do, must_trigger?}`): watches `event`; once `event` triggers, `do` must
    succeed. With `must_trigger=False` (default, reactive handler), holds vacuously if `event` never triggers; with
    `must_trigger=True`, requires `event` to trigger and then `do` to hold."""

    def __init__(self, event: Check, do: Check, must_trigger: bool = False):
        self.event = event
        self.do = do
        self.must_trigger = bool(must_trigger)
        self.triggered = False
        self.parts = [event, do]

    def _eval(self, s):
        if not self.triggered:
            event = self.event.sample(s)
            if event is None:
                return None
            if not event:
                return not self.must_trigger
            self.triggered = True
        return self.do.sample(s)

    def progress(self, s):
        if self.triggered:
            return self.do.progress(s)
        return self.event.progress(s) if self.must_trigger else 1.0

    def margin(self, s):
        if self.triggered:
            return float(self.do.margin(s))
        me = float(self.event.margin(s))
        if self.must_trigger:
            return me
        return float(max(-me, float(self.do.margin(s))))
