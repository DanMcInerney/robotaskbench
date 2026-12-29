"""Signal Temporal Logic margins, for diagnosis alone: `STLTracker` samples every leaf's margin for
`world/predicates.jsonl`, and `unmet` says from them what of a goal was not met (`rtb autopsy`)."""

from __future__ import annotations

import math
import re
from types import SimpleNamespace
from typing import Any

from .leaves import Check, _Any, _AtRest, _Not
from .state import State
from .temporal import _Always, _Ever, _HeldFor, _Then


def labelled(check: Check) -> dict[str, Check]:
    """The leaves of a check by the name each margin has in a row: a repeated one gets `#2`, `#3`."""
    counts: dict[str, int] = {}
    out: dict[str, Check] = {}
    for leaf in (c for c, _ in check.nodes() if c.op):
        base = leaf.label()
        counts[base] = counts.get(base, 0) + 1
        out[base if counts[base] == 1 else f"{base}#{counts[base]}"] = leaf
    return out


def margin(check: Check, s: State) -> float:
    """-1 where the world lacks what it reads: a part of a `then` whose turn has not come is asked too."""
    try:
        return round(float(check.margin(s)), 4)
    except (KeyError, ValueError, TypeError):
        return -1.0


def leaf_margins(check: Check, s: State) -> dict[str, float]:
    return {name: margin(leaf, s) for name, leaf in labelled(check).items()}


class STLTracker:
    PERIOD_S = 0.05

    def __init__(self, root: Check):
        self.root, self.leaves = root, labelled(root)
        self.rows: list[dict[str, Any]] = []
        self.sampled_t = -math.inf
        self.last: State | None = None

    def update(self, s: State) -> None:
        self.last = s
        if s.t - self.sampled_t >= self.PERIOD_S - 1e-6:
            self._sample(s)

    def _sample(self, s: State) -> None:
        self.sampled_t = s.t
        self.rows.append({"t": round(s.t, 3), "rho": margin(self.root, s),
                          "leaves": {name: margin(leaf, s) for name, leaf in self.leaves.items()}})

    def summary(self) -> dict[str, Any] | None:
        if self.last is None:
            return None
        if self.last.t > self.sampled_t + 1e-6:
            self._sample(self.last)
        rho = [row["rho"] for row in self.rows]
        worst = min(((m, row["t"], name) for row in self.rows for name, m in row["leaves"].items()),
                    key=lambda one: one[0], default=None)
        return {"final": rho[-1], "min": min(rho), "max": max(rho),
                **({"worst_leaf": {"name": worst[2], "margin": worst[0], "t": worst[1]}} if worst else {})}


def asked(leaf: Check, wanted: bool) -> str:
    verbs = r" (?=touching|holding|in|parked|at rest|within|following)"
    return leaf.need() if wanted else re.sub(verbs, " not ", leaf.need(), count=1)


class _Reading:
    """One leaf of a finished goal, answering from its rows, with each tick at which the goal asked for it."""

    def __init__(self, label: str, leaf: Check):
        self.label, self.leaf = label, leaf
        self.asked: list[tuple[float, float]] = []  # (margin, t)
        leaf.sample, leaf.margin = self.sample, self.margin

    def margin(self, row) -> float:
        return float(row.leaves.get(self.label, -1.0))

    def sample(self, row) -> bool | None:
        m = self.margin(row)
        if isinstance(self.leaf, _AtRest) and m <= -1.0 and not self.asked:
            return None  # a speed takes two ticks
        self.asked.append((m, row.t))
        self.leaf.now = self.leaf.start_value = m >= 0.0  # start_value is for progress, unread here
        return self.leaf.now

    def when(self, held: bool) -> list[float]:
        return [t for m, t in self.asked if (m >= 0.0) is held]


def unmet(check: Check, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What kept a finished goal from being met: its `rows` go through `check`, one compiled for this. Each entry is a
    leaf (`check`), its `need` in words and its `state`: `unmet` (with the value `reached`, any nearer `best`, and
    `met_until`), `broken` at `t`, `brief` (met, but not for long enough), or `not_reached` (a part of a `then` whose
    turn never came)."""
    readings = {leaf: _Reading(label, leaf) for label, leaf in labelled(check).items()}
    row = SimpleNamespace(t=0.0, leaves={})

    def leaves(part: Check, wanted: bool = True) -> list[tuple[_Reading, bool]]:
        return [(readings[c], w) for c, w in part.nodes(wanted) if c in readings]

    latches = [c for c, _ in check.nodes() if isinstance(c, _Always)]
    broke: dict[Check, tuple[float, list[tuple[_Reading, bool]]]] = {}  # when each latch broke, and by which leaves
    for r in rows:
        row = SimpleNamespace(t=float(r["t"]), leaves=r.get("leaves") or {})
        check.sample(row)
        for latch in latches:
            if latch.broken and latch not in broke:
                broke[latch] = row.t, [(r, w) for r, w in leaves(latch) if r.leaf.now is not w]

    def entry(r: _Reading, wanted: bool, state: str, **more) -> dict[str, Any]:
        return {"check": r.label, "need": asked(r.leaf, wanted), "state": state,
                "of": [n for n in (getattr(r.leaf, k, None) for k in ("entity", "a", "b")) if n], **more}

    def walk(part: Check, wanted: bool = True) -> list[dict[str, Any]]:
        if part.now is wanted:
            return []
        if isinstance(part, _Not):
            return walk(part.part, not wanted)
        if isinstance(part, _Then):
            asked = {r.leaf.need() for p in part.parts[:part.stage + 1] for r, _ in leaves(p)}
            return walk(part.current, wanted) + [entry(r, w, "not_reached") for p in part.parts[part.stage + 1:]
                                                 for r, w in leaves(p) if r.leaf.need() not in asked]
        if isinstance(part, _HeldFor) and part.since is not None:
            return [{"check": "held_for", "need": f"the goal held for {part.seconds:g} s", "state": "brief", "of": [],
                     "reached": f"{row.t - part.since:.1f} s"}]
        if isinstance(part, _Ever):  # had it been met at any tick, in all its leaves at once
            found = walk(part.part, wanted)
            return [u for u in found if "met_until" not in u] or found
        if part in broke:
            t, blamed = broke[part]
            return [entry(r, w, "broken", t=t, reached=r.leaf.reached((min if w else max)(r.asked)[0]))
                    for r, w in blamed]
        if isinstance(part, _Any) and wanted and part.parts:  # the way that came nearest
            return walk(max(part.parts, key=lambda p: p.margin(row)), wanted)
        if part not in readings:
            return [u for p in part.parts for u in walk(p, wanted)]
        r = readings[part]
        if not r.asked:
            return [entry(r, wanted, "not_reached")]
        last, (best, best_t) = r.margin(row), max(r.asked, key=lambda a: a[0])
        nearer = part.graded and wanted and best - last > max(1e-3, 0.02 * abs(last))
        nearer = nearer and not (best >= 0.0 and best_t == r.asked[0][1])  # as it was given, which is no feat
        return [entry(r, wanted, "unmet", reached=part.reached(last),
                      **({"best": part.reached(best), "best_t": best_t} if nearer else {}),
                      **({"met_until": r.when(wanted)[-1]} if r.when(wanted) else {}))]

    found = walk(check) if rows else []
    return list({u["need"]: u for u in reversed(found)}.values())[::-1]  # a leaf the goal repeats is told once
