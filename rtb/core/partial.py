"""Accurate universal partial scoring, hierarchical leaf breakdowns & weighted milestones (`rtb/core/partial.py`).

Engine-free (zero MuJoCo/Blender imports). Gives EVERY task:
1. Transparent per-leaf breakdown (`progress`, `peak_progress`, `satisfied`, `first_satisfied_t`, `margin`)
2. Peak progress (`peak_progress`) & time-weighted Progress AUC (`progress_auc`) across the episode
3. Optional declarative weighted `milestones:` (each with any RTB check expression, `weight > 0`, and
   `latch: bool = True`), enabling crystal-clear multi-stage partial credit on complex manipulation and
   long-horizon tasks while preserving strict ungameability (inaction = 0.0, partial <= PARTIAL_MAX).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .checks import SHORT_OF_DONE, Check, State, claim_basis, compile_check, compile_claim_basis
from .checks.stl import _collect_leaves, describe_leaf
from .world import WorldMap


class MilestoneSpec(BaseModel):
    """One declarative weighted milestone for accurate multi-stage partial credit on a Case."""

    model_config = ConfigDict(extra="forbid")
    name: str
    check: dict[str, Any]
    weight: float = Field(default=1.0, gt=0.0)
    latch: bool = True


class _TrackedLeaf:
    __slots__ = ("label", "check", "peak", "satisfied", "first_t", "last_progress", "last_margin")

    def __init__(self, label: str, check: Check):
        self.label = label
        self.check = check
        self.peak: float = 0.0
        self.satisfied: bool = False
        self.first_t: float | None = None
        self.last_progress: float = 0.0
        self.last_margin: float = -1.0


class _TrackedMilestone:
    __slots__ = ("spec", "check", "basis", "achieved", "achieved_t", "last_credit", "peak_credit")

    def __init__(self, spec: MilestoneSpec, check: Check, basis: Check):
        self.spec = spec
        self.check = check
        self.basis = basis  # its condition: the check less its last hold (`claim_basis`), or the check itself
        self.achieved: bool = False
        self.achieved_t: float | None = None
        self.last_credit: float = 0.0
        self.peak_credit: float = 0.0


class PartialScoreTracker:
    """Tracks continuous per-leaf progress, peak progress, Progress AUC, and optional weighted milestones."""

    def __init__(
        self,
        milestones: list[MilestoneSpec],
        success_check: Check,
        world: WorldMap,
        ctx: dict[str, Any],
    ):
        self.success_check = success_check
        self._milestones: list[_TrackedMilestone] = []
        for m in milestones:
            check = compile_check(m.check, world, ctx)
            held = claim_basis(m.check) != m.check  # it ends in a hold, which is time and earns nothing
            self._milestones.append(_TrackedMilestone(
                m, check, compile_claim_basis(m.check, world, ctx) if held else check))
        raw_leaves: list[Check] = []
        _collect_leaves(success_check, raw_leaves)
        counts: dict[str, int] = {}
        self._leaves: list[_TrackedLeaf] = []
        for leaf in raw_leaves:
            base = describe_leaf(leaf)
            counts[base] = counts.get(base, 0) + 1
            label = base if counts[base] == 1 else f"{base}#{counts[base]}"
            self._leaves.append(_TrackedLeaf(label, leaf))

        self.peak_progress: float = 0.0
        self._auc_num: float = 0.0
        self._auc_den: float = 0.0

    @property
    def has_milestones(self) -> bool:
        return bool(self._milestones)

    def update(self, s: State, dt: float, moved: bool, met: bool) -> None:
        """One tick, after the referee evaluated the success tree on `s`: `moved` is whether the robot has moved, and
        `met` whether the goal's condition has held at some tick up to this one (`progress`)."""
        # 1. Update declared milestones (each compiled against the shared referee ctx!)
        for tm in self._milestones:
            ok = bool(tm.check(s))
            there = ok if tm.basis is tm.check else bool(tm.basis(s))  # all it lacks, if anything, is its hold's time
            # Never latch a milestone before the robot has actually moved (ungameability: DoNothing/twitch = 0.0).
            if ok and moved and tm.check.start_value is not None and not tm.achieved:
                tm.achieved = True
                tm.achieved_t = round(s.t, 3)
            if not moved:
                credit = 0.0
            elif tm.spec.latch and tm.achieved:
                credit = 1.0
            elif ok:
                credit = 1.0
            else:  # not holding: its check's progress, and short of full unless its condition holds (the goal's rule)
                p = tm.check.progress(s)
                credit = float(min(1.0 if there else SHORT_OF_DONE, max(0.0, p))) if p is not None else 0.0
            tm.last_credit = credit
            if credit > tm.peak_credit:
                tm.peak_credit = credit

        # 2. Observe per-leaf progress & margins from the already-evaluated success tree
        for tl in self._leaves:
            sat = bool(tl.check.now)
            if sat and tl.first_t is None:
                tl.first_t = round(s.t, 3)
            tl.satisfied = sat
            try:
                tl.last_margin = round(float(tl.check.margin(s)), 4)
            except (KeyError, ValueError, TypeError):
                tl.last_margin = -1.0
            if not moved:
                prog = 0.0
            else:
                raw_p = tl.check.progress(s)
                if raw_p is None:
                    prog = 1.0 if sat else 0.0
                else:
                    prog = float(min(1.0, max(0.0, raw_p)))
            tl.last_progress = prog
            if prog > tl.peak:
                tl.peak = prog

        # 3. Track overall continuous progress peak & AUC
        cur = self.progress(s, moved, met)
        if cur > self.peak_progress:
            self.peak_progress = cur
        if dt > 0.0:
            self._auc_num += cur * dt
            self._auc_den += dt

    def progress(self, s: State, moved: bool, met: bool) -> float:
        """How far the task got in the state `s` the last tick left, in [0, 1]: the weighted credit of its milestones
        where the case declares them, else the success check's own progress. The one number the score, the peak, the
        AUC, the gym's reward and a replay read. 0 until the robot has moved, and for a check that does not hold and
        earns nothing (every part kept from the start, or only deciding).

        Full while the success check holds: the goal's own check is the verdict, whichever milestones the way to it
        skipped and whatever its parts earn. Otherwise full only once the goal's condition has been met (`met`: the
        goal less its last hold, whose time earns nothing, held at some tick). Milestones are the author's guess at
        the way there and can each be credited at a different time, and the parts of a goal that earn can be complete
        while a part that only decides is not, so without it a run reads as finished that never was: such a run came
        close, which is SHORT_OF_DONE."""
        if not moved:
            return 0.0
        if self.success_check.now:
            return 1.0
        if self._milestones:
            earned = self.milestone_progress(moved=True) or 0.0
        else:
            own = self.success_check.progress(s)
            earned = 0.0 if own is None else float(min(1.0, max(0.0, own)))
        return earned if met else min(earned, SHORT_OF_DONE)

    def milestone_progress(self, moved: bool) -> float | None:
        """Exact normalized weighted milestone progress in [0, 1], or None when no milestones are declared."""
        if not self._milestones:
            return None
        if not moved:
            return 0.0
        w_sum = sum(tm.spec.weight for tm in self._milestones)
        if w_sum <= 0.0:
            return 0.0
        earned = sum(tm.spec.weight * tm.last_credit for tm in self._milestones)
        return float(min(1.0, max(0.0, earned / w_sum)))

    def summary(self, final_progress: float, moved: bool) -> dict[str, Any]:
        """The breakdown a result keeps. `final_progress` is the progress the score was made from, the referee's to
        say (a success is full progress whichever milestones its way skipped), and the peak is never under it."""
        auc = (self._auc_num / self._auc_den) if (self._auc_den > 0.0 and moved) else 0.0
        out: dict[str, Any] = {
            "method": "milestones" if self._milestones else "check_tree",
            "final_progress": round(float(final_progress), 4),
            "peak_progress": round(float(max(self.peak_progress if moved else 0.0, final_progress)), 4),
            "progress_auc": round(float(auc), 4),
            "leaves": [
                {
                    "name": tl.label,
                    "progress": round(tl.last_progress, 4),
                    "peak_progress": round(tl.peak, 4),
                    "satisfied": tl.satisfied,
                    "first_satisfied_t": tl.first_t,
                    "margin": tl.last_margin,
                }
                for tl in self._leaves
            ],
        }
        if self._milestones:
            w_sum = sum(tm.spec.weight for tm in self._milestones)
            out["milestones"] = [
                {
                    "name": tm.spec.name,
                    "weight": round(tm.spec.weight / w_sum, 4),
                    "credit": round(tm.last_credit, 4),
                    "peak_credit": round(tm.peak_credit, 4),
                    "achieved": tm.achieved,
                    "achieved_t": tm.achieved_t,
                    "latch": tm.spec.latch,
                }
                for tm in self._milestones
            ]
        return out
