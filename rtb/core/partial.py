"""How far a task got: one number, each part of its check, and weighted milestones. Standing still earns nothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .checks import (SHORT_OF_DONE, Check, State, claim_basis, compile_check, compile_claim_basis, entities_in, leaf_args,
                     named_objects)
from .checks.stl import labelled, margin
from .world import WorldMap


class MilestoneSpec(BaseModel):
    """A part of the way that earns partial credit: any check, with its weight."""

    model_config = ConfigDict(extra="forbid")
    name: str
    check: dict[str, Any]
    weight: float = Field(default=1.0, gt=0.0)
    latch: bool = True


GRIP_S = 0.5  # a hand has gripped a thing once it has held it this long, and has not just knocked it
TOUCHED = 0.5  # what a touch earns on the way to a grip, as `held` counts it
IN_PLACE = 2 / 3  # what a thing earns that is where it belongs but not left there: two of an object's three steps


def _wanted(check):
    """A check without what it wants not to be: that asks nothing to be put down."""
    if isinstance(check, dict):
        return {k: _wanted(v) for k, v in check.items() if k not in ("not", "never")}
    return [_wanted(v) for v in check] if isinstance(check, list) else check


def in_earnest(check: dict, success: dict, objects, robots) -> tuple[list[dict], float]:
    """What a milestone's check must find besides before it is done, and what it earns until then. A thing it wants
    somewhere must be at rest and let go; one it wants gripped, held for GRIP_S; an answer must follow the look.
    Milestones latch, so without this a mug still in the gripper, a blow or a guess would be paid for good."""
    wants = _wanted(check)
    placed = {e for leaf in ("inside", "on_top") for e in entities_in(wants, leaf)} & set(objects)
    for each in leaf_args(wants, "each"):
        if leaf_args(each, "inside") or leaf_args(each, "on_top"):
            placed |= named_objects({"each": each}, objects)
    placed -= set(entities_in(wants, "held"))  # brought there in the hand
    asks = [{"at_rest": {"entity": e}} for e in sorted(placed)]
    asks += [{"not": {"contact": {"a": by, "b": e}}} for e in sorted(placed) for by in robots]
    looks = ([{"then": [{"in_view": look}, {"answered": {}}]} for look in leaf_args(success, "in_view")]
             if leaf_args(check, "answered") else [])
    grips = [{"held_for": {"seconds": GRIP_S, "check": check}}] if "held" in check else []
    return asks + looks + grips, 0.0 if looks else TOUCHED if grips else IN_PLACE


@dataclass
class _Leaf:
    check: Check
    peak: float = 0.0
    first_t: float | None = None
    progress: float = 0.0


@dataclass
class _Milestone:
    spec: MilestoneSpec
    check: Check
    basis: Check  # the check without its last hold (`claim_basis`)
    earnest: list[Check]
    until_then: float
    achieved_t: float | None = None
    credit: float = 0.0
    peak_credit: float = 0.0


class PartialScoreTracker:
    def __init__(self, milestones: list[MilestoneSpec], success_check: Check, world: WorldMap, ctx: dict[str, Any],
                 success: dict[str, Any]):
        self.success_check = success_check
        self._milestones: list[_Milestone] = []
        for m in milestones:
            check = compile_check(m.check, world, ctx)
            held = claim_basis(m.check) != m.check  # it ends in a hold, whose time earns nothing
            asks, until_then = in_earnest(m.check, success, ctx.get("objects", {}), ctx.get("offsets", ()))
            self._milestones.append(_Milestone(m, check, compile_claim_basis(m.check, world, ctx) if held else check,
                                               [compile_check(a, world, ctx) for a in asks], until_then))
        self._leaves = {name: _Leaf(leaf) for name, leaf in labelled(success_check).items()}
        self.last: State | None = None
        self.peak_progress = 0.0
        self._auc_num = self._auc_den = 0.0

    def update(self, s: State, dt: float, moved: bool, met: bool) -> None:
        """One tick, once the referee has evaluated `s`. `moved`, `met`: the robot has moved, the goal's condition has
        held."""
        self.last = s
        for m in self._milestones:
            ok = bool(m.check(s))
            there = ok if m.basis is m.check else bool(m.basis(s))  # it lacks at most its hold's time
            earnest = all([ask(s) for ask in m.earnest])  # every one each tick, so that their timers run
            most = 1.0 if earnest else m.until_then
            ok = ok and earnest
            if not moved:  # doing nothing earns nothing
                continue
            if ok and m.check.start_value is not None and m.achieved_t is None:
                m.achieved_t = round(s.t, 3)
            if ok or m.spec.latch and m.achieved_t is not None:
                m.credit = 1.0
            else:  # short of full unless its condition holds, as for the goal
                m.credit = float(min(1.0 if there else SHORT_OF_DONE, most, max(0.0, m.check.progress(s) or 0.0)))
            m.peak_credit = max(m.peak_credit, m.credit)

        for leaf in self._leaves.values():
            if leaf.check.now and leaf.first_t is None:
                leaf.first_t = round(s.t, 3)
            if moved:
                p = leaf.check.progress(s)
                leaf.progress = float(leaf.check.now is True) if p is None else float(min(1.0, max(0.0, p)))
                leaf.peak = max(leaf.peak, leaf.progress)

        cur = self.progress(s, moved, met)
        self.peak_progress = max(self.peak_progress, cur)
        self._auc_num += cur * dt
        self._auc_den += dt

    def progress(self, s: State, moved: bool, met: bool) -> float:
        """How far the task got in the state `s` that the last tick left, 0 to 1: its milestones' weighted credit, or
        the success check's own progress where it has none. Everything that reads a progress reads this.

        It is 0 until the robot has moved, and 1 while the success check holds. Else it can be full only once the goal's
        condition has been met: a part that earns nothing may still be missing, and then it is SHORT_OF_DONE."""
        if not moved:
            return 0.0
        if self.success_check.now:
            return 1.0
        if self._milestones:
            total = sum(m.spec.weight for m in self._milestones)
            earned = float(min(1.0, sum(m.spec.weight * m.credit for m in self._milestones) / total))
        else:
            earned = float(min(1.0, max(0.0, self.success_check.progress(s) or 0.0)))
        return earned if met else min(earned, SHORT_OF_DONE)

    def summary(self, final_progress: float, moved: bool) -> dict[str, Any]:
        """The breakdown that a result keeps. `final_progress` is what the score was made from."""
        out: dict[str, Any] = {
            "method": "milestones" if self._milestones else "check_tree",
            "final_progress": round(float(final_progress), 4),
            "peak_progress": round(float(max(self.peak_progress, final_progress)), 4),
            "progress_auc": round(self._auc_num / self._auc_den if self._auc_den else 0.0, 4),
            "leaves": [{"name": name, "progress": round(leaf.progress, 4), "peak_progress": round(leaf.peak, 4),
                        "satisfied": bool(leaf.check.now), "first_satisfied_t": leaf.first_t,
                        "margin": -1.0 if self.last is None else margin(leaf.check, self.last)}
                       for name, leaf in self._leaves.items()],
        }
        if self._milestones:
            total = sum(m.spec.weight for m in self._milestones)
            out["milestones"] = [{"name": m.spec.name, "weight": round(m.spec.weight / total, 4),
                                  "credit": round(m.credit, 4), "peak_credit": round(m.peak_credit, 4),
                                  "achieved": m.achieved_t is not None, "achieved_t": m.achieved_t,
                                  "latch": m.spec.latch} for m in self._milestones]
        return out
