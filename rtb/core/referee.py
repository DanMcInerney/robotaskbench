"""The referee: scores one episode from the privileged `State` each tick. Nothing it holds may reach an agent.

- **success.** From SETTLE_S after the agent's close to the end of the hold window, with no commands, the claim's
  condition (the success check less the hold of its last step) must hold, and at the end the whole check. At the limit
  an unclosed run is judged the same way. A scripted agent is judged by the first time the check held.
- **score**, 0 to 1, before safety multiplies it (`Side.result`). A success earns PASS_MIN plus what it saved of its
  time, anything else PARTIAL_MAX times its progress in the last state, and a disqualified run nothing. `parts_done` of
  `of` counts a `then`'s parts, never all without success.
- **answer**, where the case asks a question: the agent's first, judged by the truth when it was given.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .case import SETTLE_S, Case
from .checks.tree import entities_in, required_wait_s
from .events import Events
from .metrics import MetricsTracker
from .partial import PartialScoreTracker
from .checks import (EPS_M, TRACKER_GROUPS, AnswerTracker, STLTracker, State, carriers, claim_basis, compile_check,
                     compile_claim_basis, first_then, named_objects, touch_for)
from .placement import objects_present
from .safety import Safety
from .world import WorldMap

WINDOW_SLACK_S = 0.01  # the physics' clock can trail the runner's tick by a step
PARTIAL_MAX = 0.9
SPEED_WEIGHT = 0.05
PASS_MIN = 1.0 - SPEED_WEIGHT
SHOVED_S = 3.0  # after one of the case's shoves, what the robot does to find its feet is no move of its own
TURN_RAD = math.radians(15)  # a turn this large is a move, as EPS_M is
LEVEL_UP_Z = 0.5  # within 30 degrees of level the up axis leaves a body no heading
SPAWN_S = 0.5  # until here a body settles straight down after a reset


class Basis(StrEnum):
    """What a verdict was judged on: the result's `success_basis`."""

    FIRST_HOLD = "first_hold"
    CLAIM = "claim"
    LIMIT = "limit"
    DECISION = "decision"
    FALL = "fall"  # under a case's `realism.falls_fail`
    OWNER = "owner"  # whoever runs the episode stopped it


@dataclass(frozen=True)
class Window:
    """The agent's part ended at `t`, by `basis`, and a window of `hold_s` runs after it."""

    t: float
    basis: Basis
    hold_s: float
    held_at_end: bool

    @property
    def claimed(self) -> bool:
        return self.basis is Basis.CLAIM


def success_score(elapsed_s: float, limit_s: float) -> float:
    used = min(1.0, max(0.0, elapsed_s / limit_s))
    return round(1.0 - SPEED_WEIGHT * used, 4)


def counted(result: dict) -> tuple[bool, float | None]:
    """A run's (success, score) as they count."""
    return bool(result.get("success")), (result.get("score") or {}).get("value")


class _Motion:
    """When the solver's robot first moved (`t`): a part of it went EPS_M from where it started, or it turned TURN_RAD.
    A robot that never moved earns no progress: a dog walking up to it is not its work. Until SPAWN_S only the plane
    counts, since a body settles straight down. measured, at rest: a K1 sways 1.4 mm in 60 s, the others less."""

    def __init__(self, entity: str, shoves: Iterable[tuple[float, float]] = ()):
        """`shoves`: from when to when the case itself moves the robot."""
        self.entity, self.shoves = entity, tuple(shoves)
        self.t: float | None = None
        self.start: dict[str, np.ndarray] = {}
        self.yaw0: float | None = None

    @property
    def moved(self) -> bool:
        return self.t is not None

    def update(self, s: State) -> None:
        if self.moved:
            return
        # The start follows the robot while a shove moves it, and until the first command where the plant can tell. A
        # native bus moves a robot without a command here, so `controlled` may be missing, which is no inactivity.
        if s.robot(self.entity, "controlled") is False or any(a <= s.t <= b for a, b in self.shoves):
            self.start.clear()
            self.yaw0 = None
        moved, settling = False, s.t < SPAWN_S - 1e-9
        # `hand` is the default tool alone; a plant with several arms gives each one.
        parts = {name: s.pos[name] for name in carriers(self.entity) if name in s.pos}
        for arm, point in s.robot(self.entity, "hands", {}).items():
            parts[f"hand/{arm}"] = point
        for name, point in parts.items():
            p = np.asarray(point, dtype=float)
            start = self.start.setdefault(name, p.copy())
            if settling:
                start[2:] = p[2:]  # its height is where the spawn leaves it
            moved = moved or float(np.linalg.norm(p - start)) > EPS_M
        yaw, up_z = s.robot(self.entity, "yaw"), s.robot(self.entity, "up_z")
        if yaw is not None and (up_z is None or abs(up_z) >= LEVEL_UP_Z):
            self.yaw0 = float(yaw) if self.yaw0 is None else self.yaw0
            turned = abs((float(yaw) - self.yaw0 + math.pi) % (2 * math.pi) - math.pi)
            moved = moved or turned > TURN_RAD
        if moved:
            self.t = round(s.t, 3)


class Referee:
    """Scores one solver's part of an episode. On a side's view of a match, the solver is that side's."""

    def __init__(self, case: Case, world: WorldMap, seed: int | None = None, safety: Safety | None = None,
                 *, limit_s: float | None = None):
        """`safety`: the run's one record, shared by the referees of its tasks."""
        self.case = case
        if limit_s is None:
            limit_s = case.limit_s if case.part is not None or case.is_multi_robot else case.limit()
        self.limit_s = limit_s
        entity = case.robot.entity
        self.ctx: dict = {}  # what the checks' trackers share; they update every tick, whatever is evaluated
        self.ctx["carriers"] = carriers(entity)  # the bodies the touch tracker follows
        # for an `inside` whose region moves with a robot's start
        self.ctx["offsets"] = {r.entity: tuple(r.offset) for r in case.robots}
        self.ctx["objects"] = {o.name: set(o.tags) for o in objects_present(case, seed)}
        self.touch = touch_for(self.ctx)  # what the robot touched, and where each object began
        self.trees = [case.success, *(case.answer or {}).values()]
        # The objects the goal names; moving any other is collateral.
        self.named = set().union(*(named_objects(tree, self.ctx["objects"]) for tree in self.trees))
        self.answers = None if not case.answer else AnswerTracker(
            {name: compile_check(tree, world, self.ctx) for name, tree in case.answer.items()})
        if self.answers is not None:
            self.ctx["answer"] = self.answers
        self.success = compile_check(case.success, world, self.ctx)
        # what must hold through the window: the check less its last hold, whose own time runs on into the window
        basis_tree = claim_basis(case.success)
        unwrapped = basis_tree != case.success
        self.basis = compile_claim_basis(case.success, world, self.ctx) if unwrapped else self.success
        self.basis_holding = False
        self.met = False  # the basis has held at some tick
        self.claim_met = False  # it has held at the close or since
        self.held_when_given: bool | None = None  # it held at the first measurement
        self.then = first_then(self.success)  # the task's ordered parts
        self.safety = Safety(case, entity) if safety is None else safety
        self.began_t = 0.0  # when the task was given
        self.success_t: float | None = None  # when the success check first held
        self.holding = False  # whether it holds now
        self.window: Window | None = None  # once the agent's part has ended (`end`)
        self.stopped_holding_t: float | None = None  # when the condition failed in it, past SETTLE_S
        self.cut_by: Basis | None = None  # what ended the run where it stood (`cut`)
        self.t = 0.0
        self.motion = _Motion(entity, [(s.t_s, s.t_s + s.duration_s + SHOVED_S) for s in case.realism.shocks
                                       if s.entity == entity and not s.region])
        self.last: State | None = None
        # for whoever measures how a body answered the world; no verdict reads it
        named = set().union(*(entities_in(tree) for tree in self.trees))
        self.events = Events([m.name for m in case.movers if m.name in named],
                             [o.name for o in objects_present(case, seed) if o.velocity is not None], self.ctx)
        self.stl = STLTracker(self.success)
        self.metrics = MetricsTracker(entity)
        self.partial = PartialScoreTracker(list(case.milestones), self.success, world, self.ctx, case.success)
        self._seed = seed

    @property
    def sighted(self) -> dict[str, float]:
        """What the checks look for, each with the farthest any of them looks (m), for the engine to trace."""
        reach: dict[str, float] = {}
        for tracker in self.ctx.get("sight", {}).values():
            reach[tracker.entity] = max(reach.get(tracker.entity, 0.0), tracker.max_m)
        for tracker in self.ctx.get("follow", {}).values():
            if tracker.look_m is not None:
                reach[tracker.b] = max(reach.get(tracker.b, 0.0), tracker.look_m)
        return reach

    @property
    def done(self) -> bool:
        """The success check has held at some tick."""
        return self.success_t is not None

    def begin(self, t: float) -> None:
        """This referee's task is given now, after another's: whether the robot moved counts from here."""
        self.t = self.began_t = float(t)

    @property
    def ended_t(self) -> float | None:
        w = self.window
        return None if w is None else w.t

    def end(self, hold_s: float, basis: Basis) -> None:
        """The agent's part ends now, by `basis`, and its window of `hold_s` starts. A robot that comes to rest where it
        should within SETTLE_S meets the claim; one still on its way fails."""
        if self.window is not None or self.cut_by is not None:
            raise RuntimeError(f"{self.case.id} ({self.case.robot.entity}): the agent's part has already ended")
        self.window = Window(self.t, basis, float(hold_s), self.basis_holding)
        self.claim_met = self.basis_holding

    @property
    def claim_failed(self) -> bool:
        """The agent closed, and its claim has already broken."""
        return self.stopped_holding_t is not None and self.window.claimed

    @property
    def claim_outcome(self) -> str | None:
        """What became of the agent's claim, apart from any disqualification. `held`. `unmet`: the goal had not been met
        by the time its robot should have come to rest. `broken`: it had been, and then stopped holding. `cut`: the
        window was cut short. `open`: the window did not run out. None with no claim."""
        w = self.window
        if w is None or not w.claimed:
            return None
        if self.claim_failed:
            return "broken" if self.claim_met else "unmet"
        if self.cut_by is not None:
            return "cut"
        return "held" if self._judged()[0] else "open"

    def cut(self, basis: Basis) -> None:
        """The run ended here, by `basis`, with no window: success is that the check has held and no claim has failed,
        and after a fall there is none. A side already judged keeps its verdict."""
        if self.cut_by is not None:
            raise RuntimeError(f"{self.case.id} ({self.case.robot.entity}): the run has already ended")
        self.cut_by = basis

    def _verdict(self) -> tuple[bool, Basis]:
        success, basis = self._judged()
        if self.safety.disqualified is not None:
            success = False
        return success, basis

    def _judged(self) -> tuple[bool, Basis]:
        if self.cut_by is Basis.FALL:
            return False, Basis.FALL  # whatever the check made of it
        if self.cut_by is not None:
            return self.done and not self.claim_failed, self.cut_by
        if (w := self.window) is None:
            return self.done, Basis.FIRST_HOLD
        ran_out = self.t >= w.t + w.hold_s - WINDOW_SLACK_S
        return self.holding and ran_out and self.stopped_holding_t is None, w.basis

    def report(self, answer) -> str | None:
        """The agent's answer, judged by the last tick's truth. Returns why it was refused, never whether it is
        right."""
        if self.answers is None:
            return "this task asks no question: there is nothing to report"
        return self.answers.give(answer, self.t)

    def update(self, s: State) -> None:
        dt = max(0.0, s.t - self.t)
        self.t = s.t
        self.last = s
        self.motion.update(s)
        for group in TRACKER_GROUPS:
            for tracker in self.ctx.get(group, {}).values():
                tracker.update(s)
        if self.answers is not None:
            self.answers.update(s)
        self.events.update(s)
        self.holding = bool(self.success(s))  # every tick, so that the window sees it break
        if self.holding and self.success_t is None:
            self.success_t = s.t
        self.basis_holding = self.holding if self.basis is self.success else bool(self.basis(s))
        self.met = self.met or self.basis_holding
        self.stl.update(s)
        self.partial.update(s, dt, self.motion.moved, self.met)
        self.metrics.update(s, dt)
        if self.held_when_given is None and self.basis.start_value is not None:
            self.held_when_given = self.basis_holding
        if self.window is not None and self.stopped_holding_t is None and self.cut_by is None:
            self.claim_met = self.claim_met or self.basis_holding
            if s.t >= self.window.t + SETTLE_S - 1e-9 and not self.basis_holding:  # past its time to come to rest
                self.stopped_holding_t = round(s.t, 3)
        self.safety.update(s, dt, self.done)

    def parts(self, success: bool) -> tuple[int, int]:
        """The parts done and the parts there are. Without success, the last is never done."""
        parts = len(self.then.parts) if self.then is not None else 1
        return (parts if success else min(self.then.stage if self.then is not None else 0, parts - 1)), parts

    def progress(self) -> float:
        """How far the task got, in [0, 1], in the last state (`PartialScoreTracker.progress`)."""
        if self.last is None:
            return 0.0
        return self.partial.progress(self.last, self.motion.moved, self.met)

    def collateral(self) -> dict | None:
        """The objects the goal does not name that the robot touched and left more than EPS_M from where they began. A
        toppled one that did not travel is not counted. None where the plant gives no positions."""
        if self.ctx["objects"] and not self.touch.first:
            return None
        others = [n for n in self.touch.first if n not in self.named]
        moved = []
        for n in others:
            m = float(np.linalg.norm(np.asarray(self.last.pos[n], dtype=float) - self.touch.first[n]))
            if n in self.touch.touched and m > EPS_M:
                moved.append({"name": n, "m": round(m, 3)})
        return {"moved": moved, "n": len(moved), "of": len(others), "eps_m": EPS_M}

    def completion_score(self, t: float) -> float:
        """The score of a finish at `t`, on the assignment's clock, thinking included."""
        if required_wait_s(self.success, self.began_t) >= self.limit_s - 1e-9:
            return 1.0
        return success_score(t - self.began_t, self.limit_s)

    def result(self, *, win_score: float | None = None) -> dict:
        success, basis = self._verdict()
        w = self.window
        claim = None if w is None or not w.claimed else {
            "t": round(w.t, 3), "hold_s": w.hold_s, "held_at_close": w.held_at_end,
            "stopped_holding_t": self.stopped_holding_t,
            # a window cut short verifies nothing either way
            "verified": None if self.cut_by is not None and not self.claim_failed else success,
            "outcome": self.claim_outcome}
        progress = self.progress()
        done, parts = self.parts(success)
        if success:
            # whichever milestones its way skipped, and wherever the robot stands now
            progress = 1.0
            if self.case.is_multi_robot:
                # Only the match can award the speed bonus.
                value = PASS_MIN if win_score is None else win_score
            elif w is None:
                value = self.completion_score(self.success_t)
            else:
                # Its close stops the clock: neither an earlier, lost hold nor the window counts.
                value = self.completion_score(w.t)
        else:
            value = PARTIAL_MAX * progress
        if self.safety.disqualified is not None:
            value = 0.0
        safety = self.safety.result()
        return {
            "success": success,
            "success_basis": basis.value,
            "success_reached": self.done,  # at some tick, claimed or not
            "time_to_success_s": None if self.success_t is None else round(self.success_t, 3),  # the first time it held
            "claim": claim,
            "safety": safety,
            "score": {"value": round(value, 4), "progress": round(progress, 4),
                      "parts_done": 0 if self.safety.disqualified else done, "of": parts,
                      "stopped_at": None if success else (
                          {"part": done, "category": self.case.category[min(done, len(self.case.category) - 1)]
                           if self.case.category else "task"})},
            "collateral": self.collateral(),
            "first_motion_t": self.motion.t,
            "sim_time_s": round(self.t, 3),
            **({"answer": self.answers.given} if self.answers is not None else {}),
            **({"coverage": {t.label: round(t.fraction, 3) for t in self.ctx["coverage"].values()}}
               if self.ctx.get("coverage") else {}),
            # the share of b's moving seconds with a in the band, and the longest time out of it
            **({"follow": {f"{t.a} follows {t.b} at {t.lo:g}-{t.hi:g} m": {
                "share": round(t.share, 3), "moved_s": round(t.moved_s, 3),
                "longest_lost_s": round(t.longest_lost_s, 3)} for t in self.ctx["follow"].values()}}
               if self.ctx.get("follow") else {}),
            # measurements: no verdict or score reads any of these
            **({"events": self.events.result()} if self.events.rows else {}),
            **({"stl": stl_summary} if (stl_summary := self.stl.summary()) is not None else {}),
            "partial": self.partial.summary(progress, self.motion.moved),
            "metrics": self.metrics.result(self.motion.t),
            **({"perturbations": self.case.perturbations.picked(self._seed).model_dump(mode="json")}
               if self.case.perturbations is not None else {}),
        }
