"""One solver's part of an episode: its observation, its rows of the command log, its close, referees and result.

A lone solver has the one side, `robot`; a match has `a` and `b`. The episode steps the world; nothing here does.

A case with several tasks runs them in one world on one clock, each with its own referee. A task is over at its close or
its limit; its claim is judged over a window in which only observations are answered, and then the next is given
(`turn`), whatever the referee made of the last: nothing an agent can see says how it did.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .case import Case
from .checks import SHORT_OF_DONE
from .motion import Track, measure
from .provenance import stamp
from .referee import SPEED_WEIGHT, Basis, Referee
from .reference_time import reference_time
from .requests import Close, Command, Item, Report
from .usage import Usage

if TYPE_CHECKING:
    from .episode import Episode


_ENDED_BY = {Basis.CLAIM: "close", Basis.LIMIT: "limit", Basis.OWNER: "owner"}  # a task, as the agent is told
_OVER_BY = {Basis.CLAIM: "its close", Basis.LIMIT: "the time limit", Basis.DECISION: "the match's decision",
            Basis.FALL: "the robot's fall", Basis.OWNER: "its owner's stop"}


@dataclass(frozen=True)
class Judging:
    """The task given is over, and the next is given at `until`."""

    until: float

    def complete(self, t: float) -> bool:
        return t >= self.until - 1e-9


@dataclass(frozen=True)
class Ended:
    """The agent's part ended at `t`, by `basis`, and is judged until `until`."""

    t: float
    basis: Basis
    until: float


def _mean(shares: list[float], n: int) -> float:
    """The mean of `shares` over a chain's `n` tasks, a missing one 0. Full only if every task's is."""
    if len(shares) == n and all(share >= 1.0 for share in shares):
        return 1.0
    return min(sum(shares) / n, SHORT_OF_DONE)


def credited_tasks(tasks: list[dict], done: int) -> list[dict]:
    """The tasks that earn credit: after the first failure, not one whose goal already held when it was given."""
    return [t for i, t in enumerate(tasks) if i <= done or not t["held_when_given"]]


class Side:
    def __init__(self, ep: Episode, case: Case, usage: Usage, obs: dict):
        self.ep, self.case = ep, case
        self.entity = case.robot.entity  # the robot's name in the truth and the plant
        self.usage = usage  # unknown unless its driver knows
        self.signals: list[dict] = []  # what its solver says of its provider (`rtb-task signal`), bounded
        self.limit_s = ep.limit_s
        self.reference_time_s = reference_time(case, ep.seed)  # of a match, only where the reference won or drew
        self.obs = obs
        self.legs = case.legs()
        limits = case.limits() if case.tasks else [self.limit_s]
        self.referees = [Referee(self.legs[0], ep.world, ep.seed, limit_s=limits[0])]
        self.referees += [Referee(leg, ep.world, ep.seed, safety=self.referees[0].safety, limit_s=limit)
                          for leg, limit in zip(self.legs[1:], limits[1:], strict=True)]
        for later in self.referees[1:]:
            later.metrics = self.referees[0].metrics  # how it moved over the whole chain
        self.leg = 0  # the task given, from 0
        self.leg_t0 = 0.0  # when it was given
        self.phase: Judging | Ended | None = None  # None: it takes commands
        self.late_close_t: float | None = None  # a first close that came after its part had ended
        self.tasks_done: list[dict] = []  # each task that is over, as its referee left it
        self.track = Track()  # the true pose at each tick, for `motion`
        self.commands_logged = True  # false where a product's own wire carries them

    @property
    def t(self) -> float:
        return self.ep.t

    @property
    def referee(self) -> Referee:
        return self.referees[self.leg]

    @property
    def leg_limit_s(self) -> float:
        """From when the task was given."""
        return self.referee.limit_s

    def _ended_by(self, basis: Basis) -> float | None:
        """When the agent's part ended, if by `basis`."""
        return self.phase.t if self.ended and self.phase.basis is basis else None

    @property
    def closed_t(self) -> float | None:
        return self._ended_by(Basis.CLAIM)

    @property
    def last_task(self) -> bool:
        return self.leg == len(self.legs) - 1

    @property
    def over(self) -> bool:
        """The limit of the task given is reached. In a window it isn't: the next task's has not started."""
        return not isinstance(self.phase, Judging) and self.t >= self.leg_t0 + self.leg_limit_s - 1e-9

    @property
    def ended(self) -> bool:
        """The agent's part is over: its commands are refused."""
        return isinstance(self.phase, Ended)

    @property
    def running(self) -> bool:
        """Whether ticks are still to run for this side, any window included."""
        return self.t < self.phase.until - 1e-9 if self.ended else not self.over

    @property
    def judged_out(self) -> bool:
        """The verdict is final, and the referee is fed no more."""
        return self.ended and not self.running

    def refused_as_over(self) -> dict:
        """The refusal of what the agent sends once its part is over. It isn't logged, since the log replays the run."""
        t, by = self.phase.t, _OVER_BY[self.phase.basis]
        return {"ok": False, "reason": f"the episode is over: it ended at t = {t:.2f} s, by {by}", "ended_t": t}

    def close(self, task: int | None = None) -> dict:
        """The agent says it is done, with task `task` (from 1) or whichever is given. Naming another changes nothing,
        so a close sent again ends no task its solver hasn't tried. After its part, the first is kept as
        `late_close_t`."""
        given = self.leg + 1
        if task is not None and task != given:
            return {**(self.refused_as_over() if self.ended else
                       {"ok": False, "reason": f"{self._not_given(task)}: the task given is {given}, and nothing is "
                                               "closed"}), "task": given}
        if self.ended:
            if self.closed_t is None and self.late_close_t is None:
                self.late_close_t = round(self.t + self.ep.pacer.wall_s() - self.ep.ticked_wall_s, 3)
            return self.refused_as_over()
        if not self.last_task:
            return self._end_task(Basis.CLAIM)
        self._end_part(Basis.CLAIM)
        return {"ok": True}

    def _not_given(self, task: int) -> str:
        """Why a close of `task` closes nothing."""
        if task > self.leg:
            return f"task {task} has not been given"
        was = self.tasks_done[task - 1]
        how = _ENDED_BY.get(Basis(was["success_basis"]))
        return f"task {task} is over" + ("" if how is None else f": it ended at t = {was['ended_t']:.2f} s, by its {how}")

    def end(self) -> None:
        """The limit passed with no close: the task given is judged the same way, unclaimed."""
        if self.ended:
            return
        if not self.last_task:
            self._end_task(Basis.LIMIT)
        else:
            self._end_part(Basis.LIMIT)

    def stop(self) -> None:
        """The owner stops the episode: the task given is judged as at its limit, and no other is given."""
        if self.accepting:
            self._end_part(Basis.OWNER)
        elif not self.ended:
            self.phase = Ended(self.t, Basis.OWNER, self.phase.until)

    def _end_part(self, basis: Basis) -> None:
        window = self.legs[self.leg].claim_window_s
        self.referee.end(window, basis)
        self.phase = Ended(self.t, basis, self.t + window)

    def cut(self, basis: Basis) -> None:
        """It is over now, and judged where it stands. An agent's part that had ended keeps its own end."""
        self.referee.cut(basis)
        self.phase = replace(self.phase, until=self.t) if self.ended else Ended(self.t, basis, self.t)

    def judge_fall(self) -> None:
        """Under `realism.falls_fail`, a fall ends the side now, judged where it stands."""
        disqualified = self.referee.safety.disqualified
        if self.case.realism.falls_fail and disqualified is not None and disqualified["event"] == "fall":
            self.cut(Basis.FALL)

    def _end_task(self, basis: Basis) -> dict:
        """A task with another to follow is over: its window starts. The reply says when the next is given."""
        if isinstance(phase := self.phase, Judging):
            w = self.referee.window
            return {"ok": False, "reason": f"this task was ended at t = {w.t:.2f} s, by its {_ENDED_BY[w.basis]}, and "
                                           f"the next is given at t = {phase.until:.2f} s: there is nothing to close "
                                           "until then",
                    "more": True, "next_t": phase.until}
        window = self.legs[self.leg].claim_window_s
        self.referee.end(window, basis)
        self.phase = Judging(self.t + window)
        if basis is Basis.CLAIM:  # so a replay closes at the same tick
            self.ep.recorder.keep(self.t, self.entity, Close(self.leg + 1), {"ok": True})
        return {"ok": True, "more": True, "next_t": self.t + window}

    def expire(self, closes: bool) -> None:
        """A client that can close gets its window at the limit too."""
        if closes and self.over and self.accepting:
            self.end()

    def turn(self, closes: bool) -> bool:
        """Give the next task if it is time, and say whether it was. A scripted agent never closes (`closes` false): its
        task is over once it holds or times out."""
        if self.accepting:
            # Its verdict is taken exactly here, a success on the limit's own tick included.
            if self.last_task or closes or not (self.referee.done or self.over):
                return False
        elif self.ended or not self.phase.complete(self.t):
            return False
        self.tasks_done.append(self._task_result())
        self.leg += 1
        self.leg_t0 = self.t
        self.phase = None
        self.referee.begin(self.t)
        return True

    def _task_result(self) -> dict:
        """The task given, as its referee leaves it. `time_s` counts from when it was given."""
        r, leg = self.referee.result(), self.legs[self.leg]
        ended_t = self.referee.ended_t
        t = r["time_to_success_s"]
        return {"task": self.leg + 1, "category": leg.category[0], "given_t": round(self.leg_t0, 3),
                "limit_s": self.leg_limit_s, "ended_t": None if ended_t is None else round(ended_t, 3),
                "success": r["success"], "success_basis": r["success_basis"], "success_reached": r["success_reached"],
                "time_to_success_s": t, "time_s": None if t is None else round(t - self.leg_t0, 3),
                "held_when_given": self.referee.held_when_given,
                "claim": r["claim"], "score": {"value": r["score"]["value"], "progress": r["score"]["progress"]},
                "first_motion_t": r["first_motion_t"], "motion": self._motion(self.leg_t0),
                "collateral": r["collateral"], "partial": r["partial"],
                **{k: r[k] for k in ("coverage", "follow", "events", "stl") if k in r}}

    def _motion(self, t0: float) -> dict | None:
        """How the body moved from `t0` to the task's success, else to the end of the agent's part, else to now."""
        ref = self.referee
        t1 = ref.success_t if ref.success_t is not None else self.t if ref.ended_t is None else ref.ended_t
        try:
            return measure(self.track, t0, max(t0, float(t1)))
        except Exception as e:  # noqa: BLE001 (a measurement for people: the verdict and the score stand without it)
            print(f"no motion block for this result: {e!r}", file=sys.stderr, flush=True)
            return None

    def task(self) -> dict:
        """The task given now, as the agent is told it: how and when it ended, never how many are to come."""
        window, phase = self.referee.window, self.phase
        return {"n": self.leg + 1, "say": self.legs[self.leg].say, "given_t": round(self.leg_t0, 3),
                "closed": phase is not None,
                **({} if window is None else {"ended_by": _ENDED_BY[window.basis]}),
                **({"next_t": phase.until} if isinstance(phase, Judging) else {})}

    @property
    def accepting(self) -> bool:
        """Whether it takes commands: a window takes observations only."""
        return self.phase is None

    def _input_refusal(self) -> dict | None:
        if self.accepting:
            return None
        if isinstance(self.phase, Judging):
            return {"ok": False, "reason": "task closed", "more": True, "next_t": self.phase.until}
        return self.refused_as_over()

    def command(self, cmd: dict) -> dict:
        """One command for this side's robot, logged whether it is taken or refused."""
        if refusal := self._input_refusal():
            return refusal
        if isinstance(cmd, dict) and cmd.get("verb") == "radio_send":
            if self.ep.radio is None:
                ack = {"ok": False, "reason": "radio is not enabled on this case"}
            else:
                ack = self.ep.radio.send(self.entity, cmd.get("payload"), to=cmd.get("to"), t=self.t,
                                         positions=self.ep.state.pos)
            self.ep.recorder.keep(self.t, self.entity, Command(cmd), ack)
            return {k: ack[k] for k in ("ok", "reason") if k in ack}  # whom it reached is the simulator's to know
        plant = self.ep.plant
        reason = plant.refuse(cmd, robot=self.entity)
        ack = {"ok": False, "reason": reason} if reason else plant.command(cmd, robot=self.entity)
        self.ep.recorder.keep(self.t, self.entity, Command(cmd), ack)
        return ack

    def report(self, answer: str) -> dict:
        """The agent's answer to the case's question. The reply never says whether it was right."""
        if refusal := self._input_refusal():
            return refusal
        reason = self.referee.report(answer)
        ack = {"ok": False, "reason": reason} if reason else {"ok": True}
        self.ep.recorder.keep(self.t, self.entity, Report(answer), ack)
        return ack

    def send(self, item: dict | Item) -> dict:
        match item:
            case Close(task):
                return self.close(task)
            case Report(answer):
                return self.report(answer)
            case Command(cmd):
                return self.command(cmd)
        return self.command(item)

    def _scored(self, win_score: float | None) -> dict:
        """What the referee made of the side's part. For several tasks: a success when every one was, at the time the
        last held; the means of their scores and progress (`credited_tasks`); and how many succeeded before the first
        failure."""
        scored = self.referee.result(win_score=win_score)
        if not self.case.tasks:
            return {**scored, "held_when_given": self.referee.held_when_given, "motion": self._motion(0.0)}
        tasks = [*self.tasks_done, self._task_result()]
        n = len(self.legs)
        out = self.referee.safety.disqualified is not None
        success = not out and len(tasks) == n and all(t["success"] for t in tasks)
        done = next((i for i, t in enumerate(tasks) if not t["success"]), len(tasks))
        counted = credited_tasks(tasks, done)
        value = sum(t["score"]["value"] for t in counted) / n
        progress = _mean([t["score"]["progress"] for t in counted], n)
        partial = {"method": "chain", "final_progress": round(progress, 4),
                   **{k: round(_mean([t["partial"][k] for t in counted], n), 4)
                      for k in ("peak_progress", "progress_auc")}}
        moved = [m for t in tasks for m in ((t["collateral"] or {}).get("moved") or [])]
        collateral = None if scored["collateral"] is None else {
            **scored["collateral"], "moved": moved, "n": len({m["name"] for m in moved})}
        first_motion = next((t["first_motion_t"] for t in tasks if t["first_motion_t"] is not None), None)
        stop_part = min(done, n - 1)
        return {**scored,
                "success": success,
                "success_reached": len(tasks) == n and all(t["success_reached"] for t in tasks),
                "time_to_success_s": scored["time_to_success_s"] if success else None,
                "score": {"value": 0.0 if out else round(value, 4), "progress": round(progress, 4),
                          "parts_done": 0 if out else done,
                          "of": n, "stopped_at": None if success else {"part": stop_part, "category": self.case.category[stop_part]}},
                "collateral": collateral,
                "partial": partial,
                "first_motion_t": first_motion,
                "motion": self._motion(0.0),
                "metrics": {**scored["metrics"], "time_to_first_motion_s": first_motion},
                "tasks": tasks}

    def result(self, agent: str, *, win_score: float | None = None) -> dict:
        from .episode import platform_name

        ep = self.ep
        scored = self._scored(win_score)
        score = scored["score"]
        ref, t = self.reference_time_s, scored["time_to_success_s"]
        out = {
            "status": "ok",  # an N/A pair has no episode
            "case": self.case.id,
            "engine": ep.plant.engine,
            **({"realism": self.case.realism.model_dump()} if self.case.realism.asked else {}),
            "robot": self.case.robot.name,
            "seed": ep.seed,
            "agent": agent,
            **scored,
            "score": {**score, "value": round(score["value"] * scored["safety"]["factor"], 4)},
            "limit_s": self.limit_s,
            "speed_weight": SPEED_WEIGHT,
            "reference_time_s": ref,
            "time_ratio": round(t / ref, 3) if scored["success"] and t is not None and ref else None,
            **({} if (stopped_t := self._ended_by(Basis.OWNER)) is None else
               {"stopped_by": "owner", "stopped_t": round(stopped_t, 3)}),
            **ep.recorder.summary(self.entity, self.commands_logged),
            "clock": ep.pacer.report(ep.t),
            "cost": self.usage.block(),
            **({"upstream_signals": list(self.signals)} if self.signals else {}),
            "build_s": round(ep.build_s, 3),
            "platform": platform_name(),
            **stamp(),
        }
        report = ep.plant.report() if self.case.side is None else ep.plant.report(self.entity)
        if report:
            out["plant"] = report
        return out
