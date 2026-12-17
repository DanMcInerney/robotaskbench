"""One solver's part of an episode: what an agent drives and is judged on, inside the world the episode owns.

An episode (rtb/core/episode.py) has one side per solver: a lone solver's, whose entity is `robot`, or a match's two,
`a` and `b` (`Case.sides`). Each side has its own observation, its own rows of the command log, its own close, usage
block, referees and safety record, and its own result. The episode steps the world and feeds every side's referee at
each tick; nothing here steps anything.

An agent that declares itself done (`close`) has its claim checked: the world runs on for the case's hold window with
no commands, and the success check must hold at the close and all through the window. An agent that never closes is
judged the same way at the time limit (`end`), or where whoever runs the episode stops it (`stop`). `running` says when
the side's ticks are over, window included. A scripted agent that never closes is not judged at all: its success is the
first time the check held. In a match, the end (`Episode.match`: its decision, its limit or its owner's stop) ends every
side still running where it stands, with no window after it, and judges it there (`Referee.cut`); a side whose part and
window were over before keeps its verdict.

A case with several tasks (`Case.tasks`, tiers 2 and up) is one episode: one world, one clock, and the robot where
the last task left it. Each task has a referee of its own, and only the one whose task is given is fed. A task is over
at the agent's close of it, or at its own limit, and its claim is judged over its window as any claim is, but the
robot's link stays up for observations. Only a running task takes commands or answers. Motion already underway
can still break the claim. When the window ends the next task is given (`turn`), whatever the referee
made of the last, so nothing an agent can see says how it did. After the last task's close the side's part ends as a
single task's does. A scripted agent, which never closes, is given the next task at the first tick the one before
it held. A match's sides each have one task.

A close may say which task it closes (`Close.task`, its number from 1), and one that names any but the task given is
refused, says which that is, and changes nothing. So a close that comes late (the task's limit came first), or is sent
again because its answer was lost, never ends a task its solver hasn't tried. A close with no number is of whichever
task is given when it comes.

The side's phase (`Side.phase`) is one of four:
- `Running`: the agent's part of the task given runs, until its close, the task's limit or the owner's stop.
- `Judging`: a task that is not the last is over, and the world runs on through its window, to `until`; the next task
  is then given (`turn`), back to Running.
- `Ended`: the agent's part is over, at `t` by its close of the last task, the last task's limit, a match's end (`cut`)
  or the owner's stop (`By`), and the verdict is final at `until`, when the window of the task given ends (a match's
  end has none). A stop while a task is Judging lets that task's window run out and gives no other.
- `Fell`: the robot fell at `t` under the case's `realism.falls_fail` (`judge_fall`), disqualified for it
  (rtb/core/safety.py): the side ended there, judged where it stood (`Referee.cut`, by `fall`), with no window after
  it. `before` is the phase it fell in, so an earlier end is still the agent's own.
`_NEXT` holds the moves. How the task given ended, if it has, is its referee's to say (`Referee.window`), and so is what
each task before it was judged on (its result's `success_basis`). `ended` is Ended or Fell: commands are refused from
then on. A first close that comes after the part ended without one is not the agent's, whatever ended it: its time is
kept beside the phase (`late_close_t`), once.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from ..moves import no_move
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


class By(Enum):
    """What ended an agent's part (`Ended`)."""

    CLOSE = "its close"
    LIMIT = "the time limit"
    MATCH = "the match's end"
    OWNER = "its owner's stop"


# how a task is over, by what its referee judges it on, as `Side.task` and the replies say it
_ENDED_BY = {Basis.CLAIM: "close", Basis.LIMIT: "limit", Basis.OWNER: "owner"}


@dataclass(frozen=True)
class Running:
    pass


@dataclass(frozen=True)
class Judging:
    until: float

    def complete(self, t: float) -> bool:
        return t >= self.until - 1e-9


@dataclass(frozen=True)
class Ended:
    t: float
    by: By
    until: float


@dataclass(frozen=True)
class Fell:
    t: float
    before: Running | Judging | Ended


Phase = Running | Judging | Ended | Fell
_NEXT: dict[type, frozenset[type]] = {Running: frozenset({Running, Judging, Ended, Fell}),
                                      Judging: frozenset({Running, Ended, Fell}),
                                      Ended: frozenset({Fell}), Fell: frozenset()}
_RUNNING = Running()


def _mean(shares: list[float], n: int) -> float:
    """The mean over a chain's `n` tasks of `shares`, each in [0, 1] (a task that is not among them counts 0). It is
    full only where every task's is: the mean of a task done and one a step short of done would round to done in the
    four decimals a record keeps."""
    if len(shares) == n and all(share >= 1.0 for share in shares):
        return 1.0
    return min(sum(shares) / n, SHORT_OF_DONE)


def credited_tasks(tasks: list[dict], done: int) -> list[dict]:
    """After the first failure, a goal that already held when given earns nothing."""
    return [t for i, t in enumerate(tasks) if i <= done or not t["held_when_given"]]


class Side:
    def __init__(self, ep: Episode, case: Case, usage: Usage, obs: dict):
        """`case`: the side's view of the episode's case (`Case.sides`), whose robot is this side's solver; `obs`: what
        its robot first observed."""
        self.ep, self.case = ep, case
        self.entity = case.robot.entity  # the solver's robot, by its name in the truth and the plant
        self.usage = usage  # what the solver spent: unknown unless its driver knows (the runner's agents spend nothing)
        self.signals: list[dict] = []  # advisory upstream telemetry reported via `rtb-task signal` (bounded)
        self.limit_s = ep.limit_s  # the episode's: a lone solver's, or a match's one for both sides
        # the committed baseline's time on this robot and seed: a lone solver's, or this side's of the match, which
        # holds one only where the side's reference won or drew against the house's on the other side
        self.reference_time_s = reference_time(case, ep.seed)
        self.obs = obs
        # the tasks in order, each a case of its own with its own referee (one, for a case with one task); the
        # robot's safety is the whole run's, kept once
        self.legs = case.legs()
        limits = case.limits() if case.tasks else [self.limit_s]
        self.referees = [Referee(self.legs[0], ep.world, ep.seed, limit_s=limits[0])]
        self.referees += [Referee(leg, ep.world, ep.seed, safety=self.referees[0].safety, limit_s=limit)
                          for leg, limit in zip(self.legs[1:], limits[1:], strict=True)]
        self.leg = 0  # which task is given: its referee is `referee`, its limit `leg_limit_s`
        self.leg_t0 = 0.0  # when it was given
        self.phase: Phase = _RUNNING  # the module's text; only `_to` sets it
        # when a first close came after the agent's part had ended without one, on the episode's clock; only `close`
        # sets it, once
        self.late_close_t: float | None = None
        self.tasks_done: list[dict] = []  # each task that is over, as its referee left it
        self.track = Track()  # the robot's true pose at each tick, which each task's `motion` is measured from
        # the agent's commands go through `command` and the log: not where a product's wire carries them to the robot
        # itself (its `logs_commands`), and then the result's `commands_sent` is null
        self.commands_logged = True

    def _to(self, new: Phase) -> None:
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move(f"side {self.entity} of {self.case.id}", self.phase, new)
        self.phase = new

    @property
    def t(self) -> float:
        return self.ep.t

    @property
    def referee(self) -> Referee:
        """The referee of the task given."""
        return self.referees[self.leg]

    @property
    def leg_limit_s(self) -> float:
        """The limit of the task given, from when it was given."""
        return self.referee.limit_s

    @property
    def _end(self) -> Ended | None:
        """The end of the agent's own part, before any fall; None while it runs, and when only the fall ended it."""
        own = self.phase.before if isinstance(self.phase, Fell) else self.phase
        return own if isinstance(own, Ended) else None

    @property
    def closed_t(self) -> float | None:
        """When the agent declared itself done, closing the last task; None if it has not."""
        return self._end.t if self._end is not None and self._end.by is By.CLOSE else None

    @property
    def ended_t(self) -> float | None:
        """When the agent's part ended: its close, or the limit it never closed before, its owner's stop or a match's
        end, or else the robot's fall; None while it runs."""
        return self._end.t if self._end is not None else self.phase.t if isinstance(self.phase, Fell) else None

    @property
    def stopped(self) -> bool:
        """Whoever runs the episode ended the agent's part (`stop`, or a match's)."""
        return self._end is not None and self._end.by is By.OWNER

    @property
    def last_task(self) -> bool:
        """The task given is the case's last (always, for a case with one)."""
        return self.leg == len(self.legs) - 1

    @property
    def over(self) -> bool:
        """The time limit of the task given is reached (success is the harness's business, not the client's). Not while
        a task that has ended waits for the next to be given: that one's limit has not started. A match's end ends its
        sides' parts itself (`Episode._decide`)."""
        return not isinstance(self.phase, Judging) and self.t >= self.leg_t0 + self.leg_limit_s - 1e-9

    @property
    def ended(self) -> bool:
        """The agent's part is over (Ended or Fell): commands are refused, and any hold window is running."""
        return isinstance(self.phase, (Ended, Fell))

    @property
    def running(self) -> bool:
        """Ticks are still to run for this side: until the limit and any close, and then through the hold window; and
        while a task that has ended waits for the next to be given."""
        match self.phase:
            case Fell():
                return False
            case Ended(until=until):
                return self.t < until - 1e-9
            case Judging():
                return True
        return not self.over

    @property
    def judged_out(self) -> bool:
        """The agent's part and its window are over: the verdict is final, and the referee is fed no more."""
        return self.ended and not self.running

    def refused_as_over(self) -> dict:
        """The reply to whatever the agent sends once its part is over (`ended`): refused, saying when it ended and by
        what. Not logged: the log replays the run exactly."""
        end = self._end
        if end is None:  # it fell while its part ran
            by = "the robot's fall"
        elif end.by is By.MATCH:
            by = "the match's decision" if self.ep.decided else "the time limit"
        else:
            by = end.by.value
        return {"ok": False, "reason": f"the episode is over: it ended at t = {self.ended_t:.2f} s, by {by}",
                "ended_t": self.ended_t}

    def close(self, task: int | None = None) -> dict:
        """The agent declares itself done, now, with the task `task` (its number from 1) or, with none, with the one
        given. One that names another than the task given is refused and changes nothing. The referee will judge its
        claim over the hold window. Only the first close while the agent's part runs counts: one after it ended, by an
        earlier close or without one, is refused and is not the agent's close (`closed_t`). The first close after it
        ended without one is kept as `late_close_t`, on the episode's clock: the last tick's time plus the wall time
        since it ran, so after the last tick the time runs on with the wall's (a world in real time) and never mixes the
        two clocks' origins."""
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
        self._end_part(By.CLOSE, Basis.CLAIM)
        return {"ok": True}

    def _not_given(self, task: int) -> str:
        """Why a close of `task`, which is not the one given, closes nothing."""
        if task > self.leg:
            return f"task {task} has not been given"
        was = self.tasks_done[task - 1]
        how = _ENDED_BY.get(Basis(was["success_basis"]))
        return f"task {task} is over" + ("" if how is None else f": it ended at t = {was['ended_t']:.2f} s, by its {how}")

    def end(self) -> None:
        """The time limit has passed and the agent never closed: success is judged here the same way, unclaimed. The
        limit of a task that is not the last ends that task alone. A side that has ended has nothing to end."""
        if self.ended:
            return
        if not self.last_task:
            self._end_task(Basis.LIMIT)
        else:
            self._end_part(By.LIMIT, Basis.LIMIT)

    def stop(self) -> None:
        """Whoever runs the episode stops it (`Episode.stop`), which is no close of the solver's. Its part ends now. The
        task given is judged as its limit would judge it, unclaimed, over its own window; one already being judged has
        its window run out as it would have. No other is given. Nothing for a side that has ended."""
        match self.phase:
            case Running():
                self._end_part(By.OWNER, Basis.OWNER)
            case Judging(until=until):
                self._to(Ended(self.t, By.OWNER, until))

    def _end_part(self, by: By, basis: Basis) -> None:
        """The agent's part ends now, with the task given, which is judged over its window."""
        window = self.legs[self.leg].claim_window_s
        self._to(Ended(self.t, by, self.t + window))
        self.referee.end(window, basis)

    def cut(self, basis: Basis) -> None:
        """A match ended now (`Episode._end_match`), by its decision, its limit or its owner's stop (`basis`), while this
        side's ticks ran: it is judged where it stands (`Referee.cut`), and its part ends here if it had not before."""
        self.referee.cut(basis)
        if not self.ended:
            self._to(Ended(self.t, By.OWNER if basis is Basis.OWNER else By.MATCH, self.t))

    def judge_fall(self) -> None:
        """After this tick's referee: under the case's `realism.falls_fail`, the robot's fall, which disqualified it
        (rtb/core/safety.py), ends the side now, in whatever phase, with no window after it: judged where it stands
        (`Referee.cut`, by `fall`). A side that fell before, or a case without the option, is left as it is."""
        if isinstance(self.phase, Fell) or not self.case.realism.falls_fail:
            return
        disqualified = self.referee.safety.disqualified
        if disqualified is None or disqualified["event"] != "fall":
            return
        self.referee.cut(Basis.FALL)
        self._to(Fell(self.t, self.phase))

    def _end_task(self, basis: Basis) -> dict:
        """The agent's part of a task that is not the last is over, by its close or by the task's limit. Its claim is
        judged over its window as a last task's is, with the robot's link up for observation. A second close
        inside the window is refused: there is nothing yet to close. The reply says another task follows and when,
        which is no word on this one: it follows whatever the referee makes of it."""
        if isinstance(phase := self.phase, Judging):
            w = self.referee.window
            return {"ok": False, "reason": f"this task was ended at t = {w.t:.2f} s, by its {_ENDED_BY[w.basis]}, and "
                                           f"the next is given at t = {phase.until:.2f} s: there is nothing to close "
                                           "until then",
                    "more": True, "next_t": phase.until}
        window = self.legs[self.leg].claim_window_s
        self._to(Judging(self.t + window))
        self.referee.end(window, basis)
        if basis is Basis.CLAIM:  # in the log, so a replay closes the task at the same tick
            self.ep.recorder.keep(self.t, self.entity, Close(self.leg + 1), {"ok": True})
        return {"ok": True, "more": True, "next_t": self.t + window}

    def expire(self, closes: bool) -> None:
        """A client with an explicit close gets its judging window even at timeout."""
        if closes and self.over and self.accepting:
            self.end()

    def turn(self, closes: bool) -> bool:
        """Give the next task, if it is time: the window of the one that ended has run (`_end_task`), or, for a
        scripted agent that never closes (`closes` false), the one given has held or timed out. True when a task was given."""
        match self.phase:
            case Ended() | Fell():
                return False
            case Judging() as phase:
                if not phase.complete(self.t):
                    return False
            case Running():
                # A script never claims completion. Freeze its verdict exactly at the deadline,
                # including a success on the last tick, before deciding whether to stop.
                if self.last_task or closes or not (self.referee.done or self.over):
                    return False
        self.tasks_done.append(self._task_result())
        self.leg += 1
        self.leg_t0 = self.t
        self._to(_RUNNING)
        self.referee.begin(self.t)
        return True

    def _task_result(self) -> dict:
        """The task given, as its referee leaves it now: what a case of it alone would report of the task, with when
        it was given and how long it had. `time_s` is its time to success from when it was given. `held_when_given`:
        whether its goal (the check without the hold of its last step) already held at its first measurement."""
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
        """How the body moved and stood from `t0` to the end of the span of the task given (rtb/core/motion.py): to
        when its success first held, or, if it never did, to the end of the agent's part of it (its close, or the
        task's limit), or to now for a task still running. A measurement: nothing here reads it, and whatever fails
        in it costs the result this block (None) and nothing else, as the run's record does (rtb/record)."""
        ref = self.referee
        t1 = ref.success_t if ref.success_t is not None else self.t if ref.ended_t is None else ref.ended_t
        try:
            return measure(self.track, t0, max(t0, float(t1)))
        except Exception as e:  # noqa: BLE001 (a measurement for people: the verdict and the score stand without it)
            print(f"no motion block for this result: {e!r}", file=sys.stderr, flush=True)
            return None

    def task(self) -> dict:
        """The task given now, for whoever tells the agent: which it is (from 1), its sentence and when it was given;
        `closed` once the agent's part of it is over and the next is not yet given, with what ended it (`ended_by`: its
        `close`, its `limit`, or the `owner`'s stop), if its claim is judged over a window. Never how many are to
        come."""
        window = self.referee.window
        return {"n": self.leg + 1, "say": self.legs[self.leg].say, "given_t": round(self.leg_t0, 3),
                "closed": not isinstance(self.phase, Running),
                **({} if window is None else {"ended_by": _ENDED_BY[window.basis]})}

    @property
    def accepting(self) -> bool:
        """An open assignment can take commands. A judging window only takes observations."""
        return isinstance(self.phase, Running)

    def _input_refusal(self) -> dict | None:
        """A closed assignment takes no more input, even from a wire draining queued packets."""
        if isinstance(self.phase, Running):
            return None
        if isinstance(self.phase, Judging):
            return {"ok": False, "reason": "task closed", "more": True, "next_t": self.phase.until}
        return self.refused_as_over()

    def command(self, cmd: dict) -> dict:
        """One command for this side's robot, logged under its entity, whether the robot takes it or refuses it."""
        if refusal := self._input_refusal():
            return refusal
        if isinstance(cmd, dict) and cmd.get("verb") == "radio_send":
            if self.ep.radio is None:
                ack = {"ok": False, "reason": "radio is not enabled on this case"}
            else:
                ack = self.ep.radio.send(
                    self.entity,
                    cmd.get("payload"),
                    to=cmd.get("to"),
                    channel=str(cmd.get("channel", "default")),
                    t=self.t,
                    positions=self.ep.state.pos,
                )
            self.ep.recorder.keep(self.t, self.entity, Command(cmd), ack)
            return ack
        plant = self.ep.plant
        reason = plant.refuse(cmd, robot=self.entity)
        ack = {"ok": False, "reason": reason} if reason else plant.command(cmd, robot=self.entity)
        self.ep.recorder.keep(self.t, self.entity, Command(cmd), ack)
        return ack

    def report(self, answer: str) -> dict:
        """The agent's answer to the case's question (an Inspect case), now: the referee judges it by the world as it is
        (the last tick's truth), and only the first answer it takes counts. Logged with the commands, so a replay gives
        it at the same tick. The reply never says whether it was right."""
        if refusal := self._input_refusal():
            return refusal
        reason = self.referee.report(answer)
        ack = {"ok": False, "reason": reason} if reason else {"ok": True}
        self.ep.recorder.keep(self.t, self.entity, Report(answer), ack)
        return ack

    def send(self, item: dict | Item) -> dict:
        """What the solver asks, whoever carries it (the bridge, an in-process agent's `act`, a replay): a command, also
        as the plain dict an agent gives; an answer; or a close."""
        match item:
            case Close(task):
                return self.close(task)
            case Report(answer):
                return self.report(answer)
            case Command(cmd):
                return self.command(cmd)
        return self.command(item)

    def _scored(self, win_score: float | None) -> dict:
        """What the referee made of the side's part. A case with one task: its referee's result. A case with several:
        the last task's, with the whole's in place of what is one task's alone. It succeeds when every task did, at
        the time the last one held. Its score is the mean of the tasks' (a task never given scores 0, and so does one
        whose goal already held when it was given, after a task that failed: the robot did nothing for it, as one told
        to go back to where it started that never left), so it is 1.0 only for a success. `parts_done` counts the
        tasks that succeeded from the first on, in order, as CALVIN counts a
        chain, and `stopped_at` is the first that did not. As in a single task (`Referee.result`), a disqualified run
        has not succeeded and scores `0.0` with `parts_done = 0` and `composite = 0.0`, while keeping `progress`,
        `stopped_at` and per-task `tasks`. `tasks` holds each task as it ended, with its own breakdown (`partial`) and
        its own goal's margins (`stl`). The whole's `partial` is the chain's, made as its score is: its progress, and
        the mean over the chain's tasks of each one's peak and of each one's time-weighted progress, so that it says
        what the score says (until 15 December 2026 it was the last task's alone, all zeros beside a chain half done).
        `motion` is how the
        body moved and stood (rtb/core/motion.py): the one task's, or the whole stay's with each task's own in `tasks`."""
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
                "composite": 0.0 if out else round(value * scored["safety"]["factor"], 4),
                "collateral": collateral,
                "partial": partial,
                "first_motion_t": first_motion,
                "motion": self._motion(0.0),  # the whole stay's, from its start; each task's own is in `tasks`
                "tasks": tasks}

    def result(self, agent: str, *, win_score: float | None = None) -> dict:
        """The side's result: an episode's of one solver, whole, or one side's of a match's record."""
        from .episode import platform_name

        ep = self.ep
        scored = self._scored(win_score)
        ref, t = self.reference_time_s, scored["time_to_success_s"]
        out = {
            "status": "ok",  # an N/A pair has no episode (`pairs.na_result`)
            "case": self.case.id,
            "engine": ep.plant.engine,
            "physics": self.case.physics,
            "look": self.case.look,
            **({"realism": self.case.realism.model_dump()} if self.case.realism.asked else {}),  # what it asked for
            "robot": self.case.robot.name,
            "seed": ep.seed,
            "agent": agent,
            **scored,
            "limit_s": self.limit_s,
            "speed_weight": SPEED_WEIGHT,
            "reference_time_s": ref,  # the reference's time on this robot and seed
            # the agent's time to success over the reference's, for a success
            "time_ratio": round(t / ref, 3) if scored["success"] and t is not None and ref else None,
            # whoever runs the episode stopped it before the solver's close or the limit (`stop`): no trial to count
            **({"stopped_by": "owner", "stopped_t": round(self.ended_t, 3)} if self.stopped else {}),
            **ep.recorder.summary(self.entity, self.commands_logged),
            "clock": ep.pacer.report(ep.t),
            "cost": self.usage.block(),
            **({"upstream_signals": list(self.signals)} if self.signals else {}),
            "build_s": round(ep.build_s, 3),
            "platform": platform_name(),
            **stamp(),
        }
        report = ep.plant.report() if self.case.side is None else ep.plant.report(self.entity)  # each side's its own
        if report:
            out["plant"] = report
        return out
