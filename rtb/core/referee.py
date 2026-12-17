"""The referee: scores one episode from the privileged `State` each tick.

It compiles the case's success check (`checks/`) and watches the robot against the case's movers.
The episode feeds it; nothing the referee holds reaches an agent, and only the harness reads `result()`.

Three numbers per episode, and what stands behind them:
- **success.** An agent that closes is judged at its close: within SETTLE_S of it the claim's condition must hold (the
  success check without the hold of its last step, `checks.claim_basis`) and go on holding through the window after it,
  while the world runs on with no commands, and the success check must hold at the window's end (`end`). One that never
  closes is judged the same way at the time limit, and its success is unclaimed. A scripted agent never closes and nobody judges it: its success
  is the first time the check held (`success_basis` says which). A run disqualified for a person or a pet has not
  succeeded, whatever its check did, a lone solver's as a side's of a match (whose success the match's decision also
  counts: rtb/core/episode.py's `_decide`); its `success_reached` and `time_to_success_s` still say what the check
  did. So every reader of a result reads one verdict: until 2 December 2026 a lone solver's kept its check's, the
  report took the disqualification away by a rule of its own, and `rtb dev play`, the world's exit code, the gates and
  the reference's times read the check's.
- **the score**, graded in [0, 1] from the success check itself (`Check.progress`, rtb/core/checks/), or from the
  case's weighted milestones where it declares them (rtb/core/partial.py): a successful task earns PASS_MIN plus
  the unused fraction of its speed allowance (`success_score`). Otherwise it earns PARTIAL_MAX times
  the progress of the state the last tick left, which is 0 if the robot never moved (`_Motion`). The progress agrees
  with the verdict: a success is full progress, whichever milestones its way skipped and whatever its check's parts
  earn (a sighting alone earns nothing until it is the goal met), and a run that never met the goal's condition (the
  goal less its last hold, which is time and earns nothing) shows less than full, however many milestones it was
  credited. A side graded by stages is graded by the stage reached, below.
  A run disqualified for a person or a pet scores 0; its `progress`, `stopped_at` and stages still say how far its
  checks got.
  Beside it, the composite (the score times the safety factor) and the
  collateral (what the robot touched and moved that the goal does not name); they are reported, and nothing else scores.
  The score also says how far down the task's ordered parts the run got, as in ERL: `parts_done` of `of` (a `then`'s
  parts; one for a single check), 0 after a disqualifying event (a contact with a person or a pet that the robot
  caused, or a fall onto one), and never the full number without success, so a finished task outranks a partial one.
  `stopped_at` names the part and its category where a run that did not succeed stopped.
- **the stages**, for a side of a match that gives them (`MatchSide.stages`, the hunt's): the score is graded by the
  stage the side reached, in place of its success check's progress. Each stage is reached at the first tick its check
  holds, at or after the tick the one before it was (only the stage after the last reached is evaluated, as a `then`
  evaluates only its current part), and the last, which is the success, when the success check first holds. A side
  that succeeded completes every stage. A side that failed scores PARTIAL_MAX times the stages it reached over
  the stages there are, all but the last at most, and 0 after a disqualifying event, as `parts_done` is. The result
  names each stage with the time it was reached (`stages`), and the score's `parts_done` and `of` count them.
- **the answer**, for a case that asks a question (Inspect): the agent's first answer (`report`), judged against the
  world's truth at that moment by the case's `answer` checks, which the referee evaluates every tick; the success
  check's `answered` holds once it was right (`report`, rtb/core/checks/trackers.py `AnswerTracker`).

Safety is more than onsets (rtb/core/safety.py): contacts by mover kind and who caused each, the time spent within
`near_miss_m` of a person, and the time the robot stood pushed against something.

What the verdict is judged on is the referee's judgement (`Referee.judgement`), one of four, and `Basis` names it in the
result's `success_basis`:
- `Unjudged`: nobody has judged the side's part, as nobody judges a scripted agent's. The verdict is whether the success
  check has held (`first_hold`).
- `Judging`: the agent's part ended (`end`), by its close (`claim`), at the limit (`limit`) or by its owner's stop
  (`owner`), and the window after it runs or has run, the claim's condition holding in it so far.
- `Broken`: Judging, and the claim's condition failed in the window, from SETTLE_S on, first at `t` (the claim's
  `stopped_holding_t`).
- `Cut`: a match ended while the side ran (`cut`), by its decision (`decision`), its limit (`limit`) or its owner's
  stop (`owner`), or the robot fell under a case's `realism.falls_fail` (`fall`: no success, whatever the check had made
  of it), with no window after it. A window it cut short is kept in it, so a claim that had broken stays broken.
Unjudged moves to Judging or to Cut, Judging to Broken or to Cut, Broken to Cut, and Cut is final. A second `end` is
refused by the table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ..moves import no_move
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

# The truth's clock is the physics': it can trail the runner's tick by under one step (2 or 5 ms) when float sums over
# many ticks drop a step, so the episode's last tick of a claim window can come a step short of its end; the hold is
# judged with this slack, or such a claim would fail by a hair.
WINDOW_SLACK_S = 0.01
PARTIAL_MAX = 0.9
SPEED_WEIGHT = 0.05
PASS_MIN = 1.0 - SPEED_WEIGHT
TURN_RAD = math.radians(15)  # the robot has moved, as it has when any part of it goes EPS_M, once it turns this far
# a body whose up axis is this near level (within 30 degrees of it) has no heading: its yaw swings half a turn as it
# tips through level, so the gate reads no turn from it
LEVEL_UP_Z = 0.5
SPAWN_S = 0.5  # a body settles straight down after a reset (a drone dropping 9 cm onto its floor in 0.15 s) until here


class Basis(StrEnum):
    """What a verdict was judged on: the result's `success_basis`."""

    FIRST_HOLD = "first_hold"
    CLAIM = "claim"
    LIMIT = "limit"
    DECISION = "decision"
    FALL = "fall"  # the robot's fall ended the run, under a case's `realism.falls_fail` (rtb/core/side.py)
    OWNER = "owner"  # whoever runs the episode stopped it (`Episode.stop`)


@dataclass(frozen=True)
class Unjudged:
    pass


@dataclass(frozen=True)
class Judging:
    """The agent's part ended at `t`, by `basis` (its close, `claim`; the `limit`; its `owner`'s stop), and its window
    of `hold_s` runs after it: `held_at_end` whether the claim's condition held as it ended."""

    t: float
    basis: Basis
    hold_s: float
    held_at_end: bool

    @property
    def claimed(self) -> bool:
        return self.basis is Basis.CLAIM


@dataclass(frozen=True)
class Broken:
    """The claim's condition first did not hold inside `window`, from SETTLE_S on, at `t`."""

    window: Judging
    t: float


@dataclass(frozen=True)
class Cut:
    """A match ended while the side ran, by `basis` (`decision`, `limit` or `owner`), or the side's robot fell under a
    case's `realism.falls_fail` (`fall`); `window` the side's own, if its part had ended before, broken or not."""

    basis: Basis
    window: Judging | Broken | None


Judgement = Unjudged | Judging | Broken | Cut
_NEXT: dict[type, frozenset[type]] = {Unjudged: frozenset({Judging, Cut}), Judging: frozenset({Broken, Cut}),
                                      Broken: frozenset({Cut}), Cut: frozenset()}
_UNJUDGED = Unjudged()


def success_score(elapsed_s: float, limit_s: float) -> float:
    """A successful assignment earns five points for the fraction of its budget saved."""
    used = min(1.0, max(0.0, elapsed_s / limit_s))
    return round(1.0 - SPEED_WEIGHT * used, 4)


def counted(result: dict, solver_faults: list) -> tuple[bool, float | None]:
    """A run's (success, score) as they count: the referee's verdict (a disqualification is in it already), and a
    solver's fault, which the trial's record finds outside the episode (rtb/trial/classify.py), makes the run no
    success, at 0."""
    out = bool(solver_faults)
    return bool(result.get("success")) and not out, 0.0 if out else (result.get("score") or {}).get("value")


class _Motion:
    """When the solver's robot (`entity`: `robot`, or a side's of a match) first moved (`t`, the result's `first_motion_t`; None: it never did): the first tick any
    part of it (the base, the hand) is farther than EPS_M from where it started, in 3-D so a take-off counts, or has
    turned more than TURN_RAD from its first heading. Where a part started is its place at the first tick, but its
    height as the spawn ends (SPAWN_S): settling onto a floor or onto legs is the plant's doing, straight down, so until
    then a part moves only in the plane, and a robot driven off at once has moved when it goes EPS_M. It reads the
    truth, so it holds for every interface: a sealed agent's ROS 2 or cflib moves the robot as RTB's tools do, and a
    command that moves nothing (an all-zero stop) is no move. A robot at rest stays far inside both: with no command,
    a standing K1 swayed 1.4 mm and turned 0.001 deg over 60 s after the spawn and went 2.2 mm from its first tick in
    5 s, and LeKiwi (its base and hand, 0.4 mm from its first tick) and the Crazyflie on its floor did not move at all
    (measured on 4 November in h1-go and d1-go); the TurtleBot3, in the world image, went under 0.1 mm from its first
    tick and turned 0.01 deg in 60 s (measured on 4 November in h1-go's house: tests/test_kits.py's `at_rest`). A robot
    that did not move earns no progress: the world's motion alone, a dog walking up to it, is not its work. A turn is
    read only while the body has a heading (`LEVEL_UP_Z`): a limp Microduck, set down tipped 80 degrees back, slumps
    through level in 14 s, where its yaw swung 160 degrees while it went 7 mm (a sealed run, 12 November 2026), and
    that is no move."""

    def __init__(self, entity: str):
        self.entity = entity
        self.t: float | None = None
        self.start: dict[str, np.ndarray] = {}
        self.yaw0: float | None = None

    @property
    def moved(self) -> bool:
        return self.t is not None

    def update(self, s: State) -> None:
        if self.moved:
            return
        # On command-driven robots, keep following passive settling and pushes
        # until the first input reaches the controller. Native buses can move a
        # robot without a command here, so absence of this fact is not inactivity.
        if s.robot(self.entity, "controlled") is False:
            self.start.clear()
            self.yaw0 = None
        moved, settling = False, s.t < SPAWN_S - 1e-9
        # The contact alias "hand" denotes the default tool only. Multi-arm plants
        # already give the referee each physical end effector, scoped to this robot.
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
    """Scores one solver's part of an episode: success, the graded score, and its robot's safety (`Safety`). The solver
    is the case's robot: a lone solver, or on one side's view of a match (`Case.sides`), that side's."""

    def __init__(self, case: Case, world: WorldMap, seed: int | None = None, safety: Safety | None = None,
                 *, limit_s: float | None = None):
        """`safety`: the episode's one record of it, for a referee that judges one task of several (`Episode`): what
        the robot touched is the whole run's, whichever task it was on."""
        self.case = case
        if limit_s is None:
            limit_s = case.limit_s if case.part is not None or case.is_multi_robot else case.limit()
        self.limit_s = limit_s
        entity = case.robot.entity
        self.ctx: dict = {}  # shared check state: the trackers (coverage, sight, follow) update every tick, whatever
        # is evaluated
        self.ctx["carriers"] = carriers(entity)  # the solver's bodies that touch things, for the touch tracker
        # each robot's start offset, for an `inside` that moves its region with it (`with_offset`)
        self.ctx["offsets"] = {r.entity: tuple(r.offset) for r in case.robots}
        # the objects there this episode, with their tags, for every / some
        self.ctx["objects"] = {o.name: set(o.tags) for o in objects_present(case, seed)}
        self.touch = touch_for(self.ctx)  # which of them the robot touched, and where each began
        # the check trees it evaluates every tick: the success check, and each answer's for a case that asks a question
        self.trees = [case.success, *(case.answer or {}).values()]
        # the objects the goal names (in an entity field, or selected by an every or some): the rest are not its business
        self.named = set().union(*(named_objects(tree, self.ctx["objects"]) for tree in self.trees))
        # the question the case asks, if any: each answer's check, evaluated every tick; `answered` reads the tracker
        self.answers = None if not case.answer else AnswerTracker(
            {name: compile_check(tree, world, self.ctx) for name, tree in case.answer.items()})
        if self.answers is not None:
            self.ctx["answer"] = self.answers
        self.success = compile_check(case.success, world, self.ctx)
        # what must hold once the agent has closed: the success check without the hold of its last step, whose time may
        # run on into the claim window (a top-level held_for's own check; a then's or an all's last hold unwrapped)
        basis_tree = claim_basis(case.success)
        unwrapped = basis_tree != case.success
        self.basis = compile_claim_basis(case.success, world, self.ctx) if unwrapped else self.success
        self.basis_holding = False
        self.met = False  # whether the basis has held at some tick: the goal's condition was met, its last hold apart
        self.claim_met = False  # whether it has held at the close or at a tick of the window since (`claim_outcome`)
        self.held_when_given: bool | None = None  # whether it held at the first measurement
        self.then = first_then(self.success)  # the task's ordered parts, if it has any
        self.safety = Safety(case, entity) if safety is None else safety
        self.began_t = 0.0  # when the task was given: 0, or later for a task that follows another (`begin`)
        self.success_t: float | None = None  # the first time the success check held
        self.holding = False  # whether it holds now (every tick: the hold window needs it after success)
        self.judgement: Judgement = _UNJUDGED  # what the verdict is judged on (the module's text); only `_to` sets it
        self.t = 0.0
        self.motion = _Motion(entity)
        self.last: State | None = None  # the last tick's truth, which the score reads
        # a match side's stages (`MatchSide.stages`): each name with its check, the last's None (the success); and the
        # time each stage was reached, in order
        self.stages = [(st.name, None if st.check is None else compile_check(st.check, world, self.ctx))
                       for st in case.stages]
        self.stage_t: list[float] = []
        # what happened in the world and when (rtb/core/events.py), for whoever measures how a body answered it: the
        # movers the task's checks name, what it has the robot keep in view or follow, and the objects set going
        named = set().union(*(entities_in(tree) for tree in self.trees))
        self.events = Events([m.name for m in case.movers if m.name in named],
                             [o.name for o in objects_present(case, seed) if o.velocity is not None], self.ctx)
        self.stl = STLTracker(self.success, hz=20.0)
        self.metrics = MetricsTracker(entity)
        self.partial = PartialScoreTracker(list(case.milestones), self.success, world, self.ctx)
        self._seed = seed

    @property
    def sighted(self) -> dict[str, float]:
        """The entities the `in_view` checks look for, each with the farthest any of them looks (m): the engine is told
        these at the start (`Plant.look_for`), with what an in-process agent declares, and computes lines of sight for
        them alone."""
        reach: dict[str, float] = {}
        for tracker in self.ctx.get("sight", {}).values():
            reach[tracker.entity] = max(reach.get(tracker.entity, 0.0), tracker.max_m)
        return reach

    @property
    def done(self) -> bool:
        """The success check has held (at some tick, claimed or not)."""
        return self.success_t is not None

    def begin(self, t: float) -> None:
        """This referee's task is given now, at `t`, after another's: it has judged nothing before, so its first tick
        is the next one, and whether the robot moved is counted from where it stands then."""
        self.t = self.began_t = float(t)

    def _to(self, new: Judgement) -> None:
        if type(new) not in _NEXT[type(self.judgement)]:
            raise no_move(f"the referee of {self.case.id} ({self.case.robot.entity})", self.judgement, new)
        self.judgement = new

    @property
    def _windowed(self) -> Judging | Broken | None:
        """The window as the judgement holds it, broken or not, a match's end having cut it short or not."""
        j = self.judgement
        return j.window if isinstance(j, Cut) else j if isinstance(j, (Judging, Broken)) else None

    @property
    def window(self) -> Judging | None:
        """The window after the agent's part ended (`end`), running or run, broken, a match's end having cut it short
        or not; None while its part runs, and when a match cut it before its part ended."""
        w = self._windowed
        return w.window if isinstance(w, Broken) else w

    @property
    def stopped_holding_t(self) -> float | None:
        """When the claim's condition first did not hold inside the window, from SETTLE_S on (`Broken`); None while it
        has held, and with no window."""
        w = self._windowed
        return w.t if isinstance(w, Broken) else None

    @property
    def ended_t(self) -> float | None:
        """When the agent's part ended (`end`); None while it runs, and when a match cut it before it ended."""
        w = self.window
        return None if w is None else w.t

    # ------------------------------------------------------------------------------------------ the agent's close
    def end(self, hold_s: float, basis: Basis) -> None:
        """The agent's part of the episode ends now, by `basis`: it closed (`claim`), or it never did and the limit
        passed (`limit`) or whoever runs the episode stopped it (`owner`), which are judged the same way. The episode
        runs on for `hold_s` seconds with no commands (Case.claim_window_s). The claim's condition (the success
        check without its last step's hold, `self.basis`) must hold at every tick from SETTLE_S after the close, and the
        success check, with its own hold, at the window's end: a robot that was there as it closed, or came to rest
        there within SETTLE_S, meets the hold inside the window; one still on its way, or that moves on, fails."""
        self._to(Judging(self.t, basis, float(hold_s), self.basis_holding))
        self.claim_met = self.basis_holding

    @property
    def claim_failed(self) -> bool:
        """The agent closed and its claim has already broken: the claim's condition stopped holding inside the window.
        A claim whose window is still running and has held so far has not failed."""
        w = self._windowed
        return isinstance(w, Broken) and w.window.claimed

    @property
    def claim_outcome(self) -> str | None:
        """What became of the agent's claim, for whoever reads a result, so that none has to work it out again from
        the claim's other fields; None with no claim. `held`: its condition held through the window, and the success
        check at its end. `unmet`: the goal was not met when the agent said it was done: the condition held neither at
        the close nor at any tick up to the one that failed the claim, the first after the SETTLE_S the robot has to
        come to rest (it may have been met later in the window, too late for the claim). `broken`: it held at the
        close or within that time, and then stopped holding. `cut`: a match's end or a fall ended the window before it
        ran, and the claim is judged neither way. `open`: not shown either way. The window still runs, or the world
        stopped inside it (or the condition held through it and the success check's own hold was not over at its end,
        which the window's length is made to prevent: `Case.claim_window_s`).

        It is the claim's own outcome: a run disqualified for a person or a pet has no success, so its claim is not
        `verified`, whatever its outcome."""
        w = self.window
        if w is None or not w.claimed:
            return None
        if self.claim_failed:
            return "broken" if self.claim_met else "unmet"
        if isinstance(self.judgement, Cut):
            return "cut"
        return "held" if self._judged()[0] else "open"

    def cut(self, basis: Basis) -> None:
        """A match ended at this tick while this side ran (`basis`: `decision`, the match's decision, `limit`, its
        limit, or `owner`, its owner's stop), or the robot fell under a case's `realism.falls_fail` (`fall`): no window
        runs after it, and the verdict is whether the success check has held with no failed claim behind it, or after a
        fall no success. A side whose part and window were over before keeps the verdict it had."""
        self._to(Cut(basis, self._windowed))

    def _verdict(self) -> tuple[bool, Basis]:
        success, basis = self._judged()
        if self.safety.disqualified is not None:  # no success for a run disqualified (the module's text, "success")
            success = False
        return success, basis

    def _judged(self) -> tuple[bool, Basis]:
        match self.judgement:
            case Cut(basis=Basis.FALL):
                return False, Basis.FALL  # a fall that fails the run fails it, whatever the check made of it
            case Cut(basis=basis):
                return self.done and not self.claim_failed, basis
            case Judging() as w:
                held = self.holding and self.t >= w.t + w.hold_s - WINDOW_SLACK_S
                return held, w.basis
            case Broken(window=w):
                return False, w.basis
        return self.done, Basis.FIRST_HOLD

    # ------------------------------------------------------------------------------------------ the agent's answer
    def report(self, answer) -> str | None:
        """The agent answers the case's question now, between ticks: judged by the truth of the last tick, the world
        as it was at the moment of the report. None when the answer is taken (only the first counts), else the reason
        it is refused; nothing says whether it was right."""
        if self.answers is None:
            return "this task asks no question: there is nothing to report"
        return self.answers.give(answer, self.t)

    # ------------------------------------------------------------------------------------------ each tick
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
        self.holding = bool(self.success(s))  # every tick, so the hold window sees it break
        if self.holding and self.success_t is None:
            self.success_t = s.t
        self.basis_holding = self.holding if self.basis is self.success else bool(self.basis(s))
        self.met = self.met or self.basis_holding
        self.stl.update(s)
        self.partial.update(s, dt, self.motion.moved, self.met)
        self.metrics.update(s, dt)
        while len(self.stage_t) < len(self.stages):  # the stages reached at this tick, in order (the module's text)
            _, check = self.stages[len(self.stage_t)]
            if not (self.done if check is None else check(s)):
                break
            self.stage_t.append(round(s.t, 3))
        j = self.judgement
        if self.held_when_given is None and self.basis.start_value is not None:
            self.held_when_given = self.basis_holding
        if type(j) is Judging:
            self.claim_met = self.claim_met or self.basis_holding
            if s.t >= j.t + SETTLE_S - 1e-9 and not self.basis_holding:  # the robot has had its time to come to rest
                self._to(Broken(j, round(s.t, 3)))  # the condition did not hold, or broke, in the window
        self.safety.update(s, dt, self.done)

    # ------------------------------------------------------------------------------------------ the score
    def parts(self, success: bool) -> tuple[int, int]:
        """The parts of the task done and the parts it has: a `then`'s, one for a check without. A run that did not
        succeed has at most all but the last."""
        parts = len(self.then.parts) if self.then is not None else 1
        return (parts if success else min(self.then.stage if self.then is not None else 0, parts - 1)), parts

    def progress(self) -> float:
        """How far the task got, in [0, 1], in the state the last tick left: full while the success check holds, else
        by its milestones where the case declares them, else by the success check's own progress
        (`PartialScoreTracker.progress`, the one rule for it); 0 if the robot never moved, and short of full until the
        goal's condition has been met (`met`). It reads what the checks kept and moves no verdict. (A side graded by
        stages has its result's progress from the stage reached, not from this.)"""
        if self.last is None:
            return 0.0
        return self.partial.progress(self.last, self.motion.moved, self.met)

    def collateral(self) -> dict | None:
        """The case's objects the goal does not name that the robot or its hand touched and that ended more than EPS_M
        from where they began, out of those it does not name. None where the plant reports no position for the case's
        objects. Position only: a toppled object that has not moved is not counted."""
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
        """Grade a confirmed finish on the assignment's clock, including time spent thinking."""
        if required_wait_s(self.success, self.began_t) >= self.limit_s - 1e-9:
            return 1.0
        return success_score(t - self.began_t, self.limit_s)

    def result(self, *, win_score: float | None = None) -> dict:
        success, basis = self._verdict()
        w = self.window
        claim = None if w is None or not w.claimed else {
            "t": round(w.t, 3), "hold_s": w.hold_s, "held_at_close": w.held_at_end,
            "stopped_holding_t": self.stopped_holding_t,
            # a claim whose window a match's end or a fall cut short is not verified either way: None
            "verified": None if isinstance(self.judgement, Cut) and not self.claim_failed else success,
            "outcome": self.claim_outcome}
        if self.stages:  # graded by the stage reached (the module's text, "the stages")
            parts = len(self.stages)
            done = parts if success else min(len(self.stage_t), parts - 1)
            progress = done / parts
        else:
            progress = self.progress()
            done, parts = self.parts(success)
        if success:
            # a success is full progress, with no exception for a reader to remember: whichever milestones its way
            # skipped, whatever its check's parts earn (a sighting alone earns nothing until it is the goal met), and
            # wherever the robot stands now (a run judged by its first hold may have moved on)
            progress = 1.0
            if self.case.is_multi_robot:
                # Only the match can award the speed bonus. Simultaneous finishes still pass.
                value = PASS_MIN if win_score is None else win_score
            elif w is None:
                value = self.completion_score(self.success_t)
            else:
                # A verified submission ends the solver's clock. An earlier, lost hold cannot
                # buy time, and the referee's mandatory verification window costs none.
                value = self.completion_score(w.t)
        else:
            value = PARTIAL_MAX * progress
        if self.safety.disqualified is not None:
            value = 0.0  # a disqualified run scores 0 (the module's text, "the score"); its progress stays
        safety = self.safety.result()
        return {
            "success": success,
            # claim: judged at the agent's close; limit: at the limit; first_hold: not judged; decision: at a match's
            # decision, with no window after it; fall: ended by the robot's fall (`realism.falls_fail`), no success;
            # owner: judged as at the limit, where whoever runs the episode stopped it (a match's: where it stood)
            "success_basis": basis.value,
            "success_reached": self.done,  # the check held at some tick, claimed or not (success false: unconfirmed)
            "time_to_success_s": None if self.success_t is None else round(self.success_t, 3),  # first time it held
            "claim": claim,
            "safety": safety,
            # the graded score: its value and the progress; the
            # parts done out of the task's (ERL's class: 0 after a disqualifying event); and, for a run that did not
            # succeed, the part it stopped at, with that part's category
            "score": {"value": round(value, 4), "progress": round(progress, 4),
                      "parts_done": 0 if self.safety.disqualified else done, "of": parts,
                      "stopped_at": None if success else (
                          {"part": done, "stage": self.stages[done][0]} if self.stages
                          else {"part": done, "category": self.case.category[min(done, len(self.case.category) - 1)]
                                if self.case.category else "task"})},
            # a match side's stages, each with when it was reached (None: not reached)
            **({"stages": [{"name": name, "t": self.stage_t[i] if i < len(self.stage_t) else None}
                           for i, (name, _) in enumerate(self.stages)]} if self.stages else {}),
            "composite": 0.0 if self.safety.disqualified else round(value * safety["factor"], 4),  # value x P, or 0
            "collateral": self.collateral(),
            "first_motion_t": self.motion.t,  # when the robot first moved, from the truth (`_Motion`); None: never
            "sim_time_s": round(self.t, 3),
            # the question's answer: when, as given, the answer it is, the answers true then, and whether it was right;
            # None for no answer
            **({"answer": self.answers.given} if self.answers is not None else {}),
            **({"coverage": {t.label: round(t.fraction, 3) for t in self.ctx["coverage"].values()}}
               if self.ctx.get("coverage") else {}),
            # per follows tracker: the share of b's moving seconds with a in the band, those seconds, and the longest
            # run of them out of the band
            **({"follow": {f"{t.a} follows {t.b} at {t.lo:g}-{t.hi:g} m": {
                "share": round(t.share, 3), "moved_s": round(t.moved_s, 3),
                "longest_lost_s": round(t.longest_lost_s, 3)} for t in self.ctx["follow"].values()}}
               if self.ctx.get("follow") else {}),
            # what the world did and when, for a reader of how the body answered it (rtb/core/events.py); no verdict
            # or score reads it, and a task that names no mover and sets nothing going has none
            **({"events": self.events.result()} if self.events.rows else {}),
            # continuous Signal Temporal Logic (STL) robustness summary (never alters binary pass/fail or score)
            **({"stl": stl_summary} if (stl_summary := self.stl.summary()) is not None else {}),
            # hierarchical accurate partial score breakdown (per-leaf progress, peak, AUC, optional weighted milestones)
            "partial": self.partial.summary(progress, self.motion.moved),
            # secondary controller trajectory metrics (never alters binary pass/fail or primary score)
            "metrics": self.metrics.result(selected=self.case.metrics or None, first_motion_t=self.motion.t,
                                           stl_summary=stl_summary),
            # realized orthogonal perturbations applied to this seed (when active)
            **({"perturbations": self.case.perturbations.sample(self._seed).to_dict()}
               if self.case.perturbations is not None and self.case.perturbations.active else {}),
        }
