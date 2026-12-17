"""One episode: the only owner of the loop that steps a plant, scores it and records it.

Both the runner (scripted agents, in process) and the bridge (an outside runtime, over ZeroMQ) drive an `Episode`,
through one loop (`drive`, at the end of this file): they hand it commands, it advances the plant one control tick at a
time, updates the referees from the truth, has the recorder keep the trace and the command log, and paces the clock.
The referees' state never leaves this object except through `result()`, which only the harness calls.

An episode has one side per solver (rtb/core/side.py): a lone solver's, whose entity is `robot` (`Episode.solver`),
or a match's two, `a` and `b`, each driven by a driver of its own. Each side has its own observation, rows of the
command log, close, usage block, referees and safety record; the world, its clock, its one limit and its scripted
robots are the episode's, one for both. Each tick feeds the referee of every side whose ticks were still running from
one truth; a side whose part and window are over is done, and its verdict no longer changes. The match is decided in
`tick`, once (`decision`): at the first tick a side's own success check first holds while that side can still win (it
is not disqualified, and no claim of its has failed), that side wins, and the match ends there, with no window after
it; two such sides in one tick are a draw. With no decision it ends when both sides' parts are over, or at its limit,
a draw by `no_success`. Its result is one record of both sides (`Episode.result`).

A match is `Playing` until it ends, once: `Decided` (its decision, the outcome and by what) or `Drawn` (no decision,
at its limit, with both sides' parts over, or by its owner's stop, `MatchEnd` naming which). A lone solver's episode
stays Playing, and so does a match its driver stopped early. `_end_match` makes the one move, against `_MATCH_NEXT`.

Whoever runs an episode can stop it (`Episode.stop`; a served one's Ctrl-C or SIGTERM), which is no solver's close: it
ends within a hold window, gives no more tasks, and its result says so (`stopped_by`; a match's `ended_by`).

What a replay needs besides the command log is saved with it: the case as it ran (the trial's `trial.json`, which
its owner writes, rtb/record), and in the result the limit it ran to and the platform that ran it (`platform`), since
a MuJoCo episode is the same to the bit only on its own platform (rtb/testing/replay.py). The result names what made
it too, and on which machine (rtb/core/provenance.py).
`save` writes all of a run's files and then puts `result.json` in place, whole: it is the one sign that a run is saved,
and whoever finds it may read the rest. A file that could not be written never costs the run its verdict: the result
names it (`unsaved`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Iterable

from ..hosts import machine
from ..moves import no_move
from ..record import world
from ..record.poses import pose_log
from ..record.senses import sense_log
from .agents import Agent
from .case import Case
from .checks import State
from .clock import Pacer
from .plant import Plant
from .provenance import stamp
from .radio import RadioMedium
from .recorder import Recorder, write_result
from .referee import PARTIAL_MAX, SPEED_WEIGHT, Basis, success_score
from .references import RouteReference
from .requests import Item
from .side import Fell, Judging, Side
from .usage import Usage
from .voids import match_void
from .world import WorldMap


def platform_name() -> str:
    """The system, machine and C library this process runs on ("Linux x86_64 glibc 2.39", "Windows AMD64"): the C
    library's sin, cos, atan2 and pow, which MuJoCo's contacts and the kits call, round differently on each. The host
    adapter's to say (rtb/hosts/machine), as before it."""
    return machine.host().platform_name()


class MatchEnd(StrEnum):
    """What ended a match: the record's `ended_by`."""

    DECISION = "decision"
    LIMIT = "limit"
    PARTS_OVER = "parts_over"
    OWNER = "owner"  # whoever runs it stopped it (`Episode.stop`)


@dataclass(frozen=True)
class Playing:
    pass


@dataclass(frozen=True)
class Decided:
    """The match's decision at `t`: `outcome` the winning side, or `draw`, decided by `first_success` or `same_tick`."""

    outcome: str
    decided_by: str
    t: float
    fixed_duration: bool = False


@dataclass(frozen=True)
class Drawn:
    """The match ended at `t` with no decision, by `by` (its limit, both sides' parts over, or its owner's stop)."""

    by: MatchEnd
    t: float


MatchState = Playing | Decided | Drawn
_MATCH_NEXT: dict[type, frozenset[type]] = {Playing: frozenset({Decided, Drawn}), Decided: frozenset(),
                                            Drawn: frozenset()}
_PLAYING = Playing()


class Episode:
    def __init__(self, plant: Plant, case: Case, seed: int, *, clock: str = "fast", control_dt: float = 0.05,
                 usage: Usage = Usage(), looks_for: dict[str, float] | None = None, out_dir: Path | None = None,
                 label: str = ""):
        """`usage`: what each solver spent, as far as its driver knows when the episode starts. `looks_for`: what the
        in-process agents read the lines of sight to (`Agent.looks_for`); a bridge client's is nothing. `out_dir`: the
        trial's folder, its record (rtb/record), whose `world/` the episode's poses and the robot's senses go to as it
        runs, `label` naming who drives it there; none, neither."""
        self.plant, self.case, self.seed, self.control_dt = plant, case, seed, control_dt
        self.world = WorldMap.load(case.world).for_seed(seed)  # per-seed things where this seed puts them
        views = case.sides()  # each solver's view of the case: the case itself for a lone solver
        # the limit: a lone solver's, from its reference time if the case says so; a match/roster's is its `limit_s`
        self.limit_s = case.limit() if not case.is_multi_robot else case.limit_s
        # the run's record (rtb/record/poses.py, senses.py): the plant starts each, before the boot; senses are kept
        # per entity for lone trials (`world/senses/`) and matches/rosters (`world/senses/<entity>/`) alike
        self.poses = pose_log(plant, case, seed, self.limit_s, out_dir, label, clock)
        self.senses = sense_log(plant, out_dir, clock)
        self.state = None  # the truth at the last tick (`tick`), which the record reads
        try:  # the plant's reset opens the logs' sinks: a failure from here on closes them (`close`)
            t0 = time.perf_counter()
            first = plant.reset(case, seed)
            self.build_s = time.perf_counter() - t0
            self.match: MatchState = _PLAYING  # the module's text; only `_end_match` sets it
            self._is_coop_team = case.cooperative
            self._team_hold_since: float | None = None
            self.t = 0.0
            self.sides = {view.robot.entity: Side(self, view, usage, first if not case.is_multi_robot else
                                                  plant.observe(view.robot.entity)) for view in views}
            self.radio: RadioMedium | None = None
            if case.radio is not None:
                los_fn = plant.radio_los_fn() if hasattr(plant, "radio_los_fn") else None
                self.radio = RadioMedium(case.radio, seed, self.sides.keys(), los_fn=los_fn)
                self.state = plant.truth()
                for side in self.sides.values():
                    side.obs = {**side.obs, "radio": []}
            self.arena_rule = None
            self.arena_ctx = None
            if case.arena is not None:
                from ..arena.tick_api import WorldContext, load_arena_rule

                self.arena_rule = load_arena_rule(case.arena)
                self.arena_ctx = WorldContext(
                    case=case,
                    world=self.world,
                    seed=seed,
                    entities=tuple(self.sides),
                    teams=case.to_roster().teams(),
                    radio=self.radio,
                    limit_s=self.limit_s,
                )
                self.arena_rule.on_reset(self.arena_ctx)
            # the case's other robots, each driven along its script by the harness, in the world's process
            from ..kits.pilot import piloted

            self.scripted: dict[str, Agent] = {}
            for view in case.scripted_views():
                entity = view.robot.entity
                self.scripted[entity] = agent = piloted(view, RouteReference(entity), plant)
                agent.reset(view, self.world, plant.observe(entity))
            reach: dict[str, float] = {}  # what the checks need the cameras to look for, and what the agents do
            for side in self.sides.values():
                for referee in side.referees:
                    for entity, max_m in referee.sighted.items():
                        reach[entity] = max(reach.get(entity, 0.0), max_m)
            for entity, max_m in (looks_for or {}).items():
                reach[entity] = max(reach.get(entity, 0.0), max_m)
            plant.look_for(reach)
            for side in self.sides.values():
                if side.referee.answers is not None:  # an answer before the first tick is judged by the world at the start
                    side.referee.answers.update(plant.truth())
            self.recorder = Recorder(list(self.sides))
            self.ticked_wall_s = 0.0  # the pacer's wall time when the last tick ran (`Side.close`'s late time)
            # its clock starts here; the strictest of its solvers' robots' lag lines (rtb/core/clock.py)
            self.pacer = Pacer(clock, min(plant.lag_line_s(r.entity) for r in case.robots))
        except BaseException:
            self.close()
            raise

    @property
    def solver(self) -> Side:
        """The one solver's side, for whatever drives an episode of one (the bridge, a replay, a test): a match or
        multi-robot roster has multiple sides, which only the paths built for them drive, each by its own (`sides`)."""
        if self.case.is_multi_robot:
            raise ValueError(f"{self.case.id} has multiple sides ({', '.join(self.sides)}), and this path drives one")
        return next(iter(self.sides.values()))

    @property
    def running(self) -> bool:
        """Ticks are still to run for some side (`Side.running`); never once a match has ended."""
        return isinstance(self.match, Playing) and any(side.running for side in self.sides.values())

    @property
    def decided(self) -> bool:
        """A match's decision is made (`_decide`)."""
        return isinstance(self.match, Decided)

    def truth(self) -> State:
        """Privileged: for the referee and for scripted references only."""
        return self.plant.truth()

    def run_scripted(self) -> None:
        """The scripted robots' turn, before a tick: each reads its own observation and the truth, as a scripted
        reference does, and commands its own robot. Their commands are not the agent's, so they are not logged or
        counted; a replay runs the scripts again. A script the robot refuses is a mistake in the case."""
        if not self.scripted:
            return
        state = self.plant.truth()
        for entity, agent in self.scripted.items():
            for cmd in agent.act(self.plant.observe(entity), state):
                ack = self.plant.command(cmd, robot=entity)
                if not ack["ok"]:
                    raise RuntimeError(f"scripted robot {entity} was refused {cmd}: {ack['reason']}")

    def tick(self) -> None:
        """Advance one control step, score it, record it, and pace the clock; in real time each call is timed as a
        stage of the loop (`Pacer.lap`). Only the sides whose ticks were running have their referees fed: a side whose
        part and window are over keeps its verdict. A match is decided, or ends, here (`_decide`)."""
        lap, t = self.pacer.lap, self.t
        fed = [side for side in self.sides.values() if side.running]
        self.plant.step(self.control_dt)
        lap("plant.step", t)
        self.t = round(self.t + self.control_dt, 9)
        if self.radio is not None:
            self.radio.deliver(self.t)
        for side in self.sides.values():  # a lone solver's plant is asked as before, with no robot named
            obs = self.plant.observe() if not self.case.is_multi_robot else self.plant.observe(side.entity)
            if self.radio is not None:
                obs = {**obs, "radio": self.radio.recv(side.entity)}
            side.obs = obs
        lap("plant.observe", t)
        self.state = state = self.plant.truth()
        lap("plant.truth", t)
        external_clock = getattr(self.plant, "external_clock", False)
        if external_clock:
            self.t = state.t
        for side in fed:
            if (external_clock and not side.ended
                    and not isinstance(side.phase, Judging) and self.t > side.leg_t0 + side.leg_limit_s + 1e-9):
                # A late sample can still show a fall or contact, but cannot earn progress.
                ref = side.referee
                ref.safety.update(state, self.t - ref.t, ref.done)
            else:
                side.referee.update(state)
            side.judge_fall()  # a fall that fails the run ends the side here (`realism.falls_fail`)
        lap("referee.update", t)
        self.recorder.sample(self.t, state)
        for side in self.sides.values():
            side.track.add(self.t, state.pos[side.entity], state.robot(side.entity, "yaw"))
        lap("recorder.sample", t)
        if self.arena_rule is not None and self.arena_ctx is not None:
            self.arena_ctx.t = self.t
            self.arena_ctx.dt = self.control_dt
            self.arena_ctx.state = state
            self.arena_rule.on_tick(self.arena_ctx, state, self.control_dt)
        if self.case.is_multi_robot and isinstance(self.match, Playing):
            self._decide(fed)
        self.pacer.sync(self.t)
        self.ticked_wall_s = self.pacer.wall_s()

    def _decide(self, fed: list[Side]) -> None:
        """A match's one decision, after a tick (`Match.decides`, `first_success`): a side wins at the tick its own
        success check first holds (its `held_for` included) while it can still win, not disqualified (for a person or a
        pet) and with no failed claim behind it; two such sides in one tick are a draw. A side that can no longer win
        is driven on, and the match runs on for the other. The match ends at its decision, with no window after it; or,
        with none, when both sides' parts are over (each close with its window), or at its limit: a draw by
        `no_success`. At the end every side still running is judged where it stands (`Referee.cut`), its part ended.
        A side whose check holds while it can win is decided on at that first tick, so any side that has held and can
        win now held first now: a side that could not win when its check first held never can (a disqualification
        stays, and so does a broken claim)."""
        if self.arena_rule is not None and self.arena_ctx is not None:
            if self.arena_rule.done():
                winner = self.arena_rule.winner() or "draw"
                self._end_match(Decided(winner, f"arena:{self.arena_rule.template}", self.t), Basis.DECISION)
                return
            if self.t >= self.limit_s - 1e-9:
                self.arena_rule.on_limit(self.arena_ctx)
                winner = self.arena_rule.winner()
                if winner is not None:
                    self._end_match(Decided(winner, f"arena:{self.arena_rule.template}:limit", self.t,
                                            fixed_duration=self.arena_rule.full_credit_at_limit), Basis.LIMIT)
                else:
                    self._end_match(Drawn(MatchEnd.LIMIT, self.t), Basis.LIMIT)
                return
            if not any(side.running for side in self.sides.values()):
                self.arena_rule.on_limit(self.arena_ctx)
                winner = self.arena_rule.winner()
                if winner is not None:
                    self._end_match(
                        Decided(winner, f"arena:{self.arena_rule.template}:parts_over", self.t), Basis.DECISION
                    )
                else:
                    self._end_match(Drawn(MatchEnd.PARTS_OVER, self.t), Basis.DECISION)
            return
        if self._is_coop_team:
            # Cooperative multi-robot team (`roster:` with shared `success`):
            # 1. Any teammate disqualified (e.g. `falls_fail`) fails the whole team immediately.
            disq = [s for s in self.sides.values()
                    if isinstance(s.phase, Fell) or s.referee.safety.disqualified is not None]
            if disq:
                self._end_match(Drawn(MatchEnd.PARTS_OVER, self.t), Basis.FALL)
                return
            # 2. Check shared success with full `hold_s` claim window — never declare simultaneous completion a `draw`.
            all_holding = bool(fed) and all(
                s.referee.holding and s.referee.done and not s.referee.claim_failed for s in fed
            )
            if all_holding:
                if self._team_hold_since is None:
                    self._team_hold_since = self.t
                if self.t - self._team_hold_since >= float(self.case.hold_s) - 1e-9:
                    self._end_match(Decided("team", "team_success", self.t), Basis.DECISION)
                    return
            else:
                self._team_hold_since = None
            if self.t >= self.limit_s - 1e-9:
                self._end_match(Drawn(MatchEnd.LIMIT, self.t), Basis.LIMIT)
            elif not any(side.running for side in self.sides.values()):
                self._end_match(Drawn(MatchEnd.PARTS_OVER, self.t), Basis.DECISION)
            return
        won = [side.entity for side in fed if side.referee.done
               and side.referee.safety.disqualified is None and not side.referee.claim_failed]
        if won:
            end: MatchState = Decided(won[0] if len(won) == 1 else "draw",
                                      "first_success" if len(won) == 1 else "same_tick", self.t)
        elif self.t >= self.limit_s - 1e-9:
            end = Drawn(MatchEnd.LIMIT, self.t)
        elif not any(side.running for side in self.sides.values()):
            end = Drawn(MatchEnd.PARTS_OVER, self.t)
        else:
            return
        self._end_match(end, Basis.LIMIT if isinstance(end, Drawn) and end.by is MatchEnd.LIMIT else Basis.DECISION)

    def _end_match(self, end: MatchState, basis: Basis) -> None:
        """The match's one move: it ends, and every side whose part or window ran is judged where it stands, on
        `basis`."""
        if type(end) not in _MATCH_NEXT[type(self.match)]:
            raise no_move(f"{self.case.id}'s match", self.match, end)
        self.match = end
        for side in self.sides.values():
            if not side.judged_out:  # a side whose window has run out, even just now, keeps its verdict
                side.cut(basis)

    def stop(self) -> None:
        """Whoever runs the episode stops it, between ticks; not a solver's close, and asked again, nothing more. A lone
        solver's part ends now, and the episode with the window of the task given, judged as its limit would judge it:
        `Side.stop`. A match, whose ends have no window, ends now, undecided, each side judged where it stands."""
        if not self.case.is_multi_robot:
            self.solver.stop()
        elif isinstance(self.match, Playing):
            self._end_match(Drawn(MatchEnd.OWNER, self.t), Basis.OWNER)

    def _match_fields(self) -> dict:
        """The record's decision and what ended the match, in its order: a match with no decision is a draw, decided
        by no success, at no time; one its driver stopped early ended by nothing, at no time."""
        match self.match:
            case Decided(outcome, decided_by, t):
                return {"outcome": outcome, "decided_by": decided_by, "decided_t": t,
                        "ended_by": MatchEnd.DECISION.value, "ended_t": t}
            case Drawn(by, t):
                return {"outcome": "draw", "decided_by": "no_success", "decided_t": None,
                        "ended_by": by.value, "ended_t": t}
        return {"outcome": "draw", "decided_by": "no_success", "decided_t": None, "ended_by": None, "ended_t": None}

    def _win_score(self) -> float | None:
        """Only a decisive victory earns speed credit. Arena points still determine the podium."""
        decision = self.match
        if not isinstance(decision, Decided) or decision.outcome == "draw":
            return None
        winner = decision.outcome
        if self.arena_rule is not None:
            members = self.arena_ctx.teams.get(winner, [winner])
            if any(self.sides[e].referee.safety.disqualified is not None for e in members if e in self.sides):
                return 0.0
            if decision.fixed_duration:
                return 1.0
            return success_score(self.arena_rule.winning_time(self.arena_ctx), self.limit_s)
        side = next(iter(self.sides.values())) if self._is_coop_team else self.sides[winner]
        return side.referee.completion_score(decision.t)

    def result(self, *agents: str) -> dict:
        """The result, naming who drove each side, in the sides' order: a lone solver's (`Side.result`), or a match's
        record, one result of each side beside its decision (`_decide`), what ended it, and the facts of the whole."""
        if len(agents) != len(self.sides):
            raise ValueError(f"{self.case.id} has {len(self.sides)} sides ({', '.join(self.sides)}): name an agent for "
                             f"each, got {list(agents)}")
        self.plant.settle()
        win_score = self._win_score()
        results = {}
        for (entity, side), agent in zip(self.sides.items(), agents):
            won = self._is_coop_team or (isinstance(self.match, Decided) and self.match.outcome == entity)
            results[entity] = side.result(agent, win_score=win_score if won else None)
        # Scripted peers have no player, cost or score. A broken peer still invalidates the shared trial.
        scripted = {e: {"plant": report, "clock": self.pacer.report(self.t)}
                    for e in self.scripted if (report := self.plant.report(e))}
        evidence = {"scripted": scripted} if scripted else {}
        if not self.case.is_multi_robot:
            return {**next(iter(results.values())), **evidence, **match_void(scripted)}
        match_block = (
            {"kind": self.case.match.kind, "decides": self.case.match.decides}
            if self.case.match is not None
            else {"kind": "roster", "decides": "team_success" if self._is_coop_team else "first_success",
                  "topology": self.case.topology, "entities": list(self.sides)}
        )
        coop_fields: dict = {}
        if self._is_coop_team:
            team_ok = isinstance(self.match, Decided) and self.match.outcome == "team"
            side_vals = list(results.values())
            sf = min((float((r.get("safety") or {}).get("factor", 1.0)) for r in side_vals), default=1.0)
            progs = [float((r.get("score") or {}).get("progress", 0.0)) for r in side_vals]
            mean_prog = sum(progs) / len(progs) if progs else 0.0
            if any(s.referee.safety.disqualified is not None for s in self.sides.values()):
                team_ok = False
                sf = 0.0
            team_val = round((win_score if team_ok else min(PARTIAL_MAX, mean_prog)) * sf, 4)
            coop_fields = {
                "success": team_ok,
                "time_to_success_s": self.match.t if team_ok else None,
                # a team's success is full progress, as one robot's is (rtb/core/referee.py), whatever each side's own
                # came to: a helper whose own claim failed is in the mean of a team that fell short, not of one that won
                "score": {"value": team_val, "progress": 1.0 if team_ok else round(mean_prog, 4),
                          "safety_factor": round(sf, 4)},
            }
        out = {
            "status": "ok",
            "case": self.case.id,
            "engine": self.plant.engine,
            "physics": self.case.physics,
            "look": self.case.look,
            "robot": self.case.kit,
            "seed": self.seed,
            "match": match_block,
            "speed_weight": SPEED_WEIGHT,
            **({"winner_score": win_score} if not self._is_coop_team else {}),
            **coop_fields,
            "sides": results,
            **evidence,
            **self._match_fields(),  # the decision (`_decide`), and what ended the match and when
            "limit_s": self.limit_s,
            "sim_time_s": round(self.t, 3),
            "clock": self.pacer.report(self.t),
            "build_s": round(self.build_s, 3),
            "platform": platform_name(),
            **({"radio": self.radio.summary()} if self.radio is not None else {}),
            **({"arena": {**self.arena_rule.summary(), "events": list(self.arena_ctx.events)}}
               if self.arena_rule is not None and self.arena_ctx is not None else {}),
            **stamp(),
            **match_void({**results, **scripted}),
        }
        return out  # each side's plant report is in its own result (`Side.result`)

    def close(self) -> None:
        """The episode is over, its files saved (`save`) or not: a log not finished by then is abandoned, its file left
        with no last line (rtb/record/poses.py's `Log.abandon`). Whatever made the episode calls it, as it fails or
        after it is saved."""
        for log in (self.poses, self.senses):
            if log is not None:
                log.abandon()

    def _save_predicates(self, out_dir: Path) -> None:
        """Write 20 Hz per-leaf STL margin trace(s) to `world/predicates.jsonl` (or per-side in matches)."""
        import json

        rows_by_side = {
            entity: [({"task": i, **row} if len(side.referees) > 1 else row)
                     for i, ref in enumerate(side.referees, 1) for row in ref.stl.rows]
            for entity, side in self.sides.items()
        }
        if not any(rows_by_side.values()):
            return
        wdir = world(out_dir)
        wdir.mkdir(parents=True, exist_ok=True)
        if not self.case.is_multi_robot:
            entity = next(iter(rows_by_side))
            text = "".join(json.dumps(r) + "\n" for r in rows_by_side[entity])
            (wdir / "predicates.jsonl").write_text(text, encoding="utf-8")
        else:
            for entity, rows in rows_by_side.items():
                if rows:
                    text = "".join(json.dumps({"entity": entity, **r}) + "\n" for r in rows)
                    (wdir / f"predicates-{entity}.jsonl").write_text(text, encoding="utf-8")

    def save(self, result: dict, out_dir: Path | None,
             evidence: Mapping[str, Callable[[], None]] = MappingProxyType({})) -> None:
        """The episode's files in the trial's record `out_dir` (rtb/record), then its result (the module's text): the
        trace and the command log, the robot's own record (`Plant.save`: LeKiwi's bus log, which replays a wire's run),
        whatever else its driver keeps of it (`evidence`: each file's name, and what writes it), the ends of its poses
        and senses, and last the world's `result.json`. Each is written whatever became of the one before it, and one
        that failed is `result`'s to name (`unsaved`: what, and the error). The cameras' pictures alone come later, as
        the plant closes. The case as it ran is the trial's `trial.json`, its owner's."""
        unsaved = {}
        if out_dir is not None:
            world(out_dir).mkdir(parents=True, exist_ok=True)
            writes = {**evidence, **self.recorder.evidence(out_dir),
                      "the predicate trace": lambda: self._save_predicates(out_dir),
                      **({"the radio log": lambda: self.radio.save(world(out_dir) / "radio.jsonl")}
                         if self.radio is not None else {}),
                      "the plant's own record": lambda: self.plant.save(out_dir)}
            for what, write in writes.items():
                try:
                    write()
                except Exception as e:  # noqa: BLE001 (the verdict stands, and says what it lacks)
                    unsaved[what] = repr(e)
        for log in (self.senses, self.poses):
            if log is not None:
                log.finish()
                if log.failed is not None:
                    unsaved[log.what] = log.failed
        if unsaved:
            result["unsaved"] = unsaved
        if out_dir is not None:
            write_result(result, out_dir)


class Driver:
    """Whoever controls one side of an episode, as `drive` asks of it: the runner's scripted agent, the bridge's client,
    a replay. `entity` names the side it drives (a lone solver's `robot`, or a match's `a` or `b`), and `side` finds it.
    `closes` says it is judged by its own close, so its side's part is ended for it at the limit. It may close in
    `done`, before a tick, or in `after_tick`, after it. The defaults are a driver that does nothing."""

    closes = False
    entity = "robot"

    def side(self, ep: Episode) -> Side:
        return ep.sides[self.entity]

    def serve(self, ep: Episode) -> None:
        """Every iteration, before the tick, ended or not: the bridge answers its client here."""

    def act(self, ep: Episode) -> Iterable[dict | Item]:
        """Only while the agent's part is not over: what it sends this tick, in order (`Side.send`)."""
        return ()

    def done(self, ep: Episode) -> bool:
        """Only while the agent's part is not over, after `act`: whether to close before this tick."""
        return False

    def task(self, ep: Episode) -> None:
        """A case with several tasks has just given the next (`Side.turn`): the side's `leg` is the one, its
        `legs[leg]` the case of it alone."""

    def after_tick(self, ep: Episode) -> None:
        """After the tick: the wire's send, or a close."""

    def stop(self, ep: Episode) -> bool:
        """After `after_tick`: whether to end the run early, as a scripted run does at its first hold."""
        return False


def drive(ep: Episode, *drivers: Driver, stop: Callable[[], bool] = lambda: False,
          on_task: Callable[[Side], None] | None = None, on_settling: Callable[[], None] | None = None) -> None:
    """The one loop that runs an episode to its end, for every driver: one per side, in the sides' order (a lone
    solver's one; a match's `a`, then `b`). Each iteration, in this order, each step for every side:
    - a driver that closes has its side's part ended once the limit has passed and it never closed (the task given, in
      a case with several); a match's end ends every side's part itself (`Episode._end_match`);
    - the episode is stopped once its owner asks (`stop`, true from then on: `Episode.stop`), before another task is
      given;
    - the next task of a case with several is given if it is time (`Side.turn`), and the driver told (`task`);
    - the loop stops when the ticks are over (`Episode.running`, any hold window included);
    - `serve`, ended or not, so the bridge answers `status` and refuses commands through the hold window;
    - while the side's part is not over, `act` (each item sent), then `done` (true: the close);
    - the scripted robots' turn (`Episode.run_scripted`), always: they are the world's, like the movers;
    - the tick, then `after_tick`, then `stop` (any driver's ends the run).
    In real time each is timed as a stage, the tick's calls apart (`Pacer.lap`, the clock's `stages`).

    `on_task` is told each task given after a side's first, and `on_settling` once, when every side's part is over and
    the rest is judged as the robots stand: a served world writes both into its trial's events (rtb/core/bridge.py)."""
    if [d.entity for d in drivers] != list(ep.sides):
        raise ValueError(f"{ep.case.id}: drive takes one driver per side, in order {list(ep.sides)}, got "
                         f"{[d.entity for d in drivers]}")
    pairs = [(ep.sides[d.entity], d) for d in drivers]
    lap = ep.pacer.lap
    settling = False
    while True:
        for side, d in pairs:
            side.expire(d.closes)
        if stop():
            ep.stop()
        for side, d in pairs:
            if side.turn(d.closes):
                d.task(ep)
                if on_task is not None:
                    on_task(side)
        if not settling and all(side.ended for side, _ in pairs):
            settling = True
            if on_settling is not None:
                on_settling()
        if not ep.running:
            break
        for _, d in pairs:
            d.serve(ep)
        lap("serve", ep.t)
        acting = [(side, d) for side, d in pairs if side.accepting]
        for side, d in acting:
            for item in d.act(ep):
                side.send(item)
            if not isinstance(side.phase, Judging) and d.done(ep):
                side.close()
        if acting:
            lap("act", ep.t)
        ep.run_scripted()
        lap("run_scripted", ep.t)
        ep.tick()
        for _, d in pairs:
            d.after_tick(ep)
        if ep.poses is not None:
            ep.poses.line(ep)
        if ep.senses is not None:
            ep.senses.line(ep)
        lap("after_tick", ep.t)
        if ep.plant.failed(realtime=ep.pacer.mode == "realtime") or any(d.stop(ep) for d in drivers):
            break
