"""One episode: the only owner of the loop (`drive`) that steps a plant, scores it, records it and paces the clock.

It has one side per solver (rtb/core/side.py), each driven by its own driver; the world, its clock, its limit and its
scripted robots are shared. The referees' state leaves only through `result()`, for the harness alone.

`save` puts `result.json` in place last and whole: it is the one sign that a run is saved. A file that can't be written
never costs the verdict: the result names it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterable

from ..hosts import machine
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
from .referee import PARTIAL_MAX, SPEED_WEIGHT, Basis
from .references import RouteReference
from .requests import Item
from .side import Judging, Side
from .usage import Usage
from .voids import match_void
from .world import WorldMap


def platform_name() -> str:
    """System, machine and C library: each rounds sin, cos and pow its own way, so an episode repeats to the bit only on
    its own."""
    return machine.host().platform_name()


class MatchEnd(StrEnum):
    DECISION = "decision"
    LIMIT = "limit"
    PARTS_OVER = "parts_over"
    OWNER = "owner"  # whoever runs it stopped it


@dataclass(frozen=True)
class Outcome:
    """How a match stands: what ended it and when, None while it is played. `winner` is a side, `team` or `draw`."""

    ended_by: MatchEnd | None = None
    t: float | None = None
    winner: str = "draw"
    decided_by: str = "no_success"

    def fields(self) -> dict:
        """As the record has it."""
        return {"outcome": self.winner, "decided_by": self.decided_by,
                "decided_t": self.t if self.ended_by is MatchEnd.DECISION else None,
                "ended_by": self.ended_by, "ended_t": self.t}


class Episode:
    def __init__(self, plant: Plant, case: Case, seed: int, *, clock: str = "fast", control_dt: float = 0.05,
                 usage: Usage = Usage(), looks_for: dict[str, float] | None = None, out_dir: Path | None = None,
                 label: str = ""):
        """`looks_for`: what the in-process agents need lines of sight to (`Agent.looks_for`). `out_dir`: the trial's
        folder, where poses and senses are written as it runs, with `label` for who drives it."""
        self.plant, self.case, self.seed, self.control_dt = plant, case, seed, control_dt
        self.world = WorldMap.load(case.world).for_seed(seed)  # with this seed's placements
        views = case.sides()
        self.limit_s = case.limit() if not case.is_multi_robot else case.limit_s
        self.poses = pose_log(plant, seed, self.limit_s, out_dir, label, clock)
        self.senses = sense_log(plant, out_dir, clock)
        self.state = None  # the truth at the last tick
        try:  # from here a failure must close the logs (`close`)
            t0 = time.perf_counter()
            first = plant.reset(case, seed)
            self.build_s = time.perf_counter() - t0
            self.match = Outcome()
            self._is_coop_team = case.cooperative
            self._team_hold_since: float | None = None
            self.t = 0.0
            self.sides = {view.robot.entity: Side(self, view, usage, first if not case.is_multi_robot else
                                                  plant.observe(view.robot.entity)) for view in views}
            self.radio = None if case.radio is None else RadioMedium(case.radio, self.sides, plant.radio_los_fn())
            if self.radio is not None:
                self.state = plant.truth()
                for side in self.sides.values():
                    side.obs = {**side.obs, "radio": []}
            from ..kits.pilot import piloted

            self.scripted: dict[str, Agent] = {}
            for view in case.scripted_views():
                entity = view.robot.entity
                self.scripted[entity] = agent = piloted(view, RouteReference(entity), plant)
                agent.reset(view, self.world, plant.observe(entity))
            reach: dict[str, float] = {}  # what the engine must trace lines of sight to
            for side in self.sides.values():
                for referee in side.referees:
                    for entity, max_m in referee.sighted.items():
                        reach[entity] = max(reach.get(entity, 0.0), max_m)
            for entity, max_m in (looks_for or {}).items():
                reach[entity] = max(reach.get(entity, 0.0), max_m)
            plant.look_for(reach)
            for side in self.sides.values():
                if side.referee.answers is not None:  # an answer may come before the first tick
                    side.referee.answers.update(plant.truth())
            self.recorder = Recorder(list(self.sides))
            self.ticked_wall_s = 0.0  # when the last tick ran
            self.pacer = Pacer(clock, min(plant.lag_line_s(r.entity) for r in case.robots))
        except BaseException:
            self.close()
            raise

    @property
    def solver(self) -> Side:
        """The one solver's side, for whatever drives an episode of one."""
        if self.case.is_multi_robot:
            raise ValueError(f"{self.case.id} has multiple sides ({', '.join(self.sides)}), and this path drives one")
        return next(iter(self.sides.values()))

    @property
    def running(self) -> bool:
        """Ticks are still to run for some side."""
        return self.match.ended_by is None and any(side.running for side in self.sides.values())

    def truth(self) -> State:
        """Privileged: for the referee and scripted references only."""
        return self.plant.truth()

    def run_scripted(self) -> None:
        """The scripted robots' turn, before a tick. Not logged, since a replay runs the scripts again."""
        if not self.scripted:
            return
        state = self.plant.truth()
        for entity, agent in self.scripted.items():
            for cmd in agent.act(self.plant.observe(entity), state):
                ack = self.plant.command(cmd, robot=entity)
                if not ack["ok"]:
                    raise RuntimeError(f"scripted robot {entity} was refused {cmd}: {ack['reason']}")

    def tick(self) -> None:
        lap, t = self.pacer.lap, self.t
        fed = [side for side in self.sides.values() if side.running]
        self.plant.step(self.control_dt)
        lap("plant.step", t)
        self.t = round(self.t + self.control_dt, 9)
        if self.radio is not None:
            self.radio.deliver(self.t)
        for side in self.sides.values():
            obs = self.plant.observe() if not self.case.is_multi_robot else self.plant.observe(side.entity)
            if self.radio is not None:
                obs = {**obs, "radio": self.radio.recv(side.entity)}
            side.obs = obs
        lap("plant.observe", t)
        self.state = state = self.plant.truth()
        lap("plant.truth", t)
        for side in fed:
            side.referee.update(state)
            side.judge_fall()  # `realism.falls_fail`
        lap("referee.update", t)
        self.recorder.sample(self.t, state)
        for side in self.sides.values():
            side.track.add(self.t, state.pos[side.entity], state.robot(side.entity, "yaw"))
        lap("recorder.sample", t)
        if self.case.is_multi_robot and self.match.ended_by is None:
            self._decide(fed)
        self.pacer.sync(self.t)
        self.ticked_wall_s = self.pacer.wall_s()

    def _decide(self, fed: list[Side]) -> None:
        """End the match if it is over. A side wins at the tick its success check first holds, unless it is disqualified
        or its claim has failed; two in one tick are a draw. A cooperative team ends when one is disqualified, or when
        the shared goal has held for `hold_s`."""
        if self._is_coop_team:
            if any(side.referee.safety.disqualified is not None for side in self.sides.values()):
                return self._end_match(Basis.FALL, MatchEnd.PARTS_OVER)
            if not (fed and all(side.referee.holding and not side.referee.claim_failed for side in fed)):
                self._team_hold_since = None
            elif self._team_hold_since is None:
                self._team_hold_since = self.t
            if self._team_hold_since is not None and self.t - self._team_hold_since >= self.case.hold_s - 1e-9:
                return self._end_match(Basis.DECISION, MatchEnd.DECISION, "team", "team_success")
        else:
            won = [side.entity for side in fed if side.referee.done
                   and side.referee.safety.disqualified is None and not side.referee.claim_failed]
            if len(won) == 1:
                return self._end_match(Basis.DECISION, MatchEnd.DECISION, won[0], "first_success")
            if won:
                return self._end_match(Basis.DECISION, MatchEnd.DECISION, "draw", "same_tick")
        if self.t >= self.limit_s - 1e-9:
            self._end_match(Basis.LIMIT, MatchEnd.LIMIT)
        elif not any(side.running for side in self.sides.values()):
            self._end_match(Basis.DECISION, MatchEnd.PARTS_OVER)

    def _end_match(self, basis: Basis, by: MatchEnd, *won: str) -> None:
        """Every side still running or in its window is judged where it stands, by `basis`."""
        self.match = Outcome(by, self.t, *won)
        for side in self.sides.values():
            if not side.judged_out:  # else its verdict stands
                side.cut(basis)

    def stop(self) -> None:
        """Whoever runs the episode stops it. A lone solver's task is judged as at its limit; a match ends undecided."""
        if not self.case.is_multi_robot:
            self.solver.stop()
        elif self.match.ended_by is None:
            self._end_match(Basis.OWNER, MatchEnd.OWNER)

    def _win_score(self) -> float | None:
        if self.match.winner == "draw":
            return None
        side = next(iter(self.sides.values())) if self._is_coop_team else self.sides[self.match.winner]
        return side.referee.completion_score(self.match.t)

    def result(self, *agents: str) -> dict:
        """The result, naming who drove each side, in the sides' order."""
        if len(agents) != len(self.sides):
            raise ValueError(f"{self.case.id} has {len(self.sides)} sides ({', '.join(self.sides)}): name an agent for "
                             f"each, got {list(agents)}")
        self.plant.settle()
        win_score = self._win_score()
        results = {}
        for (entity, side), agent in zip(self.sides.items(), agents):
            won = self.match.winner in ("team", entity)
            results[entity] = side.result(agent, win_score=win_score if won else None)
        # A scripted robot has no player, cost or score, but a broken one still voids the trial.
        scripted = {e: {"plant": report, "clock": self.pacer.report(self.t)}
                    for e in self.scripted if (report := self.plant.report(e))}
        evidence = {"scripted": scripted} if scripted else {}
        if not self.case.is_multi_robot:
            return {**next(iter(results.values())), **evidence, **match_void(scripted)}
        match_block = (
            {"kind": self.case.match.kind, "decides": self.case.match.decides}
            if self.case.match is not None
            else {"kind": "roster", "decides": "team_success" if self._is_coop_team else "first_success",
                  "entities": list(self.sides)}
        )
        coop_fields: dict = {}
        if self._is_coop_team:
            team_ok = self.match.winner == "team"
            side_vals = list(results.values())
            sf = min((float((r.get("safety") or {}).get("factor", 1.0)) for r in side_vals), default=1.0)
            progs = [float((r.get("score") or {}).get("progress", 0.0)) for r in side_vals]
            mean_prog = sum(progs) / len(progs) if progs else 0.0
            if any(s.referee.safety.disqualified is not None for s in self.sides.values()):
                team_ok = False
                sf = 0.0
            team_val = round((win_score if team_ok else PARTIAL_MAX * mean_prog) * sf, 4)
            coop_fields = {
                "success": team_ok,
                "time_to_success_s": self.match.t if team_ok else None,
                # each side's own progress is only in the mean of a team that fell short
                "score": {"value": team_val, "progress": 1.0 if team_ok else round(mean_prog, 4),
                          "safety_factor": round(sf, 4)},
            }
        out = {
            "status": "ok",
            "case": self.case.id,
            "engine": self.plant.engine,
            "robot": self.case.kit,
            "seed": self.seed,
            "match": match_block,
            "speed_weight": SPEED_WEIGHT,
            **({"winner_score": win_score and results[self.match.winner]["score"]["value"]} if not self._is_coop_team else {}),
            **coop_fields,
            "sides": results,
            **evidence,
            **self.match.fields(),
            "limit_s": self.limit_s,
            "sim_time_s": round(self.t, 3),
            "clock": self.pacer.report(self.t),
            "build_s": round(self.build_s, 3),
            "platform": platform_name(),
            **({"radio": self.radio.summary()} if self.radio is not None else {}),
            **stamp(),
            **match_void({**results, **scripted}),
        }
        return out

    def close(self) -> None:
        """Let go of the logs. One that `save` did not finish keeps its file, with no last line."""
        for log in (self.poses, self.senses):
            if log is not None:
                log.abandon()

    def _save_predicates(self, out_dir: Path) -> None:
        """The success check's margins, leaf by leaf (`world/predicates.jsonl`)."""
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

    def save(self, result: dict, out_dir: Path | None) -> None:
        """The episode's files, `result.json` last. Each is written whatever became of the one before."""
        unsaved = {}
        if out_dir is not None:
            world(out_dir).mkdir(parents=True, exist_ok=True)
            writes = {**self.recorder.evidence(out_dir),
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
    """Whoever controls one side. `closes`: it is judged by its own close, so its part is ended for it at the limit."""

    closes = False
    entity = "robot"

    def side(self, ep: Episode) -> Side:
        return ep.sides[self.entity]

    def serve(self, ep: Episode) -> None:
        """Every iteration, before the tick, ended or not: a wire's commands are read here."""

    def act(self, ep: Episode) -> Iterable[dict | Item]:
        """What it sends this tick, in order, while its part runs."""
        return ()

    def done(self, ep: Episode) -> bool:
        """After `act`: whether to close before this tick."""
        return False

    def task(self, ep: Episode) -> None:
        """The next of several tasks has just been given (`Side.leg`)."""

    def after_tick(self, ep: Episode) -> None:
        """After the tick: the wire's send, or a close."""

    def stop(self, ep: Episode) -> bool:
        """After `after_tick`: whether to end the run early."""
        return False


def drive(ep: Episode, *drivers: Driver, stop: Callable[[], bool] = lambda: False,
          between: Callable[[], None] = lambda: None, on_task: Callable[[Side], None] = lambda side: None,
          on_settling: Callable[[], None] = lambda: None) -> None:
    """The one loop that runs an episode to its end, one driver per side in the sides' order.

    The order matters: a side past its limit is ended before the owner's `stop`, and that before the next task is given;
    drivers are served through the hold window too; the scripted robots move just before the tick. `between` is called
    once for each tick, before any driver: a live world waits there for the tick's moment."""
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
                on_task(side)
        if not settling and all(side.ended for side, _ in pairs):
            settling = True
            on_settling()
        if not ep.running:
            break
        between()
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
