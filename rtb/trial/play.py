"""A trial played to its record: a case and a seed, each side by a solver in its box or by the house (no box).

1. Set-up: the world, the robots and the boxes come up. An error here is `NotStarted`: no solver spent anything. It is
   a void, run again, if the fault is the machine's and may pass (`MachineUnready`); otherwise it is invalid.
2. One ready line for all: the clock starts, then every solver's command at once.
3. No solver ends another. Once the trial ends, each has `ENDED_GRACE_S` to report what it spent, and is then stopped.
4. The trial is torn down, and its record is judged (classify.py) and written.

A world that ended with no result is a void only if memory ran out or its container was removed, since a solver may have
crashed it. A match's boxes have one share and one way out, so that no side has an edge that is not its solver's. A
match is valid when both sides are."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from dataclasses import asdict
from functools import partial
from pathlib import Path

from ..box import login, scrub
from ..box import solver as box
from ..box.signals import summarize_upstream
from ..box.solver import Solver
from ..box.task import first_task
from ..core import cachefile, stopping
from ..core.case import SIDES, load_case
from ..hosts.room import MachineUnready
from ..core.ending import Stopped
from ..core.pairs import case_for, na_result
from ..core.provenance import stamp
from ..core.usage import Usage
from ..core.voids import no_verdict, voids_of
from ..hosts.teardown import owner
from ..record import RESULT
from ..record import solver as solver_folder
from ..record.inputs import write_trial as record_trial
from . import trial as T
from .classify import classify, stopped_by_owner, unsaved_notes

SOLVER_MARGIN_S = 180.0  # wall-clock allowance beyond the time limit before a solver is stopped
HOUSE = "house"  # in a record: a side the house played is `house:<level>`


def house_level(player: Solver | str) -> str | None:
    """The house's level that plays, or None for a solver."""
    from ..core.runner import HOUSE_LEVELS

    if isinstance(player, Solver):
        return None
    if player not in HOUSE_LEVELS:
        raise ValueError(f"a player is a solver or the house at one of its levels {sorted(HOUSE_LEVELS)}, not "
                         f"{player!r}")
    return player


def player_name(player: Solver | str) -> str:
    return player.name if isinstance(player, Solver) else player if player == T.TOOL else f"{HOUSE}:{player}"


def _config(player: Solver | str) -> dict:
    return asdict(player) if isinstance(player, Solver) else {"name": player_name(player)}


def _network(player: Solver | str) -> str | None:
    """The player's way out; none for the house, which has no box."""
    return player.way_out.name if isinstance(player, Solver) else None


def write_record(record: dict, out_dir: Path) -> None:
    """Write the trial's `result.json`, the only place it is written. A record brought from the machine that played it
    keeps that machine's stamp."""
    for key, value in stamp().items():
        record.setdefault(key, value)
    cachefile.rewrite(out_dir / RESULT, json.dumps(record, indent=2).encode("utf-8"))


def write_trial(out_dir: Path, case, seed: int, robots: dict[str, str], players: dict, camera: bool | None,
                run: dict | None) -> None:
    """Write the trial's `trial.json`: each solver whole as given, with its image's id, or its name where this machine
    lacks it (and then no trial starts)."""
    def image(solver: Solver) -> str:
        try:
            return box.version(solver)
        except RuntimeError:
            return box.image_of(solver)

    record_trial(out_dir, case, seed, robots, {side: player_name(p) for side, p in players.items()},
                 {side: {**asdict(p), "image": image(p)} for side, p in players.items() if isinstance(p, Solver)},
                 camera, run)


class NotStarted(RuntimeError):
    """The trial's set-up failed before any solver was launched. `void`, if the machine failed it: run again."""

    def __init__(self, why: str, void: dict | None = None):
        super().__init__(why)
        self.void = void

    @classmethod
    def of(cls, error: Exception) -> NotStarted:
        why = f"{type(error).__name__}: {error}"
        void = {"failure": error.failure, "t_s": 0.0, "why": why} if isinstance(error, MachineUnready) else None
        return cls(why, void)


@contextmanager
def _setup():
    """An error in the block is `NotStarted`."""
    try:
        yield
    except Exception as e:
        raise NotStarted.of(e) from e


def not_run(player: Solver | str, na: dict, out_dir: Path | None = None) -> dict:
    """The record of a pair that cannot attempt its case: valid, and scored nowhere."""
    record = {"config": _config(player), "player": player_name(player), "case": na["case"], "robot": na["robot"],
              "seed": na["seed"], "valid": True, "network": _network(player), "problems": [], "notes": [],
              "metrics": {}, "result": na}
    if out_dir is not None:
        write_record(record, out_dir)
    return record


def _launch(solver: Solver, task: str, container: str, lent: login.Lent, folder: Path, allowance_s: float,
            ended: threading.Event) -> tuple:
    """Run a solver's command in its box to its end, or stop it a grace after `ended` is set. What it left or the error
    that kept it from running, and its wall time. An operator's stop is raised."""
    t0 = time.perf_counter()
    try:
        ran = box.run(solver, task, container, allowance_s, ended, lent, live=folder)
        return ran, None, round(time.perf_counter() - t0, 2)
    except stopping.Stopped:
        raise
    except Exception as e:  # this side's alone
        return None, e, round(time.perf_counter() - t0, 2)


OVER_LOOK_S = 0.2


def _played(trial, launches: dict[str, Callable[[threading.Event], tuple]]) -> dict[str, tuple]:
    """Launch each side's solver in a thread of its own, and wait for them all; once the trial is over, `ended` tells
    their runners. Each has a copy of this thread's context, so an operator's stop reaches every solver."""
    ended = threading.Event()
    with ThreadPoolExecutor(max_workers=len(launches)) as pool:
        playing = {side: pool.submit(copy_context().run, launch, ended) for side, launch in launches.items()}
        while not all(future.done() for future in playing.values()):
            if not ended.is_set() and trial.over():
                ended.set()
            stopping.sleep(OVER_LOOK_S)
        return {side: future.result() for side, future in playing.items()}


def _kept(played: tuple, mine: dict, folder: Path) -> None:
    """Keep what a solver's run left in its side's record and folder. A line of transcript.times is the seconds from the
    solver's launch (`agent_started_at`, epoch) to that line of its transcript."""
    ran, error, wall_s = played
    mine["agent_wall_s"] = wall_s
    if isinstance(error, stopping.Stopped):
        mine["problems"].append(str(error))
        return
    if error is not None:
        mine["problems"].append(f"the solver's command could not be run: {error!r}")
        return
    mine["agent_started_at"] = ran.started_at
    if ran.dropped:
        mine["notes"].append(f"the solver printed {ran.dropped} characters past the most that is kept: dropped")
    (folder / "transcript.jsonl").write_text(ran.stdout, encoding="utf-8")
    (folder / "transcript.times").write_text("".join(f"{t:.3f}\n" for t in ran.times), encoding="utf-8")
    (folder / "agent_stderr.txt").write_text(ran.stderr, encoding="utf-8")
    if usage := box.final_usage(ran.stderr):
        mine["cost"] = usage.block()
    if ran.stopped == box.ALLOWANCE:
        mine["notes"].append("the solver overran its wall-clock allowance and was stopped")
    elif ran.stopped == box.ENDED:
        mine["notes"].append(f"the solver was still running {box.ENDED_GRACE_S:g} s after the trial ended, and was "
                             "stopped")
    mine["notes"].extend(ran.notes)
    mine["agent_exit"] = ran.exit_code
    if ran.stopped is not None:
        mine["agent_stopped"] = ran.stopped
    if upstream := summarize_upstream(ran.signals, ran.times, ran.seconds):
        mine["upstream"] = upstream


def _scrubbed_anyway(out_dir: Path, secrets: list[str], loans: Iterable[login.Lent]) -> None:
    """Scrub the folder of a trial that ended without a record: it is kept too, and may be sent on. A failure here is
    only printed, so the caller hears the trial's own."""
    try:
        words = scrub.words(secrets, loans)
        if words:
            scrub.folder(out_dir, words)
    except Exception as why:  # noqa: BLE001 (printed)
        print(f"the trial's folder {out_dir} could not be scrubbed of its secrets: {type(why).__name__}: {why}",
              file=sys.stderr, flush=True)


def read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else None


def judged(trial, record: dict, wait_s: float) -> dict | None:
    """The trial's result, or what there was when RTB's own judging failed: its solvers have run, and the record keeps
    what they spent."""
    try:
        return trial.result(wait_s=wait_s)
    except T.Unjudged as e:
        record["notes"].append(f"RTB's judging of the run failed: {e}")
        return e.as_result()


def keep_ending(record: dict, ended: Stopped | None) -> None:
    if ended is not None:
        record["world_ended"] = ended.block()
        record["problems"].append(f"the world ended with no result: {ended.said()}")


def _save(record: dict, out_dir: Path, words: list[str] = ()) -> dict:
    """Write the classified record, after scrubbing it and every file of the trial's folder of `words`: the secrets'
    values and the logins' strings. The notes name what was."""
    if words:
        record = scrub.record(record, words)
        rewritten, stuck = scrub.folder(out_dir, words)
        if rewritten:
            record["notes"].append(f"a secret's value or a login's string was replaced by {scrub.SECRET_MARK} in "
                                   f"{len(rewritten)} of the trial's files: {', '.join(rewritten)}")
        if stuck:
            record["notes"].append(f"a secret's value or a login's string is in {len(stuck)} of the trial's files, "
                                   f"which could not be rewritten: share none of them ({', '.join(stuck)})")
    write_record(record, out_dir)
    return record


def players_of(given, entities=SIDES) -> dict:
    """Each side's player. One given alone plays every side."""
    if isinstance(given, (Solver, str)):
        return {side: given for side in entities}
    if not isinstance(given, dict) or given.keys() != set(entities):
        raise ValueError(f"a trial takes a player for each side of {list(entities)}, a solver or the house's level, got "
                         f"{given!r}")
    return {side: given[side] for side in entities}


def solvers_of(players: dict) -> dict[str, Solver]:
    return {side: player for side, player in players.items() if isinstance(player, Solver)}


def check_players(case, players: dict) -> None:
    """Refuse players this trial cannot have, before anything is built."""
    levels = {side: house_level(player) for side, player in players.items()}
    solvers = solvers_of(players).values()
    for solver in solvers:
        solver.check()
    if len({(s.box_share, s.way_out) for s in solvers}) > 1:
        raise ValueError(f"{case.id}: its boxes are twins, and its solvers' differ in their share, their internet or their "
                         "reach: give both the same")
    if (case.is_multi_robot or case.scripted) and (
            why := T.refusal(case, {side: level or T.SOLVER for side, level in levels.items()})):
        raise ValueError(f"{case.id}: {why}")


def side_cost(record: dict, side: str) -> dict:
    """One side's cost in a match's record: its result's, or its own where there is no result."""
    result = ((record.get("result") or {}).get("sides") or {}).get(side) or {}
    return result.get("cost") or record["sides"][side].get("cost") or {}


def _attribute_scored(result: dict, containers: dict[str, str]) -> list[str]:
    """Give each fault the trial scored (a box past its disk's cap) to the side whose box it names; the notes of any
    that names none."""
    by_name = {name: result["sides"][side] for side, name in containers.items()}
    left = []
    for s in result.get("scored", []):
        if (side := by_name.get(s["name"])) is None:
            left.append(f"{s['failure']}: {s['why']}")
        else:
            side.setdefault("scored", []).append(s)
    return left


def play(case_path: str | Path, seed: int, players, out_dir: Path, *, robot: str | None = None, camera: bool | None = None,
         run: dict | None = None, limit_s: float | None = None, time_scale: float | None = None) -> dict:
    """Play one trial and return its record. `robot` is a lone case's; a match's or a roster's names its own. `players`:
    see `players_of`. `camera`: None, as the case has it; False, none drawn. `run`: the run it is one of."""
    case = load_case(case_path)
    lone = not case.is_multi_robot
    if lone != (robot is not None):
        raise ValueError(f"{case.id} has one solver: its trial names its robot" if lone else f"{case.id} names its own robots")
    case = (case_for(case, robot) if lone else case).with_limit(limit_s, time_scale=time_scale)
    case = case.timed() if lone else case
    players = players_of(players, case.solver_entities)
    check_players(case, players)
    views = {view.robot.entity: view for view in case.sides()}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_trial(out_dir, case, seed, {r.entity: r.name for r in case.robots}, players, camera, run)
    first = next(iter(solvers_of(players).values()), None)
    body = case if case.match is None else views["a"]
    if (na := na_result(body, robot or case.kit, seed, sealed=True)) is not None:
        return not_run(first or next(iter(players.values())), na, out_dir)

    limit = case.limit() if lone else case.limit_s
    sides = {side: {"player": player_name(player), "network": _network(player), "limit_s": limit, "problems": [], "notes": []}
             for side, player in players.items()}
    record = {"case": case.id, "seed": seed}
    if lone:  # its one side's record is the trial's
        record = sides["robot"] = {**record, "config": _config(players["robot"]), "robot": robot, **sides["robot"]}
    else:
        kits = [view.robot.name for view in views.values()]
        record |= {"config": _config(first) if first else {"name": HOUSE}, "match": not case.cooperative,
                   **({"robot": case.kit} if case.match is not None else {"robot": "+".join(kits), "roster": kits}),
                   "network": _network(first), "limit_s": limit, "problems": [], "notes": [], "sides": sides,
                   "players": {side: player_name(player) for side, player in players.items()}}
    try:
        with owner():  # SIGTERM stops it as Ctrl-C does, and neither cuts its end short
            return _play(case_path, case, views, seed, players, out_dir, record, sides,
                         {"robot": robot, "camera": camera, "limit_s": limit_s, "time_scale": time_scale})
    except NotStarted as e:
        for side in sides.values():
            side["cost"] = Usage.not_started().block()
        record["problems"].append(f"the solver never started: {e}")
        record |= {"valid": False, "metrics": {}, "result": {"void": e.void} if e.void is not None else None}
        write_record(record, out_dir)
        return record


def _play(case_path: str | Path, case, views: dict, seed: int, players: dict, out_dir: Path, record: dict, sides: dict,
          asked: dict) -> dict:
    """Set up, run and judge the trial. `sides` is each side's part of the `record`; a lone robot's is the record."""
    lone, solvers = sides.get("robot") is record, solvers_of(players)
    first = next(iter(solvers.values()), None)
    trial, secrets = None, [name for solver in solvers.values() for name in solver.secrets]
    try:
        with ExitStack() as stack:
            with _setup():
                for name in dict.fromkeys(spec.name for spec in case.robots):
                    T.build(robot=name)
                tasks = {}
                for side, solver in solvers.items():
                    box.command_of(solver)  # refuses an image with no command
                    if solver.unsealed:
                        record["unsealed"] = sides[side]["unsealed"] = True
                        sides[side]["notes"].append(f"unsealed --dev trial: {solver.mount} mounted read-only at /opt/solver")
                    # before the trial: on the real-time host the solver's clock starts at the world's ready line
                    tasks[side] = first_task(views[side], solver.box_share, solver.way_out, asked["camera"])
                    solver_folder(out_dir, side).mkdir(parents=True, exist_ok=True)
                    (solver_folder(out_dir, side) / "prompt.txt").write_text(tasks[side], encoding="utf-8")
                if first is not None:
                    versions = {side: box.version(solver) for side, solver in solvers.items()}
                    record |= {"solver_version": versions["robot"] if lone else versions, "share": first.box_share.block(),
                               "way_out": first.way_out.block()}
                trial = stack.enter_context(T.Trial(
                    case_path, seed, out_dir, **asked,
                    players={side: T.SOLVER if side in solvers else level for side, level in players.items()},
                    images={side: box.image_of(solver) for side, solver in solvers.items()},
                    logins={side: solver.logins for side, solver in solvers.items()},
                    mounts={side: solver.mount for side, solver in solvers.items()}, solver=box.box_key(solvers.values()),
                    **({"share": first.box_share, "way_out": first.way_out} if first is not None else {})))
                record["camera"] = bool(trial.cameras)
                for side, view in views.items():
                    sides[side] |= {"robot": view.robot.name if not lone else record["robot"],
                                    "link": asdict(link) if (link := trial.sides[side].link) else None}
                containers = {side: trial.box(side) for side in solvers}  # all up before any clock starts
                trial.start_clock()
            limit = record["limit_s"]
            played = _played(trial, {side: partial(_launch, solver, tasks[side], containers[side],
                                                   trial.sides[side].lent, solver_folder(out_dir, side),
                                                   limit + SOLVER_MARGIN_S)
                                     for side, solver in solvers.items()}) if solvers else {}
            result = judged(trial, record, wait_s=T.FIRST_WORD_S + limit + case.claim_window_s + 30)
        keep_ending(record, trial.ended)
        results = {"robot": result} if lone else (result or {}).get("sides") or {}
        if not lone and results.keys() == sides.keys():
            record["notes"] += _attribute_scored(result, containers)
        elif not lone and result and not result.get("void"):
            record["problems"].append("the world did not report the requested robots")
        for side, mine in sides.items():
            folder = solver_folder(out_dir, side)
            if side in played:
                mine["ip_fragments"] = trial.sides[side].fragments
                _kept(played[side], mine, folder)
                mine["notes"].extend(trial.sides[side].given_back)
            classify(mine, results.get(side), read(folder / "transcript.jsonl"), read(folder / "proxy.log") or "",
                     house=side not in solvers)
        if not lone:
            _judge_match(record, result)
        return _save(record, out_dir, scrub.words(secrets, trial.loans))
    except BaseException:
        _scrubbed_anyway(out_dir, secrets, trial.loans if trial is not None else ())
        raise


def _judge_match(record: dict, result: dict | None) -> None:
    """The match's verdict, from its sides', each already classified."""
    for mine in record["sides"].values():
        mine.pop("result")
    if result is None:
        record["problems"].append("no result from serve")
        result = no_verdict("the world left no result")
    else:
        record["problems"] += [f"void, {void['failure']}: {void['why']}" for void in voids_of(result)]
        record["problems"] += stopped_by_owner(result)
        record["notes"] += unsaved_notes(result)
    record["result"] = result
    record["valid"] = not record["problems"] and all(mine["valid"] for mine in record["sides"].values())
