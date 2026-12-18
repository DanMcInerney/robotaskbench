"""A trial played to its record: a case and a seed, each side by a solver in its box or by the house.

`play` is a lone robot's trial, and `play_match` a match or roster, each side a solver or the house (a player: a `Solver`, or
the house's level, rtb/core/runner.py's `HOUSE_LEVELS`). The house plays with no box: the world drives its robot
itself, and its record has no solver's transcript, task channel or way out. Both go the same way:

1. The trial as run is written (`trial.json`), the solvers' images and the tree's own are looked for
   (rtb/install/images.py), each solver's first task is written (rtb/box/task.py: `prompt.txt` in its side's
   `solver/`, a match's in `a/` and `b/`), and the trial is started
   (rtb/trial/trial.py): the world, the robots, a box for each solver on its robot's network, with its way out and
   the logins its solver names (rtb/box/login.py), lent before any clock starts.
2. **One ready line:** every box is up, the trial starts the world's clock for all (`start_clock`; on the real-time
   host the world's ready line starts it), and each solver's command is launched in its box, the task on its stdin
   (rtb/box/solver.py), a match's two at once, each in a thread of its own.
3. **Neither ends the other.** Each solver runs to its own exit or its wall-clock allowance, whatever the other does:
   one that exits early, fails or overruns ends its own side's part alone, and the world goes on until the trial ends
   (the last close and its window, a match's decision, or the limit). **The trial's end ends them all:** each solver
   still running then has rtb/box/solver.py's `ENDED_GRACE_S` to report what it spent and exit, and is then stopped
   (`_played`), so a trial that is over keeps nothing of the machine's waiting on a solver.
4. The result is waited for, the trial is left, and the record is classified (rtb/trial/classify.py) and written
   (`result.json`).

A pair that cannot attempt its case (`pairs.na_result`) starts nothing: its record holds the N/A result alone.

**Whether a solver started** is said here, since this is where its command is launched. An error in the trial's
setup, before the launch (`_setup`: the images, the networks, the world, the boxes), is `NotStarted`, and the record is
then invalid with its cost known to be zero (`Usage.not_started`). One that is the machine's and may pass
(rtb/core/ending.py's `MachineUnready`, by its type) makes the record a void, named by its `failure`, and a run
runs the trial again (rtb/bench/queue.py): a robot that didn't boot (`boot_failed`), no room in time (`no_room`), no
answer from Docker, `nvidia-smi` or the keeper (`no_answer`), a GPU that is gone (`gpu_lost`), no network for it
(`network_unavailable`), a world killed for memory before it was ready (`memory_killed`), and one whose container was
removed under it then (`world_gone`). What would only fail
again (a missing image, a case that isn't one, a trial this machine could never hold, a world that crashed as it
started) is invalid, and no void. An error from the launch on leaves this module: its solver may have spent. RTB's
own judging failing after the solvers ran is no such error (`judged`): the record is kept, void and so run again
(`unjudged`), or scored where a solver's own failure was found first.

A world that ends with no result says why in the trial's folder (rtb/core/ending.py): the record keeps it
(`world_ended`, a crash's traceback with it) beside the problem it is. It voids nothing by itself, since a solver may
have crashed it, but where Docker says the kernel killed it for memory (`memory_killed`) or has its container no
more (`world_gone`): no solver does either.

**A match's record** has the match's fields, the world's record (`result`: each side's result, the outcome, what
decided it), and `sides.a` and `sides.b`, each with its `player` (the solver's name, or `house:<level>`) and, for a
solver's, classified as a lone trial's is: its exit, its wall time, its problems and notes, what of it names RTB, its
validity, and a fault the trial scored against its box (its disk's cap: `scored`, in its side's result too). Each
side's cost is in its side's result (`side_cost`): what its solver reported, and nothing for the house. The match is
valid when every solver's side is and the trial found it not void.

**Twin boxes.** A match's boxes have one share and one way out (rtb/box/share.py, network.py): where two solvers'
differ the match is refused by name, since a side with more would have an edge that is not its solver's. Each has its
own image, command, variables and secrets.

The trial's folder is its record (rtb/record): trial.json and result.json from here, events.jsonl (its life,
rtb/trial/life.py), what the world wrote in `world/`, the robot's pictures in `eyes/` and its programs' logs in
`robot/`, and each solver's `solver/` (a match's in its side's folder): prompt.txt (the first task as given),
transcript.jsonl and transcript.times (what the solver printed, and when each of its lines came; both written as they
come too, to follow the solver at work), agent_stderr.txt (streamed live and kept even when the solver is stopped),
work/ (its `/work`) and proxy.log (what it asked the internet for).
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import asdict
from functools import partial
from pathlib import Path

from ..box import login, scrub
from ..box import solver as box
from ..box.solver import Solver, live_transcript
from ..box.task import first_task
from ..core import cachefile, stopping
from ..core.case import SIDES, load_case
from ..core.ending import MachineUnready, Stopped
from ..core.pairs import case_for, na_result
from ..core.provenance import stamp
from ..core.usage import Usage
from ..core.voids import void_of, voids_of
from ..hosts.teardown import owner
from ..record import RESULT, world
from ..record import solver as solver_folder
from ..record import write_trial as record_trial
from . import trial as T
from .classify import classify, stopped_by_owner, unsaved_notes

SOLVER_MARGIN_S = 180.0  # wall-clock allowance beyond the time limit before a solver is stopped
HOUSE = "house"  # in a record: a side the house played is `house:<level>`


def play(case_path: str | Path, robot: str, seed: int, player: Solver | str, out_dir: Path, *,
         camera: bool | None = None, run: dict | None = None,
         limit_s: float | None = None, time_scale: float | None = None) -> dict:
    """One trial of the case `case_path` names, a file's path or a chain's text (rtb/core/case_arg.py), on `robot`,
    played by `player`: a solver in its box, or the house at its level. `camera`: None, the robot's camera as its case
    gives it; False, none drawn. `run`: the run it is one of, as its `trial.json` names it. Its record."""
    level = house_level(player)
    if level is None:
        player.check()
    case = load_case(case_path)
    if case.is_multi_robot:
        raise ValueError(f"{case.id} has named players: `play_match` plays it")
    case = case_for(case, robot).with_limit(limit_s, time_scale=time_scale).timed()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_trial(out_dir, case, seed, {r.entity: r.name for r in case.robots}, {"robot": player}, camera, run)
    if (na := na_result(case, robot, seed, sealed=True)) is not None:
        return not_run(player, na, out_dir)
    try:
        with owner():  # SIGTERM stops it as Ctrl-C does, and neither cuts its end short (rtb/hosts/teardown.py)
            if level is not None:
                return _play_house(case_path, case, robot, seed, level, out_dir, camera, limit_s, time_scale)
            return _play(case_path, case, robot, seed, player, out_dir, camera, limit_s, time_scale)
    except NotStarted as e:
        return _not_started(player, case, robot, seed, out_dir, e)


def house_level(player: Solver | str) -> str | None:
    """The house's level that plays (`HOUSE_LEVELS`), or None for a solver; any other text is refused by name."""
    from ..core.runner import HOUSE_LEVELS

    if isinstance(player, Solver):
        return None
    if player not in HOUSE_LEVELS:
        raise ValueError(f"a player is a solver or the house at one of its levels {sorted(HOUSE_LEVELS)}, not "
                         f"{player!r}")
    return player


def player_name(player: Solver | str) -> str:
    """How a record names its player: the solver's name, `house:<level>`, or a test bed's `tool`."""
    return player.name if isinstance(player, Solver) else player if player == T.TOOL else f"{HOUSE}:{player}"


def _config(player: Solver | str) -> dict:
    """The record's `config`: the solver's, whole, or the house's name."""
    return asdict(player) if isinstance(player, Solver) else {"name": player_name(player)}


def _network(player: Solver | str) -> str | None:
    """The player's way out by its name: none for the house, which has no box."""
    return player.way_out.name if isinstance(player, Solver) else None


def write_record(record: dict, out_dir: Path) -> None:
    """The trial's `result.json` (rtb/record), the only place it's written: its result and what made it
    (rtb/core/provenance.py), the stamp of the process that made the record: a record written again (a run's own,
    brought from the machine that played it, rtb/bench/run.py) keeps its own."""
    for key, value in stamp().items():
        record.setdefault(key, value)
    cachefile.rewrite(out_dir / RESULT, json.dumps(record, indent=2).encode("utf-8"))  # whole, whoever reads it


def write_trial(out_dir: Path, case, seed: int, robots: dict[str, str], players: dict, camera: bool | None,
                run: dict | None) -> None:
    """The trial's `trial.json` (rtb/record's `write_trial`), its players a solver, the house at a level or a test
    bed's tool: each solver whole as it was given, with its image's id where this machine has the image (its name alone
    where not, and then no trial starts)."""
    def image(solver: Solver) -> str:
        try:
            return box.version(solver)
        except RuntimeError:
            return box.image_of(solver)

    record_trial(out_dir, case, seed, robots, {side: player_name(p) for side, p in players.items()},
                 {side: {**asdict(p), "image": image(p)} for side, p in players.items() if isinstance(p, Solver)},
                 camera, run)


class NotStarted(RuntimeError):
    """The trial's setup failed before any solver was launched: none spent anything. `void` is the void its record
    carries, for a start the machine failed (the module's text), and None for any other, not run again."""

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
    """A trial's setup, everything before its solvers' launch: an error in it is NotStarted, and a `MachineUnready`
    one a void."""
    try:
        yield
    except Exception as e:
        raise NotStarted.of(e) from e


def _not_started(player: Solver | str, case, robot: str, seed: int, out_dir: Path, error: NotStarted) -> dict:
    """The record of a trial whose solver never started: invalid, with a cost known to be zero; for a start the machine
    failed, a void (`NotStarted.void`), which the run runs again (rtb/bench/queue.py)."""
    void = error.void
    record = {"config": _config(player), "player": player_name(player), "case": case.id, "robot": robot,
              "seed": seed, "network": _network(player), "limit_s": case.limit(), "valid": False,
              "problems": [f"the solver never started: {error}"], "notes": [], "metrics": {},
              "result": {"void": void} if void is not None else None, "cost": Usage.not_started().block()}
    write_record(record, out_dir)
    return record


def not_run(player: Solver | str, na: dict, out_dir: Path | None = None) -> dict:
    """The record of a pair that is N/A (`pairs.na_result`): valid, since nothing went wrong, and scored nowhere."""
    record = {"config": _config(player), "player": player_name(player), "case": na["case"], "robot": na["robot"],
              "seed": na["seed"], "valid": True, "network": _network(player), "problems": [], "notes": [],
              "metrics": {}, "result": na}
    if out_dir is not None:
        write_record(record, out_dir)
    return record


def _launch(solver: Solver, task: str, container: str, lent: login.Lent, folder: Path, allowance_s: float,
            ended: threading.Event) -> tuple:
    """A solver's command, run in its box with the logins its trial lent it, to its end, or stopped
    `box.ENDED_GRACE_S` after `ended` is set: what it left (`Ran`) or the error that kept it from running, and its wall
    time. An operator's stop is the trial's, and raised."""
    t0 = time.perf_counter()
    try:
        with live_transcript(folder):
            ran = box.run(solver, task, container, allowance_s, ended, lent)
        return ran, None, round(time.perf_counter() - t0, 2)
    except stopping.Stopped:
        raise
    except Exception as e:  # this side's alone
        return None, e, round(time.perf_counter() - t0, 2)


OVER_LOOK_S = 0.2  # how often `_played` looks whether the trial is over


_ON_VOID: ContextVar[Callable[[dict], None] | None] = ContextVar("rtb_on_void", default=None)


@contextmanager
def observing_voids(callback: Callable[[dict], None] | None):
    """Report the world's own verdict before solver grace, cleanup and artifact transfer."""
    token = _ON_VOID.set(callback)
    try:
        yield
    finally:
        _ON_VOID.reset(token)


def world_ended(result: Path | dict | None) -> None:
    """Observe the atomic world result during solver grace, or the verdict if the solver exited first."""
    if (notify := _ON_VOID.get()) is None:
        return
    if isinstance(result, Path):
        if not result.exists():
            return
        result = json.loads(result.read_bytes())
    if found := void_of(result):
        notify(found)


def _played(trial, launches: dict[str, Callable[[threading.Event], tuple]]) -> dict[str, tuple]:
    """Each side's solver launched at once, each in a thread of its own, and waited for (`_launch`, given the event
    its runner watches): once the trial is over (`Trial.over`: the world's result is written, or the world has
    stopped), each still running has `box.ENDED_GRACE_S` to exit before it is stopped. Each runs in a copy of this
    thread's context, so an operator's stop of the trial reaches every solver. What each left, by side."""
    ended = threading.Event()
    with ThreadPoolExecutor(max_workers=len(launches)) as pool:
        playing = {side: pool.submit(copy_context().run, launch, ended) for side, launch in launches.items()}
        while not all(future.done() for future in playing.values()):
            if not ended.is_set() and trial.over():
                ended.set()
                if _ON_VOID.get() is not None:
                    world_ended(world(trial.out_dir) / RESULT)
            stopping.sleep(OVER_LOOK_S)
        return {side: future.result() for side, future in playing.items()}


def _kept(played: tuple, mine: dict, folder: Path) -> None:
    """What a solver's run left, in its side's record and folder: its transcript as it came (transcript.jsonl), when
    each line came (transcript.times: a line each, seconds of wall time from the solver's launch, which the record's
    `agent_started_at` gives in seconds since the epoch) and its stderr (agent_stderr.txt, streamed live and kept even
    when the solver was stopped); its exit and its wall time."""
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
    if ran.stderr is not None:
        (folder / "agent_stderr.txt").write_text(ran.stderr, encoding="utf-8")
        if usage := box.final_usage(ran.stderr):
            mine["cost"] = usage.block()
    if ran.stopped == box.ALLOWANCE:
        mine["notes"].append("the solver overran its wall-clock allowance and was stopped")
    elif ran.stopped == box.ENDED:
        mine["notes"].append(f"the solver was still running {box.ENDED_GRACE_S:g} s after the trial ended, and was "
                             "stopped")
    mine["notes"].extend(ran.notes)  # what its logins did (rtb/box/login.py)
    mine["agent_exit"] = ran.exit_code
    if ran.stopped is not None:
        mine["agent_stopped"] = ran.stopped
    from ..box import signals as sigs

    if (upstream := sigs.summarize_upstream(
        ran.signals, transcript=ran.stdout, stderr=ran.stderr, exit_code=ran.exit_code, stopped=ran.stopped
    )) is not None:
        mine["upstream"] = upstream


def _build(case) -> None:
    """Provision every distinct kit, including robots the world drives itself."""
    for name in dict.fromkeys(spec.name for spec in case.robots):
        T.build(robot=name)


def _play(case_path: str | Path, case, robot: str, seed: int, solver: Solver, out_dir: Path,
          camera: bool | None, limit_s: float | None, time_scale: float | None) -> dict:
    """A lone robot's trial with a solver (the module's text). A robot with a camera has it: the world draws it, and
    the robot's own interface sends the pictures."""
    share, way_out, trial = solver.box_share, solver.way_out, None
    try:
        with ExitStack() as stack:
            with _setup():
                _build(case)
                record = {"config": asdict(solver), "player": solver.name, "case": case.id, "robot": robot,
                          "seed": seed, "network": way_out.name, "way_out": way_out.block(), "limit_s": case.limit(),
                          "solver_version": box.version(solver), "share": share.block(), "problems": [],
                          "notes": [], **({"unsealed": True} if solver.unsealed else {})}
                if solver.unsealed:
                    record["notes"].append(f"unsealed --dev trial: {solver.mount} mounted read-only at /opt/solver")
                box.command_of(solver)  # an image with no command of its own, and none named: refused before it
                # all of it before the trial: on the real-time host the solver's clock starts at the world's ready line
                task = first_task(case, share, way_out)
                mine = solver_folder(out_dir)
                mine.mkdir(parents=True, exist_ok=True)
                (mine / "prompt.txt").write_text(task, encoding="utf-8")
                trial = stack.enter_context(T.Trial(case_path, seed, out_dir, robot=robot, way_out=way_out,
                                                    share=share, images=box.image_of(solver), logins=solver.logins,
                                                    mounts=solver.mount, camera=camera,
                                                    limit_s=limit_s, time_scale=time_scale, solver=solver.box_key()))
                record["camera"] = bool(trial.cameras)
                record["link"] = asdict(trial.link) if trial.link else None
                container = trial.box()  # made in the robot's boot, on the real-time host
                trial.start_clock()  # a clock that waits for a first word mustn't wait for the solver's
            played = _played(trial, {"robot": partial(_launch, solver, task, container, trial.lent["robot"], mine,
                                                      case.limit() + SOLVER_MARGIN_S)})
            _kept(played["robot"], record, mine)
            result = judged(trial, record, wait_s=T.FIRST_REQUEST_TIMEOUT_S + case.limit() + case.claim_window_s + 30)
        keep_ending(record, trial.ended)
        record["notes"].extend(trial.given_back.get("robot", []))  # its logins read once more as it ended
        record["ip_fragments"] = trial.fragments["robot"]  # read as the box went: the robot sends none
        classify(record, result, read(mine / "transcript.jsonl"), read(mine / "proxy.log") or "")
        return _save(record, out_dir, scrub.words(solver.secrets, [trial.lent["robot"]]))
    except BaseException:
        _scrubbed_anyway(out_dir, solver.secrets, trial.lent.values() if trial is not None else ())
        raise


def _scrubbed_anyway(out_dir: Path, secrets: list[str], loans: Iterable[login.Lent]) -> None:
    """The folder of a trial that ended any other way than with its record (its operator stopped it, or RTB's judging
    or its teardown failed), scrubbed of its words all the same (`_save`'s): what is in it is kept, and a run's
    machine sends it to the run (rtb/bench/machine.py). Until 2 December 2026 only a trial that ended with its record
    was, and a token its solver left in `/work` was kept as it was. A failure here is said, and the trial's own end is
    what is raised."""
    try:
        words = scrub.words(secrets, loans)
        if words:
            scrub.folder(out_dir, words)
    except Exception as why:  # noqa: BLE001 (said: the trial's end is what its caller hears)
        print(f"the trial's folder {out_dir} could not be scrubbed of its secrets: {type(why).__name__}: {why}",
              file=sys.stderr, flush=True)


def _play_house(case_path: str | Path, case, robot: str, seed: int, level: str, out_dir: Path,
                camera: bool | None, limit_s: float | None, time_scale: float | None) -> dict:
    """A lone robot's trial the house plays at `level`, with no box: the world drives the robot and starts its own
    clock (the module's text)."""
    with ExitStack() as stack:
        with _setup():
            _build(case)
            record = {"config": _config(level), "player": player_name(level), "case": case.id, "robot": robot,
                      "seed": seed, "network": None, "limit_s": case.limit(), "problems": [],
                      "notes": []}
            trial = stack.enter_context(T.Trial(case_path, seed, out_dir, robot=robot, players={"robot": level},
                                                camera=camera, limit_s=limit_s, time_scale=time_scale))
            record["camera"] = bool(trial.cameras)
            record["link"] = asdict(trial.link) if trial.link else None
            trial.start_clock()
        result = judged(trial, record, wait_s=T.FIRST_REQUEST_TIMEOUT_S + case.limit() + case.claim_window_s + 30)
    keep_ending(record, trial.ended)
    classify(record, result, None, house=True)
    return _save(record, out_dir)


def read(path: Path) -> str | None:
    """A file of the trial's as text, or None where there is none."""
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else None


def judged(trial, record: dict, wait_s: float) -> dict | None:
    """The trial's result (`Trial.result`). Where RTB's own judging failed, what the run had by then
    (`trial.Unjudged`), with a note: its solvers have run, so the record still keeps what they reported of their
    cost."""
    try:
        result = trial.result(wait_s=wait_s)
        world_ended(result)
        return result
    except T.Unjudged as e:
        record["notes"].append(f"RTB's judging of the run failed: {e}")
        return e.as_result()


def keep_ending(record: dict, ended: Stopped | None) -> None:
    """How a world that ended with no result did (`ended`), in the record and, in words, among its problems."""
    if ended is not None:
        record["world_ended"] = ended.block()
        record["problems"].append(f"the world ended with no result: {ended.said()}")


def _save(record: dict, out_dir: Path, words: list[str] = ()) -> dict:
    """Write the classified record, the trial's result.json; the world's own stays as the world wrote it, but that
    neither keeps a secret's value or a login's string (`words`), and nor does any file of the trial's folder: each is
    scrubbed of them first (rtb/box/scrub.py), and the record's notes name what was."""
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


# ------------------------------------------------------------------------------------------------------- a match
def players_of(given, entities=SIDES) -> dict:
    """Assign one player to each active robot. A single solver config launches a separate box for each."""
    if isinstance(given, Solver):
        return {side: given for side in entities}
    if not isinstance(given, dict) or given.keys() != set(entities):
        raise ValueError(f"a match takes a player for each side of {list(entities)}, a solver or the house's level, got "
                         f"{given!r}")
    return {side: given[side] for side in entities}


def solvers_of(players: dict) -> dict[str, Solver]:
    return {side: player for side, player in players.items() if isinstance(player, Solver)}


def check_match(case, players) -> None:
    """Raise, by name, for a match these players cannot play: before anything is built."""
    from ..core.runner import HOUSE_LEVELS

    players = players_of(players, case.solver_entities)
    solvers = list(solvers_of(players).values())
    levels = [player for player in players.values() if not isinstance(player, Solver)]
    why = (f"the house has no level {sorted(set(levels) - set(HOUSE_LEVELS))}; its levels are {sorted(HOUSE_LEVELS)}"
           if set(levels) - set(HOUSE_LEVELS)
           else "its boxes are twins, and its solvers' differ in their share, their internet or their reach: give "
                "both the same" if len({(s.box_share, s.way_out) for s in solvers}) > 1
           else T.refusal(case, {side: T.SOLVER if isinstance(player, Solver) else player
                                 for side, player in players.items()}))
    if why:
        raise ValueError(f"{case.id}: {why}")


def side_cost(record: dict, side: str) -> dict:
    """One side's cost block in a match's record: its result's, or its own record's when there is no result to carry it
    (classify.py; a match whose solvers never started)."""
    result = ((record.get("result") or {}).get("sides") or {}).get(side) or {}
    return result.get("cost") or record["sides"][side].get("cost") or {}


def _attribute_scored(result: dict, containers: dict[str, str]) -> list[str]:
    """The trial's scored faults (`Trial.result`'s `scored`, at the top of its result: a container stopped past its
    disk's cap, named), each into the result of the side whose box it names (`result.sides.<side>.scored`), where
    classify.py notes it as a lone trial's; the notes of any that names neither side's, for the match's own."""
    by_name = {name: side for side, name in containers.items()}
    left = []
    for s in result.get("scored", []):
        side = by_name.get(s.get("name"))
        if side is None:
            left.append(f"{s['failure']}: {s['why']}")
        else:
            result["sides"][side].setdefault("scored", []).append(s)
    return left


def play_match(case_path: Path, seed: int, players, out_dir: Path, *, camera: bool | None = None,
               run: dict | None = None, limit_s: float | None = None, time_scale: float | None = None) -> dict:
    """One match, each side played as `players` says (`players_of`): a solver in its box, or the house; `camera` and
    `run` as `play`'s. Its record."""
    case = load_case(case_path).with_limit(limit_s, time_scale=time_scale)
    if not case.is_multi_robot:
        raise ValueError(f"{case.id} has one solver: `play` plays it")
    players = players_of(players, case.solver_entities)
    solvers = solvers_of(players)
    for solver in solvers.values():
        solver.check()
    check_match(case, players)
    views = {view.robot.entity: view for view in case.sides()}
    out_dir.mkdir(parents=True, exist_ok=True)
    write_trial(out_dir, case, seed, {r.entity: r.name for r in case.robots}, players, camera, run)
    first = next(iter(solvers.values()), None)
    way_out = first.way_out.name if first is not None else None
    named = {side: player.name if isinstance(player, Solver) else f"{HOUSE}:{player}" for side, player in players.items()}
    if (na := na_result(views["a"] if case.match is not None else case, case.kit, seed, sealed=True)) is not None:
        return not_run(first if first is not None else next(iter(players.values())), na, out_dir)
    kits = [view.robot.name for view in views.values()]
    record = {"config": asdict(first) if first is not None else {"name": HOUSE}, "case": case.id,
              **({"robot": case.kit} if case.match is not None else {"robot": "+".join(kits), "roster": kits}),
              "seed": seed, "match": not case.cooperative, "network": way_out, "limit_s": case.limit_s,
              "players": named, "problems": [], "notes": [],
              "sides": {side: {"player": named[side], "network": way_out if side in solvers else None,
                               "limit_s": case.limit_s, "problems": [], "notes": []} for side in views}}
    try:
        with owner():  # SIGTERM stops it as Ctrl-C does, and neither cuts its end short (rtb/hosts/teardown.py)
            return _play_match(case_path, case, views, seed, players, out_dir, record, camera, limit_s, time_scale)
    except NotStarted as e:  # no solver started: a cost known to be zero on every side
        record["problems"].append(f"the solvers never started: {e}")
        record["result"] = {"void": e.void} if e.void is not None else None  # the machine's: run again
        for side in views:
            record["sides"][side]["cost"] = Usage.not_started().block()
        record["valid"] = False
        write_record(record, out_dir)
        return record


def _play_match(case_path: Path, case, views: dict, seed: int, players: dict, out_dir: Path, record: dict,
                camera: bool | None, limit_s: float | None, time_scale: float | None) -> dict:
    solvers = solvers_of(players)
    trial, secrets = None, [name for solver in solvers.values() for name in solver.secrets]
    try:
        first = next(iter(solvers.values()), None)
        share = first.box_share if first is not None else None
        with ExitStack() as stack:
            with _setup():
                _build(case)
                record["solver_version"] = {side: box.version(solver) for side, solver in solvers.items()}
                if first is not None:
                    record["share"] = share.block()  # each box's, the same for both
                    record["way_out"] = first.way_out.block()
                tasks = {}
                for side, solver in solvers.items():
                    box.command_of(solver)  # an image with no command, and none named: refused before the trial
                    if solver.unsealed:
                        record["unsealed"] = True
                        record["sides"][side]["unsealed"] = True
                        record["sides"][side]["notes"].append(
                            f"unsealed --dev trial: {solver.mount} mounted read-only at /opt/solver")
                    view = views[side].with_options({"camera": False}) if camera is False else views[side]
                    tasks[side] = first_task(view, share, first.way_out)
                    solver_folder(out_dir, side).mkdir(parents=True, exist_ok=True)
                    (solver_folder(out_dir, side) / "prompt.txt").write_text(tasks[side], encoding="utf-8")
                match_solver = box.box_key(solvers.values())
                trial = stack.enter_context(T.Trial(
                    case_path, seed, out_dir,
                    players={side: T.SOLVER if side in solvers else players[side] for side in views},
                    images={side: box.image_of(solver) for side, solver in solvers.items()},
                    logins={side: solver.logins for side, solver in solvers.items()},
                    mounts={side: solver.mount for side, solver in solvers.items() if solver.mount},
                    camera=camera, limit_s=limit_s, time_scale=time_scale, solver=match_solver,
                    **({"share": share, "way_out": first.way_out} if first is not None else {})))
                if case.match is not None:
                    record["link"] = asdict(trial.link) if trial.link else None
                else:
                    for side, view in views.items():
                        link = trial.links[side]
                        record["sides"][side].update(robot=view.robot.name, link=asdict(link) if link else None)
                containers = {side: trial.box(side) for side in solvers}
                trial.start_clock()  # one ready line for all: their start-ups are on the clock alike
            allowance = case.limit_s + SOLVER_MARGIN_S
            played = _played(trial, {side: partial(_launch, solvers[side], tasks[side], containers[side],
                                                   trial.lent[side], solver_folder(out_dir, side), allowance)
                                     for side in solvers}
                             ) if solvers else {}
            result = judged(trial, record, wait_s=T.FIRST_REQUEST_TIMEOUT_S + case.limit_s + case.claim_window_s + 30)
        keep_ending(record, trial.ended)
        results = (result or {}).get("sides") or {}  # none from a world that left no result: its void is all there is
        if results.keys() == views.keys():
            record["notes"] += _attribute_scored(result, containers)
        elif result and not result.get("void"):
            record["problems"].append("the world did not report the requested robots")
        for side in views:
            mine = record["sides"][side]
            if side not in played:  # the house's: nothing of its own to classify
                mine["valid"] = True
                continue
            mine["ip_fragments"] = trial.fragments[side]
            _kept(played[side], mine, solver_folder(out_dir, side))
            mine["notes"].extend(trial.given_back.get(side, []))  # its logins read once more as it ended
            classify(mine, results.get(side), read(solver_folder(out_dir, side) / "transcript.jsonl"),
                     read(solver_folder(out_dir, side) / "proxy.log") or "")
            if case.cooperative:
                record.setdefault("solver_faults", []).extend(f"{side}: {fault}" for fault in mine["solver_faults"])
            mine.pop("result")  # the same dict as the record's `result.sides.<side>`
        if result is None:
            record["problems"].append("no result from serve")
        else:
            record["problems"] += [f"void, {void['failure']}: {void['why']}" for void in voids_of(result)]
            record["problems"] += stopped_by_owner(result)
            record["notes"] += unsaved_notes(result)
        record["result"] = result
        record["valid"] = not record["problems"] and all(record["sides"][side]["valid"] for side in views)
        return _save(record, out_dir, scrub.words(secrets, [trial.lent[side] for side in solvers]))
    except BaseException:
        _scrubbed_anyway(out_dir, secrets, trial.lent.values() if trial is not None else ())
        raise
