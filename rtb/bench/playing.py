"""This machine's part in playing trials: as many at once as its keeper has room for.

Each trial it is given waits here until the keeper would hold it, the longest first. Then it says that the trial `fits`,
and starts it once told to `go`. So whoever gave the trial decides last: another machine may play it by then, or the
model's provider may take no more calls.

`rtb play` does this for another program, which may share its trials among many machines. Each line is a JSON object
about the trial of its `id`. It hears:
- `{"id": …, "bench": {…}, "folder": …}`: a trial, as a bench file's body that comes to one, and where its record goes;
- `{"id": …, "go": true}`;
- `{"id": …, "stop": true}`, at any time.

It says, with the trial's `id`:
- `fits`;
- `never`: why this machine can't play it;
- `refused`: the model's provider refused a call, as with an HTTP 429, and what it said;
- `ended`: its record, `result.json` in its folder.

Once its input ends, it stops every trial and ends."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import traceback
import uuid
from collections.abc import Callable, Iterable
from contextvars import copy_context
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from ..box import solver as box_mod
from ..box.signals import SignalKind, SolverSignal
from ..box.solver import Solver
from ..core import stopping
from ..core.voids import no_verdict
from ..exits import Exit, Refused
from ..hosts.room import MachineUnready
from ..keeper import client as keeper
from . import bench as B
from .player import solver_of

LOOK_S = 5.0  # between looks for room while trials wait: what other programs use changes too


@dataclass
class _Trial:
    id: str
    planned: B.Planned
    solver: Solver | str | None  # who plays where `planned` says `solver`: a boxed one, or the house's level
    folder: Path
    camera: bool | None
    run: dict
    ask: keeper.Ask | None = None
    offered: bool = False
    plays: bool = False
    stop: stopping.Stop = field(default_factory=stopping.Stop)

    @property
    def alike(self) -> tuple:
        """What two trials share when room for one is room for the other."""
        return self.planned.kind, repr(self.solver)

    def player_of(self, word: str) -> Solver | str | None:
        return self.solver if word == B.SOLVER else word.partition(":")[2]

    def asks(self) -> keeper.Ask:
        from ..box.share import Share
        from ..core.case_arg import CaseArg
        from ..trial import trial as T

        planned, boxed = self.planned, isinstance(self.solver, Solver)
        players = {side: self.player_of(word) for side, word in planned.players}
        solvers = [player for player in players.values() if isinstance(player, Solver)]
        return T.Trial(CaseArg.from_root(planned.case), planned.seed, Path(os.devnull),
                       robot=None if planned.is_multi_robot else planned.robot,
                       players={side: T.SOLVER if isinstance(player, Solver) else player for side, player in players.items()},
                       share=self.solver.box_share if boxed else Share(), camera=self.camera,
                       limit_s=planned.limit_override_s, time_scale=planned.time_scale,
                       solver=box_mod.box_key(solvers)).ask()


class Machine:
    """`tell(id, word, what)` hears of each trial, from threads of this machine's."""

    def __init__(self, tell: Callable[[str, str, object], None]):
        self.tell, self.name = tell, uuid.uuid4().hex[:8]
        self.trials: dict[str, _Trial] = {}
        self.lock = threading.Lock()  # of `trials`
        self.look = threading.Event()  # the room may have changed
        self.closed = False
        self.asks: dict[tuple, keeper.Ask] = {}
        self.unfit: dict[object, str | None] = {}  # by robot, by devices: why this machine can't play with them
        _raise_file_limit()
        threading.Thread(target=self._rounds, name="rtb-play-rounds", daemon=True).start()

    def take(self, id_: str, planned: B.Planned, solver, folder: Path, *, camera: bool | None = None,
             run: dict | None = None) -> None:
        with self.lock:
            self.trials[id_] = _Trial(id_, planned, solver, folder, camera, run or {})
        self.look.set()

    def go(self, id_: str) -> None:
        with self.lock:
            if (trial := self.trials.get(id_)) is None or trial.plays:  # it was stopped
                return
            trial.plays = True
        threading.Thread(target=copy_context().run, args=(self._play, trial), name=f"rtb-trial-{id_}", daemon=True).start()

    def stop(self, id_: str) -> None:
        with self.lock:
            trial = self.trials.get(id_)
            if trial is not None and not trial.plays:
                del self.trials[id_]
        if trial is not None:
            trial.stop.ask()
        self.look.set()

    def close(self) -> None:
        """Stops every trial, and returns once their containers are gone."""
        self.closed = True
        for id_ in list(self.trials):
            self.stop(id_)
        while self.trials:
            self.look.wait(LOOK_S)
            self.look.clear()

    def _rounds(self) -> None:
        while not self.closed:
            self.look.clear()
            try:
                self._offer()
            except MachineUnready as why:  # its keeper did not answer: no room this round
                print(f"rtb play: no room taken now: {why}", file=sys.stderr, flush=True)
            self.look.wait(LOOK_S)

    def _offer(self) -> None:
        with self.lock:
            trials = sorted(self.trials.values(), key=lambda t: -(t.planned.limit_s or math.inf))
        waiting: dict[tuple, list[_Trial]] = {}
        for trial in trials:
            if not trial.offered:
                waiting.setdefault(trial.alike, []).append(trial)
        if not waiting:
            return
        known = {trial.get("owner") for trial in keeper.status().get("trials") or ()}
        beside = [trial.ask for trial in trials if trial.offered and self._word(trial) not in known]
        alone = not any(trial.offered for trial in trials)
        for alike, them in waiting.items():
            try:
                ask, never = self._ask_of(alike, them[0])
            except MachineUnready:
                raise
            except Exception as why:  # noqa: BLE001 (its word to whoever gave the trial: it would fail again)
                ask, never = None, f"{type(why).__name__}: {why}"
            held = {"never": never} if never else keeper.holds(ask, beside=beside, most=len(them))
            room = len(them) if held["never"] is not None else held["count"] or int(alone)
            for trial in them[:room]:
                with self.lock:
                    if self.trials.get(trial.id) is not trial:
                        continue  # stopped by now
                    if held["never"] is not None:
                        del self.trials[trial.id]
                    trial.ask, trial.offered = ask, True
                if held["never"] is not None:
                    self.tell(trial.id, "never", held["never"])
                else:
                    beside.append(ask)
                    alone = False
                    self.tell(trial.id, "fits", True)

    def _ask_of(self, alike: tuple, trial: _Trial) -> tuple[keeper.Ask, str | None]:
        """What the keeper is asked for, and why this machine could never play it."""
        from ..render import health

        if alike not in self.asks:
            self.asks[alike] = trial.asks()
        ask = self.asks[alike]
        for robot in trial.planned.kits:
            if robot not in self.unfit:
                self.unfit[robot] = _unfit(robot)
        if ask.devices not in self.unfit:
            self.unfit[ask.devices] = health.never_draws(ask.devices)
        return ask, next((why for part in (*trial.planned.kits, ask.devices) if (why := self.unfit[part])), None)

    def _word(self, trial: _Trial) -> str:
        return f"{self.name}/{trial.id}"

    def _play(self, trial: _Trial) -> None:
        from ..record import RESULT
        from ..trial.play import play, write_record

        planned = trial.planned
        limits = {key: value for key, value in (("limit_s", planned.limit_override_s), ("time_scale", planned.time_scale))
                  if value is not None}
        try:
            with (stopping.under(trial.stop), keeper.asking_for(self._word(trial)),
                  box_mod.observing_signals(lambda signal: self._refused(trial, signal))):
                from ..core.case_arg import CaseArg

                record = play(CaseArg.from_root(planned.case).source, planned.seed,
                              {side: trial.player_of(word) for side, word in planned.players}, trial.folder,
                              camera=trial.camera, **limits,
                              run={**trial.run, **{{"limit_s": "limit_override_s"}.get(k, k): v for k, v in limits.items()}},
                              **({} if planned.is_multi_robot else {"robot": planned.robot}))
        except stopping.Stopped:
            record = failed(planned, "it was stopped", stopped=True)
        except Exception as e:  # noqa: BLE001 (the record's: it would fail again)
            record = failed(planned, f"{type(e).__name__}: {e}", error=traceback.format_exc())
        if not (trial.folder / RESULT).is_file():
            trial.folder.mkdir(parents=True, exist_ok=True)
            write_record(record, trial.folder)
        self.tell(trial.id, "ended", record)
        with self.lock:
            del self.trials[trial.id]
        self.look.set()

    def _refused(self, trial: _Trial, signal: SolverSignal) -> None:
        if signal.kind is not SignalKind.TRANSIENT_NETWORK:  # a line that dropped, and it may be any
            self.tell(trial.id, "refused", f"{signal.kind}: {signal.detail}"[:160])


def _unfit(robot: str) -> str | None:
    """Why this machine can't play with `robot`. Its images are built here, if they are not there: minutes, once."""
    from ..install import doctor
    from ..trial import trial as T

    if lacks := doctor.ready(doctor.built_images(), [robot])[robot]:
        return f"{robot} lacks {', '.join(lacks)}: `rtb setup --robot {robot}` here gets it"
    T.build(robot=robot)
    return None


def failed(trial: B.Planned, why: str, *, stopped: bool = False, error: str | None = None) -> dict:
    """The record of a trial that `play` could not end with one of its own: void, unless its operator stopped it."""
    return {"case": trial.label, "robot": trial.robot, "seed": trial.seed, "players": dict(trial.players),
            "valid": False, "problems": [f"it could not be played: {why}"],
            "notes": [], "metrics": {}, "result": None if stopped else no_verdict(why),
            **({"stopped_by": "operator"} if stopped else {}),
            **({"error": error} if error else {})}


def _raise_file_limit(most: int = 65536) -> None:
    """Many trials at once need more sockets than Linux's default of 1024 files. Best effort."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = most if hard == resource.RLIM_INFINITY else min(most, hard)
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, OSError, ValueError):
        pass


def one_trial(body: dict) -> tuple[B.Bench, B.Planned, Solver | str | None]:
    bench = B.of(body)
    solver = solver_of(None, bench)
    trials = B.plan(bench, solver=solver if isinstance(solver, str) else B.SOLVER)
    if len(trials) != 1:
        raise Refused(f"it comes to {len(trials)} trials, not one")
    if why := trials[0].worker_limitation or "; ".join(trials[0].na):
        raise Refused(why)
    return bench, trials[0], solver


def serve(heard: Iterable[str], said: TextIO) -> int:
    from ..hosts.teardown import owner

    saying = threading.Lock()

    def tell(id_: str, word: str, what: object) -> None:
        with saying:
            try:
                print(json.dumps({"id": id_, word: what}), file=said, flush=True)
            except OSError:  # nobody hears it: the input ends too, and with it every trial
                pass

    machine = Machine(tell)
    try:
        with owner():
            for line in heard:
                word = json.loads(line)
                id_ = word["id"]
                if "go" in word:
                    machine.go(id_)
                elif "stop" in word:
                    machine.stop(id_)
                else:
                    try:
                        bench, planned, solver = one_trial(word["bench"])
                    except (Refused, ValueError) as why:
                        tell(id_, "never", str(why))
                        continue
                    machine.take(id_, planned, solver, Path(word["folder"]).resolve(),
                                 camera=False if bench.conditions.cameras is False else None,
                                 run={"id": machine.name, "trial": planned.id, "try": 1,
                                      "bench": {"name": bench.name, "hash": bench.hash}})
        return int(Exit.PASSED)
    except KeyboardInterrupt:
        return int(Exit.INTERRUPTED)
    finally:
        machine.close()
