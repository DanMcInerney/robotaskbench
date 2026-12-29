"""`rtb run FILE`: the trials of a bench file, as many at once as this machine holds, and its report.

This machine says when a trial fits (playing.py), and the run starts it then if the model's provider takes more calls
(rate.py). A void trial is played again, `VOID_TRIES` in all, unless its provider's quota was spent or its login
refused: that drains the run, and `rtb run --resume` plays the rest. A program that shares trials among machines gives
them to `rtb play` on each.

The run's folder has run.json, written as it goes; a folder for each trial by its id; `voids/`, the tries played again
(`<id>.try<n>`) and what a resume put aside; and report.json and report.md. A solver's secrets come from this process's
environment, and records keep their names alone.

A Ctrl-C, or a spent `budget_usd`, drains the run: nothing more starts, and what is under way finishes. A second one
stops the trials."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from itertools import chain, count
from pathlib import Path

from ..box.signals import FATAL_KINDS
from ..core import cachefile
from ..core.provenance import tree_fingerprint
from ..core.runner import VOID_TRIES
from ..core.voids import void_of
from ..core.world import REPO
from ..exits import Exit, Refused
from ..trial.classify import stopped_by_owner
from . import bench as B
from . import report as R
from .playing import Machine
from .player import name_of, solver_of
from .rate import RateLimit

RUNS = REPO / "runs" / "run"
AGAIN_S = 10.0  # before a void trial's second try, and twice that before its third: what spoiled it may pass
LOOK_S = 1.0  # between looks at the operator, and writes of run.json


def _to_stderr(text: str) -> None:
    print(f"rtb run: {text}", file=sys.stderr, flush=True)


@dataclass
class Standing:
    """Where a trial stands: `waiting`, `playing`, `done` or `skipped`."""

    planned: B.Planned
    state: str = "waiting"
    tries: list[dict] = field(default_factory=list)  # their records, all but the last void
    given: str | None = None  # the try the machine has, by the id it knows it by
    since: float = 0.0  # monotonic: when its try began, or while it waits, the soonest it may
    record: dict | None = None  # done: its last try's
    why: str | None = None  # skipped, or not played again


class Run:
    def __init__(self, bench: B.Bench, *, solver=None, dev: bool = False, out: Path | None = None,
                 say: Callable[[str], None] = _to_stderr, resume: bool = False, stop_on_void: bool = False,
                 at_once: int | None = None, check_record: Callable[[B.Planned, Path], str | None] | None = None):
        from ..box.solver import Solver, command_of, version

        self.bench, self.say = bench, say
        self.stop_on_void, self.at_once, self.check_record = stop_on_void, at_once, check_record
        try:
            self.solver = solver_of(solver, bench, dev=dev)
            self.planned = B.plan(bench, solver=self.solver if isinstance(self.solver, str) else B.SOLVER)
        except ValueError as e:
            raise Refused(str(e)) from None
        if self.solver is None and any(p == B.SOLVER for t in self.planned for _, p in t.players):
            raise Refused(f"{bench.name} has trials a solver plays, and names none: give its `solver:`, or one in its "
                          "place (`--solver IMAGE|claude-code|codex|./dir --dev|house`)")
        self.boxed = self.solver if isinstance(self.solver, Solver) else None
        self.image = None
        if self.boxed:
            try:
                self.image = version(self.boxed) if self.boxed.image else None
                command_of(self.boxed)  # one without any would fail every trial
            except RuntimeError as e:
                raise Refused(str(e)) from None
        self.folder = (out or RUNS / f"{bench.name}-{time.strftime('%Y%m%d-%H%M%S')}").resolve()
        if resume and not (self.folder / "run.json").is_file():
            raise Refused(f"--resume requires an existing run folder containing run.json: {self.folder}")
        if not resume and self.folder.exists() and (not self.folder.is_dir() or any(self.folder.iterdir())):
            raise Refused(f"{self.folder} is not an empty folder: a run writes a folder of its own "
                          "(pass `--resume` to resume an interrupted or quota-paused run)")
        self.id = uuid.uuid4().hex[:8]
        self.tree = tree_fingerprint()
        self.input_digest = self._input_digest()
        self.spent = 0.0  # USD, every try's
        self.began, self.started_at = time.monotonic(), time.strftime("%Y-%m-%dT%H:%M:%S%z")

        self.lock = threading.RLock()  # of all below
        self.standing = {trial.id: Standing(trial) for trial in self.planned}
        if len(self.standing) != len(self.planned):  # one would be played and both counted
            raise Refused(f"{bench.name} plans two trials under one id")
        self._not_run()
        if resume:
            self._resumed()
        self.fits: list[Standing] = []  # the machine has room for them
        self.rate = RateLimit()
        self.drained: str | None = None  # why nothing more starts
        self.stopped: str | None = None  # why the trials under way were stopped
        self.changed = True  # since run.json was written
        self.over = threading.Event()  # every trial is done or skipped
        self.result: dict | None = None  # the report
        self.interrupts = self.heard = 0  # Ctrl-Cs, and those acted on
        self.machine: Machine | None = None

    # What is to be played

    def _input_digest(self) -> str:
        """Pins the inputs a bench file only names. It holds no credentials."""
        from ..core.cachefile import path_digest
        from ..core.case_arg import CaseArg

        self.case_digests = {(name, robot): CaseArg.from_root(name).content_digest(robot=robot)
                             for name, robot in sorted({(t.case, t.robot) for t in self.planned})}
        inputs = {"cases": [(*pair, digest) for pair, digest in self.case_digests.items()],
                  "solver": asdict(self.boxed) if self.boxed else self.solver, "image": self.image,
                  "mount": path_digest(Path(self.boxed.mount)) if self.boxed and self.boxed.mount else None}
        return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()

    def _not_run(self) -> None:
        """Settles the trials that RTB can't stage, or whose robot can't attempt the task."""
        from ..core.case import load_case
        from ..core.case_arg import CaseArg
        from ..core.pairs import case_for, na_result
        from ..trial.play import not_run

        for trial in self.standing.values():
            planned = trial.planned
            if planned.worker_limitation:
                trial.state, trial.why = "skipped", planned.worker_limitation
            elif planned.na:
                case = load_case(CaseArg.from_root(planned.case).source)
                robot = case.kit if planned.roster else planned.robot
                body = case.sides()[0] if case.match is not None else case_for(case, robot)
                record = not_run(name_of(self.solver), na_result(body, robot, planned.seed, sealed=True))
                trial.state, trial.record = "done", {**record, "trial": planned.said(), "try": 0}

    def _resumed(self) -> None:
        """Keeps the trials of the folder's run that count. The others' folders are put aside, to be played again."""
        from ..record import RESULT

        was = json.loads((self.folder / "run.json").read_text(encoding="utf-8"))
        for what, before, now in (
            ("bench hash", (was.get("bench") or {}).get("hash"), self.bench.hash),
            ("solver", was.get("solver"), name_of(self.solver)),
            ("RTB tree", (was.get("rtb") or {}).get("tree"), self.tree),
            ("trial plan", was.get("plan"), [t.said() for t in self.planned]),
            ("case, robot or solver inputs", was.get("input_digest"), self.input_digest),
        ):
            if before != now:
                raise Refused(f"cannot resume {self.folder}: {what} {'missing from run.json' if before is None else 'changed'}"
                              ". Restore the original inputs or start a new run in another directory.")
        self.id, self.spent = was["run"], float(was.get("spent_usd") or 0)
        kept = 0
        for trial in self.standing.values():
            folder = self.folder / trial.planned.id
            if trial.state != "waiting" or not folder.is_dir():
                continue
            try:
                record = json.loads((folder / RESULT).read_bytes())
            except (FileNotFoundError, ValueError):
                record = {}
            if record.get("valid") and void_of(record.get("result")) is None:
                trial.state, trial.record = "done", record
                kept += 1
            else:
                self._aside(folder, "resumed")
        self.say(f"resuming run {self.id} from {self.folder}: {R.plural(kept, 'completed trial')} kept, "
                 f"{len(self._in('waiting'))} remaining (prior spend ${self.spent:.4g})")

    def _aside(self, folder: Path, what: str) -> None:
        to = self.folder / "voids" / f"{folder.name}.{what}"
        to.parent.mkdir(exist_ok=True)  # and tries count from 1 again after a resume
        folder.rename(next(name for name in chain([to], (to.with_name(f"{to.name}-{n}") for n in count(2)))
                           if not name.exists()))

    # Its trials

    def _in(self, state: str) -> list[Standing]:
        return [trial for trial in self.standing.values() if trial.state == state]

    def start(self) -> None:
        (self.folder / "voids").mkdir(parents=True, exist_ok=True)
        self._budget()  # a resumed run's may be spent
        self._moved()
        self._write_run()
        if not self.over.is_set():
            self.machine = Machine(self._hear)
            self.say(f"{R.plural(len(self.planned), 'trial')} of {self.bench.name}; its folder is {self.folder}")
            self._look()

    def _look(self) -> None:
        if self.interrupts > self.heard:
            self.heard = self.interrupts
            if self.heard > 1:
                self.stop("the operator's Ctrl-C")
            elif self.drained:
                self.say(f"the run drains already ({self.drained}): another Ctrl-C stops the trials under way")
            else:
                self.drain("the operator's Ctrl-C")
        with self.lock:
            for trial in self._in("waiting"):
                if trial.given is None and trial.since <= time.monotonic():
                    self._give(trial)
            if self.changed:
                self._write_run()

    def _give(self, trial: Standing) -> None:
        planned, try_ = trial.planned, len(trial.tries) + 1
        trial.given = f"{planned.id}.try{try_}"
        self.machine.take(trial.given, planned, self.solver, self.folder / planned.id,
                          camera=False if self.bench.conditions.cameras is False else None,
                          run={"id": self.id, "trial": planned.id, "try": try_,
                               "bench": {"name": self.bench.name, "hash": self.bench.hash}})

    def _hear(self, given: str, word: str, what) -> None:
        """What this machine says of a trial, from its threads."""
        with self.lock:
            trial = next(trial for trial in self.standing.values() if trial.given == given)
            if word == "fits":
                self.fits.append(trial)
            elif word == "never" and trial.state == "waiting":  # not given up since
                self._settle(trial, f"this machine can't play it: {what}")
                self.say(f"{trial.planned.id}: {trial.why}")
            elif word == "refused":  # the solver may say so of itself, so it slows the run and never ends it
                if self.rate.refused(len(self._in("playing"))):
                    self.say(f"{what}: at most {R.plural(self.rate.most, 'trial')} at once now")
            elif word == "ended":
                self._ended(trial, what)
            self._go()
            self._moved()

    def _go(self) -> None:
        self.fits = [trial for trial in self.fits if trial.state == "waiting"]
        playing = len(self._in("playing"))
        while self.fits and self.rate.room(playing) > 0 and (self.at_once is None or playing < self.at_once):
            trial = self.fits.pop(0)
            trial.state, trial.since = "playing", time.monotonic()
            playing += 1
            self.say(f"{trial.given} starts")
            self.machine.go(trial.given)

    def _ended(self, trial: Standing, record: dict) -> None:
        planned, folder = trial.planned, self.folder / trial.planned.id
        record = {**record, "trial": planned.said(), "try": len(trial.tries) + 1}
        trial.tries.append(record)
        trial.given = None
        self.spent += R.measured_usd(record) or 0  # a void try's too
        void = void_of(record.get("result"))
        upstream = (void or {}).get("failure", "").partition("upstream_")[2]
        if upstream in FATAL_KINDS:
            self.drain(f"{upstream}: {void.get('why')}; resume later with: rtb run --resume {self.folder}")
        elif void is None and R.refused(record) is None:
            self.rate.ended_well()
        if void and self.stop_on_void:
            self.stop(f"{planned.id} (try {record['try']}) void: {void['failure']}: {void.get('why')}")
        again = void and not upstream and not stopped_by_owner(record["result"]) and len(trial.tries) < VOID_TRIES
        if again and not self.drained:
            self._aside(folder, f"try{record['try']}")
            trial.state, trial.since = "waiting", time.monotonic() + AGAIN_S * record["try"]
            self.say(f"{planned.id}: try {record['try']} void ({void['failure']}: {void.get('why')}): it is played again")
        else:
            self._settle(trial, self.drained if again else None)
            if self.check_record and (wrong := self.check_record(planned, folder)):
                self.stop(f"{planned.id}: {wrong}")
        self._budget()

    def _settle(self, trial: Standing, why: str | None = None) -> None:
        """The last try's record is the trial's own. `why`: it is not played, or not again."""
        trial.why, trial.state = why, "done" if trial.tries else "skipped"
        if trial.tries:
            *before, last = trial.tries
            if why:
                last = {**last, "problems": [*last["problems"], f"void, and not run again: {why}"]}
            if before:
                last["void_tries"] = [{"void": void_of(t["result"]), "problems": t["problems"], "cost_usd": R.measured_usd(t)}
                                      for t in before]
            trial.record = last
            self._write_record(trial)
            got, because = R.outcome(last)
            settled = len(self._in("done")) + len(self._in("skipped"))
            self.say(f"[{settled}/{len(self.planned)}] {trial.planned.id}: {got}, {because}")

    def _write_record(self, trial: Standing) -> None:
        from ..trial.play import write_record

        folder = self.folder / trial.planned.id
        folder.mkdir(parents=True, exist_ok=True)
        write_record(trial.record, folder)

    def _budget(self) -> None:
        if self.bench.budget_usd is not None and self.spent >= self.bench.budget_usd:
            self.drain(f"its budget of ${self.bench.budget_usd:g} is spent (${self.spent:.4g} reported)")

    # Its end

    def _moved(self) -> None:
        """After trials moved."""
        self.changed = True
        if not self._in("waiting") and not self._in("playing"):
            self.over.set()

    def drain(self, why: str) -> None:
        """Starts nothing more. What waits is given up, and so is a try that voids from now on."""
        with self.lock:
            if self.drained:
                return
            self.drained = why
            for trial in self._in("waiting"):
                if trial.given:
                    self.machine.stop(trial.given)
                self._settle(trial, why)
            self._moved()
            held = len(self._in("playing"))
        self.say(f"the run drains ({why}): nothing more starts" + (
            f"; {R.plural(held, 'trial')} under way to finish, or Ctrl-C again to stop now" if held else ""))

    def stop(self, why: str) -> None:
        """Drains, and stops what is under way."""
        with self.lock:
            if self.stopped:
                return
            self.stopped = why
            self.drain(why)
            for trial in self._in("playing"):
                if trial.given:
                    self.machine.stop(trial.given)
        self.say(f"the run stops ({why}): every trial under way is being stopped")

    def interrupt(self) -> None:
        """The operator's Ctrl-C, from the signal's handler: `wait` acts on it."""
        self.interrupts += 1

    def wait(self) -> None:
        while not self.over.wait(LOOK_S):
            self._look()

    def finish(self) -> dict:
        if self.machine is not None:
            self.machine.close()
        with self.lock:
            rows = [self._row(trial) for trial in self.standing.values()]
            self.result = R.build(self._head(), rows, {"wall_s": round(time.monotonic() - self.began, 1),
                                                       "stopped": self.stopped or self.drained, **self._rate_said()},
                                  self.bench.pass_mark)
            R.write(self.folder, self.result)
            self._write_run()
        return self.result

    # What it says

    def _row(self, trial: Standing) -> dict:
        from ..record import RESULT

        planned = trial.planned
        if trial.record is not None and not (self.folder / planned.id / RESULT).is_file():  # it is N/A
            self._write_record(trial)
        return {**R.trial_row(planned.said(), trial.state, trial.record, trial.why),
                "case_digest": self.case_digests[planned.case, planned.robot],
                "cameras_disabled": self.bench.conditions.cameras is False}

    def _head(self) -> dict:
        conditions = self.bench.conditions
        return {"bench": {"name": self.bench.name, "hash": self.bench.hash, "file": self.bench.path},
                **({"limit_override_s": conditions.limit_s} if conditions.limit_s is not None else {}),
                **({"time_scale": conditions.time_scale} if conditions.time_scale is not None else {}),
                "rtb": {"tree": self.tree}, "solver": name_of(self.solver), "run": self.id,
                "started_at": self.started_at, "folder": str(self.folder), **self._unsealed()}

    def _rate_said(self) -> dict:
        return {"rate_limit": said} if (said := self.rate.said()) else {}

    def _unsealed(self) -> dict:
        return {"unsealed": True} if self.boxed and self.boxed.unsealed else {}

    def _write_run(self) -> None:
        self.changed = False
        trials = [{"id": id_, "state": trial.state, **({"why": trial.why} if trial.why else {}),
                   **({"void_tries": voids} if (voids := [void for t in trial.tries if (void := void_of(t["result"]))]) else {})}
                  for id_, trial in self.standing.items()]
        body = {"run": self.id, "bench": {"name": self.bench.name, "hash": self.bench.hash},
                "input_digest": self.input_digest,
                **({"bench_file": self.bench.path} if self.bench.path else {}),
                "rtb": {"tree": self.tree}, "solver": name_of(self.solver),
                "secrets": list(self.boxed.secrets) if self.boxed else [],
                "logins": list(self.boxed.logins) if self.boxed else [], "started_at": self.started_at,
                "spent_usd": round(self.spent, 6), "plan": [t.said() for t in self.planned], "trials": trials,
                **self._rate_said(), "drained": self.drained, "stopped": self.stopped, **self._unsealed()}
        cachefile.rewrite(self.folder / "run.json", json.dumps(body, indent=2).encode("utf-8"))

    @property
    def passed(self) -> bool | None:
        return None if self.result is None else {"passed": True, "failed": False}.get(self.result["verdict"])

    @property
    def code(self) -> int:
        if self.interrupts:
            return int(Exit.INTERRUPTED)
        return int(self.result["code"]) if self.result is not None else int(Exit.NO_VERDICT)

    @property
    def trials(self) -> list[dict]:
        return list(self.result["trials"]) if self.result is not None else []

    @property
    def records(self) -> dict[str, dict]:
        return {id_: trial.record for id_, trial in self.standing.items() if trial.record is not None}

    def report(self) -> dict:
        return self.result


def run(file: str | Path | dict | B.Bench, *, solver=None, dev: bool = False, out: str | Path | None = None,
        say: Callable[[str], None] = _to_stderr, tui: bool | None = None, resume: bool = False,
        stop_on_void: bool = False, at_once: int | None = None,
        limit_s: float | None = None, time_scale: float | None = None, robot: str | None = None, seed: int | None = None,
        check_record: Callable[[B.Planned, Path], str | None] | None = None) -> Run:
    """Returns once the trials have ended, after a Ctrl-C too. A SIGTERM ends the process at once, its trials left to
    the machine's keeper. With `resume`, `file` may be the run's folder. `robot` and `seed` choose one mission's.
    `at_once` limits the trials under way. `check_record` may give a reason to stop the run; it changes no grade.
    `tui`: a live dashboard (None: on a terminal)."""
    from ..hosts.teardown import TERM_ENDS, owner
    from .tui import Dashboard

    if resume and isinstance(file, (str, Path)) and (saved := Path(file) / "run.json").is_file():
        out, file = file, json.loads(saved.read_text(encoding="utf-8")).get("bench_file")
        if file is None:
            raise Refused(f"{saved} names no bench file: give it, with `--out {out} --resume`")
    the_run = Run(B.requested(file, limit_s, time_scale, robot=robot, seed=seed), solver=solver, dev=dev,
                  out=Path(out) if out else None, say=say, resume=resume, stop_on_void=stop_on_void, at_once=at_once,
                  check_record=check_record)
    dashboard = None
    if (say is _to_stderr and sys.stderr.isatty()) if tui is None else tui:
        dashboard = Dashboard(the_run)
        the_run.say = dashboard.say
    with owner(TERM_ENDS, act=the_run.interrupt):
        the_run.start()
        if dashboard is not None:
            dashboard.start()
        try:
            the_run.wait()
        finally:
            if dashboard is not None:
                dashboard.stop()
        the_run.finish()
    return the_run
