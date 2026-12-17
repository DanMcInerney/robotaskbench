"""A run: the trials of a bench file, played by every machine that joins it, and its report.

    rtb run house-errands.yaml [--solver IMAGE | --solver house[:LEVEL]] [--on HOST]... [--out FOLDER] [--junit FILE]

    import rtb
    run = rtb.run("house-errands.yaml", solver="my-solver")
    run.passed, run.trials, run.report()

**What runs.** The file is read and planned (rtb/bench/bench.py), and what it refuses, nothing runs for. Each `solver`
side of its trials is played by the file's solver, or by the one given in its place: a solver's fields (a dict, as the
file's `solver:`), an image's name, or `house[:LEVEL]`. A file whose trials have a solver's side needs one. A solver's
secrets are read here, from this process's environment, and told each machine on its line (rtb/bench/wire.py); its
logins are each machine's own, lent to its boxes there (rtb/box/login.py); the record and run.json keep the names of
both alone. Its image must be on this machine, which sends it to each host that lacks it, and it must have a command:
its own, or its image's (CMD).

**The run's folder** (`out`, or a new one under `runs/run/` in the checkout, named for the file and the time): run.json,
written as the run goes (the file's name and hash, RTB's tree, the solver's name and its secrets' and
logins' names, the machines, and each trial with where it stands: the machine that played it and each void try's machine
and void); a folder for each trial, by its id, as its trial left it (rtb/record: its `trial.json` names the run, the
trial's id and its try). Each attempt gets an id that survives a resume. `voids/` holds retries (`<id>.try<n>`)
and incomplete trials archived on resume (`<id>.resume-<uuid>`). `machines/` holds what each host's `rtb join`
said; and at the end report.json and report.md (rtb/bench/report.py).

**Its queue** (rtb/bench/queue.py) is served on a socket of the run's own (wire.py), and every machine takes trials from
it as its keeper has room (rtb/bench/machine.py): this machine in a thread of the run's process, every other host by
SSH (rtb/bench/hosts.py). To the run a machine is `Joined`, `Silent` once it has said nothing for SILENT_S, and `Left`:
it said bye, its line closed, or it said nothing for the queue's LEASE_S, and then each trial it held is a void try,
played again on another machine. A kind of trial that no joined machine could ever hold is given up, with why (it is
skipped, or keeps its last void try as its record). A run whose machines have all left drains.

**Ctrl-C** drains the run: nothing more is leased, a trial that waits is given up, and those under way run to their
ends, a void one not played again (rtb/bench/queue.py's `drain`). A second stops them: each machine stops its trials,
and their records say the operator stopped them. The file's `budget_usd` drains the run once what its solvers reported spending, in
every try, reaches it.

**It ends** when every trial has its record or was skipped: its machines are told it is over, and the report is
written. Its code is the verdict's (rtb/exits.py), or 130 where Ctrl-C drained or stopped it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core import cachefile
from ..core.adaptive import AdaptiveConfig, BulkheadRegistry, PriorStore, SharedThrottleBoard
from ..core.provenance import tree_fingerprint
from ..core.world import REPO
from ..exits import Exit, Refused
from ..moves import no_move, refused
from . import bench as B
from . import report as R
from . import wire
from .hosts import Ssh, hosts_from, image_ids, ready
from .machine import Machine
from .queue import (
    LEASE_S,
    Done,
    HostHealth,
    Leased,
    Queue,
    Skipped,
    State,
    Waiting,
    is_fatal_upstream,
    runs_again,
    upstream_void_of,
    void_of,
)

RUNS = REPO / "runs" / "run"
SILENT_S = 3 * wire.RENEW_S  # a machine that has said nothing for this long is `Silent`
FIT_S = 1800.0  # for a machine to make its images and say it is fit: a first build of a robot's takes minutes
BYE_S = 60.0  # once the run is over, for its machines to say bye
LOOK_S = 1.0  # how often the run looks at its leases, its machines and its hosts


@dataclass(frozen=True)
class Joined:
    at: float


@dataclass(frozen=True)
class Silent:
    since: float


@dataclass(frozen=True)
class Left:
    why: str


MachineState = Joined | Silent | Left
MACHINE_NEXT: dict[type, frozenset[type]] = {
    Joined: frozenset({Silent, Left}), Silent: frozenset({Joined, Left}), Left: frozenset()}


@dataclass(frozen=True)
class RunMade:
    pass


@dataclass(frozen=True)
class RunActive:
    pass


@dataclass(frozen=True)
class RunDraining:
    why: str


@dataclass(frozen=True)
class RunStopping:
    why: str
    drained_why: str


@dataclass(frozen=True)
class RunFinished:
    result: dict
    drained_why: str | None = None
    stopped_why: str | None = None


RunState = RunMade | RunActive | RunDraining | RunStopping | RunFinished
RUN_NEXT: dict[type, frozenset[type]] = {
    RunMade: frozenset({RunActive, RunDraining, RunStopping, RunFinished}),
    RunActive: frozenset({RunDraining, RunStopping, RunFinished}),
    RunDraining: frozenset({RunStopping, RunFinished}),
    RunStopping: frozenset({RunFinished}),
    RunFinished: frozenset(),
}


def _to_stderr(text: str) -> None:
    print(f"rtb run: {text}", file=sys.stderr, flush=True)


def _raise_fd_limit(target: int = 65536) -> None:
    """Best-effort raise of soft RLIMIT_NOFILE so high-concurrency runs don't hit Linux's default 1024 FD cap."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = min(target, hard) if hard != resource.RLIM_INFINITY else target
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, OSError, ValueError):
        pass


def _adaptive_cache_dir() -> Path:
    from ..core.paths import cache_dir

    return cache_dir("adaptive")


def solver_of(given, bench: B.Bench, *, dev: bool = False):
    """The run's solver (the module's text): a `Solver`, or the house's level, a text; None where none is given and
    the file names none. Accepts built-in configurations (`claude-code`, `codex`, `policy://HOST:PORT`, or a local
    path with `dev=True`), a solver's fields dict, an image's name, or `house[:LEVEL]`. One given in the file's
    solver's place replaces it whole, and is refused where that would leave out what the file's solver names
    (`_left_out`)."""
    from ..box import presets
    from ..box.solver import Solver
    from ..core.runner import HOUSE_LEVELS

    if given is not None and isinstance(bench.solver, dict) and (left := _left_out(given, bench.solver)):
        raise ValueError(f"a solver given in the file's solver's place replaces it whole, and would leave out its "
                         f"{' and '.join(left)}: name the image in the file's `solver:` instead, or give its secrets "
                         "and logins again (`--secret`, `--login`)")
    given = bench.solver if given is None else given
    if given is None or isinstance(given, Solver):
        return given
    if isinstance(given, dict):
        if "preset" in given or given.get("dev"):
            spec = given.get("preset") or given.get("image") or ""
            resolved = presets.resolve(spec, secrets=given.get("secrets") or (), logins=given.get("logins") or (),
                                       env=given.get("env"), share=given.get("share"),
                                       dev=bool(given.get("dev") or dev))
            if resolved is not None:
                return resolved
        return Solver.of({"name": given.get("name") or given.get("image") or "solver", **given})
    if isinstance(given, str):
        word, _, level = given.partition(":")
        if word == B.HOUSE:
            if dev:
                raise ValueError("--dev mounts a local solver folder or script, not the house")
            if (level or B.REFERENCE) not in HOUSE_LEVELS:
                raise ValueError(f"the house has no level {level!r}: its levels are {sorted(HOUSE_LEVELS)}")
            return level or B.REFERENCE
        if (resolved := presets.resolve(given, dev=dev)) is not None:
            return resolved
        return Solver.of({"name": given, "image": given})
    raise ValueError(f"a solver is its fields, `claude-code`, `codex`, `policy://HOST:PORT`, a `--dev` path, an "
                     f"image's name or `house[:LEVEL]`, not {given!r}")


def _left_out(given, files: dict) -> list[str]:
    """What of the file's solver (`files`) a solver given in its place would leave out in silence: each of its secrets,
    logins and env that `given` (an image's name, or the fields `--secret` and `--login` give) does not name again. The
    house needs none of them, and a `Solver` is its caller's, whole. Until 2 December 2026 they were dropped: an agent
    ran with no key and no login, and with its spend cap at its own default (the review's A-M)."""
    if not isinstance(given, (str, dict)) or isinstance(given, str) and given.partition(":")[0] == B.HOUSE:
        return []
    again = given if isinstance(given, dict) else {}
    left = [f"{key} {missing}" for key in ("secrets", "logins")
            if (missing := [name for name in files.get(key) or () if name not in (again.get(key) or ())])]
    if files.get("env") and not again.get("env"):
        left.append(f"env {sorted(files['env'])}")
    return left


class Run:
    """A run (the module's text), from `start` to `finish`: `passed`, `code`, `trials` and `report()` once it is
    over."""

    def __init__(self, bench: B.Bench, *, solver=None, dev: bool = False, on=None, out: Path | None = None,
                 say: Callable[[str], None] = _to_stderr, transport: Ssh | None = None,
                 resume: bool = False, listen: str | None = None, token: str | None = None,
                 stop_on_void: bool = False, per_host: int | None = None,
                 check_record: Callable[[B.Planned, Path], str | None] | None = None):
        from ..box.solver import Solver

        self.bench, self.say, self.transport = bench, say, transport or Ssh()
        self.resume_mode = bool(resume)
        if per_host is not None and per_host < 1:
            raise Refused("per-host trial limit must be positive")
        self.check_record = check_record
        self.stop_on_void = stop_on_void
        self.listen_addr = listen
        self.http_token = token
        self._http_server = None
        try:
            self.solver = solver_of(solver, bench, dev=dev)
            self.planned = B.plan(bench, solver=self.solver if isinstance(self.solver, str) else B.SOLVER)
            self.hosts = hosts_from(on)
        except ValueError as e:
            raise Refused(str(e)) from None
        if self.solver is None and any(p == B.SOLVER for t in self.planned for _, p in t.players):
            raise Refused(f"{bench.name} has trials a solver plays, and names none: give its `solver:`, or one in its "
                          "place (`--solver IMAGE|claude-code|codex|policy://HOST:PORT|./dir --dev|house`)")
        self.boxed = isinstance(self.solver, Solver)
        if self.boxed and self.solver.mount and any(not h.here for h in self.hosts):
            raise Refused("--dev mounts a local solver directory from this machine and runs on `here` alone (build a "
                          "Docker image to run across remote hosts)")
        self.images = image_ids([self.solver.image]) if self.boxed and self.solver.image else {}
        if missing := [image for image, id_ in self.images.items() if id_ is None]:
            raise Refused(f"the solver's image {', '.join(missing)} is not on this machine: build or pull it here")
        if self.boxed:
            from ..box.solver import command_of

            try:
                command_of(self.solver)  # its own, or its image's: one with neither would fail every trial
            except RuntimeError as e:
                raise Refused(str(e)) from None
        self.id = uuid.uuid4().hex[:8]
        self.folder = (out or RUNS / f"{bench.name}-{time.strftime('%Y%m%d-%H%M%S')}").resolve()
        if not self.resume_mode:
            if self.folder.exists() and (not self.folder.is_dir() or any(self.folder.iterdir())):
                raise Refused(f"{self.folder} is not an empty folder: a run writes a folder of its own "
                              "(pass `--resume` to resume an interrupted or quota-paused run)")
        else:
            if not (self.folder / "run.json").is_file():
                raise Refused(f"--resume requires an existing run folder containing run.json: {self.folder}")
        self.tree = tree_fingerprint()
        self.input_digest = self._input_digest()
        self.lock = threading.RLock()
        self.machines: dict[str, MachineState] = {}
        self.heard: dict[str, float] = {}
        self._machine_sessions: dict[str, str] = {}
        self._machine_conn: dict[str, object] = {}  # latest active control connection token per machine
        self._machine_demand: dict[str, tuple[int, float]] = {}  # machine -> (total_cap, seen_at)
        self._kept_tries: set[tuple[str, int]] = set()  # idempotent give deduplication
        self._in_flight_gives: set[tuple[str, int]] = set()  # prevents concurrent duplicate give double-accounting
        self.never: dict[tuple, dict[str, str]] = {}  # each kind some machine could never hold: by machine, why
        self.kinds: dict[str, tuple] = {}  # each kind by its key on the wire
        self.records: dict[str, dict] = {}
        self.phase: RunState = RunMade()
        self.spent = 0.0
        self.giving = 0  # gives under way: the run is not over while a try's folder is coming or being put in place
        self.interrupts = 0  # Ctrl-Cs: the first drains the run, the next stops it
        self.over = threading.Event()
        self.dirty = True
        self.began = time.monotonic()
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.host_health = HostHealth()
        self._bulkhead, self._bulkhead_unbounded = self._compute_bulkhead()
        self.bulkheads = self._make_bulkheads()
        initial_states = self._not_run()
        if self.resume_mode:
            initial_states = self._load_resume_states(initial_states)
        self.queue = Queue(self.planned, told=self._told, states=initial_states,
                           per_host=per_host, stop_on_void=stop_on_void)
        self.server: socket.socket | None = None
        self.procs: dict[str, subprocess.Popen] = {}
        self.here: Machine | None = None
        self.here_thread: threading.Thread | None = None

    def _compute_bulkhead(self) -> tuple[str, bool]:
        """Determine the global external-dependency bulkhead key and whether it is unbounded (`house`/offline)."""
        if not self.boxed:
            return "unbounded:house", True
        way = self.solver.way_out
        if not way.internet and not way.reach:
            return f"unbounded:{self.solver.name}", True
        if self.solver.name.startswith("policy:"):
            return self.solver.name, False
        creds = sorted([*self.solver.secrets, *self.solver.logins])
        suffix = ":" + "+".join(creds) if creds else ""
        return f"solver:{self.solver.name}{suffix}", False

    def _make_bulkheads(self) -> BulkheadRegistry:
        use_cache = os.environ.get("RTB_ADAPTIVE_PRIORS", "1").strip().lower() not in ("0", "false", "no", "off")
        prior_store = PriorStore(_adaptive_cache_dir() / "priors.json") if use_cache else None
        shared_board = SharedThrottleBoard(_adaptive_cache_dir() / "throttle.json") if use_cache else None

        def _cfg(_key: str, unbounded: bool, prior: float | None) -> AdaptiveConfig:
            base = AdaptiveConfig.from_env(unbounded=unbounded, prior_w_max=prior)
            # Scale launch pacing proportionally when RENEW_S is shortened (e.g. fast in-process tests)
            pace_ramp = min(base.pace_ramp_s, wire.RENEW_S * 0.3)
            pace_steady = min(base.pace_steady_s, wire.RENEW_S * 0.07)
            return AdaptiveConfig(
                **{**base.__dict__, "pace_ramp_s": pace_ramp, "pace_steady_s": pace_steady}
            )

        return BulkheadRegistry(config_factory=_cfg, prior_store=prior_store, shared_board=shared_board)

    def _input_digest(self) -> str:
        """Pin the inputs a bench file only names, once before the first trial. Store no credentials."""
        from ..core.case_arg import CaseArg, path_digest

        self.case_ids, self.case_digests = {}, {}
        for name, robot in sorted({(t.case, t.robot) for t in self.planned}):
            self.case_ids[name], self.case_digests[name, robot] = CaseArg.from_root(name).identity(robot=robot)
        inputs = {
            "cases": [(name, robot, digest) for (name, robot), digest in self.case_digests.items()],
            "solver": _fields(self.solver) if self.boxed else self.solver,
            "images": self.images,
            "mount": path_digest(Path(self.solver.mount)) if self.boxed and self.solver.mount else None,
        }
        return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()

    def _ineligible(self, trial: B.Planned, record: dict) -> str | None:
        """Never count a development clock or a conflicting player, including in a resumed run."""
        result = record.get("result") or {}
        sides = record.get("sides") or {}
        if not isinstance(result, dict) or not isinstance(sides, dict) or not isinstance(result.get("sides") or {}, dict):
            return "worker reported a malformed trial result"
        http = record.get("transport") == "http"
        identity = {"case": self.case_ids[trial.case], "seed": trial.seed}
        if not trial.roster and not Path(trial.robot).is_absolute():
            identity["robot"] = trial.robot
        if "trial" in record and record["trial"] != trial.said():
            return "worker reported a different trial plan"
        custom = trial.limit_override_s is not None or trial.time_scale is not None
        if custom and "limit_s" not in result:
            return "worker did not report the requested time limit"
        if custom and len(trial.task_limits_s) > 1:
            tasks = result.get("tasks")
            # A safety stop can leave a prefix. Equal totals alone cannot verify unequal assignment budgets.
            if not isinstance(tasks, list) or not tasks or len(tasks) > len(trial.task_limits_s) or any(
                not isinstance(t, dict) or type(t.get("limit_s")) not in (int, float) or t["limit_s"] != expected
                for t, expected in zip(tasks, trial.task_limits_s)
            ):
                return "worker did not use the requested task time limit"
        has_clock = False
        for block in (record, result, *sides.values(), *(result.get("sides") or {}).values()):
            if not isinstance(block, dict):
                return "worker reported a malformed side result"
            if "limit_s" in block and (type(block["limit_s"]) not in (int, float) or block["limit_s"] != trial.limit_s):
                return "worker reported a different time limit"
            for field, wanted in identity.items():
                if field in block and (type(block[field]) is not type(wanted) or block[field] != wanted):
                    return f"worker reported a different {field}"
            score = block.get("score")
            if score is not None:
                value = score.get("value") if isinstance(score, dict) else score
                if type(value) not in (int, float) or not 0 <= value <= 1:
                    return "worker reported an invalid score"
            winner_score = block.get("winner_score")
            if winner_score is not None and (type(winner_score) not in (int, float) or not 0 <= winner_score <= 1
                                             or not trial.match or block.get("outcome") in (None, "draw")):
                return "worker reported an invalid winner score"
            if block.get("leaderboard_eligible") is False:
                return "worker marked this trial ineligible for real-time scores"
            if block.get("unsealed") and not (self.boxed and self.solver.unsealed):
                return "worker reported an unboxed result for a boxed run"
            clock = block.get("clock")
            for mode in (block.get("clock_mode"), clock.get("mode") if isinstance(clock, dict) else clock):
                if mode is not None and mode not in ("real", "realtime"):
                    return f"expected a real-time trial, received clock {mode!r}"
                if mode is not None and (block is record or block is result):
                    has_clock = True
        if http and not has_clock:
            return "HTTP worker did not report the trial clock"
        if record.get("void") or void_of(record):
            return "worker reported a void trial"
        if trial.roster:
            entities = set(dict(trial.players))
            if set(sides) != entities or set(result.get("sides") or {}) != entities:
                return "worker did not report exactly the requested roster"
            for (side, _), kit in zip(trial.players, trial.roster, strict=True):
                for block in (sides[side], result["sides"][side]):
                    if block.get("valid") is False:
                        return f"worker reported an invalid result for {side}"
                    if not Path(kit).is_absolute() and block.get("robot", kit) != kit:
                        return f"worker reported a different robot for {side}"
            if bool(record.get("match")) != trial.match:
                return "worker reported different roster scoring"
            if trial.match and not result.get("outcome"):
                return "worker did not report a roster outcome"
            if not trial.match and not isinstance(result.get("success"), bool):
                return "worker did not report a shared roster verdict"
        if http and not trial.match and (result.get("status", "ok") != "ok"
                                        or not isinstance(result.get("success"), bool)):
            return "HTTP worker did not report a judged result"
        if http and not identity.keys() <= result.keys():
            return "HTTP worker did not report the trial identity"
        for side, player in trial.players:
            expected = self._name() if player == B.SOLVER else player
            reported = sides.get(side, {}) if trial.is_multi_robot else record
            if (http or trial.roster) and not reported.get("player"):
                return f"worker did not report a player for {side}"
            if reported.get("player") is not None and reported["player"] != expected:
                return f"worker reported a different player for {side} than the run requested"
        return None

    def _load_resume_states(self, initial: dict[str, State]) -> dict[str, State]:
        """Reload completed valid trials and prior spend from `self.folder / run.json` for `--resume`."""
        from ..record import RESULT

        meta = json.loads((self.folder / "run.json").read_text(encoding="utf-8"))
        # Check the entire plan before touching any previous trial directory.
        for label, previous, current in (
            ("bench hash", (meta.get("bench") or {}).get("hash"), self.bench.hash),
            ("solver", meta.get("solver"), self._name()),
            ("RTB tree", (meta.get("rtb") or {}).get("tree"), self.tree),
            ("trial plan", meta.get("plan"), [t.said() for t in self.planned]),
            ("case, robot or solver inputs", meta.get("input_digest"), self.input_digest),
        ):
            if previous != current:
                reason = "missing from run.json" if previous is None else "changed"
                raise Refused(f"cannot resume {self.folder}: {label} {reason}. Restore the original inputs "
                              "or start a new run in another directory.")
        if meta.get("run"):
            self.id = str(meta["run"])
        restored = dict(initial)

        voids_dir = self.folder / "voids"
        costs: dict[str, float] = {}

        def account(folder: Path, attempt: dict, amount: float | None) -> None:
            if not amount:
                return
            ident = attempt.get("attempt_id")
            if not isinstance(ident, str) or not ident:
                raise Refused(f"cannot resume {folder}: reported spend has no attempt id")
            if costs.setdefault(ident, amount) != amount:
                raise Refused(f"cannot resume {folder}: conflicting costs for attempt {ident}")

        def saved(folder: Path) -> dict:
            try:
                rec = json.loads((folder / RESULT).read_bytes())
            except (FileNotFoundError, ValueError):
                return {}
            if not isinstance(rec, dict):
                return {}
            # Each attempt may appear in both a summary and its own directory.
            for prior in rec.get("void_tries") or ():
                account(folder, prior, prior.get("cost_usd"))
            account(folder, rec, R.measured_usd(rec))
            return rec

        stale = []
        resumed_done = 0
        for trial in self.planned:
            folder = self.folder / trial.id
            if trial.id in restored or not folder.is_dir():
                continue
            rec = saved(folder)
            if rec.get("valid") and void_of(rec) is None:
                if why := self._ineligible(trial, rec):
                    raise Refused(f"cannot resume {self.folder}: {trial.id}: {why}. Start a new run in another directory.")
                restored[trial.id] = Done(rec)
                self.records[trial.id] = rec
                resumed_done += 1
            else:
                stale.append(folder)

        if voids_dir.is_dir():
            for folder in voids_dir.iterdir():
                if folder.is_dir():
                    saved(folder)
        self.spent = sum(costs.values())

        # Validate everything before moving any evidence. A same-filesystem rename
        # leaves the retry's canonical path free even if the old record was torn.
        if stale:
            voids_dir.mkdir(exist_ok=True)
            for folder in stale:
                folder.rename(voids_dir / f"{folder.name}.resume-{uuid.uuid4().hex}")
        self.say(f"resuming run {self.id} from {self.folder}: {resumed_done} completed trial(s) kept, "
                 f"{len(self.planned) - len(restored)} remaining (prior spend ${self.spent:.4g})")
        return restored

    def _run_to(self, new: RunState) -> None:
        with self.lock:
            if type(new) not in RUN_NEXT[type(self.phase)]:
                raise no_move("Run", self.phase, new)
            self.phase = new

    @property
    def drained(self) -> str | None:
        p = self.phase
        if isinstance(p, RunDraining):
            return p.why
        if isinstance(p, RunStopping):
            return p.drained_why
        if isinstance(p, RunFinished):
            return p.drained_why
        return None

    @property
    def stopped(self) -> str | None:
        p = self.phase
        if isinstance(p, RunStopping):
            return p.why
        if isinstance(p, RunFinished):
            return p.stopped_why
        return None

    @property
    def result(self) -> dict | None:
        return self.phase.result if isinstance(self.phase, RunFinished) else None

    # ------------------------------------------------------------------------------------------------- its start
    def _not_run(self) -> dict[str, State]:
        """Preserve unsupported trials as unjudged, separately from robots unable to attempt a task."""
        from ..core.case import load_case
        from ..core.case_arg import CaseArg
        from ..core.pairs import case_for, na_result
        from ..trial.play import not_run

        out = {}
        for trial in self.planned:
            if trial.worker_limitation:
                out[trial.id] = Skipped(trial.worker_limitation)
            elif trial.na:
                case = load_case(CaseArg.from_root(trial.case).source)
                robot = case.kit if trial.roster else trial.robot
                body = case.sides()[0] if case.match is not None else case_for(case, robot)
                record = not_run(self._name(), na_result(body, robot, trial.seed, sealed=True))
                out[trial.id] = Done({**record, "trial": trial.said(), "try": 0})
        return out

    def _name(self) -> str:
        return self.solver.name if self.boxed else f"{B.HOUSE}:{self.solver}" if self.solver else B.HOUSE

    def plan_for_machines(self, *, include_secrets: bool = True) -> dict:
        """What every trial of the run shares, as its machines are told it (wire.py)."""
        from ..core.case_arg import CaseArg

        planned = [t for t in self.planned if not t.na and not t.worker_limitation]
        playable = {(t.case, t.robot) for t in planned}
        robots = {kit for t in planned for kit in t.kits}
        external = {}
        for key in sorted({t.case for t in planned}):
            arg = CaseArg.from_root(key)
            if not arg.in_repository:
                external[key] = {"name": arg.source.name, "digest": arg.digest(),
                                 "text": arg.source.read_text(encoding="utf-8")}
        return {"id": self.id, "bench": {"name": self.bench.name, "hash": self.bench.hash},
                "case_digests": [[name, robot, self.case_digests[name, robot]] for name, robot in sorted(playable)],
                "solver": _fields(self.solver) if self.boxed else None,
                "house": None if self.boxed else self.solver,
                "secrets": {name: os.environ[name] for name in self.solver.secrets}
                if self.boxed and include_secrets else {},
                "camera": False if self.bench.conditions.cameras is False else None, "images": self.images,
                "robots": sorted(robots), "worlds": self.worlds(),
                **({"stop_on_void": True} if self.stop_on_void else {}),
                **({"external_cases": external} if external else {})}

    def worlds(self) -> list[str]:
        """The worlds the run's trials are played in: a machine needs their cameras' models alone."""
        from ..core.case import load_case
        from ..core.case_arg import CaseArg

        return sorted({load_case(CaseArg.from_root(case).source).sides()[0].world
                       for case in {t.case for t in self.planned if not t.na and not t.worker_limitation}})

    def _send_plan(self, line: wire.Line, *, remote: bool) -> None:
        """Send external cases, declared siblings and imported robot overrides over the framed file channel."""
        from ..core.case_arg import CaseArg, path_digest
        from ..core.categories import _imported_robot_dir
        from ..kits import is_kit

        plan = self.plan_for_machines()
        external = plan.get("external_cases", {})
        robots = {r: pkg for r in plan["robots"]
                  if not is_kit(r) and (pkg := _imported_robot_dir(r, external_only=True)) is not None}
        if not remote or not (external or robots):
            line.send({"plan": plan})
            return
        ignore = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".ruff_cache")
        with tempfile.TemporaryDirectory(prefix="rtb-cases-") as tmp:
            root = Path(tmp)
            paths = {}
            for index, key in enumerate(external):
                arg = CaseArg.from_root(key)
                # Equal YAML can name different dependencies in different directories.
                folder = root / str(index)
                folder.mkdir()
                paths[key] = f"{index}/{arg.source.name}"
                shutil.copyfile(arg.source, root / paths[key])
                for source, rel in arg.relative_deps():
                    if source == arg.source.parent:
                        raise Refused(f"{arg.source.name} references its entire containing directory")
                    dest = folder / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if source.is_dir():
                        shutil.copytree(source, dest, symlinks=True, dirs_exist_ok=True, ignore=ignore)
                    else:
                        shutil.copyfile(source, dest)
                    if str(source) in plan["robots"] or str(source) in plan["worlds"]:
                        paths[str(source)] = dest.relative_to(root).as_posix()
            for index, (robot, source) in enumerate(robots.items()):
                if robot not in paths:
                    paths[robot] = f"robots/{index}/{source.name}"
                    shutil.copytree(source, root / paths[robot], symlinks=True, ignore=ignore)
            if any(p.is_symlink() for p in root.rglob("*")):
                raise Refused("external packages must contain regular files and directories")
            plan.pop("external_cases", None)
            plan["content"] = {"hash": path_digest(root), "paths": paths}
            line.send({"plan": plan})
            wire.send_folder(line, root)

    def start(self) -> None:
        """The run's folder, its socket, and its machines started."""
        with self.lock:
            if not isinstance(self.phase, RunMade):
                raise refused("Run", "start", self.phase)
        _raise_fd_limit()
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "voids").mkdir(exist_ok=True)
        (self.folder / ".playing").mkdir(exist_ok=True)
        self._budget()  # prior attempts may have spent the budget before this restart
        self._write_run()
        if self.drained:
            return
        self.address = wire.socket_folder() / "run.sock"
        self.server = wire.bind(self.address)
        threading.Thread(target=self._accept, name="rtb-run-accept", daemon=True).start()
        if self.listen_addr:
            from .http_worker import RunHttpBridge

            host_part, _, port_part = self.listen_addr.rpartition(":")
            http_host = host_part or "0.0.0.0"
            http_port = int(port_part) if port_part else 0
            self._http_server = RunHttpBridge(self, host=http_host, port=http_port, token=self.http_token)
            url = self._http_server.start()
            self.say(f"HTTP fleet endpoint listening at {url} (join_http_fleet requires a real-time executor)")
        try:
            skipped_hosts = ready(self.hosts, self.images, self.say, self.transport) or []
        except ValueError as e:
            if self._http_server is not None:
                self._http_server.close()
                self._http_server = None
            self.server.close()
            raise Refused(str(e)) from None
        if skipped_hosts:
            self.hosts = [h for h in self.hosts if h.name not in set(skipped_hosts)]
        self._run_to(RunActive())
        for host in self.hosts:
            if host.here:
                self.here = Machine(self.address, into=self.folder / ".playing", own=True,
                                    say=lambda text: self.say(f"here: {text}"))
                self.here_thread = threading.Thread(target=self.here.take, name="rtb-run-here", daemon=True)
                self.here_thread.start()
            else:
                self.procs[host.name] = self.transport.join(host, self.address, self.id,
                                                            self.folder / "machines" / f"{host.name}.log")
        threading.Thread(target=self._look, name="rtb-run-look", daemon=True).start()
        self._check_over()
        n = len(self.planned)
        self.say(f"{n} trial{'' if n == 1 else 's'} of {self.bench.name} on {', '.join(h.name for h in self.hosts)}; "
                 f"its folder is {self.folder}")

    # ----------------------------------------------------------------------------------------------- its machines
    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:  # closed: the run is over
                return
            threading.Thread(target=self._serve, args=(wire.Line(conn),), daemon=True).start()

    def _serve(self, line: wire.Line) -> None:
        try:
            first = line.receive(30.0)
            if first.get("op") == "join":
                self._machine(line, first)
            elif first.get("op") == "give":
                self._give(line, first)
            else:
                line.send({"refused": f"no op {first.get('op')!r}: a line opens with `join` or `give`"})
        except (wire.Closed, OSError, TimeoutError, ValueError, KeyError) as e:
            try:
                line.send({"refused": f"{type(e).__name__}: {e}"})
            except OSError:
                pass
        finally:
            line.close()

    def _machine_to(self, name: str, new: MachineState) -> None:
        with self.lock:
            old = self.machines.get(name)
            if old is not None and type(new) not in MACHINE_NEXT[type(old)]:
                raise no_move(f"machine {name}", old, new)
            self.machines[name] = new
            self.dirty = True
        if isinstance(new, Left):
            self.queue.lose(name, new.why)
            self.say(f"{name} left: {new.why}")

    def _machine(self, line: wire.Line, hello: dict) -> None:
        name = str(hello.get("machine"))
        session = str(hello.get("session") or "")
        is_reconnect = bool(hello.get("reconnect"))
        conn_token = object()
        with self.lock:
            existing_state = self.machines.get(name)
            same_session = bool(session) and self._machine_sessions.get(name) == session
            can_resume_line = is_reconnect and same_session and existing_state is not None and not isinstance(existing_state, Left)
            refused = ("the run is over" if self.over.is_set() else
                       f"its checkout holds other code ({hello.get('tree')}) than the run's ({self.tree}): check out "
                       "the same tree there, every file as it is here" if hello.get("tree") != self.tree else
                       f"a machine named {name} has joined the run already" if (name in self.machines and not can_resume_line) else None)
            if not refused:
                if session:
                    self._machine_sessions[name] = session
                self._machine_conn[name] = conn_token
        if refused:
            line.send({"refused": refused})
            return
        if can_resume_line:
            with self.lock:
                self.heard[name] = time.monotonic()
                if isinstance(self.machines.get(name), Silent):
                    self._machine_to(name, Joined(time.monotonic()))
                self.dirty = True
            self.queue.renew(name)
            self.say(f"{name} reconnected")
            line.send({"reconnected": True, "plan": self.plan_for_machines()})
        else:
            self._send_plan(line, remote=bool(hello.get("stage_external")))
            fit = line.receive(FIT_S)
            if fit.get("say") != "fit":
                self.say(f"{name} cannot take this run's trials: {fit.get('why')}")
                self._machine_to(name, Left(f"unfit: {fit.get('why')}"))
                return
            self._machine_to(name, Joined(time.monotonic()))
            with self.lock:
                self.heard[name] = time.monotonic()
                self.queue.join(name)
            self.say(f"{name} joined")
            line.send({"fit": True})
        reconnect_grace = float(hello.get("reconnect_s") or 0.0)
        try:
            while True:
                said = line.receive(LEASE_S * 2)
                with self.lock:
                    state = self.machines.get(name)
                    if isinstance(state, Left):
                        line.send({"refused": f"it left the run: {state.why}"})
                        return
                    self.heard[name] = time.monotonic()
                    if isinstance(state, Silent):
                        self._machine_to(name, Joined(time.monotonic()))
                self.queue.renew(name)
                if said.get("say") == "bye":
                    line.send({"bye": True})
                    self._machine_to(name, Left("it said bye"))
                    return
                line.send(self._answer(name, said))
        except (wire.Closed, OSError, TimeoutError) as e:
            drop_msg: str | None = None
            mark_left = False
            with self.lock:
                if self._machine_conn.get(name) is not conn_token:
                    return  # a newer reconnect superseded this stale socket
                state = self.machines.get(name)
                gone = not isinstance(state, Left)
                if gone and reconnect_grace > 0.0 and not self.over.is_set():
                    if not isinstance(state, Silent):
                        self._machine_to(name, Silent(time.monotonic()))
                    drop_msg = (
                        f"{name} line dropped ({type(e).__name__}): awaiting reconnect "
                        f"up to {min(reconnect_grace, LEASE_S):g}s"
                    )
                elif gone:
                    mark_left = True
            if drop_msg is not None:
                self.say(drop_msg)
                return
            if mark_left:
                self._machine_to(name, Left(f"its line closed ({type(e).__name__})"))

    def _limiter(self):
        return self.bulkheads.get(self._bulkhead, unbounded=self._bulkhead_unbounded)

    def _handle_signals(self, name: str, items: list[dict]) -> dict:
        """Apply live mid-trial upstream telemetry from `name` directly to the global bulkhead limiter."""
        lim = self._limiter()
        now = time.monotonic()
        in_flight = self.queue.in_flight_count()
        for raw in items or ():
            kind = str(raw.get("kind") or "")
            retry_after = raw.get("retry_after_s")
            retry_after_f = float(retry_after) if retry_after is not None else None
            detail = str(raw.get("detail") or kind)[:160]
            # Anti-cheat: untrusted solver task_channel signals may never trigger a run-wide fatal circuit break
            from_solver = str(raw.get("source") or "") == "task_channel"
            fatal = bool(raw.get("fatal", False)) and not from_solver
            if kind == "turn_healthy":
                lim.note_progress(in_flight, now, weight=0.5)
            elif (fatal or kind in ("quota_exhausted", "auth_error")) and not from_solver:
                lim.note_fatal(now, reason=f"{kind} on {name}: {detail}", retry_after_s=retry_after_f)
                self._check_fatal_circuit()
            elif kind in ("rate_limit", "overloaded", "transient_network"):
                res = lim.note_congestion(in_flight, now, retry_after_s=retry_after_f, reason=f"{kind}: {detail}")
                if res.get("fatal"):
                    self._check_fatal_circuit()
                elif res.get("cut"):
                    cool = max(0.0, res["resume_at"] - now)
                    self.bulkheads.publish_shared(self._bulkhead, cool, reason=kind)
                    self.say(f"adaptive throttle ({self._bulkhead}): {kind} on {name} -> limit={res['limit']}, "
                             f"cooldown {cool:.1f}s")
                self.dirty = True
        _, _, wait_s = lim.can_acquire(in_flight, now)
        return {"heard": True, "drain": bool(self.drained), "wait_s": round(wait_s, 2) if math.isfinite(wait_s) else 0.0}

    def _check_fatal_circuit(self) -> None:
        if (hit := self.bulkheads.any_fatal()) is not None and not self.drained:
            key, why = hit
            self.drain(f"upstream {key} unavailable ({why}); resume later with: rtb run --resume {self.folder}")

    def _fair_grant(self, name: str, wanted_total: int, now: float) -> tuple[int | None, float]:
        """Compute how many trials `name` may lease right now combining global `AdaptiveLimiter`, host quarantine,
        and multi-host proportional fair share."""
        running_h = len(self.queue.held_by(name))
        # Record this host's demand BEFORE rate-limit / quarantine returns so waiting peers stay visible to
        # proportional fair share instead of being starved out whenever another host polls first.
        with self.lock:
            self._machine_demand[name] = (running_h + wanted_total, now)
        host_cap, _host_why = self.host_health.lease_cap(name, running_h, now)
        if host_cap == 0:
            return 0, 1.0

        lim = self._limiter()
        in_flight = self.queue.in_flight_count()
        self.bulkheads.sync_shared(self._bulkhead, in_flight)
        if lim.fatal_reason is not None:
            self._check_fatal_circuit()
            return 0, 0.0

        ok, _why, wait_s = lim.can_acquire(in_flight, now)
        if not ok:
            return 0, wait_s

        avail = lim.available_slots(in_flight, now)
        if host_cap is not None:
            avail = min(avail, host_cap)

        w_lim = lim.effective_limit(in_flight, now)
        with self.lock:
            recent_cutoff = now - max(2.0 * wire.RENEW_S, 1.0)
            active = {
                m: cap for m, (cap, seen) in self._machine_demand.items()
                if seen >= recent_cutoff and cap > 0 and not isinstance(self.machines.get(m), Left)
            }
            # Include freshly-joined peers (within one renew cycle of `Joined`) that have not sent their first
            # `lease` yet, so the first machine to poll at t=0 cannot grab all global slots before peers probe room.
            join_cutoff = now - max(wire.RENEW_S, 1.0)
            for m, st in self.machines.items():
                if m not in self._machine_demand and isinstance(st, Joined) and st.at >= join_cutoff:
                    active[m] = max(1, running_h + wanted_total)

        # Multi-host proportional fair share when aggregate demand exceeds global adaptive limit
        if w_lim is not None and len(active) > 1 and sum(active.values()) > w_lim:
            weights = {m: max(0.0, cap * self.host_health.health_weight(m, now)) for m, cap in active.items()}
            total_w = sum(weights.values())
            if total_w > 0 and weights.get(name, 0.0) > 0:
                target_h = max(1, int(math.floor(w_lim * weights[name] / total_w)))
                fair = max(0, target_h - running_h)
                # Work-stealing: if we have spare global slots and no healthy peer is starved below 1, take 1
                if fair == 0 and avail > 0 and all(
                    len(self.queue.held_by(m)) >= 1 for m in active if m != name and weights.get(m, 0.0) > 0
                ):
                    fair = 1
                avail = min(avail, fair)
        return avail, 0.0

    def _stop_for_void(self, name: str, trial: str, n: int, failure: str) -> None:
        """A stale worker or a superseded attempt cannot stop another machine's trial."""
        with self.lock:
            if not self.stopped and self.queue.holds_try(name, trial, n):
                self.stop(f"{trial} (try {n}) on {name} void: {failure}")

    def _answer(self, name: str, said: dict) -> dict:
        if self.stop_on_void and isinstance(notice := said.get("world_void"), dict):
            trial, attempt = notice.get("trial"), notice.get("try")
            if isinstance(trial, str) and type(attempt) is int and isinstance(notice.get("failure"), str):
                self._stop_for_void(name, trial, attempt, notice["failure"])
        say = said.get("say")
        if say == "signal":
            return self._handle_signals(name, said.get("signals") or [])
        if say == "waiting":
            for trial_id in self.queue.unplayed(name, set(said.get("running") or ()),
                                                "it plays the trial no more, and its record never came"):
                self.say(f"{trial_id}: {name} plays it no more and gave no record: it is played again")
            now = time.monotonic()
            waiting = [] if self.drained or self.stopped else self.queue.waiting(name, now)
            kinds = []
            with self.lock:
                for kind, n, first in waiting:
                    key = json.dumps([kind[0], kind[1], list(kind[2])])
                    self.kinds[key] = kind
                    kinds.append({"kind": key, "count": n, "trial": first.said()})
            lim = self._limiter()
            _, _, lim_wait = lim.can_acquire(self.queue.in_flight_count(), now)
            q_wait = self.queue.next_ready_in(now)
            hint_wait = min(
                (w for w in (lim_wait if math.isfinite(lim_wait) and lim_wait > 0 else None,
                             q_wait if q_wait is not None and q_wait > 0 else None) if w is not None),
                default=0.0,
            )
            return {"waiting": kinds, "yours": self.queue.held_by(name), "drain": bool(self.drained),
                    "stop": bool(self.stopped), "over": self.queue.over(),
                    **({"wait_s": round(hint_wait, 2)} if hint_wait > 0 else {})}
        if say == "lease":
            with self.lock:
                kinds_snap = dict(self.kinds)
            for key, why in (said.get("never") or {}).items():
                if key in kinds_snap:
                    self._never(name, kinds_snap[key], why)
            if self.drained or self.stopped:
                return {"leased": []}
            now = time.monotonic()
            wanted = {kinds_snap[key]: int(n) for key, n in (said.get("want") or {}).items() if key in kinds_snap}
            want_total = sum(max(0, n) for n in wanted.values())
            if want_total <= 0:
                return {"leased": []}
            max_total, wait_s = self._fair_grant(name, want_total, now)
            if max_total is not None and max_total <= 0:
                return {"leased": [], **({"wait_s": round(wait_s, 2)} if wait_s > 0 else {})}
            prefer = [kinds_snap[k] for k in (said.get("warm") or ()) if k in kinds_snap]
            leased = self.queue.lease(name, wanted, now, prefer_kinds=prefer, max_total=max_total)
            lim = self._limiter()
            for trial, n in leased:
                lim.note_launch(now)
                self.host_health.note_launch(name)
                self.say(f"{trial.id} (try {n}) to {name}")
            return {"leased": [{**trial.said(), "kind": json.dumps([trial.kind[0], trial.kind[1], list(trial.kind[2])]),
                                "try": n} for trial, n in leased]}
        if say == "alive":  # it asks its keeper for room: the line itself renewed its leases
            return {"heard": True, **({"stop": True} if self.stopped else {})}
        return {"refused": f"no word {say!r}"}

    def _never(self, name: str, kind: tuple, why: str) -> None:
        """`name` could never hold a trial of `kind`: where no joined machine could, its trials are given up."""
        note: str | None = None
        with self.lock:
            self.never.setdefault(kind, {})[name] = why
            joined = [m for m, state in self.machines.items() if not isinstance(state, Left)]
            if joined and all(m in self.never[kind] for m in joined):
                said = "; ".join(f"{m}: {self.never[kind][m]}" for m in joined)
                skipped = self.queue.skip(kind, f"no machine of the run could ever hold it ({said})")
                if skipped:
                    note = f"{R.plural(len(skipped), 'trial')} given up: no machine could ever hold them ({said})"
        if note is not None:
            self.say(note)

    def _look(self) -> None:
        """Every LOOK_S: leases run out, machines fall silent, hosts whose `rtb join` ended, and run.json."""
        while not self.over.is_set():
            now = time.monotonic()
            for name in self.queue.expire(now):
                with self.lock:
                    state = self.machines.get(name)
                if not isinstance(state, Left):
                    self._machine_to(name, Left(f"it said nothing for {LEASE_S:g} s: its trials were taken back"))
            with self.lock:
                for name, state in list(self.machines.items()):
                    quiet = now - self.heard.get(name, now)
                    if isinstance(state, Joined) and quiet > SILENT_S:
                        self._machine_to(name, Silent(self.heard[name]))
                    elif isinstance(state, Silent) and quiet > LEASE_S:
                        self._machine_to(name, Left(f"it said nothing for {LEASE_S:g} s"))
            self._hosts_gone()
            if self.dirty:
                self._write_run()
            self._check_over()
            self.over.wait(LOOK_S)

    def _hosts_gone(self) -> None:
        """Where every host's `rtb join` has ended, or left, with trials still to play, the run drains.
        When an HTTP fleet listener (`--listen`) is active, external workers may join asynchronously."""
        if self._http_server is not None:
            return
        procs_alive = any(proc.poll() is None for proc in self.procs.values())
        here_alive = self.here_thread is not None and self.here_thread.is_alive()
        with self.lock:
            joined = any(not isinstance(state, Left) for state in self.machines.values())
        if not (procs_alive or here_alive or joined) and not self.queue.over():
            self.drain("no machine is left to play them")

    # ----------------------------------------------------------------------------------------------- its trials
    def _give(self, line: wire.Line, given: dict) -> None:
        name, trial_id, n = given["machine"], given["id"], int(given["try"])
        trial = next((t for t in self.planned if t.id == trial_id), None)
        if trial is None or given.get("run") != self.id:
            line.send({"kept": False, "why": f"no trial {trial_id} in run {self.id}"})
            return
        with self.lock:
            self.giving += 1
        try:
            self._keep(line, name, trial, n, given)
        finally:
            with self.lock:
                self.giving -= 1
            self._check_over()

    def ingest_give(self, name: str, trial_id: str, n: int, raw_record: dict, *,
                    staging: Path | None = None, receive: Callable[[Path], None] | None = None) -> dict:
        """Accept a trial try from an HTTP fleet worker (`RunHttpBridge`) through the exact same
        adaptive limiter, host health, queue, and budget pipeline as Unix-socket `_give`."""
        trial = next((t for t in self.planned if t.id == trial_id), None)
        if trial is None:
            return {"kept": False, "why": f"no trial {trial_id} in run {self.id}"}
        with self.lock:
            if (trial_id, n) in self._kept_tries:
                return {"kept": True}
            if not self.queue.holds_try(name, trial_id, n):
                return {"kept": False, "why": "no matching lease for this attempt"}
            self.giving += 1
        try:
            record = {**raw_record, "transport": "http"}
            if self.stop_on_void and (verdict := void_of(record)):
                self._stop_for_void(name, trial_id, n, verdict["failure"])
            if receive is None:
                return self._keep_record(name, trial, n, record, staging=staging)
            # Keep uploads separate even when retries arrive at the same time.
            self.folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".upload-", dir=self.folder) as tmp:
                staging = Path(tmp) / "trial"
                receive(staging)
                return self._keep_record(name, trial, n, record, staging=staging)
        finally:
            with self.lock:
                self.giving -= 1
            self._check_over()

    def _keep(self, line: wire.Line, name: str, trial: B.Planned, n: int, given: dict) -> None:
        """A try `name` gave over the Unix-socket wire: receive its folder, ingest record, and reply."""
        trial_id = trial.id
        with self.lock:
            if (trial_id, n) in self._kept_tries:
                line.send({"kept": True})
                return
        # A void first discovered at judging must not wait for the evidence upload.
        if self.stop_on_void and (verdict := void_of(given["record"])):
            self._stop_for_void(name, trial_id, n, verdict["failure"])
        staging = self.folder / ".playing" / f"{trial_id}.try{n}"
        if given.get("folder"):
            shutil.rmtree(staging, ignore_errors=True)
            came, refused = wire.receive_folder(line, staging)
            if refused:
                self.say(f"{trial_id}: {len(refused)} files of its folder were refused as unsafe: {refused[:3]}")
        ans = self._keep_record(name, trial, n, given["record"], staging=staging)
        line.send(ans)

    def _keep_record(self, name: str, trial: B.Planned, n: int, raw_record: dict, *,
                     staging: Path | None = None) -> dict:
        """A try `name` gave: its folder in its place, its record the queue's, adaptive telemetry updated, and spend counted."""
        trial_id = trial.id
        key = (trial_id, n)
        with self.lock:
            if key in self._kept_tries or key in self._in_flight_gives:
                return {"kept": True}
            self._in_flight_gives.add(key)
        try:
            return self._keep_record_inner(name, trial, n, raw_record, staging=staging)
        finally:
            with self.lock:
                self._in_flight_gives.discard(key)

    def _keep_record_inner(self, name: str, trial: B.Planned, n: int, raw_record: dict, *,
                           staging: Path | None = None) -> dict:
        trial_id = trial.id
        if staging is None:
            staging = self.folder / ".playing" / f"{trial_id}.try{n}"
        # Try numbers start over after a resume. Only the coordinator names
        # attempts and supplies the history used in later budget decisions.
        record = {**raw_record, "try": n, "attempt_id": uuid.uuid4().hex}
        record.pop("void_tries", None)
        if record.get("valid") and (why := self._ineligible(trial, record)):
            record.update(valid=False, problems=[*(record.get("problems") or []), why], ineligible_reason=why)
        record.setdefault("trial", trial.said())
        now = time.monotonic()
        lim = self._limiter()
        in_flight = self.queue.in_flight_count()
        up_void = upstream_void_of(record)
        allow_retry = True
        retry_after_at: float | None = None
        if up_void is not None:
            ra_s = up_void.get("retry_after_s")
            ra_f = float(ra_s) if ra_s is not None else None
            if is_fatal_upstream(record):
                lim.note_fatal(now, reason=str(up_void.get("why") or up_void.get("failure")), retry_after_s=ra_f)
                allow_retry = False
            else:
                res = lim.note_congestion(in_flight, now, retry_after_s=ra_f, reason=str(up_void.get("failure")))
                if res.get("fatal"):
                    allow_retry = False
                else:
                    if res.get("cut"):
                        cool = max(0.0, res["resume_at"] - now)
                        self.bulkheads.publish_shared(self._bulkhead, cool, reason=str(up_void.get("failure")))
                    can_r, budget_why = lim.can_retry(now)
                    if can_r and runs_again(record):
                        lim.record_retry(now)
                        retry_after_at = lim.recommended_retry_after(n, now, retry_after_s=ra_f)
                    else:
                        allow_retry = False
                        if budget_why:
                            self.say(f"{trial_id}: upstream retry stopped ({budget_why})")
        else:
            host_void = void_of(record)
            if host_void is not None:
                with self.lock:
                    active_peers = sum(1 for m, st in self.machines.items() if m != name and not isinstance(st, Left))
                if self.host_health.note_infra_void(name, str(host_void.get("failure") or ""), now,
                                                    active_peers=active_peers):
                    self.say(f"host {name} temporarily quarantined after repeated infrastructure voids")
            else:
                lim.note_success(in_flight, now)
                self.host_health.note_success(name)

        with self.lock:  # its move and the count said with it, one give at a time
            self.heard[name] = now
            new = self.queue.finish(name, trial_id, record, now, allow_retry=allow_retry, retry_after=retry_after_at)
            done = sum(isinstance(s, (Done, Skipped)) for _, s in self.queue.each())
            self.spent += R.measured_usd(record) or 0  # every try's, void or late too: its solver spent it
            if new is not None:
                self._kept_tries.add((trial_id, n))
        self._budget()
        self._check_fatal_circuit()
        if new is None:
            self._place(staging, self.folder / "voids" / f"{trial_id}.try{n}-late", record)
            return {"kept": False, "why": "its lease had run out: the run gave it to another machine"}
        if isinstance(new, Done):
            self._place(staging, self.folder / trial_id, new.record)
            with self.lock:
                self.records[trial_id] = new.record
            if self.check_record and (reason := self.check_record(trial, self.folder / trial_id)):
                self.stop(f"{trial_id}: {reason}")
            got, why = R.outcome(new.record)
            self.say(f"[{done}/{len(self.planned)}] {trial_id}: {got}, {why} ({name})")
        else:
            self._place(staging, self.folder / "voids" / f"{trial_id}.try{n}", record)
            self.say(f"{trial_id}: try {n} void on {name} ({(runs_again(record) and _void_said(record)) or ''}): "
                     "it is played again")
        return {"kept": True}

    def _place(self, staging: Path | None, where: Path, record: dict) -> None:
        """Publish the coordinator's record together with the worker's evidence."""
        from ..record import RESULT
        from ..trial.play import write_record

        if staging is None and (where / RESULT).is_file():
            return  # finishing a previously published trial, including on resume
        if staging is not None and where.exists():
            where = where.with_name(f"{where.name}-{record['attempt_id']}")
        if staging is not None and staging.is_dir():
            where.parent.mkdir(parents=True, exist_ok=True)
            # A worker cannot know the coordinator's decision or the preceding tries.
            write_record(record, staging)
            staging.rename(where)
        else:
            where.mkdir(parents=True, exist_ok=True)
            write_record(record, where)

    def _told(self, trial: B.Planned, state: State) -> None:
        self.dirty = True
        # A lease loss ends without a worker sending a void notice.
        if self.stop_on_void and isinstance(state, Done) and not self.drained and void_of(state.record):
            self.stop(f"{trial.id}: {_void_said(state.record)}")

    def _budget(self) -> None:
        if self.bench.budget_usd is not None and self.spent >= self.bench.budget_usd and not self.drained:
            self.drain(f"its budget of ${self.bench.budget_usd:g} is spent (${self.spent:.4g} reported)")

    def _check_over(self) -> None:
        with self.lock:
            if self.queue.over() and not self.giving and not self.over.is_set():
                self.over.set()

    # --------------------------------------------------------------------------------------------- its operator
    def drain(self, why: str) -> None:
        """Lease nothing more; what waits is given up, and so is a try that voids from now on (the module's text)."""
        with self.lock:
            if isinstance(self.phase, (RunDraining, RunStopping, RunFinished)):
                return
            self._run_to(RunDraining(why))
        self.queue.drain(why)
        held = sum(isinstance(s, Leased) for _, s in self.queue.each())
        self.say(f"the run drains ({why}): nothing more starts" + (f"; {held} trials under way run to their ends"
                                                                   if held else ""))
        self._check_over()

    def stop(self, why: str) -> None:
        """Every trial under way stopped, on every machine (the module's text)."""
        self.drain(why)
        with self.lock:
            if isinstance(self.phase, (RunStopping, RunFinished)):
                return
            self._run_to(RunStopping(why, drained_why=self.drained or why))
        if self.here is not None:
            self.here._stop_all()
        self.say(f"the run stops ({why}): every trial under way is being stopped")

    def interrupt(self) -> None:
        """Ctrl-C, from the signal's handler, which only starts a thread: the first drains the run, the next stops
        it, whatever else drained it before."""
        self.interrupts += 1
        threading.Thread(target=self._drain_asked if self.interrupts == 1 else self.stop,
                         args=("the operator's Ctrl-C",), daemon=True).start()

    def _drain_asked(self, why: str) -> None:
        if self.drained:
            self.say(f"the run drains already ({self.drained}): another Ctrl-C stops the trials under way")
        self.drain(why)

    # ----------------------------------------------------------------------------------------------- its end
    def wait(self) -> None:
        while not self.over.wait(LOOK_S):
            pass

    def finish(self) -> dict:
        """Once the run is over: its machines told so and gone, its socket closed, and its report written."""
        with self.lock:
            if isinstance(self.phase, RunFinished):
                return self.phase.result
        deadline = time.monotonic() + BYE_S
        while time.monotonic() < deadline and (
                any(proc.poll() is None for proc in self.procs.values())
                or (self.here_thread is not None and self.here_thread.is_alive())):
            time.sleep(0.5)
        for name, proc in self.procs.items():
            if proc.poll() is None:
                self.say(f"{name}'s `rtb join` did not end once the run was over: its SSH is ended")
                proc.terminate()
        if self._http_server is not None:
            self._http_server.close()
            self._http_server = None
        if self.server is not None:
            self.server.close()
            shutil.rmtree(self.address.parent, ignore_errors=True)
        self.bulkheads.save_priors()
        rows = []
        for trial, state in self.queue.each():
            record = state.record if isinstance(state, Done) else None
            if record is not None:  # an N/A trial's, which no machine played
                self._place(None, self.folder / trial.id, record)
            row = R.trial_row(trial.said(), type(state).__name__.lower(), record,
                              state.why if isinstance(state, Skipped) else None)
            row["case_digest"] = self.case_digests[trial.case, trial.robot]
            row["cameras_disabled"] = self.bench.conditions.cameras is False
            rows.append(row)
        shutil.rmtree(self.folder / ".playing", ignore_errors=True)
        built = R.build(self._head(), rows, self._machines_said(rows), self.bench.pass_mark)
        with self.lock:
            self._run_to(RunFinished(result=built, drained_why=self.drained, stopped_why=self.stopped))
        R.write(self.folder, built)
        self._write_run()
        return built

    def _head(self) -> dict:
        conditions = self.bench.conditions
        return {"bench": {"name": self.bench.name, "hash": self.bench.hash, "file": self.bench.path},
                **({"limit_override_s": conditions.limit_s} if conditions.limit_s is not None else {}),
                **({"time_scale": conditions.time_scale} if conditions.time_scale is not None else {}),
                "rtb": {"tree": self.tree}, "solver": self._name(), "run": self.id,
                "started_at": self.started_at, "folder": str(self.folder),
                **({"unsealed": True} if self.boxed and self.solver.unsealed else {})}

    def _machines_said(self, rows: list[dict]) -> dict:
        by = {}
        for name, state in self.machines.items():
            by[name] = {"trials": sum(r["machine"] == name for r in rows),
                        "void_tries": sum(1 for _, s in self.queue.each() if isinstance(s, Done)
                                          for t in s.record.get("void_tries") or () if t.get("machine") == name),
                        **({"left": state.why} if isinstance(state, Left) and state.why != "it said bye" else {})}
        adaptive_snap = self.bulkheads.snapshots({self._bulkhead: self.queue.in_flight_count()})
        out = {"wall_s": round(time.monotonic() - self.began, 1), "stopped": self.stopped or self.drained,
               "by_machine": by}
        if not self._bulkhead_unbounded or any(s.get("congestions") for s in adaptive_snap.values()):
            out["adaptive"] = adaptive_snap
        return out

    def _write_run(self) -> None:
        self.dirty = False
        trials = []
        for trial, state in self.queue.each():
            said = {"id": trial.id, "state": type(state).__name__.lower()}
            tries = ()
            if isinstance(state, Leased):
                said["machine"] = state.machine
            elif isinstance(state, Skipped):
                said["why"] = state.why
            elif isinstance(state, Waiting):
                tries = [{"machine": t.get("machine_name"), "void": void_of(t)} for t in state.tries]
            elif isinstance(state, Done):
                said["machine"] = state.record.get("machine_name")
                tries = [{"machine": t["machine"], "void": t["void"]} for t in state.record.get("void_tries") or ()]
            if tries:
                said["void_tries"] = tries
            trials.append(said)
        with self.lock:
            machines_snap = dict(self.machines)
        body = {"run": self.id, "bench": {"name": self.bench.name, "hash": self.bench.hash},
                "input_digest": self.input_digest,
                **({"bench_file": self.bench.path} if self.bench.path else {}),
                "rtb": {"tree": self.tree}, "solver": self._name(),
                "secrets": list(self.solver.secrets) if self.boxed else [],
                "logins": list(self.solver.logins) if self.boxed else [], "started_at": self.started_at,
                "hosts": [h.name for h in self.hosts],
                "machines": {name: {"state": type(s).__name__.lower(), **({"why": s.why} if isinstance(s, Left) else {})}
                             for name, s in machines_snap.items()},
                "plan": [t.said() for t in self.planned], "trials": trials,
                "adaptive": self.bulkheads.snapshots({self._bulkhead: self.queue.in_flight_count()}),
                "drained": self.drained, "stopped": self.stopped,
                **({"unsealed": True} if self.boxed and self.solver.unsealed else {})}
        cachefile.rewrite(self.folder / "run.json", json.dumps(body, indent=2).encode("utf-8"))

    # ----------------------------------------------------------------------------------------------- what it gave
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

    def report(self) -> dict:
        return self.result


def _fields(solver) -> dict:
    from dataclasses import asdict

    return {k: v for k, v in asdict(solver).items()}


def _void_said(record: dict) -> str:
    from .queue import void_of

    void = void_of(record) or {}
    return f"{void.get('failure')}: {void.get('why')}"


def run(file: str | Path | dict | B.Bench, *, solver=None, dev: bool = False, on=None, out: str | Path | None = None,
        say: Callable[[str], None] = _to_stderr, tui: bool | None = None, resume: bool = False,
        listen: str | None = None, token: str | None = None, stop_on_void: bool = False, per_host: int | None = None,
        limit_s: float | None = None, time_scale: float | None = None,
        check_record: Callable[[B.Planned, Path], str | None] | None = None) -> Run:
    """`rtb run FILE` (the module's text): the bench file at `file` (or its body), its trials played, its report
    written. A Ctrl-C drains it, and a second stops it; it returns once its trials have ended either way. A SIGTERM
    ends the process at once, as it would have without RTB, its trials left to their machines' keepers.
    `per_host` limits outstanding leases per worker. After a record is published, `check_record`
    can give a reason to stop the fleet without changing the grading or discarding the record.
    When `tui` is True (or None on an interactive TTY stderr with the default `say`), renders a live ANSI progress
    dashboard during execution."""
    from ..hosts.teardown import TERM_ENDS, owner

    bench = B.requested(file, limit_s, time_scale)
    use_tui = (say is _to_stderr and sys.stderr.isatty()) if tui is None else bool(tui)
    the_run = Run(bench, solver=solver, dev=dev, on=on, out=Path(out) if out else None, say=say,
                  resume=resume, listen=listen, token=token, stop_on_void=stop_on_void,
                  per_host=per_host, check_record=check_record)
    dashboard = None
    if use_tui:
        from .tui import Dashboard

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
