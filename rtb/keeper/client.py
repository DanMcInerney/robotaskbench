"""Asking this machine's keeper, from any `rtb` process (wire.py says what is said).

- **`Ask`** is a trial as its owner describes it: its kind, what one of a kind never measured here may use at the
  most, each solver's box's share, and the devices that may draw its cameras. `holds`, `TrialLine` and a run that
  sizes itself all put the same one.
- **`TrialLine`** is a trial's line, held by its owner for the trial's whole life: `TrialLine(trial, ask)` waits for
  room and has it once made (`room`: where the trial's parts run, which device draws its cameras, and where the
  keeper writes what it measures of it), then `boot()`, `up()`, `ended(what)` and `remove()`. Everything the trial
  makes in Docker carries `labels(part)`, by which the keeper measures it, puts it on its CPUs and removes it, and
  starts on `cpus(part)`. `keep(out)` copies what the keeper measured of it into its record. Closing the line
  without `remove` leaves the trial to the keeper, which removes what it made. A keeper that dies while the trial
  runs stops nothing: the line is taken up again with the next keeper as soon as it closes (`resume`, from a thread
  of the line's own while nothing is said on it, HOLD_S apart), so the next keeper counts the trial from its first
  look. One that answers late is waited for on a line taken up again with it, and answers then as done what it had
  done already (wire.py). Until 2 December 2026 a trial's line was taken up again only at its owner's next word,
  minutes later, by when the next keeper had squeezed it onto one CPU and removed it (the review's B2 and B3).
- **`holds(...)`, `status()`** and **`disk(...)`** ask one thing each: how many more trials like one the machine
  would take now, what the keeper holds, and what a trial's containers wrote.
- **`asking_for(word)`** names, for a block, whose every trial asked for in it is (a run's own word for one of its
  trials), which `status` tells back: so a run that sizes itself counts each of its trials once, whether or not it
  has asked for its room yet.
- **`limits()`** is what the person set of the machine, both optional and each this process's own (`MOST`,
  `LEAVE`; rtb/keeper/room.py's `Limits`). Every ask says them, and the keeper counts each trial by its owner's.

**The keeper** is started where none answers (`ensure`): its container, from this tree's own image, named for the
tree. `docker run --name` is the lock: of the processes that find no keeper at once, one's start succeeds, and the
rest wait for its socket. So a keeper is a tree's: two checkouts on one machine each have theirs, and each counts
the other's trials as other programs' load. The same tree under another cache (`RTB_CACHE`) finds the name taken
by a keeper whose socket is in the other cache: it is refused at once, naming both (`OtherCache`), where until
2 December 2026 it waited for a socket that never came, and every trial was void three times (the review's B1).
Its container has Docker's socket, the host's cgroups to read, the host's /proc as it is (Docker hides
/proc/interrupts from a container, and the keeper must know which CPUs take a GPU's interrupts: with Docker's socket
it could read anything already), an rtprio limit for the machine's canary and this tree's keeper's folder, and runs
as the user who started it. It needs no network.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from enum import Enum, auto
from pathlib import Path

from ..core import stopping
from ..core.paths import cache_dir
from ..hosts import docker_cli
from ..hosts.realtime import canary
from ..hosts.room import NoAnswer, NoRoom, TooSmall
from ..install import images
from ..moves import no_move, refused
from . import placing, wire
from .room import Limits, Share, Use
from .target import What
from .wire import KEEPER, PART, SAMPLE, TRIAL

FOLDER = "keeper"  # in the cache: a folder for each tree's keeper
START_S = 60.0  # for a keeper just started to answer
WAIT_S = 3600.0  # for room, at the most: the trials before it run to their ends first
DOCKER_SOCKET = "/var/run/docker.sock"
PYTHON = "/rtb/.venv/bin/python"  # the world's image's
MEMORY = "512m"
HOLD_S = 1.0  # how often a trial's line is looked at while nothing is said on it (`TrialLine`)
RETRY_S = 1.0  # how often a process that waits for a keeper to start tries to start it (`ensure`)
ANSWER_S = 30.0  # for the keeper's answer to `up` and `ended`, on a line and then on a line taken up again
ASKING_FOR = "RTB_ASKING_FOR"  # `asking_for`'s word, for a process started in its block
# A robot's computer's weight among the containers it shares cores with, four times a box's (Docker's 1024): a robot
# answers its devices in milliseconds (the TurtleBot3's firmware has 32 ms for a tty's answer), and a box that fills
# its guarantee beside it made robots wait 40 to 54 ms for a CPU in their worst seconds (twelve trials with half a
# CPU a box on a DGX Spark, 1 December 2026).
ROBOT_SHARES = 4096
MOST = "RTB_MOST_TRIALS"  # the most trials at once on this machine, of every run's that asks this tree's keeper
LEAVE = "RTB_LEAVE_FREE"  # the share of the machine's CPUs and memory that trials leave to other programs
_ASKING: ContextVar[str | None] = ContextVar("rtb_asking_for", default=None)


@dataclass(frozen=True)
class Ask:
    """A trial, as its owner describes it to the keeper (the module's text)."""

    kind: str
    use: Use
    boxes: tuple[Share, ...] = ()
    devices: tuple[str, ...] = ()
    cores: float = 0.0  # the CPUs its robots' computers have: the largest of their boards' (rtb/keeper/room.py)
    gl_scene: str | None = None
    solver: str | None = None
    world: str | None = None

    def said(self) -> dict:
        """As the wire carries it."""
        use = {name: value for name, value in asdict(self.use).items() if name != "trials"}
        return {"kind": self.kind, "use": use, "boxes": [asdict(box) for box in self.boxes],
                "devices": list(self.devices), "gl_scene": self.gl_scene, "cores": self.cores, "limits": asdict(limits()),
                **({"solver": self.solver} if self.solver else {})}


def limits() -> Limits:
    """What this process's environment sets of the machine (the module's text). A value that is no count of one or
    more, or no share under 1, is refused by what it should be: a limit misread would be no limit."""
    most, leave = os.environ.get(MOST), os.environ.get(LEAVE)
    try:
        said = Limits(int(most) if most else None, float(leave) if leave else 0.0)
    except ValueError:
        said = None
    if said is None or (said.most is not None and said.most < 1) or not 0.0 <= said.leave < 1.0:
        raise ValueError(f"{MOST} is a count of 1 or more and {LEAVE} a share of the machine from 0 to under 1 "
                         f"(0.25 leaves a quarter): got {MOST}={most!r}, {LEAVE}={leave!r}")
    return said


@contextmanager
def asking_for(word: str) -> Iterator[None]:
    """For the block, in its thread, every trial asked for is `word`'s (the module's text)."""
    token = _ASKING.set(word)
    try:
        yield
    finally:
        _ASKING.reset(token)


def asking() -> str | None:
    """Whose this thread's trials are (`asking_for`), or the process that started this one said they are; or None."""
    return _ASKING.get() or os.environ.get(ASKING_FOR) or None


def pids() -> int:
    """The most processes and threads of the keeper's container: a thread for each CPU's canary, and for each trial
    its line, its containers' samplers and its owner's looks at its disk, on a machine as full of trials as its CPUs
    allow. Until 2 December 2026 it was 512 everywhere, which a machine of about 256 CPUs fills."""
    return 512 + 16 * (os.cpu_count() or 1)


def ident() -> str:
    """This tree's keeper's name: its container's, and its folder's in the cache."""
    return f"rtb-keeper{images.TAG}-{images.tree()[:12]}"


def folder() -> Path:
    return cache_dir(FOLDER, ident())


def measured() -> Path:
    """Where what this machine's trials were measured to use is kept (kinds.py): the machine's, in the cache, for
    every tree's keeper."""
    return cache_dir(FOLDER)


def socket_path() -> Path:
    return folder() / wire.SOCKET


def _answers() -> bool:
    try:
        line = wire.connect(socket_path(), 2.0)
    except OSError:
        return False
    try:
        line.send({"op": "status"})
        return "target" in line.receive(5.0)
    except (OSError, ValueError, wire.Closed, TimeoutError):
        return False
    finally:
        line.close()


def _docker_socket() -> str:
    host = os.environ.get("DOCKER_HOST", "")
    if host.startswith("unix://"):
        return host[len("unix://"):]
    if host:
        raise NoAnswer(f"the keeper needs Docker's own socket on this machine, and DOCKER_HOST is {host!r}")
    return DOCKER_SOCKET


class OtherCache(RuntimeError):
    """This tree's keeper runs for another cache than this process's: no wait brings its socket here, so the run is
    refused at once, and no void."""


def _cache_of(name: str) -> str | None:
    """The folder the running keeper `name` serves (its first argument), or None where Docker has no such keeper, or
    did not say in its time (asked again at the next try)."""
    try:
        said = docker_cli.docker("inspect", "-f", "{{json .Args}}", name, check=False, timeout=docker_cli.STEP_S)
        args = json.loads(said or "null")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return args[2] if isinstance(args, list) and args[:2] == ["-m", "rtb.keeper"] and len(args) > 2 else None


def ensure() -> Path:
    """This tree's keeper, started where none answers (the module's text): its socket's path."""
    if _answers():
        return socket_path()
    images.ensure("world")
    name, where, kinds, sock = ident(), folder(), measured(), _docker_socket()
    group = os.stat(sock).st_gid
    mounts = [arg for path in dict.fromkeys((where, kinds)) for arg in ("-v", f"{path}:{path}")]
    run = ["run", "-d", "--rm", "--name", name, "--pull", "never", "--label", f"{KEEPER}={name}",
           "--network", "none", "--cgroupns", "host", "--security-opt", "systempaths=unconfined",
           "--memory", MEMORY, "--pids-limit", str(pids()),
           "--ulimit", f"rtprio={canary.PRIORITY}", "--user", f"{os.getuid()}:{os.getgid()}", "--group-add", str(group),
           "-v", f"{sock}:{DOCKER_SOCKET}", *mounts, "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-e", "PYTHONPATH=/rtb", "--entrypoint", PYTHON, images.ref("world"), "-m", "rtb.keeper", str(where), name,
           str(kinds)]
    deadline, started, tried = time.monotonic() + START_S, False, -RETRY_S
    while not _answers():
        if time.monotonic() > deadline:
            raise NoAnswer(f"this machine's keeper ({name}) did not answer in {START_S:g} s: its log is "
                           f"{where / 'keeper.log'}")
        if not started and time.monotonic() - tried >= RETRY_S:  # each trial that waits asks Docker once a RETRY_S
            tried = time.monotonic()
            try:
                docker_cli.docker(*run)
                started = True
            except subprocess.CalledProcessError as failed:
                if "is already in use" not in (failed.stderr or ""):  # else another process started it a moment ago,
                    # or one that ended still goes: tried again (rtb/render/start.py's `ensure` does the same)
                    raise NoAnswer(f"this machine's keeper did not start: {(failed.stderr or '').strip()}") from failed
                if (theirs := _cache_of(name)) not in (None, str(where)):
                    raise OtherCache(f"this tree's keeper ({name}) runs for another cache, in {theirs}, and this "
                                     f"process's is {where}: run with the cache it serves (RTB_CACHE), or once it has "
                                     "ended (it ends by itself when idle)") from failed
        time.sleep(0.2)
    return socket_path()


def stop() -> bool:
    """End this tree's keeper now, where one runs, as it would end itself once idle: whether there was one. The
    trials it holds run on, and the next call here starts another."""
    try:
        docker_cli.docker("stop", "-t", "5", ident(), timeout=docker_cli.STEP_S)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def _ask(message: dict, timeout_s: float = 30.0) -> dict:
    try:
        line = wire.connect(ensure(), 5.0)
    except OSError as why:
        raise NoAnswer(f"this machine's keeper did not take a connection: {why}") from why
    try:
        line.send(message)
        answer = line.receive(timeout_s)
    except (OSError, wire.Closed, TimeoutError, ValueError) as why:
        raise NoAnswer(f"this machine's keeper did not answer {message.get('op')!r} in {timeout_s:g} s: "
                       f"{type(why).__name__} {why}".strip()) from why
    finally:
        line.close()
    if "refused" in answer:
        raise NoAnswer(f"this machine's keeper refused {message.get('op')!r}: {answer['refused']}")
    return answer


def status() -> dict:
    """The keeper's state now: its target, the trials it holds (each with its `owner`'s word), how many trials of
    each kind it has measured, and where the trials' parts run."""
    return _ask({"op": "status"})


def holds(ask: Ask, beside: Iterable[Ask] = (), most: int = 256) -> dict:
    """How many more trials like `ask` the machine would take now (`count`), beside the ones it holds and `beside`,
    which are coming; from how many measured trials of its kind that is known (`trials`); why not one more (`why`);
    and why it could never hold one, with nothing else on it (`never`: None where it could)."""
    return _ask({"op": "holds", **ask.said(), "beside": [other.said() for other in beside], "most": most})["holds"]


def disk(trial: str, names: list[str], timeout_s: float = 90.0, *, caps: dict[str, int] | None = None,
         exact: bool = False) -> dict:
    """A look at what the containers `names` of `trial` wrote of their own, and at what is free on Docker's disk
    (disk.py's `look`)."""
    req: dict = {"op": "disk", "id": trial, "names": names}
    if caps is not None:
        req["caps"] = caps
    if exact:
        req["exact"] = True
    return _ask(req, timeout_s)["disk"]


def _to_stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class LinePhase(Enum):
    """Explicit lifecycle phase of a `TrialLine`."""

    ADMITTED = auto()
    BOOTING = auto()
    UP = auto()
    ENDED = auto()
    REMOVED = auto()
    CLOSED = auto()


_LINE_NEXT: dict[LinePhase, frozenset[LinePhase]] = {
    LinePhase.ADMITTED: frozenset({LinePhase.BOOTING, LinePhase.ENDED, LinePhase.REMOVED, LinePhase.CLOSED}),
    LinePhase.BOOTING: frozenset({LinePhase.BOOTING, LinePhase.UP, LinePhase.ENDED, LinePhase.REMOVED, LinePhase.CLOSED}),
    LinePhase.UP: frozenset({LinePhase.BOOTING, LinePhase.ENDED, LinePhase.REMOVED, LinePhase.CLOSED}),
    LinePhase.ENDED: frozenset({LinePhase.REMOVED, LinePhase.CLOSED}),
    LinePhase.REMOVED: frozenset({LinePhase.CLOSED}),
    LinePhase.CLOSED: frozenset(),
}


class TrialLine:
    """A trial's line to the keeper (the module's text), for the trial `trial` that asks `ask`. Making it waits for
    room, `wait_s` at the most (`WAIT_S` unless given): `NoRoom` past that, `TooSmall` where this machine could never hold it, and
    `stopping.Stopped` where its run's operator stopped it as it waited."""

    def __init__(self, trial: str, ask: Ask, *, say: Callable[[str], None] = _to_stderr, wait_s: float | None = None):
        self.trial, self.ask = trial, ask
        self.said = {"id": trial, **ask.said(), "owner": asking()}
        self.keeper = ident()
        self.room: dict = {}
        self.line: wire.Line | None = None
        self._phase: LinePhase = LinePhase.ADMITTED
        self._lock = threading.RLock()  # one thing said at a time: a boot's watcher and its owner share the line
        self._done = threading.Event()  # removed, or closed by its owner: its line is taken up again no more
        began = time.monotonic()
        self._open(resume=False, say=say, wait_s=WAIT_S if wait_s is None else wait_s)
        self.waited_s = round(time.monotonic() - began, 3)
        threading.Thread(target=self._hold, name=f"rtb-line-{trial}", daemon=True).start()

    @property
    def is_up(self) -> bool:
        """Whether the trial has reported `up` (and has not re-entered `boot` for a retry)."""
        return self._phase is LinePhase.UP

    def _to(self, new: LinePhase) -> None:
        if new not in _LINE_NEXT[self._phase]:
            raise no_move(f"TrialLine({self.trial})", self._phase, new)
        self._phase = new

    def _hold(self) -> None:
        """While the trial lives, its line taken up again as soon as it closes with nothing said on it (the module's
        text): what says something on it finds a line that broke itself, and takes it up again then. Nothing ends this
        thread but the trial's end: until 2 December 2026 a Docker slow to answer one look (`_cache_of`) ended it, and
        a line that broke after that was never taken up again, and its trial was removed as an orphan."""
        while not self._done.wait(HOLD_S):
            if not self._lock.acquire(blocking=False):
                continue
            try:
                if not self._done.is_set() and (self.line is None or self.line.closed()):
                    self._drop()
                    self._open(resume=True, wait_s=START_S)  # a keeper that hangs holds no owner
            except Exception:  # noqa: BLE001 (no keeper answers yet, or Docker didn't: looked at again in a moment)
                pass
            finally:
                self._lock.release()

    def _open(self, *, resume: bool, say: Callable[[str], None] = _to_stderr, wait_s: float | None = None) -> None:
        """A line to the keeper for the trial, and the room it is given: waited for `wait_s` from the keeper's first
        answer (None: until it comes), so the time a keeper takes to start (`ensure`) is none of it. Until 2 December
        2026 a resume's wait was counted from before that, and a keeper slow to start gave a trial taken up again
        about a second of it: its owner gave up as the keeper looked at the machine, and the trial was removed."""
        try:
            self.line = wire.connect(ensure(), 5.0)
            self.line.send({"op": "trial", **self.said, "resume": resume, "booting": not self.is_up})
        except OSError as why:
            self._drop()
            raise NoAnswer(f"this machine's keeper did not take the trial {self.trial}: {why}") from why
        deadline = None if wait_s is None else time.monotonic() + wait_s
        why = "nothing said yet"
        while True:
            try:
                answer = self.line.receive(1.0)
            except TimeoutError:
                try:
                    stopping.sleep(0.0)  # an operator's stop ends the wait (rtb/core/stopping.py)
                except stopping.Stopped:
                    self._drop()
                    raise
                if deadline is not None and time.monotonic() > deadline:
                    self._drop()
                    raise NoRoom(f"this machine had no room for the trial in the time it was given to wait: {why}") from None
                continue
            except (OSError, wire.Closed) as gone:
                self._drop()
                raise NoAnswer(f"this machine's keeper went as the trial {self.trial} waited for room: {gone}") from gone
            if "waits" in answer:
                why = str(answer["waits"])
                say(f"a trial waits for room on this machine: {why}")
            elif "room" in answer:
                self.room = answer["room"]
                if self.device:
                    self.said["devices"] = [self.device]  # a resumed line still uses this renderer
                return
            else:
                self._drop()
                refused = str(answer.get("refused", answer))
                raise (TooSmall if answer.get("never") else NoAnswer)(refused)

    # ------------------------------------------------------------------------------------------- what it was given
    @property
    def folder(self) -> Path:
        """Where the keeper writes what it measures of the trial: a folder of this machine's, the trial's own."""
        return Path(self.room["folder"])

    @property
    def device(self) -> str | None:
        """What draws the trial's cameras: one of the devices it asked with, or None where it asked with none."""
        return self.room.get("device")

    def labels(self, part: str, sample: str | None = None) -> list[str]:
        """`docker run`'s (or `volume create`'s, `network create`'s) arguments that say whose a thing is (wire.py's
        `LABELS`): the keeper's, this trial's, the part it plays, and for a container whose CPU is sampled the file
        in the trial's folder its samples go to."""
        said = {KEEPER: self.keeper, TRIAL: self.trial, PART: part, **({SAMPLE: sample} if sample else {})}
        return [arg for name, value in said.items() for arg in ("--label", f"{name}={value}")]

    def cpus(self, part: str) -> list[str]:
        """`docker run`'s arguments that start a container of `part` where it runs as its trial boots, and ahead
        of whom: on the rest of the machine, whatever its part. The keeper moves a world to the worlds' cores once
        its trial is up (`up`), and each container as the layout moves (rtb/keeper/keeper.py's text says why a
        world boots there). A robot's computer is ahead of the solvers' boxes it shares those cores with
        (`ROBOT_SHARES`): the scheduler runs it first where both want a CPU."""
        where = self.room.get("rest") or ()
        return [*(["--cpuset-cpus", placing.text(where)] if where else []),
                *(["--cpu-shares", str(ROBOT_SHARES)] if part == wire.ROBOT else [])]

    def keep(self, out: Path, under: str) -> None:
        """Copy what the keeper has measured so far into `out`: the files in the trial's folder `under` this name
        (a stack's id: the samples of the containers that named files there, `labels`), each at its place under it,
        and the machine's stall canary's lines. They are the trial's record's, since the folder goes with the
        trial."""
        try:
            files = [(path, path.relative_to(self.folder / under))
                     for path in (self.folder / under).rglob("*") if path.is_file()]
            files += [(path, Path(path.name)) for path in self.folder.iterdir() if path.is_file()]
        except OSError:
            return
        for path, place in files:
            target = Path(out) / place
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            except OSError as why:
                _to_stderr(f"what the keeper measured of the trial {self.trial} in {path.name} was not kept: {why}")

    # ------------------------------------------------------------------------------------------- what it says
    def _say(self, message: dict, timeout_s: float | None) -> dict:
        """One thing said on the line and its answer, waited for `timeout_s` (None: until it comes, or the run's
        operator stops it: `stopping.Stopped`); on a line that broke (its keeper died) or was not answered in its
        time, on a line taken up again, once.

        A line not answered in its time is left open until then: its keeper may still be making the move, and its
        answer, read on that line, would be read as the next one's. The line taken up again is the trial's from its
        first word (rtb/keeper/serve.py), and the one left is closed once that line is the trial's, so its close
        removes nothing. Until 2 December 2026 it was closed first, and a keeper that answered it before the next line
        came removed the live trial."""
        left: list[wire.Line] = []
        with self._lock:
            if self._done.is_set() or self._phase in (LinePhase.REMOVED, LinePhase.CLOSED):
                raise refused(f"TrialLine({self.trial})", str(message.get("say") or "say"), self._phase)
            try:
                for attempt in (1, 2):
                    try:
                        if self.line is None:
                            self._open(resume=True)
                        self.line.send(message)
                        while True:
                            try:
                                answer = self.line.receive(1.0 if timeout_s is None else timeout_s)
                                break
                            except TimeoutError:
                                if timeout_s is not None:
                                    raise
                                stopping.sleep(0.0)
                    except (OSError, wire.Closed, TimeoutError) as why:
                        if isinstance(why, TimeoutError):
                            left.append(self.line)
                            self.line = None
                        else:
                            self._drop()
                        if attempt == 2:
                            raise NoAnswer(f"this machine's keeper did not answer for the trial {self.trial}") from None
                        continue
                    if "refused" in answer:
                        raise NoAnswer(f"this machine's keeper refused the trial {self.trial}'s "
                                       f"{message.get('say')!r}: {answer['refused']}")
                    return answer
            finally:
                for line in left:
                    line.close()
        raise AssertionError("unreachable")

    def boot(self) -> None:
        """Wait for the trial's turn to boot (again, for a boot tried again)."""
        with self._lock:
            self._say({"say": "boot"}, None)
            self._to(LinePhase.BOOTING)

    def up(self, *, slot: str | None = None) -> None:
        """It is up: its robots have booted, and its world has built all it builds. Its world is on the worlds'
        cores once this returns."""
        with self._lock:
            if slot:
                self.said["slot"] = slot  # reattach persistent cgroups if the keeper restarts
            self._say({"say": "up", **({"slot": slot} if slot else {})}, ANSWER_S)
            self._to(LinePhase.UP)

    def ended(self, what: What, draw_s: float | None = None) -> None:
        """It is over, judged as `what`; `draw_s`, the seconds its cameras drew in each second, where it had any."""
        with self._lock:
            self._say({"say": "ended", "what": str(what), "draw_s": draw_s}, ANSWER_S)
            self._to(LinePhase.ENDED)

    def remove(self, only: list[str] | None = None, timeout_s: float = 600.0) -> tuple[list[str], list[str]]:
        """Have the keeper remove everything the trial made, and let its room go; or `only` those of its things
        with these names, the trial going on (a boot that failed): what was removed, and what could not be, each
        with why. The line stays open: `keep` what is to be kept, then `close`."""
        with self._lock:
            answer = self._say({"say": "remove", **({} if only is None else {"only": list(only)})}, timeout_s)
            if only is None:
                self._to(LinePhase.REMOVED)
                self._done.set()  # removed: a line taken up again now would hold room for a trial that is gone
            return list(answer.get("removed") or ()), list(answer.get("left") or ())

    def close(self) -> None:
        """Its owner's end of the line: without `remove` before it, the keeper removes what the trial made."""
        self._done.set()
        with self._lock:
            if self._phase is not LinePhase.CLOSED:
                self._to(LinePhase.CLOSED)
            self._drop()

    def _drop(self) -> None:
        """The line let go of, to be taken up again (`_hold`, `_say`)."""
        with self._lock:
            if self.line is not None:
                self.line.close()
                self.line = None
