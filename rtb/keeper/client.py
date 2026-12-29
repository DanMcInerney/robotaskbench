"""Asking this machine's keeper, from any `rtb` process (wire.py says what is said).

A `TrialLine` waits for room for a trial and is held for its whole life. If it closes, the keeper removes the trial. If
the keeper dies, the trial runs on, and its line is taken up again at once, so the next keeper counts it from its first
look.

The keeper is this tree's own container, started by whoever finds none (`docker run --name` is the lock). It has
Docker's socket, and the host's /proc, from which it learns which CPUs take a GPU's interrupts. It needs no network."""

from __future__ import annotations

import json
import math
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
from pathlib import Path

from ..core import stopping
from ..core.paths import cache_dir
from ..hosts import docker_cli
from ..hosts.realtime import canary
from ..hosts.room import NoAnswer, NoRoom, TooSmall
from ..install import images
from . import placing, wire
from .room import Limits, Share, Use
from .target import What
from .wire import KEEPER, PART, SAMPLE, TRIAL

FOLDER = "keeper"
START_S = 60.0  # for a keeper just started to answer
WAIT_S = 3600.0  # for room: the trials before it run to their ends first
DOCKER_SOCKET = "/var/run/docker.sock"
PYTHON = "/rtb/.venv/bin/python"
MEMORY = "512m"
HOLD_S = 1.0  # how often a quiet trial's line is checked
RETRY_S = 1.0  # how often a process that waits for a keeper tries to start it
ANSWER_S = 30.0  # for the keeper's answer to `up` and `ended`, on each of two lines
DISK_S = 90.0  # for a look at a trial's disk
ASKING_FOR = "RTB_ASKING_FOR"  # `asking_for`'s word, for a process started in its block
# The CPU weight of what keeps to the clock, a world and a robot's computer: four times a box's (Docker's 1024). Beside
# a box at full load at equal weight, robots waited 40 to 54 ms for a CPU (measured, half a CPU a box), and the
# TurtleBot3's firmware gives a tty 32 ms to answer
CLOCK_SHARES = 4096
MOST = "RTB_MOST_TRIALS"  # the most trials at once on this machine, of every run's that asks this tree's keeper
LEAVE = "RTB_LEAVE_FREE"  # the share of the machine's CPUs and memory that trials leave to other programs
_ASKING: ContextVar[str | None] = ContextVar("rtb_asking_for", default=None)


@dataclass(frozen=True)
class Ask:
    """A trial, as its owner describes it. `use` is the most that one of a kind never measured here may use, and
    `devices` the GPUs that may draw its cameras."""

    kind: str
    use: Use
    boxes: tuple[Share, ...] = ()
    devices: tuple[str, ...] = ()
    cores: float = 0.0  # the CPUs its robots' computers have
    solver: str | None = None
    world: str | None = None

    def said(self) -> dict:
        use = {name: value for name, value in asdict(self.use).items() if name != "trials" and value != math.inf}
        return {"kind": self.kind, "use": use, "boxes": [asdict(box) for box in self.boxes],
                "devices": list(self.devices), "cores": self.cores, "limits": asdict(limits()),
                **({"solver": self.solver} if self.solver else {})}


def limits() -> Limits:
    """What the environment lets trials take of the machine. A value that makes no sense is refused, or it would be no
    limit."""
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
    """Every trial asked for in the block is `word`'s, which `status` tells back: a run counts its own by it."""
    token = _ASKING.set(word)
    try:
        yield
    finally:
        _ASKING.reset(token)


def asking() -> str | None:
    return _ASKING.get() or os.environ.get(ASKING_FOR) or None


def pids() -> int:
    """The keeper's container's limit: a thread for each CPU's canary, and a few for each trial."""
    return 512 + 16 * (os.cpu_count() or 1)


def ident() -> str:
    return f"rtb-keeper{images.TAG}-{images.tree()[:12]}"


def folder() -> Path:
    return cache_dir(FOLDER, ident())


def measured() -> Path:
    """Where what this machine's trials used is kept, for every tree's keeper."""
    return cache_dir(FOLDER)


def socket_path() -> Path:
    return folder() / wire.SOCKET


def peek() -> dict | None:
    """The running keeper's `status`, or None: this starts none."""
    try:
        line = wire.connect(socket_path(), 2.0)
    except OSError:
        return None
    try:
        line.send({"op": "status"})
        said = line.receive(5.0)
        return said if "target" in said else None
    except (OSError, ValueError, wire.Closed, TimeoutError):
        return None
    finally:
        line.close()


def _answers() -> bool:
    return peek() is not None


def _docker_socket() -> str:
    host = os.environ.get("DOCKER_HOST", "")
    if host.startswith("unix://"):
        return host[len("unix://"):]
    if host:
        raise NoAnswer(f"the keeper needs Docker's own socket on this machine, and DOCKER_HOST is {host!r}")
    return DOCKER_SOCKET


class OtherCache(RuntimeError):
    """This tree's keeper serves another cache. No wait helps, so the run is refused, and no void."""


def _cache_of(name: str) -> str | None:
    """The folder that the running keeper `name` serves, or None if Docker doesn't say."""
    try:
        said = docker_cli.docker("inspect", "-f", "{{json .Args}}", name, check=False, timeout=docker_cli.STEP_S)
        args = json.loads(said or "null")
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return args[2] if isinstance(args, list) and args[:2] == ["-m", "rtb.keeper"] and len(args) > 2 else None


def ensure() -> Path:
    """Start this tree's keeper if none answers, and return its socket's path."""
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
        if not started and time.monotonic() - tried >= RETRY_S:
            tried = time.monotonic()
            try:
                docker_cli.docker(*run)
                started = True
            except subprocess.CalledProcessError as failed:
                if "is already in use" not in (failed.stderr or ""):  # else it starts, or still goes
                    raise NoAnswer(f"this machine's keeper did not start: {(failed.stderr or '').strip()}") from failed
                if (theirs := _cache_of(name)) not in (None, str(where)):
                    raise OtherCache(f"this tree's keeper ({name}) runs for another cache, in {theirs}, and this "
                                     f"process's is {where}: run with the cache it serves (RTB_CACHE), or once it has "
                                     "ended (it ends by itself when idle)") from failed
        time.sleep(0.2)
    return socket_path()


def stop() -> bool:
    """End this tree's keeper, and return whether there was one. Its trials run on, and the next call starts another."""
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
    return _ask({"op": "status"})


def holds(ask: Ask, beside: Iterable[Ask] = (), most: int = 256) -> dict:
    """How many more trials like `ask` would fit now (`count`), beside those held and those coming (`beside`), from how
    many measured of its kind (`trials`), why not one more (`why`), and why never even one (`never`)."""
    return _ask({"op": "holds", **ask.said(), "beside": [other.said() for other in beside], "most": most})["holds"]


def disk(trial: str, caps: dict[str, int], exact: bool) -> dict:
    """What the containers of `trial` that `caps` names wrote of their own, and what is free on Docker's disk (disk.py's
    `look`)."""
    return _ask({"op": "disk", "id": trial, "caps": caps, "exact": exact}, DISK_S)["disk"]


def _to_stderr(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


class TrialLine:
    """A trial's line. Making it waits for room: `NoRoom` after `wait_s`, `TooSmall` if this machine could never hold
    the trial, `stopping.Stopped` on an operator's stop."""

    def __init__(self, trial: str, ask: Ask, *, say: Callable[[str], None] = _to_stderr, wait_s: float | None = None):
        self.trial, self.ask = trial, ask
        self.said = {"id": trial, **ask.said(), "owner": asking()}
        self.keeper = ident()
        self.room: dict = {}
        self.line: wire.Line | None = None
        self.is_up = False  # its robots have booted
        self._lock = threading.RLock()  # a boot's watcher and its owner share the line: one says a thing at a time
        self._done = threading.Event()  # removed or closed: nothing more is said, and its line is not taken up again
        began = time.monotonic()
        self._open(resume=False, say=say, wait_s=WAIT_S if wait_s is None else wait_s)
        self.waited_s = round(time.monotonic() - began, 3)
        threading.Thread(target=self._hold, name=f"rtb-line-{trial}", daemon=True).start()

    def _hold(self) -> None:
        """Take the line up again when it closes while nothing is said on it: else the trial is removed as an orphan.
        Only the trial's end ends this thread."""
        while not self._done.wait(HOLD_S):
            if not self._lock.acquire(blocking=False):
                continue
            try:
                if not self._done.is_set() and (self.line is None or self.line.closed()):
                    self._drop()
                    self._open(resume=True, wait_s=START_S)  # no longer: a keeper that hangs must not hold the owner
            except Exception:  # noqa: BLE001 (no keeper answers yet, or Docker didn't: tried again)
                pass
            finally:
                self._lock.release()

    def _open(self, *, resume: bool, say: Callable[[str], None] = _to_stderr, wait_s: float | None = None) -> None:
        """Connect, and wait for the trial's room for `wait_s` from the keeper's first answer."""
        try:
            self.line = wire.connect(ensure(), 5.0)
            self.line.send({"op": "trial", **self.said, "resume": resume, "booting": not self.is_up})
            deadline = None if wait_s is None else time.monotonic() + wait_s
            why = None
            while True:
                try:
                    answer = self.line.receive(1.0)
                except TimeoutError:
                    stopping.current().check()
                    if deadline is not None and time.monotonic() > deadline:
                        raise NoRoom(f"this machine had no room for the trial in the time it was given to wait: "
                                     f"{why or 'nothing said yet'}") from None
                    continue
                if "room" in answer:
                    self.room = answer["room"]
                    if self.device:
                        self.said["devices"] = [self.device]  # a line taken up again keeps its renderer
                    return
                if "waits" not in answer:
                    raise (TooSmall if answer.get("never") else NoAnswer)(str(answer.get("refused", answer)))
                if why is None:  # once: the reason's numbers change every second
                    say(f"a trial waits for room on this machine: {answer['waits']}")
                why = str(answer["waits"])
        except (OSError, wire.Closed) as gone:
            self._drop()
            raise NoAnswer(f"this machine's keeper went as the trial {self.trial} asked it for room: {gone}") from gone
        except BaseException:
            self._drop()
            raise

    # ------------------------------------------------------------------------------------------- what it was given
    @property
    def folder(self) -> Path:
        return Path(self.room["folder"])

    @property
    def device(self) -> str | None:
        return self.room.get("device")

    def labels(self, part: str, sample: str | None = None) -> list[str]:
        """Docker's arguments that say whose a thing is and its part. `sample`: the file its CPU samples go to."""
        said = {KEEPER: self.keeper, TRIAL: self.trial, PART: part, **({SAMPLE: sample} if sample else {})}
        return [arg for name, value in said.items() for arg in ("--label", f"{name}={value}")]

    def cpus(self, part: str) -> list[str]:
        """Docker's arguments that place a container of `part`: off the worlds' cores while its trial boots. The keeper
        moves a world there once its trial is up."""
        where = self.room.get("rest") or ()
        return [*(["--cpuset-cpus", placing.text(where)] if where else []),
                *(["--cpu-shares", str(CLOCK_SHARES)] if part in (wire.WORLD, wire.ROBOT) else [])]

    def keep(self, out: Path, under: str) -> None:
        """Copy what the keeper measured under this name (a stack's id) into the record: its folder goes with the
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
        """Say one thing and wait for its answer, once more on a new line if this one broke or was late.

        A late line stays open until the new one is the trial's: its close would have the keeper remove the live trial,
        and its late answer would be read as the next one's."""
        late: list[wire.Line] = []
        with self._lock:
            if self._done.is_set():
                raise RuntimeError(f"the trial {self.trial} is removed or closed: {message['say']!r} was not said")
            try:
                for _ in range(2):
                    try:
                        if self.line is None:
                            self._open(resume=True)
                        self.line.send(message)
                        answer = self._answer(timeout_s)
                    except TimeoutError:
                        late.append(self.line)
                        self.line = None
                    except (OSError, wire.Closed):
                        self._drop()
                    else:
                        if "refused" in answer:
                            raise NoAnswer(f"this machine's keeper refused the trial {self.trial}'s "
                                           f"{message['say']!r}: {answer['refused']}")
                        return answer
                raise NoAnswer(f"this machine's keeper did not answer for the trial {self.trial}")
            finally:
                for line in late:
                    line.close()

    def _answer(self, timeout_s: float | None) -> dict:
        """The keeper's answer, or `TimeoutError`; with no `timeout_s`, waited for until an operator's stop."""
        while True:
            try:
                return self.line.receive(1.0 if timeout_s is None else timeout_s)
            except TimeoutError:
                if timeout_s is not None:
                    raise
                stopping.current().check()

    def boot(self) -> None:
        with self._lock:
            self._say({"say": "boot"}, None)
            self.is_up = False

    def up(self) -> None:
        """Its robots have booted. Its world is on the worlds' cores once this returns."""
        with self._lock:
            self._say({"say": "up"}, ANSWER_S)
            self.is_up = True

    def ended(self, what: What, draw_s: float | None = None) -> None:
        """It is over, judged as `what`. `draw_s`: how many seconds its cameras drew in each second."""
        self._say({"say": "ended", "what": str(what), "draw_s": draw_s}, ANSWER_S)

    def remove(self, only: list[str] | None = None, timeout_s: float = 600.0) -> tuple[list[str], list[str]]:
        """Have the keeper remove all the trial made and let its room go, or `only` these things. What was removed, and
        what could not be, with why. The line stays open for `keep`."""
        with self._lock:
            answer = self._say({"say": "remove", **({} if only is None else {"only": list(only)})}, timeout_s)
            if only is None:
                self._done.set()  # taken up again, the line would hold room for a trial that is gone
            return list(answer.get("removed") or ()), list(answer.get("left") or ())

    def close(self) -> None:
        """End the line. Without `remove` before it, the keeper removes what the trial made."""
        self._done.set()
        self._drop()

    def _drop(self) -> None:
        with self._lock:
            if self.line is not None:
                self.line.close()
                self.line = None
