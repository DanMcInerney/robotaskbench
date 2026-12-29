"""A solver, and its run in its box.

A solver is an image and a command. RTB makes a box from the image and runs the command in it, as the image's own user,
in `/work`, with the first task's text on its stdin. The image needs a POSIX shell, `sleep`, `stat` and `chown`, and an
entrypoint that runs what it is given. RTB's own is used if none is named.

The command finds the robot at `ROBOT_HOST`, by the product's own interface, its task channel at `RTB_TASKS`, and the
internet through `HTTPS_PROXY`, unless its run says none.

A secret goes to the one `docker exec` as `-e NAME`: it is in no command line, container config or image, and its value
is replaced in all that is kept, as a login's is (login.py). Naming one is the consent to spend with it: nothing else
stands before a paid run."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from ..core import stopping, untrusted
from ..core.usage import Usage
from ..exits import said
from ..hosts import docker_cli, machine
from ..hosts.child import Child
from . import login, scrub, signals as sigs
from .network import WayOut
from .share import Share

# What is kept of each stream: twice the longest transcript seen (measured: 29 MB, with the pictures it looked at)
MOST_CHARS = 64 * 1024 * 1024
WORK = "/work"
WORK_KEEP_BYTES = 256 * 1024 * 1024  # of `/work`, the most a record keeps
NAME = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"  # an environment variable's characters


@dataclass
class Solver:
    """A solver as a run names it. `share`, `internet` and `reach` are its box's (share.py, network.py)."""

    name: str
    image: str | None = None
    command: list[str] | str = field(default_factory=list)  # split as a shell would, with no variables or pipes
    secrets: list[str] = field(default_factory=list)
    logins: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    share: dict = field(default_factory=dict)
    internet: bool = True
    reach: list[str] = field(default_factory=list)
    mount: str | None = None  # a folder of this machine, read-only at /opt/solver (`--dev`)
    unsealed: bool = False  # so mounted: never a leaderboard's score

    @classmethod
    def of(cls, given: dict, *, here: bool = True) -> Solver:
        """A solver as a file or a caller gives it, checked. `here`: see `check`."""
        name, known = given.get("name", "(no name)"), [f.name for f in fields(cls)]
        if unknown := [key for key in given if key not in known]:
            raise ValueError(f"solver {name}: no key {', '.join(map(str, unknown))}; its keys are {', '.join(known)}")
        try:
            solver = TypeAdapter(cls).validate_python(given)
        except ValidationError as e:
            raise ValueError(f"solver {name}: {said(e)}") from None
        solver.check(here)
        return solver

    def __post_init__(self) -> None:
        if isinstance(self.command, str):
            try:
                self.command = shlex.split(self.command)
            except ValueError as e:  # a quote left open
                raise ValueError(f"command {self.command!r}: {e}") from None
        if self.mount is not None:
            self.unsealed = True

    def check(self, here: bool = True) -> None:
        """Refuse a solver that cannot run. `here`: its secrets and logins must be on this machine too."""
        for name in [*self.secrets, *self.env]:
            if not name or name[0].isdigit() or any(c not in NAME for c in name):
                raise ValueError(f"solver {self.name}: {name!r} is no environment variable's name")
        if both := sorted(set(self.secrets) & set(self.env)):
            raise ValueError(f"solver {self.name}: {both} are both secrets and env: one or the other")
        if here and (missing := [name for name in self.secrets if not os.environ.get(name)]):
            raise ValueError(f"solver {self.name}: secrets not in the environment: {missing}")
        if here and (short := [name for name in self.secrets if len(os.environ[name]) < login.TOKEN_CHARS]):
            # its value is replaced wherever the trial keeps it, and a short one would be inside other text too
            raise ValueError(f"solver {self.name}: secrets {short} are each under {login.TOKEN_CHARS} characters, and "
                             "a secret's value is replaced wherever its trial keeps it, inside other text too: give "
                             "a longer one, or give it as env, which the record keeps as it is")
        try:
            login.check(self.logins, here)
        except ValueError as e:
            raise ValueError(f"solver {self.name}: {e}") from None
        try:
            self.box_share, self.way_out  # noqa: B018 (each raises for what is wrong with it)
        except (TypeError, ValueError) as e:
            raise ValueError(f"solver {self.name}: {e}") from None
        if self.mount is not None and here and not Path(self.mount).exists():
            raise ValueError(f"solver {self.name}: dev mount path does not exist: {self.mount}")

    @property
    def box_share(self) -> Share:
        return Share(**self.share)

    @property
    def way_out(self) -> WayOut:
        return WayOut.of(self.internet, self.reach)

    def box_key(self) -> str:
        """What the keeper counts this solver's boxes' use by: its name, and a digest of its configuration."""
        payload = json.dumps(
            {
                "image": self.image or "",
                "command": list(self.command),
                "env": sorted(self.env.items()),
                "secrets": sorted(self.secrets),
                "logins": sorted(self.logins),
                "share": asdict(self.box_share),
                "mount": self.mount or "",
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"{self.name}:{hashlib.sha256(payload).hexdigest()[:8]}"


def box_key(solvers: Iterable[Solver]) -> str | None:
    keys = sorted(s.box_key() for s in solvers)
    return "+".join(keys) if keys else None


def image_of(solver: Solver) -> str:
    from ..install import images

    return solver.image or images.ref("agent")


def version(solver: Solver) -> str:
    """The exact image that runs: its name and id."""
    image = image_of(solver)
    found = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", image], capture_output=True, text=True,
                           **machine.host().apart())
    if found.returncode != 0:
        raise RuntimeError(f"the solver's image {image} isn't on this machine: build it first")
    return f"{image}@{found.stdout.strip()}"


def command_of(solver: Solver) -> list[str]:
    """The words a solver's run starts: its `command`, or its image's own (CMD)."""
    if solver.command:
        return list(solver.command)
    image = image_of(solver)
    found = subprocess.run(["docker", "image", "inspect", "-f", "{{json .Config.Cmd}}", image], capture_output=True,
                           text=True, **machine.host().apart())
    words = json.loads(found.stdout or "null") if found.returncode == 0 else None
    if not words:
        raise RuntimeError(f"solver {solver.name}: it names no command, and its image {image} has none of its own (CMD)")
    return [str(word) for word in words]


def run(solver: Solver, task: str, box: str, timeout_s: float, ended: threading.Event | None = None,
        lent: login.Lent | None = None, live: Path | None = None) -> Ran:
    """Run the solver's command in its container `box`, until `timeout_s` or ENDED_GRACE_S after `ended` is set. `lent`
    is the logins its trial lent the box; `live`, the folder its transcript is written in as it comes. The secrets' and
    logins' strings are replaced in what is kept, and a login the box refreshed is given back."""
    secrets = {name: os.environ[name] for name in solver.secrets}
    lent = login.Lent(box) if lent is None else lent
    if lent.box != box or sorted(lent.given) != sorted(solver.logins):
        raise ValueError(f"solver {solver.name}'s logins {solver.logins} are lent to its box {box} by its trial "
                         f"(rtb/trial/trial.py's `logins`), and these were lent to {lent.box}: {sorted(lent.given)}")
    words = scrub.words(solver.secrets, [lent])

    def scrubbed(text: str) -> str:
        return scrub.text(text, words)

    argv = ["docker", "exec", "-i", "-w", WORK, *(arg for k, v in solver.env.items() for arg in ("-e", f"{k}={v}")),
            *(arg for name in solver.secrets for arg in ("-e", name)), box, *command_of(solver)]
    ran, left = None, None
    try:
        ran = run_command(argv, Path.cwd(), task, timeout_s, secrets, most=MOST_CHARS, ended=ended, live=live,
                          scrub=scrubbed)
    finally:
        if ran is None or ran.stopped is not None:
            left = end_programs(box)  # before its login is read back, or it could refresh it after
        notes = login.give_back(lent)
    ran.stdout, ran.stderr = scrubbed(ran.stdout), scrubbed(ran.stderr)
    ran.notes = [*([left] if left else []), *notes]
    return ran


END_S = 10.0  # for each `docker exec` that ends a box's programs
# Every process the shell's user may signal, but the shell and the box's first (kill(-1)); none left is no failure
END_ALL = "kill -9 -1 2>/dev/null; exit 0"


def end_programs(box: str) -> str | None:
    """End every process in the box but its first, which keeps it up for its `/work` to be read: ending a `docker exec`
    leaves what it started running. As the box's user and then as root, since a box with no capability needs both.
    Returns what could not be done, after which the box is killed whole."""
    failed = []
    for user in ((), ("-u", "0")):
        try:
            done = subprocess.run(["docker", "exec", *user, box, "sh", "-c", END_ALL], capture_output=True, text=True,
                                  errors="replace", timeout=END_S, **machine.host().apart())
        except (OSError, subprocess.SubprocessError) as why:
            failed.append(f"{type(why).__name__}: {why}")
            continue
        if done.returncode != 0:
            failed.append((done.stderr or done.stdout).strip()[-200:] or f"exit {done.returncode}")
    if not failed:
        return None
    if (seen := docker_cli.state(box)) is not None and not seen[0]:
        return None
    try:
        docker_cli.docker("kill", box, check=False, timeout=END_S)
    except subprocess.TimeoutExpired:
        pass
    return f"the box's programs could not be ended one by one ({'; '.join(failed)}): the box was killed whole"


LINE_CHARS = 100  # what a kept line counts beside its characters: its objects' memory
READ_CHARS = 65536  # `read(n)` makes room for all of n first
READ_GRACE_S = 5.0  # for a stopped solver's readers to finish
ENDED_GRACE_S = 30.0  # how long a solver runs on once its trial has ended, to report what it spent
WAIT_STEP_S = 0.2
ALLOWANCE, ENDED = "allowance", "ended"  # why a solver was stopped
_ON_SIGNAL: ContextVar[Callable[[sigs.SolverSignal], None] | None] = ContextVar("rtb_on_signal", default=None)


@contextmanager
def observing_signals(callback: Callable[[sigs.SolverSignal], None]):
    """In the block, `callback` hears of each call that the model's provider refuses, as it happens."""
    token = _ON_SIGNAL.set(callback)
    try:
        yield
    finally:
        _ON_SIGNAL.reset(token)


def _open_tee(live: Path | None) -> tuple | None:
    """The files the transcript and stderr are written to as they come. Without them the record is still whole."""
    if live is None:
        return None
    opened = []
    try:
        for name in ("transcript.jsonl", "transcript.times", "agent_stderr.txt"):
            opened.append(open(live / name, "w", encoding="utf-8"))
        return tuple(opened)
    except OSError:
        for f in opened:
            f.close()
        return None


@dataclass
class Ran:
    stdout: str  # the transcript
    stderr: str
    exit_code: int | None  # None when the solver was stopped
    stopped: str | None = None  # ALLOWANCE or ENDED; None: it exited by itself
    times: list[float] = field(default_factory=list)  # when each of the transcript's lines came: s from the launch
    started_at: float | None = None  # the launch, by `time.time()`
    seconds: float = 0.0  # from the launch to its end
    dropped: int = 0  # characters past the most that is kept
    notes: list[str] = field(default_factory=list)  # what its logins did
    signals: list[sigs.SolverSignal] = field(default_factory=list)  # its model's provider's refusals


def run_command(cmd: list[str], work: Path, prompt: str, timeout_s: float, env: dict | None = None,
                most: int = sys.maxsize, ended: threading.Event | None = None, live: Path | None = None,
                scrub: Callable[[str], str] = str) -> Ran:
    """Run a command with `prompt` on its stdin, until it exits or is stopped, and keep what it printed: the first
    `most` characters of each stream. The rest is read and dropped, so a flood can't fill the runner's memory or disk.
    Each line is also written in the folder `live` as it comes, through `scrub`.

    A terminal's Ctrl-C never reaches the command, and whatever it started ends with it. An operator's stop ends it and
    is raised here (`Stopped`)."""
    stop, cut = stopping.current(), threading.Event()
    stop.check()
    started_at, t0 = time.time(), time.perf_counter()
    agent = Child(cmd, start=False, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                  text=True, encoding="utf-8", errors="replace", env={**os.environ, **(env or {})})

    def cut_it() -> None:
        if agent.poll() is None:
            cut.set()
        agent.end()

    got, err = [], []  # (when, line) for each line of the transcript; stderr's pieces
    dropped = [0, 0]  # of each stream
    signals: list[sigs.SolverSignal] = []
    on_signal = _ON_SIGNAL.get()

    def observe(line: str, source: str, when: float) -> None:
        try:
            if (signal := sigs.inspect_line(line, source=source, t_s=when)) is None:
                return
            if len(signals) < sigs.MAX_SIGNALS:
                signals.append(signal)
            if on_signal is not None:
                on_signal(signal)
        except Exception:  # noqa: BLE001 (nothing a solver prints may stop its output being read)
            pass

    def drop(stream, at: int) -> None:
        while more := stream.read(READ_CHARS):
            dropped[at] += len(more)

    tee = None
    try:
        agent.start()
        tee = _open_tee(live)  # to follow the solver at work; the record is written after it

        def feed() -> None:
            try:
                agent.stdin.write(prompt)
                agent.stdin.close()
            except OSError:  # it exited without reading it all
                pass

        def read() -> None:
            left = most
            while left > 0 and (line := agent.stdout.readline(left)):
                left -= len(line) + LINE_CHARS
                when = round(time.perf_counter() - t0, 3)
                got.append((when, line))
                observe(line, "stdout", when)
                if tee is not None:
                    try:
                        tee[0].write(scrub(line))
                        tee[0].flush()
                        tee[1].write(f"{when:.3f}\n")
                        tee[1].flush()
                    except (OSError, ValueError):  # a full disk, or closed at the stop
                        pass
            drop(agent.stdout, 0)

        def read_err() -> None:
            left = most
            while left > 0 and (more := agent.stderr.readline(min(left, READ_CHARS))):
                left -= len(more)
                err.append(more)
                observe(more, "stderr", round(time.perf_counter() - t0, 3))
                if tee is not None:
                    try:
                        tee[2].write(scrub(more))
                        tee[2].flush()
                    except (OSError, ValueError):
                        pass
            drop(agent.stderr, 1)

        readers = [threading.Thread(target=read, daemon=True), threading.Thread(target=read_err, daemon=True)]
        for thread in [threading.Thread(target=feed, daemon=True), *readers]:
            thread.start()
        with stop.ending(cut_it):
            stopped = _waited(agent, readers, t0 + timeout_s, ended)
        if stopped is not None or cut.is_set():
            agent.end()
            for thread in readers:
                thread.join(timeout=READ_GRACE_S)
        if cut.is_set():
            raise stopping.Stopped
    finally:
        agent.end()
        for f in tee or ():
            f.close()
    got = list(got)  # a stopped agent's reader may still be at it
    return Ran("".join(line for _, line in got), "".join(list(err)), agent.returncode if stopped is None else None,
               stopped=stopped, times=[when for when, _ in got], started_at=started_at,
               seconds=round(time.perf_counter() - t0, 3), dropped=sum(dropped),
               signals=list(signals))


def _waited(agent: Child, readers: list[threading.Thread], deadline: float,
            ended: threading.Event | None) -> str | None:
    """Wait for the agent to exit and its output to end, which a program it left running may hold open. Returns why it
    is to be stopped, if it is; `deadline` is on `time.perf_counter`'s clock."""
    grace_ends = None
    while agent.poll() is None or any(thread.is_alive() for thread in readers):
        now = time.perf_counter()
        if grace_ends is None and ended is not None and ended.is_set():
            grace_ends = now + ENDED_GRACE_S
        if now >= deadline:
            return ALLOWANCE
        if grace_ends is not None and now >= grace_ends:
            return ENDED
        step = min(WAIT_STEP_S, deadline - now)
        if agent.poll() is None:
            try:
                agent.wait(timeout=step)
            except subprocess.TimeoutExpired:
                pass
        else:
            next(thread for thread in readers if thread.is_alive()).join(timeout=step)
    return None


def final_usage(stderr: str) -> Usage | None:
    """The solver's last report of what it spent, from its stderr: as untrusted as its channel's."""
    marker = "\nrtb-final-usage "
    at = stderr.rfind(marker)
    if at < 0:
        return None
    start = at + len(marker)
    end = stderr.find("\n", start, start + 1024)
    if end < 0:
        return None
    try:
        fields = untrusted.loads(stderr[start:end])
        usage = Usage.reported(fields)
        return usage if any(value is not None for value in fields.values()) else None
    except (TypeError, ValueError):  # no mapping, or not of these fields
        return None


