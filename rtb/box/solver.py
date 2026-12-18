"""A solver, and its run in its box.

**A solver is an image and a command** (`Solver`). RTB makes a box from the image (rtb/trial/), on its robot's
network, and runs the command there, as the image's own user, in `/work`, with the first task's text on its stdin
(rtb/box/task.py). The image needs a POSIX shell, `sleep`, `stat` and `chown`, and an entrypoint that runs what it is
given; RTB's own box image (docker/agent.Dockerfile: ROS 2 Jazzy, each product's client library, Node, Claude Code
and Codex) gives those, and a solver builds `FROM` it or brings its own. With no `image` the solver runs in RTB's
own; with no `command`, the image's own (its CMD). What the command finds:

- the robot at `ROBOT_HOST`, by the product's own interface, as any program of its owner's on the same Wi-Fi;
- the task channel, a Unix socket at `RTB_TASKS`, and `rtb-task` for it in its path (rtb/core/channel.py);
- `/work`, empty, its own; after the trial it is kept in the record, up to `WORK_KEEP_BYTES`;
- the internet through `HTTPS_PROXY`, unless its run says none (`internet`), and the addresses its run names
  (`reach`: rtb/box/network.py);
- its share of the machine (`share`: rtb/box/share.py), which its first task states;
- each variable its run names (`env`), and each secret (`secrets`);
- each login its run names (`logins`): a copy of this machine's, in its own home (rtb/box/login.py).

It exits after its last close, or it is stopped: `ENDED_GRACE_S` after its trial ends (its last close and the hold
window after it, or the limit), which leaves it time to report what it spent, or at its wall-clock allowance. A world
whose trial is over can change nothing a solver does, so nothing of the trial is kept waiting for one that thinks on.
Stopped, every program in its box is ended, and so is any it left running once its trial is over (`end_programs`).
What it prints is its transcript, its first MOST_CHARS characters (and as much of its stderr), written into the
trial's folder line by line as it comes (`transcript.jsonl`, `transcript.times`), so a solver can be followed at work
(`tail -f`).

**Secrets.** `secrets` names environment variables of the process that starts the run. Each is given to the one
`docker exec` as `-e NAME`, whose value the Docker client reads from its own environment: so it is in no command line,
in no container's config (`docker inspect`) and in no image layer, and the record keeps only its name. A value is
replaced by `[secret]` in what the solver printed before that is kept. Naming one is the consent to spend with it:
nothing else stands before a paid run. A solver has the internet, so a key it is given should carry a spend limit.

**Logins.** A coding agent that signs in with its maker's account (Codex's ChatGPT login, Claude Code's) is lent this
machine's login for its run, and nothing else of the home it is kept in (rtb/box/login.py): its strings are scrubbed
as a secret's value is, the record keeps its name alone, and a login the agent refreshed is given back. Naming one is
the consent to spend that account's plan, as naming a secret is.

**Cost** is self-reported. A solver can send `usage` on its task channel. Coding agents finish accounting at
exit and write a final snapshot to stderr, which the runner still collects after the world has ended.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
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

# Of each of its streams, what is kept: twice the longest transcript kept on this machine (30 November 2026: 29 MB, of an
# agent's, with the pictures it looked at in it)
MOST_CHARS = 64 * 1024 * 1024
WORK = "/work"  # a box's own folder, where its solver starts
WORK_KEEP_BYTES = 256 * 1024 * 1024  # of `/work`, what a record keeps: a larger one is left out, and the record says so
NAME = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"  # an environment variable's characters


@dataclass
class Solver:
    """A solver as a run names it (the module's text): its `name` in the run's report, its `image` (None: RTB's own
    box image) and `command` (its words, or one text split into them as a shell would, nothing else of a shell's:
    no variables, no pipes; empty: the image's own), the `secrets`, `logins` (rtb/box/login.py) and `env` its command
    is given, and its box's `share` (rtb/box/share.py's fields), `internet` and `reach` (rtb/box/network.py)."""

    name: str
    image: str | None = None
    command: list[str] | str = field(default_factory=list)  # once made, its words
    secrets: list[str] = field(default_factory=list)
    logins: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    share: dict = field(default_factory=dict)
    internet: bool = True
    reach: list[str] = field(default_factory=list)
    mount: str | None = None  # local host directory bind-mounted RO at /opt/solver for `--dev` (unsealed)
    unsealed: bool = False  # True when running with a live host bind-mount (`--dev`): never a sealed leaderboard score

    @classmethod
    def of(cls, given: dict, *, here: bool = True) -> Solver:
        """A solver as a file or a caller gives it, checked: its keys, what each holds, and `check` (`here`: with its
        secrets in this process's environment and its logins on this machine, which a file's check alone does not
        need). A ValueError names the solver and what is wrong."""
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
                raise ValueError(f"command {self.command!r}: {e}") from None  # `of` names the solver
        if self.mount is not None:
            self.unsealed = True

    def check(self, here: bool = True) -> None:
        """Raise, by name, for a solver that cannot run: before anything is built or started. `here`: its secrets must
        be in this process's environment too, and its logins on this machine, as they must where it runs."""
        for name in [*self.secrets, *self.env]:
            if not name or name[0].isdigit() or any(c not in NAME for c in name):
                raise ValueError(f"solver {self.name}: {name!r} is no environment variable's name")
        if both := sorted(set(self.secrets) & set(self.env)):
            raise ValueError(f"solver {self.name}: {both} are both secrets and env: one or the other")
        if here and (missing := [name for name in self.secrets if not os.environ.get(name)]):
            raise ValueError(f"solver {self.name}: secrets not in the environment: {missing}")
        if here and (short := [name for name in self.secrets if len(os.environ[name]) < login.TOKEN_CHARS]):
            # its value is replaced wherever the trial keeps it (rtb/box/scrub.py): a short one would be replaced
            # inside other text too, a record's numbers and words among it (2 December 2026)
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
        """Stable keeper budget key for this solver's box: its name plus a digest of its box configuration."""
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
    """Combined keeper budget key for one or more solvers sharing a trial (single owner)."""
    keys = sorted(s.box_key() for s in solvers)
    return "+".join(keys) if keys else None


def image_of(solver: Solver) -> str:
    """The image a solver's box is made from: its own, or this tree's box image."""
    from ..install import images

    return solver.image or images.ref("agent")


def version(solver: Solver) -> str:
    """The exact image that runs: its name and id. Raises for one that isn't on this machine (no trial starts)."""
    image = image_of(solver)
    found = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", image], capture_output=True, text=True,
                           **machine.host().apart())
    if found.returncode != 0:
        raise RuntimeError(f"the solver's image {image} isn't on this machine: build it first")
    return f"{image}@{found.stdout.strip()}"


def command_of(solver: Solver) -> list[str]:
    """The words a solver's run starts: its `command`, or its image's own (CMD). Raises for an image with none."""
    import json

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
        lent: login.Lent | None = None) -> Ran:
    """Run the solver's command in its box (the container `box`), in `WORK`, with its `env`, each secret by name
    alone, and the first task's text on its stdin; it is stopped at `timeout_s`, or ENDED_GRACE_S after `ended` is set
    (its trial's end), what it printed kept. Its logins are `lent`, which its trial lent the box as it started it,
    before any clock (rtb/box/login.py), and none where it has none. Each secret's value, and each login's strings, are
    replaced by rtb/box/scrub.py's SECRET_MARK in what is kept, as it comes and at the end (and once more over all the
    trial keeps, rtb/box/scrub.py); a login the box refreshed is given back, and `notes` say so."""
    secrets = {name: os.environ[name] for name in solver.secrets}  # `Solver.check` found them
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
        with scrubbing(scrubbed):  # the transcript written as it comes, too
            ran = run_command(argv, Path.cwd(), task, timeout_s, secrets, most=MOST_CHARS, ended=ended)
    finally:
        if ran is None or ran.stopped is not None:  # stopped, by its allowance, its trial's end or an operator
            left = end_programs(box)  # before its login is read back: nothing of it refreshes the login after
        notes = login.give_back(lent)
    ran.stdout = scrubbed(ran.stdout)
    ran.stderr = None if ran.stderr is None else scrubbed(ran.stderr)
    ran.notes = [*([left] if left else []), *notes]
    return ran


END_S = 10.0  # each `docker exec` that ends a box's programs (`end_programs`), at the most
# Every process the shell's user may signal, but the shell itself and the box's first (Linux's kill(-1)); none left to
# end is no failure
END_ALL = "kill -9 -1 2>/dev/null; exit 0"


def end_programs(box: str) -> str | None:
    """Every process in the box `box` ended but its first (`sleep infinity`, which keeps it up for its `/work` and its
    counts to be read): `kill -9 -1`, as the box's user and then as root, which a box with no capability (a match's)
    needs both of. Its solver's runner kills only the `docker exec` that started the solver, and Docker leaves what
    that started running: until 2 December 2026 a stopped solver's programs, and those an exited one left behind (Codex
    started a controller of its own in the background), ran on, writing to `/work`, refreshing a lent login and
    calling the internet, until the box was removed at the end of the trial's teardown. None, or what could not be
    done, after which the box is killed whole (its files can still be read); nothing, for a box that has stopped."""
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
        return None  # stopped already: nothing in it runs
    try:
        docker_cli.docker("kill", box, check=False, timeout=END_S)
    except subprocess.TimeoutExpired:
        pass
    return f"the box's programs could not be ended one by one ({'; '.join(failed)}): the box was killed whole"


LINE_CHARS = 100  # what a line kept counts beside its own characters (`run_command`): its objects' memory
READ_CHARS = 65536  # read at once, where it isn't by the line: `read(n)` makes room for all of n first
READ_GRACE_S = 5.0  # an agent stopped: how long its output's readers then have to finish
ENDED_GRACE_S = 30.0  # how long a solver runs on once its trial has ended, to report what it spent and exit
WAIT_STEP_S = 0.2  # how often a solver's runner looks whether its trial has ended
ALLOWANCE, ENDED = "allowance", "ended"  # why a solver was stopped (`Ran.stopped`): its allowance, or its trial's end
# Where the runner writes the transcript as it comes (an episode's folder; None: nowhere), and what it does to each line
# first. Context variables, so a trial in a run's thread sets its own and no harness's signature changes.
_LIVE_DIR: ContextVar[Path | None] = ContextVar("rtb_live_transcript", default=None)
_SCRUB: ContextVar[Callable[[str], str] | None] = ContextVar("rtb_live_scrub", default=None)
_ON_SIGNAL: ContextVar[Callable[[sigs.SolverSignal], None] | None] = ContextVar("rtb_on_signal", default=None)
HEALTHY_DEBOUNCE_S = 3.0  # minimum spacing between live `turn_healthy` callbacks to avoid wire chatter


@contextmanager
def live_transcript(out_dir: Path):
    """While open, `run_command` writes the agent's transcript into `out_dir` line by line as it comes."""
    token = _LIVE_DIR.set(Path(out_dir))
    try:
        yield
    finally:
        _LIVE_DIR.reset(token)


@contextmanager
def scrubbing(scrub: Callable[[str], str]):
    """While open, each line `run_command` writes as it comes goes through `scrub` first."""
    token = _SCRUB.set(scrub)
    try:
        yield
    finally:
        _SCRUB.reset(token)


@contextmanager
def observing_signals(callback: Callable[[sigs.SolverSignal], None]):
    """While open, `run_command` invokes `callback(signal)` live as upstream 429/5xx/quota/turn signals appear."""
    token = _ON_SIGNAL.set(callback)
    try:
        yield
    finally:
        _ON_SIGNAL.reset(token)


def _open_tee(live: Path | None) -> tuple | None:
    """The live transcript and stderr files (`transcript.jsonl`, `transcript.times`, `agent_stderr.txt`), or None when
    there is no folder or they can't be opened (the record is kept whole all the same)."""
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
    """A solver's run in its box, as it left it."""

    stdout: str  # the transcript
    stderr: str | None  # kept even when the solver was stopped (streamed live to agent_stderr.txt)
    exit_code: int | None  # None when the solver was stopped
    stopped: str | None = None  # why it was stopped (ALLOWANCE, ENDED); None: it exited by itself
    times: list[float] = field(default_factory=list)  # when each of the transcript's lines came: s from the launch
    started_at: float | None = None  # the launch, on the wall's clock (`time.time()`): `times` + this is a line's
    dropped: int = 0  # characters it printed past the most its runner keeps (`run_command`)
    notes: list[str] = field(default_factory=list)  # what its box's logins did (rtb/box/login.py's `give_back`)
    signals: list[sigs.SolverSignal] = field(default_factory=list)  # live upstream error/rate-limit signals observed




def run_command(cmd: list[str], work: Path, prompt: str, timeout_s: float, env: dict | None = None,
                most: int = sys.maxsize, ended: threading.Event | None = None) -> Ran:
    """Run the agent in `work` with the prompt on stdin, the harness's own `env` over the clean one; at the timeout, or
    ENDED_GRACE_S after `ended` is set, it is stopped, keeping what it printed (`Ran.stopped` says which). Its output
    is read a line at a time as it comes, so each line's arrival is kept (`times`, from the launch, at `started_at` on
    the wall's clock, so a line lines up with the world's log), and the prompt and stderr each have a thread of their
    own, so neither pipe can fill and stall it. Of each of its two
    streams the first `most` characters are kept, a line counted as LINE_CHARS more; the rest is read and dropped
    (`dropped`), so one that floods them can't fill the runner's memory or its disk, and end every other trial of its
    run: until 30 November 2026 a solver that printed /dev/zero put 7.3 GB in both in 4 s (a Spark).

    The agent is a `Child` (rtb/hosts/child.py): a terminal's Ctrl-C never reaches it, and whatever it started and left
    running ends with it, however it ended. An operator's stop (rtb/core/stopping.py) ends it at once and is raised here
    as `Stopped`, once what it had printed is in the episode's folder; one that comes before the launch starts nothing."""
    stop, cut = stopping.current(), threading.Event()
    stop.check()
    started_at, t0 = time.time(), time.perf_counter()
    agent = Child(cmd, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                  text=True, encoding="utf-8", errors="replace", env={**os.environ, **(env or {})})

    def cut_it() -> None:
        if agent.poll() is None:  # it had not ended by itself
            cut.set()
        agent.end()

    got, err = [], []  # (when, line) for each line of the transcript; stderr's pieces
    dropped = [0, 0]  # of each stream
    seen_signals: list[sigs.SolverSignal] = []
    sig_lock = threading.Lock()
    last_healthy = [-HEALTHY_DEBOUNCE_S]
    on_signal = _ON_SIGNAL.get()

    def _observe(raw: str, source: str, when: float) -> None:
        try:
            sig = sigs.inspect_line(raw, source=source, t_s=when)
        except Exception:  # noqa: BLE001 (signal observation must never break pipe draining)
            return
        if sig is None:
            return
        emit = True
        with sig_lock:
            if sig.kind is sigs.SignalKind.TURN_HEALTHY:
                if when - last_healthy[0] < HEALTHY_DEBOUNCE_S:
                    emit = False
                else:
                    last_healthy[0] = when
            elif len(seen_signals) < 64:
                seen_signals.append(sig)
        if emit and on_signal is not None:
            try:
                on_signal(sig)
            except Exception:  # noqa: BLE001
                pass

    def drop(stream, at: int) -> None:
        while more := stream.read(READ_CHARS):
            dropped[at] += len(more)

    tee = None
    try:  # the agent is this call's to end: whatever fails from here, a signal in its wait among them, kills it
        scrub = _SCRUB.get() or (lambda text: text)
        tee = _open_tee(_LIVE_DIR.get())  # the agent at work, to follow, never the record (`_keep` writes that)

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
                _observe(line, "stdout", when)
                if tee is not None:
                    try:
                        tee[0].write(scrub(line))
                        tee[0].flush()
                        tee[1].write(f"{when:.3f}\n")
                        tee[1].flush()
                    except (OSError, ValueError):  # a full disk, or closed at the stop: the record is kept whole
                        pass
            drop(agent.stdout, 0)

        def read_err() -> None:
            left = most
            while left > 0 and (more := agent.stderr.readline(min(left, READ_CHARS))):
                left -= len(more)
                err.append(more)
                _observe(more, "stderr", round(time.perf_counter() - t0, 3))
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
    got, err_text = list(got), "".join(list(err))
    out, times = "".join(line for _, line in got), [when for when, _ in got]
    if stopped is not None:
        return Ran(out, err_text, None, stopped=stopped, times=times, started_at=started_at,
                   dropped=sum(dropped), signals=list(seen_signals))
    return Ran(out, err_text, agent.returncode, times=times, started_at=started_at,
               dropped=sum(dropped), signals=list(seen_signals))


def _waited(agent: Child, readers: list[threading.Thread], deadline: float,
            ended: threading.Event | None) -> str | None:
    """Wait for the agent to exit and its output to end (a program it left running may hold that open): None, or why
    it is to be stopped: its allowance ran out (`deadline`, on `time.perf_counter`'s clock), or its trial ended
    ENDED_GRACE_S before (`ended`, set as the trial ends)."""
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
    """A complete, bounded exit receipt for this solver alone. Treat it like an untrusted channel report."""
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
    except ValueError:
        return None


def transcript_events(path: Path) -> Iterator[dict]:
    """The JSON objects of a transcript, one a line, their text made safe (rtb/core/untrusted.py), skipping any line that
    is none. A line ends at a newline alone: JSON may hold the others `splitlines` takes (U+0085, U+2028), and until 30
    November 2026 one of those in what a model wrote cut its event in two, and neither half was read."""
    for line in path.read_text(encoding="utf-8", errors="replace").split("\n"):
        try:
            event = untrusted.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event
