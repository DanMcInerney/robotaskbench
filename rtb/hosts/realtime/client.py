"""The physics process's side of the devices process: `HostClient`, which a kit
(kit.py) holds. It starts the devices process (devices.py, whose text has the messages), paces the physics' steps on the wall,
and keeps what the process pushes: each second's row as the second ends, each unit's exit as it comes. It asks for the rest
(the report, the gap, the kit's own) and never for a robot's answer, which the devices process gives from the tables with
nothing the physics does in its way.

**What the client alone knows** is the physics' own: how late each step started (`lag`) and how long the kit's work between
two steps took (`step`), by the second the step was due in; in a match, two robots against one world, where a step's work
is both kits' and the physics', also the longest its own kit's control took (`control`, `note_control`: kit.py's
`JointBoot`); and, for a robot with `Mailbox` nodes, the mailboxes (mailbox.py),
which it makes and keeps: at each step it publishes the plant's replies and takes the frames the program left, counted by the
step's second too, with a command the plant refuses. `report` puts them in the rows, which are otherwise the devices process's,
so a report is whole whatever the process did.

**A process that fails** is RTB's own failure, never the solver's: it ended (its end of the channel closed), it didn't answer
an ask in time, or nothing came from it for `SILENT_NS`, when a row comes each second. The first of these is `failed`, `{"t_s"
on the host's clock, "why"}`; the process is killed, which ends the robot's container with it; and the episode runs on, paced
and unserved, to its end, where the gate makes it void by name (`devices_failed`, gate.py). Before the ready line the kit fails
the boot instead (kit.py's `_alive`), so the seal tries again with new containers.

**A start the machine was too slow for** fails the boot too (`meet`'s `BootFailed`: a second boot with new containers,
then a void and a rerun, boots.py), since nothing of the robot is known yet: a process that runs still and has not
said hello in `HELLO_S` (its models are still being made: the Burger's run 9 s of its firmware's clock first, 0.82 s
of the wall on a DGX Spark with other work on it, one start on 30 November 2026, so a machine some 35 times slower
loses the start), one
that runs still and has not answered the meet, and a launcher that did not come, or answer, in the meet's wait. The
error says what CPU time the process and its children had used (`cpu_s`), which tells a machine too slow for the
models from one too loaded to run them, and, once there was a hello, what the models recorded of their making (the
Burger's `firmware_wall_s`). Until 30 November 2026 these were plain errors: invalid, and never run again. What would
only fail again stays a plain error: a process that said it failed, with its traceback, or ended; an ask's error
answer; and a scheduling class that is not the declaration.

**The scheduling class** the devices process and its children run at, as the kernel says it in the process's hello
(devices.py's `policies`), is kept (`policy`, in the report and so in `realtime.json`), and a boot where it is not the
robot's declaration (`Realtime.devices_priority`) fails by name (`policy_refused`): a world image older than the
declaration, a firmware's child that did not inherit the class, or a kernel that gave something else.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Callable

from ...moves import refused
from . import REFERENCE, ROOT, BootFailed, Mailbox, Realtime
from .mailbox import Boxes, Mailboxes
from .tables import Tables
from .world import MAX_CONTROL_MESSAGE, MEET_S, POLLIN, PR_SET_TIMERSLACK, Host, Logs, PollFd, Row, Timespec, ms

HELLO_S = 30.0  # how long the devices process has to start and say so
ASK_S = 5.0  # how long it has to answer an ask that waits on nothing
CLOSE_S = 2.0  # how long it has to end once told to
SILENT_NS = 3_000_000_000  # without a push, past which it has stopped: a row comes each second


def cpu_s(pid: int) -> float | None:
    """The CPU time process `pid` and the children it still has have used, s (proc(5)'s stat: utime and stime, and each
    child's of each of its threads, a firmware's among them), or None where /proc doesn't say."""
    try:
        ticks = 0
        for one in (pid, *(int(child) for task in Path(f"/proc/{pid}/task").iterdir()
                           for child in (task / "children").read_text().split())):
            fields = Path(f"/proc/{one}/stat").read_text().rsplit(")", 1)[1].split()  # after the name, which may hold spaces
            ticks += int(fields[11]) + int(fields[12])  # fields 14 and 15 of stat
        return round(ticks / os.sysconf("SC_CLK_TCK"), 2)
    except (OSError, ValueError, IndexError):
        return None


def policy_refused(robot: Realtime, policy: dict | None) -> str | None:
    """Why the devices process's reported scheduling (`policy`, devices.py's `policies`) is not what `robot` declares, or
    None: with a `devices_priority`, it and every child at SCHED_FIFO at that priority; without, all in the fair class."""
    want = ["FIFO", robot.devices_priority] if robot.devices_priority else ["fair", 0]
    if policy is None:
        return (f"the devices process did not say what it runs at, where its robot declares {want[0]} {want[1]} "
                f"(devices_priority): a world image older than this checkout?")
    wrong = {name: got for name, got in [("the devices process", policy["devices"]),
                                         *((f"its child {pid}", got) for pid, got in policy["children"].items())]
             if list(got) != want}
    if not wrong:
        return None
    return (f"the robot declares {want[0]} {want[1]} for its devices process and its children (devices_priority), and "
            + "; ".join(f"{name} runs at {got[0]} {got[1]}" for name, got in wrong.items()))


@dataclass
class _Second:
    """What the physics knows of a second its steps were due in."""

    lag: int = 0  # the most a step started late, ns
    step: int = 0  # the most the kit's work between two steps took, ns
    frames: list[int] = field(default_factory=list)  # a mailbox's frames the program left, by mailbox
    arrived: list[int] = field(default_factory=list)  # the same, by node


class ClientPhase(Enum):
    """Where a `HostClient` is in its life (`HostClient`'s text)."""

    NEW = auto()
    STARTED = auto()
    MET = auto()
    POWERED = auto()
    CLOSED = auto()


_NEXT: dict[ClientPhase, frozenset[ClientPhase]] = {
    ClientPhase.NEW: frozenset({ClientPhase.STARTED, ClientPhase.CLOSED}),
    ClientPhase.STARTED: frozenset({ClientPhase.MET, ClientPhase.CLOSED}),
    ClientPhase.MET: frozenset({ClientPhase.POWERED, ClientPhase.CLOSED}),
    ClientPhase.POWERED: frozenset({ClientPhase.CLOSED}),
    ClientPhase.CLOSED: frozenset(),
}


class HostClient(Logs):
    """Its life is one phase at a time (`phase`): new; started, the devices process running (`meet` starts it, and its
    hello's `policy` is checked there: one not the declaration leaves it started, for `close`); met, once the process
    has made the volume's contents and taken the launcher's hand; powered, from the clock's 0 (`power_on`); and closed
    (`close`, from any phase, the process ended if there was one). Once powered, `advance` once a step; `open_gap` and
    `close_gap` mark the gap's window (world.py's); `fault`, a test's; `report`, `ask_kit` and `save_logs` at the end.
    Out of their turn `meet` (but when new), `power_on` (but when met), `report`, `open_gap`, `close_gap`, `fault` and
    `gap_so_far` (but when powered) and `ask_kit` (once new and until closed) raise by name; `close` does what is left in
    any phase. `advance` and `check` check no phase, since each runs a physics step at a time (the episode's and the
    boot's): before the meet they fail on what it makes, not by name.
    Whether the process has failed (`failed`, the module's text) is apart from the phase: a failure comes when met or
    powered, and the episode runs on. `module` is the kit's devices module (its `make(layout, tables, config)`: a dotted
    name, or the path of a file), `config` what it is made with (JSON), and `tables` the world's, which the process
    opens on its side. A robot with `Mailbox` nodes gives `boxes` too, the plant's side of them
    (`RealtimeKit.mailboxes`)."""

    t0: int  # the clock's 0, the process's, from the power-on
    t0_wall: int
    pid: int  # the devices process's, once started
    policy: dict  # what the devices process and its children run at, as its hello says (devices.py), once started
    made: dict | None = None  # what its models recorded of their making, as its hello says (the Burger's `firmware_wall_s`)
    _process: subprocess.Popen
    _channel: socket.socket

    def __init__(self, robot: Realtime, module: str, tables: Tables, config: dict, *, step_ns: int, root: str = ROOT,
                 reference: bool = False, boxes: Boxes | None = None):
        if tables.fd is None:
            raise ValueError("tables with no memfd: the devices process opens the one it is handed")
        if any(isinstance(n, Mailbox) for n in robot.nodes) and boxes is None:
            raise ValueError("a robot with a mailbox and no plant side for it (`boxes`)")
        self._boxes = boxes
        self._mail = Mailboxes(robot, step_ns) if boxes is not None else None
        self.robot, self.module, self.tables, self.config, self.step_ns = robot, module, tables, config, step_ns
        self.root, self.reference = Path(root), reference
        self.reference_dir = self.root / REFERENCE if reference else None
        self._units = (*robot.units, *(robot.reference_units if reference else ()))
        self.phase = ClientPhase.NEW
        self.failed: dict | None = None
        self._silent = False  # the failure is its silence, from a process that ran still: no answer to an ask in time
        self.exits: dict[str, int] = {}  # a unit's exit, by the launcher's word, as the process pushed it
        self.exit_ns: dict[str, int] = {}  # and when it came, on the host's clock
        self.again: dict[str, int] = {}
        self.launcher_gone = False
        self.launcher_gone_ns: int | None = None  # and when it went, on the host's clock
        self._rows: list[list] = []  # the process's, as each second ended
        self._mine: dict[int, _Second] = {}  # the physics' own, by the second a step was due in
        self._control: dict[int, int] = {}  # in a match, the longest its own kit's control took, ns, by the same second
        self.refused: dict[str, int] = {}  # what the plant refused of a mailbox's frames, by why
        self.first_refusals: list[str] = []  # the first few, for a person reading
        self._heard_ns = 0
        self._stepped_at: int | None = None
        self._asked = 0
        libc = ctypes.CDLL(None)
        self._prctl, self._ppoll = libc.prctl, libc.ppoll
        self._ppoll.argtypes = (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)
        self._ts = Timespec()
        self._poll = (PollFd * 1)()

    def _to(self, new: ClientPhase, call: str) -> None:
        """The move to `new` that `call` makes, which raises by name out of its turn."""
        if new not in _NEXT[self.phase]:
            raise refused("HostClient", call, self.phase)
        self.phase = new

    # ---------------------------------------------------------------- the start
    def meet(self, wait_s: float = MEET_S) -> None:
        """Starts the devices process and has it meet the launcher, which takes up to `wait_s`. A process that runs
        still and is silent past its time, and a launcher that did not come, fail the boot (`BootFailed`); what would
        only fail again is a plain error (the module's text)."""
        if self.phase is not ClientPhase.NEW:
            raise refused("HostClient", "meet", self.phase)
        mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:  # the channel's two ends are closed if no process is started to hold one
            mine.setblocking(False)
            fds = (theirs.fileno(), self.tables.fd,
                   *(() if self._mail is None else (self._mail.publish_fd, self._mail.commands_fd)))
            self._process = subprocess.Popen([sys.executable, "-I", "-m", "rtb.hosts.realtime.devices", *map(str, fds)],
                                             pass_fds=fds, stdin=subprocess.DEVNULL)
        except BaseException:
            mine.close()
            theirs.close()
            raise
        self._channel, self._poll[0].fd, self._poll[0].events = mine, mine.fileno(), POLLIN
        self._to(ClientPhase.STARTED, "meet")  # the process and its channel are `close`'s to end from here
        theirs.close()
        self.pid = self._process.pid
        start = json.dumps({"start": {"robot": self.robot.to_json(), "reference": self.reference, "root": str(self.root),
                                      "module": self.module, "layout": self.tables.layout.to_json(),
                                      "config": self.config}}).encode()
        if len(start) > MAX_CONTROL_MESSAGE:
            raise ValueError(f"a start message of {len(start)} bytes, past a message's {MAX_CONTROL_MESSAGE}")
        self._send(start)
        hello = self._await(lambda m: "hello" in m, HELLO_S)
        if hello is None and self.failed is None:  # it runs still: its models are being made, or it waits for a CPU
            raise BootFailed(f"the devices process didn't say hello in {HELLO_S:g} s and runs still, its models not "
                             f"made yet{self._used()}: the machine is too slow for them, or too loaded")
        if hello is None:
            raise RuntimeError(f"the devices process didn't start: {self._why()}")
        self.policy, self.made = hello["hello"].get("policy"), hello["hello"].get("boot")
        if (why := policy_refused(self.robot, self.policy)) is not None:
            raise RuntimeError(why + self._made())
        met = self._ask("meet", wait_s + 10.0, wait_s=wait_s)
        if met is None and self._silent:
            raise BootFailed(f"{self._why()}, as it met the robot's launcher{self._made()}")
        if met is None:
            raise RuntimeError(f"the devices process failed as it met the robot's launcher: {self._why()}")
        if not met["met"]:
            raise BootFailed(f"the robot's launcher didn't come, or didn't answer, in {wait_s:g} s{self._made()}")
        self._to(ClientPhase.MET, "meet")

    def _used(self) -> str:
        """For a failed boot's error: the CPU time the process and its children have used, where /proc says."""
        used = cpu_s(self.pid)
        return "" if used is None else f" ({used:g} s of CPU used by it and its children)"

    def _made(self) -> str:
        """For a failed boot's error: what the models recorded of their making, where they keep a record."""
        return "" if not self.made else f"; its models' own record of their making: {json.dumps(self.made)}"

    def power_on(self) -> None:
        """The clock's 0 (the process's `power_on`), and what the physics' thread needs made is, so a collection from here on
        looks at what's new. The mailboxes' first replies are published before the programs start."""
        if self.phase is not ClientPhase.MET:
            raise refused("HostClient", "power_on", self.phase)
        self._prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)
        gc.collect()
        gc.freeze()
        self._hand_over(0)
        try:
            answer = self._ask("power_on", ASK_S)
        except RuntimeError as e:
            raise BootFailed(str(e)) from e
        if answer is None:
            raise BootFailed(f"the devices process failed as the robot powered on: {self._why()}")
        self.t0, self.t0_wall = answer["t0_ns"], answer["t0_wall_ns"]
        self._to(ClientPhase.POWERED, "power_on")

    def _in(self, call: str, *phases: ClientPhase) -> None:
        """`call` out of its turn, in none of `phases`, refused by name."""
        if self.phase not in phases:
            raise refused("HostClient", call, self.phase)

    def open_gap(self) -> None:
        """The gap's window opens in the process, which serves through it as through any time (world.py's `open_gap`)."""
        self._in("open_gap", ClientPhase.POWERED)
        self._tell("open_gap")

    def close_gap(self) -> None:
        self._in("close_gap", ClientPhase.POWERED)
        self._tell("close_gap")
        self._stepped_at = None  # the gap's isn't a step's work

    def check(self) -> None:
        """Takes what the process has said, and fails the boot (`BootFailed`) if it has failed, which the client learns of only as
        it takes its messages (kit.py's `_alive`)."""
        if self.failed is None:
            self._drain()
        if self.failed is not None:
            raise BootFailed(f"the devices process failed: {self.failed['why']}")

    # ---------------------------------------------------------------- each step
    def advance(self, t_ns: int) -> None:
        """Wait until the step at `t_ns` is due on the wall, taking what the process pushes meanwhile, record how late it was and
        how long the kit's work since the last step took, and hand the mailboxes over. A late step takes what has come once,
        and runs at once. A process that has failed is paced all the same."""
        step_ns = time.monotonic_ns() - self._stepped_at if self._stepped_at is not None else 0
        due = self.t0 + t_ns
        while True:
            wait = max(0, due - time.monotonic_ns())
            if self.failed is None:
                if self._wait(wait, listen=True) > 0:
                    self._drain()
            else:
                self._wait(wait, listen=False)
            if time.monotonic_ns() >= due:
                break
        now = time.monotonic_ns()
        if self.failed is None and now - self._heard_ns > SILENT_NS:
            self._fail(f"the devices process stopped answering: nothing from it for {(now - self._heard_ns) / 1e9:.1f} s",
                       at_ns=self._heard_ns)
        mine = self._second(t_ns // 1_000_000_000)
        mine.lag, mine.step = max(mine.lag, now - due), max(mine.step, step_ns)
        self._hand_over(t_ns)
        self._stepped_at = time.monotonic_ns()

    def note_control(self, t_ns: int, took_ns: int) -> None:
        """In a match (kit.py's `JointBoot`): the kit's own control at the step at `t_ns` took `took_ns`."""
        second = t_ns // 1_000_000_000
        self._control[second] = max(self._control.get(second, 0), took_ns)

    def _second(self, second: int) -> _Second:
        if second not in self._mine:
            self._mine[second] = _Second(frames=[0] * (0 if self._mail is None else len(self._mail.boxes)),
                                         arrived=[0] * len(self.robot.nodes))
        return self._mine[second]

    def _hand_over(self, t_ns: int) -> None:
        """The mailboxes at the step `t_ns` starts: the plant's replies published, the program's frames taken."""
        if self._mail is not None:
            mine = self._second(t_ns // 1_000_000_000)
            self._mail.hand_over(self._boxes, t_ns, mine.frames, mine.arrived, self._refuse)

    def _refuse(self, why: str, detail: object) -> None:
        self.refused[why] = self.refused.get(why, 0) + 1
        if len(self.first_refusals) < 20:
            self.first_refusals.append(f"{why} {str(detail)[:300]}")

    def last_frames(self) -> list[int] | None:
        """A mailbox's frames, by mailbox, in the last whole second of steps: the one before the newest step's. None before there
        is one."""
        if not self._mine:
            return None
        before = self._mine.get(max(self._mine) - 1)
        return None if before is None else list(before.frames)

    def _wait(self, wait_ns: int, listen: bool) -> int:
        ts = self._ts
        ts.tv_sec, ts.tv_nsec = wait_ns // 1_000_000_000, wait_ns % 1_000_000_000
        return self._ppoll(self._poll if listen else None, 1 if listen else 0, ctypes.byref(ts), None)

    # ---------------------------------------------------------------- what the process says, and what it is asked
    def _drain(self, keep: Callable[[dict], bool] = lambda m: False) -> dict | None:
        """Every message that has come: each taken (`_take`), but the one `keep` says is wanted, which is returned."""
        kept = None
        while True:
            try:
                data = self._channel.recv(MAX_CONTROL_MESSAGE, socket.MSG_DONTWAIT)
            except BlockingIOError:
                return kept
            except OSError:  # a reset: as its end closing
                data = b""
            if not data:
                self._fail(f"the devices process ended ({self._exit()})")
                return kept
            self._heard_ns = time.monotonic_ns()
            message = json.loads(data)
            if keep(message):
                kept = message
            else:
                self._take(message)

    def _take(self, message: dict) -> None:
        if "row" in message:
            self._rows.append(message["row"])
        elif "exit" in message:
            self.exits[message["exit"]] = message["code"]
            self.exit_ns[message["exit"]] = message["t_ns"]
        elif "again" in message:
            self.again[message["again"]] = message["code"]
        elif "launcher_gone" in message:
            self.launcher_gone, self.launcher_gone_ns = True, message["t_ns"]
        elif "failed" in message:
            self._fail(f"the devices process failed: {message['failed']}")
        else:
            raise RuntimeError(f"the devices process said what it doesn't say: {message}")

    def _await(self, wanted: Callable[[dict], bool], timeout_s: float) -> dict | None:
        """The message `wanted` says is the one, within `timeout_s`, the others taken as they come; None when none came, or
        the process failed."""
        end = time.monotonic_ns() + round(timeout_s * 1e9)
        while self.failed is None:
            now = time.monotonic_ns()
            if now >= end:
                return None
            if self._wait(end - now, listen=True) > 0 and (found := self._drain(wanted)) is not None:
                return found
        return None

    def _ask(self, do: str, timeout_s: float, **extra) -> dict | None:
        """The process's answer, or None when it failed first (`failed` says how) or didn't answer in `timeout_s`, which fails
        it. An answer that is an error is raised."""
        if self.failed is not None:
            return None
        self._asked += 1
        n = self._asked
        self._send(json.dumps({"ask": n, "do": do, **extra}).encode())
        answer = self._await(lambda m: m.get("answer") == n, timeout_s)
        if answer is None:
            self._fail(f"the devices process didn't answer {do} in {timeout_s:g} s", silent=True)
            return None
        if "error" in answer:
            raise RuntimeError(f"the devices process couldn't {do}: {answer['error']}")
        return answer

    def _tell(self, what: str) -> None:
        self._send(json.dumps({"tell": what}).encode())

    def fault(self, kind: str, t_ns: int) -> None:
        """A test's fault (a kit's `fault`) for the devices process's models to make, as of `t_ns` on the host's clock: asked,
        so a fault the models refuse (a second `late` while one is held, say) is raised here by name, and the process
        serves on. The wait is one answer from a process that looks at its channel each pass, between two steps of a
        test's run."""
        self._in("fault", ClientPhase.POWERED)
        self._ask("fault", ASK_S, kind=kind, t_ns=t_ns)

    def _send(self, data: bytes) -> None:
        """What the process is told or asked: each public call that says something to it refuses it out of its turn,
        once closed included."""
        if self.failed is not None:
            return
        try:
            self._channel.send(data, socket.MSG_DONTWAIT)
        except OSError as e:  # it isn't reading, or it has gone
            self._fail(f"the devices process doesn't take what it is told: {e!r}")

    def _exit(self) -> str:
        try:
            return f"exit {self._process.wait(timeout=1.0)}"
        except subprocess.TimeoutExpired:
            return "not exited"

    def _why(self) -> str:
        return "it didn't say" if self.failed is None else self.failed["why"]

    def _fail(self, why: str, at_ns: int | None = None, *, silent: bool = False) -> None:
        """The first failure is the run's (the module's text): when it is known on the host's clock, `at_ns` or now.
        `silent` says it is an ask left unanswered by a process that had not ended, which fails a meet's boot."""
        if self.failed is not None:
            return
        self._silent = silent
        at = time.monotonic_ns() if at_ns is None else at_ns
        self.failed = {"t_s": round((at - self.t0) / 1e9, 3) if self.phase is ClientPhase.POWERED else 0.0, "why": why}
        self._process.kill()  # its end of the launcher's channel closes with it, and the robot's container ends
        self._process.wait(timeout=5.0)

    # ---------------------------------------------------------------- what kits and tests read
    def gap_so_far(self) -> dict | None:
        """The report's `gap` as it stands (world.py's), or None before the boot's end, or when the process has failed."""
        self._in("gap_so_far", ClientPhase.POWERED)
        answer = self._ask("gap", ASK_S)
        return None if answer is None else answer["gap"]

    def ask_kit(self, what: dict) -> dict | None:
        """What the kit's devices module (`make`'s models) says to `what`, or None when the process has failed."""
        self._in("ask_kit", ClientPhase.STARTED, ClientPhase.MET, ClientPhase.POWERED)
        answer = self._ask("kit", ASK_S, what=what)
        return None if answer is None else answer["kit"]

    def report(self) -> dict:
        """What the host saw: world.py's `Host.report`, with the rows as the process pushed them and the open one it says now,
        each with the physics' own lag and step, and `devices_failed` (the module's text) and `devices`, the process's CPU
        time and its age, s. A process that failed leaves the rows it had pushed, and the physics' own. From the power-on."""
        if self.phase is not ClientPhase.POWERED:
            raise refused("HostClient", "report", self.phase)
        answer = self._ask("report", ASK_S)
        theirs = None if answer is None else answer["report"]
        rows = {r[0]: list(r) for r in self._rows}
        if theirs is not None:
            rows[theirs["last"][0]] = list(theirs["last"])
        for second in self._mine:
            if second not in rows:  # one the process never reported: the host's own row of nothing, by the columns' owner
                rows[second] = Host._row_list(Row(second, [0] * len(self.robot.nodes)))
        boxes = 0 if self._mail is None else len(self._mail.boxes)
        for second, row in rows.items():
            mine = self._mine.get(second) or _Second(frames=[0] * boxes, arrived=[0] * len(self.robot.nodes))
            row[1], row[2], row[3] = ms(mine.lag), ms(mine.step), mine.frames
            row[7] = [a + b for a, b in zip(row[7], mine.arrived)]
        empty = {"refused": {}, "first_refusals": [], "opens": 0, "pressure": None, "gap": None}
        theirs_or_empty = {k: (empty if theirs is None else theirs)[k] for k in empty}
        return {"t0_ns": self.t0, "t0_wall_ns": self.t0_wall, "exits": self.exits,
                "exit_s": {k: round(v / 1e9, 3) for k, v in self.exit_ns.items()}, "again": self.again,
                "launcher_gone": self.launcher_gone,
                "launcher_gone_s": None if self.launcher_gone_ns is None else round(self.launcher_gone_ns / 1e9, 3),
                **theirs_or_empty,
                "refused": {k: self.refused.get(k, 0) + theirs_or_empty["refused"].get(k, 0)
                            for k in {*self.refused, *theirs_or_empty["refused"]}},
                "first_refusals": [*self.first_refusals, *theirs_or_empty["first_refusals"]][:20],
                "mailboxes": [] if self._mail is None else [box.path for box in self._mail.boxes],
                "seconds": [rows[second] for second in sorted(rows)], "devices_failed": self.failed,
                "devices": None if theirs is None else {"cpu_s": theirs["cpu_s"], "up_s": theirs["up_s"]},
                "policy": self.policy,
                **({"control": [[second, ms(self._control[second])] for second in sorted(self._control)]}
                   if self._control else {})}

    def close(self) -> None:
        """Tells the process to end, which closes the launcher's channel, which ends the launcher and the container, and
        lets the mailboxes go. With no process started there is no process to end; once closed there is nothing to do."""
        if self.phase is ClientPhase.CLOSED:
            return
        if self.phase is not ClientPhase.NEW:
            self._tell("close")
            try:
                self._process.wait(timeout=CLOSE_S)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._channel.close()
        self._to(ClientPhase.CLOSED, "close")
        if self._mail is not None:
            self._mail.close()
