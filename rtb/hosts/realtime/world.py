"""The devices process's host: a `Host` in an interpreter of its own, in the world's
container, which the physics process's `HostClient` (client.py) starts and devices.py runs. It makes the volume's contents,
takes the robot's launcher, and answers the robot's device calls from the tables (tables.py) at the time the device would
answer, whatever the physics is doing. `serve` is its loop: `ppoll` on the client's channel, the launcher's channel, the ttys
and the device socket, with the next device deadline as its timeout (at most PPOLL_CAP_NS), so a device call wakes it at once
and nothing a step does is in an answer's way. No other thread contends for the GIL, and the physics' interpreter is another
one.

**How late this process is itself** is measured by the loop: the interval between two returns of `ppoll` is the longest a ready
fd could have sat unread, a stall inside the call, a long tick or long handlers alike (`Row.unread_ns`). Past the cap and a
slack, a tty's request is judged from the return before (`_on_tty`), since the fd was known not ready then; and the row's
longest interval is what the gate voids a run for past `Limits.lag_ms` (`devices_late`), on an exchange node's calls too, which
no answer's time shows.

**Models that keep their own time**, as the TurtleBot3's board and the Pupper's hub do, are called at each pass
(`Models.tick`), before the ttys are served: each runs what of it is due by the host's clock, from the newest of the tables,
and says when it is next due.

**What the host pushes** is each wall second's row as the second ends, and each unit's exit as it comes, which is also how the
client knows it is alive. It answers the client's asks (the report, the gap so far, the kit's own) and takes its tells.

**The gap** (`open_gap`, `close_gap`) is a window the client opens at the boot's end (under the seal, at its setup's) and
closes at the episode's first step. The host serves through it as through any time; the window only says which answers and
refusals are the report's `gap`, which the gate judges. A robot's programs don't stop while the world makes the episode and
the agent resets (1 to 39 ms on the Burger's cases, 99 on LeKiwi's inspect's), and a call left unread that long is one a real
board never leaves, which turtlebot3_node, waiting 34 ms, reads out of step.

**Everything from the robot's container is hostile input** (the design's §4). Nothing there can end the world or make it wait:
- Shared memory is two memfds, which the physics process made and sealed so nobody can shrink them, the published replies
  sealed against writing too (mailbox.py). This process hands them to a program that opens a mailbox node and maps nothing.
- A message is copied, then checked. A bad one gets an errno and a count (`refused`). So does a model that raises on it: a
  chip's model is free to raise on what no maker's code sends, and the run goes on. A tty's frames come back each with its
  result (links.py's `Taken`), so one that its model refuses loses none behind it.
- Device calls are served up to `SERVED_PER_MS` in each millisecond of the wall, and a flood's rest wait for the next; the
  client's and the launcher's channels are never held, nor is a model's `tick`. Opens are capped at `MAX_OPENS`. A client
  that doesn't read its reply loses its connection.
- A tty is read only while the wire behind it is done within `AHEAD_NS` (links.py's `busy_ns`): past that it is left out
  of the `ppoll` until the wire has caught up, so a program that writes faster waits once the pty is full, as one that
  outruns a real port does. So the wire bounds what a device holds and what a pass costs, whatever a program writes and
  for however long.
- A log is read by `O_NOFOLLOW`, and a bounded amount of it.

**What the gate reads** (gate.py) is this object's own view (`seconds`, one row a second): what it counted arriving on each
node by its own clock, the device calls it served, how long its own cgroup waited for a CPU (its `cpu.pressure`, never the
machine's), how far the wall clock moved against the monotonic one, how many of a tty's answers in a row went out later than
the robot waits for them (`_judge`: the world's part of an answer's time, not the board's own), how late its latest answer
went out, how many of a tty's frames its model refused (the writer's doing) or its stopped reader lost, how many times the
model itself failed (the world's), and the longest its loop went between two looks at its fds. The client adds what only the physics knows: how late each step started, how long
the kit's work between two steps took (a column for calibration: no rule reads it), and a mailbox's frames. Nothing here takes
the robot's word for a number.

`Models` is what a kit gives it.
"""
from __future__ import annotations

import ctypes
import errno
import gc
import json
import os
import socket
import stat
import struct
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Callable, Protocol

from ...moves import no_move, refused
from ..links import Failure, I2cLink, Link, PROGRAM, Refusal, SpiLink, Tty
from . import CONTROL, CONTROL_SOCKET, DEVICE_SOCKET, I2c, LIBRARY, LOGS, Mailbox, REFERENCE, ROOT, Realtime, Serial, Spi, TABLE

MAX_RECORD = 24576  # rtdev.c says the same
_NAMED = struct.Struct("<I")  # a connection's first message: its node, by its place in the table
_RESULT = struct.Struct("<i")  # an answer's: 0, or -errno; then, on a round trip, the bytes for the receive buffers
_HOLD = struct.Struct("<Q")  # a round trip's answer starts with the hold, in ns

# device calls served in a millisecond of the wall: the Pupper's I2C can't pass 3 (a read holds 470 µs at the least)
SERVED_PER_MS = 8
MAX_OPENS = 64  # open bus fds at once; the Pupper's stack holds 3
MEET_S = 300.0  # how long the world waits for the launcher, and then for each of its answers
READ_TTY = 4096
# How far ahead of now a tty's wire may be busy with what has been read of it before no more is read (`Host._watch`; the
# module's text). It is in the wire's own time, so no machine's speed is in it. RTB's own figure, for every tty: Damiao
# publishes no size for its bridge's buffer. It is well past what a maker's program puts on a wire at once, so none of
# them is held: motorbridge's recorded bytes put the B601's bus 2.8 ms ahead at the most, a whole pass of LeRobot's loop
# read at once (seven commands, seven requests) 4.8 ms, and the programs on the servos' buses write again once they have
# their answers. One read may take the wire READ_TTY bytes past it: 47 ms, of the B601's feedback requests.
AHEAD_NS = 20_000_000
# The longest `serve` sleeps in one `ppoll`, and the slack past it before an interval between two returns is taken for a
# stall (the module's text). A sleep longer than the cap is no sleep the loop chose, and 4 ms costs nothing measurable (the
# devices process's share of a CPU in a quiet 60 s run, 12 November: LeKiwi 0.075 against 0.068 uncapped, the Microduck 0.067
# against 0.063, the Burger 0.260 against 0.264). The slack is past the quiet runs' worst intervals, which held a cap of 4 ms
# and the loop's own work: 9.1 ms LeKiwi pinged every 5 ms, 8.7 the Microduck walking, 7.9 the Pupper walking, 14.7 and 27.2
# the Burger's (its 1 kHz ticks; 14.8 and 17.8 uncapped), each the worst of a second in 66 s. Past it an interval is a stall
# and a tty request is judged from before it, so a quiet second this long costs a tty's answer that many ms more (a 6 ms
# status after the Burger's 27.2 ms interval reads 33 ms, past its 32.1; the next worst second of two such runs was 20.6).
PPOLL_CAP_NS = 4_000_000
UNREAD_SLACK_NS = 6_000_000
ANSWERS_OWED = 64  # requests on a tty whose answer is not yet delivered, at the most kept (a program that writes and is never answered)
LOG_KEEP = 2 << 20  # bytes of a log's head and tail kept when it is saved
MAX_CONTROL_MESSAGE = 1 << 17  # a message on the launcher's channel: one fits a socket's default send buffer
PR_SET_TIMERSLACK = 29
POLLIN = 0x001
POLLOUT = 0x004
NEVER = 1 << 62
CGROUPS = "/sys/fs/cgroup"  # with this process's own cgroup's path (/proc/self/cgroup) under it: never /proc/pressure
class PollFd(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int), ("events", ctypes.c_short), ("revents", ctypes.c_short)]


class Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


class Models(Protocol):
    """The kit's side (the design's §2), a devices module's (`make`): `spi[path]`, `i2c[path]` for each exchange node, the chips'
    existing models, and `serial[path]`, which makes a tty's `links.Link` from the `links.Tty` it is given. A `Mailbox` node
    has no model here: the plant answers it (mailbox.py).

    A model may have more, each found when wanted: `attach(host)`, at the host's making,
    for what it reads of it (`exits`); `exited(name, t_ns)`, at each unit's exit as the launcher says it (which a root login
    can say again), `t_ns` on the host's clock; `tick(now_ns) -> next_ns`, at each pass of `Host.serve` before the ttys are
    served, which runs what of the model is due by `now_ns` on the host's clock (a board's ticks) and says when it is next
    due, on that clock (`NEVER`: not until something comes); `fault(kind, t_ns)`, which makes the client's fault
    (`HostClient.fault`); and `close()`, when the process ends, by whatever way. The host's phases order them: `serial[path]`
    is called as it meets the launcher, and `tick`, `exited` and `fault` only while it serves, from the power-on. Always
    there, `asked(what) -> dict`: the kit's own asks (`HostClient.ask_kit`)."""

    spi: dict[str, object]
    i2c: dict[str, dict[int, object]]
    serial: dict[str, Callable[[Tty], Link]]


@dataclass
class _Connection:
    sock: socket.socket
    node: int | None = None  # its place in `_bus`, once it has said


@dataclass
class _Serial:
    link: Link
    master: int
    node: int  # its place in the robot's nodes
    owed: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=ANSWERS_OWED))
    # the program's writes whose answer is not yet judged, oldest first: (when it reached the wire at the earliest, when this
    # process read it), on this clock (`Host._on_tty`)
    late: int = 0  # answers in a row that took longer than the program waits
    judged: bool = True  # a request/answer bus (`Serial.answers`); a stream's bytes are no answer to a write
    held_until: int = 0  # on this clock: no more of it is read before (`AHEAD_NS`)


@dataclass
class Row:
    """One second of the host's view."""

    t_s: int
    arrived: list[int]  # by node: an exchange's transfers, a tty's writes (the client adds a mailbox's frames)
    served: int = 0
    stall_ns: int | None = None  # the world's own cgroup's wait for a CPU in it, once it has ended; None: no PSI here
    clock_step_ns: int = 0  # how far the wall clock moved against the monotonic one since the row before began
    late_run: int = 0  # the most of a tty's answers in a row that took too long, as it reached in this second
    answer_ns: int = 0  # the longest a tty's answer took, from its request's arrival to its first bytes' write
    tty_refused: int = 0  # a tty's frames its model refused (links.py's `Refusal`), and bytes dropped (its reader stopped)
    unread_ns: int = 0  # the longest between two of `serve`'s `ppoll` returns: how long a ready fd could have sat unread
    tty_failed: int = 0  # a tty's frames, or looks at what its device has due, the model failed on (links.py's `Failure`)


@dataclass
class Gap:
    """The boot's end to the episode's first step (`Host.open_gap`), on the host's clock."""

    from_ns: int
    to_ns: int | None = None  # None: not ended
    late_run: int = 0  # the most of a tty's answers in a row that took too long in it
    answer_ns: int = 0  # as a row's
    tty_refused: int = 0  # as a row's
    unread_ns: int = 0  # as a row's
    tty_failed: int = 0  # as a row's


@dataclass(frozen=True)
class GapUnopened:
    """Before the boot's end: no gap yet."""


@dataclass(frozen=True)
class GapOpen:
    """The gap's window open (`Host.open_gap`): the answers and refusals meanwhile count in `gap`."""

    gap: Gap


@dataclass(frozen=True)
class GapClosed:
    """The gap's window closed at the episode's first step (`Host.close_gap`): `gap` as it ended."""

    gap: Gap


GapPhase = GapUnopened | GapOpen | GapClosed
_GAP_NEXT: dict[type, frozenset[type]] = {GapUnopened: frozenset({GapOpen}), GapOpen: frozenset({GapClosed}),
                                          GapClosed: frozenset()}


class _NoTty(Tty):
    """A bus link's `tty`: only its path. `links` makes a pty at a path it is given, and here the node is real."""

    def __init__(self, path: str):
        self.path = path


def _own_pressure() -> Path | None:
    """This process's own cgroup's `cpu.pressure`: the world container's, under any cgroup namespace."""
    try:
        own = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    except (OSError, StopIteration):
        return None
    path = Path(CGROUPS + own.rstrip("/")) / "cpu.pressure"
    return path if path.exists() else None


def _clock_offset_ns() -> int:
    """The wall clock less the monotonic one, from reads close enough together to say it."""
    for _ in range(3):
        a, wall, b = time.monotonic_ns(), time.time_ns(), time.monotonic_ns()
        if b - a < 1_000_000:
            break
    return wall - (a + b) // 2


def ms(ns: int | None) -> float | None:
    return None if ns is None else round(ns / 1e6, 2)


class Logs:
    """The units' logs in the volume, which a `Host` and its `HostClient` read alike: `root` and `_units` are the host's."""

    root: Path
    _units: tuple

    def _log_fd(self, name: str) -> int | None:
        try:
            fd = os.open(self.root / LOGS / f"{name}.log", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            return None
        if stat.S_ISREG(os.fstat(fd).st_mode):
            return fd
        os.close(fd)
        return None

    def log(self, name: str, limit: int = LOG_KEEP) -> bytes:
        """The end of a unit's log, at most `limit` bytes. Before a login, a kit may read it. Once a solver can write it, it says
        nothing a gate trusts."""
        fd = self._log_fd(name)
        if fd is None:
            return b""
        try:
            os.lseek(fd, max(0, os.fstat(fd).st_size - limit), os.SEEK_SET)
            return os.read(fd, limit)
        finally:
            os.close(fd)

    def save_logs(self, out: Path) -> None:
        """Each unit's log, its head and tail, in `out`."""
        out.mkdir(parents=True, exist_ok=True)
        for unit in self._units:
            fd = self._log_fd(unit.name)
            if fd is None:
                continue
            try:
                size = os.fstat(fd).st_size
                data = os.read(fd, LOG_KEEP)
                if size > LOG_KEEP:
                    os.lseek(fd, max(LOG_KEEP, size - LOG_KEEP), os.SEEK_SET)
                    data += b"\n...cut...\n" + os.read(fd, LOG_KEEP)
                (out / f"{unit.name}.log").write_bytes(data)
            finally:
                os.close(fd)


class HostPhase(Enum):
    """Where a `Host` is in its life (`Host`'s text)."""

    MADE = auto()
    MET = auto()
    POWERED = auto()
    SERVING = auto()
    STOPPED = auto()
    CLOSED = auto()


_NEXT: dict[HostPhase, frozenset[HostPhase]] = {
    HostPhase.MADE: frozenset({HostPhase.MET}),
    HostPhase.MET: frozenset({HostPhase.POWERED}),
    HostPhase.POWERED: frozenset({HostPhase.SERVING}),
    HostPhase.SERVING: frozenset({HostPhase.STOPPED}),
    HostPhase.STOPPED: frozenset({HostPhase.CLOSED}),
    HostPhase.CLOSED: frozenset(),
}


class Host(Logs):
    """Its life is one phase at a time (`phase`): made; met (`meet` makes the volume's contents and takes the launcher's
    hand); powered (`power_on` is the clock's 0, and starts the programs); serving (`serve`, until the client says to end,
    with `open_gap` and `close_gap` for the gap's window: the module's text); stopped, as `serve` returns; and closed (`close`
    ends the robot's container). Each of those calls out of its turn raises, naming it and the phase, and so does `report`
    before the power-on. The gap's window is `window` (`GapPhase`, its moves in `_GAP_NEXT`): unopened, open with its
    `Gap`, then closed with it, read on every pass of the devices loop. With `reference`, a run with no solver in it: the kit's `reference_units` run too, and
    `reference_dir` is where they and a pilot in the world meet. `mailbox_fds` are the published and commands memfds of a
    robot with `Mailbox` nodes (mailbox.py), which the host hands to a program that opens one."""

    t0: int  # the clock's 0 on the monotonic clock, from the power-on
    t0_wall: int  # the same moment on the wall clock, which the host's samples are on (gate.py)

    def __init__(self, robot: Realtime, models: Models, *, root: str = ROOT, reference: bool = False,
                 mailbox_fds: tuple[int, int] | None = None):
        self.robot, self.models, self.root = robot, models, Path(root)
        self._mailbox_fds = mailbox_fds
        self.reference_dir = self.root / REFERENCE if reference else None
        self._units = (*robot.units, *(robot.reference_units if reference else ()))
        self.phase = HostPhase.MADE
        self.exits: dict[str, int] = {}  # a unit's exit, by the launcher's word
        self.exit_ns: dict[str, int] = {}  # and when it came, on this clock
        self._exited = getattr(models, "exited", None)  # the models' hook for each exit (`Models`)
        self.again: dict[str, int] = {}  # a unit's first exit, when the launcher started it once more
        self.launcher_gone = False
        self.launcher_gone_ns: int | None = None  # and when it went, on this clock
        self.refused: dict[str, int] = {}  # what was refused, by why
        self.first_refusals: list[str] = []  # the first few, for a person reading
        self.opens = 0  # bus fds opened, ever
        self.seconds: list[Row] = []
        self.window: GapPhase = GapUnopened()  # the boot's end to the episode's first step (the class's text)
        self._outbox: deque[bytes] = deque()
        self._unit_names = {unit.name for unit in self._units}
        self._bus = [n for n in robot.nodes if not isinstance(n, Serial)]  # the device layer's table, in its order
        self._bus_node = [i for i, n in enumerate(robot.nodes) if not isinstance(n, Serial)]  # by `_bus`: its place in nodes
        self._boxed = {i for i, n in enumerate(self._bus) if isinstance(n, Mailbox)}  # by `_bus`
        if self._boxed and mailbox_fds is None:
            raise ValueError("a robot with a mailbox and no memfds to hand its programs")
        self._links: list[object | None] = []  # by `_bus`
        self._serials: list[_Serial] = []
        self._connections: list[_Connection] = []
        self._buffer = bytearray(MAX_RECORD + 16)
        self._view = memoryview(self._buffer)
        self._targets: list[Callable[[], None]] = []
        self._pollfds = None  # None: a connection came or went, so `_rebuild`
        self._free = 0  # the first `_free` of the targets are never held by the budget (`serve`)
        self._ttys = 0  # where the ttys begin among the targets
        self._ms, self._left = -1, SERVED_PER_MS  # the wall's millisecond, and the device calls left to serve in it
        libc = ctypes.CDLL(None)
        self._prctl, self._ppoll = libc.prctl, libc.ppoll
        self._ppoll.argtypes = (ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)
        self._ts = Timespec()
        self._returned = 0  # when `serve`'s last `ppoll` returned, on the monotonic clock
        self._unseen_from: int | None = None  # this pass's start of the unread, on this clock, when its interval was a stall
        self._pressure = _own_pressure()
        self._stall_at: int | None = None  # the cgroup's total wait, in µs, as the row began
        self._offset_at = 0  # the wall clock less the monotonic, as the row began
        wait = robot.limits.wait_ms
        self._wait_ns = None if wait is None else round(wait * 1e6)

    def _to(self, new: HostPhase) -> None:
        if new not in _NEXT[self.phase]:
            raise no_move("Host", self.phase, new)
        self.phase = new

    def _turn(self, call: str, *phases: HostPhase) -> None:
        """`call` is for `phases` alone: out of its turn it raises by name."""
        if self.phase not in phases:
            raise refused("Host", call, self.phase)

    # ---------------------------------------------------------------- the start
    def meet(self, wait_s: float = MEET_S) -> None:
        self._turn("meet", HostPhase.MADE)
        (self.root / TABLE).write_text(self.robot.table(), encoding="ascii")
        os.chmod(self.root / TABLE, 0o644)
        (self.root / LOGS).mkdir(mode=0o700)
        if self.reference_dir:
            self.reference_dir.mkdir()
            os.chmod(self.reference_dir, 0o777)
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._listener.bind(str(self.root / DEVICE_SOCKET))
        os.chmod(self.root / DEVICE_SOCKET, 0o666)
        self._listener.listen(16)
        self._listener.setblocking(False)
        self._control = self._meet_launcher(wait_s)
        self._control.settimeout(wait_s)
        self._control.send(json.dumps({"prepare": {
            "nodes": [{"kind": type(n).__name__, "path": n.path, "group": n.group, "file_mode": n.file_mode}
                      for n in self.robot.nodes], "preload": LIBRARY}}).encode())
        data, masters, _, _ = socket.recv_fds(self._control, MAX_CONTROL_MESSAGE, 32)
        if not data:
            raise RuntimeError("the robot's launcher closed the channel as it prepared the nodes: its log says why")
        self._make_links(json.loads(data)["prepared"], masters)
        self._control.send(json.dumps({"environment": {"env": self.robot.env, "setup": self.robot.setup}}).encode())
        for unit in self._units:
            self._control.send(json.dumps({"unit": {"name": unit.name, "argv": list(unit.argv), "user": unit.user,
                                                    "env": unit.env, "cwd": unit.cwd, "ends": unit.ends}}).encode())
        self._control.setblocking(False)
        self._to(HostPhase.MET)

    def _meet_launcher(self, wait_s: float) -> socket.socket:
        """The launcher, at an address that's gone once it has come (launcher.py's text): a root-only directory now, and
        nothing once any program can look."""
        where = self.root / CONTROL
        where.mkdir(mode=0o700)
        path = where / CONTROL_SOCKET
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        listener.bind(str(path))
        listener.listen(1)
        listener.settimeout(wait_s)
        try:
            conn, _ = listener.accept()
        finally:
            listener.close()
            path.unlink()
            where.rmdir()
        return conn

    def _make_links(self, ptys: list[dict], masters: list[int]) -> None:
        for n in self._bus:
            if isinstance(n, Spi):
                self._links.append(SpiLink(self.models.spi[n.path], _NoTty(n.path), device_tree_hz=n.device_tree_hz))
            elif isinstance(n, I2c):
                self._links.append(I2cLink(self.models.i2c[n.path], _NoTty(n.path), bus_hz=n.bus_hz, nack_errno=n.nack_errno,
                                           chunk_bytes=n.chunk_bytes))
            else:
                self._links.append(None)
        ttys = {n.path: i for i, n in enumerate(self.robot.nodes) if isinstance(n, Serial)}
        for pty, master in zip(ptys, masters):
            os.set_blocking(master, False)
            node = ttys[pty["path"]]
            self._serials.append(_Serial(self.models.serial[pty["path"]](Tty(pty["path"], master=master)), master, node=node,
                                         judged=self.robot.nodes[node].answers))

    def power_on(self) -> None:
        """The world's clock's 0, and the programs start. Everything the process needs has been made, so a collection from here
        on looks at what's new."""
        self._turn("power_on", HostPhase.MET)
        self._prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)
        gc.collect()
        gc.freeze()
        self.t0 = time.monotonic_ns()
        self._offset_at = _clock_offset_ns()
        self.t0_wall = self.t0 + self._offset_at
        self._new_row(0)
        self._to(HostPhase.POWERED)
        self._say({"start": True})

    # ---------------------------------------------------------------- the boot's end to the episode's first step
    def open_gap(self) -> None:
        """The gap's window opens (the module's text): the answers and refusals from here to `close_gap` are the report's `gap`.
        A run has one."""
        self._turn("open_gap", HostPhase.SERVING)
        if not isinstance(self.window, GapUnopened):
            raise refused("Host", "open_gap", self.window)
        self._gap_to(GapOpen(Gap(time.monotonic_ns() - self.t0)))

    def close_gap(self) -> None:
        self._turn("close_gap", HostPhase.SERVING)
        window = self.window
        if not isinstance(window, GapOpen):
            raise refused("Host", "close_gap", window)
        window.gap.to_ns = time.monotonic_ns() - self.t0
        self._gap_to(GapClosed(window.gap))

    def _gap_to(self, new: GapPhase) -> None:
        if type(new) not in _GAP_NEXT[type(self.window)]:
            raise no_move("Host's gap", self.window, new)
        self.window = new

    def _new_row(self, second: int) -> Row:
        """A second's row; the one before it ends here, with its cgroup's wait."""
        offset, stall = _clock_offset_ns(), self._stall_us()
        if self.seconds:
            self._end_row(stall)
        self._row = Row(second, [0] * len(self.robot.nodes), clock_step_ns=offset - self._offset_at)
        self._offset_at, self._stall_at = offset, stall
        self.seconds.append(self._row)
        return self._row

    def _end_row(self, stall: int | None) -> None:
        if stall is not None and self._stall_at is not None:
            self._row.stall_ns = (stall - self._stall_at) * 1000

    def _stall_us(self) -> int | None:
        """The world's own cgroup's total wait for a CPU, in µs: `some`'s, when at least one of its tasks waited."""
        if self._pressure is None:
            return None
        try:
            with open(self._pressure, "rb") as f:
                return int(f.readline().rsplit(b"total=", 1)[1])
        except (OSError, ValueError, IndexError):
            return None

    def serve(self, channel: socket.socket, handle: Callable[[dict], None]) -> None:
        """The loop (the module's text), until the client says `{"tell": "close"}` or its end of `channel` closes: each ready fd
        is served in turn, and each wall second's row, as the second ends, goes to the client with every unit's exit, which
        `handle` takes the rest of its messages on. The device socket's calls are served `SERVED_PER_MS` in each millisecond of
        the wall: past that, only the channels and the ttys are looked at, until the next millisecond. It returns stopped."""
        self._turn("serve", HostPhase.POWERED)
        self._channel, self._handle = channel, handle
        self._to(HostPhase.SERVING)
        channel.setblocking(False)
        self._rebuild()
        ppoll, ts = self._ppoll, self._ts
        tick = getattr(self.models, "tick", None)
        self._returned = time.monotonic_ns()
        serving = HostPhase.SERVING
        while self.phase is serving:
            now = time.monotonic_ns()
            second = (now - self.t0) // 1_000_000_000
            if self._row.t_s != second:
                closed = self._row
                self._new_row(second)
                self.push({"row": self._row_list(closed)})
            wake = self.t0 + (second + 1) * 1_000_000_000
            if tick is not None:  # what of the models is due on the wall, first: its bytes go out in this pass
                wake = min(wake, self.t0 + tick(now - self.t0))
                now = time.monotonic_ns()
            for place, serial in enumerate(self._serials, self._ttys):
                wake = min(wake, self._deliver(serial, now), self._watch(place, serial, now))
            if (ms := (now - self.t0) // 1_000_000) != self._ms:
                self._ms, self._left = ms, SERVED_PER_MS
            polled = len(self._targets)
            if self._left <= 0:  # the device socket's share of this millisecond is gone: look at nothing of it before the next
                polled = self._free
                wake = min(wake, self.t0 + (self._ms + 1) * 1_000_000)
            wait = min(wake - now, PPOLL_CAP_NS) if wake > now else 0
            ts.tv_sec, ts.tv_nsec = wait // 1_000_000_000, wait % 1_000_000_000
            ready = ppoll(self._pollfds, polled, ctypes.byref(ts), None)
            self._returns(time.monotonic_ns())
            if ready > 0:
                for i in range(polled):
                    rev = self._pollfds[i].revents
                    if not rev:
                        continue
                    if i == 0 and (rev & POLLOUT):
                        self._flush_outbox()
                        if not (rev & POLLIN):
                            continue
                    if i >= self._free:
                        if self._left <= 0:
                            continue
                        self._left -= 1
                    self._targets[i]()
                    if self._targets[i] != self._on_channel:
                        self._row.served += 1
                    if self._pollfds is None:
                        self._rebuild()
                        break

    def _returns(self, now: int) -> None:
        """A `ppoll` has returned at `now`. The interval since the one before is the longest an fd that was ready could have sat
        unread, whatever held this process: a stall inside the call, a long tick, long handlers. It is the row's (and the
        gap's) `unread_ns`, and past a sleep's cap and its slack the time a tty's request is judged from is the start of it
        (`_on_tty`): the fd was not ready at the return before."""
        interval = now - self._returned
        self._unseen_from = self._returned - self.t0 if interval > PPOLL_CAP_NS + UNREAD_SLACK_NS else None
        self._returned = now
        self._row.unread_ns = max(self._row.unread_ns, interval)
        if type(window := self.window) is GapOpen:
            window.gap.unread_ns = max(window.gap.unread_ns, interval)

    def _on_channel(self) -> None:
        try:
            data = self._channel.recv(MAX_CONTROL_MESSAGE)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        message = json.loads(data) if data else {"tell": "close"}  # its end closed: the physics process has gone
        if message.get("tell") == "close":
            self._to(HostPhase.STOPPED)
        else:
            self._handle(message)

    def _sync_channel_events(self) -> None:
        if self._pollfds is not None:
            self._pollfds[0].events = POLLIN | (POLLOUT if self._outbox else 0)

    def _flush_outbox(self) -> None:
        while self._outbox:
            try:
                self._channel.send(self._outbox[0], socket.MSG_DONTWAIT)
            except BlockingIOError:
                self._sync_channel_events()
                return
            except OSError:  # the client has gone: its end closing is `_on_channel`'s to see
                self._outbox.clear()
                self._sync_channel_events()
                return
            self._outbox.popleft()
        self._sync_channel_events()

    def push(self, message: dict) -> None:
        """To the client, now if its channel has room and on POLLOUT if not: never a wait."""
        self._outbox.append(json.dumps(message).encode())
        self._flush_outbox()

    def _rebuild(self) -> None:
        """The fds to wait on: the client's channel, the launcher's and the ttys first, which the budget never holds (`_free`
        of them; a tty's own wire may, `_watch`), then the device socket's listener and its connections."""
        targets = [(self._channel.fileno(), self._on_channel)]
        if not self.launcher_gone:
            targets.append((self._control.fileno(), self._on_control))
        self._ttys = len(targets)
        targets += [(s.master, lambda s=s: self._on_tty(s)) for s in self._serials]
        self._free = len(targets)
        targets.append((self._listener.fileno(), self._accept))
        targets += [(c.sock.fileno(), lambda c=c: self._on_connection(c)) for c in self._connections]
        array = (PollFd * len(targets))()
        for i, (fd, _) in enumerate(targets):
            array[i].fd, array[i].events = fd, POLLIN
        if self._outbox:
            array[0].events |= POLLOUT
        self._pollfds, self._targets = array, [t for _, t in targets]

    # ---------------------------------------------------------------- the robot's side, all of it hostile
    def _refuse(self, why: str, detail: object = "") -> None:
        self.refused[why] = self.refused.get(why, 0) + 1
        if len(self.first_refusals) < 20:
            self.first_refusals.append(f"{why} {str(detail)[:300]}")

    def _accept(self) -> None:
        try:
            sock, _ = self._listener.accept()
        except OSError:
            return
        if len(self._connections) >= MAX_OPENS:
            self._refuse("past the opens' cap")
            sock.close()
            return
        sock.setblocking(False)
        self._connections.append(_Connection(sock))
        self.opens += 1
        self._pollfds = None

    def _drop(self, c: _Connection) -> None:
        c.sock.close()
        self._connections.remove(c)
        self._pollfds = None

    def _on_connection(self, c: _Connection) -> None:
        try:
            n = c.sock.recv_into(self._buffer)
        except BlockingIOError:
            return
        except OSError:
            self._drop(c)
            return
        if not n:
            self._drop(c)
            return
        if c.node is None:
            self._named(c, n)
            return
        link = self._links[c.node]
        if link is None:  # a mailbox's fd has no records to send
            self._refuse("a record on a mailbox")
            self._answer(c, 0, _RESULT.pack(-errno.EINVAL))
            return
        t_ns = time.monotonic_ns() - self.t0
        self._row.arrived[self._bus_node[c.node]] += 1
        link.busy_until = 0  # `links`' bus lock is not used: here each caller holds its own bus time (the design's §3)
        try:
            x = link.transfer(t_ns, bytes(self._view[:n]))
            payload = link.answer(x)
            hold = x.done_ns - t_ns
        except Exception as e:
            self._refuse(f"{link.tty.path}: {type(e).__name__}", e)
            payload, hold = _RESULT.pack(-errno.EIO), 0
        self._answer(c, hold, payload)

    def _named(self, c: _Connection, n: int) -> None:
        node = _NAMED.unpack_from(self._buffer)[0] if n == _NAMED.size else None
        if node is None or node >= len(self._bus):
            self._refuse("a connection that named no bus node")
            self._drop(c)
            return
        c.node = node
        answer = _RESULT.pack(0)
        try:
            if node in self._boxed:
                socket.send_fds(c.sock, [answer], list(self._mailbox_fds), socket.MSG_DONTWAIT)
            else:
                c.sock.send(answer, socket.MSG_DONTWAIT)
        except OSError:
            self._drop(c)

    def _answer(self, c: _Connection, hold: int, payload: bytes) -> None:
        try:
            c.sock.send(_HOLD.pack(hold) + payload, socket.MSG_DONTWAIT)
        except OSError:  # it doesn't read what it asked for, or it has gone
            self._refuse("a client that doesn't take its answer")
            self._drop(c)

    def _on_tty(self, s: _Serial) -> None:
        try:
            data = os.read(s.master, READ_TTY)
        except OSError:
            return
        self._row.arrived[s.node] += 1
        heard = time.monotonic_ns() - self.t0
        # The request was on the wire no later than it was read, and no earlier than the last return that found nothing to
        # read; when that return was a stall ago (`_returns`), the request is judged from there, or from the end of the
        # tty's hold after it (`_watch`): the wait before that is the wire's. The device is told the read (its clock is
        # this process's, and may be ahead of the stall's start).
        s.owed.append((heard if self._unseen_from is None else min(max(self._unseen_from, s.held_until), heard), heard))
        try:
            results = s.link.write(PROGRAM, heard, data)
        except Exception as e:  # its parser, before any frame: the world's own failure too
            results = [Failure(e)]
        for result in results:
            if isinstance(result, Refusal):
                self._refuse_tty(f"{s.link.tty.path}: refused", result.why)
            elif isinstance(result, Failure):
                self._fail_tty(s, result.error)

    def _deliver(self, s: _Serial, now: int) -> int:
        """A tty's bytes that are due go out; when its next are due, as this clock has it. The first bytes after a write of
        the program's are its answer (`_judge`)."""
        try:
            for at, data in s.link.due(PROGRAM, now - self.t0):
                try:
                    written = os.write(s.master, data)
                except OSError:
                    written = 0
                if written != len(data):
                    self._refuse_tty(f"{s.link.tty.path}: its reader stopped, and the tty dropped bytes")
                if s.judged and self._wait_ns is not None:
                    self._judge(s, at, time.monotonic_ns() - self.t0)
            next_ns = s.link.next_ns(PROGRAM)
            s.held_until = s.link.busy_ns(PROGRAM) - AHEAD_NS
        except Exception as e:
            self._fail_tty(s, e)
            return NEVER
        return NEVER if next_ns is None else self.t0 + next_ns

    def _watch(self, place: int, s: _Serial, now: int) -> int:
        """Whether the next `ppoll` looks at a tty, at `place` among its fds: not while it is held (`AHEAD_NS`). When its
        hold ends, as this clock has it."""
        held = self.t0 + s.held_until > now
        self._pollfds[place].fd = -1 if held else s.master  # `ppoll` passes over a negative fd
        return self.t0 + s.held_until if held else NEVER

    def _judge(self, s: _Serial, at: int, out: int) -> None:
        """A tty's bytes the device had due at `at` went out at `out`, on this clock. They answer the newest request the
        device had read by `at` (the ones before it are answered, or are writes that want no answer; a chunk after the first
        of an answer, or bytes nobody asked for, find none and are no answer). The time the robot sees is `out` less when the
        request reached the wire; the world's part of it is the wait before this process read the request and the wait after
        the device had the answer due, and the device's part is between the read and the due. It is late (`Limits.wait_ms`)
        when the world's part passes the robot's wait, or the device would have made it and the world's part broke it. The
        device's own time, a board that waits out 100 ms as a real one does, is no lateness of the world's."""
        heard_by = sum(1 for _, heard in s.owed if heard <= at)
        if not heard_by:
            return
        for _ in range(heard_by - 1):
            s.owed.popleft()
        asked, heard = s.owed.popleft()
        due = max(at, heard)
        world, own, answer_ns, wait = (heard - asked) + (out - due), due - heard, out - asked, self._wait_ns
        s.late = s.late + 1 if world > wait or own <= wait < answer_ns else 0
        row = self._row
        row.late_run = max(row.late_run, s.late)
        row.answer_ns = max(row.answer_ns, answer_ns)
        if type(window := self.window) is GapOpen:
            gap = window.gap
            gap.late_run = max(gap.late_run, s.late)
            gap.answer_ns = max(gap.answer_ns, answer_ns)

    def _refuse_tty(self, why: str, detail: object = "") -> None:
        """A tty's refusal, its writer's doing, or bytes its stopped reader lost: counted in its second too (and the
        gap's), for the gate (`Row.tty_refused`)."""
        self._refuse(why, detail)
        self._row.tty_refused += 1
        if type(window := self.window) is GapOpen:
            window.gap.tty_refused += 1

    def _fail_tty(self, s: _Serial, error: Exception) -> None:
        """A tty's model failed, which is the world's own: as `_refuse_tty`, in a count of its own (`Row.tty_failed`)."""
        self._refuse(f"{s.link.tty.path}: {type(error).__name__}", error)
        self._row.tty_failed += 1
        if type(window := self.window) is GapOpen:
            window.gap.tty_failed += 1

    def _on_control(self) -> None:
        try:
            data = self._control.recv(MAX_CONTROL_MESSAGE)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            self.launcher_gone = True
            self.launcher_gone_ns = time.monotonic_ns() - self.t0
            self._pollfds = None
            self.push({"launcher_gone": True, "t_ns": self.launcher_gone_ns})
            return
        try:  # reading it alone, whatever that raises: a root login can reach the launcher
            said = json.loads(data)
            unit, code, again = said["exit"], int(said["code"]), bool(said.get("again"))
            if unit not in self._unit_names:
                raise ValueError(unit)
        except Exception as e:
            self._refuse("the launcher said what it doesn't say", e)
            return
        if again:  # a spawner that failed, started once more by the launcher
            self.again[unit] = code
            self.push({"again": unit, "code": code})
            return
        self.exits[unit], self.exit_ns[unit] = code, time.monotonic_ns() - self.t0
        self.push({"exit": unit, "code": code, "t_ns": self.exit_ns[unit]})
        if self._exited is not None:
            self._exited(unit, self.exit_ns[unit])

    def _say(self, message: dict) -> None:
        try:
            self._control.send(json.dumps(message).encode())
        except OSError:  # it isn't reading, or it has gone: `launcher_gone` says when it has
            self._refuse("the launcher doesn't take what it's told")

    # ---------------------------------------------------------------- what kits and tests read
    def report(self) -> dict:
        """What the host saw. Each second's row: [t_s, lag ms, step ms, frames by mailbox (these three the client's: None
        here), calls served, the cgroup's wait ms (None: no PSI, or not ended), the wall clock's step ms, arrivals by node,
        the most answers in a row that took longer than the program waits, how long a tty's answer took at the most, ms, a
        tty's frames refused and bytes dropped, the longest between two of `serve`'s `ppoll` returns, ms, and the times a
        tty's model failed]. The `gap`, the boot's end to the episode's first step (`open_gap`): its start and end on this
        clock, s, the most such answers in a row in it, and its answers' time, tty refusals, unread time and tty failures as
        a row's; None before the boot's end."""
        self._turn("report", HostPhase.POWERED, HostPhase.SERVING, HostPhase.STOPPED)
        self._end_row(self._stall_us())  # the last row's wait so far
        return {"t0_ns": self.t0, "t0_wall_ns": self.t0_wall, "exits": self.exits,
                "exit_s": {k: round(v / 1e9, 3) for k, v in self.exit_ns.items()}, "again": self.again,
                "launcher_gone": self.launcher_gone,
                "launcher_gone_s": None if self.launcher_gone_ns is None else round(self.launcher_gone_ns / 1e9, 3),
                "refused": self.refused, "first_refusals": self.first_refusals,
                "opens": self.opens, "pressure": str(self._pressure),
                "seconds": [self._row_list(r) for r in self.seconds], "gap": self.gap_so_far()}

    @staticmethod
    def _row_list(r: Row) -> list:
        return [r.t_s, None, None, None, r.served, ms(r.stall_ns), ms(r.clock_step_ns), r.arrived,
                r.late_run, ms(r.answer_ns), r.tty_refused, ms(r.unread_ns), r.tty_failed]

    def gap_so_far(self) -> dict | None:
        """The report's `gap` as it stands, or None before the boot's end."""
        window = self.window
        if isinstance(window, GapUnopened):
            return None
        gap = window.gap
        return {
            "from_s": round(gap.from_ns / 1e9, 4), "to_s": None if gap.to_ns is None else round(gap.to_ns / 1e9, 4),
            "late_run": gap.late_run, "answer_ms": ms(gap.answer_ns), "tty_refused": gap.tty_refused,
            "unread_ms": ms(gap.unread_ns), "tty_failed": gap.tty_failed}

    def close(self) -> None:
        """Closes the launcher's channel, device listener, connections, and serial masters."""
        self._turn("close", HostPhase.STOPPED)
        for conn in list(self._connections):
            try:
                conn.sock.close()
            except OSError:
                pass
        self._connections.clear()
        for s in list(self._serials):
            try:
                os.close(s.master)
            except OSError:
                pass
        self._serials.clear()
        if getattr(self, "_listener", None) is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        self._control.close()
        self._to(HostPhase.CLOSED)
