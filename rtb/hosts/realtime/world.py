"""The devices process's host: it takes the robot's launcher and answers the robot's device calls from the tables
(tables.py) at the time the device would. `serve` is its loop, one `ppoll` on every fd with the next device deadline as
its timeout, so no step or thread is in an answer's way.

Everything from the robot's container is hostile. Nothing there can end the world or make it wait:
- A message is copied, then checked. A bad one, or one a model raises on, gets an errno and a count (`refused`).
- Device calls are served SERVED_PER_MS in each millisecond of the wall, so a flood waits and holds up nothing else.
- A tty is read only while its wire is done within AHEAD_NS, which bounds what a device holds and what a pass costs.
- A client that doesn't read its reply loses its connection, and a log is read by `O_NOFOLLOW`, a bounded amount.

What the gate reads is this process's own view, a `Row` a second, never the robot's word.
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
from pathlib import Path
from typing import Callable

from ..links import NEVER, PROGRAM, Failure, I2cLink, Link, Models, Refusal, SpiLink, Tty
from . import CONTROL, CONTROL_SOCKET, DEVICE_SOCKET, I2c, LIBRARY, LOGS, Mailbox, REFERENCE, ROOT, Realtime, Serial, Spi, TABLE

MAX_RECORD = 24576  # rtdev.c says the same
_NAMED = struct.Struct("<I")  # a connection's first message: its node, by its place in the table
_RESULT = struct.Struct("<i")  # an answer's: 0, or -errno; then, on a round trip, the bytes for the receive buffers
_HOLD = struct.Struct("<Q")  # a round trip's answer starts with the hold, in ns

# device calls served in a millisecond of the wall: an I2C bus at 100 kHz can't pass 3
SERVED_PER_MS = 8
MAX_OPENS = 64  # open bus fds at once; a maker's stack holds a few
MEET_S = 300.0  # how long the world waits for the launcher, and then for each of its answers
READ_TTY = 4096
# How far ahead of now a tty's wire may be busy before no more is read of it. Assumed: Damiao publishes no size for its
# bridge's buffer. No maker's program is held by it (measured: 4.8 ms ahead at most, LeRobot's loop on the B601).
AHEAD_NS = 20_000_000
# The longest `serve` sleeps in one `ppoll`, and the slack past it before an interval between two returns is a stall.
# Measured, the longest in a quiet minute: 8.7 to 27.2 ms.
PPOLL_CAP_NS = 4_000_000
UNREAD_SLACK_NS = 6_000_000
ANSWERS_OWED = 64  # writes on a tty kept until they are answered, at most: some never are
LOG_KEEP = 2 << 20  # bytes of a log's head and tail kept when it is saved
MAX_CONTROL_MESSAGE = 1 << 17  # a message on the launcher's channel: one fits a socket's default send buffer
PR_SET_TIMERSLACK = 29
POLLIN = 0x001
POLLOUT = 0x004
CGROUPS = "/sys/fs/cgroup"  # with this process's own cgroup's path (/proc/self/cgroup) under it: never /proc/pressure


class PollFd(ctypes.Structure):
    _fields_ = [("fd", ctypes.c_int), ("events", ctypes.c_short), ("revents", ctypes.c_short)]


class Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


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
    # the program's writes not yet judged, oldest first: (the earliest it reached the wire, when it was read), on this
    # clock
    late: int = 0  # answers in a row that took longer than the program waits
    judged: bool = True  # a request/answer bus (`Serial.answers`); a stream's bytes are no answer to a write
    held_until: int = 0  # on this clock: no more of it is read before (`AHEAD_NS`)


@dataclass
class Counts:
    """How the ttys were served, over a second and over the gap."""

    late_run: int = 0  # the most of a tty's answers in a row that took too long, as it reached in this time
    answer_ns: int = 0  # the longest a tty's answer took, from its request's arrival to its first bytes' write
    tty_refused: int = 0  # a tty's frames its model refused (links.py's `Refusal`), and bytes dropped (its reader stopped)
    unread_ns: int = 0  # the longest between two of `serve`'s `ppoll` returns: how long a ready fd could have sat unread
    tty_failed: int = 0  # a tty's frames, or looks at what its device has due, the model failed on (links.py's `Failure`)

    def said(self) -> dict:
        return {"late_run": self.late_run, "answer_ms": ms(self.answer_ns), "tty_refused": self.tty_refused,
                "unread_ms": ms(self.unread_ns), "tty_failed": self.tty_failed}


@dataclass
class Row(Counts):
    """A second, which the client adds its own view to (`HostClient.report`)."""

    t: int = 0
    arrived: list[int] = field(default_factory=list)  # by node: an exchange's transfers, a tty's writes
    stall_ns: int | None = None  # the world's own cgroup's wait for a CPU in it, once it has ended; None: no PSI here
    clock_step_ns: int = 0  # how far the wall clock moved against the monotonic one since the row before began

    def said(self) -> dict:
        return {"t": self.t, "arrived": self.arrived, "stall_ms": ms(self.stall_ns),
                "clock_step_ms": ms(self.clock_step_ns), **super().said()}


@dataclass
class Gap(Counts):
    """From the boot's end, or the seal's mark, to the episode's first step, on the host's clock. The robot's programs
    run on meanwhile, so they are served as ever, and the gate judges it apart."""

    from_ns: int = 0
    to_ns: int | None = None  # None: not ended

    def said(self) -> dict:
        return {"from_s": round(self.from_ns / 1e9, 4), "to_s": None if self.to_ns is None else round(self.to_ns / 1e9, 4),
                **super().said()}


def _own_pressure() -> Path | None:
    """This process's own cgroup's `cpu.pressure`, never the machine's."""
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
        """The end of a unit's log. Once a solver can write it, it says nothing a gate trusts."""
        fd = self._log_fd(name)
        if fd is None:
            return b""
        try:
            os.lseek(fd, max(0, os.fstat(fd).st_size - limit), os.SEEK_SET)
            return os.read(fd, limit)
        finally:
            os.close(fd)

    def save_logs(self, out: Path) -> None:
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


class Host(Logs):
    """`meet`, then `power_on`, then `serve`. With `reference`, a run with no solver in it, the kit's `reference_units`
    run too, and meet a pilot in the world in `reference_dir`. `mailbox_fds` are the mailboxes' memfds, handed to a
    program that opens one."""

    t0: int | None = None  # the clock's 0 on the monotonic clock, from the power-on
    t0_wall: int  # the same moment on the wall clock, which the host's samples are on (gate.py)

    def __init__(self, robot: Realtime, models: Models, *, root: str = ROOT, reference: bool = False,
                 mailbox_fds: tuple[int, int] | None = None):
        self.robot, self.models, self.root = robot, models, Path(root)
        self._mailbox_fds = mailbox_fds
        self.reference_dir = self.root / REFERENCE if reference else None
        self._units = (*robot.units, *(robot.reference_units if reference else ()))
        self.exits: dict[str, int] = {}  # a unit's exit, by the launcher's word
        self.launcher_gone = False
        self.refused: dict[str, int] = {}  # what was refused, by why
        self.first_refusals: list[str] = []  # the first few, for a person reading
        self.gap: Gap | None = None  # from the boot's end
        self._outbox: deque[bytes] = deque()
        self._unit_names = {unit.name for unit in self._units}
        self._bus = [n for n in robot.nodes if not isinstance(n, Serial)]  # the device layer's table, in its order
        self._bus_node = [i for i, n in enumerate(robot.nodes) if not isinstance(n, Serial)]  # by `_bus`: its place in nodes
        self._boxed = {i for i, n in enumerate(self._bus) if isinstance(n, Mailbox)}  # by `_bus`
        if self._boxed and mailbox_fds is None:
            raise ValueError("a robot with a mailbox and no memfds to hand its programs")
        self._links: list[SpiLink | I2cLink | None] = []  # by `_bus`; None for a mailbox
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

    def meet(self, wait_s: float = MEET_S) -> None:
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

    def _meet_launcher(self, wait_s: float) -> socket.socket:
        """The launcher, at an address that's gone once it has come: no other program can ever reach it."""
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
                self._links.append(SpiLink(self.models.spi[n.path], n.path, n.device_tree_hz))
            elif isinstance(n, I2c):
                self._links.append(I2cLink(self.models.i2c[n.path], n.path, bus_hz=n.bus_hz, nack_errno=n.nack_errno,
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
        """The world's clock's 0, and the programs start. No garbage is collected from here on: a pause of 30 ms is an
        answer a robot's program gave up on."""
        self._prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)
        gc.collect()
        gc.disable()
        self.t0 = time.monotonic_ns()
        self._offset_at, self._stall_at = _clock_offset_ns(), self._stall_us()
        self.t0_wall = self.t0 + self._offset_at
        self._row = self._new_row(0)
        self._say({"start": True})

    def open_gap(self) -> None:
        self.gap = Gap(from_ns=time.monotonic_ns() - self.t0)

    def close_gap(self) -> None:
        self.gap.to_ns = time.monotonic_ns() - self.t0

    def _counted(self) -> tuple[Counts, ...]:
        """What is counted into now: the second's row, and the gap while it is open."""
        gap = self.gap
        return (self._row,) if gap is None or gap.to_ns is not None else (self._row, gap)

    def _new_row(self, second: int, clock_step_ns: int = 0) -> Row:
        return Row(t=second, arrived=[0] * len(self.robot.nodes), clock_step_ns=clock_step_ns)

    def _next_second(self, second: int) -> None:
        offset, stall = _clock_offset_ns(), self._stall_us()
        self._end_row(stall)
        self.push({"row": self._row.said()})
        self._row = self._new_row(second, offset - self._offset_at)
        self._offset_at, self._stall_at = offset, stall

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
        """The loop, until the client says `{"tell": "close"}` or its end of `channel` closes; `handle` takes its other
        messages. Each second's row goes to the client as it ends, by which it knows this process is alive."""
        self._channel, self._handle, self._serving = channel, handle, True
        channel.setblocking(False)
        self._rebuild()
        ppoll, ts = self._ppoll, self._ts
        tick = self.models.tick
        self._returned = time.monotonic_ns()
        while self._serving:
            now = time.monotonic_ns()
            second = (now - self.t0) // 1_000_000_000
            if self._row.t != second:
                self._next_second(second)
            wake = self.t0 + (second + 1) * 1_000_000_000
            wake = min(wake, self.t0 + tick(now - self.t0))  # the models' work first: its bytes go out in this pass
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
                    if self._pollfds is None:
                        self._rebuild()
                        break

    def _returns(self, now: int) -> None:
        """A `ppoll` has returned. The interval since the last return is the longest a ready fd could have sat unread.
        After a stall a tty's request is judged from the interval's start, when the fd was not ready."""
        interval = now - self._returned
        self._unseen_from = self._returned - self.t0 if interval > PPOLL_CAP_NS + UNREAD_SLACK_NS else None
        self._returned = now
        for counts in self._counted():
            counts.unread_ns = max(counts.unread_ns, interval)

    def _on_channel(self) -> None:
        try:
            data = self._channel.recv(MAX_CONTROL_MESSAGE)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        message = json.loads(data) if data else {"tell": "close"}  # its end closed: the physics process has gone
        if message.get("tell") == "close":
            self._serving = False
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
        """The fds to wait on: first the channels and the ttys, which the budget never holds (`_free` of them)."""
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
        try:
            hold, payload = link.answer(t_ns, bytes(self._view[:n]))
        except Exception as e:
            self._refuse(f"{link.path}: {type(e).__name__}", e)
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
        # The request reached the wire no earlier than the last return that found nothing. If that was a stall ago it is
        # judged from there, or from the end of the tty's hold if later. The device is told the read's time, since its
        # clock may be past the stall's start.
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
        """Whether the next `ppoll` looks at a tty: not while it is held (`AHEAD_NS`). Returns when its hold ends."""
        held = self.t0 + s.held_until > now
        self._pollfds[place].fd = -1 if held else s.master  # `ppoll` passes over a negative fd
        return self.t0 + s.held_until if held else NEVER

    def _judge(self, s: _Serial, at: int, out: int) -> None:
        """A tty's bytes due at `at` went out at `out`. They answer the newest request the device had read by `at`; an
        answer's later chunks find none. The world's part of the time is the wait before this process read the request
        and the wait after the answer was due, and the answer is late when that part passes the robot's wait, or breaks
        it for a device that would have made it. The device's own time is no lateness of the world's."""
        heard_by = sum(1 for _, heard in s.owed if heard <= at)
        if not heard_by:
            return
        for _ in range(heard_by - 1):
            s.owed.popleft()
        asked, heard = s.owed.popleft()
        due = max(at, heard)
        world, own, answer_ns, wait = (heard - asked) + (out - due), due - heard, out - asked, self._wait_ns
        s.late = s.late + 1 if world > wait or own <= wait < answer_ns else 0
        for counts in self._counted():
            counts.late_run = max(counts.late_run, s.late)
            counts.answer_ns = max(counts.answer_ns, answer_ns)

    def _refuse_tty(self, why: str, detail: object = "") -> None:
        """A frame refused, its writer's doing, or bytes its stopped reader lost: counted for the gate too."""
        self._refuse(why, detail)
        for counts in self._counted():
            counts.tty_refused += 1

    def _fail_tty(self, s: _Serial, error: Exception) -> None:
        """A tty's model failed, which is the world's own: counted apart, for the gate."""
        self._refuse(f"{s.link.tty.path}: {type(error).__name__}", error)
        for counts in self._counted():
            counts.tty_failed += 1

    def _on_control(self) -> None:
        try:
            data = self._control.recv(MAX_CONTROL_MESSAGE)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if not data:
            self.launcher_gone = True
            self._pollfds = None
            self.push({"launcher_gone": True, "t_ns": time.monotonic_ns() - self.t0})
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
            self.push({"again": unit, "code": code})
            return
        t_ns = time.monotonic_ns() - self.t0
        self.exits[unit] = code
        self.push({"exit": unit, "code": code, "t_ns": t_ns})
        self.models.exited(unit, code, t_ns)

    def _say(self, message: dict) -> None:
        try:
            self._control.send(json.dumps(message).encode())
        except OSError:  # it isn't reading, or it has gone: `launcher_gone` says when it has
            self._refuse("the launcher doesn't take what it's told")

    def report(self) -> dict:
        """What the client doesn't have already: the rest it was told as it came (`push`)."""
        self._end_row(self._stall_us())  # the open row's wait so far
        return {"last": self._row.said(), "refused": self.refused, "first_refusals": self.first_refusals,
                "gap": self.gap_so_far()}

    def gap_so_far(self) -> dict | None:
        return None if self.gap is None else self.gap.said()
