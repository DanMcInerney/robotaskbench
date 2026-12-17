"""The links between a simulated computer's programs and the devices they talk to, and the time bytes take on them. A device's bytes arrive whole, at their last byte's time (the
design's decision 12): a driver acts only on whole packets, and its timeouts are milliseconds.

**The wire's time** (`wire_ns`), for a UART framed 8N1 (a start bit, eight data bits, a stop bit), which every link
and bus model computes the same way: the Dynamixel bus (rtb/kits/dynamixel.py) stamps its statuses with it, the LDS-03
(rtb/kits/lds03.py) its packets. `usb_ns` is a USB full-speed transfer's.

**A link** has two ends: `PROGRAM`, a program's tty, and `DEVICE`, what is behind it. The real-time host's world
(rtb/hosts/realtime/world.py) writes the bytes due at the program's end into its tty, and the program's writes go to
`write(PROGRAM, t, data)`:

    write(end, t_ns, data)     bytes from one end at t; the link stamps their arrival at the other
    due(end, t_ns)             what has arrived at `end` by t: [(stamp, bytes)], in order
    next_ns(end)               the next arrival at `end`, or None
    busy_ns(end)               when the wire is done with all that `end` has written, the answers it asks for included

- `PtyLink(device, path)`: a device model behind a tty, answering on its own stamps. The device has
  `command(t, data) -> [Taken]`, `due(t) -> [(stamp, bytes)]`, `next_ns()` and `busy_ns()`. One that answers keeps its
  answers in an `Arrivals`.
- `UsbCdcLink(path)`: a USB CDC ACM port (`/dev/ttyACM*`), whose device end is a firmware's USB device: OUT transfers
  from the program's writes, IN transfers from the device's, one transfer at a time each way, and the modem lines
  from the program's calls.

**A link never takes bytes faster than its wire carries them.** The real-time host reads a tty only while its link is
done soon (`busy_ns`, world.py's `AHEAD_NS`), so a program that writes faster waits for room, as on a real port, and no
device's queue grows with what its program writes.

**What a tty carries is untrusted** (a solver with a login writes the B601's itself). So a write's result is a list, one
`Taken` a whole frame, in order, and no frame raises: `Accepted`; `Refusal`, the model refused the frame (it is
malformed, or not modelled), which is the writer's doing; or `Failure`, the model failed on it, which is the world's. A
device gives each frame to `taken`, which makes its result, so one frame's refusal never loses the frames behind it or
an answer already made, and the gate tells the writer's doing from the world's (world.py's `_on_tty`).

Those two are tty links (`kind` "tty"). **The bus devices** are links of their own kinds, a node the program opens (`/dev/spidev*`, `/dev/i2c-*`) through which
no byte crosses: the real-time host's device layer (rtb/hosts/realtime/rtdev.c) sends each transfer to the world as a
record. The world hands it to `transfer(t, record)`, which says when the bus is done with it, and at that time to
`answer(transfer)`, which runs the device model and gives the device layer its answer:

- `SpiLink(device, path)` ("spi"): one spidev node, a chip select, and its device model, with
  `message(t_ns, settings, transfers) -> list[bytes]` (full duplex: each transfer's bytes back);
- `I2cLink(devices, path, bus_hz=, nack_errno=, chunk_bytes=)` ("i2c"): one I2C bus, its devices by
  address, each with `transaction(t_ns, messages) -> list[bytes] | None` (one bytes per read message; None: a NACK at
  the address byte), and its adapter's figures.

`t_ns` is the transfer's end (`done_ns`): a write lands then and a read samples then (§3.4). Each link owns its wire's
timing and its lock (`busy_until`: a transfer that starts while another is on the bus starts when that one ends), and
logs its exchange both ways, stamped (`log(t_ns, "h2d" | "d2h", bytes)`).

**The tty** (`Tty`): a pty the world owns, its slave reached at the program's path through a symlink. The world keeps
its own handle on the slave, so a program's close is never the tty's last and the master never sees a hangup. termios
lives in the pty, which keeps what a program sets (P6), and the world reads it back from the master (`TCGETS2`). The
**modem lines** (`ModemLines`) are the world's, by Linux's tty rules, since a pty has none: no call of the program's
reaches the world but its bytes, so a kit takes the port's open from the first sign of it
(rtb/robots/turtlebot3/kit.py's `AcmPort`). POSIX only: `Tty` imports termios when made, so this module imports on
Windows (the Dynamixel bus uses `wire_ns` there).

A robot whose programs run in a container of their own (rtb/trial/stack.py) makes its ptys there and hands
the world their masters: `Tty(path, master=fd)` is such a pty, its slave at `path` over there, and the world's own handle
on it comes from the master (`TIOCGPTPEER`), since no path of the other container's reaches it. Every link takes either
a path, for a pty the world makes, or such a `Tty`.
"""

from __future__ import annotations

import heapq
import os
import struct
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Protocol

BITS_PER_BYTE = 10  # 8N1
PROGRAM, DEVICE = "program", "device"  # a link's two ends
# The USB link's timing: this module owns it, and the OpenCR's port/usb_cdc.c computes the same `usb_ns` from the same
# figures, which tests/test_turtlebot3_firmware.py holds equal (PR T4b's repair, L5)
USB_BITS_PER_S = 12_000_000  # full speed
USB_PACKET = 64  # a full-speed bulk endpoint's packet
USB_PACKET_NS = 10_000  # a packet's overhead on the bus and in the host controller (assumed, the design's §3.5)


def wire_ns(n_bytes: int, baud: int) -> int:
    """The time `n_bytes` take on a UART at `baud` bits a second, 8N1, in ns, rounded up: a byte has arrived only once
    its stop bit has (at 1 Mbaud a byte is 10,000 ns exactly)."""
    return -(-n_bytes * BITS_PER_BYTE * 1_000_000_000 // baud)


def usb_ns(n_bytes: int) -> int:
    """A USB full-speed bulk transfer of `n_bytes`, in ns (assumed, the design's §3.5): its bits at 12 Mbit/s plus
    10 µs a 64-byte packet (research question 5 asks for a measurement)."""
    packets = max(1, -(-n_bytes // USB_PACKET))
    return -(-n_bytes * 8 * 1_000_000_000 // USB_BITS_PER_S) + packets * USB_PACKET_NS


class Arrivals:
    """Bytes on their way to a program, each due at its stamp: given in any order, and taken in their stamps', those of one
    stamp in the order they were given. A look costs what is due, however many wait."""

    def __init__(self):
        self._heap: list[tuple[int, int, bytes]] = []  # (stamp, its place among all given, bytes)
        self._given = 0

    def put(self, at_ns: int, data: bytes) -> None:
        heapq.heappush(self._heap, (at_ns, self._given, data))
        self._given += 1

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        out = []
        while self._heap and self._heap[0][0] <= t_ns:
            at_ns, _, data = heapq.heappop(self._heap)
            out.append((at_ns, data))
        return out

    def next_ns(self) -> int | None:
        return self._heap[0][0] if self._heap else None


# ---------------------------------------------------------------- the modem lines


@dataclass
class ModemLines:
    """DTR and RTS of a USB serial tty, by Linux's rules for cdc-acm and usb-serial (tty_port.c; the design's §3.5):
    both rise when the tty is opened with a baud other than 0 (`tty_port_block_til_ready`), and both fall at its last
    close when HUPCL is set (`tty_port_shutdown`). Not modelled: a modem-line ioctl (TIOCMBIS, TIOCMBIC, TIOCMSET),
    or a tcsetattr to B0, which drops DTR on cdc-acm; no call of the program's reaches the world, and no program here
    makes either. `events` holds each change, (t, dtr, rts), for the device to read; `last_ns` is the latest open or
    close, changed lines or not."""

    dtr: bool = False
    rts: bool = False
    opens: int = 0
    events: list[tuple[int, bool, bool]] = field(default_factory=list)
    last_ns: int | None = None

    def opened(self, t_ns: int, baud: int) -> None:
        self.opens += 1
        self.last_ns = t_ns
        if baud:
            self._set(t_ns, True, True)

    def closed(self, t_ns: int, hupcl: bool) -> None:
        if self.opens <= 0:
            raise RuntimeError("a close of a tty no program has open")
        self.opens -= 1
        self.last_ns = t_ns
        if self.opens == 0 and hupcl:
            self._set(t_ns, False, False)

    def _set(self, t_ns: int, dtr: bool, rts: bool) -> None:
        if (dtr, rts) != (self.dtr, self.rts):
            self.dtr, self.rts = dtr, rts
            self.events.append((t_ns, dtr, rts))


# ---------------------------------------------------------------- the tty

TCGETS2 = 0x802C542A  # _IOR('T', 0x2A, struct termios2): 44 bytes
TIOCGPTPEER = 0x5441  # _IO('T', 0x41): a master's slave, opened through the master
_TERMIOS2 = struct.Struct("<IIIIB19sII")  # iflag, oflag, cflag, lflag, line, cc[19], ispeed, ospeed


class Tty:
    """A pty the world owns, with the program's end at `path`. It starts raw at 9,600 baud, 8N1, with CREAD, CLOCAL
    and HUPCL: the c_cflag cdc-acm and usb-serial give a new tty. Linux's other default is canonical with echo; every
    program here sets raw before its device speaks, so the difference is unseen (a program that did not would see its
    device's bytes echoed back on the robot, and not here). With `master`, the pty is one a robot's own container made,
    its slave at `path` there and nothing of it here (the module's text)."""

    def __init__(self, path: str, master: int | None = None):
        import fcntl
        import termios

        self.path = path
        self.handed = master is not None
        if master is None:
            self.master, self.slave = os.openpty()
        else:
            self.master = master
            self.slave = fcntl.ioctl(master, TIOCGPTPEER, os.O_RDWR | os.O_NOCTTY | os.O_CLOEXEC)
        cc = termios.tcgetattr(self.slave)[6]
        cc[termios.VMIN], cc[termios.VTIME] = 1, 0
        cflag = termios.B9600 | termios.CS8 | termios.CREAD | termios.CLOCAL | termios.HUPCL
        termios.tcsetattr(self.slave, termios.TCSANOW, [0, 0, cflag, 0, termios.B9600, termios.B9600, cc])
        if not self.handed:
            if os.path.lexists(path):
                os.unlink(path)
            os.symlink(os.ttyname(self.slave), path)
        self.lines = ModemLines()

    def termios2(self) -> tuple[int, int]:
        """The program's settings, read from the master (`TCGETS2`, P6): (c_cflag, output baud)."""
        import fcntl

        raw = fcntl.ioctl(self.master, TCGETS2, bytes(_TERMIOS2.size))
        _, _, cflag, _, _, _, _, ospeed = _TERMIOS2.unpack(raw)
        return cflag, ospeed

    def released(self, t_ns: int) -> None:
        """The program holding the tty died without closing it (killed: no close reaches the world), for a link one
        program holds: its exit's closes, the modem lines' HUPCL rule with them, and the end of the exclusive mode its
        `TIOCEXCL` set, which a real port loses with its last close (its tty goes) and this pty keeps through the
        world's own handle, so the program started again would find the port busy."""
        import fcntl
        import termios

        hupcl = bool(self.termios2()[0] & termios.HUPCL)
        while self.lines.opens > 0:
            self.lines.closed(t_ns, hupcl)
        if not self.handed:  # the container launcher observes actual last closes, even across fork
            fcntl.ioctl(self.slave, termios.TIOCNXCL)

    def close(self) -> None:
        if not self.handed and os.path.islink(self.path):
            os.unlink(self.path)
        for fd in (self.master, self.slave):
            try:
                os.close(fd)
            except OSError:
                pass


def _tty(where: str | Tty) -> Tty:
    """A link's tty: one made here at a path, or one a robot's own container handed over."""
    return where if isinstance(where, Tty) else Tty(where)


# ---------------------------------------------------------------- the links


class Refused(ValueError):
    """What a device's model raises at a frame it refuses: malformed, or not modelled. `taken` makes it a `Refusal`."""


@dataclass(frozen=True)
class Accepted:
    """The model acted on the frame, or ignored it as the real device does."""


@dataclass(frozen=True)
class Refusal:
    """The model refused the frame, and why: its writer's doing, never the world's."""

    why: str


@dataclass(frozen=True)
class Failure:
    """The model failed on the frame, with this error: the world's own failure, never the frame's writer's."""

    error: Exception


Taken = Accepted | Refusal | Failure  # what became of one frame (the module's text)


def taken(act: Callable[..., object], *args) -> Taken:
    """What became of the frame `act(*args)` gives its model: the one place an error on a frame becomes its result."""
    try:
        act(*args)
    except Refused as e:
        return Refusal(str(e))
    except Exception as e:
        return Failure(e)
    return Accepted()


class Link(Protocol):
    """One byte channel between a program's tty and a device, and its delivery model; or a bus device's node, whose
    `due` and `next_ns` have nothing (its transfers are the world's to answer) and whose `busy_ns` is its bus's lock."""

    tty: Tty  # the program's end
    kind: str  # "tty", or a bus device's "spi" or "i2c" (RTB_LINKS' path=id:kind)

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]: ...
    def due(self, end: str, t_ns: int) -> list[tuple[int, bytes]]: ...
    def next_ns(self, end: str) -> int | None: ...
    def busy_ns(self, end: str) -> int: ...


class Device(Protocol):
    """A device model behind a `PtyLink`: it hears the program's bytes and stamps its own. `busy_ns` is when its wire is
    done with every byte it has had, those it skipped or refused too, and with the answers they ask for."""

    def command(self, t_ns: int, data: bytes) -> list[Taken]: ...
    def due(self, t_ns: int) -> list[tuple[int, bytes]]: ...
    def next_ns(self) -> int | None: ...
    def busy_ns(self) -> int: ...


class PtyLink:
    """A device model behind a tty at `path`: the program's writes reach it at once (the wire's time is the device's
    to model), and its bytes arrive on its own stamps."""

    kind = "tty"

    def __init__(self, device: Device, path: str | Tty):
        self.device = device
        self.tty = _tty(path)

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]:
        _program(end)
        return self.device.command(t_ns, data)

    def due(self, end: str, t_ns: int) -> list[tuple[int, bytes]]:
        _program(end)
        return self.device.due(t_ns)

    def next_ns(self, end: str) -> int | None:
        _program(end)
        return self.device.next_ns()

    def busy_ns(self, end: str) -> int:
        _program(end)
        return self.device.busy_ns()


class UsbCdcLink:
    """A USB CDC ACM port at `path` (the design's §3.5). The program's writes are OUT transfers, the device's are IN
    transfers (a firmware starts one at a SOF, so on a tick's boundary); each arrives at its start plus `usb_ns`, one
    transfer in flight each way at a time. The line state is the tty's: `lines` (SET_CONTROL_LINE_STATE's DTR and RTS)
    and `baud()` (SET_LINE_CODING's rate). What the device does with them is its firmware's."""

    kind = "tty"

    def __init__(self, path: str | Tty):
        self.tty = _tty(path)
        self._q: dict[str, deque] = {PROGRAM: deque(), DEVICE: deque()}  # toward each end: (stamp, bytes)
        self._free = {PROGRAM: 0, DEVICE: 0}  # when the transfer toward each end is next free
        self._events = 0  # `lines.events` made into requests (`requests`)
        self._coding: bytes | None = None  # the line coding last sent
        self._control: list[tuple[int, bytes]] = []  # requests on their way: (arrival, bytes)
        self._ep0_free = 0  # when endpoint 0 is next free: cdc-acm sends one request at a time (usb_control_msg)

    @property
    def lines(self) -> ModemLines:
        return self.tty.lines

    def baud(self) -> int:
        return self.tty.termios2()[1]

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]:
        """The bytes on their way: no frames here, which are the firmware's behind the port to read and refuse."""
        to = {PROGRAM: DEVICE, DEVICE: PROGRAM}[end]
        self._free[to] = max(self._free[to], t_ns) + usb_ns(len(data))
        self._q[to].append((self._free[to], bytes(data)))
        return []

    def due(self, end: str, t_ns: int) -> list[tuple[int, bytes]]:
        q, out = self._q[end], []
        while q and q[0][0] <= t_ns:
            out.append(q.popleft())
        return out

    def next_ns(self, end: str) -> int | None:
        q = self._q[end]
        return q[0][0] if q else None

    def busy_ns(self, end: str) -> int:
        return self._free[{PROGRAM: DEVICE, DEVICE: PROGRAM}[end]]

    def requests(self, t0_ns: int, t1_ns: int) -> list[tuple[int, bytes]]:
        """The class requests the host's cdc-acm sends the device on endpoint 0 that arrive in (t0, t1], in order,
        each its 8-byte setup packet then its data stage, stamped at its arrival, `usb_ns` of its bytes after the line
        event that made it, or after the request before it (one at a time on endpoint 0): SET_CONTROL_LINE_STATE at
        each change of DTR or RTS (`lines.events`); and SET_LINE_CODING when the tty's rate or framing differs from the
        last sent, which this tick reads after the step's turns. A tcsetattr is not reported, and a program sets its
        line with its open, at the same τ, so the change is stamped at the latest open or close of the step
        (`lines.last_ns`), else at t1 (assumed; PR T4b's repair, L5). The first call takes the tty's
        settings as sent already, as cdc-acm's own at the device's probe."""
        lines = self.lines.events
        for t, dtr, rts in lines[self._events:]:
            self._send(t, struct.pack("<BBHHH", 0x21, CDC_SET_CONTROL_LINE_STATE, int(dtr) | int(rts) << 1, 0, 0))
        self._events = len(lines)
        coding = _line_coding(*self.tty.termios2())
        if self._coding is None:
            self._coding = coding
        elif coding != self._coding:
            self._coding = coding
            last = self.lines.last_ns
            self._send(last if last is not None and last >= t0_ns else t1_ns,
                       struct.pack("<BBHHH", 0x21, CDC_SET_LINE_CODING, 0, 0, len(coding)) + coding)
        if not self._control:  # most ticks
            return []
        due = sorted((r for r in self._control if r[0] <= t1_ns), key=lambda r: r[0])
        if any(at <= t0_ns for at, _ in due):
            raise RuntimeError(f"{self.tty.path}: a control request stamped at or before the tick's start ({t0_ns} ns)")
        self._control = [r for r in self._control if r[0] > t1_ns]
        return due

    def _send(self, at_ns: int, request: bytes) -> None:
        self._ep0_free = max(self._ep0_free, at_ns) + usb_ns(len(request))
        self._control.append((self._ep0_free, request))


CDC_SET_LINE_CODING, CDC_SET_CONTROL_LINE_STATE = 0x20, 0x22  # CDC PSTN's requests (usbd_cdc.h)
_CSIZE, _CSTOPB, _PARENB, _PARODD = 0o60, 0o100, 0o400, 0o1000  # <asm-generic/termbits.h>


def _line_coding(cflag: int, baud: int) -> bytes:
    """SET_LINE_CODING's data stage for a tty's settings: dwDTERate, bCharFormat (0: 1 stop bit, 2: 2),
    bParityType (0 none, 1 odd, 2 even), bDataBits (cdc-acm's acm_tty_set_termios)."""
    parity = 0 if not cflag & _PARENB else 1 if cflag & _PARODD else 2
    return struct.pack("<IBBB", baud, 2 if cflag & _CSTOPB else 0, parity, 5 + ((cflag & _CSIZE) >> 4))


# ---------------------------------------------------------------- the bus devices

SPI_TRANSFER_NS = 10_000  # a controller's overhead per SPI transfer (assumed)
I2C_CHUNK_NS = 10_000  # an I2C controller's overhead per hardware transaction (assumed, §3.5)
I2C_M_RD = 0x0001  # <linux/i2c.h>
SPI_BUFSIZ, I2C_MAX, I2C_RDWR_MAX = 4096, 8192, 42  # spidev's and i2c-dev's own limits
_SPI_HEAD, _SPI_XFER = struct.Struct("<BBHII"), struct.Struct("<IIHBBBBxx")  # a transfer's record, its header's layout (rtdev.c's)
_I2C_HEAD, _I2C_MSG = struct.Struct("<BxH"), struct.Struct("<HHH")
_SPI_TX, _SPI_RX = 1, 2  # an SPI transfer's flags: a transmit buffer, a receive buffer
_RESULT = struct.Struct("<i")  # an answer's first field: 0, or -errno


@dataclass(frozen=True)
class SpiSettings:
    """An SPI device's settings in force, which spidev keeps on the device: `mode` (SPI_MODE_0 to 3, with flags such
    as SPI_LSB_FIRST, 0x08), `bits_per_word`, and `max_speed_hz`, 0 while it is the device tree's (the link's
    `device_tree_hz`, as spidev's speed is again after the device's last close)."""

    mode: int
    bits_per_word: int
    max_speed_hz: int


@dataclass(frozen=True)
class SpiTransfer:
    """One `spi_ioc_transfer` of a message: `tx`, the bytes clocked out (zeros when it has no transmit buffer,
    `has_tx` False), `wants_rx`, whether the program takes the bytes clocked in, and its own fields, where 0 for
    `speed_hz` or `bits_per_word` is the device's. `cs_change` is 0 or 1, whatever the program set, as spidev's
    `!!u_tmp->cs_change` makes it (spidev.c:271 in Radxa's and Armbian's 6.1 trees, :276 in the Pi's rpi-6.12.y)."""

    tx: bytes
    has_tx: bool
    wants_rx: bool
    speed_hz: int
    bits_per_word: int
    delay_usecs: int
    cs_change: int
    word_delay_usecs: int


@dataclass(frozen=True)
class I2cMessage:
    """One message of an I2C transaction: to `addr` (7-bit), a read of `length` bytes, or a write of `data`, `length`
    of them (b"" for a read). A length of 0 is valid: the address phase alone."""

    addr: int
    read: bool
    length: int
    data: bytes


class SpiDevice(Protocol):
    """An SPI chip behind an `SpiLink`: at `t_ns`, the message's end, the bytes it clocked out for each transfer, as
    many as went in. It refuses by name a mode, word size or chip-select pattern it does not speak."""

    def message(self, t_ns: int, settings: SpiSettings, transfers: list[SpiTransfer]) -> list[bytes]: ...


class I2cDevice(Protocol):
    """An I2C chip on an `I2cLink`'s bus: at `t_ns`, the transaction's end, the messages addressed to it; one bytes
    per read message, each its length, or None for a NACK at the address byte."""

    def transaction(self, t_ns: int, messages: list[I2cMessage]) -> list[bytes] | None: ...


@dataclass
class Transfer:
    """A transfer in flight on a bus device's link: asked at `t_ns`, done at `done_ns`, when its answer is due; what
    its record asked (`request`); and `refused`, the errno its adapter answers before any device hears it (None: the
    device model answers)."""

    t_ns: int
    done_ns: int
    request: object
    refused: int | None = None


def no_log(t_ns: int, direction: str, data: bytes) -> None:
    """A bus device link's log when it is given none: each transfer's record ("h2d") and its answer ("d2h")."""


class _BusLink:
    """What a bus device's link is, whatever its bus: a pty at `path` for the node's identity and its open, through
    which no byte crosses (`due` and `next_ns` are empty); its transfers in flight, answered in the order they began;
    the bus's lock (`busy_until`); and the exchange's log. Each bus gives `_parse`
    (its record), `_wire_ns` (the time on the wire, and the errno if its adapter refuses the transfer at once) and
    `_run` (the device's answer, at the transfer's end)."""

    kind: str

    def __init__(self, path: str | Tty, log: Callable[[int, str, bytes], None] | None):
        self.tty = _tty(path)
        self.busy_until = 0
        self.log = log or no_log
        self._flight: deque[Transfer] = deque()

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]:
        raise RuntimeError(f"{self.tty.path}: a bus device's link carries transfers, not bytes")

    def due(self, end: str, t_ns: int) -> list[tuple[int, bytes]]:
        _program(end)
        return []

    def next_ns(self, end: str) -> int | None:
        _program(end)
        return None

    def busy_ns(self, end: str) -> int:
        _program(end)
        return self.busy_until

    def transfer(self, t_ns: int, record: bytes) -> Transfer:
        """The transfer `record` (the device layer's, rtdev.c) asks for at `t_ns`: it starts once the bus is free, and
        holds the bus until it is done."""
        try:
            request = self._parse(record)
        except struct.error as e:
            raise RuntimeError(f"{self.tty.path}: a {self.kind} record of {len(record)} bytes is short: {e}") from None
        wire, refused = self._wire_ns(request)
        x = Transfer(t_ns, max(t_ns, self.busy_until) + wire, request, refused)
        self.busy_until = x.done_ns
        self._flight.append(x)
        self.log(t_ns, "h2d", record)
        return x

    def answer(self, x: Transfer) -> bytes:
        """The answer to the oldest transfer in flight, `x`, at its end: its result, then, on 0, the bytes for the
        program's receive buffers."""
        if not self._flight or self._flight[0] is not x:
            raise RuntimeError(f"{self.tty.path}: a transfer answered out of the order the bus ran them")
        self._flight.popleft()
        if x.refused is not None:
            payload = _RESULT.pack(-x.refused)
        else:
            err, rx = self._run(x)
            payload = _RESULT.pack(-err) + (b"" if err else rx)
        self.log(x.done_ns, "d2h", payload)
        return payload

    def _parse(self, record: bytes) -> object:
        raise NotImplementedError

    def _wire_ns(self, request) -> tuple[int, int | None]:
        raise NotImplementedError

    def _run(self, x: Transfer) -> tuple[int, bytes]:
        raise NotImplementedError


class SpiLink(_BusLink):
    """A spidev node at `path`, one chip select, and the device on it (§3.5). Each of a message's transfers takes its
    words' bits at its speed (its own, else the device's), plus its `delay_usecs`, plus `SPI_TRANSFER_NS`; the device
    answers at the message's end. `device_tree_hz` is the node's speed from the device tree, which a transfer runs at
    when neither it nor the program's settings set one (spidev's `spi->max_speed_hz`, its speed again after the last
    close: the Microduck's ToF node's 8 MHz, PR D3a); None where it is not known, and a transfer that would run at it
    fails by name. Not modelled: a controller's clamp to its own maximum and its divider's rounding, and
    `word_delay_usecs` (a transfer with one fails by name)."""

    kind = "spi"

    def __init__(self, device: SpiDevice, path: str | Tty, log: Callable[[int, str, bytes], None] | None = None,
                 device_tree_hz: int | None = None):
        super().__init__(path, log)
        self.device = device
        self.device_tree_hz = device_tree_hz

    def _parse(self, record: bytes) -> tuple[SpiSettings, list[SpiTransfer]]:
        kind, bits, n, mode, speed = _SPI_HEAD.unpack_from(record)
        if kind != 1:
            raise RuntimeError(f"{self.tty.path}: a record of kind {kind} on an SPI link")
        at, transfers = _SPI_HEAD.size, []
        for _ in range(n):
            length, speed_hz, delay, word_bits, cs_change, word_delay, flags = _SPI_XFER.unpack_from(record, at)
            at += _SPI_XFER.size
            if length > SPI_BUFSIZ:
                raise RuntimeError(f"{self.tty.path}: a transfer of {length} bytes: spidev refuses more than {SPI_BUFSIZ}")
            tx = bytes(record[at:at + length]) if flags & _SPI_TX else bytes(length)
            at += length if flags & _SPI_TX else 0
            transfers.append(SpiTransfer(tx, bool(flags & _SPI_TX), bool(flags & _SPI_RX), speed_hz, word_bits, delay,
                                         1 if cs_change else 0, word_delay))  # spidev's !!, the SpiTransfer's note
        if at != len(record):
            raise RuntimeError(f"{self.tty.path}: an SPI record of {len(record)} bytes holds {at}")
        return SpiSettings(mode, bits, speed), transfers

    def _wire_ns(self, request: tuple[SpiSettings, list[SpiTransfer]]) -> tuple[int, None]:
        settings, transfers = request
        ns = 0
        for i, x in enumerate(transfers):
            speed = x.speed_hz or settings.max_speed_hz or self.device_tree_hz
            if not speed:
                raise RuntimeError(f"{self.tty.path}: transfer {i} runs at the device tree's speed, which this link "
                                   "does not know (the program sets none with SPI_IOC_WR_MAX_SPEED_HZ or the "
                                   "transfer's speed_hz)")
            if x.word_delay_usecs:
                raise RuntimeError(f"{self.tty.path}: transfer {i} has a word delay, which is not modelled")
            bits = x.bits_per_word or settings.bits_per_word
            size = 1 if bits <= 8 else 2 if bits <= 16 else 4  # a word's bytes in the buffer, as spidev's
            if len(x.tx) % size:
                raise RuntimeError(f"{self.tty.path}: transfer {i} is {len(x.tx)} bytes, not whole {bits}-bit words")
            ns += -(-(len(x.tx) // size) * bits * 1_000_000_000 // speed) + x.delay_usecs * 1000 + SPI_TRANSFER_NS
        return ns, None

    def _run(self, x: Transfer) -> tuple[int, bytes]:
        settings, transfers = x.request
        rx = self.device.message(x.done_ns, settings, transfers)
        if len(rx) != len(transfers) or any(len(r) != len(t.tx) for r, t in zip(rx, transfers)):
            raise RuntimeError(f"{self.tty.path}: the device answered {[len(r) for r in rx]} bytes to transfers of "
                               f"{[len(t.tx) for t in transfers]}")
        return 0, b"".join(bytes(r) for r, t in zip(rx, transfers) if t.wants_rx)


class I2cLink(_BusLink):
    """An i2c-dev node at `path`: one bus, its devices by 7-bit address, and its adapter's figures (§3.5): its clock
    (`bus_hz`); the errno of a NACK (`nack_errno`: the RK3566's ENXIO, the Pi 5's EREMOTEIO); and the most bytes a
    controller moves in one hardware transaction, each taking `I2C_CHUNK_NS` (`chunk_bytes`: the RK3566's 32; None where
    no figure gives one). The errnos are Linux's numbers, which the kit gives (Windows' `errno` has no EREMOTEIO). A
    zero-length message goes out as the address phase alone. Each message is a start, the address byte and each data
    byte at 9 bit-times; a transaction ends with one stop. An address no device answers NACKs at its address
    byte, without the model. A device that answers None NACKs at the time the whole transaction would take (its model
    is run at that end). Not modelled: a transaction to several addresses."""

    kind = "i2c"

    def __init__(self, devices: dict[int, I2cDevice], path: str | Tty, *, bus_hz: int, nack_errno: int,
                 chunk_bytes: int | None, log: Callable[[int, str, bytes], None] | None = None):
        super().__init__(path, log)
        self.devices, self.bus_hz, self.nack_errno = dict(devices), bus_hz, nack_errno
        self.chunk_bytes = chunk_bytes

    def _parse(self, record: bytes) -> list[I2cMessage]:
        kind, n = _I2C_HEAD.unpack_from(record)
        if kind != 2:
            raise RuntimeError(f"{self.tty.path}: a record of kind {kind} on an I2C link")
        if n > I2C_RDWR_MAX:
            raise RuntimeError(f"{self.tty.path}: a transaction of {n} messages: i2c-dev refuses more than {I2C_RDWR_MAX}")
        at, messages = _I2C_HEAD.size, []
        for _ in range(n):
            addr, flags, length = _I2C_MSG.unpack_from(record, at)
            at += _I2C_MSG.size
            if flags & ~I2C_M_RD:
                raise RuntimeError(f"{self.tty.path}: a message's flags 0x{flags:x}: only I2C_M_RD is modelled")
            if length > I2C_MAX:
                raise RuntimeError(f"{self.tty.path}: a message of {length} bytes: i2c-dev refuses more than {I2C_MAX}")
            read = bool(flags & I2C_M_RD)
            messages.append(I2cMessage(addr, read, length, b"" if read else bytes(record[at:at + length])))
            at += 0 if read else length
        if at != len(record) or not messages:
            raise RuntimeError(f"{self.tty.path}: an I2C record of {len(record)} bytes holds {at}, "
                               f"{len(messages)} messages")
        if len({m.addr for m in messages}) > 1:
            raise RuntimeError(f"{self.tty.path}: a transaction to several addresses is not modelled")
        return messages

    def _ns(self, bits: int, chunks: int) -> int:
        return -(-bits * 1_000_000_000 // self.bus_hz) + chunks * I2C_CHUNK_NS

    def _wire_ns(self, request: list[I2cMessage]) -> tuple[int, int | None]:
        if request[0].addr not in self.devices:
            return self._ns(1 + 9 + 1, 1 if self.chunk_bytes else 0), self.nack_errno  # a start, the address, a stop
        bits = sum((1 + m.length) * 9 + 1 for m in request) + 1
        chunks = sum(max(1, -(-m.length // self.chunk_bytes)) for m in request) if self.chunk_bytes else 0
        return self._ns(bits, chunks), None

    def _run(self, x: Transfer) -> tuple[int, bytes]:
        messages = x.request
        rx = self.devices[messages[0].addr].transaction(x.done_ns, messages)
        if rx is None:
            return self.nack_errno, b""
        reads = [m for m in messages if m.read]
        if len(rx) != len(reads) or any(len(r) != m.length for r, m in zip(rx, reads)):
            raise RuntimeError(f"{self.tty.path}: the device at 0x{messages[0].addr:02x} answered "
                               f"{[len(r) for r in rx]} bytes to reads of {[m.length for m in reads]}")
        return 0, b"".join(bytes(r) for r in rx)


def _program(end: str) -> None:
    if end != PROGRAM:
        raise ValueError(f"this link's other end is a device model, not {end!r}")
