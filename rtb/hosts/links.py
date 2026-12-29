"""The links between a robot's programs and the devices they talk to, and the time bytes take on them. A device's bytes
arrive whole, at their last byte's time: a driver acts only on whole packets, and its timeouts are milliseconds.

A link has two ends, `PROGRAM`, the program's tty, and `DEVICE`, what is behind it: a device model (`PtyLink`), or a
firmware's USB device (`UsbCdcLink`). A `SpiLink` or `I2cLink` is no byte channel: the device layer (rtdev.c) sends each
transfer as a record, and `answer` gives it its time and its answer.

What a tty carries is untrusted, since a solver with a login may write it. So no frame raises: each becomes a `Taken`,
which tells the writer's doing (`Refusal`) from the world's (`Failure`).

This module must import on Windows, so only `Tty` imports termios.
"""

from __future__ import annotations

import heapq
import os
import struct
from collections import deque
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Callable, Mapping, Protocol

BITS_PER_BYTE = 10  # 8N1
PROGRAM, DEVICE = "program", "device"  # a link's two ends
NEVER = 1 << 62  # ns: no time at all
# A USB link's timing, which the OpenCR's port/usb_cdc.c computes from the same figures
USB_BITS_PER_S = 12_000_000  # full speed
USB_PACKET = 64  # a full-speed bulk endpoint's packet
USB_PACKET_NS = 10_000  # a packet's overhead on the bus and in the host controller (assumed)


def wire_ns(n_bytes: int, baud: int) -> int:
    """The time `n_bytes` take on a UART, 8N1, in ns, rounded up: a byte has arrived only once its stop bit has."""
    return -(-n_bytes * BITS_PER_BYTE * 1_000_000_000 // baud)


def usb_ns(n_bytes: int) -> int:
    """A USB full-speed bulk transfer of `n_bytes`, in ns (assumed): its bits, and USB_PACKET_NS a packet."""
    packets = max(1, -(-n_bytes // USB_PACKET))
    return -(-n_bytes * 8 * 1_000_000_000 // USB_BITS_PER_S) + packets * USB_PACKET_NS


class Arrivals:
    """Bytes on their way to a program, each due at its stamp, given in any order. Those of one stamp keep theirs."""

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


@dataclass
class ModemLines:
    """DTR and RTS of a USB serial tty, by Linux's rules (tty_port.c), since a pty has none: both rise when it is opened
    with a baud other than 0, and fall at its last close if HUPCL is set. Not modelled: a modem-line ioctl, or a
    tcsetattr to B0."""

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


TCGETS2 = 0x802C542A  # _IOR('T', 0x2A, struct termios2): 44 bytes
TIOCGPTPEER = 0x5441  # _IO('T', 0x41): a master's slave, opened through the master
_TERMIOS2 = struct.Struct("<IIIIB19sII")  # iflag, oflag, cflag, lflag, line, cc[19], ispeed, ospeed


class Tty:
    """A pty the world owns, its slave at the program's `path` through a symlink. The world keeps its own handle on the
    slave, so a program's close never hangs up the master. It starts raw at 9,600 baud, 8N1, with cdc-acm's c_cflag.
    With `master`, a robot's container made the pty."""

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
        """The program's settings, read from the master: (c_cflag, output baud)."""
        import fcntl

        raw = fcntl.ioctl(self.master, TCGETS2, bytes(_TERMIOS2.size))
        _, _, cflag, _, _, _, _, ospeed = _TERMIOS2.unpack(raw)
        return cflag, ospeed

    def released(self, t_ns: int) -> None:
        """The program holding the tty died without closing it: the closes its exit makes, and the end of its
        `TIOCEXCL`, which this pty would keep through the world's own handle."""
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
    return where if isinstance(where, Tty) else Tty(where)


class Refused(ValueError):
    """What a device's model raises at a frame it refuses: malformed, or not modelled."""


@dataclass(frozen=True)
class Accepted:
    """The model acted on the frame, or ignored it as the real device does."""


@dataclass(frozen=True)
class Refusal:
    why: str


@dataclass(frozen=True)
class Failure:
    error: Exception


Taken = Accepted | Refusal | Failure  # what became of one frame


def taken(act: Callable[..., object], *args) -> Taken:
    try:
        act(*args)
    except Refused as e:
        return Refusal(str(e))
    except Exception as e:
        return Failure(e)
    return Accepted()


class Link(Protocol):
    """One byte channel. `write` takes bytes from one end and stamps their arrival at the other; `due` is what has
    arrived at `end` by then, in order, and `next_ns` its next arrival; `busy_ns` is when the wire is done with all that
    `end` has written and the answers it asks for."""

    tty: Tty  # the program's end

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]: ...
    def due(self, end: str, t_ns: int) -> list[tuple[int, bytes]]: ...
    def next_ns(self, end: str) -> int | None: ...
    def busy_ns(self, end: str) -> int: ...


class Device(Protocol):
    """A device model behind a `PtyLink`: it hears the program's bytes and stamps its own. `busy_ns` counts refused
    bytes too."""

    def command(self, t_ns: int, data: bytes) -> list[Taken]: ...
    def due(self, t_ns: int) -> list[tuple[int, bytes]]: ...
    def next_ns(self) -> int | None: ...
    def busy_ns(self) -> int: ...


class Models:
    """The base of what a robot's devices module makes, from which the devices process answers: each exchange node's chip
    models by its path, and for each tty what makes its `Link` from the `Tty`."""

    spi: Mapping[str, SpiDevice] = MappingProxyType({})
    i2c: Mapping[str, dict[int, I2cDevice]] = MappingProxyType({})
    serial: Mapping[str, Callable[[Tty], Link]] = MappingProxyType({})
    boot: dict | None = None  # what a failed boot tells of their making

    def tick(self, now_ns: int) -> int:
        """Runs what is due on the host's clock, at each pass, and says when the next is."""
        return NEVER

    def exited(self, unit: str, code: int, t_ns: int) -> None:
        """A unit has exited, by the launcher's word, which a root login can fake."""

    def asked(self, what: dict) -> dict:
        """The kit's own asks (client.py's `ask_kit`)."""
        raise ValueError(f"this robot's devices are asked nothing, not {sorted(what)}")

    def close(self) -> None:
        """However the process ends."""


class PtyLink:
    """A device model behind a tty. The program's writes reach it at once: the wire's time is the device's to model."""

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
    """A USB CDC ACM port. The program's writes are OUT transfers and the device's IN transfers, one in flight each way
    at a time, each arriving `usb_ns` after its start."""

    def __init__(self, path: str | Tty):
        self.tty = _tty(path)
        self._q: dict[str, deque] = {PROGRAM: deque(), DEVICE: deque()}  # toward each end: (stamp, bytes)
        self._free = {PROGRAM: 0, DEVICE: 0}  # when the transfer toward each end is next free
        self._events = 0  # how many of `lines.events` are requests already
        self._coding: bytes | None = None  # the line coding last sent
        self._control: list[tuple[int, bytes]] = []  # requests on their way: (arrival, bytes)
        self._ep0_free = 0  # when endpoint 0 is next free: cdc-acm sends one request at a time (usb_control_msg)

    @property
    def lines(self) -> ModemLines:
        return self.tty.lines

    def baud(self) -> int:
        return self.tty.termios2()[1]

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]:
        """No frames here: the firmware behind the port reads and refuses them."""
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
        """The class requests the host's cdc-acm sends on endpoint 0 that arrive in (t0, t1], each its setup packet then
        its data stage: SET_CONTROL_LINE_STATE at each change of DTR or RTS, SET_LINE_CODING at each of the tty's rate
        or framing. A tcsetattr isn't reported, so it is stamped at the step's latest open or close, else at t1
        (assumed)."""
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
    """SET_LINE_CODING's data stage: dwDTERate, bCharFormat (0: 1 stop bit, 2: 2), bParityType (0 none, 1 odd, 2 even),
    bDataBits (cdc-acm's acm_tty_set_termios)."""
    parity = 0 if not cflag & _PARENB else 1 if cflag & _PARODD else 2
    return struct.pack("<IBBB", baud, 2 if cflag & _CSTOPB else 0, parity, 5 + ((cflag & _CSIZE) >> 4))


SPI_TRANSFER_NS = 10_000  # a controller's overhead per SPI transfer (assumed)
I2C_CHUNK_NS = 10_000  # an I2C controller's overhead per hardware transaction (assumed)
I2C_M_RD = 0x0001  # <linux/i2c.h>
SPI_BUFSIZ, I2C_MAX, I2C_RDWR_MAX = 4096, 8192, 42  # spidev's and i2c-dev's own limits
_SPI_HEAD, _SPI_XFER = struct.Struct("<BBHII"), struct.Struct("<IIHBBBBxx")  # a transfer's record, its header's layout (rtdev.c's)
_I2C_HEAD, _I2C_MSG = struct.Struct("<BxH"), struct.Struct("<HHH")
_SPI_TX, _SPI_RX = 1, 2  # an SPI transfer's flags: a transmit buffer, a receive buffer
_RESULT = struct.Struct("<i")  # an answer's first field: 0, or -errno


@dataclass(frozen=True)
class SpiSettings:
    """An SPI device's settings in force. `max_speed_hz` is 0 while it is the device tree's, as after its last close."""

    mode: int
    bits_per_word: int
    max_speed_hz: int


@dataclass(frozen=True)
class SpiTransfer:
    """One `spi_ioc_transfer`. `tx` is zeros with no transmit buffer; 0 for `speed_hz` or `bits_per_word` is the
    device's."""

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
    """One message of an I2C transaction, to a 7-bit `addr`. A `length` of 0 is valid: the address phase alone."""

    addr: int
    read: bool
    length: int
    data: bytes


class SpiDevice(Protocol):
    """An SPI chip: at `t_ns`, the message's end, the bytes it clocked out for each transfer, as many as went in. It
    refuses by name a mode, word size or chip-select pattern it doesn't speak."""

    def message(self, t_ns: int, settings: SpiSettings, transfers: list[SpiTransfer]) -> list[bytes]: ...


class I2cDevice(Protocol):
    """An I2C chip: at `t_ns`, the transaction's end, one bytes per read message, or None for a NACK at the address."""

    def transaction(self, t_ns: int, messages: list[I2cMessage]) -> list[bytes] | None: ...


class SpiLink:
    """A spidev node: one chip select, and the device on it. `device_tree_hz` is its speed when neither a transfer nor
    the program sets one (None: unknown, and the transfer fails by name). Not modelled: a controller's own maximum, its
    divider's rounding, and `word_delay_usecs`, which fails by name."""

    def __init__(self, device: SpiDevice, path: str, device_tree_hz: int | None):
        self.device, self.path, self.device_tree_hz = device, path, device_tree_hz

    def answer(self, t_ns: int, record: bytes) -> tuple[int, bytes]:
        """How long the transfers that `record` (rtdev.c's) asks for at `t_ns` hold the bus, ns, and their answer: a
        result, then the bytes for the program's buffers."""
        settings, transfers = self._parse(record)
        hold = self._wire_ns(settings, transfers)
        rx = self.device.message(t_ns + hold, settings, transfers)
        if len(rx) != len(transfers) or any(len(r) != len(t.tx) for r, t in zip(rx, transfers)):
            raise RuntimeError(f"{self.path}: the device answered {[len(r) for r in rx]} bytes to transfers of "
                               f"{[len(t.tx) for t in transfers]}")
        return hold, _RESULT.pack(0) + b"".join(bytes(r) for r, t in zip(rx, transfers) if t.wants_rx)

    def _parse(self, record: bytes) -> tuple[SpiSettings, list[SpiTransfer]]:
        kind, bits, n, mode, speed = _SPI_HEAD.unpack_from(record)
        if kind != 1:
            raise RuntimeError(f"{self.path}: a record of kind {kind} on an SPI link")
        at, transfers = _SPI_HEAD.size, []
        for _ in range(n):
            length, speed_hz, delay, word_bits, cs_change, word_delay, flags = _SPI_XFER.unpack_from(record, at)
            at += _SPI_XFER.size
            if length > SPI_BUFSIZ:
                raise RuntimeError(f"{self.path}: a transfer of {length} bytes: spidev refuses more than {SPI_BUFSIZ}")
            tx = bytes(record[at:at + length]) if flags & _SPI_TX else bytes(length)
            at += length if flags & _SPI_TX else 0
            transfers.append(SpiTransfer(tx, bool(flags & _SPI_TX), bool(flags & _SPI_RX), speed_hz, word_bits, delay,
                                         1 if cs_change else 0, word_delay))
        if at != len(record):
            raise RuntimeError(f"{self.path}: an SPI record of {len(record)} bytes holds {at}")
        return SpiSettings(mode, bits, speed), transfers

    def _wire_ns(self, settings: SpiSettings, transfers: list[SpiTransfer]) -> int:
        ns = 0
        for i, x in enumerate(transfers):
            speed = x.speed_hz or settings.max_speed_hz or self.device_tree_hz
            if not speed:
                raise RuntimeError(f"{self.path}: transfer {i} runs at the device tree's speed, which this link does not "
                                   "know (the program sets none with SPI_IOC_WR_MAX_SPEED_HZ or the transfer's "
                                   "speed_hz)")
            if x.word_delay_usecs:
                raise RuntimeError(f"{self.path}: transfer {i} has a word delay, which is not modelled")
            bits = x.bits_per_word or settings.bits_per_word
            size = 1 if bits <= 8 else 2 if bits <= 16 else 4  # a word's bytes in the buffer, as spidev's
            if len(x.tx) % size:
                raise RuntimeError(f"{self.path}: transfer {i} is {len(x.tx)} bytes, not whole {bits}-bit words")
            ns += -(-(len(x.tx) // size) * bits * 1_000_000_000 // speed) + x.delay_usecs * 1000 + SPI_TRANSFER_NS
        return ns


class I2cLink:
    """An i2c-dev node: one bus, its devices by 7-bit address, and its adapter's figures: `nack_errno`, Linux's number
    (the RK3566's ENXIO, the Pi 5's EREMOTEIO), and `chunk_bytes`, the most its controller moves in one hardware
    transaction (None: unknown). Each byte is 9 bit-times. Not modelled: a transaction to several addresses."""

    def __init__(self, devices: dict[int, I2cDevice], path: str, *, bus_hz: int, nack_errno: int,
                 chunk_bytes: int | None):
        self.devices, self.path, self.bus_hz, self.nack_errno = devices, path, bus_hz, nack_errno
        self.chunk_bytes = chunk_bytes

    def answer(self, t_ns: int, record: bytes) -> tuple[int, bytes]:
        """As a `SpiLink`'s, for one transaction."""
        messages = self._parse(record)
        device = self.devices.get(messages[0].addr)
        if device is None:
            # a start, the address, a stop
            return self._wire_ns(1 + 9 + 1, 1 if self.chunk_bytes else 0), _RESULT.pack(-self.nack_errno)
        chunks = sum(max(1, -(-m.length // self.chunk_bytes)) for m in messages) if self.chunk_bytes else 0
        hold = self._wire_ns(sum((1 + m.length) * 9 + 1 for m in messages) + 1, chunks)
        rx = device.transaction(t_ns + hold, messages)
        if rx is None:
            return hold, _RESULT.pack(-self.nack_errno)
        reads = [m for m in messages if m.read]
        if len(rx) != len(reads) or any(len(r) != m.length for r, m in zip(rx, reads)):
            raise RuntimeError(f"{self.path}: the device at 0x{messages[0].addr:02x} answered {[len(r) for r in rx]} "
                               f"bytes to reads of {[m.length for m in reads]}")
        return hold, _RESULT.pack(0) + b"".join(bytes(r) for r in rx)

    def _parse(self, record: bytes) -> list[I2cMessage]:
        kind, n = _I2C_HEAD.unpack_from(record)
        if kind != 2:
            raise RuntimeError(f"{self.path}: a record of kind {kind} on an I2C link")
        if n > I2C_RDWR_MAX:
            raise RuntimeError(f"{self.path}: a transaction of {n} messages: i2c-dev refuses more than {I2C_RDWR_MAX}")
        at, messages = _I2C_HEAD.size, []
        for _ in range(n):
            addr, flags, length = _I2C_MSG.unpack_from(record, at)
            at += _I2C_MSG.size
            if flags & ~I2C_M_RD:
                raise RuntimeError(f"{self.path}: a message's flags 0x{flags:x}: only I2C_M_RD is modelled")
            if length > I2C_MAX:
                raise RuntimeError(f"{self.path}: a message of {length} bytes: i2c-dev refuses more than {I2C_MAX}")
            read = bool(flags & I2C_M_RD)
            messages.append(I2cMessage(addr, read, length, b"" if read else bytes(record[at:at + length])))
            at += 0 if read else length
        if at != len(record) or not messages:
            raise RuntimeError(f"{self.path}: an I2C record of {len(record)} bytes holds {at}, {len(messages)} messages")
        if len({m.addr for m in messages}) > 1:
            raise RuntimeError(f"{self.path}: a transaction to several addresses is not modelled")
        return messages

    def _wire_ns(self, bits: int, chunks: int) -> int:
        return -(-bits * 1_000_000_000 // self.bus_hz) + chunks * I2C_CHUNK_NS


def _program(end: str) -> None:
    if end != PROGRAM:
        raise ValueError(f"this link's other end is a device model, not {end!r}")
