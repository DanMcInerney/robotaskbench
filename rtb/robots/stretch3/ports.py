"""The Stretch 3's six Arduino boards at their USB serial ports: four steppers, the power board ("pimu") and the wrist's
("wacc"). RTB's own, from the protocol as `stretch_body` 0.7.31 speaks it and what the firmware (2bb6b015) does.

It answers on the wall's clock, in the devices process. What a request asks of a motor goes to the physics (stepper.py)
in the `ORDERS` stream, and what a board says is the physics' newest samples.

A frame is COBS and a zero byte, with Modbus's CRC-16, high byte first. `stretch_body` opens a port with the older
transfer (`V0`) and changes to the newer once it knows the firmware's version, so a board has both. Each way takes a USB
transfer's time, and the board `WORK_NS` between them (assumed: a third of its 1 ms loop)."""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass

from rtb.hosts.links import Arrivals, Refused, Taken, taken, usb_ns
from rtb.hosts.realtime.tables import DEVICES, PLANT, Entry, Sample, Stream, Tables

MOTORS = ("arm", "lift", "left_wheel", "right_wheel")
MOTOR_PORTS = {m: f"/dev/hello-motor-{m.replace('_', '-')}" for m in MOTORS}
PIMU_PORT, WACC_PORT = "/dev/hello-pimu", "/dev/hello-wacc"
PORTS = (*MOTOR_PORTS.values(), PIMU_PORT, WACC_PORT)

FRAME, FRAME_DATA, REQUEST = 63, 58, 1025  # bytes: a frame on the wire, its data, and the longest request
WORK_NS, PATIENCE_NS, LOOK_NS = 300_000, 20_000_000, 250_000  # an answer waits `PATIENCE_NS` for a late physics
BOARD_ON_US = 3_600_000_000  # on for an hour at the episode's power-on: their clocks count from their own

ORDERS, ORDERS_BYTES = "orders", 1 << 16  # to the physics: a motor's index (or ALL), a kind, and what the board was sent
ALL = 255
COMMAND, GAINS, TRIGGER, LIMITS, NEXT_SEGMENT, NEW_SEGMENT, RESET_TRAJECTORY, SYNC, RUNSTOP_LINE = range(1, 10)

STATUS = struct.Struct("<BfdffIQfIfHf")  # a stepper board's: mode, effort, rad, rad/s, error, diag, µs, debug, contacts, ...
MOTOR_SAMPLE = STATUS.format + "QHB"  # and after it, for this side:
TAKEN, CYCLES, TRAJECTORY = -3, -2, -1  # ... the orders taken, the loop's count, and its trajectory's state
IDLE, WAITING, ACTIVE = 0, 1, 2  # a trajectory's states
BODY, BODY_SAMPLE = "body", "<16f3f"  # the base's IMU (`Pimu`), then volts, amps and °C
WRIST, WRIST_SAMPLE = "wrist", "<3f"  # the wrist's accelerometer, m/s²


def entries() -> tuple[Entry, ...]:
    return (Stream(ORDERS, ORDERS_BYTES, DEVICES), *(Sample(m, MOTOR_SAMPLE, PLANT) for m in MOTORS),
            Sample(BODY, BODY_SAMPLE, PLANT), Sample(WRIST, WRIST_SAMPLE, PLANT))


def _crc_table() -> tuple[int, ...]:
    table = []
    for c in range(256):
        for _ in range(8):
            c = c >> 1 ^ 0xA001 if c & 1 else c >> 1
        table.append(c)
    return tuple(table)


_CRC = _crc_table()


def crc(data: bytes) -> int:
    c = 0xFFFF
    for b in data:
        c = c >> 8 ^ _CRC[(c ^ b) & 0xFF]
    return c


def framed(data: bytes) -> bytes:
    body, out = data + crc(data).to_bytes(2, "big"), bytearray()
    for part in body.split(b"\0"):
        while len(part) >= 254:
            out += b"\xff" + part[:254]
            part = part[254:]
        out += bytes([len(part) + 1]) + part
    return bytes(out) + b"\0"


def unframed(frame: bytes) -> bytes:
    """A frame's data, from its bytes before the zero. `Refused` where the board would drop it unanswered."""
    out, at = bytearray(), 0
    while at < len(frame):
        n = frame[at]
        if at + n > len(frame):
            raise Refused("a frame cut short")
        out += frame[at + 1:at + n]
        at += n
        if n < 255 and at < len(frame):
            out.append(0)
    if len(out) < 3 or crc(bytes(out[:-2])) != int.from_bytes(out[-2:], "big"):
        raise Refused("a frame with a wrong CRC")
    return bytes(out[:-2])


V0, PUSHED, PULLED = "V0", "pushed", "pulled"  # how a request came, and so how its reply goes


@dataclass
class Later:
    """A reply that waits until the physics has taken `after` orders, as a stepper's does, or until `until_ns`."""

    after: int
    until_ns: int
    make: Callable[[int], bytes]


class Board:
    """A board behind its port (a `links.Device`). A request is what the buffer holds, so what was sent before completes
    a short one: `stretch_body`'s asynchronous push sends only the first 58 bytes, and a stepper's gains are 86."""

    def __init__(self):
        self.arrivals = Arrivals()
        self.bytes, self.told = b"", b""
        self.buffer, self.at = bytearray(REQUEST), 0  # a request's bytes, and where its next go
        self.free = self.look = 0  # when the port is done, and when a waiting reply is looked at
        self.later: Later | None = None
        self.how = V0

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self.free = max(self.free, t_ns) + usb_ns(len(data))
        *frames, self.bytes = (self.bytes + data).split(b"\0")
        self.bytes = self.bytes[-FRAME:]
        return [taken(self._frame, frame) for frame in frames]

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        if self.later is not None and t_ns >= max(self.free, self.look):
            if self.taken() >= self.later.after or t_ns >= self.later.until_ns:
                reply, self.later = self.later.make(t_ns), None
                self.free = max(self.free, t_ns)
                self._answer(reply)
            else:
                self.look = t_ns + LOOK_NS
        return self.arrivals.due(t_ns)

    def next_ns(self) -> int | None:
        due = self.arrivals.next_ns()
        if self.later is None:
            return due
        look = max(self.free, self.look)
        return look if due is None else min(due, look)

    def busy_ns(self) -> int:
        return self.free

    def rpc(self, t_ns: int, request: bytes) -> bytes | Later:
        raise NotImplementedError

    def taken(self) -> int:
        """How many of its orders the physics has taken."""
        raise NotImplementedError

    def _send(self, data: bytes) -> None:
        frame = framed(data)
        self.free += WORK_NS + usb_ns(len(frame))
        self.arrivals.put(self.free, frame)

    def _answer(self, reply: bytes) -> None:
        """V0 keeps the reply for the blocks asked for. The newer codes carry its first frame."""
        self.told = reply
        if self.how == V0:
            self._send(bytes([105]))
        elif self.how == PUSHED:
            self._send(bytes([205]) + reply)
        else:
            self._more()

    def _more(self) -> None:
        part, self.told = self.told[:FRAME_DATA], self.told[FRAME_DATA:]
        self._send(bytes([208 if self.told else 209]) + part)

    def _take(self, how: str) -> None:
        self.how, self.later = how, None
        reply = self.rpc(self.free, bytes(self.buffer))
        if isinstance(reply, Later):
            self.later = reply
        else:
            self._answer(reply)

    def _frame(self, frame: bytes) -> None:
        data = unframed(frame)
        code, data = data[0], data[1:]
        if code in (100, 201, 202, 206):  # a new request
            self.at = 0
        if self.at + len(data) > REQUEST:
            raise Refused("a request longer than the board's 1024 bytes")
        if code in (102, 104, 201, 202, 203, 204, 206):
            self.buffer[self.at:self.at + len(data)] = data
            self.at += len(data)
        if code in (202, 204):
            self._take(PUSHED)
        elif code == 206:
            self._take(PULLED)
        elif code == 104:
            self._take(V0)
        elif code in (201, 203):
            self._send(bytes([205]))
        elif code == 207:
            self._more()
        elif code == 100:
            self.told = b""
            self._send(bytes([101]))
        elif code == 102:
            self._send(bytes([103]))
        elif code == 106:
            part, self.told = self.told[:32], self.told[32:]
            self._send(bytes([107 if self.told else 108]) + part)
        else:
            raise Refused(f"no transfer {code}")


def _packed(fmt: str, request: bytes) -> bytes:
    """A request's payload, of the size the board copies."""
    return request[1:1 + struct.calcsize(fmt)]


class StepperBoard(Board):
    """Hello Robot's "Stepper.3", its firmware's protocol p5."""

    FIRMWARE = "Stepper.v0.7.6p5"
    KINDS = {"left_wheel": 1, "right_wheel": 2, "arm": 3, "lift": 4}
    # request: what it carries, the order it makes, and the answer's code
    ORDERS = {1: ("<B7fB", COMMAND, 2), 5: ("<20fBf", GAINS, 6), 9: ("<If", TRIGGER, 10), 19: ("<2f", LIMITS, 20),
              21: ("<7fB", NEXT_SEGMENT, 22), 23: ("<7fB", NEW_SEGMENT, 24), 25: ("<", RESET_TRAJECTORY, 26)}

    def __init__(self, motor: str, tables: Tables, orders: Orders):
        super().__init__()
        self.motor, self.orders = motor, orders
        self.sample = tables.sample(motor)
        self.sent = 0

    def rpc(self, t_ns: int, request: bytes) -> bytes | Later:
        code = request[0]
        if code == 3:
            return Later(self.sent, t_ns + PATIENCE_NS, self._status)
        if code == 17:
            return struct.pack("<B20s20sB", 18, b"Stepper.3", self.FIRMWARE.encode(), self.KINDS[self.motor])
        if code == 35:
            return bytes([36, self.KINDS[self.motor]])
        if code not in self.ORDERS:
            raise Refused(f"stepper request {code} isn't modelled")
        fmt, kind, answer = self.ORDERS[code]
        payload = _packed(fmt, request)
        if kind == NEW_SEGMENT:
            return Later(self.sent, t_ns + PATIENCE_NS, lambda t: self._start(payload))
        self._order(kind, payload)
        if kind == COMMAND:
            return struct.pack("<BH", answer, self.sample.read()[CYCLES])
        return bytes([answer, 1]) if kind == NEXT_SEGMENT else bytes([answer])

    def taken(self) -> int:
        return self.sample.read()[TAKEN]

    def _order(self, kind: int, payload: bytes) -> None:
        self.sent += 1
        self.orders.put(MOTORS.index(self.motor), kind, payload)

    def _status(self, t_ns: int) -> bytes:
        return bytes([4]) + STATUS.pack(*self.sample.read()[:TAKEN])

    def _start(self, payload: bytes) -> bytes:
        """A trajectory starts from rest, by a first segment numbered 2."""
        starts = self.sample.read()[TRAJECTORY] == IDLE and payload[-1] == 2
        if starts:
            self._order(NEW_SEGMENT, payload)
        return bytes([24, starts])


class Orders:

    def __init__(self, tables: Tables):
        self.stream = tables.stream(ORDERS)

    def put(self, motor: int, kind: int, payload: bytes = b"") -> None:
        if not self.stream.put(bytes([motor, kind]) + payload):
            raise RuntimeError("the physics takes no orders: their stream is full")


# the pimu's state bits
RUNSTOP, FAN, BUZZER, LOW_VOLTAGE, BOOT_SEEN = 16, 64, 128, 256, 4096
SYNC_NS = 5_000_000  # a sync pulse, and the pause after it
FAN_NS = 12_000_000_000  # the base's fan stops by itself


class Pimu(Board):
    """"Pimu.3" at protocol p6: the runstop, the motors' sync line, the battery and the base's IMU."""

    FIRMWARE = "Pimu.v0.8.3p6"
    CONFIG = "<9f5B22f"

    def __init__(self, tables: Tables, orders: Orders):
        super().__init__()
        self.orders, self.sample = orders, tables.sample(BODY)
        self.runstop = self.seen = self.buzzer = False
        self.stop_at_runstop, self.stop_at_low_voltage, self.low_voltage = True, False, 10.5
        self.syncs = self.sync_free = self.fan_until = 0

    def rpc(self, t_ns: int, request: bytes) -> bytes:
        code = request[0]
        if code == 1:
            c = struct.unpack(self.CONFIG, _packed(self.CONFIG, request))
            self.stop_at_runstop, self.stop_at_low_voltage, self.low_voltage = bool(c[10]), bool(c[12]), c[33]
            return bytes([2])
        if code == 3:
            return bytes([4]) + self._status(t_ns)
        if code == 5:
            self._trigger(t_ns, struct.unpack("<I", _packed("<I", request))[0])
            return struct.pack("<BI", 6, 0)
        if code == 7:
            self.seen = True
            return struct.pack("<B20s20s", 8, b"Pimu.3", self.FIRMWARE.encode())
        if code == 9:
            if t_ns >= self.sync_free:
                self.syncs, self.sync_free = (self.syncs + 1) & 0xFFFF, t_ns + SYNC_NS
                self.orders.put(ALL, SYNC)
            return struct.pack("<BH", 10, self.syncs)
        if code == 13:
            return struct.pack("<BH", 14, self.syncs)
        raise Refused(f"pimu request {code} isn't modelled")

    def press(self, stopped: bool) -> None:
        """The runstop's button: a tap stops the motors, and holding it for two seconds lets them go."""
        self.runstop = stopped
        self.orders.put(ALL, RUNSTOP_LINE, bytes([stopped and self.stop_at_runstop]))

    def tick(self) -> None:
        """What the board does unasked: a battery under its alert stops the motors."""
        if self.stop_at_low_voltage and not self.runstop and self.sample.read()[16] < self.low_voltage:
            self.press(True)

    def _trigger(self, t_ns: int, bits: int) -> None:
        if bits & 2:
            self.press(False)
        if bits & 256:
            self.press(True)
        if bits & 8:
            self.buzzer = True
        if bits & 16:
            self.buzzer = False
        if bits & 32:
            self.fan_until = t_ns + FAN_NS
        if bits & 64:
            self.fan_until = 0

    def _status(self, t_ns: int) -> bytes:
        *imu, volts, amps, celsius = self.sample.read()
        state = (RUNSTOP * (self.runstop and self.stop_at_runstop) | FAN * (t_ns < self.fan_until) | BUZZER * self.buzzer
                 | LOW_VOLTAGE * (volts < self.low_voltage) | BOOT_SEEN * self.seen)
        # as the ADC counts. The cliff sensors see the floor they were zeroed on, and there is no charger
        return struct.pack("<17f3f4fIQHffB", *imu, 0.0, volts * 1024 / 20, amps * 0.224 * 1024 / 3.3,
                           (celsius * 19.5 + 400) * 1024 / 3300, 0.0, 0.0, 0.0, 0.0, state, BOARD_ON_US + t_ns // 1000, 0,
                           0.0, 0.0, 0)


class Wacc(Board):
    """"Wacc.3" at protocol p3: the wrist's accelerometer. Nothing is wired to its pins, and it feels no taps."""

    FIRMWARE = "Wacc.v0.5.1p3"

    def __init__(self, tables: Tables):
        super().__init__()
        self.sample = tables.sample(WRIST)
        self.pins = (0, 0)

    def rpc(self, t_ns: int, request: bytes) -> bytes:
        code = request[0]
        if code == 1:
            _packed("<BffBBf", request)
            return bytes([2])
        if code == 3:
            return struct.pack("<B3fh4BIIQI", 4, *self.sample.read(), 0, 0, 0, *self.pins, 0, 0, BOARD_ON_US + t_ns // 1000, 0)
        if code == 5:
            self.pins = struct.unpack("<BBI", _packed("<BBI", request))[:2]
            return bytes([6])
        if code == 7:
            return struct.pack("<B20s20s", 8, b"Wacc.3", self.FIRMWARE.encode())
        raise Refused(f"wacc request {code} isn't modelled")
