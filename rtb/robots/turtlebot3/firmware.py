"""The TurtleBot3 Burger's OpenCR firmware in the loop: ROBOTIS's OpenCR 1.5.2 sketch with Dynamixel2Arduino 0.6.2.

It runs unmodified as a 32-bit Linux program over an emulation of what lies below ST's HAL (firmware/opencr/). Each
tick, GO(TICK, n) carries the readings and the USB bytes in, and DONE(TICK, n) the pins and the USB bytes out
(bsp/exchange.h). In between, each write to the servos' bus is a WAIT, begun at τ, and the RESUME has the statuses.

`fw.log` has a record a turn, from which it can be run again. A transfer is `at_ns:hex`, none is `-`:
- in: `gk` GO's kind, `gt` tick, `gb` buttons, `gi` readings, `gu` USB rx (`link/` first), `gr` the RESUME's statuses
- out: `dk` DONE's kind, `dn` clock, `s` status, `l` LEDs, `z` buzzer, `p` DXL power, `w` a WAIT's bytes, `u` USB IN
"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from rtb.hosts.firmware import Firmware, FirmwareFailure, Layout, Record, TickLog
from rtb.hosts.links import wire_ns
from rtb.kits.dynamixel import DynamixelBus
from rtb.kits.xseries import XL430W250

from .build import BUILD, RELEASE

MAGIC = 0x434F4252  # "RBOC"
SEGMENTS_MAX, SEGMENT_BYTES, MESSAGE_MAX = 8, 2048, 120
LINK_DXL, LINK_USB, LINK_USB_CONTROL = 1, 2, 3
GO_TICK, GO_RESUME = 0, 1
DONE_TICK, DONE_WAIT = 0, 1
RUNNING = 0
EXIT_STOPPED = 0
BUTTON_1, BUTTON_2 = 1, 2
LED_USER = (1, 2, 4, 8)
LED_STATUS = 16
DXL_BAUD = 1_000_000  # turtlebot3_motor_driver.h's DXL_PORT_BAUDRATE
TICK_NS = 1_000_000  # RTB_TICK_NS (firmware/common/rtb_clock.h)
END = re.compile(r"opencr-rtb stopped at tick (?P<tick>\d+): (?P<turns>\d+) turns, (?P<waits>\d+) waits, "
                 r"(?P<itcm>\d+) ITCM accesses, IMU (?P<imu_who_am_i>\d+) WHO_AM_I reads, (?P<imu_data>\d+) data reads "
                 r"\(the last in tick (?P<imu_last_data_tick>\d+)\)")

SEGMENT = Record("rtb_segment", [("link", "uint32_t", 1), ("length", "uint32_t", 1), ("at_ns", "uint64_t", 1)])
_NESTED = {"rtb_segment": SEGMENT}
HEADER = Record("rtb_header", [("magic", "uint32_t", 1), ("size_region", "uint32_t", 1), ("size_go", "uint32_t", 1),
                               ("size_done", "uint32_t", 1), ("boots", "uint32_t", 1), ("reserved", "uint32_t", 3)])
GO = Record("rtb_go", [("seq", "uint32_t", 1), ("kind", "uint32_t", 1), ("tick", "uint32_t", 1),
                       ("buttons", "uint32_t", 1), ("specific_force", "float", 3), ("angular_rate", "float", 3),
                       ("pack_v", "float", 1), ("reserved", "uint32_t", 1), ("rx_count", "uint32_t", 1),
                       ("rx_bytes", "uint32_t", 1), ("rx", "rtb_segment", SEGMENTS_MAX),
                       ("bytes", "uint8_t", SEGMENT_BYTES)], _NESTED)
DONE = Record("rtb_done", [("seq", "uint32_t", 1), ("kind", "uint32_t", 1), ("tick", "uint32_t", 1),
                           ("status", "uint32_t", 1), ("now_ns", "uint64_t", 1), ("message", "char", MESSAGE_MAX),
                           ("wait_link", "uint32_t", 1), ("reserved0", "uint32_t", 1), ("wait_ns", "uint64_t", 1),
                           ("leds", "uint32_t", 1), ("buzzer_edges", "uint32_t", 1), ("buzzer_level", "uint32_t", 1),
                           ("dxl_power", "uint32_t", 1), ("tx_count", "uint32_t", 1), ("tx_bytes", "uint32_t", 1),
                           ("tx", "rtb_segment", SEGMENTS_MAX), ("bytes", "uint8_t", SEGMENT_BYTES)], _NESTED)
EXCHANGE = Record("rtb_exchange", [("header", "rtb_header", 1), ("go", "rtb_go", 1), ("done", "rtb_done", 1)],
                  {"rtb_header": HEADER, "rtb_go": GO, "rtb_done": DONE})
GO_AT, DONE_AT = EXCHANGE.offset["go"], EXCHANGE.offset["done"]
_READINGS = struct.Struct("<3f3ffI")  # GO's specific_force .. reserved: 32 bytes at offset 16
# DONE's fields a turn reads, in two runs of words, so that a turn doesn't decode the record's 2,048 bytes
_DONE_HEAD = struct.Struct("<3IQ")  # kind, tick, status, now_ns
_DONE_PINS = struct.Struct("<4I")  # leds, buzzer_edges, buzzer_level, dxl_power
_DONE_HEAD_AT, _DONE_PINS_AT = DONE_AT + DONE.offset["kind"], DONE_AT + DONE.offset["leds"]
if ([DONE.offset[k] - DONE.offset["kind"] for k in ("kind", "tick", "status", "now_ns")] != [0, 4, 8, 12]
        or [DONE.offset[k] - DONE.offset["leds"] for k in ("leds", "buzzer_edges", "buzzer_level", "dxl_power")]
        != [0, 4, 8, 12]):
    raise ImportError("rtb_done's kind .. now_ns or leds .. dxl_power are not contiguous: _DONE_HEAD and _DONE_PINS "
                      "must follow exchange.h")


LAYOUT = Layout(size=EXCHANGE.size, go=GO_AT, done=DONE_AT, status=DONE_AT + DONE.offset["status"],
                turn_kind=DONE_AT + DONE.offset["kind"], exit_stopped=EXIT_STOPPED,
                header=HEADER.struct.pack(MAGIC, EXCHANGE.size, GO.size, DONE.size, 1, 0, 0, 0))  # its first power-on


WHEELS = {1: {"BAUD_RATE": 3, "OPERATING_MODE": 1}, 2: {"BAUD_RATE": 3, "OPERATING_MODE": 1, "DRIVE_MODE": 1}}


def burger(wheels: list[XL430W250] | None = None) -> DynamixelBus:
    """As ROBOTIS's setup leaves them, powered: 1 (left) and 2 (right, in reverse Drive Mode) at 1 Mbps in velocity
    mode. Or `wheels`, the same two over the tables."""
    bus = DynamixelBus(wheels if wheels is not None else [XL430W250(i, **eeprom) for i, eeprom in WHEELS.items()],
                       baud=DXL_BAUD)
    bus.powered = True
    return bus


@dataclass
class Readings:
    """In the board's frame (x forward, y left, z up)."""
    specific_force: tuple[float, float, float] = (0.0, 0.0, 9.80665)  # m/s^2 at the IMU site, 1 g up at rest
    angular_rate: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rad/s
    pack_v: float = 12.0  # the battery's terminal voltage (a charged 3S LiPo, assumed)
    buttons: int = 0  # BUTTON_* held down


@dataclass
class Done:
    """The pins as they stand at the tick's end."""
    tick: int
    now_ns: int
    status: int
    message: str
    leds: int
    buzzer_edges: int
    buzzer_level: int
    dxl_power: int
    usb_in: list[tuple[int, bytes]]  # the IN transfer started at the tick's end: (its start, bytes)


def _hex_segments(segments: list[tuple[int, bytes]]) -> str:
    return ",".join(f"{at}:{data.hex()}" for at, data in segments) or "-"


def _hex_rx(rx: list[tuple[int, int, bytes]]) -> str:
    return ",".join(f"{link}/{at}:{data.hex()}" for link, at, data in rx) or "-"


def end_line(output: str) -> dict[str, int]:
    """The firmware's last line (bsp/exchange.c), which a clean stop always prints."""
    m = END.search(output)
    if m is None:
        raise LookupError(f"the firmware stopped without its end line:\n{output[-2000:]}")
    return {k: int(v) for k, v in m.groupdict().items()}


class Board:
    """The firmware on its Dynamixel bus."""

    def __init__(self, program_path: Path | None = None, bus: DynamixelBus | None = None, log: bool = True):
        self.logs = log
        self.program = Path(program_path) if program_path is not None else BUILD.program()
        self.bus = bus if bus is not None else burger()
        self.bus.powered = False  # until the firmware drives BDPIN_DXL_PWR_EN
        self.fw = Firmware(self.program, LAYOUT)
        self.log = TickLog()
        self.turns = 0  # turns logged
        self.t = 0  # world ticks served
        self.crossed = 0  # WAITs whose write began in an earlier tick
        self.end: dict | None = None  # the firmware's end line, once stopped
        self._go: dict[str, str] = {}

    def tick(self, readings: Readings, rx: list[tuple[int, int, bytes]] = ()) -> Done:
        """`rx` is what reached the USB device in the tick, (link, arrival ns, bytes) in arrival order."""
        self._pack_tick(readings, list(rx))
        self.fw.tick(on_wait=self._resume)
        self._log(self._done_fields())
        _, tick, status, now_ns, leds, edges, level, power = self._done
        self.bus.powered = power == 1  # as the pin stands at the tick's end
        self.t += 1
        at = DONE_AT + DONE.offset["message"]
        message = bytes(self.fw.region[at:at + MESSAGE_MAX]).split(b"\0", 1)[0].decode("utf-8", "replace")
        return Done(tick=tick, now_ns=now_ns, status=status, message=message, leds=leds, buzzer_edges=edges,
                    buzzer_level=level, dxl_power=power, usb_in=self._in)

    def _pack_tick(self, r: Readings, rx: list[tuple[int, int, bytes]]) -> None:
        if len(r.specific_force) != 3 or len(r.angular_rate) != 3:
            raise ValueError("specific_force and angular_rate are 3-vectors")
        region = self.fw.region
        struct.pack_into("<3I", region, GO_AT + 4, GO_TICK, self.fw.n, r.buttons)
        _READINGS.pack_into(region, GO_AT + 16, *r.specific_force, *r.angular_rate, r.pack_v, 0)
        self._pack_rx(rx)
        if self.logs:
            self._go = {"gk": str(GO_TICK), "gt": str(self.fw.n), "gb": str(r.buttons),
                        "gi": bytes(region[GO_AT + 16:GO_AT + 48]).hex(), "gu": _hex_rx(rx), "gr": "-"}

    def _pack_rx(self, rx: list[tuple[int, int, bytes]]) -> None:
        if len(rx) > SEGMENTS_MAX or sum(len(b) for _, _, b in rx) > SEGMENT_BYTES:
            raise ValueError(f"a GO holds {SEGMENTS_MAX} segments and {SEGMENT_BYTES} bytes: {len(rx)} segments, "
                             f"{sum(len(b) for _, _, b in rx)} bytes")
        region = self.fw.region
        struct.pack_into("<2I", region, GO_AT + GO.offset["rx_count"], len(rx), sum(len(b) for _, _, b in rx))
        at = GO_AT + GO.offset["bytes"]
        for i, (link, t_ns, data) in enumerate(rx):
            SEGMENT.struct.pack_into(region, GO_AT + GO.offset["rx"] + i * SEGMENT.size, link, len(data), t_ns)
            region[at:at + len(data)] = data
            at += len(data)

    def _pack_resume(self, statuses: list[tuple[int, bytes]]) -> None:
        struct.pack_into("<I", self.fw.region, GO_AT + 4, GO_RESUME)  # tick, buttons and readings stay the tick's
        self._pack_rx([(LINK_DXL, t_ns, data) for t_ns, data in statuses])
        if self.logs:
            self._go = {**self._go, "gk": str(GO_RESUME), "gu": "-", "gr": _hex_segments(statuses)}

    def _wait(self) -> tuple[int, bytes]:
        region = self.fw.region
        link, = struct.unpack_from("<I", region, DONE_AT + DONE.offset["wait_link"])
        wait_ns, = struct.unpack_from("<Q", region, DONE_AT + DONE.offset["wait_ns"])
        count, total = struct.unpack_from("<2I", region, DONE_AT + DONE.offset["tx_count"])
        if link != LINK_DXL or count != 1:
            raise FirmwareFailure("crashed", f"a WAIT on link {link} with {count} segments: the OpenCR waits only on "
                                  "the Dynamixel bus, one write at a time")
        at = DONE_AT + DONE.offset["bytes"]
        return wait_ns, bytes(region[at:at + total])

    def _done_fields(self) -> dict[str, str] | None:
        """The DONE as the log holds it, decoded once a turn, into `_done`, `_w` (a WAIT) and `_in` (USB IN)."""
        region = self.fw.region
        kind, tick, status, now_ns = _DONE_HEAD.unpack_from(region, _DONE_HEAD_AT)
        leds, edges, level, power = _DONE_PINS.unpack_from(region, _DONE_PINS_AT)
        self._done = (kind, tick, status, now_ns, leds, edges, level, power)
        self._w = self._wait() if kind == DONE_WAIT else None
        self._in = self._usb_in() if kind == DONE_TICK else []
        if not self.logs:
            return None
        f = {"dk": str(kind), "dn": str(now_ns), "s": str(status), "l": str(leds), "z": f"{edges},{level}",
             "p": str(power)}
        f["w"] = _hex_segments([self._w]) if self._w is not None else "-"
        f["u"] = _hex_segments(self._in) if kind == DONE_TICK else "-"
        return f

    def _usb_in(self) -> list[tuple[int, bytes]]:
        region = self.fw.region
        count, _ = struct.unpack_from("<2I", region, DONE_AT + DONE.offset["tx_count"])
        out, at = [], DONE_AT + DONE.offset["bytes"]
        for i in range(count):
            link, length, t_ns = SEGMENT.struct.unpack_from(region, DONE_AT + DONE.offset["tx"] + i * SEGMENT.size)
            if link != LINK_USB:
                raise FirmwareFailure("crashed", f"a DONE(TICK) segment on link {link}: a tick sends only USB IN")
            out.append((t_ns, bytes(region[at:at + length])))
            at += length
        return out

    def _log(self, done: dict[str, str] | None) -> None:
        if done is not None:
            self.log.write(self.turns, {**self._go, **done})
        self.turns += 1

    def _resume(self) -> None:
        """At the write's last byte. τ can be in the tick before."""
        self._log(self._done_fields())
        _, tick, _, now_ns, _, _, _, power = self._done
        self.bus.powered = power == 1
        wait_ns, data = self._w
        if wait_ns + wire_ns(len(data), self.bus.baud) > now_ns:
            raise FirmwareFailure("crashed", f"a WAIT at {now_ns} ns for {len(data)} bytes begun at {wait_ns} ns: "
                                  "before their last byte")
        self.crossed += wait_ns < tick * TICK_NS
        self._pack_resume(self.bus.feed(wait_ns, data))

    def report(self) -> dict:
        """`end` is the firmware's own last line, once it has stopped."""
        return {"release": RELEASE, "key": BUILD.key(), "program": self.program.name,
                "program_sha16": hashlib.sha256(self.program.read_bytes()).hexdigest()[:16],
                "log_sha16": self.log.sha16, "ticks": self.t, "turns": self.turns, "crossed": self.crossed,
                "end": self.end,
                "exchange": {"ticks": self.fw.n, "waits": self.fw.waits, "blocked": self.fw.blocked,
                             "wall_s": round(self.fw.wall_ns / 1e9, 3)}}

    def stop(self) -> None:
        if self.end is None:  # else it is stopped already
            self.fw.stop()
            self.end = end_line(self.fw.output())

    def close(self) -> None:
        self.fw.close()
        self.log.close()
