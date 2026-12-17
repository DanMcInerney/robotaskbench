"""The TurtleBot3 Burger's OpenCR firmware as RTB runs it: ROBOTIS's OpenCR 1.5.2 sketch with Dynamixel2Arduino 0.6.2,
unmodified, as a native 32-bit Linux program in the loop, with RTB emulating only what lies below ST's HAL. The process, its exchange and its guard are every
such firmware's (rtb/hosts/firmware.py), the build rtb/robots/turtlebot3/build.py's, the servos rtb/kits/xseries.py's on
rtb/kits/dynamixel.py's bus. This module holds the OpenCR's exchange and what runs over it, and imports only the
standard library and those modules:

- **The exchange's mirror** (firmware/opencr/bsp/exchange.h): the header, GO, DONE and their segments as `Record`s;
  tests/test_turtlebot3_firmware.py checks them against the C header (tests/c_header.py).
- **`burger()`**: the Burger's wheels on their bus, as ROBOTIS's setup leaves them. The one copy: the board owns its
  bus (T2's bench and tests import it from here).
- **`Board`**: the firmware in the loop on its bus. Each tick it packs the world's readings and what reached the
  board's USB device in the tick (`rx`: OUT transfers and cdc-acm's class requests, each stamped at its last byte)
  into GO(TICK, n) and runs the firmware to DONE(TICK, n), whose USB IN transfer it returns; on the way, every WAIT (at
  the end of a write to the Dynamixel bus: its bytes, and τ, when the write began, which can be in the tick before) is
  fed to the bus at τ, and its statuses go back in the RESUME, stamped at their last bytes' arrival. The bus is
  powered as the board's DXL power pin stands at each DONE. The servos' physics is the kit's (rtb/kits/xl430.py,
  stepped by rtb/robots/turtlebot3/kit.py); alone here they keep their power-up readings, so their positions stay 0.
- **The tick log** (`fw.log`, a `TickLog` with one record a turn, numbered from 0): into the firmware `gk` GO's kind,
  `gt` its tick, `gb` the buttons, `gi` the readings (specific force, angular rate, pack voltage and the reserved
  word, as hex of their 32 bytes), `gu` a TICK's USB rx (`link/at_ns:hex` each, `,` between, `-` none), `gr` the
  RESUME's statuses (`at_ns:hex` each, `-` none); out of it `dk` DONE's kind, `dn` the firmware's clock, `s` the
  status, `l` the LEDs, `z` the buzzer's edges and level, `p` the DXL power, `w` a WAIT's bytes (`at_ns:hex`, `-`
  none), `u` a DONE(TICK)'s USB IN (`at_ns:hex`, `-` none). GO is logged whole as the firmware reads it, so
  `FirmwareReplay` runs the firmware again from the log with no bus and no link and stops at the first turn whose DONE
  is not the log's, bit for bit.

    python3 -m rtb.robots.turtlebot3.firmware run --seconds S [--log PATH] --program P
    python3 -m rtb.robots.turtlebot3.firmware replay --log PATH --program P

    python3 -m rtb.robots.turtlebot3.firmware alone --ticks N --program P

`run` prints a JSON summary (turns, WAITs, the bus's instructions by kind and their rate after boot, the wall time);
`replay` prints the turns replayed or raises at the first that differs; `alone` runs the program with no world.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rtb.hosts import machine
from rtb.hosts.firmware import Firmware, FirmwareFailure, Layout, Power, Record, TickLog
from rtb.hosts.links import wire_ns
from rtb.kits.dynamixel import DynamixelBus, decode
from rtb.kits.xseries import XL430W250

from .build import RELEASE, key, program, program_sha16

MAGIC = 0x434F4252  # "RBOC"
SEGMENTS_MAX, SEGMENT_BYTES, MESSAGE_MAX = 8, 2048, 120
LINK_DXL, LINK_USB, LINK_USB_CONTROL = 1, 2, 3
GO_TICK, GO_RESUME = 0, 1
DONE_TICK, DONE_WAIT = 0, 1
RUNNING = 0
EXIT_BASE, EXIT_STOPPED = 40, 0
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
# DONE's fields a turn reads, two runs of contiguous words, so that a turn decodes only them and not the whole record
# with its 2,048 bytes (PR T4b's repair, M3: the review's speed levers)
_DONE_HEAD = struct.Struct("<3IQ")  # kind, tick, status, now_ns
_DONE_PINS = struct.Struct("<4I")  # leds, buzzer_edges, buzzer_level, dxl_power
_DONE_HEAD_AT, _DONE_PINS_AT = DONE_AT + DONE.offset["kind"], DONE_AT + DONE.offset["leds"]
if ([DONE.offset[k] - DONE.offset["kind"] for k in ("kind", "tick", "status", "now_ns")] != [0, 4, 8, 12]
        or [DONE.offset[k] - DONE.offset["leds"] for k in ("leds", "buzzer_edges", "buzzer_level", "dxl_power")]
        != [0, 4, 8, 12]):
    raise ImportError("rtb_done's kind .. now_ns or leds .. dxl_power are not contiguous: _DONE_HEAD and _DONE_PINS "
                      "must follow exchange.h")


def _header(boots: int) -> bytes:
    return HEADER.struct.pack(MAGIC, EXCHANGE.size, GO.size, DONE.size, boots, 0, 0, 0)


LAYOUT = Layout(size=EXCHANGE.size, go=GO_AT, done=DONE_AT, status=DONE_AT + DONE.offset["status"], header=_header,
                exit_base=EXIT_BASE, exit_stopped=EXIT_STOPPED, turn_kind=DONE_AT + DONE.offset["kind"])


WHEELS = {1: {"BAUD_RATE": 3, "OPERATING_MODE": 1}, 2: {"BAUD_RATE": 3, "OPERATING_MODE": 1, "DRIVE_MODE": 1}}


def burger(wheels: list[XL430W250] | None = None) -> DynamixelBus:
    """The Burger's wheels as ROBOTIS's setup leaves them (§3.4, `WHEELS`): IDs 1 (left) and 2 (right) at 1 Mbps (Baud Rate 3;
    the factory value is 1, 57,600) in velocity mode (Operating Mode 1), ID 2 in reverse Drive Mode, the factory
    values otherwise; powered. The board's copy, the only one: or `wheels`, the same two made over the tables' register files
    (rtb/robots/turtlebot3/devices.py), which the physics keeps up to date from its side."""
    bus = DynamixelBus(wheels if wheels is not None else [XL430W250(i, **eeprom) for i, eeprom in WHEELS.items()],
                       baud=DXL_BAUD)
    bus.powered = True
    return bus


# ---------------------------------------------------------------- what crosses the line


@dataclass
class Readings:
    """GO(TICK, n)'s readings, sampled at tick n, in the board's frame (x forward, y left, z up)."""
    specific_force: tuple[float, float, float] = (0.0, 0.0, 9.80665)  # m/s^2 at the IMU site, 1 g up at rest
    angular_rate: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rad/s
    pack_v: float = 12.0  # the battery's terminal voltage (a charged 3S LiPo, assumed)
    buttons: int = 0  # BUTTON_* held down


@dataclass
class Done:
    """DONE(TICK, n): the board's outputs as the pins stand at tick boundary n + 1."""
    tick: int
    now_ns: int
    status: int
    message: str
    leds: int
    buzzer_edges: int
    buzzer_level: int
    dxl_power: int
    usb_in: list[tuple[int, bytes]]  # the IN transfer the SOF at tick boundary n + 1 started: (its start, bytes)


def _hex_segments(segments: list[tuple[int, bytes]]) -> str:
    return ",".join(f"{at}:{data.hex()}" for at, data in segments) or "-"


def _segments_of(text: str) -> list[tuple[int, bytes]]:
    if text == "-":
        return []
    return [(int(at), bytes.fromhex(h)) for at, _, h in (s.partition(":") for s in text.split(","))]


def _hex_rx(rx: list[tuple[int, int, bytes]]) -> str:
    return ",".join(f"{link}/{at}:{data.hex()}" for link, at, data in rx) or "-"


def _rx_of(text: str) -> list[tuple[int, int, bytes]]:
    if text == "-":
        return []
    out = []
    for s in text.split(","):
        link, _, rest = s.partition("/")
        at, _, h = rest.partition(":")
        out.append((int(link), int(at), bytes.fromhex(h)))
    return out


def end_line(output: str) -> dict[str, int]:
    """The firmware's end line (bsp/exchange.c's stop, attached or alone) as numbers; a clean stop always prints it"""
    m = END.search(output)
    if m is None:
        raise LookupError(f"the firmware stopped without its end line:\n{output[-2000:]}")
    return {k: int(v) for k, v in m.groupdict().items()}


# ---------------------------------------------------------------- the board


class Board:
    """The OpenCR's firmware in the loop on its Dynamixel bus (the module's text). `tick(readings)` is one world tick;
    `waits` lists every WAIT's (τ, bytes) since power-on when `keep_waits` is set. Without `log`, no tick log is kept
    (`log` stays empty, its `sha16` the empty text's): a run on the wall's clock that keeps no records spends no time on
    one. The program is started with no spin on the world's next turn (rtb_transport.c's `--spin-us`, which stays in the
    program, unused, as the firmware's bytes are the build's keys): each turn wakes it."""

    def __init__(self, program_path: Path | None = None, bus: DynamixelBus | None = None, keep_waits: bool = False,
                 log: bool = True):
        self.logs = log
        self.program = Path(program_path) if program_path is not None else program()
        self.bus = bus if bus is not None else burger()
        self.bus.powered = False  # until the firmware drives BDPIN_DXL_PWR_EN
        self.fw = Firmware(self.program, LAYOUT, [])
        self.log = TickLog()
        self.turns = 0  # turns logged
        self.t = 0  # world ticks served
        self.crossed = 0  # WAITs whose write began in an earlier tick
        self.end: dict | None = None  # the firmware's end line, once stopped
        self.keep_waits = keep_waits
        self.waits: list[tuple[int, bytes]] = []
        self._go: dict[str, str] = {}
        self.fw.start()

    def tick(self, readings: Readings, rx: list[tuple[int, int, bytes]] = ()) -> Done:
        """GO(TICK, n) from the readings and `rx`, [(link, arrival ns, bytes)] in arrival order (what reached the USB
        device in the tick, (n, n + 1] ms), every WAIT of the tick answered, DONE(TICK, n) back."""
        self._pack_tick(readings, list(rx))
        self.fw.tick(on_wait=self._resume)
        self._log(self._done_fields())
        _, tick, status, now_ns, leds, edges, level, power = self._done
        self.bus.powered = power == 1  # the servos' supply as the pin stands at the tick's end, for the physics
        self.t += 1
        at = DONE_AT + DONE.offset["message"]
        message = bytes(self.fw.region[at:at + MESSAGE_MAX]).split(b"\0", 1)[0].decode("utf-8", "replace")
        return Done(tick=tick, now_ns=now_ns, status=status, message=message, leds=leds, buzzer_edges=edges,
                    buzzer_level=level, dxl_power=power, usb_in=self._in)

    # ---- GO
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

    # ---- DONE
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
        """The DONE as the log holds it, decoded once a turn: its fields stay in `_done`, a WAIT's (τ, bytes) in
        `_w` and a TICK's USB IN in `_in`, for the turn's own use. None with no log kept."""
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
        """DONE(TICK)'s tx: the USB IN transfer the SOF started, if any; the OpenCR sends nothing else in a tick"""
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
        """A WAIT, at the write's last byte: its bytes to the bus at τ, when they began, which can be in the tick
        before this one (a write that crosses a tick boundary; the design's §1.4), and the statuses back as the
        RESUME. A WAIT before its write's last byte is the port's fault, and loud."""
        self._log(self._done_fields())
        _, tick, _, now_ns, _, _, _, power = self._done
        self.bus.powered = power == 1
        wait_ns, data = self._w
        if wait_ns + wire_ns(len(data), self.bus.baud) > now_ns:
            raise FirmwareFailure("crashed", f"a WAIT at {now_ns} ns for {len(data)} bytes begun at {wait_ns} ns: "
                                  "before their last byte")
        self.crossed += wait_ns < tick * TICK_NS
        if self.keep_waits:
            self.waits.append((wait_ns, data))
        self._pack_resume(self.bus.feed(wait_ns, data))

    # ---- the record
    def report(self) -> dict:
        """The run's record: which build and binary, the log's hash, the turns, and once stopped, the firmware's own
        end line (`end`: its WAITs, ITCM accesses and IMU reads, bsp/exchange.c)"""
        return {"release": RELEASE, "key": key(), "program": self.program.name,
                "program_sha16": program_sha16(self.program), "log_sha16": self.log.sha16, "ticks": self.t,
                "turns": self.turns, "boots": self.fw.boots, "crossed": self.crossed, "end": self.end,
                "exchange": {"ticks": self.fw.ticks, "waits": self.fw.waits, "blocked": self.fw.blocked,
                             "wall_s": round(self.fw.wall_ns / 1e9, 3)}}

    def stop(self) -> None:
        running = self.fw.power is not Power.OFF  # else it is stopped already, its end line read
        self.fw.stop()
        if running:
            self.end = end_line(self.fw.output())

    def close(self) -> None:
        self.fw.close()
        self.log.close()


class ReplayMismatch(AssertionError):
    """A replay parted from its log: a DONE the firmware wrote that is not the log's."""


class FirmwareReplay(Board):
    """The firmware again, fed the log's own GO records, turn by turn, with no bus: each DONE must be the log's, bit
    for bit (its kind, clock, status, pins and a WAIT's bytes). Platform-independent: the log holds the whole input."""

    def __init__(self, log_path: Path, **kw):
        self.records = TickLog.read(Path(log_path))
        super().__init__(bus=burger(), **kw)

    def _next(self) -> dict[str, str]:
        try:
            _, want = next(self.records)
        except StopIteration:
            raise EOFError("the run's fw.log has no more turns") from None
        return want

    def _check(self, got: dict[str, str]) -> None:
        diff = {k: (got.get(k), v) for k, v in self.want.items() if not k.startswith("g") and got.get(k) != v}
        if diff:
            raise ReplayMismatch(f"turn {self.turns - 1}: the firmware's DONE differs from the log's (got, logged): "
                                 f"{diff}")

    def replay_tick(self) -> None:
        self.want = self._next()
        if self.want["gk"] != str(GO_TICK) or self.want["gt"] != str(self.fw.n):
            raise ReplayMismatch(f"turn {self.turns}: the log's GO is kind {self.want['gk']} for tick "
                                 f"{self.want['gt']}; the firmware is at tick {self.fw.n}'s start")
        f = bytes.fromhex(self.want["gi"])
        r = _READINGS.unpack(f)
        self._pack_tick(Readings(r[0:3], r[3:6], r[6], int(self.want["gb"])), _rx_of(self.want.get("gu", "-")))
        self.fw.region[GO_AT + 16:GO_AT + 48] = f  # the readings' own bytes, the reserved word's too
        self.fw.tick(on_wait=self._resume)
        got = self._done_fields()
        self._log(got)
        self._check(got)
        self.t += 1

    def _resume(self) -> None:
        got = self._done_fields()
        self._log(got)
        self._check(got)
        self.want = self._next()
        if self.want["gk"] != str(GO_RESUME):
            raise ReplayMismatch(f"turn {self.turns}: the log's GO is kind {self.want['gk']}, the firmware waits")
        self._pack_resume(_segments_of(self.want["gr"]))


# ---------------------------------------------------------------- runs, for the tests and the bench


def instruction(data: bytes) -> str:
    """A WAIT's packet by kind: `SYNC READ 132/4`, `READ 64/1`, `PING`, ..."""
    dev_id, inst, params = decode(data)
    names = {0x01: "PING", 0x02: "READ", 0x03: "WRITE", 0x82: "SYNC READ", 0x83: "SYNC WRITE"}
    name = names.get(inst, f"0x{inst:02x}")
    if inst in (0x02, 0x82, 0x83) and len(params) >= 4:
        return f"{name} {int.from_bytes(params[0:2], 'little')}/{int.from_bytes(params[2:4], 'little')}"
    if inst == 0x03 and len(params) >= 2:
        return f"{name} {int.from_bytes(params[0:2], 'little')}/{len(params) - 2}"
    return name


def packets(waits: list[tuple[int, bytes]]) -> list[tuple[int, bytes]]:
    """The WAITs' bytes as the packets they carry, each at its first byte's τ: UARTClass's ring sends a packet that
    crosses its end as two writes back to back, as on the board"""
    out, pending, at = [], b"", 0
    for t, data in waits:
        if not pending:
            at = t
        pending += data
        while len(pending) >= 7 and len(pending) >= 7 + int.from_bytes(pending[5:7], "little"):
            n = 7 + int.from_bytes(pending[5:7], "little")
            out.append((at, pending[:n]))
            pending, at = pending[n:], t
    return out


def run(seconds: float, program_path: Path | None = None, log_path: Path | None = None,
        readings: Readings | None = None, after_s: float | None = None) -> dict:
    """The board alone for `seconds` of simulated time: its WAITs by instruction, those after `after_s` (default: the
    first loop() pass's write after boot) per second, and the wall time."""
    board = Board(program_path, keep_waits=True)
    r = readings or Readings()
    t0 = time.perf_counter()
    try:
        for _ in range(int(round(seconds * 1000))):
            board.tick(r)
        wall = time.perf_counter() - t0
        board.stop()
        if log_path is not None:
            board.log.save(Path(log_path))
        waits = board.waits
        kinds = [(t, instruction(d)) for t, d in packets(waits)]
        start = after_s * 1e9 if after_s is not None else next((t for t, k in kinds if k.startswith("SYNC READ")), 0)
        late = [k for t, k in kinds if t >= start]
        span_s = seconds - start / 1e9
        return {"platform": machine.host().describe(),
                "seconds": seconds, "ticks": board.t, "turns": board.turns, "waits": len(waits), "packets": len(kinds),
                "first": [k for _, k in kinds[:6]], "loop_from_s": round(start / 1e9, 6),
                "loop": dict(Counter(late)), "waits_per_s": round(len(late) / span_s, 1) if span_s > 0 else None,
                "wall_s": round(wall, 3), "us_per_tick": round(wall / board.t * 1e6, 2), "log_sha16": board.log.sha16,
                "report": board.report()}
    finally:
        board.close()


def replay(log_path: Path, program_path: Path | None = None) -> dict:
    board = FirmwareReplay(log_path, program_path=program_path)
    try:
        while True:
            try:
                board.replay_tick()
            except EOFError:
                break
        board.stop()
        return {"turns": board.turns, "ticks": board.t, "log_sha16": board.log.sha16}
    finally:
        board.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--seconds", type=float, required=True)
    a.add_argument("--log", type=Path)
    a.add_argument("--after", type=float)
    a.add_argument("--program", type=Path)
    b = sub.add_parser("replay")
    b.add_argument("--log", type=Path, required=True)
    b.add_argument("--program", type=Path)
    c = sub.add_parser("alone")
    c.add_argument("--ticks", type=int, required=True)
    c.add_argument("--program", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        out = run(args.seconds, args.program, args.log, after_s=args.after)
    elif args.cmd == "replay":
        out = replay(args.log, args.program)
    else:  # the program standalone (bsp/exchange.c): no world, every WAIT answered with nothing
        from rtb.hosts.x86 import command

        r = subprocess.run([*command(args.program or program()), "--ticks", str(args.ticks)], capture_output=True,
                           text=True, timeout=600)
        out = {"exit": r.returncode, "stdout": r.stdout, "stderr": r.stderr[-4000:],
               "end": end_line(r.stdout) if r.returncode == 0 else None}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
