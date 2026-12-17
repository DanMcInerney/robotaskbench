"""The TurtleBot3 Burger's device side, in the devices process (rtb/hosts/realtime/devices.py): the OpenCR board and what hangs on it, answered on the wall's time from the tables (`layout`) which the
kit's plant side (rtb/robots/turtlebot3/kit.py) keeps up to date. A slow physics step makes what the board reads old, as
a real board's sensors are, and never makes its answer late.

**What it holds.** The board's firmware, ROBOTIS's OpenCR sketch as a Linux program (rtb/robots/turtlebot3/firmware.py's
`Board`, a child of this process), and with it the USB port (`AcmPort`, `OpenCR`) and the Dynamixel bus of the two XL430s
over the tables' two register files, the ICM-20648's errors and noise (the chip's offsets per seed, drawn by the kit, and a
generator of its own, the kit's spawned child rebuilt here), and the lidar's tty (lds03.py's `Port`). The physics keeps
what needs it: the wheels' Present items and torques (rtb/kits/xl430.py), the IMU's truth and the lidar head's ray-casts.

**The firmware ticks on the wall** (`tick`, which the host calls at each pass of its loop, before it serves the ttys): each
1 ms tick as its millisecond ends, with what reached the board's USB in it and the IMU's newest readings, at most
`TICKS_A_PASS` a pass, so a process the machine held up catches up between looks at the ttys and not before them: a request
is stamped when it is read, and a catch-up of hundreds of ticks first would stamp it late and hide that time from the gate.
No tick is skipped, since the firmware's clock is its ticks and its heartbeat stop depends on it. The firmware's clock leads
the host's by `FIRMWARE_LEAD_NS`: the board alone at rest for that long (9 s, assumed: B0's measured boot to the IMU's
calibration's end is 8.7 s, and a Raspberry Pi takes longer to boot than the OpenCR; turtlebot3_node pings the board at its
start and shuts down if the board does not answer) before the robot computer's power-on, run in `make`, as fast as it goes,
before the process meets the launcher, so before any program starts. Its inputs there are the rest's: the kit writes the IMU's
truth at rest and the pack before it starts the process.

**The tables** (`layout`): the wheels' register files (`wheel1`, `wheel2`), each written by both sides but never the same
item (`Wheel.PHYSICS` is the physics'; every other the firmware's, through the bus); the IMU's truth and the pack's voltage,
the plant's; the DXL power pin and each servo's power-ups, the process's, which the physics reads for its supply and its
encoders' turns; the newest readings the board took, for the run's record; and two streams for the lidar (lds03.py's `Port`).
Nothing else is shared, and no state either side reads is in a Python attribute (`XSeries.turn_resets`, `DynamixelBus.powered`
are the two that were, and are in `POWER`; a servo's unplugging is told to both sides by the fault).

**The faults** the kit makes here (`fault`): `late<ms>`, `drop2`, `unplug2`, `cut` and `unlink`
(rtb/robots/turtlebot3/kit.py's `FAULTS`). **A firmware that fails**, which is RTB's own failure
(rtb/hosts/firmware.py), raises out of `tick`, out of the host's loop, and ends the process with the traceback: the
client voids the run (`devices_failed`).

No module here imports anything of Linux at its top, nor MuJoCo nor the kit: the kit imports it on any host.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

import numpy as np

from rtb.hosts.firmware import Power
from rtb.hosts.links import DEVICE, PROGRAM, PtyLink, Taken, UsbCdcLink
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Sample, Stream, Tables, generator
from rtb.hosts.realtime.world import NEVER
from rtb.kits.dynamixel import HEADER, STATUS, SYNC_READ, WRITE
from rtb.kits.lds03 import Port
from rtb.kits.xseries import XL430W250
from rtb.moves import no_move

from . import realtime as tr
from .firmware import LINK_USB, LINK_USB_CONTROL, TICK_NS, WHEELS, Board, FirmwareFailure, Readings, burger

FIRMWARE_LEAD_NS = 9_000_000_000  # the firmware's clock at the robot computer's power-on (the module's text)
TICKS_A_PASS = 8  # the firmware's ticks at most between two looks at the ttys (the module's text)
VELOCITY_WRITE_BYTES = 36  # turtlebot3_node's WRITE of cmd_vel's six floats: the board answers it last, about 6 ms
# The ICM-20648's noise: white, at the datasheet's densities over the 500 Hz a 1 kHz reading spans, 0.015 dps/√Hz and
# 230 µg/√Hz (assumed, §3.6: typicals), which the chip's filter (chips/icm20648.c) narrows to its band
GYRO_NOISE = math.radians(0.015) * math.sqrt(500.0)  # rad/s a reading
ACCEL_NOISE = 230e-6 * 9.80665 * math.sqrt(500.0)  # m/s² a reading
# The gyro's zero-rate output walks from power-on (RTB's assumption, 0.01 dps a root second, about 0.08 dps in a minute: a
# stand-in for its drift as the board warms, for which no figure of the part's was read), which the calibrations at boot take
# out only as far as it had gone by then
GYRO_WALK = math.radians(0.01) * math.sqrt(TICK_NS / 1e9)  # rad/s, each axis's step a reading (a tick's)

IMU, PACK, POWER, READINGS = "imu", "pack", "power", "readings"  # the samples
SCAN, LIDAR_COMMANDS = "scan", "lidar_commands"  # the lidar's streams: the head's packets, the driver's commands
SCAN_BYTES = 1 << 16  # a ring's 17 packets are about 1.6 kB: this holds about 4 s of them, drained each millisecond
COMMAND_BYTES = 256


def wheel_file(servo_id: int) -> str:
    return f"wheel{servo_id}"


def layout() -> Layout:
    return Layout(*(Registers(wheel_file(i), XL430W250.SIZE) for i in WHEELS),
                  Sample(IMU, "<6d", PLANT),  # specific force (m/s²), then angular rate (rad/s): the truth, in the board's frame
                  Sample(PACK, "<d", PLANT),  # the pack's voltage
                  Sample(POWER, "<3I", DEVICES),  # the DXL power pin, then each servo's power-ups so far
                  Sample(READINGS, "<7dI", DEVICES),  # the newest tick's specific force, rate, pack voltage; ticks that read
                  Stream(SCAN, SCAN_BYTES, PLANT), Stream(LIDAR_COMMANDS, COMMAND_BYTES, DEVICES))


class Wheel(XL430W250):
    """A wheel's servo over the tables' register file, on both sides of it. The physics writes its Present items, which a
    power-up (the firmware's DXL power pin, on this side) leaves as the physics put them, as a sensor's are. What else the
    physics writes, in `XSeries.supply`, the Hardware Error Status and the torque off when the pack leaves 6-14 V, is one byte
    each that either side writes last: no run reaches it (the `sag` fault is 10.9 V)."""

    PHYSICS = frozenset({"PRESENT_LOAD", "PRESENT_VELOCITY", "PRESENT_POSITION", "PRESENT_INPUT_VOLTAGE", "PRESENT_TEMPERATURE"})


def wheels(tables: Tables) -> list[Wheel]:
    """The Burger's wheels as ROBOTIS's setup leaves them (rtb/robots/turtlebot3/firmware.py's `WHEELS`), made over the tables' files:
    the kit's, before the process starts."""
    return [Wheel(i, mem=tables.registers(wheel_file(i)), **eeprom) for i, eeprom in WHEELS.items()]


def late_ms(kind: str) -> int | None:
    """A `late<ms>` fault's hold, in ms; None for any other fault."""
    return int(kind[4:]) if kind.startswith("late") and kind[4:].isdigit() else None


def _velocity_write(data: bytes) -> bool:
    """Whether the node's OUT bytes are its WRITE of a velocity (`VELOCITY_WRITE_BYTES`)."""
    return (len(data) > 7 and data[:4] == HEADER and data[7] == WRITE
            and 7 + int.from_bytes(data[5:7], "little") == VELOCITY_WRITE_BYTES)


class AcmPhase(Enum):
    """`AcmPort`'s phases that carry nothing (its text)."""

    PROBED = auto()
    OPEN = auto()
    CLOSED = auto()


@dataclass(frozen=True)
class Exited:
    """turtlebot3_node has exited, at `gone_ns` on the host's clock, and the port's last close is owed (`AcmPort`)."""

    gone_ns: int


def _kind(state):
    """A state's key in a table: an Enum member itself, a dataclass state its type."""
    return state if isinstance(state, Enum) else type(state)


_ACM_NEXT: dict = {
    AcmPhase.PROBED: frozenset({AcmPhase.OPEN, AcmPhase.CLOSED}),
    AcmPhase.OPEN: frozenset({Exited}),
    Exited: frozenset({AcmPhase.CLOSED}),
    AcmPhase.CLOSED: frozenset(),
}


class AcmPort(UsbCdcLink):
    """/dev/ttyACM0 on the real-time host: the robot's pty, whose master the world holds (`links.UsbCdcLink` on the handed
    `Tty`). No call of the program's reaches the world but its bytes, so the port's open is taken from the first sign of
    it, its termios set to other than the pty's start or its first write, whichever the world sees first: cdc-acm raises
    DTR and RTS at an open with a baud (the firmware writes nothing to a port no host has opened: usb_cdc.c), then sends
    the line coding the program set. Its close is the node's exit (`exited`, the launcher's word), when its last fd closes
    and HUPCL drops both lines. Each request is stamped inside the tick that carries it, after its start, which
    `requests` holds to.

    Its `state`: probed, as cdc-acm leaves it at the device's probe, until the open; open; exited, the node gone and the
    close owed to the next tick; closed, once that close is made, or at an exit with no open before it. Nothing opens it
    again: no unit is started twice."""

    def __init__(self, tty):
        super().__init__(tty)
        self._start = self.tty.termios2()  # the pty as the world set it (`Tty`): cdc-acm's at the device's probe
        super().requests(0, 0)  # takes the start's line coding as sent
        self.state: AcmPhase | Exited = AcmPhase.PROBED

    def _to(self, new: AcmPhase | Exited) -> None:
        """The one move of `state` (the class's text), refused by name where `_ACM_NEXT` doesn't hold it."""
        if _kind(new) not in _ACM_NEXT[_kind(self.state)]:
            raise no_move("AcmPort", self.state, new)
        self.state = new

    def _open(self, t_ns: int) -> None:
        self.lines.opened(t_ns, self.baud())
        self._to(AcmPhase.OPEN)

    def exited(self, t_ns: int) -> None:
        """turtlebot3_node's exit, at `t_ns` on the host's clock: its close, at the next tick, if it had opened the port. The
        launcher's word may come again (a root login can reach it): the first is the exit, and a later one moves nothing."""
        if self.state is AcmPhase.OPEN:
            self._to(Exited(t_ns))
        elif self.state is AcmPhase.PROBED:
            self._to(AcmPhase.CLOSED)

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]:
        if end == PROGRAM and self.state is AcmPhase.PROBED:
            self._open(t_ns)
        return super().write(end, t_ns, data)

    def requests(self, t0_ns: int, t1_ns: int) -> list[tuple[int, bytes]]:
        state = self.state
        if state is not AcmPhase.OPEN:  # most ticks: open
            if state is AcmPhase.PROBED:
                if self.tty.termios2() != self._start:
                    self._open(t0_ns + 1)
            elif state is not AcmPhase.CLOSED:
                self.tty.released(max(state.gone_ns, t0_ns + 1))
                self._to(AcmPhase.CLOSED)
        return super().requests(t0_ns, t1_ns)


class Idle(Enum):
    """No `late<ms>` fault held (`OpenCR`)."""

    IDLE = auto()


@dataclass(frozen=True)
class Armed:
    """A `late<ms>` fault's hold of `ns` for the board's answer to the node's next velocity WRITE (`OpenCR`), until the
    WRITE comes."""

    ns: int


@dataclass(frozen=True)
class AwaitingStatus:
    """The WRITE has reached the board: its status, the next the board sends, is held `ns`."""

    ns: int


@dataclass(frozen=True)
class Stalling:
    """The status has left the board, due at `due_ns` on the host's clock: the process sleeps `ns` (`Devices.tick`)."""

    ns: int
    due_ns: int


IDLE = Idle.IDLE

_HOLD_NEXT: dict = {
    IDLE: frozenset({Armed}),
    Armed: frozenset({AwaitingStatus}),
    AwaitingStatus: frozenset({Stalling}),
    Stalling: frozenset({IDLE}),
}


@dataclass(frozen=True)
class Intact:
    """The USB link as no fault has left it: it carries everything both ways (`NEVER`, on the host's clock)."""

    out_ns: int = field(default=NEVER, init=False)
    in_ns: int = field(default=NEVER, init=False)


@dataclass(frozen=True)
class Cut:
    """From a `cut` fault: the node's bytes reach the board only before `out_ns`; the board's all reach the node."""

    out_ns: int
    in_ns: int = field(default=NEVER, init=False)


@dataclass(frozen=True)
class Unlinked:
    """From an `unlink` fault: the node's bytes reach the board only before `out_ns`, and the board's the node only before
    `in_ns`."""

    out_ns: int
    in_ns: int


Link = Intact | Cut | Unlinked
INTACT = Intact()
_LINK_NEXT: dict[type, frozenset[type]] = {
    Intact: frozenset({Cut, Unlinked}),
    Cut: frozenset({Unlinked}),
    Unlinked: frozenset(),
}


class OpenCR:
    """The board, stepped on the host's clock a tick at a time, its own leading it by `lead_ns` (the module's text). Each tick
    n is GO(TICK, n) with the readings and what reached its USB device in the tick (the node's OUT bytes, and cdc-acm's class
    requests from `AcmPort.requests`, a request first where both arrive at once: assumed), and DONE(TICK, n)'s IN transfer
    back on the link, stamped at the SOF that starts it, the tick's end. Faults: from a `cut` the node's bytes are lost
    (its heartbeat stops), and from an `unlink` the board's IN transfers too (the link carries nothing either way), both on
    the host's clock: the `link` goes from `Intact` to `Cut` at a `cut` and to `Unlinked` at an `unlink`, from either,
    and a fault never undoes one before it. Each of the three carries both times, `NEVER` where nothing is lost, so a
    tick compares each transfer's time with them and never asks which it is. A `late` fault's `hold` goes from idle (`IDLE`) to armed (`arm`), awaiting
    the WRITE's status, and stalling, and back to idle once the process has slept it (`slept`). Each moves only by its
    table (`_HOLD_NEXT`, `_LINK_NEXT`), and a fault the table refuses is refused by name. With `records`, `log` holds what crossed the link,
    on the host's clock: `at > hex` OUT, `at c hex` a request, `at < hex` IN."""

    usb: AcmPort  # the port the host hands, as it meets the launcher: before any tick (world.py's `Host`)

    def __init__(self, board: Board, lead_ns: int, records: bool):
        self.board, self.lead_ns, self.records = board, lead_ns, records
        self.done = None
        self.link = INTACT
        self.hold = IDLE
        self.log: list[str] = []
        self.ticks = 0  # since power-on
        self.most_at_once = 0  # ticks due at one look, at the most (before `most` held them to a pass's): the process fell behind

    def arm(self, ns: int) -> None:
        """A `late` fault: the board's answer to the node's next velocity WRITE held `ns`."""
        self._hold_to(Armed(ns))

    def slept(self) -> None:
        """The process has slept the stalling hold (`Devices.tick`): the hold is idle again."""
        self._hold_to(IDLE)

    def cut(self, t_ns: int) -> None:
        """A `cut` fault at `t_ns` on the host's clock: the node's bytes are lost from it."""
        self._link_to(Cut(t_ns))

    def unlink(self, t_ns: int) -> None:
        """An `unlink` fault at `t_ns` on the host's clock: the board's bytes are lost from it too, and the node's from a cut
        before it."""
        self._link_to(Unlinked(min(self.link.out_ns, t_ns), t_ns))

    def _hold_to(self, new: Idle | Armed | AwaitingStatus | Stalling) -> None:
        if _kind(new) not in _HOLD_NEXT[_kind(self.hold)]:
            raise no_move("OpenCR.hold", self.hold, new)
        self.hold = new

    def _link_to(self, new: Link) -> None:
        if type(new) not in _LINK_NEXT[type(self.link)]:
            raise no_move("OpenCR.link", self.link, new)
        self.link = new

    def next_ns(self) -> int:
        """When the next tick ends, on the host's clock."""
        return (self.board.fw.n + 1) * TICK_NS - self.lead_ns

    def run_to(self, h_ns: int, readings: Callable[[], Readings], most: int) -> None:
        """The ticks that end by `h_ns` on the host's clock, `most` at the most, each with `readings()` as it starts."""
        board, lead, usb = self.board, self.lead_ns, self.usb
        due = (h_ns + lead) // TICK_NS - board.fw.n
        self.most_at_once = max(self.most_at_once, due)
        for _ in range(min(due, most)):
            t0 = board.fw.n * TICK_NS - lead
            t1 = t0 + TICK_NS
            requests, out = usb.requests(t0, t1), usb.due(DEVICE, t1)
            if not requests and not out:  # most ticks: nothing reached the device
                segments = []
            else:  # each list is in arrival order already, so only both together need sorting
                segments = [(LINK_USB_CONTROL, at, data) for at, data in requests]
                segments += [(LINK_USB, at, data) for at, data in out]
                if self.link is not INTACT:
                    segments = [s for s in segments if s[1] < self.link.out_ns]
                hold = self.hold
                if hold is not IDLE and type(hold) is Armed and any(
                        link == LINK_USB and _velocity_write(data) for link, _, data in segments):
                    self._hold_to(AwaitingStatus(hold.ns))
                if requests and out:
                    segments.sort(key=lambda s: (s[1], s[0] != LINK_USB_CONTROL))
                if self.records:
                    for link, at, data in segments:
                        self.log.append(f"{at} {'c' if link == LINK_USB_CONTROL else '>'} {data.hex()}")
                segments = [(link, at + lead, data) for link, at, data in segments]
            self.done = board.tick(readings(), segments)
            for at, data in self.done.usb_in:
                at -= lead
                hold = self.hold
                if (hold is not IDLE and type(hold) is AwaitingStatus and len(data) > 7 and data[:4] == HEADER
                        and data[7] == STATUS):
                    self._hold_to(Stalling(hold.ns, at))
                if at < self.link.in_ns:
                    usb.write(DEVICE, at, data)
                    if self.records:
                        self.log.append(f"{at} < {data.hex()}")
        self.ticks += min(due, most)


class Devices:
    """The models the world answers for (rtb/hosts/realtime/world.py's `Models`): the OpenCR's USB port and the lidar's
    tty, and nothing on any other node."""

    def __init__(self, tables: Tables, config: dict):
        self.records = bool(config.get("records"))  # a bench's: the bus's, the USB link's and the firmware's tick log
        self.gyro_offset = np.array(config.get("gyro_offset", (0.0,) * 3))
        self.accel_offset = np.array(config.get("accel_offset", (0.0,) * 3))
        self.gyro_scale = np.array(config.get("gyro_scale", (1.0,) * 3))
        self.noise = generator(config.get("noise", {"bit_generator": "PCG64", "entropy": 0, "spawn_key": []}))
        self.gyro_walk = np.zeros(3)  # the zero-rate output's walk from power-on (`_readings`)
        self._imu, self._pack = tables.sample(IMU), tables.sample(PACK)
        self._pins, self._newest = tables.sample(POWER), tables.sample(READINGS)
        self._pinned: tuple | None = None  # what `_pins` holds
        self._count = 0  # ticks that read
        self.faults: list[str] = []  # the faults the process made of itself, "held@ns" on the host's clock
        self.power_log: list[tuple[int, int]] = []  # (the host's clock, ns; the DXL power pin), from the firmware's start
        self.bus_log: list[str] = []
        self.wheels = [Wheel.over(tables.registers(wheel_file(i))) for i in WHEELS]
        self.bus = burger(self.wheels)
        if self.records:
            self.bus.log = lambda direction, packet: self.bus_log.append(
                f"{self.board.fw.n * TICK_NS - FIRMWARE_LEAD_NS} {direction} {packet.hex()}")
        self.board = Board(bus=self.bus, log=self.records)
        self.opencr = OpenCR(self.board, FIRMWARE_LEAD_NS, self.records)
        self._port = Port(tables.stream(SCAN), tables.stream(LIDAR_COMMANDS))
        self.spi, self.i2c = {}, {}
        self.serial = {tr.OPENCR_PORT: self._acm, tr.LIDAR_PORT: self._lidar}
        wall = time.monotonic()
        for _ in range(FIRMWARE_LEAD_NS // TICK_NS):  # the firmware alone, at rest, before the robot computer's power-on
            self.opencr.done = self.board.tick(self._readings())
            self._power(self.opencr.done)
        self.boot = {"firmware_wall_s": round(time.monotonic() - wall, 3), "dxl_power": self.opencr.done.dxl_power}

    def _acm(self, tty) -> AcmPort:
        self.opencr.usb = AcmPort(tty)
        return self.opencr.usb

    def _lidar(self, tty) -> PtyLink:
        return PtyLink(self._port, tty)

    def exited(self, name: str, t_ns: int) -> None:
        """A unit's exit, at `t_ns` on the host's clock (world.py's `Models`): turtlebot3_node's closes the OpenCR's port."""
        if name == "turtlebot3_node":
            self.opencr.usb.exited(t_ns)

    def tick(self, now_ns: int) -> int:
        """At each of the host's passes: the firmware's ticks that have ended by `now_ns` on the wall, from the newest physics
        (the module's text); when the next ends."""
        opencr = self.opencr
        opencr.run_to(now_ns, self._readings, TICKS_A_PASS)
        if (hold := opencr.hold) is not IDLE and type(hold) is Stalling:
            # a `late` fault's: the process held before the answer goes out, as a stalled host holds it
            time.sleep(hold.ns / 1e9)
            opencr.slept()
            self.faults.append(f"held@{hold.due_ns}")
        self._power(opencr.done)
        return opencr.next_ns()

    def fault(self, kind: str, t_ns: int) -> None:
        """The kit's fault `kind`, as of `t_ns` on the host's clock, that is the board's, the bus's or the USB link's. A `late`
        fault while one is held, a cut of a link cut or unlinked already and an unlink of one unlinked are refused by the
        OpenCR (`RuntimeError`), which devices.py answers the client's ask with, the process serving on."""
        opencr, bus = self.opencr, self.bus
        if (late := late_ms(kind)) is not None:
            opencr.arm(late * 1_000_000)
        elif kind == "drop2":
            bus.drop.add((SYNC_READ, 2, bus.seen.get((SYNC_READ, 2), 0) + 1))
        elif kind == "unplug2":
            bus.devices = [d for d in bus.devices if d.id != 2]
        elif kind == "cut":
            opencr.cut(t_ns)
        elif kind == "unlink":
            opencr.unlink(t_ns)
        else:
            raise ValueError(f"the Burger's devices have no fault {kind!r}")

    def _readings(self) -> Readings:
        """A tick's: the newest physics' (the kit's `imu` and `pack`) with the chip's errors."""
        truth = self._imu.read()
        force, rate = np.array(truth[:3]), np.array(truth[3:])
        (pack_v,) = self._pack.read()
        z = self.noise.standard_normal(9)  # the accelerometer's three draws, the gyro's, then its zero-rate walk's
        self.gyro_walk += GYRO_WALK * z[6:]
        readings = Readings(specific_force=tuple((force + self.accel_offset + ACCEL_NOISE * z[:3]).tolist()),
                            angular_rate=tuple((rate * self.gyro_scale + self.gyro_offset + self.gyro_walk
                                                + GYRO_NOISE * z[3:6]).tolist()), pack_v=pack_v)
        self._count += 1
        self._newest.write(*readings.specific_force, *readings.angular_rate, pack_v, self._count)
        return readings

    def _power(self, done) -> None:
        """The DXL power pin's changes, (the tick's end on the host's clock, the pin), for the record; and the pin with each
        servo's power-ups, for the physics, when any changes."""
        if not self.power_log or self.power_log[-1][1] != done.dxl_power:
            self.power_log.append(((done.tick + 1) * TICK_NS - FIRMWARE_LEAD_NS, done.dxl_power))
        pins = (done.dxl_power, *(w.turn_resets for w in self.wheels))
        if pins != self._pinned:
            self._pins.write(*pins)
            self._pinned = pins

    def asked(self, what: dict) -> dict:
        """The kit's asks: `{"report": True}` is the board's side of the kit's report, `{"save": dir}` writes the records."""
        if what.keys() == {"report"}:
            return self._report()
        if what.keys() == {"save"}:
            return self._save(Path(what["save"]))
        raise ValueError(f"the Burger's devices are asked for a report or a save, not {sorted(what)}")

    def _report(self) -> dict:
        pid = self.board.fw.proc.pid
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()  # after the name: utime and stime, ticks
        return {"opencr": self.board.report(), "boot": self.boot, "dxl_power": self.power_log,
                "ticks": {"run": self.opencr.ticks, "most_at_once": self.opencr.most_at_once},
                "imu": {"gyro_walk_rad_s": [round(float(x), 6) for x in self.gyro_walk]}, "faults": self.faults,
                "firmware": {"pid": pid, "cpu_s": round((int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"), 3)}}

    def _save(self, out: Path) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        self.board.log.save(out / "fw.log.gz")
        (out / "bus.log").write_text("".join(ln + "\n" for ln in self.bus_log), encoding="utf-8")
        (out / "usb.log").write_text("".join(ln + "\n" for ln in self.opencr.log), encoding="utf-8")
        return {}

    def close(self) -> None:
        """When the process ends: the firmware stops, and is gone. One that ended with a status has stopped already
        (`Firmware.finish` said so), and `Firmware.stop` would refuse it."""
        try:
            if self.board.fw.power is not Power.ENDED:
                self.board.stop()
        except FirmwareFailure:
            pass  # hung or crashed: a run that failed already says so
        self.board.close()


CONFIG = ("records", "gyro_offset", "accel_offset", "gyro_scale", "noise")  # what `make`'s config may hold


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    """The devices process's models (devices.py), over its side of the tables. `config`, which the kit's `devices_config`
    gives (`CONFIG`): `records`; the IMU's `gyro_offset`, `accel_offset` and `gyro_scale`, each three numbers; and its
    `noise`, the generator the kit spawned for it, as `bit_generator` (a numpy class's name), `entropy` and `spawn_key`.
    Each has a default that errs in nothing, for a bench; a key it does not know is refused by name, since misspelt its
    default would say nothing (a `nosie` would give every seed the same noise)."""
    if unknown := sorted(set(config) - set(CONFIG)):
        raise ValueError(f"the TurtleBot3's devices take {', '.join(CONFIG)} in their config, not {', '.join(unknown)}")
    return Devices(tables, config)
