"""The TurtleBot3 Burger's device side, in the devices process: the OpenCR's firmware (a child process), its USB port
and servos' bus, the IMU's errors, and the lidar's tty, over the physics in the tables (`layout`).

- The firmware runs every 1 ms tick as its millisecond ends and skips none: its clock and its heartbeat stop count them.
- The ttys are read at most `TICKS_A_PASS` ticks apart: a request is stamped as it is read, so more would hide lateness.
- The firmware runs alone for `FIRMWARE_LEAD_NS` first: turtlebot3_node pings the board at its start and gives up.
- A firmware that fails is RTB's own failure and voids the run (`devices_failed`).

The kit imports this on any host, so nothing here imports Linux's modules or MuJoCo at its top.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from rtb.hosts.links import DEVICE, PROGRAM, Models, PtyLink, Taken, UsbCdcLink
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Sample, Stream, Tables, generator
from rtb.kits.dynamixel import HEADER, STATUS, SYNC_READ, WRITE
from rtb.kits.lds03 import Port
from rtb.kits.xseries import XL430W250

from . import realtime as tr
from .firmware import LINK_USB, LINK_USB_CONTROL, TICK_NS, WHEELS, Board, FirmwareFailure, Readings, burger

# The firmware's clock at the robot computer's power-on (assumed). Its boot with the IMU's calibration takes 8.7 s
FIRMWARE_LEAD_NS = 9_000_000_000
TICKS_A_PASS = 8  # the firmware's ticks at most between two looks at the ttys
VELOCITY_WRITE_BYTES = 36  # turtlebot3_node's WRITE of cmd_vel's six floats: the board answers it last, about 6 ms
# The ICM-20648's white noise at the datasheet's typical densities (assumed), 0.015 dps/√Hz and 230 µg/√Hz, over a 1 kHz
# reading's 500 Hz. The chip's filter (chips/icm20648.c) narrows it
GYRO_NOISE = math.radians(0.015) * math.sqrt(500.0)  # rad/s a reading
ACCEL_NOISE = 230e-6 * 9.80665 * math.sqrt(500.0)  # m/s² a reading
# The gyro's zero-rate output walks from power-on, 0.01 dps a root second (assumed: no figure was found)
GYRO_WALK = math.radians(0.01) * math.sqrt(TICK_NS / 1e9)  # rad/s, each axis's step a reading (a tick's)

IMU, PACK, POWER, READINGS = "imu", "pack", "power", "readings"  # the samples
SCAN, LIDAR_COMMANDS = "scan", "lidar_commands"  # the lidar's streams: the head's packets, the driver's commands
SCAN_BYTES = 1 << 16  # about 4 s of packets: a ring's 17 are about 1.6 kB
COMMAND_BYTES = 256


def wheel_file(servo_id: int) -> str:
    return f"wheel{servo_id}"


def layout() -> Layout:
    return Layout(*(Registers(wheel_file(i), XL430W250.SIZE) for i in WHEELS),
                  Sample(IMU, "<6d", PLANT),  # the truth in the board's frame: specific force (m/s²), rate (rad/s)
                  Sample(PACK, "<d", PLANT),  # the pack's voltage
                  Sample(POWER, "<3I", DEVICES),  # the DXL power pin, then each servo's power-ups so far
                  Sample(READINGS, "<7dI", DEVICES),  # the newest tick's specific force, rate, pack voltage; ticks that read
                  Stream(SCAN, SCAN_BYTES, PLANT), Stream(LIDAR_COMMANDS, COMMAND_BYTES, DEVICES))


class Wheel(XL430W250):
    """Both sides write the register file, never the same item: `PHYSICS` is the physics', which a power-up leaves
    alone, and the rest the firmware's."""

    PHYSICS = frozenset({"PRESENT_LOAD", "PRESENT_VELOCITY", "PRESENT_POSITION", "PRESENT_INPUT_VOLTAGE", "PRESENT_TEMPERATURE"})


def wheels(tables: Tables) -> list[Wheel]:
    """As ROBOTIS's setup leaves them, made over the tables' files before the process starts."""
    return [Wheel(i, mem=tables.registers(wheel_file(i)), **eeprom) for i, eeprom in WHEELS.items()]


def late_ms(kind: str) -> int | None:
    """A `late<ms>` fault's hold, or None for any other fault."""
    return int(kind[4:]) if kind.startswith("late") and kind[4:].isdigit() else None


def _velocity_write(data: bytes) -> bool:
    return (len(data) > 7 and data[:4] == HEADER and data[7] == WRITE
            and 7 + int.from_bytes(data[5:7], "little") == VELOCITY_WRITE_BYTES)


class AcmPort(UsbCdcLink):
    """/dev/ttyACM0, whose master the world holds. The world sees only the program's bytes, so the open is taken from
    its first sign, a changed termios or a write. cdc-acm then raises DTR and RTS, without which the firmware writes
    nothing (usb_cdc.c). The close is the node's exit. Nothing opens the port again."""

    def __init__(self, tty):
        super().__init__(tty)
        self._start = self.tty.termios2()  # as cdc-acm leaves it at the device's probe
        super().requests(0, 0)  # takes the start's line coding as sent
        self.open = False
        self.gone_ns: int | None = None  # when turtlebot3_node exited, on the host's clock

    def _opened(self, t_ns: int) -> None:
        self.lines.opened(t_ns, self.baud())
        self.open = True

    def exited(self, t_ns: int) -> None:
        """The launcher may say it again: only the first counts. The next tick closes the port."""
        if self.gone_ns is None:
            self.gone_ns = t_ns

    def write(self, end: str, t_ns: int, data: bytes) -> list[Taken]:
        if end == PROGRAM and not self.open and self.gone_ns is None:
            self._opened(t_ns)
        return super().write(end, t_ns, data)

    def requests(self, t0_ns: int, t1_ns: int) -> list[tuple[int, bytes]]:
        if self.open:
            if self.gone_ns is not None:
                self.tty.released(max(self.gone_ns, t0_ns + 1))
                self.open = False
        elif self.gone_ns is None and self.tty.termios2() != self._start:
            self._opened(t0_ns + 1)
        return super().requests(t0_ns, t1_ns)


class OpenCR:
    """The board and its USB link on the host's clock, which the firmware's leads by `lead_ns`. A class request goes
    before bytes that arrive with it (assumed). With `records`, `log` has a line for each: `at > hex` for bytes out,
    `at c hex` for a request, `at < hex` for bytes in."""

    usb: AcmPort  # set as the process meets the launcher, before any tick

    def __init__(self, board: Board, lead_ns: int, records: bool):
        self.board, self.lead_ns, self.records = board, lead_ns, records
        self.done = None
        # the `late<ms>` fault: how long (ns) to hold the answer to the node's next velocity WRITE, then the next status,
        # which is that answer, then what is held now, with when it was due
        self.late_ns = self.late_status_ns = 0
        self.held: tuple[int, int] | None = None
        self.log: list[str] = []
        self.ticks = 0  # since power-on
        self.most_at_once = 0  # the most ticks due at one look: how far the process fell behind

    def next_ns(self) -> int:
        return (self.board.fw.n + 1) * TICK_NS - self.lead_ns

    def run_to(self, h_ns: int, readings: Callable[[], Readings], most: int) -> None:
        board, lead, usb = self.board, self.lead_ns, self.usb
        due = (h_ns + lead) // TICK_NS - board.fw.n
        self.most_at_once = max(self.most_at_once, due)
        for _ in range(min(due, most)):
            t0 = board.fw.n * TICK_NS - lead
            t1 = t0 + TICK_NS
            requests, out = usb.requests(t0, t1), usb.due(DEVICE, t1)
            if not requests and not out:
                segments = []
            else:  # each list is in arrival order, so only both together need sorting
                segments = [(LINK_USB_CONTROL, at, data) for at, data in requests]
                segments += [(LINK_USB, at, data) for at, data in out]
                if self.late_ns and any(link == LINK_USB and _velocity_write(data) for link, _, data in segments):
                    self.late_ns, self.late_status_ns = 0, self.late_ns
                if requests and out:
                    segments.sort(key=lambda s: (s[1], s[0] != LINK_USB_CONTROL))
                if self.records:
                    for link, at, data in segments:
                        self.log.append(f"{at} {'c' if link == LINK_USB_CONTROL else '>'} {data.hex()}")
                segments = [(link, at + lead, data) for link, at, data in segments]
            self.done = board.tick(readings(), segments)
            for at, data in self.done.usb_in:
                at -= lead
                if self.late_status_ns and len(data) > 7 and data[:4] == HEADER and data[7] == STATUS:
                    self.late_status_ns, self.held = 0, (self.late_status_ns, at)
                usb.write(DEVICE, at, data)
                if self.records:
                    self.log.append(f"{at} < {data.hex()}")
        self.ticks += min(due, most)


class Devices(Models):

    def __init__(self, tables: Tables, *, gyro_offset: list[float], accel_offset: list[float], gyro_scale: list[float],
                 noise: dict, records: bool = False):
        self.records = records
        self.gyro_offset, self.accel_offset, self.gyro_scale = map(np.array, (gyro_offset, accel_offset, gyro_scale))
        self.noise = generator(noise)
        self.gyro_walk = np.zeros(3)  # the zero-rate output's walk from power-on
        self._imu, self._pack = tables.sample(IMU), tables.sample(PACK)
        self._pins, self._newest = tables.sample(POWER), tables.sample(READINGS)
        self._pinned: tuple | None = None  # what `_pins` holds
        self._count = 0  # ticks that read
        self.faults: list[str] = []  # the `late` holds slept, "held@ns" on the host's clock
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
        self.serial = {tr.OPENCR_PORT: self._acm, tr.LIDAR_PORT: self._lidar}
        wall = time.monotonic()
        for _ in range(FIRMWARE_LEAD_NS // TICK_NS):  # the firmware alone, at rest, as fast as it goes
            self.opencr.done = self.board.tick(self._readings())
            self._power(self.opencr.done)
        self.boot = {"firmware_wall_s": round(time.monotonic() - wall, 3), "dxl_power": self.opencr.done.dxl_power}

    def _acm(self, tty) -> AcmPort:
        self.opencr.usb = AcmPort(tty)
        return self.opencr.usb

    def _lidar(self, tty) -> PtyLink:
        return PtyLink(self._port, tty)

    def exited(self, unit: str, code: int, t_ns: int) -> None:
        if unit == "turtlebot3_node":
            self.opencr.usb.exited(t_ns)

    def tick(self, now_ns: int) -> int:
        """The ticks that have ended by `now_ns`. Returns when the next ends."""
        opencr = self.opencr
        opencr.run_to(now_ns, self._readings, TICKS_A_PASS)
        if opencr.held is not None:
            held_ns, due_ns = opencr.held
            time.sleep(held_ns / 1e9)  # the process holds the answer, as a stalled host would
            opencr.held = None
            self.faults.append(f"held@{due_ns}")
        self._power(opencr.done)
        return opencr.next_ns()

    def _fault(self, kind: str, t_ns: int) -> dict:
        opencr, bus = self.opencr, self.bus
        if (late := late_ms(kind)) is not None:
            opencr.late_ns = late * 1_000_000
        elif kind == "drop2":
            bus.drop.add((SYNC_READ, 2, bus.seen.get((SYNC_READ, 2), 0) + 1))
        else:
            raise ValueError(f"the Burger's devices have no fault {kind!r}")
        return {}

    def _readings(self) -> Readings:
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
        """The DXL power pin and each servo's power-ups, for the record and the physics."""
        if not self.power_log or self.power_log[-1][1] != done.dxl_power:
            self.power_log.append(((done.tick + 1) * TICK_NS - FIRMWARE_LEAD_NS, done.dxl_power))
        pins = (done.dxl_power, *(w.turn_resets for w in self.wheels))
        if pins != self._pinned:
            self._pins.write(*pins)
            self._pinned = pins

    def asked(self, what: dict) -> dict:
        """`{"report": True}`: the board's side of the kit's report. `{"save": dir}`: writes the records. `{"fault": kind,
        "t_ns": t}`: makes a fault as of `t`."""
        if what.keys() == {"report"}:
            return self._report()
        if what.keys() == {"save"}:
            return self._save(Path(what["save"]))
        if what.keys() == {"fault", "t_ns"}:
            return self._fault(what["fault"], what["t_ns"])
        raise ValueError(f"the Burger's devices are asked for a report, a save or a fault, not {sorted(what)}")

    def _report(self) -> dict:
        pid = self.board.fw.proc.pid
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()  # from the state on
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
        try:
            if not self.board.fw.status:  # else it ended itself
                self.board.stop()
        except FirmwareFailure:
            pass  # hung or crashed: the run has failed already and says so
        self.board.close()


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(tables, **config)
