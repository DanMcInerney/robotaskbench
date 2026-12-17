"""A bus of STS3215 servos behind a robot's tty, as the devices process answers it: LeKiwi's nine (rtb/robots/lekiwi/devices.py) and the SO-101's six
(rtb/robots/so101/devices.py), which LeRobot's FeetechMotorsBus reads over the robot's /dev/ttyACM0
(rtb/kits/sts3215.py's `TtyBus`).

The servos' register files are the tables' (`layout`), which the kit's plant side keeps up to date: it writes each
servo's present position and speed, and this process writes whatever the program's writes set (torque, mode, goals,
the return delay) and answers its reads from the file, so a slow physics step makes a position old and never an answer
late. Nothing else is shared. One `Sample`, `BUS`, carries what the kit's `booted` and its report read of the bus: the
program's packets, and whether its loop has begun, its first SYNC READ with every torque on (`Devices.looping`). The
bus's log, with `records`, stays here, and is written when the kit asks for it (`asked`). Nothing here imports anything
of Linux at its top: a kit imports it on any host.
"""

from __future__ import annotations

from pathlib import Path

from ..hosts.realtime.tables import DEVICES, Layout, Registers, Sample, Tables
from .sts3215 import FILE_BYTES, SYNC_READ, Bus, Servo, TtyBus

BUS = "bus"  # the sample: the program's packets (u64), and 1 once its loop has begun (u32)


def servo_file(servo_id: int) -> str:
    return f"servo{servo_id}"


def layout(ids) -> Layout:
    """The tables' files for the servos `ids`, and the bus's sample."""
    return Layout(*(Registers(servo_file(i), FILE_BYTES) for i in ids), Sample(BUS, "<QI", DEVICES))


class Devices:
    """The models the world answers for (rtb/hosts/realtime/world.py's `Models`): the servos `ids` on the tty `port`,
    and nothing on any other node. `robot` names whose they are, in what it refuses."""

    tty_bus: TtyBus  # the tty's, made as the host meets the launcher: before any packet

    def __init__(self, tables: Tables, records: bool, ids, port: str, robot: str):
        self.servos = {i: Servo.over(i, tables.registers(servo_file(i))) for i in ids}
        self.bus = Bus(list(self.servos.values()), log=self._on_packet)
        self.sample = tables.sample(BUS)
        self.records = records  # a test's: every packet on the bus in `lines`, "host ns, h2s or s2h, hex", as served
        self.robot = robot
        self.lines: list[str] = []
        self.packets = 0
        self.looping = False
        self.spi, self.i2c = {}, {}
        self.serial = {port: self._tty}

    def _tty(self, tty):
        self.tty_bus = TtyBus(self.bus)
        return self.tty_bus.link(tty)

    def _on_packet(self, direction: str, packet: bytes) -> None:
        """Each packet on the bus (`Bus.log`): logged with `records`, the program's counted, and its loop's first read
        marked."""
        if self.records:
            self.lines.append(f"{self.tty_bus.t_ns} {direction} {packet.hex()}")
        if direction != "h2s":
            return
        self.packets += 1
        if not self.looping and packet[4] == SYNC_READ and all(s.torque for s in self.servos.values()):
            self.looping = True
        self.sample.write(self.packets, int(self.looping))

    def asked(self, what: dict) -> dict:
        """The kit's asks: `{"bus_log": path}` writes the bus's log there, a packet to a line."""
        if "bus_log" not in what:
            raise ValueError(f"{self.robot}'s devices are asked for a bus_log, not {sorted(what)}")
        Path(what["bus_log"]).write_text("".join(f"{line}\n" for line in self.lines), encoding="ascii")
        return {"lines": len(self.lines)}
