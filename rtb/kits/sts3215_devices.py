"""A bus of STS3215 servos behind a robot's tty, in the devices process: LeKiwi's nine and the SO-101's six. The plant
writes each servo's Present values in its register file, and this process writes there what the program sets and answers
its reads, so a slow physics step makes a position old, never an answer late. Nothing here imports Linux's modules at
its top: a kit imports it on any host.
"""

from __future__ import annotations

from pathlib import Path

from ..hosts.links import Models
from ..hosts.realtime.tables import DEVICES, Layout, Registers, Sample, Tables
from .servobus import TtyBus
from .sts3215 import FILE_BYTES, SYNC_READ, Bus, Servo

BUS = "bus"  # the sample: the program's packets, and 1 once its loop has begun


def servo_file(servo_id: int) -> str:
    return f"servo{servo_id}"


def layout(ids) -> Layout:
    return Layout(*(Registers(servo_file(i), FILE_BYTES) for i in ids), Sample(BUS, "<QI", DEVICES))


class Devices(Models):

    tty_bus: TtyBus  # made before any packet

    def __init__(self, tables: Tables, ids: list[int], port: str, records: bool = False):
        self.servos = {i: Servo.over(i, tables.registers(servo_file(i))) for i in ids}
        self.bus = Bus(list(self.servos.values()), log=self._on_packet)
        self.sample = tables.sample(BUS)
        self.records = records  # keep every packet in `lines`: "host ns, h2s or s2h, hex"
        self.lines: list[str] = []
        self.packets = 0
        self.looping = False
        self.serial = {port: self._tty}

    def _tty(self, tty):
        self.tty_bus = TtyBus(self.bus, waits=True)
        return self.tty_bus.link(tty)

    def _on_packet(self, direction: str, packet: bytes) -> None:
        """The program's loop has begun at its first SYNC READ with every torque on."""
        if self.records:
            self.lines.append(f"{self.tty_bus.t_ns} {direction} {packet.hex()}")
        if direction != "h2s":
            return
        self.packets += 1
        if not self.looping and packet[4] == SYNC_READ and all(s.torque for s in self.servos.values()):
            self.looping = True
        self.sample.write(self.packets, int(self.looping))

    def asked(self, what: dict) -> dict:
        """`{"bus_log": path}` writes the bus's log there."""
        if "bus_log" not in what:
            raise ValueError(f"the servos' devices are asked for a bus_log, not {sorted(what)}")
        Path(what["bus_log"]).write_text("".join(f"{line}\n" for line in self.lines), encoding="ascii")
        return {"lines": len(self.lines)}


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(tables, **config)
