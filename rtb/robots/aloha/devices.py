"""ALOHA's four arms' buses in the devices process, nine servos on each. An arm's `bus_sample` says how many packets its
driver has sent, and whether its loop has begun: a follower's first SYNC READ with its torques on, a leader's first."""

from __future__ import annotations

from pathlib import Path

from rtb.hosts.links import Models
from rtb.hosts.realtime.tables import DEVICES, Layout, Registers, Sample, Tables
from rtb.kits.dynamixel import SYNC_READ, DynamixelBus
from rtb.kits.servobus import TtyBus

from . import arms
from .realtime import BUSES

BAUD = 1_000_000


def bus_sample(arm: str) -> str:
    return f"{arm}/bus"


def horns(arm: str) -> tuple[arms.Horn, ...]:
    return arms.FOLLOWER if arm.startswith("follower") else arms.LEADER


def layout() -> Layout:
    return Layout(*(Registers(arms.register_file(arm, h.id), h.model.SIZE) for arm in BUSES for h in horns(arm)),
                  *(Sample(bus_sample(arm), "<QI", DEVICES) for arm in BUSES))


class ArmBus:

    def __init__(self, tables: Tables, arm: str, records: bool):
        self.servos = [h.model.over(tables.registers(arms.register_file(arm, h.id))) for h in horns(arm)]
        self.sample = tables.sample(bus_sample(arm))
        self.waits_for_torque = arm.startswith("follower")
        self.records, self.lines = records, []  # a test's: "h2s or s2h, hex" for every packet
        self.packets, self.looping = 0, False
        self.bus = DynamixelBus(self.servos, BAUD, log=self._on_packet)
        self.bus.powered = True

    def tty(self, tty):
        return TtyBus(self.bus).link(tty)

    def _on_packet(self, direction: str, packet: bytes) -> None:
        if self.records:
            self.lines.append(f"{direction} {packet.hex()}")
        if direction != "h2s":
            return
        self.packets += 1
        if not self.looping and packet[7:8] == bytes([SYNC_READ]):  # a boot's first bytes may be no whole packet
            self.looping = not self.waits_for_torque or all(s.torque for s in self.servos)
        self.sample.write(self.packets, int(self.looping))


class Devices(Models):

    def __init__(self, tables: Tables, records: bool):
        self.arms = {arm: ArmBus(tables, arm, records) for arm in BUSES}
        self.serial = {port: self.arms[arm].tty for arm, port in BUSES.items()}

    def asked(self, what: dict) -> dict:
        """`{"bus_log": folder}` writes each bus's packets there, one to a line."""
        if "bus_log" not in what:
            raise ValueError(f"ALOHA's devices are asked for a bus_log, not {sorted(what)}")
        for arm, bus in self.arms.items():
            Path(what["bus_log"], f"{arm}.txt").write_text("".join(f"{line}\n" for line in bus.lines), encoding="ascii")
        return {arm: len(bus.lines) for arm, bus in self.arms.items()}


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(tables, bool(config.get("records")))
