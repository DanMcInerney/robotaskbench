"""The Stretch 3's serial ports in the devices process: its six Arduino boards (ports.py), its two chains of servos and
its RPLidar A1. The delay of the real chains' USB adapters isn't added."""

from __future__ import annotations

from functools import partial

from rtb.hosts.links import Models, PtyLink
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Stream, Tables
from rtb.kits import rplidar_a1
from rtb.kits.dynamixel import DynamixelBus
from rtb.kits.servobus import TtyBus

from . import body, ports

CHAINS = {"head": "/dev/hello-dynamixel-head", "wrist": "/dev/hello-dynamixel-wrist"}
CHAIN_BAUD = 115_200
LIDAR_PORT, CAPSULES, LIDAR_ORDERS = "/dev/hello-lrf", "lidar_capsules", "lidar_orders"
BOARD_TICK_NS = 10_000_000  # the power board's own loop


def servo_file(name: str) -> str:
    return f"servo:{name}"


def layout() -> Layout:
    return Layout(*ports.entries(), Stream(CAPSULES, 1 << 16, PLANT), Stream(LIDAR_ORDERS, 1 << 10, DEVICES), *(Registers(servo_file(n), s.model.SIZE) for n, s in body.SERVOS.items()))


class Devices(Models):

    def __init__(self, tables: Tables):
        orders = ports.Orders(tables)
        self.pimu = ports.Pimu(tables, orders)
        boards = {ports.PIMU_PORT: self.pimu, ports.WACC_PORT: ports.Wacc(tables),
                  **{port: ports.StepperBoard(m, tables, orders) for m, port in ports.MOTOR_PORTS.items()}}
        self.serial = {port: partial(PtyLink, board) for port, board in boards.items()}
        for chain, port in CHAINS.items():
            servos = [s.model.over(tables.registers(servo_file(n))) for n, s in body.SERVOS.items() if s.chain == chain]
            self.serial[port] = TtyBus(DynamixelBus(servos, CHAIN_BAUD, on=True)).link
        self.serial[LIDAR_PORT] = partial(PtyLink, rplidar_a1.Port(tables.stream(CAPSULES), tables.stream(LIDAR_ORDERS)))
        self.next_ns = 0

    def tick(self, now_ns: int) -> int:
        if now_ns >= self.next_ns:
            self.pimu.tick()
            self.next_ns = max(self.next_ns + BOARD_TICK_NS, now_ns)
        return self.next_ns


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(tables)
