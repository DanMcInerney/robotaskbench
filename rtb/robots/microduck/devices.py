"""The Microduck's device side, in the devices process: the servos' bus and the chips that `robotd` and `tofd` talk to,
and the system bus `configd` asks, answered on the wall's clock from the tables.

The tables (`layout`):
- `servo<id>` and `imu_board`: register files both sides write, never the same item: `PHYSICS` names the physics'. It
  writes a servo's Present items in one group, so a SYNC READ sees one step's.
- `tof_ranging`: the start and period of the chip's frames (-1 and 0 when it doesn't range), which only this process
  sees `tofd` set. `tof_frame`: the ray-cast of the first step after each is due.
- `head_fifo`: when the chip's FIFO started, and its counts of resets and fusion restarts. `head_samples`: its samples.

The kit imports this on any host, so nothing here imports Linux's modules or MuJoCo at its top.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rtb.hosts.links import Models, Refused
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Sample, Stream, Tables
from rtb.kits.dynamixel import RW, Device, DynamixelBus, Item, R
from rtb.kits.lsm6dsv16x import FIFO_STATE, GYRO_UNIT, LSM6DSV16X, game_bytes, int16_bytes
from rtb.kits.servobus import TtyBus
from rtb.kits.vl53l8cx import FRAME, RANGING, SPI_PATH, VL53L8CX
from rtb.kits.xseries import XL330M288

from .os import SystemBus

BUS_PORT = "/dev/ttyS2"  # robotd.toml's [bus] port
BAUD = 1_000_000
HEAD_IMU_BUS, HEAD_IMU_ADDRESS = "/dev/i2c-3", 0x6A  # assumed: the first address `robotd` tries
EMPTY_I2C_BUSES = ("/dev/i2c-0", "/dev/i2c-1")  # present, nothing answering
BUS_DIR = "dbus"  # in the volume: the system bus's socket, `system_bus_socket`
TURN_NS = 10_000_000  # between turns of the system bus

IMU_ID = 200  # duck-control model.rs IMU_DXL_ID
BLOCK = 124  # the board's block's address; robotd reads its first 12 bytes
IMU_TABLE = (
    Item("MODEL_NUMBER", 0, 2, R, 0),  # assumed: nothing reads it
    Item("FIRMWARE_VERSION", 6, 1, R, 6),  # assumed: "fw 6", the one revision the maker names
    Item("ID", 7, 1, RW, IMU_ID),
    Item("BAUD_RATE", 8, 1, RW, 3),
    Item("RETURN_DELAY_TIME", 9, 1, RW, 0),
    Item("STATUS_RETURN_LEVEL", 68, 1, RW, 2),
    Item("HARDWARE_ERROR_STATUS", 70, 1, R, 0),
    Item("GYRO", BLOCK, 6, R, 0),
    Item("QUATERNION", BLOCK + 6, 6, R, 0),
)

IMU_BOARD, TOF_FRAME, TOF_RANGING = "imu_board", "tof_frame", "tof_ranging"  # the tables' entries but the servos'
HEAD_FIFO, HEAD_SAMPLES = "head_fifo", "head_samples"
HEAD_SAMPLES_BYTES = 8192  # 4 s of the head chip's records at 60 a second


class ImuBoard(Device):
    """The `imu_to_dxl` board at ID 200, as `robotd` reads it: its firmware is closed. The block at 124 is the gyro's x,
    y, z (int16, 17.5 mdps a unit) and the game quaternion's x, y, z (binary16, w >= 0), in the trunk's frame. A write
    to it, or a read of its last 8 bytes, is refused: nothing of the maker's does either."""

    TABLE = IMU_TABLE
    NOT_MODELLED = ((BLOCK + 12, BLOCK + 20, "the diagnostic block's last 8 bytes (raw accelerometer, a sample "
                     "counter, status flags)"),)
    PHYSICS = frozenset({"GYRO", "QUATERNION"})

    def __init__(self, mem=None):
        super().__init__(IMU_ID, mem=mem)

    @property
    def torque(self) -> bool:
        return False

    def write(self, addr: int, data: bytes) -> int:
        raise Refused(f"a write to the IMU board at {addr} ({data.hex()}): its firmware is closed")

    def sample(self, gyro: np.ndarray, quat: np.ndarray) -> None:
        """The trunk's rate (rad/s, its frame) and its game rotation (w, x, y, z)."""
        with self.group():
            self.mem[BLOCK:BLOCK + 6] = int16_bytes(gyro, GYRO_UNIT)
            self.mem[BLOCK + 6:BLOCK + 12] = game_bytes(quat)


class Servo(XL330M288):
    """A power-up leaves the physics' Present items as they are."""

    PHYSICS = frozenset({"PRESENT_PWM", "PRESENT_CURRENT", "PRESENT_VELOCITY", "PRESENT_POSITION", "PRESENT_INPUT_VOLTAGE",
                         "PRESENT_TEMPERATURE"})


def servo_file(servo_id: int) -> str:
    return f"servo{servo_id}"


def layout(servo_ids) -> Layout:
    return Layout(*(Registers(servo_file(i), Servo.SIZE) for i in servo_ids), Registers(IMU_BOARD, ImuBoard.SIZE),
                  Sample(TOF_FRAME, FRAME, PLANT), Sample(TOF_RANGING, RANGING, DEVICES),
                  Sample(HEAD_FIFO, FIFO_STATE, DEVICES), Stream(HEAD_SAMPLES, HEAD_SAMPLES_BYTES, PLANT))


class Devices(Models):

    def __init__(self, tables: Tables, layout: Layout, config: dict):
        ids = [int(e.name[len("servo"):]) for e in layout.entries if e.name.startswith("servo")]
        self.servos = [Servo.over(tables.registers(servo_file(i))) for i in ids]
        self.board = ImuBoard.over(tables.registers(IMU_BOARD))
        self.bus = DynamixelBus([self.board, *self.servos], BAUD)
        self.bus.log = lambda direction, packet: None  # no hex in the serving loop
        self.bus.powered = True  # from the start: this process is made at power-on
        self.tof = VL53L8CX(tables.sample(TOF_FRAME), tables.sample(TOF_RANGING))
        self.head = LSM6DSV16X(tables.sample(HEAD_FIFO), tables.stream(HEAD_SAMPLES))
        self.spi = {SPI_PATH: self.tof}
        self.i2c = {HEAD_IMU_BUS: {HEAD_IMU_ADDRESS: self.head}, **{p: {} for p in EMPTY_I2C_BUSES}}
        self.serial = {BUS_PORT: self._tty}
        self.exits: dict[str, int] = {}  # each ended unit's code
        self.system_bus = None
        if "system_bus" in config:
            self.system_bus = SystemBus(Path(config["system_bus"]), config["units"], self.exits)
        self.next_turn = 0

    def _tty(self, tty):
        return TtyBus(self.bus).link(tty)

    def exited(self, unit: str, code: int, t_ns: int) -> None:
        self.exits[unit] = code

    def tick(self, now_ns: int) -> int:
        """The head chip takes its samples even when nobody reads, so its FIFO overflows by its own rule. Returns when
        the next turn is due, on the host's clock."""
        if now_ns >= self.next_turn:
            if self.system_bus is not None:
                self.system_bus.turn()
            self.head.catch_up()
            self.next_turn = max(self.next_turn + TURN_NS, now_ns)
        return self.next_turn

    def asked(self, what: dict) -> dict:
        if what.keys() != {"report"}:
            raise ValueError(f"the Microduck's devices are asked for a report, not {sorted(what)}")
        bus = self.system_bus
        if bus is None:
            return {}
        return {"system_bus": {"connections": bus.connections, "dropped": bus.dropped,
                               "logind": bus.logind}}

    def close(self) -> None:
        if self.system_bus is not None:
            self.system_bus.close()


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    """`config` has `system_bus` and `units`, both or neither."""
    return Devices(tables, layout, config)
