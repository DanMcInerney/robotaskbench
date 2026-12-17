"""The Microduck's device side, in the devices process (rtb/hosts/realtime/devices.py):
what `robotd` and `tofd` talk to, answered on the wall's time from the tables (`layout`) which the kit's plant side
(rtb/robots/microduck/kit.py) keeps up to date. A slow physics step makes what a program reads old, as a real board's
sensors are, and never makes an answer late.

**What it holds.** The Dynamixel bus at `/dev/ttyS2` (`DynamixelBus` through `TtyBus` and `PtyLink`) over the tables' register
files: the 15 XL330-M288-Ts (`Servo`) and the IMU board at ID 200 (`ImuBoard`); the VL53L8CX behind `tofd`'s spidev and the
LSM6DSV16X behind `robotd`'s head-IMU i2c-dev (rtb/kits/vl53l8cx.py, rtb/kits/lsm6dsv16x.py), with `/dev/i2c-0` and `-1` there and
nothing answering; and the system bus `configd` asks about its units (`RealtimeBus`, from the units' exits the host saw). The
physics keeps what needs it: the servos' laws and their Present items (rtb/kits/xl330.py), the IMU board's samples, the ToF's
ray-casts and the head chip's samples.

**The tables** (`layout`):
- `servo<id>`, one `Registers` for each servo, and `imu_board`: written by both sides but never the same item (`Servo.PHYSICS` and
  `ImuBoard.PHYSICS` are the physics': the Present items, and the board's gyro and quaternion; every other is what the program
  wrote over the bus). The physics writes the six Present items in one group a step, so a SYNC READ sees one step's.
- `tof_frame`, the physics' newest ray-cast, and `tof_ranging`, the chip's word on when it ranges: the start and the period of
  the frames' grid, or -1 and 0. The chip delivers a frame to the first read after it is due and there (`SampledFrames`), and reads
  "not ready" until then; the physics casts each frame at the first step at or after its due time (`Caster`). The grid starts at a
  write of `tofd`'s that only this process sees, which is why the chip tells the physics: a second sample, devices to plant, that
  the design's table (§4) does not name.
- `head_fifo`, the chip's word on its FIFO: when it started, how many times it has been reset or started, how many times its fusion
  has restarted; and `head_samples`, a stream of the samples the physics took on that grid (`Sampler`, `FedLSM6DSV16X`). The
  stream holds 4 s of them, drained each 10 ms; the plant counts a record it had no room for.
Nothing else is shared, and no state either side reads is in a Python attribute but the bus's power (`DynamixelBus.powered`, on
here from the start: the process is made after the duck has been set down and has settled, and the physics knows it as
`Kit.powered`), the REBOOT's deaf time (`Device.back_ns`) and the power-ups (`XSeries.turn_resets`, which only the Burger's
physics reads). The supply's shutdown (`XSeries.supply`, written from the physics) writes Hardware Error Status and the torque,
single bytes either side may write last, and is never reached: the servos' Shutdown has the Input Voltage bit clear.

**The wall ticks** (`tick`, at each pass of the host's loop): every `TURN_NS`, a turn of the system bus (today's every second
physics step) and the head chip taking what is in its stream, so a FIFO nobody reads fills and overflows by the chip's own rule.
The bus's statuses go out at their stamps through the tty's link, and both chips answer when they are asked.

No module here imports anything of Linux at its top, nor MuJoCo, nor the kit: the kit imports it on any host.
"""

from __future__ import annotations

import itertools
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np

from rtb.hosts.links import Refused
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Sample, Stream, Tables
from rtb.kits.dynamixel import RW, Device, DynamixelBus, Item, R, TtyBus
from rtb.kits.lsm6dsv16x import FIFO_STATE, GYRO_UNIT, FedLSM6DSV16X, game_bytes, int16_bytes
from rtb.kits.vl53l8cx import FRAME, RANGING, SPI_PATH, VL53L8CX, SampledFrames
from rtb.kits.xseries import XL330M288

from . import os as mos

BUS_PORT = "/dev/ttyS2"  # robotd.toml's [bus] port
BAUD = 1_000_000
HEAD_IMU_BUS, HEAD_IMU_ADDRESS = "/dev/i2c-3", 0x6A
EMPTY_I2C_BUSES = ("/dev/i2c-0", "/dev/i2c-1")  # present, nothing answering
BUS_DIR = "dbus"  # in the volume: the system bus's socket, `system_bus_socket`
TURN_NS = 10_000_000  # between turns of the system bus (today's: every second physics step)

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
HEAD_SAMPLES_BYTES = 8192  # 4 s of the head chip's records at 60 a second (the module's text)


class ImuBoard(Device):
    """The `imu_to_dxl` board at ID 200: its registers as `robotd` reads them, its firmware closed. It
    answers PING (model 0, firmware 6, assumed), keeps what the bus consults (ID 200, Baud Rate 3, Return Delay 0, Status
    Return Level 2, Hardware Error Status 0), and holds the first 12 bytes of its 20-byte block at 124: gyro x, y, z (int16,
    17.5 mdps a unit) and the SFLP game quaternion's x, y, z (IEEE binary16, w >= 0 recovered by the reader), in the trunk's
    frame (the beta's mount is identity). The kit samples it at 100 Hz (`sample`), and the block latches between samples. A
    write to it, or a read of the block's last 8 bytes, is refused: nothing of the maker's does either. Its samples are the
    LSM6DSV16X's (rtb/kits/lsm6dsv16x.py), its counts and its binary16s too."""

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
        """One sample: the trunk's rate (rad/s, its frame) and its game rotation (w, x, y, z), latched, the two in one group."""
        with self.group():
            self.mem[BLOCK:BLOCK + 6] = int16_bytes(gyro, GYRO_UNIT)
            self.mem[BLOCK + 6:BLOCK + 12] = game_bytes(quat)


class Servo(XL330M288):
    """An XL330-M288-T over the tables' register file, on both sides of it. The physics writes its Present items
    (rtb/kits/xl330.py's `sense`), which a power-up on the bus's side leaves as the physics put them, as a sensor's are."""

    PHYSICS = frozenset({"PRESENT_PWM", "PRESENT_CURRENT", "PRESENT_VELOCITY", "PRESENT_POSITION", "PRESENT_INPUT_VOLTAGE",
                         "PRESENT_TEMPERATURE"})


def servo_file(servo_id: int) -> str:
    return f"servo{servo_id}"


def layout(servo_ids) -> Layout:
    return Layout(*(Registers(servo_file(i), Servo.SIZE) for i in servo_ids), Registers(IMU_BOARD, ImuBoard.SIZE),
                  Sample(TOF_FRAME, FRAME, PLANT), Sample(TOF_RANGING, RANGING, DEVICES),
                  Sample(HEAD_FIFO, FIFO_STATE, DEVICES), Stream(HEAD_SAMPLES, HEAD_SAMPLES_BYTES, PLANT))


class _UnitState:
    """A unit as systemd's `ActiveState` and `SubState` say it, from the host's word on its exit (`exits` gives the host's)."""

    def __init__(self, name: str, exits: Callable[[], dict]):
        self.name, self.exits = name, exits

    def state(self) -> tuple[str, str]:
        code = self.exits().get(self.name)
        if code is None:
            return "active", "running"
        return ("inactive", "dead") if code == 0 else ("failed", "failed")


class RealtimeBus(mos.SystemBus):
    """`microduck.os.SystemBus` on the volume: its socket there, any peer taken (the robot's container is one machine), and
    turned by the devices process's wall tick. What comes from the robot's container is hostile input: a call the stand-in can't
    parse or answer closes that peer, and the process goes on."""

    def __init__(self, path: Path, units: list[_UnitState]):
        self.group = SimpleNamespace(participants=[SimpleNamespace(name="robot", native=True, process_id=None)])
        self.units = {u.name: u for u in units}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(path))
        path.chmod(0o666)
        self.listener.listen(64)
        self.listener.setblocking(False)
        self.path = path
        self.peers: list = []
        self.connections = self.calls = self.dropped = 0
        self.serial = itertools.count(1)
        self.asked: list[str] = []

    def _accept(self) -> None:
        while True:
            try:
                sock, _ = self.listener.accept()
            except BlockingIOError:
                return
            sock.setblocking(False)
            self.connections += 1
            self.peers.append(mos._BusPeer(sock, 0, f":1.{self.connections + len(mos.OWNERS) - 1}"))

    def turn(self) -> None:
        for peer in list(self.peers):
            try:
                self._read(peer)
            except Exception:
                self.dropped += 1
                if peer in self.peers:
                    self._gone(peer)
        try:
            self._accept()
            self.feed(0)
        except Exception:
            self.dropped += 1

    def close(self) -> None:
        for peer in self.peers:
            peer.sock.close()
        self.listener.close()
        self.path.unlink(missing_ok=True)


class Devices:
    """The models the world answers for (rtb/hosts/realtime/world.py's `Models`): the Dynamixel bus on `robotd`'s tty, the ToF on
    `tofd`'s spidev and the head chip on the i2c-dev `robotd` reads, and nothing on any other node."""

    host: object  # the host's, for its units' exits (`attach`, at its making: before any tick, which turns the system bus)

    def __init__(self, tables: Tables, layout: Layout, config: dict):
        ids = [int(e.name[len("servo"):]) for e in layout.entries if e.name.startswith("servo")]
        self.servos = [Servo.over(tables.registers(servo_file(i))) for i in ids]
        self.board = ImuBoard.over(tables.registers(IMU_BOARD))
        self.bus = DynamixelBus([self.board, *self.servos], BAUD)
        self.bus.log = lambda direction, packet: None  # no hex in the serving loop
        self.bus.powered = True  # the physics' Present items stay as it put them (`Servo.PHYSICS`)
        self.tof = VL53L8CX(SampledFrames(tables.sample(TOF_FRAME)), on_ranging=tables.sample(TOF_RANGING).write)
        self.head = FedLSM6DSV16X(tables.sample(HEAD_FIFO), tables.stream(HEAD_SAMPLES))
        self.spi = {SPI_PATH: self.tof}
        self.i2c = {HEAD_IMU_BUS: {HEAD_IMU_ADDRESS: self.head}, **{p: {} for p in EMPTY_I2C_BUSES}}
        self.serial = {BUS_PORT: self._tty}
        self.system_bus = None
        if "system_bus" in config:
            self.system_bus = RealtimeBus(Path(config["system_bus"]), [_UnitState(n, self._exits) for n in config["units"]])
        self.next_turn = 0

    def _tty(self, tty):
        return TtyBus(self.bus).link(tty)

    def _exits(self) -> dict:
        return self.host.exits

    def attach(self, host) -> None:
        self.host = host

    def tick(self, now_ns: int) -> int:
        """At each of the host's passes: when a turn is due (the module's text), the system bus's and the head chip's; when the
        next is, on the host's clock."""
        if now_ns >= self.next_turn:
            if self.system_bus is not None:
                self.system_bus.turn()
            self.head.catch_up(now_ns)
            self.next_turn = max(self.next_turn + TURN_NS, now_ns)
        return self.next_turn

    def asked(self, what: dict) -> dict:
        """The kit's asks: `{"report": True}` gives the system bus's counts, the devices process's side of the kit's report."""
        if what.keys() != {"report"}:
            raise ValueError(f"the Microduck's devices are asked for a report, not {sorted(what)}")
        bus = self.system_bus
        if bus is None:
            return {}
        return {"system_bus": {"connections": bus.connections, "dropped": bus.dropped,
                               "logind": sum(" org.freedesktop.login1 " in a for a in bus.asked)}}

    def close(self) -> None:
        if self.system_bus is not None:
            self.system_bus.close()


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    """The devices process's models (devices.py), over its side of the tables. `config`, which the kit's `devices_config` gives:
    the system bus's socket (`system_bus`) and the units it answers for (`units`), both or neither."""
    return Devices(tables, layout, config)
