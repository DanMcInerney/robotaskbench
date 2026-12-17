"""The reBot B601-DM's device side, in the devices process (rtb/hosts/realtime/devices.py): Damiao's USB-CAN bridge and the arm's seven motors behind the arm PC's /dev/ttyACM0 (rtb/kits/damiao.py's
`Bridge`), answered from the tables, which the kit's plant side (rtb/robots/b601/kit.py) keeps up to date.

Each motor's register file (`motor_file`) holds its command, which this process writes as the program's frames set it,
and its angle, speed and torque, which the plant writes each step; so a slow physics step makes a reading old and never
an answer late. One `Sample`, `BUS`, carries what the kit's `booted` and its report read of the bus: the program's
frames, which motors are enabled, which are on a command of their mode since they were enabled or took it (`held`:
damiao.py's `Following`), and how many frames held numbers no motor can act on (its `bad_commands`). The bus's log, with
`records`, stays here, and is written when the kit asks for it (`asked`). No module here imports
anything of Linux at its top: the kit imports it on any host.
"""

from __future__ import annotations

from pathlib import Path

from rtb.hosts.realtime.tables import DEVICES, Layout, Registers, Sample, Tables
from rtb.kits import damiao as dm

from .body import GRIPPER, JOINTS, MOTORS

BUS_PORT = "/dev/ttyACM0"  # LeRobot's config default, where the bridge enumerates as a CDC ACM device
NAMES = (*JOINTS, GRIPPER)
IDS = {name: i + 1 for i, name in enumerate(NAMES)}  # LeRobot's DM profile: send ids 1-7 in joint order
FEEDBACK_ID = 0x10  # ... and each answers on its id + 0x10
# the sample: the program's frames (u64), the enabled motors and the held ones (u32 masks, bit = id - 1), and the
# frames no motor could act on (u32)
BUS = "bus"
ALL = (1 << len(NAMES)) - 1


def motor_file(name: str) -> str:
    return f"motor_{name}"


def layout() -> Layout:
    return Layout(*(Registers(motor_file(n), dm.FILE_BYTES) for n in NAMES), Sample(BUS, "<QIII", DEVICES))


class Devices:
    """The models the world answers for (rtb/hosts/realtime/world.py's `Models`): the bridge on the PC's tty, and nothing
    on any other node."""

    def __init__(self, tables: Tables, records: bool):
        self.motors = {n: dm.Motor(IDS[n], IDS[n] + FEEDBACK_ID, MOTORS[n], mem=tables.registers(motor_file(n)))
                       for n in NAMES}
        self.bridge = dm.Bridge(list(self.motors.values()), log=self._on_frame)
        self.sample = tables.sample(BUS)
        self.records = records  # a test's: every frame on the bus in `lines`, "bus ns, h2m or m2h, id, hex"
        self.lines: list[str] = []
        self.spi, self.i2c = {}, {}
        self.serial = {BUS_PORT: self.bridge.link}

    def _on_frame(self, direction: str, t_ns: int, can_id: int, data: bytes) -> None:
        """Each frame on the bus (`Bridge.log`): logged with `records`, and the sample brought up to date after each of
        the motors' answers, which is when a motor's state has changed."""
        if self.records:
            self.lines.append(f"{t_ns} {direction} {can_id:#x} {data.hex()}")
        if direction != "m2h":
            return
        enabled = sum(1 << (IDS[n] - 1) for n, m in self.motors.items() if m.state.enabled)
        held = sum(1 << (IDS[n] - 1) for n, m in self.motors.items() if isinstance(m.state.phase, dm.Following))
        bad = sum(m.bad_commands for m in self.motors.values())
        self.sample.write(self.bridge.frames, enabled, held, bad)

    def asked(self, what: dict) -> dict:
        """The kit's asks: `{"bus_log": path}` writes the bus's log there, a frame to a line."""
        if "bus_log" not in what:
            raise ValueError(f"the B601's devices are asked for a bus_log, not {sorted(what)}")
        Path(what["bus_log"]).write_text("".join(f"{line}\n" for line in self.lines), encoding="ascii")
        return {"lines": len(self.lines)}


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    """The devices process's models (devices.py), over its side of the tables."""
    return Devices(tables, bool(config.get("records")))
