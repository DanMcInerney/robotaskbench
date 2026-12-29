"""The B601-DM's device side, in the devices process: Damiao's USB-CAN bridge and the arm's seven motors behind the PC's
/dev/ttyACM0 (rtb/kits/damiao.py). It writes a motor's command, and the physics its angle, speed and torque. The kit
imports this on any host, so nothing here imports Linux's modules at its top."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from rtb.hosts.links import Models, PtyLink
from rtb.hosts.realtime.tables import DEVICES, Layout, Registers, Sample, Tables
from rtb.kits import damiao as dm

from .body import GRIPPER, JOINTS, MOTORS

BUS_PORT = "/dev/ttyACM0"  # LeRobot's config default, where the bridge enumerates as a CDC ACM device
NAMES = (*JOINTS, GRIPPER)
IDS = {name: i + 1 for i, name in enumerate(NAMES)}  # LeRobot's DM profile: send ids 1-7 in joint order
FEEDBACK_ID = 0x10  # ... and each answers on its id + 0x10
# the program's frames (u64), the enabled motors and the ones acting on a command of their mode (u32, bit = id - 1), and
# the frames no motor could act on (u32)
BUS = "bus"
ALL = (1 << len(NAMES)) - 1


def motor_file(name: str) -> str:
    return f"motor_{name}"


def layout() -> Layout:
    return Layout(*(Registers(motor_file(n), dm.FILE_BYTES) for n in NAMES), Sample(BUS, "<QIII", DEVICES))


class Devices(Models):

    def __init__(self, tables: Tables, records: bool):
        self.motors = {n: dm.Motor(IDS[n], IDS[n] + FEEDBACK_ID, MOTORS[n], mem=tables.registers(motor_file(n)))
                       for n in NAMES}
        self.bridge = dm.Bridge(list(self.motors.values()), log=self._on_frame)
        self.sample = tables.sample(BUS)
        self.records = records  # every frame on the bus in `lines`, "bus ns, h2m or m2h, id, hex"
        self.lines: list[str] = []
        self.serial = {BUS_PORT: partial(PtyLink, self.bridge)}

    def _on_frame(self, direction: str, t_ns: int, can_id: int, data: bytes) -> None:
        """Logs a frame, and brings the sample up to date at a motor's answer, when its state has changed."""
        if self.records:
            self.lines.append(f"{t_ns} {direction} {can_id:#x} {data.hex()}")
        if direction != "m2h":
            return
        enabled = sum(1 << (IDS[n] - 1) for n, m in self.motors.items() if m.state.enabled)
        held = sum(1 << (IDS[n] - 1) for n, m in self.motors.items() if m.following)
        bad = sum(m.bad_commands for m in self.motors.values())
        self.sample.write(self.bridge.frames, enabled, held, bad)

    def asked(self, what: dict) -> dict:
        """`{"bus_log": path}` writes the bus's log there, a frame to a line."""
        if "bus_log" not in what:
            raise ValueError(f"the B601's devices are asked for a bus_log, not {sorted(what)}")
        Path(what["bus_log"]).write_text("".join(f"{line}\n" for line in self.lines), encoding="ascii")
        return {"lines": len(self.lines)}


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(tables, bool(config.get("records")))
