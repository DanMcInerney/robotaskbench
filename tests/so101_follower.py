"""LeRobot 0.6.1's `SO101Follower` as it drives the SO-101's bus, played in this process over the kit's own tables and
the devices process's models, for the tests that run the arm without a stack.

`connect` is LeRobot's own recorded bytes, and each action and observation is the packet LeRobot sends
(test_so101_realtime.py holds them to the recording). `HeldKit` is the kit with it, and `held_so101` puts that in the
kit's place."""

import json
from pathlib import Path

import pytest
from arm_follower import Held, Relayed

from rtb.hosts.links import Accepted
from rtb.kits import sts3215, sts3215_devices
from rtb.mujoco.robots.arm_ik import ARM, GRIP
from rtb.robots.so101 import kit as so101

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "lerobot_so101.txt"
CALIBRATION = json.loads((REPO / "docker" / "so101" / "calibration.json").read_text(encoding="utf-8"))
CONNECT_LINES = 123  # the fixture's connect: the handshake and the calibration's reads (42), configure()'s writes (81)
NAMES = (*ARM, GRIP)  # LeRobot's motor names, its ids 1 to 6
IDS = {name: CALIBRATION[name]["id"] for name in NAMES}
GOAL, PRESENT = (42, 2), (56, 2)  # LeRobot 0.6.1's STS_SMS_SERIES_CONTROL_TABLE: (address, bytes)
RESOLUTION = 4096  # its MODEL_RESOLUTION for the STS3215
# What LeRobot's get_observation gave in the recording, from the servos at the limp arm's steps, by id
PRESENTS = {1: 2047, 2: 909, 3: 3087, 4: 2831, 5: 2047, 6: 1424}
OBSERVED = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -100.04395604395604, "elbow_flex.pos": 91.42857142857143,
            "wrist_flex.pos": 68.92307692307692, "wrist_roll.pos": 0.0, "gripper.pos": 0.0}


def recorded() -> list[tuple[int, bytes]]:
    """LeRobot's writes to the tty in the recording: (ns of the read that took it, its bytes)."""
    rows = [line.split() for line in FIXTURE.read_text().splitlines() if line and not line.startswith("#")]
    return [(int(t), bytes.fromhex(h)) for t, h in rows]


def packet(servo_id: int, inst: int, params: bytes) -> bytes:
    """An instruction as scservo_sdk frames it (protocol 0)."""
    body = bytes([servo_id, len(params) + 2, inst]) + params
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


def sync_read(names) -> bytes:
    addr, n = PRESENT
    return packet(sts3215.BROADCAST, sts3215.SYNC_READ, bytes([addr, n, *(IDS[m] for m in names)]))


def sync_write(steps: dict[str, int]) -> bytes:
    """Each servo's goal in steps, sign and magnitude."""
    addr, n = GOAL
    data = b"".join(bytes([IDS[m]]) + sts3215.sign_magnitude(v, 15).to_bytes(n, "little") for m, v in steps.items())
    return packet(sts3215.BROADCAST, sts3215.SYNC_WRITE, bytes([addr, n]) + data)


def to_value(name: str, steps: int) -> float:
    """LeRobot's `_normalize`: a joint's degrees, or the gripper's 0 to 100."""
    c = CALIBRATION[name]
    if name == GRIP:
        bounded = min(c["range_max"], max(c["range_min"], steps))
        return (bounded - c["range_min"]) / (c["range_max"] - c["range_min"]) * 100
    return (steps - (c["range_min"] + c["range_max"]) / 2) * 360 / (RESOLUTION - 1)


def to_steps(name: str, value: float) -> int:
    """LeRobot's `_unnormalize`, `to_value` the other way."""
    c = CALIBRATION[name]
    if name == GRIP:
        return int(min(100.0, max(0.0, value)) / 100 * (c["range_max"] - c["range_min"]) + c["range_min"])
    return int(value * (RESOLUTION - 1) / 360 + (c["range_min"] + c["range_max"]) / 2)


class Follower(Relayed):

    def __init__(self, kit, records: bool = False):
        super().__init__(kit)
        self.devices = sts3215_devices.make(kit.tables.layout, self.tables, {**kit.devices_config(0), "records": records})
        self.devices.tty_bus = self  # the bus's log reads the time from it (`t_ns`)

    def write(self, data: bytes) -> list[bytes]:
        """Bytes to the bus's tty, and the statuses they asked for, read back at once."""
        statuses, results = self.devices.bus.feed(data)
        wrong = [r for r in results if not isinstance(r, Accepted)]
        if wrong:
            raise RuntimeError(f"the bus didn't take LeRobot's packet {data.hex()}: {wrong}")
        return statuses

    def connect(self) -> None:
        for _, data in recorded()[:CONNECT_LINES]:
            self.write(data)

    def get_observation(self) -> dict:
        statuses = self.write(sync_read(NAMES))
        if len(statuses) != len(NAMES):
            raise ConnectionError(f"Failed to sync read 'Present_Position': {len(statuses)} of {len(NAMES)} answered")
        steps = {s[2]: sts3215.from_sign_magnitude(int.from_bytes(s[5:7], "little"), 15) for s in statuses}
        return {f"{m}.pos": to_value(m, steps[IDS[m]]) for m in NAMES}

    def send_action(self, action: dict) -> dict:
        goals = {k.removesuffix(".pos"): float(v) for k, v in action.items() if k.endswith(".pos")}
        self.write(sync_write({m: to_steps(m, v) for m, v in goals.items()}))
        return {f"{m}.pos": v for m, v in goals.items()}


class HeldKit(Held, so101.Kit):
    def start(self, case, seed: int) -> None:
        self.arm_servos.sense()
        for servo in self.servos.values():
            servo.hold()  # at power-up a servo's goal is where it is
        self.relay = self.follower = Follower(self, records=self.records)
        self.follower.boot()


@pytest.fixture
def held_so101(monkeypatch):
    monkeypatch.setattr(so101, "Kit", HeldKit)
    return HeldKit
