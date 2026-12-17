"""LeRobot 0.6.1's `SO101Follower` as it drives the SO-101's bus, played in this process for the tests that run the arm
here: its kit's (tests/test_so101.py) and its stations' (tests/test_stations.py). Not a test file.

On a run the follower is LeRobot's own, in the arm's PC, a robot's container on the real clock
(rtb/robots/so101/realtime.py), which only a stack with the PC's image (docker/so101.Dockerfile) has. Here `Follower`
stands in for it and for RTB's relay that drives it (rtb/kits/lerobot_relay.py), over the kit's own tables, through the
devices process's models made in this process (rtb/robots/so101/devices.py: the six STS3215s of rtb/kits/sts3215.py):
- `connect` is LeRobot's own bytes, as its connect wrote them to servos lying limp (the handshake, the calibration's
  reads and configure()'s writes: the first 123 lines of tests/fixtures/lerobot_so101.txt), then the relay's first
  hold, `send_action(get_observation())`;
- `get_observation` is one SYNC READ of the six's Present_Position, each scaled as LeRobot scales it with the arm's
  calibration file (docker/so101/calibration.json): a joint's in degrees, (steps - mid) * 360 / 4095, and the
  gripper's from 0 to 100 over its range;
- `send_action` is one SYNC WRITE of Goal_Position, each target scaled back as LeRobot does it (`int`, which cuts
  toward 0), in the action's order; tests/test_so101_realtime.py holds both packets to the recorded ones;
- the relay's loop (`tick`, `PERIOD_S` of the episode's clock): every action line the kit sent since its last pass,
  folded in order into one action, then one state line back, as the relay's script, with the answers at once.
`HeldKit` is the kit with it: its `start` connects it in place of a robot's boot, and its `control` is the kit's own
around it (`sense_body`, the follower's loop, `step_body`) with no host, so its phase stays `Bound`, which no gate
judges. `held_so101` puts it in the kit's place for a test.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from rtb.hosts.links import Accepted
from rtb.hosts.realtime.tables import DEVICES, Tables
from rtb.kits import sts3215
from rtb.kits.lerobot_relay import PERIOD_S
from rtb.mujoco.robots.arm_ik import ARM, GRIP
from rtb.robots.so101 import devices as dev
from rtb.robots.so101 import kit as so101

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "lerobot_so101.txt"
CALIBRATION = json.loads((REPO / "docker" / "so101" / "calibration.json").read_text(encoding="utf-8"))
CONNECT_LINES = 123  # the fixture's connect: the handshake and the calibration's reads (42), configure()'s writes (81)
NAMES = (*ARM, GRIP)  # LeRobot's motor names, its ids 1 to 6
IDS = {name: CALIBRATION[name]["id"] for name in NAMES}
GOAL, PRESENT = (42, 2), (56, 2)  # LeRobot 0.6.1's STS_SMS_SERIES_CONTROL_TABLE: (address, bytes)
RESOLUTION = 4096  # its MODEL_RESOLUTION for the STS3215
# What LeRobot's get_observation gave in the fixture's recording,
# from the servos at the limp arm's steps, by id (its presents.json, made from the kit's `limp`)
PRESENTS = {1: 2047, 2: 909, 3: 3087, 4: 2831, 5: 2047, 6: 1424}
OBSERVED = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -100.04395604395604, "elbow_flex.pos": 91.42857142857143,
            "wrist_flex.pos": 68.92307692307692, "wrist_roll.pos": 0.0, "gripper.pos": 0.0}


def recorded() -> list[tuple[int, bytes]]:
    """LeRobot's writes to the tty in the fixture, in order: (ns of the read that took it, its bytes)."""
    rows = [line.split() for line in FIXTURE.read_text().splitlines() if line and not line.startswith("#")]
    return [(int(t), bytes.fromhex(h)) for t, h in rows]


def packet(servo_id: int, inst: int, params: bytes) -> bytes:
    """An instruction as scservo_sdk frames it (protocol 0)."""
    body = bytes([servo_id, len(params) + 2, inst]) + params
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


def sync_read(names) -> bytes:
    """`bus.sync_read("Present_Position")`'s packet."""
    addr, n = PRESENT
    return packet(sts3215.BROADCAST, sts3215.SYNC_READ, bytes([addr, n, *(IDS[m] for m in names)]))


def sync_write(steps: dict[str, int]) -> bytes:
    """`bus.sync_write("Goal_Position", ...)`'s packet, once scaled: each servo's goal in steps, sign and magnitude."""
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


class Follower:
    """LeRobot's follower and RTB's relay, played over `kit`'s tables (the module's text). It is the kit's `relay` too:
    `send` takes the kit's action lines and `take` gives back the state lines, as relay.py's `Relay` does on a run."""

    def __init__(self, kit, records: bool = False):
        tables = Tables(kit.tables.layout, kit.tables._buffer, DEVICES)  # the devices process's side of the same memory
        self.devices = dev.make(kit.tables.layout, tables, {"records": records})
        self.devices.tty_bus = self  # the bus's log reads the time from it (`t_ns`)
        self.t_ns = 0
        self.pending: dict = {}  # the action lines the kit sent since the last pass, folded in order: not yet sent on
        self.out = b""  # the state lines the kit hasn't taken, as the link's buffer holds them: it reads the newest
        self.due_s = 0.0
        self.sent = self.lost = 0
        self.connected = False

    # ---------------------------------------------------------------- LeRobot's follower
    def write(self, data: bytes) -> list[bytes]:
        """Bytes to the bus's tty, now, and the statuses they asked for, read back at once."""
        replies, results = self.devices.bus.feed(data)
        wrong = [r for r in results if not isinstance(r, Accepted)]
        if wrong:
            raise RuntimeError(f"the bus didn't take LeRobot's packet {data.hex()}: {wrong}")
        statuses = []
        while replies:
            statuses.append(replies[:replies[3] + 4])
            replies = replies[replies[3] + 4:]
        return statuses

    def connect(self) -> None:
        """LeRobot's `connect` (its recorded bytes), then the relay's first hold."""
        for _, data in recorded()[:CONNECT_LINES]:
            self.write(data)
        self.connected = True
        self.send_action(self.get_observation())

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

    # ---------------------------------------------------------------- RTB's relay
    def tick(self, t: float) -> None:
        """The relay's loop at the episode's `t`: once a period, the actions since the last pass as one, then a state
        line."""
        self.t_ns = max(self.t_ns, round(t * 1e9))
        if not self.connected or t < self.due_s - 1e-9:
            return
        self.due_s += PERIOD_S * max(1, math.floor((t - self.due_s) / PERIOD_S) + 1)
        if self.pending:
            self.send_action(self.pending)
            self.pending = {}
        state = self.get_observation()
        self.out += (json.dumps({k: float(v) for k, v in state.items()}) + "\n").encode()  # the link's buffer

    def send(self, line: bytes) -> str | None:
        self.pending.update(json.loads(line))
        self.sent += 1
        return None

    def take(self) -> bytes:
        out, self.out = self.out, b""
        return out

    def flush(self) -> None:
        return None

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}

    def close(self) -> None:
        return None


class HeldKit(so101.Kit):
    """The SO-101's kit with `Follower` behind it, in this process (the module's text)."""

    follower: Follower | None = None

    def __init__(self, options: dict | None = None):
        super().__init__({**(options or {}), "relay": True})  # its send_action goes to the follower, as a relay's

    def ring_pictures(self, crossing):
        return None  # no PC here for the pictures to cross to: the plant's frames are the camera's

    def start(self, case, seed: int) -> None:
        self.arm_servos.sense()  # as the boot's every step writes them, before the relay connects
        for servo in self.servos.values():
            servo.hold()  # at power-up a servo's goal is where it is (the kit's own `start`)
        self.follower = Follower(self, records=self.records)
        self.relay = self.follower
        self.follower.connect()

    def control(self, t: float) -> None:
        self.sense_body()
        if self.follower is not None:
            self.follower.tick(t)
        self.step_body(None)


@pytest.fixture
def held_so101(monkeypatch):
    """The SO-101's kit is `HeldKit` for this test: every plant made in it runs the arm here."""
    monkeypatch.setattr(so101, "Kit", HeldKit)
    return HeldKit
