"""LeRobot 0.7.0's `RebotB601Follower` as it drives the reBot B601-DM's bus, played in this process for the tests that
run the arm here: its kit's (tests/test_b601.py) and its stations' (tests/test_stations.py). Not a test file.

On a run the follower is LeRobot's own, in the arm's PC, a robot's container on the real clock
(rtb/robots/b601/realtime.py), which only a stack has: the world lane's and the seal's (tests/test_b601_stack.py runs
them). Here `Follower` stands in for it and for RTB's relay that drives it, over the kit's own tables, through the
devices process's models made in this process (rtb/robots/b601/devices.py's `Devices`, Damiao's bridge and the seven
motors of rtb/kits/damiao.py):
- `connect` is motorbridge's own bytes, as LeRobot's `connect` made them for a fresh arm (disable all, each motor's
  mode, enable all: the first 29 frames of tests/fixtures/motorbridge_b601.txt), then the relay's first hold,
  `send_action(get_observation())`;
- `send_action` is `_send_joint`'s: each target clipped to the profile's soft limits, an MIT frame with the profile's
  gains (kd at most 5, as motorbridge packs it) for a joint, a FORCE_POS frame at 900 degrees a second and 7 % of the
  torque for the gripper, each encoded as motorbridge encodes it (tests/test_b601_realtime.py holds them to its bytes);
- `get_observation` is a feedback request to each motor and each one's newest feedback, in degrees;
- the relay's loop (`tick`, `PERIOD_S` of the episode's clock): every action line the kit sent since its last pass,
  folded in order into one action, then one state line back, as RTB's relay does (rtb/kits/lerobot_relay.py), with the
  answers at once and no clock of the bus's.
`HeldKit` is the kit with it: its `start` connects it in place of a robot's boot, and its `control` is the kit's own
around it (`sense`, the follower's loop, `follow`) with no host, so its phase stays
`Bound`, which no gate judges.
`held_b601` puts it in the kit's place for a test.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest

from rtb.hosts.realtime.tables import DEVICES, Tables
from rtb.kits import damiao as dm
from rtb.kits.lerobot_relay import PERIOD_S
from rtb.robots.b601 import kit as b601
from rtb.robots.b601 import devices as dev
from rtb.robots.b601.body import GRIP_SPEED_DEG_S, GRIP_TORQUE_RATIO, GRIPPER, KD, KP, LIMITS_DEG, MOTORS

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "motorbridge_b601.txt"
CONNECT_FRAMES = 29  # the fixture's connect: 7 disables, the modes (13 frames, the gripper's 9 of them), 7 enables
NAMES = dev.NAMES
IDS = dev.IDS
BY_FEEDBACK = {IDS[n] + dev.FEEDBACK_ID: n for n in NAMES}


def recorded() -> list[tuple[int, bytes]]:
    """motorbridge's frames to the bridge's tty in the fixture, in order: (ns of the read that took it, its bytes). The
    fixture is the bridge's reads, and a read can take two or three frames."""
    rows = [line.split() for line in FIXTURE.read_text().splitlines() if line and not line.startswith("#")]
    reads = [(int(t), bytes.fromhex(h)) for t, h in rows]
    return [(t, chunk[k:k + dm.TX_LEN]) for t, chunk in reads for k in range(0, len(chunk), dm.TX_LEN)]


def mit(name: str, rad: float) -> bytes:
    """`motor.send_mit(rad, 0, kp, kd, 0)` with the DM profile's gains, as motorbridge writes it."""
    pmax, vmax, tmax = dm.MAPPINGS[MOTORS[name]]
    return dm.encode_tx(IDS[name], dm.encode_mit(rad, 0.0, KP[name], KD[name], 0.0, pmax, vmax, tmax))


def force_pos(name: str, rad: float, speed_rad_s: float, ratio: float) -> bytes:
    """`motor.send_force_pos(rad, speed, ratio)`: the speed in 0.01 rad/s and the ratio in 1/10000, cut to whole steps
    (the fixture's 900 degrees a second is 1570, not 1571)."""
    return dm.encode_tx(dm.FORCE_POS_ID + IDS[name], struct.pack("<fHH", rad, int(speed_rad_s * 100), int(ratio * 10_000)))


def request(name: str) -> bytes:
    """`motor.request_feedback()`."""
    return dm.encode_tx(dm.BROADCAST, bytes([IDS[name] & 0xFF, IDS[name] >> 8, dm.REQUEST, 0, 0, 0, 0, 0]))


class Follower:
    """LeRobot's follower and RTB's relay, played over `kit`'s tables (the module's text). It is the kit's `relay` too:
    `send` takes the kit's action lines and `take` gives back the state lines, as relay.py's `Relay` does on a run."""

    def __init__(self, kit, records: bool = False):
        tables = Tables(kit.tables.layout, kit.tables._buffer, DEVICES)  # the devices process's side of the same memory
        self.devices = dev.make(kit.tables.layout, tables, {"records": records})
        self.bridge = self.devices.bridge
        self.t_ns = 0
        self.state: dict[str, tuple[float, float, float]] = {}  # each motor's newest feedback: angle, speed, torque
        self.pending: dict = {}  # the action lines the kit sent since the last pass, folded in order: not yet sent on
        self.out = b""  # the state lines the kit hasn't taken, as the link's buffer holds them: it reads the newest
        self.due_s = 0.0
        self.sent = self.lost = 0
        self.connected = False

    # ---------------------------------------------------------------- LeRobot's follower
    def write(self, frame: bytes) -> None:
        """A frame to the bridge's tty, now, and its answer read back at once: a motor's feedback, unless the frame
        read or wrote a register, whose answer is the register's."""
        fields = dm._TX.unpack(frame)
        register = fields[4] == dm.BROADCAST and fields[9][2] in (dm.READ, dm.WRITE)
        self.bridge.command(self.t_ns, frame)
        for _, raw in self.bridge.due(1 << 62):
            can_id, data = dm.decode_rx(raw)
            name = BY_FEEDBACK.get(can_id)
            if name is not None and not register:
                pmax, vmax, tmax = dm.MAPPINGS[MOTORS[name]]
                _, _, p, v, t = dm.decode_feedback(data, pmax, vmax, tmax)
                self.state[name] = (p, v, t)

    def connect(self) -> None:
        """LeRobot's `connect` (motorbridge's recorded bytes), then the relay's first hold."""
        for _, chunk in recorded()[:CONNECT_FRAMES]:
            self.write(chunk)
        self.connected = True
        self.send_action(self.get_observation())

    def send_action(self, action: dict) -> dict:
        sent = {}
        for key, deg in action.items():
            name = key.removesuffix(".pos")
            if not key.endswith(".pos") or name not in IDS:
                continue
            lo, hi = LIMITS_DEG[name]
            deg = max(lo, min(hi, float(deg)))
            rad = math.radians(deg)
            self.write(force_pos(name, rad, math.radians(GRIP_SPEED_DEG_S), GRIP_TORQUE_RATIO) if name == GRIPPER
                       else mit(name, rad))
            sent[key] = deg
        return sent

    def get_observation(self) -> dict:
        for name in NAMES:
            self.write(request(name))
        missing = [n for n in NAMES if n not in self.state]
        if missing:
            raise RuntimeError(f"No motor feedback available for: {', '.join(missing)}.")
        return {f"{n}.pos": math.degrees(self.state[n][0]) for n in NAMES}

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


class HeldKit(b601.Kit):
    """The B601's kit with `Follower` behind it, in this process (the module's text)."""

    follower: Follower | None = None

    def __init__(self, options: dict | None = None):
        super().__init__({**(options or {}), "relay": True})  # its send_action goes to the follower, as a relay's

    def ring_pictures(self, crossing):
        return None  # no PC here for the pictures to cross to: the plant's frames are the camera's

    def start(self, case, seed: int) -> None:
        self.follower = Follower(self)
        self.relay = self.follower
        self.sense_body()  # the motors' feedback is the body's, as every step of a boot writes it before the relay connects
        self.follower.connect()

    def control(self, t: float) -> None:
        self.sense_body()
        if self.follower is not None:
            self.follower.tick(t)
        self.follow()


@pytest.fixture
def held_b601(monkeypatch):
    """The B601's kit is `HeldKit` for this test: every plant made in it runs the arm here."""
    monkeypatch.setattr(b601, "Kit", HeldKit)
    return HeldKit
