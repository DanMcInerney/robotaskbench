"""LeRobot 0.7.0's `RebotB601Follower` and RTB's relay, played in this process over the kit's own tables and the devices
process's models, for the tests that run the arm without a stack.

`connect` is motorbridge's own recorded bytes, and each command's frame is encoded as motorbridge does
(test_b601_realtime.py holds them to its bytes). `HeldKit` is the kit with it, and `held_b601` puts that in the kit's
place."""

import math
import struct
from pathlib import Path

import motorbridge_codec as mb
import pytest
from arm_follower import Held, Relayed

from rtb.kits import damiao as dm
from rtb.robots.b601 import kit as b601
from rtb.robots.b601 import devices as dev
from rtb.robots.b601.body import GRIP_SPEED_DEG_S, GRIP_TORQUE_RATIO, GRIPPER, KD, KP, LIMITS_DEG, MOTORS

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "motorbridge_b601.txt"
CONNECT_FRAMES = 29  # the fixture's connect: 7 disables, the modes (13 frames, the gripper's 9 of them), 7 enables
NAMES = dev.NAMES
IDS = dev.IDS
BY_FEEDBACK = {IDS[n] + dev.FEEDBACK_ID: n for n in NAMES}


def recorded() -> list[tuple[int, bytes]]:
    """motorbridge's frames to the bridge's tty, in order: (ns of the read that took it, its bytes). A read can take a
    few."""
    rows = [line.split() for line in FIXTURE.read_text().splitlines() if line and not line.startswith("#")]
    reads = [(int(t), bytes.fromhex(h)) for t, h in rows]
    return [(t, chunk[k:k + dm.TX_LEN]) for t, chunk in reads for k in range(0, len(chunk), dm.TX_LEN)]


def mit(name: str, rad: float) -> bytes:
    pmax, vmax, tmax = dm.MAPPINGS[MOTORS[name]]
    return mb.encode_tx(IDS[name], mb.encode_mit(rad, 0.0, KP[name], KD[name], 0.0, pmax, vmax, tmax))


def force_pos(name: str, rad: float, speed_rad_s: float, ratio: float) -> bytes:
    """The speed in 0.01 rad/s and the ratio in 1/10000, cut to whole steps as motorbridge cuts them."""
    return mb.encode_tx(dm.FORCE_POS_ID + IDS[name], struct.pack("<fHH", rad, int(speed_rad_s * 100), int(ratio * 10_000)))


def request(name: str) -> bytes:
    return mb.encode_tx(dm.BROADCAST, bytes([IDS[name] & 0xFF, IDS[name] >> 8, dm.REQUEST, 0, 0, 0, 0, 0]))


class Follower(Relayed):

    def __init__(self, kit):
        super().__init__(kit)
        self.bridge = dev.make(kit.tables.layout, self.tables, {"records": False}).bridge
        self.state: dict[str, tuple[float, float, float]] = {}  # each motor's newest feedback: angle, speed, torque

    def write(self, frame: bytes) -> None:
        """A frame to the bridge's tty, and its answer read back at once: a motor's feedback, or a register's."""
        fields = dm._TX.unpack(frame)
        register = fields[4] == dm.BROADCAST and fields[9][2] in (dm.READ, dm.WRITE)
        self.bridge.command(self.t_ns, frame)
        for _, raw in self.bridge.due(1 << 62):
            can_id, data = mb.decode_rx(raw)
            name = BY_FEEDBACK.get(can_id)
            if name is not None and not register:
                pmax, vmax, tmax = dm.MAPPINGS[MOTORS[name]]
                _, _, p, v, t = mb.decode_feedback(data, pmax, vmax, tmax)
                self.state[name] = (p, v, t)

    def connect(self) -> None:
        for _, chunk in recorded()[:CONNECT_FRAMES]:
            self.write(chunk)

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


class HeldKit(Held, b601.Kit):
    def start(self, case, seed: int) -> None:
        self.relay = self.follower = Follower(self)
        self.sense_body()
        self.follower.boot()


@pytest.fixture
def held_b601(monkeypatch):
    monkeypatch.setattr(b601, "Kit", HeldKit)
    return HeldKit
