"""The frame the G1's board program (docker/unitree_g1/board.cpp's `Up` and `Down`) swaps with the body every 2 ms, and
its motors' order: the body's 29 as rt/lowstate numbers them, then each hand's seven as rt/dex3 does. The frame is RTB's
own: Unitree doesn't document this link, and a solver never sees it."""

from __future__ import annotations

import numpy as np

from rtb.kits import motor_bus

PATH, GROUP = "/dev/spidev0.0", "dialout"
FRAME, PERIOD_NS, SPI_HZ = 1024, 2_000_000, 50_000_000
MAGIC = 0x31473130
_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
_HAND = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
BODY = (*(f"{side}_{j}_joint" for side in ("left", "right") for j in _LEG),
        *(f"waist_{j}_joint" for j in ("yaw", "roll", "pitch")),
        *(f"{side}_{j}_joint" for side in ("left", "right") for j in _ARM))
HANDS = tuple(f"{side}_hand_{j}_joint" for side in ("left", "right") for j in _HAND)
MOTORS = (*BODY, *HANDS)


def up(tick_ms: int, *values: np.ndarray) -> bytes:
    """The pelvis's IMU and the torso's (orientation, rates, specific force), then every motor's q, dq, ddq, torque."""
    return motor_bus.up(MAGIC, tick_ms, *values).ljust(FRAME, b"\0")


def down(frame: bytes) -> tuple[int, np.ndarray] | None:
    return motor_bus.down(MAGIC, frame, len(MOTORS), 5)
