"""The frame the Go2's board program (docker/unitree_go2/board.cpp's `Up` and `Down`) swaps with the body every 2 ms,
and its motors' order: the legs' twelve as rt/lowstate numbers them. The frame is RTB's own: Unitree doesn't document
these links, and a solver never sees them."""

from __future__ import annotations

import struct

import numpy as np

from rtb.kits import motor_bus

PATH, GROUP = "/dev/spidev0.0", "dialout"
FRAME, PERIOD_NS, SPI_HZ = 1024, 2_000_000, 50_000_000
MAGIC = 0x32303147
LEGS = ("FR", "FL", "RR", "RL")
MOTORS = tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf"))
POINTS = 48  # the most of the lidar's points a frame carries
_CLOUD, _ASKS = struct.Struct("<II"), struct.Struct("<III")


def up(tick_ms: int, *values: np.ndarray, first: int = 0, points: np.ndarray | None = None) -> bytes:
    """The IMU (orientation, rates, specific force), every motor's angle, speed, acceleration and torque, the force
    under each foot, and the lidar's `points` (n x 3, metres, zeros where nothing came back), numbered from `first`."""
    cloud = np.zeros((0, 3), "<i2") if points is None else np.rint(points * 1000).astype("<i2")
    return (motor_bus.up(MAGIC, tick_ms, *values) + _CLOUD.pack(first & 0xFFFFFFFF, len(cloud)) + cloud.tobytes()).ljust(FRAME, b"\0")


def down(frame: bytes) -> tuple[int, bool, np.ndarray] | None:
    """The board's count of requests and commands, whether the lidar turns, and a row for each motor."""
    got = motor_bus.down(MAGIC, frame, len(MOTORS), 5, at=_ASKS.size)
    return got and (got[0], bool(_ASKS.unpack_from(frame)[2]), got[1])
