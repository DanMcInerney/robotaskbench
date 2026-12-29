"""The frame the arm's controller (docker/franka_fr3/bus.hpp's `Up` and `Down`) swaps with the body twice in each
millisecond: to read it, and to drive it, the seven joints and then the hand's one motor. It is RTB's own: Franka
doesn't document this link, and a solver never sees it."""

from __future__ import annotations

import numpy as np

from rtb.kits import motor_bus

PATH, GROUP = "/dev/spidev0.0", "dialout"
FRAME, PERIOD_NS, SPI_HZ = 256, 1_000_000, 50_000_000
MAGIC, DRIVES = 0x33524631, 8


def up(ms: int, *values: np.ndarray) -> bytes:
    """Every drive's angle, speed and torque, then the arm's twelve accelerometers."""
    return motor_bus.up(MAGIC, ms, *values).ljust(FRAME, b"\0")


def down(frame: bytes) -> tuple[int, np.ndarray] | None:
    """A row (q, dq, torque, kp, kd, the most) for each drive. None also before the controller's first cycle."""
    got = motor_bus.down(MAGIC, frame, DRIVES, 6)
    return got if got and got[0] else None
