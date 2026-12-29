"""The frame the Hunter SE's chassis program (docker/hunter_se/chassis.cpp's `Up` and `Down`) swaps with the body every
10 ms. It is RTB's own: on the robot this link is inside the chassis, and a solver never sees it."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

PATH, GROUP = "/dev/spidev0.0", "dialout"
FRAME, PERIOD_NS, SPI_HZ = 128, 10_000_000, 10_000_000
MAGIC = 0x31455348
STEERING, REAR_RIGHT, REAR_LEFT = range(3)  # AgileX's motors 1, 2 and 3
_UP, _DOWN = struct.Struct("<II14f"), struct.Struct("<II4f")


@dataclass(frozen=True)
class Asked:
    """Each rear wheel's speed over the ground (m/s), the inner front wheel's angle (rad) and the parking brake."""

    left: float
    right: float
    steering: float
    brake: bool


def up(tick_ms: int, battery_v: float, steering: float, angle, speed, current, heat) -> bytes:
    """The pack, the inner front wheel's angle, and each motor's angle and speed at its wheel, current and heat."""
    return _UP.pack(MAGIC, tick_ms & 0xFFFFFFFF, battery_v, steering, *angle, *speed, *current, *heat).ljust(FRAME, b"\0")


def down(frame: bytes) -> tuple[int, Asked] | None:
    """The chassis's count of its frames and what it asks. None for another's frame, or one no motor can act on."""
    magic, count, *asked = _DOWN.unpack_from(frame)
    return (count, Asked(*asked[:3], asked[3] > 0.5)) if magic == MAGIC and all(map(math.isfinite, asked)) else None
