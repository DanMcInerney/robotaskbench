"""The machine's target: the share of its free CPUs that trials' use at their busiest may fill (room.py), which is more
than all of them where their busiest seconds don't coincide. Nobody sets it. It climbs with each trial that counts and
beside which it had no room for another, until the machine, or a camera, is late for the first time. Each such void
lowers it by a fifth and holds it there a while, and from then on it climbs slowly. What a machine reached is kept with
its measurements (kinds.py), and its next keeper starts there."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

START, LEAST = 0.50, 0.25
CLIMB = 0.02  # a trial, until the first void
BACK_OFF, RISE = 0.8, 0.005  # so that at its highest about one trial in 25 is void
SAME_STALL_S = 30.0  # voids this close together had one cause, and lower it once
HOLD_S = 90.0  # how long after a void nothing raises it


class What(StrEnum):
    """What a trial's end tells the keeper (the gate's verdict, rtb/hosts/realtime/evidence.py)."""

    COUNTED = "counted"  # judged, and not void
    CAMERA_LATE = "camera_late"
    CAMERA_FAILED = "camera_failed"
    MACHINE = "machine"  # void, and the machine was measured to be why
    OTHER = "other"  # anything else: a void with no cause measured, RTB's own failure, a boot that failed, no verdict


@dataclass(frozen=True)
class Target:
    share: float = START
    fell_at: float = float("-inf")
    held_until: float = float("-inf")


def moved(target: Target, what: What, now: float, full: bool) -> Target:
    """The target after a trial that ended as `what` at `now`. `full`: it had no room for another such trial. Else it was
    not put to the test, and would climb to where lowering it holds nothing back."""
    if what in (What.MACHINE, What.CAMERA_LATE):
        if now < target.fell_at + SAME_STALL_S:
            return Target(target.share, target.fell_at, now + HOLD_S)
        return Target(max(LEAST, target.share * BACK_OFF), now, now + HOLD_S)
    if what is What.COUNTED and full and now >= target.held_until:
        rise = CLIMB if math.isinf(target.fell_at) else RISE
        return Target(target.share + rise, target.fell_at, target.held_until)
    return target
