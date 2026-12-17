"""The arm's motion profile: a minimum-jerk move from one joint pose to another.

LeKiwi (rtb/robots/lekiwi/kit.py) moves its arm's joints together on this profile, at most QDOT rad/s per joint and VMAX
m/s at the hand.
"""

from __future__ import annotations


def progress(t: float, t0: float, duration: float) -> float:
    """How far a move that began at t0 and takes `duration` seconds has got at t: 0 to 1."""
    return min(1.0, max(0.0, (t - t0) / duration))


def min_jerk(s: float) -> float:
    """The position profile at progress s (0 to 1): at rest at both ends, its peak speed 1.875 times the mean."""
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def move_duration(joint_s: float, hand_m: float, hand_v: float, t_min: float) -> float:
    """Seconds for a move whose slowest joint needs `joint_s` at its speed limit and whose hand travels `hand_m`
    metres: the profile's peak speed must stay within both limits, and no move is shorter than `t_min`."""
    return max(t_min, 1.875 * max(joint_s, hand_m / hand_v))
