"""An arm's motion profile: a minimum-jerk move from one joint pose to another."""

from __future__ import annotations


def progress(t: float, t0: float, duration: float) -> float:
    """How far, 0 to 1, a move has got at t."""
    return min(1.0, max(0.0, (t - t0) / duration))


def min_jerk(s: float) -> float:
    """The share of the way at progress s: at rest at both ends, its peak speed 1.875 times the mean."""
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def move_duration(joint_s: float, hand_m: float, hand_v: float, t_min: float) -> float:
    """Seconds for a move whose slowest joint needs `joint_s` at its speed limit and whose hand goes `hand_m` metres."""
    return max(t_min, 1.875 * max(joint_s, hand_m / hand_v))
