"""What each kind of mover is, in one table for every engine: the core's footprint and MuJoCo's drawing agree."""

from __future__ import annotations

DEFAULT_RADIUS = {"person": 0.25, "pet": 0.15, "car": 1.0, "object": 0.15}
PERSON_HEIGHT = 1.7  # MuJoCo draws a person, and a car, as an upright capsule this tall


def footprint(kind: str, radius: float | None = None) -> float:
    return DEFAULT_RADIUS[kind] if radius is None else radius
