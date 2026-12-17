"""What each kind of mover is: its default footprint radius and the height of the person an engine draws.

One table for every engine, so the core (a mover's footprint) and MuJoCo (the capsule it draws) cannot disagree.
"""

from __future__ import annotations

DEFAULT_RADIUS = {"person": 0.25, "pet": 0.15, "car": 1.0, "object": 0.15}
PERSON_HEIGHT = 1.7  # MuJoCo draws a person, and a car, as an upright capsule this tall


def footprint(kind: str, radius: float | None = None) -> float:
    """A mover's footprint radius: its own, or its kind's."""
    return DEFAULT_RADIUS[kind] if radius is None else radius
