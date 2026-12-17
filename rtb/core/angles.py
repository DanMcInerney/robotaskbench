"""Angles: wrapping a heading into the half-open range [-pi, pi)."""

from __future__ import annotations

import math


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi
