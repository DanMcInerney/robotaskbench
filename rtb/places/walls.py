"""A place's walls. An edge two rooms share is one wall, and each room has its own side of it, in its own paint. An
opening is cut from every wall it sits on, and what stands in it is there once."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .schema import Opening, PlaceDefinition

ON_M = 0.02  # an opening's middle this far past a wall's face is still on it; two edges this close are one line
LEAST_M = 0.02  # no piece of wall is shorter


@dataclass(frozen=True)
class Wall:
    owner: str  # its room, or its own name
    index: int  # which of its room's edges it stands on
    a: np.ndarray
    along: np.ndarray  # a unit vector, from `a` to its other end
    length: float
    thickness: float
    aside: float  # how far its middle stands from the line, to the left of `along`
    base: float
    height: float
    cuts: tuple[tuple[float, float, Opening], ...] = ()  # from, to, what is cut there; from its start on

    @property
    def yaw(self) -> float:
        return math.atan2(self.along[1], self.along[0])

    @property
    def across(self) -> float:
        """The whole wall's thickness, the other room's side of it too."""
        return self.thickness + 2 * abs(self.aside)

    def at(self, s: float, aside: float = 0.0) -> tuple[float, float]:
        x, y = self.a + s * self.along + aside * np.array([-self.along[1], self.along[0]])
        return float(x), float(y)

    def solid(self) -> list[tuple[float, float]]:
        out, s = [], 0.0
        for lo, hi, _ in self.cuts:
            out.append((s, lo))
            s = max(s, hi)
        return [(lo, hi) for lo, hi in [*out, (s, self.length)] if hi - lo > LEAST_M]


def walls(place: PlaceDefinition) -> list[Wall]:
    out = []
    edges = [(room, i, np.array(v, float), np.array(room.vertices[(i + 1) % len(room.vertices)], float))
             for room in place.rooms if room.walls for i, v in enumerate(room.vertices)]
    for room, i, a, b in edges:
        if any(other is not room and _one_line(a, b, c, d) for other, _, c, d in edges):
            x, y = np.array(room.vertices, float).T
            inward = 1.0 if x @ np.roll(y, -1) > y @ np.roll(x, -1) else -1.0  # the room is on its outline's left
            out.append(_wall(place, room.name, i, a, b, room.wall_thickness_m / 2, inward * room.wall_thickness_m / 4,
                             room.floor_z, room.height_m))
        else:
            out.append(_wall(place, room.name, i, a, b, room.outer_wall_m or room.wall_thickness_m, 0.0, room.floor_z, room.height_m))
    out += [_wall(place, w.name, 0, np.array(w.start, float), np.array(w.end, float), w.thickness_m, 0.0, 0.0, w.height_m)
            for w in place.walls]
    cut = {id(op) for wall in out for _, _, op in wall.cuts}
    for op in place.openings:
        if id(op) not in cut:
            raise ValueError(f"the opening {op.name or ''} at {op.at} is on no wall of {place.name}")
    return out


def _wall(place, owner, index, a, b, thickness, aside, base, height) -> Wall:
    length = float(np.linalg.norm(b - a))
    along = (b - a) / length
    cuts = []
    for op in place.openings:
        s, off = (np.array(op.at) - a) @ along, (np.array(op.at) - a) @ np.array([-along[1], along[0]])
        lo, hi = max(0.0, s - op.width_m / 2), min(length, s + op.width_m / 2)
        if abs(off) <= thickness / 2 + abs(aside) + ON_M and hi - lo > LEAST_M:
            cuts.append((lo, hi, op))
    return Wall(owner, index, a, along, length, thickness, aside, base, height, tuple(sorted(cuts, key=lambda c: c[0])))


def _one_line(a, b, c, d) -> bool:
    """Whether the edges ab and cd lie on one line and overlap."""
    along = (b - a) / np.linalg.norm(b - a)
    off = [abs((p - a) @ np.array([-along[1], along[0]])) for p in (c, d)]
    s = sorted((p - a) @ along for p in (c, d))
    return max(off) < ON_M and min(s[1], float(np.linalg.norm(b - a))) - max(s[0], 0.0) > ON_M
