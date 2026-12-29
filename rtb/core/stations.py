"""Stations: where a robot that never moves is bolted to a world's furniture, from the `stations:` of the world's map.

The map gets a spot of the station's name at its mount and one for each place, `<station>_<place>`, all at the surface's
height, and the region `<station>_tray`. A case whose solver spawns at the mount's spot is that station's.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..exits import labelled

TRAY_PLATE_M = 0.008  # a thing in the tray rests this far above the surface
TRAY_RIM_M = (0.004, 0.03)  # the rims' thickness, and their height above the surface
TRAY_RGBA = (0.16, 0.33, 0.62, 1.0)
TRAY_TOP_M = 0.1  # how far above the surface the tray's region reaches


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Box(_Strict):
    """A box that the station adds to the world in its own cases: its centre, its half sizes (m) and its colour."""

    pos: tuple[float, float, float]
    half: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.2, 0.2, 0.22, 1.0)


class StationThing(_Strict):
    """A loose thing that a task at the station can name."""

    say: str  # as a sentence says it
    object: dict[str, Any]  # an ObjectSpec's fields but `name` and `at`

    @model_validator(mode="after")
    def _a_body_of_its_own(self):
        if {"name", "at"} & set(self.object):
            raise ValueError("a station's thing gives its body alone: its name is its key, and it lies at the "
                             "station's places")
        return self


class Station(_Strict):
    """A station. The board's top is the surface, a little over the furniture's own, whose collision hull is not quite
    where its drawn top is."""

    say: str  # as a sentence says it: "the dining table"
    robots: list[str] = Field(min_length=1)  # the kits that can be bolted here, one a case; a chain takes the first
    mount: tuple[float, float]  # (x, y) of the base's centre
    yaw: float  # degrees: the way it faces
    surface: float = Field(gt=0)  # the height that it and its things stand on (m)
    boxes: dict[str, Box] = {}  # the work board, and what else stands there
    places: dict[str, tuple[float, float]] = Field(default_factory=dict)  # where a thing may lie, (x, y) on the surface
    unseen: list[str] = []  # the places that the camera doesn't see from the robot's rest pose
    tray: tuple[float, float, float, float] | None = None  # its inside, (x0, y0, x1, y1)
    things: dict[str, StationThing] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _names_hold_together(self):
        unknown = sorted(set(self.unseen) - set(self.places))
        if unknown:
            raise ValueError(f"`unseen` names no place {', '.join(unknown)}; the places are {', '.join(self.places)}")
        if self.tray is not None:
            x0, y0, x1, y1 = self.tray
            if not (x0 < x1 and y0 < y1):
                raise ValueError(f"the tray is (x0, y0, x1, y1) with x0 < x1 and y0 < y1, not {self.tray}")
        return self

    def place_spot(self, key: str, name: str) -> str:
        return f"{name}_{key}"

    def tray_region(self, name: str) -> str:
        return f"{name}_tray"

    def unseen_spots(self, name: str) -> list[str]:
        return [self.place_spot(k, name) for k in self.unseen]

    def place_spots(self, name: str) -> list[str]:
        return [self.place_spot(k, name) for k in self.places]


def stations_in(world) -> dict[str, Station]:
    raw = world.extra.get("stations") or {}
    out = {}
    for name, entry in raw.items():
        with labelled(f"world {world.name}: station {name}"):
            out[name] = Station.model_validate(entry)
    return out


def map_names(name: str, station: Station) -> tuple[dict[str, np.ndarray], dict[str, tuple]]:
    """The spots and the tray's region that the station adds to its world's map."""
    z = float(station.surface)
    spots = {name: np.array([*station.mount, z], dtype=float)}
    spots |= {station.place_spot(k, name): np.array([*p, z], dtype=float) for k, p in station.places.items()}
    regions: dict[str, tuple] = {}
    if station.tray is not None:
        x0, y0, x1, y1 = station.tray
        regions[station.tray_region(name)] = ((x0, y0, z), (x1, y1, z + TRAY_TOP_M))
    return spots, regions


def station_at(world, spot: str | None) -> tuple[str, Station] | None:
    """The station whose mount is this spot, with its name."""
    stations = stations_in(world)
    return (spot, stations[spot]) if spot in stations else None


def station_of(case, world) -> tuple[str, Station] | None:
    """The station that the case's solver works at; None on the floor. Of a team, ask each side (`Case.sides`)."""
    if case.match is not None:
        return None
    return station_at(world, case.robot.spawn)


def stations_of(case, world) -> list[tuple[str, Station]]:
    if case.match is not None:
        return []
    seen: set[str] = set()
    out: list[tuple[str, Station]] = []
    for r in case.robots:
        found = station_at(world, r.spawn)
        if found is not None and found[0] not in seen:
            seen.add(found[0])
            out.append(found)
    return out


def all_boxes(station: Station) -> dict[str, Box]:
    """Every box that the station adds to the world, by its label: `boxes`, then the tray's, whose plate is `tray_0`."""
    return {**station.boxes, **{f"tray_{i}": box for i, box in enumerate(tray_boxes(station))}}


def worked(station: Station) -> set[str]:
    """The labels of the robot's board and tray, which it touches as a wheel touches the floor, so that is no bump."""
    board = {label for label, b in station.boxes.items() if abs(b.pos[2] + b.half[2] - station.surface) < 1e-4}
    return board | {label for label in all_boxes(station) if label.startswith("tray_")}


def tray_boxes(station: Station) -> list[Box]:
    if station.tray is None:
        return []
    x0, y0, x1, y1 = station.tray
    t, h = TRAY_RIM_M
    z = float(station.surface)
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + t, (y1 - y0) / 2 + t
    plate = Box(pos=(cx, cy, z + TRAY_PLATE_M / 2), half=(hx, hy, TRAY_PLATE_M / 2), rgba=TRAY_RGBA)
    rims = [Box(pos=(cx + sx * (hx - t / 2), cy, z + h / 2), half=(t / 2, hy, h / 2), rgba=TRAY_RGBA) for sx in (-1, 1)]
    rims += [Box(pos=(cx, cy + sy * (hy - t / 2), z + h / 2), half=(hx - t, t / 2, h / 2), rgba=TRAY_RGBA)
             for sy in (-1, 1)]
    return [plate, *rims]


def heading(station: Station) -> float:
    return math.radians(station.yaw)
