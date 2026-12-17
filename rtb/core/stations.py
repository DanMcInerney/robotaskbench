"""Stations: where a robot bolted to the world works, as a world's map file gives them.

A world's map file (worlds/<name>.yaml) may give a top-level `stations:` section, which the map keeps as it is
(`WorldMap.extra`) and reads here (`stations_in`). A station is where a robot that never moves is bolted to a piece of
the world's furniture (an arm on the house's dining table, a desk in the office, a cafe table on the street, a work
shelf in the depot), with what lies around it. Its key names it, and:
- `robots` are the kits that may be bolted there, one a case (the reBot B601-DM and the SO-101 at each of today's), the
  first the one a chain's short form puts there; `mount` (x, y) is where the base's centre sits, and `yaw` (degrees) the
  way it faces; `surface` is the height of the work surface it and its things stand on (m);
- `boxes` are what the station adds to the world, drawn and felt, in its own cases alone (rtb/mujoco/stations.py):
  its work board, whose top is the surface (the furniture's collision hull lies a few centimetres under or over the
  top the camera draws, and the board covers both), and the depot's shelf unit itself;
- `places` are where its things may lie, (x, y) on the surface; `unseen` names those its camera does not see from the
  robot's rest pose, where a Find's thing lies (tests/test_stations.py holds the list to each robot's camera: the
  B601's sit-down pose sees the others, and no robot's camera sees any place at power-on);
- `tray` is the inside of the tray a Place puts a thing in, (x0, y0, x1, y1) on the surface: an 8 mm plate with rims
  3 cm high (`tray_boxes`, drawn and felt as the boxes are). The board and the tray are the robot's to touch, as the
  floor is a wheeled robot's: its touch of them is no bump (`worked`);
- `things` are the loose things a task there can name, each with its `say` and its `object` (an ObjectSpec's fields
  but `name` and `at`), which may lie at any of its places.

The map has a spot of the station's name at its mount, at the surface's height, and one for each place, named
`<station>_<place>`, at that height too, and the region `<station>_tray` (`map_names`): off the robots' graph, as every
spot with a height is, and after the map's own, so no lookup of the floor's finds them first. A case whose solver
spawns at a station's spot is that station's (`station_of`): it runs one of that station's robots alone
(rtb/core/pairs.py), whose tasks are the station's blocks (rtb/core/station_blocks.py's `STATION_BLOCKS`), composed by
`compose.expand`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

TRAY_PLATE_M = 0.008  # the tray's plate: a thing on it rests this far above the surface
TRAY_RIM_M = (0.004, 0.03)  # its rims' thickness, and their height above the surface
TRAY_RGBA = (0.16, 0.33, 0.62, 1.0)  # a blue tray, plate and rims
TRAY_TOP_M = 0.1  # the tray's region reaches this far above the surface


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Box(_Strict):
    """A box the station adds to the world: its centre and half sizes (m), and its colour."""

    pos: tuple[float, float, float]
    half: tuple[float, float, float]
    rgba: tuple[float, float, float, float] = (0.2, 0.2, 0.22, 1.0)


class StationThing(_Strict):
    """A loose thing a task at the station names: as a sentence says it, and its body."""

    say: str
    object: dict[str, Any]

    @model_validator(mode="after")
    def _a_body_of_its_own(self):
        if {"name", "at"} & set(self.object):
            raise ValueError("a station's thing gives its body alone: its name is its key, and it lies at the "
                             "station's places")
        return self


class Station(_Strict):
    """One station (the module's text)."""

    say: str  # as a sentence names where it is: "the dining table"
    robots: list[str] = Field(min_length=1)
    mount: tuple[float, float]
    yaw: float  # degrees
    surface: float = Field(gt=0)
    boxes: dict[str, Box] = {}
    places: dict[str, tuple[float, float]] = Field(default_factory=dict)
    unseen: list[str] = []
    tray: tuple[float, float, float, float] | None = None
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
        """The map's spot of the station `name`'s place `key`."""
        return f"{name}_{key}"

    def tray_region(self, name: str) -> str:
        return f"{name}_tray"

    def unseen_spots(self, name: str) -> list[str]:
        return [self.place_spot(k, name) for k in self.unseen]

    def place_spots(self, name: str) -> list[str]:
        return [self.place_spot(k, name) for k in self.places]


def stations_in(world) -> dict[str, Station]:
    """The world's stations by name, validated; none for a world that gives none."""
    raw = world.extra.get("stations") or {}
    out = {}
    for name, entry in raw.items():
        try:
            out[name] = Station.model_validate(entry)
        except ValidationError as e:
            raise ValueError(f"world {world.name}: station {name}: {e}") from None
    return out


def map_names(name: str, station: Station) -> tuple[dict[str, np.ndarray], dict[str, tuple]]:
    """What the station adds to its world's map: its spots (the mount's and each place's, at the surface's height),
    and its tray's region (when the station has a tray), as (min, max) with heights."""
    z = float(station.surface)
    spots = {name: np.array([*station.mount, z], dtype=float)}
    spots |= {station.place_spot(k, name): np.array([*p, z], dtype=float) for k, p in station.places.items()}
    regions: dict[str, tuple] = {}
    if station.tray is not None:
        x0, y0, x1, y1 = station.tray
        regions[station.tray_region(name)] = ((x0, y0, z), (x1, y1, z + TRAY_TOP_M))
    return spots, regions


def station_at(world, spot: str | None) -> tuple[str, Station] | None:
    """The station whose mount is the spot `spot` of the world, by name, or None."""
    stations = stations_in(world)
    return (spot, stations[spot]) if spot in stations else None


def station_of(case, world) -> tuple[str, Station] | None:
    """The station the case's solver works at: the one at its spawn spot, or None for a case on the floor, as a
    match's always is (its two solvers are robots of the floor, and a station has one robot)."""
    if case.match is not None:
        return None
    if getattr(case, "roster", None) is not None and len(case.solver_entities) > 1:
        found = stations_of(case, world)
        return found[0] if found else None
    return station_at(world, case.robot.spawn)


def stations_of(case, world) -> list[tuple[str, Station]]:
    """Every unique station spawned at by any robot in `case` (0 for floor cases, 1 for station cases, or >=1 for
    heterogeneous rosters that combine bolted station arms with floor/air robots)."""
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
    """Every box the station adds to the world, by label: its own `boxes`, then the tray's (`tray_0` its plate, then
    its rims)."""
    return {**station.boxes, **{f"tray_{i}": box for i, box in enumerate(tray_boxes(station))}}


def worked(station: Station) -> set[str]:
    """The labels of the boxes the station's robot works on (`all_boxes`): its board, each box whose top is the
    surface, and the tray. An arm picking a thing off the board, or letting one go in the tray, touches them as a
    wheel touches the floor, so its touch of them is no bump (rtb/mujoco/contacts.py; rtb/core/safety.py); the
    depot's posts and lower shelf, beneath the board, are furniture."""
    board = {label for label, b in station.boxes.items() if abs(b.pos[2] + b.half[2] - station.surface) < 1e-4}
    return board | {label for label in all_boxes(station) if label.startswith("tray_")}


def tray_boxes(station: Station) -> list[Box]:
    """The tray's plate and its four rims, around the inside `tray`, on the surface (empty when `tray` is None)."""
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
    """The way the station's robot faces, in radians."""
    return math.radians(station.yaw)
