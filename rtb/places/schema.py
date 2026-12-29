"""A world's `place:` block: rooms and walls, ramps, stairs and ground, tables, props, light and wind."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..core import yamlfile

TURN = 2 * math.pi


class Opening(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    at: tuple[float, float]  # the middle of it, on the wall
    width_m: float = Field(default=1.1, gt=0.1)
    height_m: float = Field(default=2.1, gt=0.2)  # its top; as high as the wall: a gap in it
    sill_m: float = Field(default=0.0, ge=0.0)  # above the floor: a window
    fill: str | None = None  # what closes it: a door's leaf, a shutter, a window's panes (default: daylight)
    frame: str | None = None  # its casing's material; a window has one, of `wood_trim` unless this names another
    panes: int = Field(default=3, ge=1, le=6)  # a window's, side by side


class WallSpec(BaseModel):
    """A wall that is no room's: a shop's front, a fence, a hoarding."""

    model_config = ConfigDict(extra="forbid")
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    height_m: float = Field(default=2.6, gt=0.2)
    thickness_m: float = Field(default=0.12, gt=0.01)
    color: tuple[float, float, float, float] = (0.86, 0.85, 0.82, 1.0)
    material: str | None = None
    posts_m: float | None = Field(default=None, gt=0.2)  # a post at each end and about every this far, of its material


class PolygonRoom(BaseModel):
    """A room by its outline: its floor, and walls on the outline."""

    model_config = ConfigDict(extra="forbid")
    name: str
    vertices: list[tuple[float, float]] = Field(min_length=3)
    height_m: float = Field(default=2.6, gt=0.2)
    walls: bool = True  # False: an area with none, such as a pavement
    wall_thickness_m: float = Field(default=0.12, gt=0.01)
    outer_wall_m: float | None = Field(default=None, gt=0.01)  # thickness of the walls no other room shares
    floor_z: float = 0.0
    wall_color: tuple[float, float, float, float] = (0.86, 0.85, 0.82, 1.0)
    floor_color: tuple[float, float, float, float] = (0.68, 0.62, 0.54, 1.0)
    wall_material: str | None = None
    floor_material: str | None = None
    baseboard: bool = False


class RampSpec(BaseModel):
    """From `start` at the height `z0` to `end` at `z1`."""

    model_config = ConfigDict(extra="forbid")
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    width_m: float = Field(default=1.4, gt=0.1)
    z0: float = 0.0
    z1: float = 0.4
    thickness_m: float = Field(default=0.08, gt=0.01)
    color: tuple[float, float, float, float] = (0.58, 0.60, 0.62, 1.0)
    material: str | None = None


class StairsSpec(BaseModel):
    """From `start` at the height `z0` to `end` at `z1`. Written from the top down, they are turned to start at their foot,
    from which they are built."""

    model_config = ConfigDict(extra="forbid")
    name: str
    start: tuple[float, float]
    end: tuple[float, float]
    width_m: float = Field(default=1.2, gt=0.1)
    z0: float = 0.0
    z1: float = 0.6
    steps: int = Field(default=4, ge=2, le=40)
    color: tuple[float, float, float, float] = (0.55, 0.52, 0.48, 1.0)
    material: str | None = None

    @model_validator(mode="after")
    def _from_its_foot(self) -> StairsSpec:
        if self.z1 < self.z0:
            self.start, self.end, self.z0, self.z1 = self.end, self.start, self.z1, self.z0
        return self


class HeightfieldSpec(BaseModel):
    """Uneven ground outdoors."""

    model_config = ConfigDict(extra="forbid")
    name: str = "terrain"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_xy: tuple[float, float] = (12.0, 12.0)  # total X and Y span in metres
    max_z: float = Field(default=0.6, gt=0.0)
    base_z: float = Field(default=0.05, gt=0.0)
    heights: list[list[float]] = Field(min_length=2)  # rows x cols
    color: tuple[float, float, float, float] = (0.45, 0.52, 0.36, 1.0)
    material: str | None = None

    def shares(self) -> np.ndarray:
        """Its heights as shares of `max_z`: as given where all are between 0 and 1, else stretched to that."""
        grid = np.asarray(self.heights, dtype=float)
        return grid if grid.min() >= 0 and grid.max() <= 1 else (grid - grid.min()) / max(np.ptp(grid), 1e-6)


class SurfaceSpec(BaseModel):
    """A table's, desk's or counter's top."""

    model_config = ConfigDict(extra="forbid")
    name: str
    pos: tuple[float, float, float]  # the middle of its top
    size: tuple[float, float, float]  # its width in x, depth in y and the top's thickness
    legs: bool = True
    color: tuple[float, float, float, float] = (0.62, 0.48, 0.34, 1.0)
    material: str | None = None
    leg_material: str | None = None
    roughness: float | None = None
    metallic: float | None = None


DRIVEN_KINDS = ("turntable", "shuttle_track", "pendulum_cradle", "wave_deck")  # by a motor (rtb/mujoco/driven.py)
ARTICULATED_KINDS = ("drawer_cabinet", "lidded_bin", "hinged_door", "push_button", "lever_switch", *DRIVEN_KINDS)


class PropSpec(BaseModel):
    """A thing that stands in the world: a plain shape, a 3D model (`asset`), a cable, or furniture with moving parts
    (rtb/objects/articulated.py). `pos` is the middle of its bottom."""

    model_config = ConfigDict(extra="forbid")
    name: str
    kind: Literal["box", "cylinder", "sphere", "capsule", "tube", *ARTICULATED_KINDS] = "box"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = Field(default=0.0, ge=-TURN, le=TURN)  # radians: more than a turn was written in degrees
    size: tuple[float, float, float] = (0.4, 0.4, 0.4)
    color: tuple[float, float, float, float] = (0.55, 0.45, 0.38, 1.0)
    asset: str | None = None  # a 3D model in place of `kind`: one of Poly Haven's, or a file beside the world
    scale: float | tuple[float, float, float] | None = None  # the model's; or `height_m`; or `size`; or as it is
    height_m: float | None = Field(default=None, gt=0.0)
    corner_radius_m: float = Field(default=0.0, ge=0.0)  # a box's upright edges, rounded: a mat, a sign
    points: list[tuple[float, float, float]] | None = None  # a tube's way, from `pos`
    radius_m: float = Field(default=0.004, gt=0.0)  # and its radius
    movable: bool = False
    mass: float = 0.5
    params: dict[str, Any] = Field(default_factory=dict)  # of furniture with moving parts
    material: str | None = None  # of rtb/core/materials.yaml: its grip and its look
    texture_file: str | None = None  # a picture across a box
    text: str | None = None  # a sign: a box with this written across its faces, in `ink` on `color`
    ink: tuple[float, float, float] = (0.05, 0.05, 0.06)
    roughness: float | None = None
    metallic: float | None = None
    emission: float = 0.0
    visual_only: bool = False  # nothing touches it
    tile_m: float | None = None


class LightSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    pos: tuple[float, float, float]
    dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    diffuse: tuple[float, float, float] = (0.85, 0.85, 0.82)
    intensity: float | None = None
    bulbradius: float | None = None
    cutoff: float = 80.0
    softness: float = 0.52


class WindSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    density: float = Field(default=1.2, gt=0.0)
    viscosity: float = Field(default=0.00002, ge=0.0)


class RandomizeSpec(BaseModel):
    """How far each seed moves and turns the props, and changes the light and the wind."""

    model_config = ConfigDict(extra="forbid")
    prop_xy_m: float = Field(default=0.0, ge=0.0)
    prop_yaw_rad: float = Field(default=0.0, ge=0.0)
    light_jitter: float = Field(default=0.0, ge=0.0, le=0.5)
    wind_jitter_mps: float = Field(default=0.0, ge=0.0)


class Stand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    at: tuple[float, float]
    yaw: float = Field(default=0.0, ge=-TURN, le=TURN)
    spot: str  # the map's spot beside it


class Choice(BaseModel):
    """A thing the seed puts at one of several places. The map gets a spot and a region of its name there."""

    model_config = ConfigDict(extra="forbid")
    stands: list[Stand] = Field(min_length=1)
    near_m: float = Field(default=1.5, gt=0.0)  # its region reaches this far around it
    props: list[PropSpec] = Field(min_length=1)  # what it is made of, placed from its own middle


class PlaceDefinition(BaseModel):

    model_config = ConfigDict(extra="forbid")
    name: str
    size: tuple[float, float] = (12.0, 10.0)
    floor_color: tuple[float, float, float, float] = (0.76, 0.75, 0.72, 1.0)
    floor_material: str | None = None
    outdoor: bool = False
    hdri: str | None = None  # a sky: a .hdr file beside the world, or one of Poly Haven's
    lighting_preset: str | None = None  # of rtb/places/lights/presets.yaml
    ceiling: bool = False  # over the rooms, as high as the highest; a view from above leaves it out
    rooms: list[PolygonRoom] = Field(default_factory=list)
    walls: list[WallSpec] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    ramps: list[RampSpec] = Field(default_factory=list)
    stairs: list[StairsSpec] = Field(default_factory=list)
    heightfields: list[HeightfieldSpec] = Field(default_factory=list)
    surfaces: list[SurfaceSpec] = Field(default_factory=list)
    props: list[PropSpec] = Field(default_factory=list)
    choices: dict[str, Choice] = Field(default_factory=dict)
    lights: list[LightSpec] = Field(default_factory=list)
    wind: WindSpec | None = None
    randomize: RandomizeSpec | None = None
    spots: dict[str, tuple[float, float] | tuple[float, float, float]] = Field(default_factory=dict)
    regions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    edges: list[tuple[str, str]] = Field(default_factory=list)
    stations: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _rooms_own_their_regions(self):
        """A room's region is its outline. One typed beside it can stop short of the walls, and then a robot inside the
        room is judged outside."""
        if typed := sorted({r.name for r in self.rooms} & set(self.regions)):
            raise ValueError(f"place {self.name}: regions names the room{'s' * (len(typed) > 1)} {', '.join(typed)}: leave "
                             "it out, since a room's region is its outline, or call a smaller area something else")
        return self


def save_place_world(place: PlaceDefinition, path: str | Path) -> Path:
    """Writes the world's file: `place`, and the map its shapes give with what `place` itself adds to it."""
    from .nav import derive_nav_graph

    found = derive_nav_graph(place)
    trays = {f"{name}_tray" for name, station in place.stations.items() if station.get("tray")}
    taken = trays | {n for name, station in place.stations.items() for n in (name, *(f"{name}_{at}" for at in station.get("places") or ()))}  # by the stations
    spots = {k: v for k, v in {**found["spots"], **place.spots}.items() if k not in taken}
    edges = {tuple(sorted(edge)): edge for edge in [*found["edges"], *place.edges] if edge[0] != edge[1] and {*edge} <= {*spots}}
    data = {"name": place.name, "spots": spots, "regions": {k: v for k, v in {**found["regions"], **place.regions}.items() if k not in trays},
            "edges": list(edges.values()), "place": place.model_dump(exclude_defaults=True, exclude={"spots", "regions", "edges", "stations"}),
            **({"stations": place.stations} if place.stations else {})}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yamlfile.dump(json.loads(json.dumps(data))), encoding="utf-8")
    return path
