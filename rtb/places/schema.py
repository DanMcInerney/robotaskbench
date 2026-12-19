"""Unified `PlaceDefinition` schema (Phase 5.1).

Supports non-orthogonal polygon rooms (with wall openings), ramps, stairs, heightfields, road graphs,
tables/workbenches, static & articulated props, lighting, aerodynamic wind, optional 3DGS background
references, and deterministic per-seed randomization. Zero `mujoco` or `bpy` imports here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class WallOpening(BaseModel):
    """Doorway, pass-through archway, or architectural window cut into polygon edge `edge_index` (vertex i -> i+1)."""

    model_config = ConfigDict(extra="forbid")
    edge_index: int = Field(ge=0)
    offset_m: float | None = Field(default=None, ge=0.0)  # distance from edge start (default: midpoint)
    width_m: float = Field(default=1.1, gt=0.1)
    height_m: float = Field(default=2.1, gt=0.2)
    kind: Literal["doorway", "window"] = "doorway"
    sill_m: float = Field(default=0.0, ge=0.0)  # window sill height above floor_z (kind="window" only)
    panes: int = Field(default=3, ge=1, le=6)  # vertical window pane divisions (kind="window" only)
    trim: bool = False  # optional white architectural casing/mullion trim around doorways & windows
    name: str | None = None


class PolygonRoom(BaseModel):
    """Arbitrary 2D polygon room (orthogonal or non-orthogonal) with walls, floor, and optional openings."""

    model_config = ConfigDict(extra="forbid")
    name: str
    vertices: list[tuple[float, float]] = Field(min_length=3)
    height_m: float = Field(default=2.6, gt=0.2)
    wall_thickness_m: float = Field(default=0.12, gt=0.01)
    floor_z: float = 0.0
    openings: list[WallOpening] = Field(default_factory=list)
    wall_color: tuple[float, float, float, float] = (0.86, 0.85, 0.82, 1.0)
    floor_color: tuple[float, float, float, float] = (0.68, 0.62, 0.54, 1.0)
    wall_material: str | None = None
    floor_material: str | None = None
    baseboard: bool = False


class RampSpec(BaseModel):
    """Inclined ramp connecting `(start[0], start[1], z0)` to `(end[0], end[1], z1)`."""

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
    """Multi-step flight of stairs rising from `z0` at `start` to `z1` at `end`."""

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


class HeightfieldSpec(BaseModel):
    """Continuous elevation heightfield (`mjGEOM_HFIELD`) for outdoor / uneven terrain."""

    model_config = ConfigDict(extra="forbid")
    name: str = "terrain"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_xy: tuple[float, float] = (12.0, 12.0)  # total X and Y span in metres
    max_z: float = Field(default=0.6, gt=0.0)
    base_z: float = Field(default=0.05, gt=0.0)
    heights: list[list[float]] = Field(min_length=2)  # normalized [0, 1] rows x cols grid
    color: tuple[float, float, float, float] = (0.45, 0.52, 0.36, 1.0)
    material: str | None = None


class RoadSegment(BaseModel):
    """Polyline road segment (e.g. from OSM or street builder) with optional curbs & lane markings."""

    model_config = ConfigDict(extra="forbid")
    name: str
    points: list[tuple[float, float]] = Field(min_length=2)
    width_m: float = Field(default=4.2, gt=0.5)
    curb_height_m: float = Field(default=0.0, ge=0.0)
    surface_color: tuple[float, float, float, float] = (0.24, 0.25, 0.27, 1.0)
    curb_color: tuple[float, float, float, float] = (0.72, 0.72, 0.70, 1.0)
    lane_markings: bool = True
    material: str | None = None


class SurfaceSpec(BaseModel):
    """Elevated tabletop, desk, counter, or workbench surface."""

    model_config = ConfigDict(extra="forbid")
    name: str
    pos: tuple[float, float, float]  # top surface center (x, y, top_z)
    size: tuple[float, float, float]  # full width_x, depth_y, top_thickness_z
    legs: bool = True
    color: tuple[float, float, float, float] = (0.62, 0.48, 0.34, 1.0)
    tray_pos: tuple[float, float] | None = None  # optional relative (dx, dy) tray center on top
    tray_size: tuple[float, float] = (0.18, 0.18)
    material: str | None = None
    leg_material: str | None = None
    roughness: float | None = None
    metallic: float | None = None


ARTICULATED_KINDS: tuple[str, ...] = (
    "drawer_cabinet",
    "lidded_bin",
    "hinged_door",
    "push_button",
    "lever_switch",
    "turntable",
    "shuttle_track",
    "pendulum_cradle",
    "wave_deck",
)
DRIVEN_ARTICULATED_KINDS: tuple[str, ...] = (
    "turntable",
    "shuttle_track",
    "pendulum_cradle",
    "wave_deck",
)


class PropSpec(BaseModel):
    """Static obstacle, tabletop prop, visual-only clutter, Poly Haven / glTF 3D asset, curved cable/tube, or articulated fixture."""

    model_config = ConfigDict(extra="forbid")
    name: str
    kind: Literal[
        "box",
        "cylinder",
        "sphere",
        "capsule",
        "drawer_cabinet",
        "lidded_bin",
        "hinged_door",
        "push_button",
        "lever_switch",
        "turntable",
        "shuttle_track",
        "pendulum_cradle",
        "wave_deck",
        "mesh",
        "asset",
        "tube",
    ] = "box"
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    size: tuple[float, float, float] = (0.4, 0.4, 0.4)
    color: tuple[float, float, float, float] = (0.55, 0.45, 0.38, 1.0)
    asset: str | None = None  # Poly Haven model ID (e.g. `dining_chair_02`) or local `.glb`/`.gltf` path
    scale: float | tuple[float, float, float] | None = None  # uniform or XYZ scale multiplier for `asset`
    height_m: float | None = Field(default=None, gt=0.0)  # optional target height (m) for uniform `asset` scaling
    mesh_package: str | None = None
    corner_radius_m: float = Field(default=0.0, ge=0.0)  # rounded XY corners for mats, pads, boards, signs
    points: list[tuple[float, float, float]] | None = None  # world/local polyline control points for `kind: "tube"`
    radius_m: float = Field(default=0.004, gt=0.0)  # tube cross-section radius (m) for `kind: "tube"`
    movable: bool = False
    mass: float = 0.5
    affordances: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    material: str | None = None
    texture_file: str | None = None  # optional relative/absolute PNG/JPG image mapped 1:1 onto the prop
    roughness: float | None = None
    metallic: float | None = None
    emission: float = 0.0
    visual_only: bool = False
    tile_m: float | None = None


class LightSpec(BaseModel):
    """MuJoCo / Filament PBR scene light specification."""

    model_config = ConfigDict(extra="forbid")
    name: str = "sun"
    pos: tuple[float, float, float] = (4.0, 4.0, 6.0)
    dir: tuple[float, float, float] = (0.0, 0.0, -1.0)
    diffuse: tuple[float, float, float] = (0.85, 0.85, 0.82)
    specular: tuple[float, float, float] = (0.25, 0.25, 0.25)
    directional: bool = True
    castshadow: bool = False
    intensity: float | None = None
    bulbradius: float | None = None
    cutoff: float | None = None
    softness: float | None = None


class WindSpec(BaseModel):
    """Ambient aerodynamic wind applied natively via MuJoCo `<option wind=.../>`."""

    model_config = ConfigDict(extra="forbid")
    velocity_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    density: float = Field(default=1.2, gt=0.0)
    viscosity: float = Field(default=0.00002, ge=0.0)


class RandomizeSpec(BaseModel):
    """Per-seed deterministic randomization ranges (driven by `rng_stream(seed, 'place')`)."""

    model_config = ConfigDict(extra="forbid")
    prop_xy_m: float = Field(default=0.0, ge=0.0)
    prop_yaw_rad: float = Field(default=0.0, ge=0.0)
    light_jitter: float = Field(default=0.0, ge=0.0, le=0.5)
    wind_jitter_mps: float = Field(default=0.0, ge=0.0)
    friction_jitter: float = Field(default=0.0, ge=0.0, le=0.5)


class PlaceDefinition(BaseModel):
    """Unified Place manifest compilable directly into an `MjSpec` with derived spots, regions, and nav graph."""

    model_config = ConfigDict(extra="forbid")
    name: str
    size: tuple[float, float] = (12.0, 10.0)
    floor: bool = True
    floor_color: tuple[float, float, float, float] = (0.76, 0.75, 0.72, 1.0)
    floor_material: str | None = None
    outdoor: bool | None = None
    hdri: str | None = None
    sky_yaw_deg: float = 0.0
    lighting_preset: str | None = None  # dining_warm | daylight_room | studio_clean | workshop_industrial | hospital_clean | evening_cozy | outdoor_sun | outdoor_overcast
    ceiling: bool = False
    exposure: float | None = None
    rooms: list[PolygonRoom] = Field(default_factory=list)
    ramps: list[RampSpec] = Field(default_factory=list)
    stairs: list[StairsSpec] = Field(default_factory=list)
    heightfields: list[HeightfieldSpec] = Field(default_factory=list)
    roads: list[RoadSegment] = Field(default_factory=list)
    surfaces: list[SurfaceSpec] = Field(default_factory=list)
    props: list[PropSpec] = Field(default_factory=list)
    lights: list[LightSpec] = Field(default_factory=list)
    wind: WindSpec | None = None
    randomize: RandomizeSpec | None = None
    spots: dict[str, tuple[float, float] | tuple[float, float, float]] = Field(default_factory=dict)
    regions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    edges: list[tuple[str, str]] = Field(default_factory=list)
    stations: dict[str, dict[str, Any]] = Field(default_factory=dict)


def to_world_map_dict(place: PlaceDefinition) -> dict[str, Any]:
    """Convert a `PlaceDefinition` into an RTB `WorldMap`-compatible YAML dictionary (auto-deriving nav graph)."""
    from .nav import derive_nav_graph

    derived = derive_nav_graph(place)
    spots: dict[str, list[float]] = {k: list(v) for k, v in derived["spots"].items()}
    for k, v in place.spots.items():
        spots[k] = [float(x) for x in v]

    # Stations automatically inject their mount name and `<station>_<place>` spots in `WorldMap.load`.
    # Drop any overlapping keys from top-level `spots` (and edges referencing dropped keys) so `save_place_world`
    # never emits a world YAML that fails `WorldMap.load` with a duplicate-spot error.
    station_reserved: set[str] = set()
    for st_name, st_cfg in (place.stations or {}).items():
        station_reserved.add(st_name)
        for pk in (st_cfg.get("places") or {}):
            station_reserved.add(f"{st_name}_{pk}")
    for k in station_reserved:
        spots.pop(k, None)

    regions: dict[str, dict[str, Any]] = dict(derived["regions"])
    for k, v in place.regions.items():
        regions[k] = dict(v)
    for st_name, st_cfg in (place.stations or {}).items():
        if st_cfg.get("tray") is not None:
            regions.pop(f"{st_name}_tray", None)

    edge_set: set[tuple[str, str]] = set()
    edges: list[list[str]] = []
    for a, b in [*derived["edges"], *place.edges]:
        if a == b or a not in spots or b not in spots:
            continue
        key = (a, b) if a < b else (b, a)
        if key not in edge_set:
            edge_set.add(key)
            edges.append([a, b])

    out: dict[str, Any] = {
        "name": place.name,
        "spots": spots,
        "regions": regions,
        "edges": edges,
        "place": place.model_dump(mode="json"),
    }
    if place.stations:
        out["stations"] = dict(place.stations)
    return out


def save_place_world(place: PlaceDefinition, out_yaml: str | Path) -> Path:
    """Serialize `place` as a ready-to-run RTB world YAML file (`WorldMap.load(out_yaml)` works directly)."""
    path = Path(out_yaml)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = to_world_map_dict(place)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path
