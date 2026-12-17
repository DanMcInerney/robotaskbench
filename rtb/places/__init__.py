"""Unified `MjSpec` Place format, derived navigation graphs, compiler, and importers."""

from __future__ import annotations

from .importers import (
    import_desk_photo,
    import_floorplan,
    import_heightmap,
    import_osm_street,
)
from .layout_fit import LayoutItem, LayoutSpec, LayoutSurface, fit_scene_layout
from .nav import arm_reach_envelope, derive_nav_graph
from .pbr_materials import MATERIAL_PRESETS, list_material_presets
from .schema import (
    HeightfieldSpec,
    LightSpec,
    PlaceDefinition,
    PolygonRoom,
    PropSpec,
    RampSpec,
    RandomizeSpec,
    RoadSegment,
    StairsSpec,
    SurfaceSpec,
    WallOpening,
    WindSpec,
    save_place_world,
    to_world_map_dict,
)

__all__ = [
    "HeightfieldSpec",
    "LayoutItem",
    "LayoutSpec",
    "LayoutSurface",
    "LightSpec",
    "MATERIAL_PRESETS",
    "PlaceDefinition",
    "PolygonRoom",
    "PropSpec",
    "RampSpec",
    "RandomizeSpec",
    "RoadSegment",
    "StairsSpec",
    "SurfaceSpec",
    "WallOpening",
    "WindSpec",
    "arm_reach_envelope",
    "derive_nav_graph",
    "fit_scene_layout",
    "import_desk_photo",
    "import_floorplan",
    "import_heightmap",
    "import_osm_street",
    "list_material_presets",
    "save_place_world",
    "to_world_map_dict",
]
