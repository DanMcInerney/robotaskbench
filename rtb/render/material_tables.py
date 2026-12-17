"""Single source of truth for layout-world architectural material tables (`rtb/render/material_tables.py`).

Linear RGB material definitions shared by `rtb/render/native_scene.py` and `rtb/blender/bl_build.py` so native
Filament PBR builds and offline Blender builds never drift on texture scale, box materials, or plain materials.
"""

from __future__ import annotations

TEX_SIZE_M: dict[str, float] = {
    "laminate_floor_02": 2.0,
    "herringbone_parquet": 2.0,
    "plank_flooring_02": 2.0,
    "interior_tiles": 1.2,
    "floor_tiles_06": 1.5,
    "white_plaster_02": 2.0,
    "beige_wall_001": 2.0,
    "ceiling_interior": 2.0,
    "marble_01": 1.0,
    "fabric_pattern_05": 0.6,
    "fabric_pattern_07": 0.8,
    "floral_jacquard": 0.8,
    "oak_veneer_01": 1.0,
    "kitchen_wood": 1.0,
    "concrete_floor_worn_001": 3.0,
    "anti_slip_concrete": 1.25,
    "painted_concrete": 2.0,
    "old_linoleum_flooring_01": 2.0,
    "painted_metal_shutter": 2.0,
}

BOX_MATERIAL: dict[str, str] = {
    "wall": "white_plaster_02",
    "door_wood": "oak_veneer_01",
    "cabinet": "kitchen_wood",
    "countertop": "marble_01",
    "shutter": "painted_metal_shutter",
}

PLAIN: dict[str, tuple[tuple[float, float, float], float, float]] = {
    "appliance": ((0.88, 0.88, 0.86), 0.25, 0.0),
    "ceramic": ((0.94, 0.94, 0.93), 0.08, 0.0),
    "ceramic_off": ((0.9, 0.9, 0.87), 0.2, 0.0),
    "cabinet_white": ((0.88, 0.88, 0.86), 0.45, 0.0),
    "steel": ((0.72, 0.72, 0.74), 0.25, 1.0),
    "frame": ((0.9, 0.9, 0.88), 0.4, 0.0),
    "ground": ((0.16, 0.22, 0.09), 0.95, 0.0),
    "plastic_dark": ((0.035, 0.035, 0.04), 0.45, 0.0),
    "plastic_red": ((0.42, 0.012, 0.01), 0.35, 0.0),
    "plastic_blue": ((0.012, 0.05, 0.42), 0.35, 0.0),
    "plastic_green": ((0.02, 0.25, 0.04), 0.35, 0.0),
    "glass_dark": ((0.04, 0.055, 0.075), 0.06, 0.25),
}
