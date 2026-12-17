"""Unified physical material classes and pairwise tribology for RTB (`rtb/core/materials.py`).

Pure-Python (zero MuJoCo import) registry mapping visual PBR presets, layout floor/rug textures,
robot end-effectors/wheels/feet, and loose task objects to canonical physical material classes with
calibrated dry sliding, torsional, rolling, and contact-compliance parameters.

Design principles:
- **Pairwise realism**: real friction is a property of a *pair* of contacting materials, not a single
  body. Smooth stainless steel (`steel_smooth`) slips easily between 3D-printed PLA jaws
  (`pla_plastic`, μ ≈ 0.17, tiny torsional grip) yet holds firmly in compliant silicone/rubber jaws
  (`rubber_grip`, μ ≈ 0.68, ~7.5× higher torsional grip).
- **Minimal resource cost**: all parameters compile to native MuJoCo `<contact><pair>` entries and
  O(1) lookup tables, adding near-zero per-step runtime cost.
- Basic physics applies contact overrides only to explicitly specified materials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any


@dataclass(frozen=True)
class ContactParams:
    """Native MuJoCo contact pair parameters for two touching materials.

    - `mu_slide`: dry Coulomb sliding friction coefficient (both tangential axes).
    - `mu_torsion`: spinning/pivoting resistance about the contact normal (m-weighted in MuJoCo).
    - `mu_roll`: rolling resistance for cylindrical/spherical contacts (e.g. round handles, wheels).
    - `solref`: MuJoCo `(timeconst, dampratio)` controlling contact compliance (hard vs elastomer/rug).
    - `solimp`: MuJoCo `(dmin, dmax, width, midpoint, power)` constraint impedance.
    - `condim`: contact dimensionality (3 = sliding only, 4 = +torsion, 6 = +rolling).
    """

    mu_slide: float
    mu_torsion: float = 0.005
    mu_roll: float = 0.0005
    solref: tuple[float, float] = (0.01, 1.0)
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    condim: int = 6

    def mujoco_friction5(self, scale: float = 1.0) -> tuple[float, float, float, float, float]:
        """5-tuple `(slide1, slide2, torsion, roll1, roll2)` for MuJoCo `<pair friction=...>`."""
        s = max(0.01, float(self.mu_slide) * float(scale))
        t = max(1e-5, float(self.mu_torsion) * float(scale))
        r = max(1e-5, float(self.mu_roll) * float(scale))
        return (s, s, t, r, r)

    def mujoco_friction3(self, scale: float = 1.0) -> tuple[float, float, float]:
        """3-tuple `(slide, torsion, roll)` for MuJoCo geom-level `friction`."""
        s = max(0.01, float(self.mu_slide) * float(scale))
        t = max(1e-5, float(self.mu_torsion) * float(scale))
        r = max(1e-5, float(self.mu_roll) * float(scale))
        return (s, t, r)


@dataclass(frozen=True)
class MaterialSpec:
    """Intrinsic single-material properties used for fallback pairing, visual PBR, and compliance."""

    name: str
    default_mu: float          # dry friction against neutral matte surface
    torsion: float             # characteristic torsional factor
    roll: float                # characteristic rolling factor
    compliance_s: float        # solref timeconst contribution (s): 0.006 hard, 0.018 elastomer, 0.028 rug
    roughness: float           # PBR roughness [0..1]
    metallic: float            # PBR metallic [0..1]
    summary: str = ""


# Canonical physical material classes
MATERIALS: dict[str, MaterialSpec] = {
    "pla_plastic": MaterialSpec(
        "pla_plastic", 0.28, 0.003, 0.0006, 0.008, 0.38, 0.02,
        "Rigid 3D-printed PLA/PETG/ABS (SO-101 jaws, printed grippers)",
    ),
    "rubber_grip": MaterialSpec(
        "rubber_grip", 0.85, 0.018, 0.0040, 0.016, 0.82, 0.02,
        "High-friction silicone/elastomer gripper pads (B601, Stretch 3, Panda, ALOHA)",
    ),
    "rubber_tire": MaterialSpec(
        "rubber_tire", 0.80, 0.012, 0.0030, 0.014, 0.78, 0.02,
        "Vulcanized rubber drive tires and quadruped/biped feet",
    ),
    "omni_roller": MaterialSpec(
        "omni_roller", 0.50, 0.004, 0.0012, 0.010, 0.55, 0.03,
        "Hard TPU/nylon omniwheel rollers (LeKiwi 3-wheel holonomic base)",
    ),
    "steel_smooth": MaterialSpec(
        "steel_smooth", 0.24, 0.002, 0.0005, 0.007, 0.12, 0.94,
        "Polished stainless steel, chrome, smooth metal cutlery handles",
    ),
    "metal_brushed": MaterialSpec(
        "metal_brushed", 0.36, 0.004, 0.0008, 0.008, 0.28, 0.80,
        "Brushed/anodized/painted metal, tin cans, hardware",
    ),
    "ceramic_glossy": MaterialSpec(
        "ceramic_glossy", 0.30, 0.003, 0.0007, 0.008, 0.16, 0.05,
        "Glazed ceramic mugs/cups, glossy floor tiles, polished marble, glass",
    ),
    "wood": MaterialSpec(
        "wood", 0.45, 0.006, 0.0012, 0.010, 0.44, 0.02,
        "Finished hardwood/parquet/laminate floors, wooden tables and blocks",
    ),
    "cardboard": MaterialSpec(
        "cardboard", 0.48, 0.006, 0.0015, 0.012, 0.82, 0.00,
        "Corrugated cardboard cartons, parcels, kraft paper",
    ),
    "plastic_matte": MaterialSpec(
        "plastic_matte", 0.42, 0.005, 0.0010, 0.010, 0.46, 0.05,
        "Matte injection-molded plastic, totes, crates, trays, linoleum, epoxy floor",
    ),
    "fabric_rug": MaterialSpec(
        "fabric_rug", 0.78, 0.016, 0.0050, 0.026, 0.88, 0.00,
        "Woven area rugs, carpet, upholstery fabric (high grip + high rolling drag)",
    ),
    "concrete_asphalt": MaterialSpec(
        "concrete_asphalt", 0.72, 0.010, 0.0025, 0.009, 0.80, 0.00,
        "Concrete slabs, pavements, asphalt roads, brick, gravel",
    ),
}

MATERIAL_NAMES: frozenset[str] = frozenset(MATERIALS)


# Calibrated symmetric pairwise dry-friction table:
# (mat_a, mat_b) -> (mu_slide, mu_torsion, mu_roll)
# Keyed with sorted `(min(a, b), max(a, b))` for guaranteed symmetry.
_RAW_PAIRS: dict[tuple[str, str], tuple[float, float, float]] = {
    # --- 3D-printed PLA jaws (SO-101 / LeKiwi arm) ---
    ("pla_plastic", "steel_smooth"):     (0.17, 0.0020, 0.0005),  # slick metal cutlery vs printed PLA!
    ("pla_plastic", "ceramic_glossy"):   (0.20, 0.0025, 0.0006),  # glazed ceramic mug vs printed PLA
    ("pla_plastic", "metal_brushed"):    (0.25, 0.0032, 0.0008),  # tin can / brushed metal vs PLA
    ("pla_plastic", "pla_plastic"):      (0.24, 0.0030, 0.0006),
    ("pla_plastic", "plastic_matte"):    (0.30, 0.0040, 0.0008),  # matte blocks / totes vs PLA
    ("pla_plastic", "wood"):             (0.34, 0.0045, 0.0010),  # wooden block / handle vs PLA
    ("pla_plastic", "cardboard"):        (0.38, 0.0050, 0.0012),
    ("pla_plastic", "fabric_rug"):       (0.50, 0.0080, 0.0025),
    ("pla_plastic", "rubber_grip"):      (0.62, 0.0100, 0.0025),
    ("pla_plastic", "concrete_asphalt"): (0.42, 0.0050, 0.0012),

    # --- Compliant rubber / silicone gripper pads (B601, Stretch 3, Panda, ALOHA, G1) ---
    ("rubber_grip", "steel_smooth"):     (0.68, 0.0150, 0.0040),  # silicone pads grip smooth cutlery well!
    ("rubber_grip", "ceramic_glossy"):   (0.72, 0.0160, 0.0042),
    ("rubber_grip", "metal_brushed"):    (0.78, 0.0170, 0.0045),
    ("rubber_grip", "plastic_matte"):    (0.82, 0.0180, 0.0045),
    ("rubber_grip", "wood"):             (0.86, 0.0200, 0.0050),
    ("rubber_grip", "cardboard"):        (0.84, 0.0180, 0.0050),
    ("rubber_grip", "fabric_rug"):       (0.95, 0.0220, 0.0060),
    ("rubber_grip", "rubber_grip"):      (1.05, 0.0250, 0.0060),
    ("rubber_grip", "concrete_asphalt"): (0.95, 0.0200, 0.0050),

    # --- Rubber drive tires & quadruped/biped feet ---
    ("rubber_tire", "ceramic_glossy"):   (0.55, 0.0080, 0.0020),  # slick kitchen/bathroom tile
    ("rubber_tire", "wood"):             (0.74, 0.0110, 0.0025),  # hardwood / laminate floor
    ("rubber_tire", "plastic_matte"):    (0.66, 0.0100, 0.0022),  # linoleum / epoxy warehouse floor
    ("rubber_tire", "concrete_asphalt"): (0.90, 0.0140, 0.0030),  # asphalt / concrete pavement
    ("rubber_tire", "fabric_rug"):       (0.92, 0.0180, 0.0055),  # high grip on carpet/rug
    ("rubber_tire", "metal_brushed"):    (0.65, 0.0090, 0.0020),  # metal ramp / grating
    ("rubber_tire", "steel_smooth"):     (0.45, 0.0060, 0.0015),  # smooth wet/polished metal plate
    ("rubber_tire", "rubber_grip"):      (0.95, 0.0180, 0.0040),  # rubber docking mat

    # --- Hard TPU/nylon omniwheel rollers (LeKiwi) ---
    ("omni_roller", "ceramic_glossy"):   (0.32, 0.0030, 0.0008),  # noticeably slick on kitchen tile!
    ("omni_roller", "wood"):             (0.48, 0.0045, 0.0012),  # moderate grip on laminate/wood
    ("omni_roller", "plastic_matte"):    (0.44, 0.0040, 0.0010),  # linoleum / painted epoxy
    ("omni_roller", "concrete_asphalt"): (0.62, 0.0060, 0.0018),  # rough outdoor concrete/asphalt
    ("omni_roller", "fabric_rug"):       (0.72, 0.0090, 0.0035),  # plush rug grips but drags strongly
    ("omni_roller", "metal_brushed"):    (0.38, 0.0035, 0.0010),
    ("omni_roller", "steel_smooth"):     (0.24, 0.0025, 0.0006),
    ("omni_roller", "rubber_grip"):      (0.68, 0.0080, 0.0025),  # rubber docking mat

    # --- Loose objects on floors, countertops, tables, trays ---
    ("steel_smooth", "steel_smooth"):     (0.18, 0.0020, 0.0005),
    ("steel_smooth", "ceramic_glossy"):   (0.22, 0.0022, 0.0006),  # cutlery on ceramic/marble counter
    ("steel_smooth", "wood"):             (0.32, 0.0035, 0.0008),  # cutlery on wood dining table
    ("steel_smooth", "plastic_matte"):    (0.26, 0.0030, 0.0007),  # cutlery in plastic tray
    ("steel_smooth", "metal_brushed"):    (0.26, 0.0030, 0.0007),
    ("steel_smooth", "fabric_rug"):       (0.52, 0.0080, 0.0025),
    ("steel_smooth", "concrete_asphalt"): (0.42, 0.0050, 0.0012),

    ("metal_brushed", "ceramic_glossy"):   (0.28, 0.0035, 0.0008),  # tin can on glossy tile/marble
    ("metal_brushed", "wood"):             (0.38, 0.0050, 0.0012),
    ("metal_brushed", "plastic_matte"):    (0.34, 0.0045, 0.0010),
    ("metal_brushed", "metal_brushed"):    (0.36, 0.0045, 0.0010),
    ("metal_brushed", "fabric_rug"):       (0.60, 0.0100, 0.0030),
    ("metal_brushed", "concrete_asphalt"): (0.50, 0.0070, 0.0018),

    ("ceramic_glossy", "ceramic_glossy"):   (0.26, 0.0030, 0.0007),  # mug on glazed tile/marble
    ("ceramic_glossy", "wood"):             (0.36, 0.0045, 0.0010),  # mug on wood table/floor
    ("ceramic_glossy", "plastic_matte"):    (0.32, 0.0040, 0.0009),  # mug on plastic tray/linoleum
    ("ceramic_glossy", "fabric_rug"):       (0.62, 0.0110, 0.0032),  # mug on rug
    ("ceramic_glossy", "concrete_asphalt"): (0.52, 0.0070, 0.0018),

    ("cardboard", "ceramic_glossy"):   (0.32, 0.0040, 0.0010),  # box slides easily on kitchen tile
    ("cardboard", "wood"):             (0.42, 0.0055, 0.0014),  # box on hardwood/laminate
    ("cardboard", "plastic_matte"):    (0.38, 0.0050, 0.0012),  # box on linoleum/epoxy
    ("cardboard", "concrete_asphalt"): (0.56, 0.0080, 0.0020),  # box on concrete depot/street
    ("cardboard", "fabric_rug"):       (0.68, 0.0120, 0.0035),  # box resists pushing across carpet!
    ("cardboard", "cardboard"):        (0.48, 0.0060, 0.0015),

    ("wood", "wood"):             (0.40, 0.0055, 0.0012),
    ("wood", "plastic_matte"):    (0.36, 0.0050, 0.0010),
    ("wood", "fabric_rug"):       (0.65, 0.0120, 0.0035),
    ("wood", "concrete_asphalt"): (0.55, 0.0080, 0.0020),

    ("plastic_matte", "plastic_matte"):    (0.34, 0.0045, 0.0010),
    ("plastic_matte", "fabric_rug"):       (0.62, 0.0110, 0.0032),
    ("plastic_matte", "concrete_asphalt"): (0.52, 0.0070, 0.0018),
}

PAIR_TABLE: dict[tuple[str, str], tuple[float, float, float]] = {
    (a, b) if a <= b else (b, a): v for (a, b), v in _RAW_PAIRS.items()
}


# Rolling resistance coefficient `C_rr` (dimensionless: F_drag = C_rr * N) for wheel/roller on surface.
# Small hard omniwheel rollers sink into rugs/carpet far more than pneumatic/rubber tires.
_ROLLING_RESISTANCE: dict[tuple[str, str], float] = {
    ("omni_roller", "ceramic_glossy"):   0.012,
    ("omni_roller", "wood"):             0.016,
    ("omni_roller", "plastic_matte"):    0.018,
    ("omni_roller", "concrete_asphalt"): 0.028,
    ("omni_roller", "fabric_rug"):       0.075,  # small rollers plow into carpet pile!
    ("omni_roller", "rubber_grip"):      0.032,
    ("omni_roller", "metal_brushed"):    0.014,
    ("omni_roller", "steel_smooth"):     0.010,

    ("rubber_tire", "ceramic_glossy"):   0.010,
    ("rubber_tire", "wood"):             0.012,
    ("rubber_tire", "plastic_matte"):    0.014,
    ("rubber_tire", "concrete_asphalt"): 0.018,
    ("rubber_tire", "fabric_rug"):       0.045,
    ("rubber_tire", "rubber_grip"):      0.024,
    ("rubber_tire", "metal_brushed"):    0.012,
    ("rubber_tire", "steel_smooth"):     0.010,
}


# Mapping from every PBR preset in `rtb/places/pbr_materials.py` (48 presets) and every layout floor/rug
# texture in `rtb/kits/surfaces.py` and `worlds/*.yaml` to canonical physical material classes.
PRESET_TO_MATERIAL: dict[str, str] = {
    # Architectural floors & tiles
    "floor_tile":               "ceramic_glossy",
    "floor_tile_light":         "ceramic_glossy",
    "ceramic_tile":             "ceramic_glossy",
    "floor_tiles_06":           "ceramic_glossy",
    "floor_tiles_08":           "ceramic_glossy",
    "interior_tiles":           "ceramic_glossy",
    "marble":                   "ceramic_glossy",
    "marble_01":                "ceramic_glossy",
    "glossy_ceramic":           "ceramic_glossy",
    "glass_clear":              "ceramic_glossy",
    "glass_tinted":             "ceramic_glossy",
    "emissive_screen":          "ceramic_glossy",
    "led_panel":                "ceramic_glossy",

    # Wood & laminate
    "herringbone_oak":          "wood",
    "herringbone_parquet":      "wood",
    "wood_parquet":             "wood",
    "rectangular_parquet":      "wood",
    "wood_plank":               "wood",
    "plank_flooring_02":        "wood",
    "laminate_wood":            "wood",
    "laminate_floor_02":        "wood",
    "oak_wood":                 "wood",
    "oak_veneer_01":            "wood",
    "kitchen_wood":             "wood",
    "wood_trim":                "wood",
    "dark_walnut":              "wood",
    "walnut_wood":              "wood",

    # Plastic, linoleum, epoxy, vinyl, ESD mats
    "linoleum":                 "plastic_matte",
    "old_linoleum_flooring_01": "plastic_matte",
    "square_tile":              "plastic_matte",
    "square_floor":             "plastic_matte",
    "painted_concrete":         "plastic_matte",
    "esd_mat":                  "plastic_matte",
    "teal_mat":                 "rubber_grip",
    "ivory_resin":              "plastic_matte",
    "matte_plastic":            "plastic_matte",
    "safety_orange":            "plastic_matte",
    "safety_yellow":            "plastic_matte",

    # Rubber
    "rubber":                   "rubber_grip",

    # Metals
    "stainless_steel":          "steel_smooth",
    "chrome":                   "steel_smooth",
    "brushed_steel":            "metal_brushed",
    "dark_steel":               "metal_brushed",
    "anodized_black":           "metal_brushed",
    "painted_metal":            "metal_brushed",
    "corrugated_iron":          "metal_brushed",
    "metal_shutter":            "metal_brushed",
    "painted_metal_shutter":    "metal_brushed",

    # Fabrics & rugs
    "fabric_linen":             "fabric_rug",
    "linen_placemat":           "fabric_rug",
    "fabric_dark":              "fabric_rug",
    "fabric_pattern_05":        "fabric_rug",
    "fabric_pattern_07":        "fabric_rug",
    "floral_jacquard":          "fabric_rug",

    # Concrete, stone, plaster, outdoor terrain
    "slate_tile":               "concrete_asphalt",
    "concrete_worn":            "concrete_asphalt",
    "concrete_floor_worn_001":  "concrete_asphalt",
    "concrete_pavement":        "concrete_asphalt",
    "anti_slip_concrete":       "concrete_asphalt",
    "concrete_block":           "concrete_asphalt",
    "concrete_block_wall":      "concrete_asphalt",
    "asphalt":                  "concrete_asphalt",
    "clean_asphalt":            "concrete_asphalt",
    "gravel":                   "concrete_asphalt",
    "grass":                    "fabric_rug",       # compliant high-drag turf for wheels
    "brick":                    "concrete_asphalt",
    "red_bricks_04":            "concrete_asphalt",
    "white_stucco":             "concrete_asphalt",
    "white_plaster":            "concrete_asphalt",
    "stone_plaster":            "concrete_asphalt",
    "white_plaster_02":         "concrete_asphalt",
    "painted_plaster":          "concrete_asphalt",
    "painted_plaster_wall":     "concrete_asphalt",
    "clay_plaster":             "concrete_asphalt",
    "weathered_plaster":        "concrete_asphalt",
    "red_plaster_weathered":    "concrete_asphalt",
}

# Friendly aliases accepted in YAML `material:` fields
MATERIAL_ALIASES: dict[str, str] = {
    "pla": "pla_plastic",
    "petg": "pla_plastic",
    "abs": "pla_plastic",
    "3d_printed": "pla_plastic",
    "printed_plastic": "pla_plastic",
    "silicone": "rubber_grip",
    "rubber_pad": "rubber_grip",
    "tire": "rubber_tire",
    "omni": "omni_roller",
    "steel": "steel_smooth",
    "polished_steel": "steel_smooth",
    "cutlery": "steel_smooth",
    "metal": "metal_brushed",
    "aluminum": "metal_brushed",
    "tin": "metal_brushed",
    "ceramic": "ceramic_glossy",
    "porcelain": "ceramic_glossy",
    "tile": "ceramic_glossy",
    "glass": "ceramic_glossy",
    "plastic": "plastic_matte",
    "polymer": "plastic_matte",
    "rug": "fabric_rug",
    "carpet": "fabric_rug",
    "fabric": "fabric_rug",
    "concrete": "concrete_asphalt",
    "pavement": "concrete_asphalt",
    "road": "concrete_asphalt",
    "paper": "cardboard",
}


def resolve_material(name: str | None, *, default: str = "plastic_matte") -> str:
    """Resolve a canonical material class, alias, PBR preset name, or texture id to a `MATERIALS` key."""
    if not name:
        return default
    key = str(name).strip().lower()
    if key in MATERIALS:
        return key
    if key in MATERIAL_ALIASES:
        return MATERIAL_ALIASES[key]
    if key in PRESET_TO_MATERIAL:
        return PRESET_TO_MATERIAL[key]
    return default


def is_valid_material(name: str) -> bool:
    """Return True if `name` is a recognized canonical material class, alias, or PBR preset."""
    key = str(name).strip().lower()
    return key in MATERIALS or key in MATERIAL_ALIASES or key in PRESET_TO_MATERIAL


def valid_material_choices() -> list[str]:
    """Sorted list of canonical material classes (used in error messages and schemas)."""
    return sorted(MATERIALS)


def infer_object_material(name: str, shape: str = "box", explicit: str | None = None) -> str:
    """Infer the physical material class of a loose task object from explicit tag, shape, or name."""
    if explicit:
        return resolve_material(explicit)
    if shape in ("cutlery", "dinner_knife", "fork", "spoon", "knife"):
        return "steel_smooth"
    low = (name or "").lower()
    if any(k in low for k in ("spoon", "fork", "knife", "cutlery", "silverware", "spatula", "ladle", "tongs", "steel", "chrome", "scalpel")):
        return "steel_smooth"
    if shape == "cup" or any(k in low for k in ("cup", "mug", "plate", "bowl", "ceramic", "dish", "bottle", "vial", "glass", "jar")):
        return "ceramic_glossy"
    if any(k in low for k in ("tin", "can", "metal", "wrench", "bolt", "silver", "aluminum", "tool", "hammer", "pipe", "cylinder_metal")):
        return "metal_brushed"
    if any(k in low for k in ("carton", "parcel", "packet", "cardboard", "paper", "mail", "envelope", "box_cardboard")):
        return "cardboard"
    if any(k in low for k in ("wood", "plank", "board", "jenga")):
        return "wood"
    if any(k in low for k in ("rubber", "ball", "tire", "mat", "pad")):
        return "rubber_grip"
    if any(k in low for k in ("cloth", "towel", "sock", "shirt", "plush", "fabric", "pillow")):
        return "fabric_rug"
    return "plastic_matte"


def infer_surface_material(texture: Any, *, name: str = "", default: str = "wood") -> str:
    """Resolve a layout floor/rug/ground texture or Place surface/prop/floor name to a material class."""
    if isinstance(texture, str):
        key = texture.strip().lower()
        if key in MATERIALS or key in MATERIAL_ALIASES or key in PRESET_TO_MATERIAL:
            return resolve_material(key)
        if key.startswith("rgb:"):  # tactile paving / road paint on street
            return "concrete_asphalt"
    elif isinstance(texture, (list, tuple)):
        # Plain RGB mat/pad in layout worlds (e.g. docking `mat`)
        if "mat" in name.lower() or "pad" in name.lower():
            return "rubber_grip"
        return "plastic_matte"

    low = (name or "").lower()
    if any(k in low for k in ("rug", "carpet", "mat_fabric", "sofa", "bed", "cushion", "turf", "grass")):
        return "fabric_rug"
    if any(k in low for k in ("dock", "mat", "rubber")):
        return "rubber_grip"
    if any(k in low for k in ("tile", "ceramic", "marble", "granite", "quartz", "glass", "sink", "bathroom", "kitchen_counter")):
        return "ceramic_glossy"
    if any(k in low for k in ("asphalt", "road", "pavement", "concrete", "sidewalk", "curb", "gravel", "yard", "depot", "street", "ramp")):
        return "concrete_asphalt"
    if any(k in low for k in ("stainless", "chrome", "steel_table")):
        return "steel_smooth"
    if any(k in low for k in ("metal", "steel", "shelf", "rack", "cabinet_metal", "bench_metal", "workbench")):
        return "metal_brushed"
    if any(k in low for k in ("table", "desk", "wood", "counter", "oak", "parquet", "plank", "laminate", "dining")):
        return "wood"
    if any(k in low for k in ("tray", "bin", "tote", "crate", "esd", "linoleum", "plastic")):
        return "plastic_matte"
    return default


@lru_cache(maxsize=256)
def contact_pair(mat_a: str, mat_b: str, *, condim: int = 6) -> ContactParams:
    """Return calibrated MuJoCo `ContactParams` for contacting materials `mat_a` and `mat_b`.

    Symmetric: `contact_pair(a, b) == contact_pair(b, a)`. Falls back smoothly to geometric means
    of single-material properties for unlisted combinations.
    """
    a = resolve_material(mat_a)
    b = resolve_material(mat_b)
    sa, sb = MATERIALS[a], MATERIALS[b]
    key = (a, b) if a <= b else (b, a)
    if key in PAIR_TABLE:
        mu_s, mu_t, mu_r = PAIR_TABLE[key]
    else:
        mu_s = math.sqrt(sa.default_mu * sb.default_mu)
        mu_t = math.sqrt(sa.torsion * sb.torsion)
        mu_r = math.sqrt(sa.roll * sb.roll)
    # Softest material dominates contact compliance (elastomer pad or plush rug cushions hard steel)
    tc = max(sa.compliance_s, sb.compliance_s)
    # Slightly softer impedance width for compliant elastomer/fabric contacts so contact forces stay smooth
    if tc >= 0.015:
        solimp = (0.88, 0.95, 0.002, 0.5, 2.0)
    else:
        solimp = (0.90, 0.95, 0.001, 0.5, 2.0)
    return ContactParams(
        mu_slide=round(mu_s, 4),
        mu_torsion=round(mu_t, 5),
        mu_roll=round(mu_r, 5),
        solref=(round(tc, 4), 1.0),
        solimp=solimp,
        condim=condim,
    )


@lru_cache(maxsize=256)
def rolling_resistance(wheel_mat: str, surface_mat: str) -> float:
    """Dimensionless rolling-resistance coefficient `C_rr` (`F_drag = C_rr * N`) for a wheel on a surface."""
    w = resolve_material(wheel_mat, default="rubber_tire")
    s = resolve_material(surface_mat, default="wood")
    if (w, s) in _ROLLING_RESISTANCE:
        return _ROLLING_RESISTANCE[(w, s)]
    if s == "fabric_rug":
        return 0.06 if w == "omni_roller" else 0.045
    return 0.02 if w == "omni_roller" else 0.015


def material_pbr(material: str) -> tuple[float, float]:
    """Return `(roughness, metallic)` PBR visual parameters for a material class or alias."""
    spec = MATERIALS[resolve_material(material)]
    return (spec.roughness, spec.metallic)
