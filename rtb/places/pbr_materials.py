"""Generalizable PBR Material Library & Filament Lighting for `Place` Worlds (`rtb/places/pbr_materials.py`).

Provides:
1. **`MATERIAL_PRESETS` (34 curated PBR presets)**:
   - Textured presets backed by RTB's local Poly Haven CC0 cache (512 px sRGB Albedo + 512 px linear Normal +
     512 px linear packed ORM `[AO, Roughness, Metallic]`, zero network calls, crisp solid-PBR fallback when offline).
   - Calibrated solid PBR presets (`brushed_steel`, `stainless_steel`, `chrome`, `anodized_black`, `esd_mat`,
     `glossy_ceramic`, `matte_plastic`, `painted_metal`, `glass_clear`, `glass_tinted`, `rubber`, `safety_orange`,
     `safety_yellow`, `emissive_screen`, `led_panel`, `wood_trim`, `grass`, `gravel`).
2. **Universal semantic inference**: when a user or coding agent omits `material:`, RTB infers realistic PBR
   materials from place, room, surface, and prop names across indoor/outdoor domains (kitchens, labs, workshops,
   hospitals, bakeries, offices, warehouses, greenhouses, streets, yards).
3. **6-face metric-UV box compiler (`add_uv_box`)**: keeps exact original `mjGEOM_BOX` collision geometry
   (unchanged physics) while drawing every box face at real metric tile scale (zero vertical wall stretching!).
4. **Physically calibrated lighting & Filament configuration**: height-scaled shadow-casting indoor spotlights,
   directional outdoor sun + 2K HDRI skybox IBL, Bilateral SSAO, Khronos PBR Neutral, and classic OpenGL
   ambient fill compatibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import math
import os
import threading
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..core.case_arg import path_digest
from ..render import filament

PLACE_TEX_PX = 512  # 512px PBR maps keep architectural rooms under ~6–12 MB VRAM total
HERO_TEX_PX = 1024  # 1024px crisp close-up PBR maps for hero tabletops/desks/workbenches

# Universal lighting & IBL presets usable in any `PlaceDefinition` (`lighting_preset: <name>`).
LIGHTING_PRESETS: dict[str, dict[str, Any]] = {
    "dining_warm": {
        "outdoor": False,
        "mood": "dining_warm",
        "exposure": 0.70,
        "ibl_intensity": 32000.0,
        "key_cd": 26500.0,
        "key_color": (1.0, 0.96, 0.89),
        "fill_cd": 9200.0,
        "fill_color": (0.89, 0.94, 1.0),
        "bulbradius": 0.052,
        "contrast": 1.06,
        "saturation": 1.04,
        "temperature": 0.015,
        "description": "Warm residential dining/living/kitchen interior with crisp pendant shadows & cool window bounce",
    },
    "daylight_room": {
        "outdoor": False,
        "mood": "daylight_room",
        "exposure": 0.52,
        "ibl_intensity": 30000.0,
        "key_cd": 20000.0,
        "key_color": (1.0, 0.98, 0.94),
        "fill_cd": 6500.0,
        "fill_color": (0.90, 0.95, 1.0),
        "bulbradius": 0.065,
        "contrast": 1.05,
        "saturation": 1.04,
        "temperature": 0.0,
        "description": "Bright natural sunlit home or office interior with balanced window fill",
    },
    "studio_clean": {
        "outdoor": False,
        "mood": "studio_clean",
        "exposure": 0.50,
        "ibl_intensity": 28000.0,
        "key_cd": 23000.0,
        "key_color": (1.0, 0.98, 0.96),
        "fill_cd": 6000.0,
        "fill_color": (0.94, 0.97, 1.0),
        "bulbradius": 0.05,
        "contrast": 1.06,
        "saturation": 1.04,
        "temperature": 0.0,
        "description": "High-contrast product/manipulation studio softbox rig with sharp metallic reflections",
    },
    "workshop_industrial": {
        "outdoor": False,
        "mood": "workshop_industrial",
        "exposure": 0.78,
        "ibl_intensity": 36000.0,
        "key_cd": 29500.0,
        "key_color": (0.97, 0.99, 1.0),
        "fill_cd": 10500.0,
        "fill_color": (0.93, 0.96, 1.0),
        "bulbradius": 0.07,
        "contrast": 1.06,
        "saturation": 1.04,
        "temperature": -0.02,
        "description": "Overhead high-bay LED shop/warehouse lighting with crisp metallic specular strips",
    },
    "hospital_clean": {
        "outdoor": False,
        "mood": "hospital_clean",
        "exposure": 0.62,
        "ibl_intensity": 36000.0,
        "key_cd": 24000.0,
        "key_color": (0.97, 0.99, 1.0),
        "fill_cd": 9500.0,
        "fill_color": (0.95, 0.98, 1.0),
        "bulbradius": 0.075,
        "contrast": 1.05,
        "saturation": 1.03,
        "temperature": -0.03,
        "description": "Clean clinical medical/laboratory troffer lighting",
    },
    "evening_cozy": {
        "outdoor": False,
        "mood": "evening_cozy",
        "exposure": 0.34,
        "ibl_intensity": 13500.0,
        "key_cd": 19500.0,
        "key_color": (1.0, 0.88, 0.72),
        "fill_cd": 2800.0,
        "fill_color": (0.72, 0.82, 0.98),
        "bulbradius": 0.045,
        "contrast": 1.09,
        "saturation": 1.06,
        "temperature": 0.06,
        "description": "Dramatic warm evening pendant spotlight with deep room contrast & specular highlights",
    },
    "outdoor_sun": {
        "outdoor": True,
        "mood": "outdoor_sun",
        "exposure": -0.14,
        "ibl_intensity": 54000.0,
        "key_cd": 105000.0,
        "key_color": (1.0, 0.96, 0.89),
        "fill_cd": 0.0,
        "fill_color": (0.8, 0.88, 1.0),
        "bulbradius": 0.035,
        "contrast": 1.05,
        "saturation": 1.05,
        "temperature": 0.01,
        "description": "Clear natural outdoor sunlight with 2K HDRI skybox & crisp directional sun shadows",
    },
    "outdoor_overcast": {
        "outdoor": True,
        "mood": "outdoor_overcast",
        "exposure": -0.04,
        "ibl_intensity": 48000.0,
        "key_cd": 58000.0,
        "key_color": (0.95, 0.97, 1.0),
        "fill_cd": 0.0,
        "fill_color": (0.9, 0.93, 0.98),
        "bulbradius": 0.09,
        "contrast": 1.03,
        "saturation": 1.02,
        "temperature": -0.02,
        "description": "Soft diffused overcast outdoor daylight",
    },
}


@dataclass(frozen=True)
class MaterialPreset:
    """Declarative PBR material preset (either Poly Haven Normal+ORM textured or calibrated solid PBR)."""

    name: str
    category: str
    polyhaven_id: str | None = None
    tile_m: float = 1.6
    rgba: tuple[float, float, float, float] = (0.85, 0.85, 0.85, 1.0)
    roughness: float = 0.55
    metallic: float = 0.0
    reflectance: float = 0.0
    emission: float = 0.0
    tint_from_color: bool = False  # if True, multiply texture by the element's explicit YAML `color`


# First-class curated PBR material library usable in any Place YAML (`material: <name>`)
MATERIAL_PRESETS: dict[str, MaterialPreset] = {
    # --- Architectural floors ---
    "floor_tile": MaterialPreset("floor_tile", "floor", "floor_tiles_06", 1.5, (0.95, 0.94, 0.92, 1.0), 0.36),
    "floor_tile_light": MaterialPreset("floor_tile_light", "floor", "floor_tiles_08", 1.6, (0.95, 0.96, 0.97, 1.0), 0.32),
    "ceramic_tile": MaterialPreset("ceramic_tile", "tile", "interior_tiles", 1.2, (0.94, 0.96, 0.98, 1.0), 0.22),
    "herringbone_oak": MaterialPreset("herringbone_oak", "floor", "herringbone_parquet", 1.6, (0.96, 0.94, 0.91, 1.0), 0.42),
    "wood_parquet": MaterialPreset("wood_parquet", "floor", "rectangular_parquet", 1.6, (0.95, 0.93, 0.90, 1.0), 0.44),
    "wood_plank": MaterialPreset("wood_plank", "floor", "plank_flooring_02", 1.8, (0.96, 0.94, 0.90, 1.0), 0.46),
    "laminate_wood": MaterialPreset("laminate_wood", "floor", "laminate_floor_02", 2.0, (0.96, 0.95, 0.94, 1.0), 0.46),
    "linoleum": MaterialPreset("linoleum", "floor", "old_linoleum_flooring_01", 1.8, (0.94, 0.96, 0.97, 1.0), 0.34),
    "square_tile": MaterialPreset("square_tile", "floor", "square_floor", 1.5, (0.95, 0.95, 0.95, 1.0), 0.38),
    "slate_tile": MaterialPreset("slate_tile", "floor", "floor_tiles_06", 1.35, (0.44, 0.43, 0.41, 1.0), 0.44, tint_from_color=True),
    # --- Stone, concrete & outdoor ground ---
    "marble": MaterialPreset("marble", "stone", "marble_01", 1.1, (0.95, 0.96, 0.98, 1.0), 0.16),
    "concrete_worn": MaterialPreset("concrete_worn", "concrete", "concrete_floor_worn_001", 2.2, (0.92, 0.94, 0.96, 1.0), 0.62),
    "concrete_pavement": MaterialPreset("concrete_pavement", "concrete", "concrete_pavement", 2.8, (0.94, 0.92, 0.89, 1.0), 0.82),
    "anti_slip_concrete": MaterialPreset("anti_slip_concrete", "concrete", "anti_slip_concrete", 1.6, (0.93, 0.93, 0.91, 1.0), 0.78),
    "concrete_block": MaterialPreset("concrete_block", "wall", "concrete_block_wall", 2.0, (0.92, 0.92, 0.90, 1.0), 0.84),
    "painted_concrete": MaterialPreset("painted_concrete", "wall", "painted_concrete", 2.2, (0.90, 0.91, 0.92, 1.0), 0.72),
    "asphalt": MaterialPreset("asphalt", "road", "clean_asphalt", 2.6, (0.95, 0.95, 0.95, 1.0), 0.86),
    "gravel": MaterialPreset("gravel", "terrain", "concrete_floor_worn_001", 1.8, (0.76, 0.70, 0.62, 1.0), 0.92),
    # --- Walls & facades ---
    "white_stucco": MaterialPreset("white_stucco", "wall", "white_stucco", 2.2, (0.96, 0.96, 0.95, 1.0), 0.66),
    "white_plaster": MaterialPreset("white_plaster", "wall", "white_stucco", 2.0, (0.98, 0.96, 0.92, 1.0), 0.68),
    "stone_plaster": MaterialPreset("stone_plaster", "wall", "white_plaster_02", 2.2, (0.95, 0.94, 0.92, 1.0), 0.76),
    "painted_plaster": MaterialPreset("painted_plaster", "wall", "painted_plaster_wall", 2.2, (0.86, 0.88, 0.90, 1.0), 0.72),
    "clay_plaster": MaterialPreset("clay_plaster", "wall", "clay_plaster", 2.0, (0.95, 0.91, 0.85, 1.0), 0.76),
    "brick": MaterialPreset("brick", "wall", "red_bricks_04", 2.0, (0.96, 0.94, 0.92, 1.0), 0.84),
    "weathered_plaster": MaterialPreset("weathered_plaster", "wall", "red_plaster_weathered", 2.2, (0.94, 0.90, 0.88, 1.0), 0.80),
    # --- Wood & cabinetry ---
    "oak_wood": MaterialPreset("oak_wood", "wood", "oak_veneer_01", 1.1, (0.96, 0.95, 0.93, 1.0), 0.36),
    "kitchen_wood": MaterialPreset("kitchen_wood", "wood", "kitchen_wood", 1.0, (0.95, 0.93, 0.90, 1.0), 0.34),
    "dark_walnut": MaterialPreset("dark_walnut", "wood", "kitchen_wood", 0.82, (0.26, 0.19, 0.14, 1.0), 0.28, tint_from_color=True),
    "walnut_wood": MaterialPreset("walnut_wood", "wood", "oak_veneer_01", 0.90, (0.34, 0.25, 0.18, 1.0), 0.30, tint_from_color=True),
    "wood_trim": MaterialPreset("wood_trim", "wood", None, 1.0, (0.93, 0.91, 0.87, 1.0), 0.44),
    # --- Metals & industrial ---
    "corrugated_iron": MaterialPreset("corrugated_iron", "metal", "corrugated_iron", 1.8, (0.28, 0.48, 0.72, 1.0), 0.42, 0.55, tint_from_color=True),
    "metal_shutter": MaterialPreset("metal_shutter", "metal", "painted_metal_shutter", 1.8, (0.82, 0.84, 0.86, 1.0), 0.44, 0.52),
    "stainless_steel": MaterialPreset("stainless_steel", "metal", None, 1.0, (0.78, 0.80, 0.83, 1.0), 0.22, 0.90),
    "brushed_steel": MaterialPreset("brushed_steel", "metal", None, 1.0, (0.64, 0.67, 0.71, 1.0), 0.30, 0.84),
    "dark_steel": MaterialPreset("dark_steel", "metal", None, 1.0, (0.22, 0.24, 0.28, 1.0), 0.34, 0.78),
    "chrome": MaterialPreset("chrome", "metal", None, 1.0, (0.88, 0.90, 0.93, 1.0), 0.08, 0.96),
    "anodized_black": MaterialPreset("anodized_black", "metal", None, 1.0, (0.14, 0.15, 0.17, 1.0), 0.30, 0.65),
    "painted_metal": MaterialPreset("painted_metal", "metal", None, 1.0, (0.76, 0.22, 0.18, 1.0), 0.28, 0.48),
    # --- Fabrics, plastics, lab & specialty ---
    "fabric_linen": MaterialPreset("fabric_linen", "fabric", "fabric_pattern_05", 0.9, (0.94, 0.96, 0.98, 1.0), 0.84, tint_from_color=True),
    "fabric_dark": MaterialPreset("fabric_dark", "fabric", "fabric_pattern_07", 0.9, (0.85, 0.86, 0.88, 1.0), 0.86, tint_from_color=True),
    "esd_mat": MaterialPreset("esd_mat", "lab", "oak_veneer_01", 1.4, (0.42, 0.52, 0.64, 1.0), 0.52),
    "teal_mat": MaterialPreset("teal_mat", "lab", None, 1.0, (0.08, 0.27, 0.33, 1.0), 0.72, 0.02),
    "linen_placemat": MaterialPreset("linen_placemat", "fabric", "fabric_pattern_05", 0.5, (0.14, 0.32, 0.38, 1.0), 0.82, tint_from_color=True),
    "ivory_resin": MaterialPreset("ivory_resin", "plastic", None, 1.0, (0.86, 0.81, 0.71, 1.0), 0.32, 0.04),
    "glossy_ceramic": MaterialPreset("glossy_ceramic", "ceramic", None, 1.0, (0.92, 0.93, 0.95, 1.0), 0.14, 0.04),
    "matte_plastic": MaterialPreset("matte_plastic", "plastic", None, 1.0, (0.55, 0.58, 0.62, 1.0), 0.48, 0.04),
    "rubber": MaterialPreset("rubber", "rubber", None, 1.0, (0.16, 0.17, 0.18, 1.0), 0.82, 0.02),
    "glass_clear": MaterialPreset("glass_clear", "glass", None, 1.0, (0.76, 0.86, 0.94, 0.28), 0.05, 0.10),
    "glass_tinted": MaterialPreset("glass_tinted", "glass", None, 1.0, (0.14, 0.22, 0.30, 1.0), 0.06, 0.58),
    "safety_orange": MaterialPreset("safety_orange", "safety", None, 1.0, (0.94, 0.38, 0.08, 1.0), 0.32, 0.12),
    "safety_yellow": MaterialPreset("safety_yellow", "safety", None, 1.0, (0.95, 0.78, 0.12, 1.0), 0.38, 0.08),
    "grass": MaterialPreset("grass", "terrain", "concrete_floor_worn_001", 2.4, (0.34, 0.52, 0.26, 1.0), 0.92),
    "emissive_screen": MaterialPreset("emissive_screen", "emissive", None, 1.0, (0.16, 0.88, 0.44, 1.0), 0.12, 0.05, emission=0.45),
    "led_panel": MaterialPreset("led_panel", "emissive", None, 1.0, (0.98, 0.99, 1.0, 1.0), 0.20, 0.0, emission=0.55),
}


def list_material_presets() -> dict[str, dict[str, Any]]:
    """Return a JSON-serializable summary of every built-in PBR material preset (for `rtb schema` / MCP / skills)."""
    return {
        k: {
            "category": v.category,
            "textured": v.polyhaven_id is not None,
            "polyhaven_id": v.polyhaven_id,
            "tile_m": v.tile_m,
            "roughness": v.roughness,
            "metallic": v.metallic,
            "emission": v.emission,
        }
        for k, v in MATERIAL_PRESETS.items()
    }


def _polyhaven_tex_root() -> Path:
    base = Path(os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb"))
    return base / "assets" / "polyhaven" / "textures"


def _pbr_cache_dir() -> Path:
    import tempfile

    base = Path(os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb"))
    d = base / "assets" / "native_tex"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        d = Path(tempfile.gettempdir()) / "rtb_native_tex"
        d.mkdir(parents=True, exist_ok=True)
    return d


def _find_polyhaven_maps(tex_id: str) -> dict[str, Path] | None:
    """Locate cached Poly Haven `(diff, nor, rough, ao, metal, arm)` files for `tex_id`, or None if uncached."""
    d = _polyhaven_tex_root() / tex_id
    if not d.is_dir():
        return None
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if not files:
        return None

    def _pick(markers: tuple[str, ...]) -> Path | None:
        return next((p for m in markers for p in files if m in p.name.lower()), None)

    diff = _pick(("_diff_", "_col_1_", "_col_"))
    if diff is None:
        return None
    return {
        "diff": diff,
        "nor": _pick(("_nor_gl_",)),
        "rough": _pick(("_rough_",)),
        "ao": _pick(("_ao_",)),
        "metal": _pick(("_metal_", "_metallic_")),
        "arm": _pick(("_arm_",)),
    }


def _preset_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def texture_inputs(place: dict, source_dir: Path) -> dict[str, str]:
    """Identify the texture bytes baked into a Place model, including newly fetched maps."""
    paths: set[Path] = set()

    def collect(value):
        if isinstance(value, (list, tuple)):
            for element in value:
                collect(element)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == "texture_file" and item:
                    paths.add(source_dir / item)
                elif key.endswith("material") and isinstance(item, str):
                    name = _preset_name(item)
                    preset = MATERIAL_PRESETS.get(name)
                    tex = preset.polyhaven_id if preset else name
                    if tex and (maps := _find_polyhaven_maps(tex)):
                        paths.update(p for p in maps.values() if p)
                else:
                    collect(item)

    collect(place)
    return {str(p): path_digest(p) for p in paths if p.is_file()}


def _load_resized_rgb(path: Path, max_px: int = PLACE_TEX_PX) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_px:
            s = max_px / max(im.size)
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def _load_or_pack_orm(
    maps: dict[str, Path],
    default_rough: float,
    default_metal: float,
    *,
    max_px: int = PLACE_TEX_PX,
    target_roughness: float | None = None,
) -> np.ndarray | None:
    """Load or pack `[AO, Roughness, Metallic]` RGB uint8 array (cached on disk as JPEG)."""
    from PIL import Image

    if maps.get("arm") is not None:
        orm = _load_resized_rgb(maps["arm"], max_px).copy()
    elif maps.get("rough") is None and maps.get("ao") is None and maps.get("metal") is None:
        return None
    else:
        key_parts = [path_digest(maps[k]) if maps.get(k) else "" for k in ("ao", "rough", "metal")]
        key = hashlib.sha1(f"place_orm:{max_px}:{'|'.join(key_parts)}:{default_rough:.2f}:{default_metal:.2f}".encode()).hexdigest()[:12]
        cached = _pbr_cache_dir() / f"porm_{key}.jpg"
        if cached.exists():
            with Image.open(cached) as im:
                orm = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        else:
            def _gray(p: Path | None, val: int, size: tuple[int, int] | None) -> tuple[np.ndarray, tuple[int, int]]:
                if p is not None and p.exists():
                    with Image.open(p) as im:
                        im = im.convert("L")
                        if size is not None:
                            if im.size != size:
                                im = im.resize(size, Image.LANCZOS)
                        elif max(im.size) > max_px:
                            s = max_px / max(im.size)
                            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
                        arr = np.asarray(im, dtype=np.uint8)
                        return arr, (arr.shape[1], arr.shape[0])
                w, h = size or (max_px, max_px)
                return np.full((h, w), val, dtype=np.uint8), (w, h)

            r_arr, sz = _gray(maps.get("rough"), int(round(np.clip(default_rough, 0.0, 1.0) * 255)), None)
            ao_arr, _ = _gray(maps.get("ao"), 255, sz)
            m_arr, _ = _gray(maps.get("metal"), int(round(np.clip(default_metal, 0.0, 1.0) * 255)), sz)
            orm = np.stack([ao_arr, r_arr, m_arr], axis=-1)
            try:
                tmp = cached.with_name(f".{cached.name}.{os.getpid()}.{threading.get_ident()}.tmp.jpg")
                Image.fromarray(orm, mode="RGB").save(tmp, quality=92)
                os.replace(tmp, cached)
            except OSError:
                pass

    # Honor requested roughness while preserving authentic micro-grain variation from the Poly Haven roughness map!
    if target_roughness is not None:
        r_f = orm[..., 1].astype(np.float32) / 255.0
        mean_r = float(np.mean(r_f))
        if mean_r > 1e-3 and abs(mean_r - float(target_roughness)) > 0.04:
            scale = float(target_roughness) / mean_r
            orm[..., 1] = np.clip(np.rint(r_f * scale * 255.0), 12.0, 250.0).astype(np.uint8)
    return orm


def _procedural_weave_normal(size: int = 512, *, strength: float = 0.07) -> np.ndarray:
    """Synthesize a seamless fine isotropic neoprene/fabric micro-grain tangent-space normal map (zero Moire!)."""
    rng = np.random.default_rng(17)
    h = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    # 1-pass seamless binomial smooth for organic micro-pebble grain
    h = 0.25 * np.roll(h, 1, axis=0) + 0.50 * h + 0.25 * np.roll(h, -1, axis=0)
    h = 0.25 * np.roll(h, 1, axis=1) + 0.50 * h + 0.25 * np.roll(h, -1, axis=1)
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    dz = np.sqrt(np.clip(1.0 - dx * dx - dy * dy, 0.2, 1.0))
    n = np.stack([-dx, -dy, dz], axis=-1)
    return np.clip(np.rint((n * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)


def _srgb_to_linear(rgba: Sequence[float]) -> list[float]:
    def _c(v: float) -> float:
        v = max(0.0, min(1.0, float(v)))
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    a = float(rgba[3]) if len(rgba) >= 4 else 1.0
    return [_c(rgba[0]), _c(rgba[1]), _c(rgba[2]), a]


def is_outdoor_place(place_name: str, has_wind: bool, explicit_outdoor: bool | None = None) -> bool:
    if explicit_outdoor is not None:
        return bool(explicit_outdoor)
    if has_wind:
        return True
    low = (place_name or "").lower()
    return any(
        k in low
        for k in (
            "yard", "construction", "outdoor", "street", "city", "park", "road",
            "site", "plaza", "airfield", "basin", "farm", "garden", "courtyard", "field", "parking",
        )
    )


def _beveled_uv_box_geometry(
    hx: float,
    hy: float,
    hz: float,
    b: float,
    tile_m: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[list[int]]]:
    """Build a watertight 44-triangle 45°-chamfered box with exact outward normals & metric UVs.

    Consists of:
      - 6 inset flat main faces (`12` tris) with exact axis normals and metric UVs
      - 12 chamfered edge bevel quads (`24` tris) with exact 45° diagonal normals catching specular rim highlights
      - 8 octant corner triangles (`8` tris) with exact `(±1, ±1, ±1)/sqrt(3)` normals
    """
    ix, iy, iz = max(hx - b, 1e-5), max(hy - b, 1e-5), max(hz - b, 1e-5)
    inv_t = 1.0 / max(tile_m, 1e-5)
    s2 = 1.0 / math.sqrt(2.0)
    s3 = 1.0 / math.sqrt(3.0)

    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[list[int]] = []

    def _uv_for(pt: tuple[float, float, float], nrm: tuple[float, float, float]) -> tuple[float, float]:
        ax, ay, az = abs(nrm[0]), abs(nrm[1]), abs(nrm[2])
        if az >= ax and az >= ay:
            return ((pt[0] + hx) * inv_t, (hy - pt[1]) * inv_t)
        if ax >= ay:
            return ((pt[1] + hy) * inv_t, (hz - pt[2]) * inv_t)
        return ((pt[0] + hx) * inv_t, (hz - pt[2]) * inv_t)

    def _add_tri(p0, p1, p2, nrm):
        v0 = np.asarray(p0, dtype=np.float64)
        v1 = np.asarray(p1, dtype=np.float64)
        v2 = np.asarray(p2, dtype=np.float64)
        n = np.asarray(nrm, dtype=np.float64)
        if float(np.dot(np.cross(v1 - v0, v2 - v0), n)) < 0.0:
            p1, p2 = p2, p1
        base = len(verts)
        verts.extend([p0, p1, p2])
        norms.extend([nrm, nrm, nrm])
        uvs.extend([_uv_for(p0, nrm), _uv_for(p1, nrm), _uv_for(p2, nrm)])
        faces.append([base, base + 1, base + 2])

    def _add_quad(p0, p1, p2, p3, nrm):
        v0 = np.asarray(p0, dtype=np.float64)
        v1 = np.asarray(p1, dtype=np.float64)
        v2 = np.asarray(p2, dtype=np.float64)
        n = np.asarray(nrm, dtype=np.float64)
        if float(np.dot(np.cross(v1 - v0, v2 - v0), n)) < 0.0:
            p1, p3 = p3, p1
        base = len(verts)
        verts.extend([p0, p1, p2, p3])
        norms.extend([nrm, nrm, nrm, nrm])
        uvs.extend([_uv_for(p0, nrm), _uv_for(p1, nrm), _uv_for(p2, nrm), _uv_for(p3, nrm)])
        faces.append([base, base + 1, base + 2])
        faces.append([base, base + 2, base + 3])

    # 1. Six inset flat faces
    for sx in (-1.0, 1.0):
        _add_quad((sx * hx, -iy, -iz), (sx * hx, iy, -iz), (sx * hx, iy, iz), (sx * hx, -iy, iz), (sx, 0.0, 0.0))
    for sy in (-1.0, 1.0):
        _add_quad((-ix, sy * hy, -iz), (ix, sy * hy, -iz), (ix, sy * hy, iz), (-ix, sy * hy, iz), (0.0, sy, 0.0))
    for sz in (-1.0, 1.0):
        _add_quad((-ix, -iy, sz * hz), (ix, -iy, sz * hz), (ix, iy, sz * hz), (-ix, iy, sz * hz), (0.0, 0.0, sz))

    # 2. Twelve 45° chamfer edge bevels (4 along X, 4 along Y, 4 along Z)
    for sy in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            _add_quad(
                (-ix, sy * hy, sz * iz), (ix, sy * hy, sz * iz),
                (ix, sy * iy, sz * hz), (-ix, sy * iy, sz * hz),
                (0.0, sy * s2, sz * s2),
            )
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            _add_quad(
                (sx * hx, -iy, sz * iz), (sx * hx, iy, sz * iz),
                (sx * ix, iy, sz * hz), (sx * ix, -iy, sz * hz),
                (sx * s2, 0.0, sz * s2),
            )
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            _add_quad(
                (sx * hx, sy * iy, -iz), (sx * hx, sy * iy, iz),
                (sx * ix, sy * hy, iz), (sx * ix, sy * hy, -iz),
                (sx * s2, sy * s2, 0.0),
            )

    # 3. Eight octant corner triangles
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                px = (sx * hx, sy * iy, sz * iz)
                py = (sx * ix, sy * hy, sz * iz)
                pz = (sx * ix, sy * iy, sz * hz)
                _add_tri(px, py, pz, (sx * s3, sy * s3, sz * s3))

    return verts, norms, uvs, faces


class PlaceMaterialBank:
    """Lazily attaches deduplicated PBR materials (Albedo + Normal + ORM or solid PBR) to a `Place` `MjSpec`."""

    def __init__(self, spec: mujoco.MjSpec, place_name: str, *, outdoor: bool, headless: bool = False) -> None:
        self.spec = spec
        self.place_name = (place_name or "").lower()
        self.outdoor = bool(outdoor)
        self.headless = bool(headless)
        self._tex_cache: dict[tuple[str, str], str] = {}
        self._mat_cache: dict[str, str] = {}
        self._tile_m_by_mat: dict[str, float] = {}
        self._uv_box_count: int = 0

    def _upload_tex(self, key: tuple[str, str], arr: np.ndarray, *, srgb: bool) -> str:
        if key in self._tex_cache:
            return self._tex_cache[key]
        tname = f"pm_{key[0]}_{key[1]}_{len(self._tex_cache)}"
        t = self.spec.add_texture(
            name=tname,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            width=int(arr.shape[1]),
            height=int(arr.shape[0]),
            nchannel=3,
        )
        t.colorspace = (
            mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
        )
        t.data = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
        self._tex_cache[key] = t.name
        return t.name

    def pbr_texture_material(
        self,
        mat_key: str,
        polyhaven_id: str,
        *,
        tile_m: float = 1.5,
        tint_rgba: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
        fallback_rgba: tuple[float, ...] = (0.7, 0.7, 0.7, 1.0),
        roughness: float = 0.55,
        metallic: float = 0.0,
        reflectance: float = 0.0,
        emission: float = 0.0,
        max_px: int = PLACE_TEX_PX,
    ) -> str:
        if mat_key in self._mat_cache:
            return self._mat_cache[mat_key]
        mat = self.spec.add_material(name=mat_key)
        maps = None if self.headless else _find_polyhaven_maps(polyhaven_id)
        if maps is not None:
            raw_rgb = _load_resized_rgb(maps["diff"], max_px)
            raw_nor = _load_resized_rgb(maps["nor"], max_px) if maps.get("nor") is not None else None
            raw_orm = _load_or_pack_orm(
                maps,
                default_rough=roughness,
                default_metal=metallic,
                max_px=max_px,
                target_roughness=roughness,
            )
            hint = f"{'hero ' if max_px >= HERO_TEX_PX else ''}{mat_key} {polyhaven_id}"
            f_rgb, f_nor, f_orm = filament.prefilter_pbr_maps(raw_rgb, raw_nor, raw_orm, mat_hint=hint)
            if f_rgb is not None:
                t_rgb = self._upload_tex((polyhaven_id, f"diff_{max_px}_{mat_key[:10]}"), f_rgb, srgb=True)
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t_rgb
            if f_nor is not None:
                t_nor = self._upload_tex((polyhaven_id, f"nor_{max_px}_{mat_key[:10]}"), f_nor, srgb=False)
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = t_nor
            if f_orm is not None:
                t_orm = self._upload_tex((polyhaven_id, f"orm_{max_px}_{int(roughness*100)}_{int(metallic*100)}_{mat_key[:10]}"), f_orm, srgb=False)
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ORM] = t_orm
                mat.roughness = 1.0
                mat.metallic = max(metallic, 0.0) if metallic > 0.05 else 1.0
            else:
                mat.roughness = float(roughness)
                mat.metallic = float(metallic)
            mat.rgba = [float(tint_rgba[0]), float(tint_rgba[1]), float(tint_rgba[2]),
                        float(tint_rgba[3]) if len(tint_rgba) >= 4 else 1.0]
            rep = 1.0 / max(float(tile_m), 0.1)
            mat.texuniform = True
            mat.texrepeat = [rep, rep]
            self._tile_m_by_mat[mat_key] = float(tile_m)
        else:
            mat.rgba = _srgb_to_linear(fallback_rgba)
            mat.roughness = float(roughness)
            mat.metallic = float(metallic)
        if reflectance > 0.0:
            mat.reflectance = float(reflectance)
        if emission > 0.0:
            mat.emission = float(emission)
        self._mat_cache[mat_key] = mat.name
        return mat.name

    def preset_material(
        self,
        preset_name: str,
        *,
        mat_key: str | None = None,
        color_override: Sequence[float] | None = None,
        roughness: float | None = None,
        metallic: float | None = None,
        emission: float | None = None,
        tile_m: float | None = None,
        max_px: int = PLACE_TEX_PX,
    ) -> str:
        """Bind a named preset from `MATERIAL_PRESETS` (or a raw Poly Haven texture id) with optional overrides."""
        pname = _preset_name(preset_name)
        preset = MATERIAL_PRESETS.get(pname)
        if preset is None:
            # Allow direct Poly Haven texture IDs (e.g. `material: "red_bricks_04"`) seamlessly!
            if _find_polyhaven_maps(pname) is not None:
                key = mat_key or f"ph_{pname}_{max_px}"
                return self.pbr_texture_material(
                    key,
                    pname,
                    tile_m=float(tile_m or 1.6),
                    tint_rgba=(1.0, 1.0, 1.0, 1.0),
                    fallback_rgba=tuple(color_override) if color_override is not None else (0.75, 0.75, 0.75, 1.0),
                    roughness=0.55 if roughness is None else float(roughness),
                    metallic=0.0 if metallic is None else float(metallic),
                    emission=0.0 if emission is None else float(emission),
                    max_px=max_px,
                )
            # Graceful fallback to solid PBR if unknown name
            return self.solid_pbr_material(
                mat_key or f"p_custom_{pname}",
                color_override if color_override is not None else (0.70, 0.70, 0.70, 1.0),
                roughness=0.45 if roughness is None else float(roughness),
                metallic=0.08 if metallic is None else float(metallic),
                emission=0.0 if emission is None else float(emission),
            )

        r = preset.roughness if roughness is None else float(roughness)
        m = preset.metallic if metallic is None else float(metallic)
        em = preset.emission if emission is None else float(emission)
        tm = preset.tile_m if tile_m is None else float(tile_m)

        # Build a clean deduplicated key when overrides are applied
        c_tag = ""
        if color_override is not None and (preset.polyhaven_id is None or preset.tint_from_color):
            c_tag = "_" + "_".join(str(int(round(float(v) * 100))) for v in color_override[:4])
        px_tag = f"_{max_px}" if max_px != PLACE_TEX_PX else ""
        key = mat_key or f"pr_{preset.name}{c_tag}_{int(r*100)}_{int(m*100)}_{int(em*100)}_{int(tm*10)}{px_tag}"

        if preset.polyhaven_id is not None:
            tint = tuple(float(v) for v in color_override) if (color_override is not None and preset.tint_from_color) else preset.rgba
            fb = tuple(float(v) for v in color_override) if color_override is not None else preset.rgba
            return self.pbr_texture_material(
                key,
                preset.polyhaven_id,
                tile_m=tm,
                tint_rgba=tint,
                fallback_rgba=fb,
                roughness=r,
                metallic=m,
                reflectance=preset.reflectance,
                emission=em,
                max_px=max_px,
            )

        col = color_override if (color_override is not None and preset.name in ("painted_metal", "matte_plastic", "glossy_ceramic", "emissive_screen", "led_panel", "rubber", "wood_trim")) else preset.rgba
        return self.solid_pbr_material(key, col, roughness=r, metallic=m, emission=em)

    def image_texture_material(
        self,
        mat_key: str,
        image_path: str | Path,
        *,
        roughness: float = 0.68,
        metallic: float = 0.02,
        rgba: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
        max_px: int = 1024,
        micro_bump: float = 0.06,
    ) -> str:
        """Bind a user-supplied PNG/JPG decal image onto a prop material (mapped 1:1 with `fit_uv=True`)."""
        if mat_key in self._mat_cache:
            return self._mat_cache[mat_key]
        if self.headless:
            return self.solid_pbr_material(mat_key, rgba, roughness=roughness, metallic=metallic)
        from PIL import Image

        p = Path(image_path).resolve()
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if max(rgb.size) > max_px:
                rgb.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
            arr = np.asarray(rgb, dtype=np.uint8)
        mat = self.spec.add_material(name=mat_key)
        h = hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:10]
        t_rgb = self._upload_tex((f"img_{h}", "rgb"), arr, srgb=True)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t_rgb
        if micro_bump > 1e-3:
            nor_arr = _procedural_weave_normal(512, strength=float(micro_bump))
            t_nor = self._upload_tex(("weave_nor", f"{int(micro_bump * 100)}"), nor_arr, srgb=False)
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = t_nor
        mat.rgba = [float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]) if len(rgba) >= 4 else 1.0]
        mat.roughness = float(roughness)
        mat.metallic = float(metallic)
        mat.texuniform = False
        mat.texrepeat = [1.0, 1.0]
        self._tile_m_by_mat[mat_key] = 1.0
        self._mat_cache[mat_key] = mat.name
        return mat.name

    def tile_m_for(self, mat_name: str) -> float:
        return self._tile_m_by_mat.get(mat_name, 0.0)

    def add_uv_box(
        self,
        body: Any,
        *,
        name: str,
        size: Sequence[float],
        pos: Sequence[float],
        material: str,
        quat: Sequence[float] | None = None,
        contype: int | None = None,
        conaffinity: int | None = None,
        mass: float | None = None,
        bevel: bool | float = True,
        fit_uv: bool = False,
    ) -> None:
        """Add a physics-identical box with chamfered/beveled visual edges and exact 6-face metric UVs.

        - Collision geometry (when not `visual_only`) remains an exact invisible `mjGEOM_BOX` (`group=3`)
          with the original `name` and dimensions — zero physics or contact-scoring impact.
        - Visual geometry (`group=0`, non-colliding) automatically applies subtle 45° chamfered bevels
          on furniture, countertops, cabinets, appliances, and props so edges catch physically realistic
          specular highlights instead of synthetic razor-sharp 90° corners.
        - When `fit_uv=True`, the top/bottom faces map `[0, 1] x [0, 1]` edge-to-edge (ideal for custom
          printed placemats, logos, calibration targets, signs, and decals).
        """
        tile_m = self.tile_m_for(material)
        hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
        visual_only = (contype == 0 and conaffinity == 0)

        if self.headless:
            if visual_only:
                return
            kw: dict[str, Any] = {
                "name": name, "type": mujoco.mjtGeom.mjGEOM_BOX,
                "size": [hx, hy, hz], "pos": list(pos), "material": material,
            }
            if quat is not None:
                kw["quat"] = list(quat)
            if contype is not None:
                kw["contype"] = contype
            if conaffinity is not None:
                kw["conaffinity"] = conaffinity
            if mass is not None:
                kw["mass"] = mass
            body.add_geom(**kw)
            return

        # Compute automatic chamfer bevel for medium props, countertops, cabinets & furniture
        # (leave thin architectural walls, floor sheets, LEDs, screens, and window panes razor-flat).
        min_d = min(hx, hy, hz)
        max_d = max(hx, hy, hz)
        if fit_uv:
            b = 0.0
        elif isinstance(bevel, bool):
            use_bevel = bevel and (min_d >= 0.022) and (max_d <= 3.0) and ((max_d / max(min_d, 1e-5)) < 36.0)
            b = min(0.012, 0.20 * min_d) if use_bevel else 0.0
        else:
            b = max(0.0, min(float(bevel), 0.30 * min_d))

        if tile_m <= 0.0 and b <= 1e-5 and not fit_uv:
            kw: dict[str, Any] = {
                "name": name, "type": mujoco.mjtGeom.mjGEOM_BOX,
                "size": [hx, hy, hz], "pos": list(pos), "material": material,
            }
            if quat is not None:
                kw["quat"] = list(quat)
            if contype is not None:
                kw["contype"] = contype
            if conaffinity is not None:
                kw["conaffinity"] = conaffinity
            if mass is not None:
                kw["mass"] = mass
            body.add_geom(**kw)
            return

        # 1. Exact physics collision box (invisible in visual renderers via group=3 + alpha=0, exact original name!)
        if not visual_only:
            ckw: dict[str, Any] = {
                "name": name, "type": mujoco.mjtGeom.mjGEOM_BOX,
                "size": [hx, hy, hz], "pos": list(pos),
                "rgba": [0.0, 0.0, 0.0, 0.0], "group": 3,
            }
            if quat is not None:
                ckw["quat"] = list(quat)
            if contype is not None:
                ckw["contype"] = contype
            if conaffinity is not None:
                ckw["conaffinity"] = conaffinity
            if mass is not None:
                ckw["mass"] = mass
            body.add_geom(**ckw)

        # 2. Build metric-UV visual mesh (either 44-tri chamfered box or 12-tri planar UV box)
        uv_scale = float(tile_m) if tile_m > 0.0 else 1.0
        if b > 1e-5:
            verts, norms, uvs, faces = _beveled_uv_box_geometry(hx, hy, hz, b, uv_scale)
        else:
            if fit_uv:
                # Map [0, 1] x [0, 1] edge-to-edge on whichever axis pair forms the primary flat face:
                # horizontal mat/rug (thin Z) vs vertical wall poster/tapestry/sign (thin Y or thin X)!
                if hz <= min(hx, hy):
                    sx, sy, sz = 1.0, 1.0, 0.02
                elif hy <= min(hx, hz):
                    sx, sy, sz = 1.0, 0.02, 1.0
                else:
                    sx, sy, sz = 0.02, 1.0, 1.0
            else:
                sx = (2.0 * hx) / uv_scale
                sy = (2.0 * hy) / uv_scale
                sz = (2.0 * hz) / uv_scale
            # For fit_uv, map top face (+z) 1:1 with image upright when viewed from -y looking toward +y:
            # (-hx, +hy) -> top-left (0, 0), (+hx, +hy) -> top-right (1, 0), (+hx, -hy) -> bottom-right (1, 1), (-hx, -hy) -> bottom-left (0, 1)
            face_defs = [
                ([(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)], (1, 0, 0),
                 [(0, sz), (sy, sz), (sy, 0), (0, 0)]),
                ([(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)], (-1, 0, 0),
                 [(0, sz), (sy, sz), (sy, 0), (0, 0)]),
                ([(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)], (0, 1, 0),
                 [(0, sz), (sx, sz), (sx, 0), (0, 0)]),
                ([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)], (0, -1, 0),
                 [(0, sz), (sx, sz), (sx, 0), (0, 0)]),
                ([(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)], (0, 0, 1),
                 [(0, sy), (sx, sy), (sx, 0), (0, 0)]),
                ([(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)], (0, 0, -1),
                 [(0, sy), (sx, sy), (sx, 0), (0, 0)]),
            ]
            verts, norms, uvs, faces = [], [], [], []
            for pts, nrm, uv in face_defs:
                base = len(verts)
                verts.extend(pts)
                norms.extend([nrm] * 4)
                uvs.extend(uv)
                faces.append([base, base + 1, base + 2])
                faces.append([base, base + 2, base + 3])

        mname = f"uvbox_{self._uv_box_count}"
        self._uv_box_count += 1
        me = self.spec.add_mesh(name=mname)
        me.uservert = np.asarray(verts, dtype=np.float32).ravel()
        me.usernormal = np.asarray(norms, dtype=np.float32).ravel()
        me.usertexcoord = np.asarray(uvs, dtype=np.float32).ravel()
        me.userface = np.asarray(faces, dtype=np.int32).ravel()
        me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

        vis_mat = self._mesh_material_for(material) if tile_m > 0.0 else material
        vkw: dict[str, Any] = {
            "name": name if visual_only else f"{name}__vis",
            "type": mujoco.mjtGeom.mjGEOM_MESH,
            "meshname": mname,
            "pos": list(pos),
            "material": vis_mat,
            "contype": 0,
            "conaffinity": 0,
            "group": 0,
            "mass": 0.0,
        }
        if quat is not None:
            vkw["quat"] = list(quat)
        body.add_geom(**vkw)

    def add_rounded_uv_pad(
        self,
        body: Any,
        *,
        name: str,
        size: Sequence[float],
        pos: Sequence[float],
        material: str,
        corner_radius_m: float,
        quat: Sequence[float] | None = None,
        contype: int | None = None,
        conaffinity: int | None = None,
        fit_uv: bool = True,
    ) -> None:
        """Add a smooth rounded-corner, top-beveled pad/mat/board mesh with exact 1:1 top UVs & optional box collision."""
        hx, hy, hz = float(size[0]), float(size[1]), float(size[2])
        r = min(float(corner_radius_m), 0.45 * min(hx, hy))
        if r < 1e-4:
            self.add_uv_box(
                body, name=name, size=size, pos=pos, material=material, quat=quat,
                contype=contype, conaffinity=conaffinity, fit_uv=fit_uv,
            )
            return

        visual_only = (contype == 0 and conaffinity == 0)
        if self.headless:
            if not visual_only:
                ckw: dict[str, Any] = {
                    "name": name, "type": mujoco.mjtGeom.mjGEOM_BOX,
                    "size": [hx, hy, hz], "pos": list(pos), "material": material,
                }
                if quat is not None:
                    ckw["quat"] = list(quat)
                if contype is not None:
                    ckw["contype"] = contype
                if conaffinity is not None:
                    ckw["conaffinity"] = conaffinity
                body.add_geom(**ckw)
            return
        if not visual_only:
            ckw: dict[str, Any] = {
                "name": name, "type": mujoco.mjtGeom.mjGEOM_BOX,
                "size": [hx, hy, hz], "pos": list(pos),
                "rgba": [0.0, 0.0, 0.0, 0.0], "group": 3,
            }
            if quat is not None:
                ckw["quat"] = list(quat)
            if contype is not None:
                ckw["contype"] = contype
            if conaffinity is not None:
                ckw["conaffinity"] = conaffinity
            body.add_geom(**ckw)

        segs = 8
        corners = [
            (hx - r, hy - r, 0.0, math.pi * 0.5),
            (-hx + r, hy - r, math.pi * 0.5, math.pi),
            (-hx + r, -hy + r, math.pi, math.pi * 1.5),
            (hx - r, -hy + r, math.pi * 1.5, math.pi * 2.0),
        ]
        ring_xy: list[tuple[float, float]] = []
        ring_out_n: list[tuple[float, float]] = []
        for cx, cy, a0, a1 in corners:
            for k in range(segs + 1):
                a = a0 + (a1 - a0) * (k / segs)
                ca, sa = math.cos(a), math.sin(a)
                ring_xy.append((cx + r * ca, cy + r * sa))
                ring_out_n.append((ca, sa))
        n_ring = len(ring_xy)
        bev = min(0.0018, 0.42 * hz, 0.25 * r)
        tile_m = self.tile_m_for(material)
        uv_scale = float(tile_m) if tile_m > 0.0 else 1.0

        def _uv(x: float, y: float) -> tuple[float, float]:
            if fit_uv:
                return ((x + hx) / max(2.0 * hx, 1e-6), (hy - y) / max(2.0 * hy, 1e-6))
            return ((x + hx) / uv_scale, (hy - y) / uv_scale)

        verts: list[tuple[float, float, float]] = []
        norms: list[tuple[float, float, float]] = []
        uvs: list[tuple[float, float]] = []
        faces: list[list[int]] = []

        # Top flat face fan (center + inset top ring at z = +hz)
        top_center = len(verts)
        verts.append((0.0, 0.0, hz))
        norms.append((0.0, 0.0, 1.0))
        uvs.append(_uv(0.0, 0.0))
        top_start = len(verts)
        inset_xy: list[tuple[float, float]] = []
        for (px, py), (nx, ny) in zip(ring_xy, ring_out_n):
            ix, iy = px - bev * nx, py - bev * ny
            inset_xy.append((ix, iy))
            verts.append((ix, iy, hz))
            norms.append((0.0, 0.0, 1.0))
            uvs.append(_uv(ix, iy))
        for i in range(n_ring):
            j = (i + 1) % n_ring
            faces.append([top_center, top_start + i, top_start + j])

        # Smooth 45-deg beveled top rim band (inset top ring -> outer upper shoulder)
        bev_top_start = len(verts)
        s2 = 1.0 / math.sqrt(2.0)
        for (ix, iy), (nx, ny) in zip(inset_xy, ring_out_n):
            verts.append((ix, iy, hz))
            norms.append((nx * s2, ny * s2, s2))
            uvs.append(_uv(ix, iy))
        bev_bot_start = len(verts)
        for (px, py), (nx, ny) in zip(ring_xy, ring_out_n):
            verts.append((px, py, hz - bev))
            norms.append((nx * s2, ny * s2, s2))
            uvs.append(_uv(px, py))
        for i in range(n_ring):
            j = (i + 1) % n_ring
            faces.append([bev_top_start + i, bev_bot_start + i, bev_bot_start + j])
            faces.append([bev_top_start + i, bev_bot_start + j, bev_top_start + j])

        # Vertical smooth side wall
        side_top = len(verts)
        for (px, py), (nx, ny) in zip(ring_xy, ring_out_n):
            verts.append((px, py, hz - bev))
            norms.append((nx, ny, 0.0))
            uvs.append(_uv(px, py))
        side_bot = len(verts)
        for (px, py), (nx, ny) in zip(ring_xy, ring_out_n):
            verts.append((px, py, -hz))
            norms.append((nx, ny, 0.0))
            uvs.append(_uv(px, py))
        for i in range(n_ring):
            j = (i + 1) % n_ring
            faces.append([side_top + i, side_bot + i, side_bot + j])
            faces.append([side_top + i, side_bot + j, side_top + j])

        mname = f"uvpad_{self._uv_box_count}"
        self._uv_box_count += 1
        me = self.spec.add_mesh(name=mname)
        me.uservert = np.asarray(verts, dtype=np.float32).ravel()
        me.usernormal = np.asarray(norms, dtype=np.float32).ravel()
        me.usertexcoord = np.asarray(uvs, dtype=np.float32).ravel()
        me.userface = np.asarray(faces, dtype=np.int32).ravel()
        me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

        vis_mat = self._mesh_material_for(material) if (tile_m > 0.0 and not fit_uv) else material
        vkw: dict[str, Any] = {
            "name": name if visual_only else f"{name}__vis",
            "type": mujoco.mjtGeom.mjGEOM_MESH,
            "meshname": mname,
            "pos": list(pos),
            "material": vis_mat,
            "contype": 0,
            "conaffinity": 0,
            "group": 0,
            "mass": 0.0,
        }
        if quat is not None:
            vkw["quat"] = list(quat)
        body.add_geom(**vkw)

    def add_tube_mesh(
        self,
        body: Any,
        *,
        name: str,
        points: Sequence[Sequence[float]],
        radius_m: float,
        material: str,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        quat: Sequence[float] | None = None,
        visual_only: bool = True,
        sides: int = 12,
        subdiv: int = 8,
    ) -> None:
        """Build a smooth Catmull-Rom curved tube mesh (cables, wires, hoses, pipes) with smooth normals."""
        ctrl = np.asarray(points, dtype=np.float64)
        if ctrl.ndim != 2 or ctrl.shape[0] < 2 or ctrl.shape[1] != 3:
            raise ValueError(f"tube {name}: requires at least 2 3D control points")

        # Catmull-Rom spline sampling (clamped endpoints)
        padded = np.vstack([ctrl[0:1], ctrl, ctrl[-1:]])
        samples: list[np.ndarray] = []
        for i in range(len(ctrl) - 1):
            p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
            n_sub = max(2, int(subdiv))
            for k in range(n_sub):
                t = k / n_sub
                t2, t3 = t * t, t * t * t
                pt = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                samples.append(pt)
        samples.append(ctrl[-1])
        pts = np.asarray(samples, dtype=np.float64)

        # Parallel-transport Frenet frames along the spline (zero twist!)
        n_pts = len(pts)
        tangents = np.zeros_like(pts)
        tangents[0] = pts[1] - pts[0]
        tangents[-1] = pts[-1] - pts[-2]
        if n_pts > 2:
            tangents[1:-1] = pts[2:] - pts[:-2]
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-9)

        ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u_vec = np.cross(tangents[0], ref)
        u_vec /= max(float(np.linalg.norm(u_vec)), 1e-9)
        v_vec = np.cross(tangents[0], u_vec)

        angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)

        verts: list[np.ndarray] = []
        norms: list[np.ndarray] = []
        uvs: list[tuple[float, float]] = []
        faces: list[list[int]] = []

        arc = 0.0
        for i in range(n_pts):
            if i > 0:
                arc += float(np.linalg.norm(pts[i] - pts[i - 1]))
                t_prev, t_cur = tangents[i - 1], tangents[i]
                axis = np.cross(t_prev, t_cur)
                an = float(np.linalg.norm(axis))
                if an > 1e-7:
                    axis /= an
                    ang = math.atan2(an, float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0)))
                    c, s = math.cos(ang), math.sin(ang)
                    u_vec = u_vec * c + np.cross(axis, u_vec) * s + axis * float(np.dot(axis, u_vec)) * (1.0 - c)
                    u_vec -= t_cur * float(np.dot(u_vec, t_cur))
                    u_vec /= max(float(np.linalg.norm(u_vec)), 1e-9)
                    v_vec = np.cross(t_cur, u_vec)
            for j in range(sides):
                nrm = ca[j] * u_vec + sa[j] * v_vec
                verts.append(pts[i] + float(radius_m) * nrm)
                norms.append(nrm)
                uvs.append((j / sides, arc * 10.0))

        for i in range(n_pts - 1):
            r0 = i * sides
            r1 = (i + 1) * sides
            for j in range(sides):
                jn = (j + 1) % sides
                faces.append([r0 + j, r1 + j, r1 + jn])
                faces.append([r0 + j, r1 + jn, r0 + jn])

        # Flat end caps
        c0 = len(verts)
        verts.append(pts[0])
        norms.append(-tangents[0])
        uvs.append((0.5, 0.0))
        for j in range(sides):
            faces.append([c0, (j + 1) % sides, j])
        c1 = len(verts)
        verts.append(pts[-1])
        norms.append(tangents[-1])
        uvs.append((0.5, 1.0))
        last_ring = (n_pts - 1) * sides
        for j in range(sides):
            faces.append([c1, last_ring + j, last_ring + (j + 1) % sides])

        mname = f"uvtube_{self._uv_box_count}"
        self._uv_box_count += 1
        me = self.spec.add_mesh(name=mname)
        me.uservert = np.asarray(verts, dtype=np.float32).ravel()
        me.usernormal = np.asarray(norms, dtype=np.float32).ravel()
        me.usertexcoord = np.asarray(uvs, dtype=np.float32).ravel()
        me.userface = np.asarray(faces, dtype=np.int32).ravel()
        me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

        vkw: dict[str, Any] = {
            "name": name,
            "type": mujoco.mjtGeom.mjGEOM_MESH,
            "meshname": mname,
            "pos": list(pos),
            "material": material,
            "contype": 0 if visual_only else 1,
            "conaffinity": 0 if visual_only else 1,
            "group": 0,
            "mass": 0.0,
        }
        if quat is not None:
            vkw["quat"] = list(quat)
        body.add_geom(**vkw)

    def _mesh_material_for(self, mat_key: str) -> str:
        """Clone material with `texuniform=False, texrepeat=[1, 1]` so pre-scaled mesh UVs tile at exact metric size."""
        mkey = f"{mat_key}__uv"
        if mkey in self._mat_cache:
            return self._mat_cache[mkey]
        src = next((m for m in self.spec.materials if m.name == mat_key), None)
        if src is None:
            return mat_key
        mat = self.spec.add_material(name=mkey)
        mat.rgba = list(src.rgba)
        mat.roughness = float(src.roughness)
        mat.metallic = float(src.metallic)
        mat.reflectance = float(src.reflectance)
        mat.emission = float(src.emission)
        for role in (
            mujoco.mjtTextureRole.mjTEXROLE_RGB,
            mujoco.mjtTextureRole.mjTEXROLE_NORMAL,
            mujoco.mjtTextureRole.mjTEXROLE_ORM,
        ):
            tname = src.textures[role]
            if tname:
                mat.textures[role] = tname
        mat.texuniform = False
        mat.texrepeat = [1.0, 1.0]
        self._mat_cache[mkey] = mat.name
        return mat.name

    def solid_pbr_material(
        self,
        mat_key: str,
        rgba: Sequence[float],
        *,
        roughness: float = 0.45,
        metallic: float = 0.0,
        emission: float = 0.0,
    ) -> str:
        if mat_key in self._mat_cache:
            return self._mat_cache[mat_key]
        mat = self.spec.add_material(name=mat_key)
        mat.rgba = _srgb_to_linear(rgba)
        mat.roughness = float(roughness)
        mat.metallic = float(metallic)
        if emission > 0.0:
            mat.emission = float(emission)
        self._mat_cache[mat_key] = mat.name
        return mat.name

    # ---- Universal semantic selectors (explicit `material` always takes precedence!) ----
    def floor_material(self, fallback_rgba: Sequence[float], explicit: str | None = None) -> str:
        if explicit:
            return self.preset_material(explicit, color_override=fallback_rgba)
        p = self.place_name
        if any(k in p for k in ("kitchen", "cafe", "bakery", "dining", "bath")):
            return self.preset_material("floor_tile", color_override=fallback_rgba)
        if any(k in p for k in ("workshop", "bench", "lab", "garage", "warehouse", "depot", "factory")):
            return self.preset_material("concrete_worn", color_override=fallback_rgba)
        if any(k in p for k in ("hospital", "ward", "clinic", "pharmacy", "cleanroom", "medical")):
            return self.preset_material("ceramic_tile", color_override=fallback_rgba, tile_m=1.6, roughness=0.28)
        if any(k in p for k in ("park", "garden", "lawn", "farm", "field")):
            return self.preset_material("grass", color_override=fallback_rgba)
        if self.outdoor:
            return self.preset_material("concrete_pavement", color_override=fallback_rgba)
        if any(k in p for k in ("house", "home", "living", "bedroom", "study", "office", "library", "desk")):
            return self.preset_material("wood_plank", color_override=fallback_rgba)
        # Bright, warm default floor (never muddy espresso!) for arbitrary newly authored indoor Places
        return self.preset_material("floor_tile", color_override=fallback_rgba)

    def wall_material(self, room_name: str, fallback_rgba: Sequence[float], explicit: str | None = None) -> str:
        if explicit:
            return self.preset_material(explicit, color_override=fallback_rgba)
        p = self.place_name
        r = room_name.lower()
        if "brick" in r or "brick" in p or "bakery" in p:
            return self.preset_material("brick", color_override=fallback_rgba)
        if "fence" in r or self.outdoor:
            return self.preset_material("concrete_pavement", color_override=fallback_rgba, tile_m=2.2)
        if any(k in p for k in ("workshop", "bench", "garage", "warehouse", "depot", "factory")):
            return self.preset_material("painted_plaster", color_override=fallback_rgba)
        if any(k in p for k in ("hospital", "ward", "clinic", "lab")):
            return self.preset_material("white_stucco", color_override=fallback_rgba, roughness=0.62)
        return self.preset_material("white_plaster", color_override=fallback_rgba)

    def surface_material(
        self,
        surf_name: str,
        fallback_rgba: Sequence[float],
        explicit: str | None = None,
        *,
        roughness: float | None = None,
        metallic: float | None = None,
    ) -> str:
        if explicit:
            return self.preset_material(
                explicit, color_override=fallback_rgba, roughness=roughness, metallic=metallic, max_px=HERO_TEX_PX
            )
        s = surf_name.lower()
        p = self.place_name
        if any(k in s for k in ("marble", "stone", "granite")) or ("counter" in s and "kitchen" in p):
            return self.preset_material("marble", color_override=fallback_rgba, roughness=roughness, metallic=metallic, max_px=HERO_TEX_PX)
        if any(k in s for k in ("esd", "bench", "lab")):
            return self.preset_material("esd_mat", color_override=fallback_rgba, roughness=roughness, metallic=metallic, max_px=HERO_TEX_PX)
        if any(k in s for k in ("steel", "metal", "stainless")):
            return self.preset_material("stainless_steel", color_override=fallback_rgba, roughness=roughness, metallic=metallic, max_px=HERO_TEX_PX)
        if "deck" in s or self.outdoor:
            return self.preset_material("anti_slip_concrete", color_override=fallback_rgba, roughness=roughness, metallic=metallic, max_px=HERO_TEX_PX)
        return self.preset_material("oak_wood", color_override=fallback_rgba, roughness=roughness, metallic=metallic, max_px=HERO_TEX_PX)

    def ramp_or_stair_material(self, name: str, fallback_rgba: Sequence[float], explicit: str | None = None) -> str:
        if explicit:
            return self.preset_material(explicit, color_override=fallback_rgba)
        n = name.lower()
        if "wood" in n or "porch" in n:
            return self.preset_material("wood_plank", color_override=fallback_rgba)
        if "steel" in n or "metal" in n:
            return self.preset_material("brushed_steel", color_override=fallback_rgba)
        return self.preset_material("anti_slip_concrete", color_override=fallback_rgba)

    def heightfield_material(self, name: str, fallback_rgba: Sequence[float], explicit: str | None = None) -> str:
        if explicit:
            return self.preset_material(explicit, color_override=fallback_rgba)
        n = name.lower()
        if any(k in n for k in ("grass", "hill", "meadow", "lawn", "park")):
            return self.preset_material("grass", color_override=fallback_rgba)
        return self.preset_material("gravel", color_override=fallback_rgba)

    def road_material(self, name: str, fallback_rgba: Sequence[float], explicit: str | None = None) -> str:
        if explicit:
            return self.preset_material(explicit, color_override=fallback_rgba)
        return self.preset_material("asphalt", color_override=fallback_rgba)

    def prop_material(
        self,
        prop_name: str,
        fallback_rgba: Sequence[float],
        explicit: str | None = None,
        *,
        roughness: float | None = None,
        metallic: float | None = None,
        emission: float = 0.0,
        tile_m: float | None = None,
    ) -> str:
        if explicit:
            return self.preset_material(
                explicit,
                color_override=fallback_rgba,
                roughness=roughness,
                metallic=metallic,
                emission=emission if emission > 0 else None,
                tile_m=tile_m,
            )
        n = prop_name.lower()
        if "backsplash" in n or "tile" in n:
            return self.preset_material("ceramic_tile", color_override=fallback_rgba, tile_m=tile_m or 0.85, roughness=roughness or 0.18)
        if any(k in n for k in ("cabinet", "knife_block", "cutting_board", "lumber", "pallet", "wood", "desk", "counter", "shelf", "table", "chair")):
            return self.preset_material("kitchen_wood", color_override=fallback_rgba, tile_m=tile_m or 1.0, roughness=roughness or 0.40)
        if "container" in n:
            return self.preset_material("corrugated_iron", color_override=fallback_rgba, tile_m=tile_m or 1.8, roughness=roughness, metallic=metallic)
        if any(k in n for k in ("screen", "monitor", "display", "waveform", "crt")) and emission > 0:
            return self.preset_material("emissive_screen", color_override=fallback_rgba, emission=emission)
        if any(k in n for k in ("led", "light_panel", "lamp_bar")) or emission >= 0.35:
            return self.preset_material("led_panel", color_override=fallback_rgba, emission=max(emission, 0.45))
        if any(k in n for k in ("faucet", "sink", "chrome", "pole", "iv_", "rail", "handle", "beam", "ibeam", "pipe")):
            return self.preset_material("chrome" if ("faucet" in n or "chrome" in n or "pole" in n) else "stainless_steel",
                                        color_override=fallback_rgba, roughness=roughness, metallic=metallic)
        if any(k in n for k in ("fridge", "microwave", "med_cart", "scaffold", "rack", "steel", "pegboard", "espresso", "toaster", "generator")):
            return self.solid_pbr_material(
                f"p_metal_{n}", fallback_rgba,
                roughness=0.24 if roughness is None else float(roughness),
                metallic=0.80 if metallic is None else float(metallic),
                emission=emission,
            )
        if any(k in n for k in ("tool_chest", "barrel", "extinguisher", "cone", "barrier", "hazard")):
            return self.solid_pbr_material(
                f"p_coat_{n}", fallback_rgba,
                roughness=0.26 if roughness is None else float(roughness),
                metallic=0.45 if metallic is None else float(metallic),
                emission=emission,
            )
        if any(k in n for k in ("bed", "mattress", "blanket", "pillow", "sofa", "couch", "rug", "towel", "curtain")):
            return self.preset_material("fabric_linen", color_override=fallback_rgba, tile_m=tile_m or 0.85, roughness=roughness)
        if any(k in n for k in ("oscilloscope", "solder", "console", "monitor", "pc", "printer", "laptop")):
            return self.solid_pbr_material(
                f"p_inst_{n}", fallback_rgba,
                roughness=0.30 if roughness is None else float(roughness),
                metallic=0.45 if metallic is None else float(metallic),
                emission=emission,
            )
        if any(k in n for k in ("mug", "cup", "plate", "bowl", "ceramic", "vase", "bottle", "soap", "sanitizer")):
            return self.solid_pbr_material(
                f"p_cer_{n}", fallback_rgba,
                roughness=0.14 if roughness is None else float(roughness),
                metallic=0.05 if metallic is None else float(metallic),
                emission=emission,
            )
        if any(k in n for k in ("glass", "window")):
            return self.preset_material("glass_tinted", color_override=fallback_rgba, roughness=roughness, metallic=metallic)
        if any(k in n for k in ("pad_mark", "stripe", "line", "tape", "mat")):
            return self.solid_pbr_material(
                f"p_mark_{n}", fallback_rgba,
                roughness=0.58 if roughness is None else float(roughness),
                metallic=0.04 if metallic is None else float(metallic),
                emission=emission,
            )
        return self.solid_pbr_material(
            f"p_std_{n}", fallback_rgba,
            roughness=0.42 if roughness is None else float(roughness),
            metallic=0.08 if metallic is None else float(metallic),
            emission=emission,
        )


def _resolve_lighting_preset(place: Any, *, outdoor: bool) -> dict[str, Any]:
    """Select calibrated lighting preset (explicit `place.lighting_preset`, else semantic auto-selection)."""
    req = (getattr(place, "lighting_preset", None) or "").strip().lower().replace("-", "_").replace(" ", "_")
    if req in LIGHTING_PRESETS:
        return LIGHTING_PRESETS[req]
    if outdoor:
        return LIGHTING_PRESETS["outdoor_sun"]
    p = (getattr(place, "name", None) or "").lower()
    if any(k in p for k in ("dining", "living", "bedroom", "cafe", "bakery", "restaurant", "home", "house")):
        return LIGHTING_PRESETS["dining_warm"]
    if any(k in p for k in ("workshop", "garage", "warehouse", "depot", "factory", "industrial", "bench")):
        return LIGHTING_PRESETS["workshop_industrial"]
    if any(k in p for k in ("hospital", "ward", "clinic", "medical", "cleanroom", "pharmacy")):
        return LIGHTING_PRESETS["hospital_clean"]
    if any(k in p for k in ("studio", "tabletop", "desk", "lab")):
        return LIGHTING_PRESETS["studio_clean"]
    return LIGHTING_PRESETS["daylight_room"]


def configure_place_lighting_and_filament(
    spec: mujoco.MjSpec,
    place: Any,
    rng: np.random.Generator,
    *,
    outdoor: bool,
) -> None:
    """Add physically calibrated shadow-casting lights + temporally stable Filament PBR to a Place `MjSpec`."""
    sx, sy = float(place.size[0]), float(place.size[1])
    span = max(sx, sy, 4.0)
    spec.stat.extent = max(8.0, span * 0.9)
    spec.visual.map.znear = 0.025 / spec.stat.extent
    spec.visual.map.zfar = (260.0 if outdoor else 60.0) / spec.stat.extent

    preset = _resolve_lighting_preset(place, outdoor=outdoor)
    exp = getattr(place, "exposure", None)
    if exp is None:
        exp = float(preset["exposure"])

    # Apply temporally stable Filament SSAO, 4K PCF/PCSS shadows, Khronos PBR Neutral & high-contrast HDRI/Studio IBL
    filament.apply_filament_settings(
        spec,
        open_sky=outdoor,
        hdri_path=getattr(place, "hdri", None),
        sky_yaw_deg=float(getattr(place, "sky_yaw_deg", 0.0) or 0.0),
        fog=(outdoor and span >= 14.0),
        exposure=float(exp),
        ibl_intensity=float(preset["ibl_intensity"]),
        shadow_size=4096,
        shadow_type=("pcf" if outdoor else "pcss"),
        tone_mapping="pbr_neutral",
        mood=str(preset["mood"]),
        contrast=float(preset["contrast"]),
        saturation=float(preset["saturation"]),
        temperature=float(preset["temperature"]),
    )

    rand = place.randomize
    lj = float(rand.light_jitter) if rand else 0.0

    if outdoor:
        scale = float(rng.uniform(1.0 - lj, 1.0 + lj)) if lj > 0 else 1.0
        kc = preset["key_color"]
        spec.worldbody.add_light(
            name="sun_yard",
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[sx * 0.6, sy * 0.5, max(16.0, span)],
            dir=[-0.48, -0.35, -0.80],
            ambient=[0.30, 0.32, 0.34],
            diffuse=[min(1.5, kc[0] * scale), min(1.5, kc[1] * scale), min(1.5, kc[2] * scale)],
            specular=[0.35, 0.35, 0.35],
            intensity=float(preset["key_cd"]) * scale,
            bulbradius=float(preset["bulbradius"]),
            castshadow=True,
        )
        return

    # Indoor Places: balanced shadow-casting key spotlight + gentle cool/warm opposite fill (key:IBL ≈ 2.5:1)
    # so fine tabletop objects, utensils, and robot grippers cast crisp, grounded soft contact shadows!
    max_shadow_lights = 1 if span <= 6.5 else 2
    lights = list(place.lights or [])
    room_h = max((float(r.height_m) for r in (place.rooms or [])), default=2.7)
    if not lights:
        lz = max(2.4, room_h - 0.12)
        h_scale = (lz / 2.6) ** 1.65
        kc = preset["key_color"]
        spec.worldbody.add_light(
            name="ceiling_main",
            type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=[sx * 0.5 + 0.35, sy * 0.5 - 0.25, lz],
            dir=[-0.18, 0.12, -0.97],
            ambient=[0.26, 0.26, 0.26],
            diffuse=list(kc),
            specular=[0.32, 0.32, 0.32],
            intensity=float(preset["key_cd"]) * h_scale,
            range=max(14.0, span * 1.25),
            cutoff=80.0,
            softness=0.52,
            bulbradius=float(preset["bulbradius"]),
            castshadow=True,
        )
        if float(preset["fill_cd"]) > 0.0:
            fc = preset["fill_color"]
            spec.worldbody.add_light(
                name="window_fill",
                type=mujoco.mjtLightType.mjLIGHT_SPOT,
                pos=[sx * 0.15, sy * 0.80, lz - 0.2],
                dir=[0.35, -0.30, -0.88],
                ambient=[0.0, 0.0, 0.0],
                diffuse=list(fc),
                specular=[0.22, 0.22, 0.22],
                intensity=float(preset["fill_cd"]) * h_scale,
                range=max(14.0, span * 1.3),
                cutoff=88.0,
                softness=0.75,
                bulbradius=0.14,
                castshadow=False,
            )
        return

    for idx, lt in enumerate(lights):
        scale = float(rng.uniform(1.0 - lj, 1.0 + lj)) if lj > 0 else 1.0
        dx, dy, dz = (float(v) for v in lt.dir)
        if abs(dx) < 0.05 and abs(dy) < 0.05:
            dx, dy, dz = (-0.22 if idx % 2 == 0 else 0.18), -0.18, -0.95
        nrm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        lz = max(float(lt.pos[2]), 2.0)
        h_scale = (lz / 2.6) ** 1.65
        default_cd = float(preset["key_cd"]) if idx == 0 else max(4200.0, float(preset["fill_cd"]))
        base_cd = float(lt.intensity) if getattr(lt, "intensity", None) is not None else (default_cd * h_scale)
        spec.worldbody.add_light(
            name=lt.name,
            type=mujoco.mjtLightType.mjLIGHT_SPOT,
            pos=list(lt.pos),
            dir=[dx / nrm, dy / nrm, dz / nrm],
            ambient=[0.24, 0.24, 0.24] if idx == 0 else [0.0, 0.0, 0.0],
            diffuse=[min(1.5, float(c) * scale) for c in lt.diffuse],
            specular=[min(1.5, float(c) * scale) for c in lt.specular],
            intensity=base_cd * scale,
            range=max(14.0, span * 1.25, lz * 4.2),
            cutoff=float(lt.cutoff) if getattr(lt, "cutoff", None) is not None else 80.0,
            softness=float(lt.softness) if getattr(lt, "softness", None) is not None else 0.52,
            bulbradius=float(lt.bulbradius) if getattr(lt, "bulbradius", None) is not None else float(preset["bulbradius"]),
            castshadow=(idx < max_shadow_lights),
        )
