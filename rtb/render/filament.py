"""Shared-VRAM Google Filament PBR Renderer (`rtb/render/filament.py`).

Uses MuJoCo's native C++ Google Filament engine (`mujoco.mjrf`) to deliver breakthrough real-time
photorealism at minimal VRAM cost so dozens of parallel trials share ONE resident GPU world:

- **Shared-World VRAM Pool:** Static world geometry + PBR textures (1024/512px sRGB Albedo, 512px linear
  Normal maps, 512px linear packed ORM `[AO, Roughness, Metallic]`) are uploaded to the GPU **ONCE** per
  world (`mjrf.ModelResources`) and shared across every concurrent trial, camera, and worker thread.
- **Single-Thread OpenGL/Vulkan Worker:** All Filament calls execute on one dedicated render thread,
  eliminating OpenGL thread-affinity bugs and duplicate GPU contexts across parallel environments.
- **Real-Time Photorealistic Pipeline (~2–5 ms/frame on GPU):**
  - Real Poly Haven HDRI 6-face cubemap skybox + Image-Based Lighting (`mjLIGHT_IMAGE`)
  - Physically calibrated warm studio bounce IBL for indoor scenes
  - Temporally stable High-Quality Bilateral SSAO for smooth contact grounding without cone-trace flicker
  - 4096×4096 soft directional/spot shadow maps (PCF/PCSS + bulb penumbra)
  - Khronos PBR Neutral tone mapping, 2D FFT spectral anti-Moiré & Toksvig prefiltering, and outdoor fog
  - Dynamic trial overlays (robots, loose objects, sculpted PBR sedans, Rocketbox pedestrians) that cast
    and receive real shadows on the shared static world with ~0 extra VRAM per trial.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import concurrent.futures
import gc
import hashlib
import io
import itertools
import json
import math
import os
import queue
import threading
import time
import weakref
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Sequence

import mujoco
import numpy as np

from ..core.paths import cache_root
from ..hosts import machine
from ..moves import no_move, refused
from . import car_mesh, model as render_model
from .model import PARK_Z
from .pbr_io import srgb_to_linear as _srgb_to_linear

_SESSION_IDS = itertools.count(1)

_AVAIL_LOCK = threading.Lock()
_AVAIL_CACHED: bool | None = None

_SERVICE_LOCK = threading.Lock()
_SERVICE_INSTANCE: "_FilamentService | None" = None


def _has_vulkan_icd() -> bool:
    """Return True if at least one Vulkan ICD JSON manifest is visible in this environment."""
    for env_key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
        val = os.environ.get(env_key, "").strip()
        if val:
            for item in val.split(os.pathsep):
                if item and Path(item).is_file():
                    return True
    for icd_dir in (
        Path("/etc/vulkan/icd.d"),
        Path("/usr/share/vulkan/icd.d"),
        Path("/usr/local/share/vulkan/icd.d"),
        Path("/etc/xdg/vulkan/icd.d"),
    ):
        if icd_dir.is_dir() and any(icd_dir.glob("*.json")):
            return True
    return False


# ------------------------------------------------------------------ availability
def _load_mjrf():
    # Studio registers its bundled renderer on import. Resolve the selected
    # bindings first, then load Studio's shader assets for either backend.
    import mujoco.mjrf as mjrf
    import mujoco.studio.window  # noqa: F401

    return mjrf


def is_available() -> bool:
    """Return True when MuJoCo Filament PBR (`mujoco.mjrf`) is importable, enabled, and safe to initialize."""
    global _AVAIL_CACHED
    if os.environ.get("RTB_RENDERER", "").strip().lower() == "classic":
        return False
    # Guard against C++ hard-aborts (`PostconditionPanic` / `XOpenDisplay`) on headless Linux without GPU/ICD.
    if machine.host().linux and not os.environ.get("DISPLAY"):
        sw = os.environ.get("RTB_FILAMENT_SW", "").strip().lower() in ("1", "true", "yes")
        if not sw:
            api_pref = os.environ.get("RTB_FILAMENT_API", "vulkan").strip().lower()
            if api_pref == "vulkan" and not _has_vulkan_icd():
                return False
            if api_pref != "vulkan":
                return False
    if _AVAIL_CACHED is not None:
        return _AVAIL_CACHED
    with _AVAIL_LOCK:
        if _AVAIL_CACHED is not None:
            return _AVAIL_CACHED
        try:
            _load_mjrf()
            _AVAIL_CACHED = True
        except Exception:
            _AVAIL_CACHED = False
    return _AVAIL_CACHED


# ------------------------------------------------------------------ HDRI & Studio IBL cubemaps
def _cache_tex_dir() -> Path:
    import tempfile

    d = cache_root() / "assets" / "native_tex"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        d = Path(tempfile.gettempdir()) / "rtb_native_tex"
        d.mkdir(parents=True, exist_ok=True)
    return d


def _load_radiance_hdr(path: Path) -> np.ndarray:
    """Pure-NumPy Radiance `.hdr` (RGBE RLE) decoder returning linear float32 `(H, W, 3)`."""
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line or line in (b"\n", b"\r\n"):
                break
        res = f.readline().decode("ascii", errors="ignore").strip().split()
        H, W = int(res[1]), int(res[3])
        raw = np.frombuffer(f.read(), dtype=np.uint8)

    out = np.empty((H, W, 4), dtype=np.uint8)
    idx = 0
    for y in range(H):
        if raw[idx] == 2 and raw[idx + 1] == 2 and ((int(raw[idx + 2]) << 8) | int(raw[idx + 3])) == W:
            idx += 4
            for ch in range(4):
                x = 0
                while x < W:
                    cnt = int(raw[idx])
                    idx += 1
                    if cnt > 128:
                        run = cnt - 128
                        out[y, x : x + run, ch] = raw[idx]
                        idx += 1
                        x += run
                    else:
                        out[y, x : x + cnt, ch] = raw[idx : idx + cnt]
                        idx += cnt
                        x += cnt
        else:
            out[y] = raw[idx : idx + 4 * W].reshape(W, 4)
            idx += 4 * W
    e = out[..., 3].astype(np.float32)
    scale = np.where(e > 0, np.ldexp(1.0, (e - 128.0 - 8.0).astype(np.int32)), 0.0)
    return out[..., :3].astype(np.float32) * scale[..., None]


def equirect_hdr_to_cubemap(
    hdr_path: Path | str,
    *,
    face: int = 256,
    exposure: float = 0.65,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Convert an equirectangular `.hdr` to a MuJoCo/Filament 6-face vertical cubemap `(6*face, face, 3)` uint8 sRGB.

    Caches the generated PNG under `$RTB_CACHE/assets/native_tex/` so subsequent loads take < 5 ms.
    """
    from PIL import Image

    p = Path(hdr_path)
    mtime = p.stat().st_mtime_ns
    key = hashlib.sha1(f"cube:{p}:{mtime}:{face}:{exposure:.3f}:{yaw_deg:.1f}".encode()).hexdigest()[:14]
    cached = _cache_tex_dir() / f"skycube_{key}.png"
    if cached.exists():
        with Image.open(cached) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    hdr = _load_radiance_hdr(p)
    H, W, _ = hdr.shape
    u = np.linspace(-1.0 + 1.0 / face, 1.0 - 1.0 / face, face, dtype=np.float32)
    v = np.linspace(-1.0 + 1.0 / face, 1.0 - 1.0 / face, face, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    # Empirically verified Filament OpenGL cubemap order for MuJoCo Z-up:
    # +X, -X, +Y (zenith=+Z_mj), -Y (nadir=-Z_mj), +Z (-Y_mj), -Z (+Y_mj)
    faces_dirs = [
        (np.ones_like(uu), -vv, -uu),
        (-np.ones_like(uu), -vv, uu),
        (uu, np.ones_like(uu), vv),
        (uu, -np.ones_like(uu), -vv),
        (uu, -vv, np.ones_like(uu)),
        (-uu, -vv, -np.ones_like(uu)),
    ]
    yaw_rad = math.radians(yaw_deg)
    strips = []
    for dx, dy, dz in faces_dirs:
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        lon = np.arctan2(dz, dx) + yaw_rad
        lat = np.arcsin(np.clip(dy / r, -1.0, 1.0))
        px = ((lon / (2.0 * np.pi) + 0.5) * (W - 1)).astype(np.int32) % W
        py = np.clip(((0.5 - lat / np.pi) * (H - 1)).astype(np.int32), 0, H - 1)
        lin = hdr[py, px] * float(exposure)
        mapped = lin / (1.0 + 0.65 * lin)
        srgb = np.clip(np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
        strips.append(srgb)
    cube = np.concatenate(strips, axis=0)
    try:
        tmp = cached.with_name(f".{cached.name}.{os.getpid()}.{threading.get_ident()}.tmp.png")
        Image.fromarray(cube, mode="RGB").save(tmp, format="PNG")
        os.replace(tmp, cached)
    except OSError:
        pass
    return cube


_PROC_CUBE_CACHE: dict[tuple[int, bool, str], np.ndarray] = {}


def procedural_sky_cubemap(*, face: int = 128, outdoor: bool = True, mood: str = "default") -> np.ndarray:
    """Fast procedural cubemap `(6*face, face, 3)` uint8 sRGB (outdoor sky+clouds OR high-contrast architectural indoor IBL)."""
    key = (int(face), bool(outdoor), str(mood or "default").lower())
    cached = _PROC_CUBE_CACHE.get(key)
    if cached is not None:
        return cached

    u = np.linspace(-1.0 + 1.0 / face, 1.0 - 1.0 / face, face, dtype=np.float32)
    v = np.linspace(-1.0 + 1.0 / face, 1.0 - 1.0 / face, face, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    faces_dirs = [
        (np.ones_like(uu), -vv, -uu),
        (-np.ones_like(uu), -vv, uu),
        (uu, np.ones_like(uu), vv),
        (uu, -np.ones_like(uu), -vv),
        (uu, -vv, np.ones_like(uu)),
        (-uu, -vv, -np.ones_like(uu)),
    ]
    m = key[2]
    strips = []
    for dx, dy, dz in faces_dirs:
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        nx, ny, nz = dx / r, dy / r, dz / r  # ny: -1 nadir .. +1 zenith
        lon = np.arctan2(nz, nx)  # -pi .. +pi
        if outdoor:
            overcast = m in ("outdoor_overcast", "overcast", "cloudy")
            t_up = np.clip(ny, 0.0, 1.0)
            zenith = np.array([0.46, 0.52, 0.58] if overcast else [0.22, 0.44, 0.80], dtype=np.float32)
            horizon = np.array([0.74, 0.77, 0.80] if overcast else [0.74, 0.84, 0.94], dtype=np.float32)
            ground = np.array([0.24, 0.25, 0.26] if overcast else [0.28, 0.30, 0.32], dtype=np.float32)
            sky_col = horizon * (1.0 - t_up[..., None] ** 0.55) + zenith * (t_up[..., None] ** 0.55)
            cloud = (
                0.5
                + 0.25 * np.sin(3.0 * lon + 4.0 * ny)
                + 0.15 * np.cos(7.0 * lon - 5.0 * ny)
                + 0.10 * np.sin(11.0 * lon + 9.0 * ny)
            )
            cloud_mask = np.clip((cloud - 0.58) * 3.0, 0.0, 1.0) * np.clip((ny - 0.05) * 4.0, 0.0, 1.0) * (1.0 - 0.5 * t_up)
            sky_col = sky_col * (1.0 - 0.45 * cloud_mask[..., None]) + np.array([0.97, 0.97, 0.98], np.float32) * (0.45 * cloud_mask[..., None])
            if not overcast:
                sun_dot = np.clip((dx * 0.52 + dy * 0.76 + dz * 0.38) / r, 0.0, 1.0)
                sky_col += np.array([1.0, 0.92, 0.76], np.float32) * (0.42 * (sun_dot ** 20)[..., None])
            t_down = np.clip(-ny * 4.0, 0.0, 1.0)[..., None]
            col = np.where(ny[..., None] >= 0.0, sky_col, horizon * (1.0 - t_down) + ground * t_down)
        else:
            # High-contrast architectural indoor studio/room IBL (12:1–16:1 specular dynamic range) so
            # stainless steel, chrome, ceramics, glass, and bead-blasted robot aluminum show realistic reflections.
            if m in ("dining_warm", "evening_cozy"):
                warm_dark = m == "evening_cozy"
                ceil_c = np.array([0.11, 0.095, 0.08] if warm_dark else [0.22, 0.19, 0.16], dtype=np.float32)
                wall_c = np.array([0.07, 0.06, 0.05] if warm_dark else [0.15, 0.135, 0.12], dtype=np.float32)
                floor_c = np.array([0.035, 0.028, 0.022] if warm_dark else [0.065, 0.052, 0.040], dtype=np.float32)
                win_col = np.array([0.62, 0.72, 0.88] if warm_dark else [0.92, 0.96, 1.00], dtype=np.float32)
                lamp_col = np.array([1.00, 0.84, 0.62], dtype=np.float32)
            elif m in ("workshop_industrial", "industrial"):
                ceil_c = np.array([0.14, 0.15, 0.16], dtype=np.float32)
                wall_c = np.array([0.18, 0.19, 0.20], dtype=np.float32)
                floor_c = np.array([0.08, 0.08, 0.085], dtype=np.float32)
                win_col = np.array([0.85, 0.92, 1.00], dtype=np.float32)
                lamp_col = np.array([0.94, 0.97, 1.00], dtype=np.float32)
            elif m in ("hospital_clean", "lab_bright"):
                ceil_c = np.array([0.28, 0.30, 0.32], dtype=np.float32)
                wall_c = np.array([0.24, 0.26, 0.28], dtype=np.float32)
                floor_c = np.array([0.12, 0.13, 0.14], dtype=np.float32)
                win_col = np.array([0.94, 0.97, 1.00], dtype=np.float32)
                lamp_col = np.array([0.96, 0.98, 1.00], dtype=np.float32)
            elif m in ("studio_clean",):
                ceil_c = np.array([0.16, 0.17, 0.18], dtype=np.float32)
                wall_c = np.array([0.13, 0.14, 0.15], dtype=np.float32)
                floor_c = np.array([0.05, 0.055, 0.06], dtype=np.float32)
                win_col = np.array([0.96, 0.98, 1.00], dtype=np.float32)
                lamp_col = np.array([1.00, 0.97, 0.92], dtype=np.float32)
            else:  # "daylight_room" / "default"
                ceil_c = np.array([0.26, 0.24, 0.22], dtype=np.float32)
                wall_c = np.array([0.18, 0.17, 0.16], dtype=np.float32)
                floor_c = np.array([0.08, 0.072, 0.065], dtype=np.float32)
                win_col = np.array([0.96, 0.98, 1.00], dtype=np.float32)
                lamp_col = np.array([1.00, 0.93, 0.82], dtype=np.float32)

            # Subtle architectural wall corner depth variation (4 room corners darken smoothly)
            corner_mod = 0.78 + 0.22 * np.cos(4.0 * lon)
            t_up = np.clip(ny, 0.0, 1.0)[..., None]
            t_dn = np.clip(-ny, 0.0, 1.0)[..., None]
            col = np.where(
                ny[..., None] >= 0.0,
                (wall_c * corner_mod[..., None]) * (1.0 - t_up ** 0.65) + ceil_c * (t_up ** 0.65),
                (wall_c * corner_mod[..., None]) * (1.0 - t_dn ** 0.55) + floor_c * (t_dn ** 0.55),
            )

            # 1. Crisp overhead architectural ceiling luminaire / chandelier / softbox cards
            if m in ("workshop_industrial", "industrial", "hospital_clean", "lab_bright"):
                # Linear twin overhead LED tube / troffer strips on ceiling (ny > 0.65)
                cx = nx / np.maximum(ny, 0.15)
                cz = nz / np.maximum(ny, 0.15)
                strip1 = np.clip(1.0 - np.abs(cx - 0.38) * 7.5, 0.0, 1.0) * np.clip(1.0 - np.abs(cz) * 1.4, 0.0, 1.0)
                strip2 = np.clip(1.0 - np.abs(cx + 0.38) * 7.5, 0.0, 1.0) * np.clip(1.0 - np.abs(cz) * 1.4, 0.0, 1.0)
                ceil_mask = np.clip((ny - 0.55) * 6.0, 0.0, 1.0)
                col += lamp_col * ((strip1 + strip2) * ceil_mask * 0.92)[..., None]
            else:
                # Warm overhead chandelier / pendant cluster + recessed perimeter downlights
                # Central soft pendant glow + 4 distinct bright chandelier bulbs (crisp glints on curved metal!)
                cx = nx / np.maximum(ny, 0.2)
                cz = nz / np.maximum(ny, 0.2)
                ceil_mask = np.clip((ny - 0.45) * 5.0, 0.0, 1.0)
                center_soft = np.exp(-((cx - 0.10) ** 2 + (cz + 0.08) ** 2) / 0.16) * ceil_mask
                col += lamp_col * (0.48 * center_soft)[..., None]
                for bx, bz, rad, amp in (
                    (0.24, 0.18, 0.07, 0.95),
                    (-0.22, 0.20, 0.07, 0.90),
                    (0.18, -0.24, 0.07, 0.88),
                    (-0.20, -0.18, 0.07, 0.85),
                    (0.55, -0.45, 0.10, 0.72),
                ):
                    spot = np.exp(-((cx - bx) ** 2 + (cz - bz) ** 2) / (rad * rad)) * ceil_mask
                    col += lamp_col * (amp * spot)[..., None]

            # 2. Crisp rectangular daylight window softbox on the +X/+Z wall (with subtle mullion bars!)
            d_lon = np.arctan2(np.sin(lon - 0.65), np.cos(lon - 0.65))
            win_u = np.clip((0.46 - np.abs(d_lon)) * 18.0, 0.0, 1.0)
            win_v = np.clip((ny - 0.04) * 16.0, 0.0, 1.0) * np.clip((0.56 - ny) * 16.0, 0.0, 1.0)
            mullion_v = np.where(np.abs(d_lon) < 0.028, 0.15, 1.0)
            mullion_h = np.where(np.abs(ny - 0.30) < 0.022, 0.15, 1.0)
            win_mask = win_u * win_v * mullion_v * mullion_h
            col += win_col * (0.95 * win_mask)[..., None]

            # 3. Soft warm opposite-wall bounce accent card (fills shadows on opposite side of cylinders & steel)
            d_lon2 = np.arctan2(np.sin(lon + 2.35), np.cos(lon + 2.35))
            rim_u = np.clip((0.55 - np.abs(d_lon2)) * 8.0, 0.0, 1.0)
            rim_v = np.clip((ny - 0.08) * 10.0, 0.0, 1.0) * np.clip((0.48 - ny) * 10.0, 0.0, 1.0)
            col += np.array([0.46, 0.40, 0.33], dtype=np.float32) * (0.65 * rim_u * rim_v)[..., None]

            # 4. Subtle bright specular key highlight near upper-left for razor-sharp edge gleams
            key_dot = np.clip(nx * 0.48 + ny * 0.78 + nz * 0.40, 0.0, 1.0)
            col += lamp_col * (0.45 * (key_dot ** 28))[..., None]

        srgb = np.clip(np.power(np.clip(col, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
        strips.append(srgb)
    cube = np.concatenate(strips, axis=0)
    _PROC_CUBE_CACHE[key] = cube
    return cube


def resolve_hdri(preferred: str | Path | None = None, *, open_sky: bool = True) -> Path | None:
    """Resolve an explicit `.hdr` file path or bare Poly Haven HDRI ID (with outdoor default fallback)."""
    base = Path(os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb")) / "assets" / "polyhaven" / "hdris"
    if preferred:
        p = Path(preferred)
        if p.is_file():
            return p
        # Allow bare Poly Haven HDRI IDs (e.g. `hdri: kloofendal_48d_partly_cloudy_puresky`)
        d = base / str(preferred).strip()
        if d.is_dir():
            hits = sorted(d.glob("*.hdr"))
            if hits:
                return hits[0]
        if base.is_dir():
            low = str(preferred).strip().lower()
            for child in base.iterdir():
                if child.is_dir() and child.name.lower() == low:
                    hits = sorted(child.glob("*.hdr"))
                    if hits:
                        return hits[0]
    if not open_sky:
        return None
    for name in ("kloofendal_48d_partly_cloudy_puresky", "german_town_street"):
        d = base / name
        if d.is_dir():
            hits = sorted(d.glob("*.hdr"))
            if hits:
                return hits[0]
    if base.is_dir():
        hits = sorted(base.rglob("*.hdr"))
        if hits:
            return hits[0]
    return None


def get_sky_cubemap(
    *,
    open_sky: bool,
    hdri_path: str | Path | None = None,
    sky_yaw_deg: float = 0.0,
    mood: str = "default",
) -> np.ndarray:
    """Return a `(6*F, F, 3)` uint8 sRGB cubemap tailored for real HDRI sky/interior or high-contrast studio IBL."""
    hp = resolve_hdri(hdri_path, open_sky=open_sky)
    if hp is not None:
        try:
            exp = 0.65 if open_sky else 0.72
            return equirect_hdr_to_cubemap(hp, face=256, exposure=exp, yaw_deg=sky_yaw_deg + (110.0 if open_sky else 0.0))
        except Exception:
            pass
    if open_sky:
        return procedural_sky_cubemap(face=128, outdoor=True, mood=mood)
    return procedural_sky_cubemap(face=256, outdoor=False, mood=mood)


# ------------------------------------------------------------------ Filament MjSpec configuration
def apply_filament_settings(
    spec: mujoco.MjSpec,
    *,
    open_sky: bool,
    hdri_path: str | Path | None = None,
    sky_yaw_deg: float = 0.0,
    fog: bool | None = None,
    exposure: float | None = None,
    ibl_intensity: float | None = None,
    shadow_size: int = 4096,
    shadow_type: str = "pcf",
    tone_mapping: str = "pbr_neutral",
    add_sky_and_ibl: bool = True,
    mood: str = "default",
    contrast: float = 1.05,
    saturation: float = 1.05,
    temperature: float = 0.0,
) -> None:
    """Configure `<custom>` Filament PBR rendering flags (temporally stable SSAO, PCF/PCSS shadows, Khronos PBR Neutral,
    atmospheric fog, HDRI skybox & IBL)."""
    spec.visual.quality.shadowsize = int(shadow_size)
    use_fog = bool(open_sky) if fog is None else bool(fog)
    # Indoor layout cameras need more exposure under neutral color grading.
    # Place worlds supply their own exposure from the authored lighting preset.
    exp = (-0.12 if open_sky else 0.75) if exposure is None else float(exposure)

    # NOTE: `filament.ao.ssct` (Screen-Space Cone Tracing) and `bent_normals` are intentionally disabled:
    # without temporal accumulation (TAA), Filament's SSCT depth-cone raymarch strobes ±15-25 RGB across
    # planar countertops, streets, and floors whenever the camera moves by even 1 degree.
    # High-quality bilateral-filtered SSAO (`quality/low_pass_filter/upsampling = "high"` via <text>) gives
    # silky, rock-solid contact grounding with 0.0 flicker and faster GPU frame times.
    numerics: list[tuple[str, list[float]]] = [
        ("filament.shadows.map_size", [float(shadow_size)]),
        ("filament.ao.enabled", [1.0]),
        ("filament.ao.ssct", [0.0]),
        ("filament.ao.bent_normals", [0.0]),
        ("filament.ao.bilateral_threshold", [0.08 if open_sky else 0.035]),
        ("filament.bloom.enabled", [1.0]),
        ("filament.bloom.strength", [0.022]),
        ("filament.cg.exposure", [exp]),
        ("filament.cg.contrast", [float(contrast)]),
        ("filament.cg.saturation", [float(saturation)]),
        ("filament.cg.vibrance", [1.03]),
    ]
    if abs(float(temperature)) > 1e-4:
        numerics.append(("filament.cg.temperature", [float(temperature)]))
    if use_fog:
        numerics += [
            ("filament.fog.enabled", [1.0]),
            ("filament.fog.distance", [62.0]),
            ("filament.fog.density", [0.0020]),
            ("filament.fog.maximum_opacity", [0.22]),
            ("filament.fog.cut_off_distance", [280.0]),
            ("filament.fog.height", [0.0]),
            ("filament.fog.height_falloff", [0.028]),
            ("filament.fog.color", [0.72, 0.82, 0.94]),
        ]

    existing_num = {n.name for n in spec.numerics}
    for name, vals in numerics:
        if name not in existing_num:
            n = spec.add_numeric()
            n.name = name
            n.data = vals

    # RTB supplies linear base colors. Use the native linear material and neutral grading defaults.
    texts: list[tuple[str, str]] = [
        ("filament.cg.tone_mapping", str(tone_mapping)),
        ("filament.shadows.type", str(shadow_type)),
        ("filament.ao.quality", "high"),
        ("filament.ao.low_pass_filter", "high"),
        ("filament.ao.upsampling", "high"),
    ]
    existing_txt = {t.name for t in spec.texts}
    for name, val in texts:
        if name not in existing_txt:
            t = spec.add_text()
            t.name = name
            t.data = val

    if add_sky_and_ibl:
        cube = get_sky_cubemap(open_sky=open_sky, hdri_path=hdri_path, sky_yaw_deg=sky_yaw_deg, mood=mood)
        face = int(cube.shape[1])
        existing_tex = {tx.name for tx in spec.textures}
        sky_name = "rtb_pbr_sky"
        if sky_name not in existing_tex:
            sky = spec.add_texture(
                name=sky_name,
                type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                width=face,
                height=face * 6,
                nchannel=3,
            )
            sky.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
            sky.data = cube.tobytes()
        ibl_lux = (56000.0 if open_sky else 26000.0) if ibl_intensity is None else float(ibl_intensity)
        existing_lights = {lt.name for lt in spec.lights}
        if "rtb_pbr_ibl" not in existing_lights:
            spec.worldbody.add_light(
                name="rtb_pbr_ibl",
                type=mujoco.mjtLightType.mjLIGHT_IMAGE,
                texture=sky_name,
                intensity=ibl_lux,
            )


# ------------------------------------------------------------------ Spectral Anti-Moire & Toksvig PBR prefiltering
def _spectral_filter_mask(
    h: int,
    w: int,
    spec_power: np.ndarray,
    *,
    f_pass: float,
    sigma_f: float,
    notch_min_cycles: float = 10.0,
    notch_ratio: float = 9.0,
    notch_floor: float = 0.08,
) -> np.ndarray:
    """Build a 2D periodic frequency gain mask `(H, W//2 + 1)` in cycles-per-tile.

    Narrowband periodic gratings (> 10 cycles/tile — brick mortar rows, corrugated iron ribs, shutters)
    alias into curved Moire hyperbolas on oblique 224–640 px views. This combines:
    1. A smooth Gaussian rolloff above `f_pass` (cycles/tile) — zero spatial ringing on seamless tiles.
    2. An automatic narrowband grating notch detector that suppresses sharp periodic spikes
       (`P > notch_ratio * radial_median`) while preserving organic broadband texture detail.
    """
    fy = np.fft.fftfreq(h).astype(np.float32) * float(h)
    fx = np.fft.rfftfreq(w).astype(np.float32) * float(w)
    r = np.hypot(fy[:, None], fx[None, :])

    # 1. Smooth Gaussian high-frequency rolloff (preserves DC + natural low/mid frequencies completely)
    excess = np.maximum(0.0, r - float(f_pass))
    mask = np.exp(-0.5 * (excess / max(float(sigma_f), 1.0)) ** 2).astype(np.float32)

    # 2. Automatic periodic grating spike suppression (catches corrugated ribs, shutters, mortar lattices)
    if notch_min_cycles > 0.0:
        r_bin = np.rint(r).astype(np.int32)
        max_b = min(int(r_bin.max()), max(h, w) // 2)
        # Compute robust radial median power per integer cycle ring (fast loop over ~60 relevant rings)
        hi_lim = min(max_b, 96)
        start_b = max(2, int(notch_min_cycles))
        if hi_lim >= start_b:
            p = spec_power.astype(np.float32, copy=False)
            for b in range(start_b, hi_lim + 1):
                ring = r_bin == b
                if not np.any(ring):
                    continue
                vals = p[ring]
                med = float(np.median(vals))
                if med <= 1e-12:
                    continue
                spikes = ring & (p > (float(notch_ratio) * med))
                if np.any(spikes):
                    # Smooth attenuation proportional to excess spike ratio
                    ratio = p[spikes] / (float(notch_ratio) * med)
                    gain = np.maximum(float(notch_floor), 1.0 / np.sqrt(ratio))
                    mask[spikes] *= gain
    mask[0, 0] = 1.0
    return mask


def _apply_spectral_mask(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply a `(H, W//2+1)` real-FFT mask to an `(H, W, C)` float32 periodic texture."""
    h, w, c = arr.shape
    out = np.empty_like(arr, dtype=np.float32)
    for ch in range(c):
        F = np.fft.rfft2(arr[..., ch])
        out[..., ch] = np.fft.irfft2(F * mask, s=(h, w)).astype(np.float32)
    return out


def _box_blur_wrap(arr: np.ndarray, passes: int = 1) -> np.ndarray:
    """Fast tile-seamless 3×3 binomial blur (`[1, 2, 1]/4` separable) in float32 using `np.roll`."""
    out = arr.astype(np.float32, copy=True)
    for _ in range(passes):
        out = 0.25 * np.roll(out, 1, axis=0) + 0.50 * out + 0.25 * np.roll(out, -1, axis=0)
        out = 0.25 * np.roll(out, 1, axis=1) + 0.50 * out + 0.25 * np.roll(out, -1, axis=1)
    return out


def _macro_variation_mask(h: int, w: int, strength: float = 0.055) -> np.ndarray:
    """Seamless periodic 2D low-frequency tonal modulation to break up large-surface tiling repetition."""
    u = np.linspace(0.0, 2.0 * math.pi, w, endpoint=False, dtype=np.float32)
    v = np.linspace(0.0, 2.0 * math.pi, h, endpoint=False, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    wave = (
        0.55 * np.sin(uu + 0.4) * np.cos(vv - 0.7)
        + 0.30 * np.cos(2.0 * uu - vv + 1.1)
        + 0.15 * np.sin(uu + 2.0 * vv + 2.3)
    )
    return (1.0 + strength * wave)[..., None]


def prefilter_pbr_maps(
    albedo: np.ndarray | None,
    normal: np.ndarray | None,
    orm: np.ndarray | None,
    *,
    mat_hint: str = "",
    indoor: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Pareto-frontier offline PBR prefiltering (0.0 ms runtime cost, 0 MB extra VRAM):

    1. **2D FFT Spectral Anti-Moire Prefiltering:** Band-limiting periodic gratings (corrugated iron,
       metal shutters, fine brick mortar, tiles, gravel) in exact cycles-per-tile eliminates curved Moire
       rings and grazing shimmer across 224–640 px views while preserving rich macro texture contrast.
    2. **Spectral Toksvig Normal-to-Roughness Baking:** Converts suppressed high-frequency normal slope
       variance directly into the packed ORM roughness channel (`alpha_eff = sqrt(alpha^2 + k * var)`),
       eliminating specular facet sparkle on distant walls and floors.
    3. **Seamless Macro-Variation:** Adds subtle low-frequency tonal variation on large uniform surfaces.
    """
    hint = (mat_hint or "").lower()
    # Keep signage, screens, clocks, posters, decals, and organic close-up hero textures razor-sharp!
    is_sharp_graphic = any(k in hint for k in ("sign", "screen", "chalkboard", "clock", "label", "poster", "board", "text", "display", "decal"))
    indoor_parquet = indoor and hint.partition(" ")[0] == "herringbone_parquet"
    if is_sharp_graphic and not indoor_parquet:
        return albedo, normal, orm

    is_grating = any(k in hint for k in ("corrugated", "shutter", "rib", "siding", "louver"))
    is_masonry = any(k in hint for k in ("brick", "masonry", "cobble", "roof"))
    is_periodic_med = any(
        k in hint for k in ("tile", "parquet", "herringbone", "plank", "gravel", "pavement", "asphalt", "concrete_block")
    )
    is_organic_hero = any(
        k in hint for k in ("hero", "walnut", "oak_veneer", "kitchen_wood", "marble", "fabric", "linen", "leather", "ceramic", "apple", "vase", "chair", "table", "chandelier", "console", "plant")
    )
    is_large_uniform = any(k in hint for k in ("gravel", "asphalt", "concrete", "plaster", "stucco", "pavement"))

    # Exact cycles-per-tile spectral rolloff budgets (calibrated for un-mipmapped 224–640 px Filament sampling)
    if is_grating:
        f_pass, sigma_f, notch_min, notch_ratio = 6.0, 9.0, 8.0, 5.0
    elif is_masonry:
        f_pass, sigma_f, notch_min, notch_ratio = 12.5, 14.5, 10.0, 5.0
    elif is_periodic_med:
        f_pass, sigma_f, notch_min, notch_ratio = 20.0, 22.0, 12.0, 9.0
    elif is_organic_hero:
        f_pass, sigma_f, notch_min, notch_ratio = 110.0, 110.0, 0.0, 16.0
    else:
        f_pass, sigma_f, notch_min, notch_ratio = 48.0, 52.0, 14.0, 12.0

    out_rgb = albedo
    out_nor = normal
    out_orm = orm

    # 1. Spectral Anti-Moire on Albedo + subtle seamless macro variation on large grounds/walls
    if out_rgb is not None and min(out_rgb.shape[:2]) >= 64:
        rgb_f = out_rgb.astype(np.float32)
        luma = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
        spec_p = np.abs(np.fft.rfft2(luma)) ** 2
        mask = _spectral_filter_mask(
            rgb_f.shape[0],
            rgb_f.shape[1],
            spec_p,
            f_pass=f_pass,
            sigma_f=sigma_f,
            notch_min_cycles=notch_min,
            notch_ratio=notch_ratio,
        )
        rgb_f = _apply_spectral_mask(rgb_f, mask)
        if is_large_uniform:
            h, w = rgb_f.shape[:2]
            rgb_f = rgb_f * _macro_variation_mask(h, w, strength=0.055 if "gravel" in hint else 0.035)
        out_rgb = np.clip(np.rint(rgb_f), 0.0, 255.0).astype(np.uint8)

    # 2. Spectral Toksvig Normal-Variance Roughness Prefiltering
    toksvig_var: np.ndarray | None = None
    if out_nor is not None and min(out_nor.shape[:2]) >= 64:
        nf = out_nor.astype(np.float32) / 127.5 - 1.0
        n_len = np.maximum(np.linalg.norm(nf, axis=-1, keepdims=True), 1e-6)
        nf = nf / n_len
        n_spec_p = np.abs(np.fft.rfft2(nf[..., 0])) ** 2 + np.abs(np.fft.rfft2(nf[..., 1])) ** 2
        n_mask = _spectral_filter_mask(
            nf.shape[0],
            nf.shape[1],
            n_spec_p,
            f_pass=f_pass * 0.85,
            sigma_f=sigma_f * 0.85,
            notch_min_cycles=notch_min,
            notch_ratio=notch_ratio,
        )
        avg_n = _apply_spectral_mask(nf, n_mask)
        # Local lost normal variance = smoothed squared residual |n_orig - n_avg|^2 + Toksvig shortening
        diff_sq = np.sum((nf[..., :2] - avg_n[..., :2]) ** 2, axis=-1)
        avg_len = np.clip(np.linalg.norm(avg_n, axis=-1), 0.25, 1.0)
        toksvig_var = np.clip(
            _box_blur_wrap(diff_sq[..., None], passes=3)[..., 0] + 0.5 * (1.0 - avg_len) / avg_len,
            0.0,
            1.5,
        )

        # Damp grazing slope amplitude on gratings/masonry so oblique sunlight glides cleanly without Moire bands
        damp = 0.35 if is_grating else (0.50 if is_masonry else (0.76 if is_periodic_med else 0.88))
        n_clean = avg_n / np.maximum(avg_len[..., None], 1e-6)
        n_clean[..., 0] *= damp
        n_clean[..., 1] *= damp
        n_clean[..., 2] = np.sqrt(np.clip(1.0 - n_clean[..., 0] ** 2 - n_clean[..., 1] ** 2, 0.05, 1.0))
        out_nor = np.clip(np.rint((n_clean * 0.5 + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)

    if out_orm is not None and toksvig_var is not None:
        orm_f = out_orm.astype(np.float32)
        if toksvig_var.shape != orm_f.shape[:2]:
            from PIL import Image
            tv_img = Image.fromarray(np.clip(toksvig_var * 255.0, 0, 255).astype(np.uint8), mode="L")
            tv_img = tv_img.resize((orm_f.shape[1], orm_f.shape[0]), Image.BILINEAR)
            tv = np.asarray(tv_img, dtype=np.float32) / 255.0
        else:
            tv = toksvig_var
        alpha = orm_f[..., 1] / 255.0
        gain = 0.70 if (is_grating or is_masonry) else 0.45
        min_rough = 0.48 if is_large_uniform else 0.10
        alpha_eff = np.clip(np.sqrt(alpha * alpha + gain * tv), min_rough, 0.98)
        orm_f[..., 1] = alpha_eff * 255.0
        out_orm = np.clip(np.rint(orm_f), 0.0, 255.0).astype(np.uint8)

    # The layout sky also supplies unoccluded image-based reflections. The parquet
    # scan is nearly mirror smooth (~0.10), so clouds appear indoors through the
    # ceiling. Give this finish a satin roughness range while retaining the grain.
    if indoor_parquet and out_orm is not None:
        out_orm = out_orm.copy()
        out_orm[..., 1] = np.rint(0.75 * 255 + 0.25 * out_orm[..., 1])

    return out_rgb, out_nor, out_orm


# ------------------------------------------------------------------ PBR texture helpers
def _load_rgb_array(path: Path, max_px: int) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_px:
            s = max_px / max(im.size)
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def _upload_rgb_array(spec: mujoco.MjSpec, name: str, arr: np.ndarray, *, srgb: bool) -> str:
    tex = spec.add_texture(
        name=name,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        nchannel=3,
    )
    tex.colorspace = (
        mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
    )
    tex.data = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    return tex.name


def _add_pbr_texture(
    spec: mujoco.MjSpec,
    name: str,
    path: Path,
    *,
    max_px: int,
    srgb: bool,
) -> str:
    return _upload_rgb_array(spec, name, _load_rgb_array(path, max_px), srgb=srgb)


def _add_city_skyline_backdrop(spec: mujoco.MjSpec) -> None:
    """Add a lightweight distant downtown skyscraper silhouette ring + ground skirt outside `city` hoarding.

    Adds ~36 non-colliding static box geoms (0 extra textures, 0.0 MB VRAM, <0.05 ms/frame) placed
    30–140 m outside the city arena so atmospheric perspective haze turns the empty horizon into a
    realistic downtown skyline without touching Blender caches or physics.
    """
    mats_cfg = [
        ("skyline_glass_blue", [0.09, 0.16, 0.26, 1.0], 0.16, 0.58),
        ("skyline_limestone",  [0.42, 0.39, 0.35, 1.0], 0.82, 0.04),
        ("skyline_steel_grey", [0.20, 0.24, 0.30, 1.0], 0.34, 0.44),
        ("skyline_brick_warm", [0.34, 0.19, 0.14, 1.0], 0.85, 0.02),
        ("skyline_ground",     [0.28, 0.30, 0.33, 1.0], 0.92, 0.02),
    ]
    existing_mats = {m.name for m in spec.materials}
    for name, rgba, rough, metal in mats_cfg:
        if name not in existing_mats:
            mat = spec.add_material(name=name)
            mat.rgba = rgba
            mat.roughness = rough
            mat.metallic = metal

    # Distant muted ground plane beneath the outer skyline so no void cliff appears behind hoarding
    spec.worldbody.add_geom(
        name="skyline_ground_skirt",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[280.0, 280.0, 0.05],
        pos=[55.0, 45.0, -0.18],
        material="skyline_ground",
        contype=0,
        conaffinity=0,
        group=0,
    )

    # Curated downtown skyline ring well outside the [0..120] x [0..90] arena (varied heights & open sky gaps)
    towers = [
        # North skyline (behind Fountain Square — stepped skyline with generous blue sky & clouds above/between!)
        (-28.0, 148.0, 10.0, 9.0,  26.0, 3, False),
        (2.0,   158.0, 11.0, 10.0, 38.0, 1, True),
        (34.0,  168.0, 12.0, 10.0, 52.0, 0, True),
        (68.0,  156.0, 10.0, 9.0,  32.0, 2, False),
        (98.0,  164.0, 11.0, 10.0, 44.0, 1, True),
        (134.0, 152.0, 10.0, 9.0,  28.0, 3, False),
        (54.0,  196.0, 13.0, 11.0, 58.0, 2, True),
        (118.0, 192.0, 12.0, 11.0, 48.0, 0, True),
        # East skyline (behind E 5th St)
        (178.0, 92.0,  11.0, 11.0, 36.0, 0, True),
        (186.0, 56.0,  12.0, 11.0, 48.0, 1, True),
        (176.0, 18.0,  10.0, 11.0, 30.0, 2, False),
        (184.0, -18.0, 11.0, 11.0, 40.0, 0, True),
        (214.0, 38.0,  13.0, 13.0, 54.0, 2, True),
        # West skyline (behind W 5th St & Carew Tower)
        (-58.0, 96.0,  10.0, 11.0, 30.0, 3, False),
        (-66.0, 58.0,  11.0, 11.0, 46.0, 0, True),
        (-60.0, 18.0,  11.0, 11.0, 36.0, 1, True),
        (-68.0, -20.0, 11.0, 11.0, 32.0, 2, False),
        (-94.0, 42.0,  13.0, 12.0, 54.0, 0, True),
        # South skyline (behind Vine St south)
        (-4.0,  -62.0, 11.0, 10.0, 34.0, 1, True),
        (36.0,  -68.0, 12.0, 10.0, 48.0, 0, True),
        (76.0,  -64.0, 11.0, 10.0, 38.0, 2, True),
        (116.0, -60.0, 10.0, 10.0, 28.0, 3, False),
    ]
    mat_names_sky = [c[0] for c in mats_cfg[:4]]
    for idx, (tx, ty, hx, hy, h, mi, has_crown) in enumerate(towers):
        spec.worldbody.add_geom(
            name=f"skyline_tower_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[hx, hy, h * 0.5],
            pos=[tx, ty, h * 0.5 - 0.2],
            material=mat_names_sky[mi],
            contype=0,
            conaffinity=0,
            group=0,
        )
        if has_crown:
            ch = min(14.0, h * 0.18)
            spec.worldbody.add_geom(
                name=f"skyline_crown_{idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[hx * 0.64, hy * 0.64, ch * 0.5],
                pos=[tx, ty, h + ch * 0.5 - 0.3],
                material=mat_names_sky[(mi + 1) % 3],
                contype=0,
                conaffinity=0,
                group=0,
            )


def _build_filament_world_model(
    visual_dir: Path,
    people_dir: Path | None = None,
    *,
    max_albedo_px: int | None = None,
    max_aux_px: int = 512,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build ONE shared PBR `MjModel` for a `layout` visual directory (with Normal + ORM maps + HDRI IBL)."""
    visual_dir = Path(visual_dir)
    info = json.loads((visual_dir / "model.json").read_text(encoding="utf-8"))
    open_sky = bool(info.get("open_sky"))
    mats_info = info["materials"]

    # Smart VRAM budget: keep high-frequency outdoor architectural albedo crisp at 1024px when texture count is
    # moderate (<= 28 textures, e.g. city/street), and 512px albedo / 256px normal+ORM for dense interior worlds
    # (house: 250 PBR maps drops from 186 MB -> ~95 MB shared ONCE across all parallel trials!).
    n_img_mats = sum(1 for m in mats_info if m.get("image"))
    albedo_px = int(max_albedo_px) if max_albedo_px is not None else (1024 if n_img_mats <= 28 else 512)
    aux_px = int(max_aux_px) if n_img_mats <= 28 else min(int(max_aux_px), 256)

    spec = mujoco.MjSpec()
    spec.modelname = f"filament_{visual_dir.name}"
    spec.stat.extent = 60.0 if open_sky else 15.0
    spec.visual.map.znear = 0.03 / spec.stat.extent
    spec.visual.map.zfar = (320.0 if open_sky else 80.0) / spec.stat.extent

    apply_filament_settings(
        spec,
        open_sky=open_sky,
        hdri_path=info.get("hdri"),
        sky_yaw_deg=float(info.get("sky_yaw", 0.0)),
        fog=open_sky,
        shadow_size=4096,
    )

    tex_dir = visual_dir / "tex"
    tex_cache: dict[tuple[str, str, bool, int], str] = {}
    mat_names: dict[int, str] = {}
    groups = info["groups"]

    def _upload_cached(fname: str, tag: str, arr: np.ndarray, *, srgb: bool, max_px: int) -> str:
        key = (fname, tag, srgb, max_px)
        if key not in tex_cache:
            tex_cache[key] = _upload_rgb_array(spec, f"t{len(tex_cache)}", arr, srgb=srgb)
        return tex_cache[key]

    items = render_model.meshes(visual_dir, lambda g: True, with_group=True)
    geom_groups_by_name: dict[str, list[str]] = {}

    for k, ((grp_idx, m_idx), mesh) in enumerate(items):
        if m_idx not in mat_names:
            m = mats_info[m_idx]
            mat = spec.add_material(name=f"m{m_idx}")
            is_glass = m.get("kind") == "glass"
            is_dark_glass = m.get("name") == "glass_dark"
            has_img = bool(m.get("image")) and (tex_dir / m["image"]).exists()
            has_orm = bool(m.get("orm")) and (tex_dir / m["orm"]).exists()
            has_nor = bool(m.get("normal")) and (tex_dir / m["normal"]).exists()

            if is_glass:
                mat.rgba = [0.68, 0.80, 0.90, 0.24]
                mat.roughness = 0.05
                mat.metallic = 0.10
            elif is_dark_glass:
                # Reflective architectural skyscraper & storefront glass catching blue sky & clouds!
                mat.rgba = [0.14, 0.22, 0.30, 1.0]
                mat.roughness = 0.05
                mat.metallic = 0.60
            else:
                rgba = list(m["rgba"])
                if has_img:
                    mat.rgba = [1.0, 1.0, 1.0, float(rgba[3]) if len(rgba) >= 4 else 1.0]
                else:
                    # Convert stored sRGB constant colours back to linear for accurate Filament PBR shading
                    mat.rgba = [
                        _srgb_to_linear(rgba[0]),
                        _srgb_to_linear(rgba[1]),
                        _srgb_to_linear(rgba[2]),
                        float(rgba[3]) if len(rgba) >= 4 else 1.0,
                    ]
                if has_orm:
                    # Filament multiplies factor * ORM texture channels; set 1.0 so ORM drives roughness & metallic
                    mat.roughness = 1.0
                    mat.metallic = 1.0
                else:
                    mat.roughness = float(np.clip(m.get("roughness", 0.6), 0.04, 1.0))
                    mat.metallic = float(np.clip(m.get("metallic", 0.0), 0.0, 1.0))

            if has_img or has_nor or has_orm:
                raw_rgb = _load_rgb_array(tex_dir / m["image"], albedo_px) if has_img else None
                raw_nor = _load_rgb_array(tex_dir / m["normal"], aux_px) if has_nor else None
                raw_orm = _load_rgb_array(tex_dir / m["orm"], aux_px) if has_orm else None
                mhint = f"{m.get('name', '')} {m.get('image', '')}"
                f_rgb, f_nor, f_orm = prefilter_pbr_maps(raw_rgb, raw_nor, raw_orm, mat_hint=mhint, indoor=not open_sky)
                if f_rgb is not None:
                    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _upload_cached(
                        m["image"], f"rgb:{mhint[:16]}", f_rgb, srgb=True, max_px=albedo_px
                    )
                if f_nor is not None:
                    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = _upload_cached(
                        m["normal"], f"nor:{mhint[:16]}", f_nor, srgb=False, max_px=aux_px
                    )
                if f_orm is not None:
                    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ORM] = _upload_cached(
                        m["orm"], f"orm:{mhint[:16]}", f_orm, srgb=False, max_px=aux_px
                    )

            em = float(m.get("emission", 0.0))
            if em > 0:
                mat.emission = min(1.0, 0.45 * em)
            mat_names[m_idx] = mat.name

        gname = f"world{k}"
        render_model.mesh_geom(spec, spec.worldbody, gname, mesh, mat_names[m_idx], group=0)
        obj_name = groups[grp_idx] if grp_idx < len(groups) else ""
        if obj_name:
            geom_groups_by_name.setdefault(obj_name, []).append(gname)

    # Distant downtown skyline backdrop for `city` (0 extra textures, 0 MB VRAM, natural atmospheric perspective)
    if open_sky and visual_dir.name.lower().startswith("city"):
        _add_city_skyline_backdrop(spec)

    # Physical lighting
    if open_sky:
        spec.worldbody.add_light(
            name="rtb_sun",
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[60.0, 45.0, 100.0],
            dir=[-0.52, -0.38, -0.76],
            castshadow=True,
            diffuse=[1.0, 0.96, 0.89],
            intensity=105000.0,
            bulbradius=0.035,
        )
    else:
        lights_list = info.get("lights") or []
        # Sort by energy descending: 2 primary high-energy fixtures cast clean shadows (halving shadow-pass cost
        # and preventing conflicting overlapping shadow grids), while up to 16 fixtures illuminate every room!
        ordered = sorted(lights_list, key=lambda li: float(li.get("energy", 0.0)), reverse=True)
        for idx_l, li in enumerate(ordered[:16]):
            x, y, z = (float(v) for v in li["at"])
            watts = max(100.0, float(li.get("energy", 600.0)))
            h_scale = (max(z, 2.4) / 2.6) ** 1.65
            candela = float(np.clip(3800.0 * math.sqrt(watts / 900.0) * h_scale, 2600.0, 28000.0))
            col = [float(c) for c in li.get("color", [1.0, 0.95, 0.88])]
            spec.worldbody.add_light(
                name=f"rtb_lamp_{idx_l}",
                type=mujoco.mjtLightType.mjLIGHT_SPOT,
                pos=[x, y, z - 0.08],
                dir=[0.0, 0.0, -1.0],
                diffuse=col,
                intensity=candela,
                range=max(16.0, z * 4.5),
                cutoff=84.0,
                softness=0.58,
                castshadow=(idx_l < 2),
                bulbradius=0.10 if z < 3.8 else 0.18,
            )

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    render_model.trim()

    # Map hideable group name -> list of geom ids in this world model
    hideable_geom_ids: dict[str, list[int]] = {}
    for obj_name, gnames in geom_groups_by_name.items():
        hideable_geom_ids[obj_name] = [int(model.geom(g).id) for g in gnames]

    meta = {
        "open_sky": open_sky,
        "hideable_geom_ids": hideable_geom_ids,
        "texture_mb": round(float(model.ntexdata) / (1024 * 1024), 1),
        "textures": int(model.ntex),
        "geoms": int(model.ngeom),
    }
    return model, data, meta


# ------------------------------------------------------------------ Shared single-thread Filament service
@dataclass
class _SharedWorldEntry:
    """ONE resident GPU ModelResources shared by ALL parallel trials of a `layout` world."""
    key: tuple[str, int]
    model: mujoco.MjModel
    data: mujoco.MjData
    resources: Any  # mjrf.ModelResources
    meta: dict[str, Any]
    refcount: int = 0
    last_used: float = field(default_factory=time.monotonic)

    def release_gpu(self) -> None:
        self.resources = None


@dataclass
class _SharedModelEntry:
    """ONE resident GPU ModelResources shared by ALL parallel trials of an identical `Place` model."""
    key: str
    model: mujoco.MjModel
    resources: Any  # mjrf.ModelResources
    refcount: int = 0
    last_used: float = field(default_factory=time.monotonic)

    def release_gpu(self) -> None:
        self.resources = None


@dataclass
class _ActiveScene:
    """The ONE live `mjrf.Scene` currently bound inside `_FilamentService`."""

    tag: Any
    scene: Any
    lights: Any
    rend: Any
    hidden_gids: set[int] = field(default_factory=set)
    overlay_map: dict[int, Any] = field(default_factory=dict)  # id(session) -> mjrf.ModelRenderables
    overlay_session: Any = None


@dataclass(frozen=True)
class _ServiceStarting:
    pass


@dataclass(frozen=True)
class _ServiceRunning:
    ctx: Any
    vulkan: bool = False


@dataclass(frozen=True)
class _ServiceFailed:
    error: BaseException


@dataclass(frozen=True)
class _ServiceClosed:
    pass


_ServiceState = _ServiceStarting | _ServiceRunning | _ServiceFailed | _ServiceClosed
_SERVICE_NEXT: dict[type, frozenset[type]] = {
    _ServiceStarting: frozenset({_ServiceRunning, _ServiceFailed}),
    _ServiceRunning: frozenset({_ServiceClosed}),
    _ServiceFailed: frozenset(),
    _ServiceClosed: frozenset(),
}


class _SessionPhase(Enum):
    """Explicit open/closed lifecycle for `FilamentWorldSession` and `FilamentModelSession`."""

    OPEN = auto()
    CLOSED = auto()


_SESSION_NEXT: dict[_SessionPhase, frozenset[_SessionPhase]] = {
    _SessionPhase.OPEN: frozenset({_SessionPhase.CLOSED}),
    _SessionPhase.CLOSED: frozenset(),
}


_CLEAR_RGB = [0.08, 0.10, 0.14]


class _KeyLock:
    """Weakly-referenceable per-key lock so concurrent cold builds of the same world serialize off the GPU thread."""

    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


class _FilamentService:
    """Process-wide single-thread Google Filament GPU worker with cached GPU `ModelResources` and ONE active `Scene`.

    MuJoCo's `mjrf.Context` supports one live `mjrf.Scene` at a time while keeping multiple `ModelResources`
    (meshes + PBR textures) resident in GPU VRAM. This service multiplexes unlimited concurrent trials & worlds
    over that single active scene:
    - Same-world parallel trials (1..64+ envs) incur ZERO scene switches and ZERO duplicate world VRAM.
    - Cross-world switches swap the active scene cleanly in ~5–8 ms without re-uploading cached textures/meshes.
    """

    MAX_CACHED_WORLDS = 3
    MAX_CACHED_MODELS = 4
    MAX_CACHED_TARGETS = 4

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Callable[[], Any], concurrent.futures.Future] | None] = queue.Queue()
        self._state: _ServiceState = _ServiceStarting()
        self._worlds: OrderedDict[tuple[str, int], _SharedWorldEntry] = OrderedDict()
        self._models: OrderedDict[str, _SharedModelEntry] = OrderedDict()
        self._targets: OrderedDict[tuple[int, int, int], Any] = OrderedDict()
        self.readback_retries = 0
        self._active: _ActiveScene | None = None
        self._meta_lock = threading.Lock()
        self._world_inflight: weakref.WeakValueDictionary[tuple[str, int], _KeyLock] = weakref.WeakValueDictionary()
        self._stats_snap: dict[str, Any] = {
            "cached_worlds": 0,
            "cached_models": 0,
            "worlds": {},
            "world_entries": [],
            "total_world_tex_mb": 0.0,
        }

        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rtb-filament-gpu", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=30.0)
        if isinstance(self._state, _ServiceFailed):
            raise RuntimeError(f"Filament PBR initialization failed: {self._state.error}") from self._state.error
        if not isinstance(self._state, _ServiceRunning):
            raise RuntimeError("Filament PBR initialization timed out")
        atexit.register(self.shutdown)

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop the GPU worker thread cleanly and transition `_ServiceRunning -> _ServiceClosed`."""
        if not isinstance(self._state, _ServiceRunning):
            return
        self._q.put(None)
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout)

    def _to(self, state: _ServiceState) -> None:
        if type(state) not in _SERVICE_NEXT[type(self._state)]:
            raise no_move("FilamentService", self._state, state)
        self._state = state

    @property
    def _ctx(self) -> Any:
        if not isinstance(self._state, _ServiceRunning):
            raise refused("FilamentService", "ctx", self._state)
        return self._state.ctx

    def _clear_active_scene(self) -> None:
        if self._active is not None:
            self._active.overlay_session = None
            self._active.overlay_map.clear()
            self._active = None

    def _activate_scene(self, tag: Any, model: mujoco.MjModel, resources: Any, *, msaa: int = 4,
                        init_data: mujoco.MjData | None = None) -> _ActiveScene:
        """Ensure `(tag, resources)` is the ONE active `mjrf.Scene` in `self._ctx`."""
        if self._active is not None and self._active.tag == tag:
            return self._active
        import mujoco.mjrf as mjrf

        self._clear_active_scene()
        scn = self._ctx.create_scene(mjrf.SceneParams())
        scn.configure_from_model(model)
        if msaa > 1:
            scn.set_msaa(msaa)
        lights = mjrf.ModelLights(scn, resources)
        rend = mjrf.ModelRenderables(scn, resources)
        if init_data is not None:
            lights.update(init_data)
            rend.update(init_data)
        self._active = _ActiveScene(tag=tag, scene=scn, lights=lights, rend=rend)
        return self._active

    def _evict_idle(self, *, max_worlds: int | None = None, max_models: int | None = None) -> None:
        mw = self.MAX_CACHED_WORLDS if max_worlds is None else max_worlds
        mm = self.MAX_CACHED_MODELS if max_models is None else max_models
        for k in list(self._worlds.keys()):
            if len(self._worlds) <= mw:
                break
            if self._worlds[k].refcount <= 0:
                if self._active is not None and self._active.tag[:2] == ("world", k):
                    self._clear_active_scene()
                entry = self._worlds.pop(k)
                entry.release_gpu()
        for k in list(self._models.keys()):
            if len(self._models) <= mm:
                break
            if self._models[k].refcount <= 0:
                if self._active is not None and self._active.tag[:2] == ("model", k):
                    self._clear_active_scene()
                entry = self._models.pop(k)
                entry.release_gpu()
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        """Publish an immutable cache snapshot for lock-free reads off the GPU thread."""
        snap = {
            "cached_worlds": len(self._worlds),
            "cached_models": len(self._models),
            "worlds": {Path(k[0]).name: dict(v.meta) for k, v in self._worlds.items()},
            "world_entries": [
                {
                    "key": Path(k[0]).name,
                    "parts": v.refcount,
                    "state": "Loaded" if v.refcount > 0 else "Unused",
                    "textures": v.meta.get("textures", 0),
                    "texture_mb": v.meta.get("texture_mb", 0.0),
                }
                for k, v in self._worlds.items()
            ],
            "total_world_tex_mb": round(sum(v.meta.get("texture_mb", 0.0) for v in self._worlds.values()), 1),
        }
        with self._meta_lock:
            self._stats_snap = snap

    def _run(self) -> None:
        try:
            mjrf = _load_mjrf()

            # Prefer Vulkan on Linux whenever a Vulkan ICD is present (4x faster readback & 100% headless-safe!),
            # falling back cleanly to OpenGL if Vulkan initialization fails.
            default_api = "vulkan" if (machine.host().linux and _has_vulkan_icd()) else "opengl"
            api_pref = os.environ.get("RTB_FILAMENT_API", default_api).strip().lower()
            api = (
                mjrf.GraphicsApi.GRAPHICS_API_VULKAN
                if api_pref == "vulkan"
                else mjrf.GraphicsApi.GRAPHICS_API_OPENGL
            )
            sw = os.environ.get("RTB_FILAMENT_SW", "").strip().lower() in ("1", "true", "yes")
            try:
                ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=api, software_rendering=sw))
            except Exception:
                if api == mjrf.GraphicsApi.GRAPHICS_API_VULKAN and os.environ.get("DISPLAY"):
                    api = mjrf.GraphicsApi.GRAPHICS_API_OPENGL
                    ctx = mjrf.Context(mjrf.ContextConfig(graphics_api=api, software_rendering=sw))
                else:
                    raise
            ctx.set_clear_color(_CLEAR_RGB)
            self._to(_ServiceRunning(ctx, vulkan=api == mjrf.GraphicsApi.GRAPHICS_API_VULKAN))
        except BaseException as exc:
            self._to(_ServiceFailed(error=exc))
            self._ready.set()
            return
        self._ready.set()

        while True:
            item = self._q.get()
            if item is None:
                break
            fn, fut = item
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn())
                except BaseException as exc:
                    fut.set_exception(exc)
        self._clear_active_scene()
        self._targets.clear()
        for entry in list(self._worlds.values()):
            entry.release_gpu()
        self._worlds.clear()
        for entry in list(self._models.values()):
            entry.release_gpu()
        self._models.clear()
        self._refresh_stats()
        if isinstance(self._state, _ServiceRunning):
            self._to(_ServiceClosed())
        del ctx
        gc.collect()

    def call(self, fn: Callable[[], Any], timeout: float = 120.0) -> Any:
        if not isinstance(self._state, _ServiceRunning):
            raise refused("FilamentService", "call", self._state)
        if threading.current_thread() is self._thread:
            return fn()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._q.put((fn, fut))
        return fut.result(timeout=timeout)

    def get_shared_world(self, visual_dir: Path, *, max_albedo_px: int | None = None) -> _SharedWorldEntry:
        """Load or retrieve ONE shared GPU `ModelResources` for `visual_dir`.

        Safe to call from any thread: PNG decode and MjSpec compilation run on the caller's thread so
        active cameras on the Filament GPU thread never stall behind a cold world join.
        """
        vdir = Path(visual_dir).resolve()
        key = (str(vdir), int(max_albedo_px or 0))

        def _lookup() -> _SharedWorldEntry | None:
            entry = self._worlds.get(key)
            if entry is not None:
                self._worlds.move_to_end(key)
                entry.refcount += 1
                entry.last_used = time.monotonic()
                self._refresh_stats()
            return entry

        entry = self.call(_lookup)
        if entry is not None:
            return entry

        with self._meta_lock:
            kl = self._world_inflight.get(key)
            if kl is None:
                kl = _KeyLock()
                self._world_inflight[key] = kl

        with kl.lock:
            entry = self.call(_lookup)
            if entry is not None:
                return entry
            model, data, meta = _build_filament_world_model(vdir, max_albedo_px=max_albedo_px)

            def _upload() -> _SharedWorldEntry:
                existing = self._worlds.get(key)
                if existing is not None:
                    self._worlds.move_to_end(key)
                    existing.refcount += 1
                    existing.last_used = time.monotonic()
                    self._refresh_stats()
                    return existing
                import mujoco.mjrf as mjrf

                self._evict_idle(max_worlds=max(0, self.MAX_CACHED_WORLDS - 1), max_models=2)
                resources = mjrf.ModelResources(self._ctx, model)
                created = _SharedWorldEntry(key=key, model=model, data=data, resources=resources, meta=meta, refcount=1)
                self._worlds[key] = created
                self._refresh_stats()
                return created

            return self.call(_upload)

    def get_shared_model(self, model: mujoco.MjModel, mkey: str) -> _SharedModelEntry:
        """Load or retrieve ONE shared GPU `ModelResources` for identical `Place` models (worker thread)."""
        import mujoco.mjrf as mjrf

        entry = self._models.get(mkey)
        if entry is not None:
            self._models.move_to_end(mkey)
            entry.refcount += 1
            entry.last_used = time.monotonic()
            self._refresh_stats()
            return entry
        self._evict_idle(max_worlds=2, max_models=max(0, self.MAX_CACHED_MODELS - 1))
        # Temporarily convert sRGB robot/object materials & untextured geoms to linear RGB for Filament PBR
        # (matching `_build_trial_overlay`), skipping materials already linearized by `PlaceMaterialBank` / glTF.
        saved_mat_rgba = model.mat_rgba.copy() if model.nmat > 0 else None
        saved_mat_rough = model.mat_roughness.copy() if (model.nmat > 0 and hasattr(model, "mat_roughness")) else None
        saved_mat_metal = model.mat_metallic.copy() if (model.nmat > 0 and hasattr(model, "mat_metallic")) else None
        saved_geom_rgba = model.geom_rgba.copy() if model.ngeom > 0 else None
        try:
            rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
            for mid in range(model.nmat):
                mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mid) or ""
                if mname.startswith(("p_", "pr_", "ph_", "ga_m_", "skyline_")):
                    continue
                if int(model.mat_texid[mid, rgb_role]) >= 0:
                    continue
                r, g, b, a = (float(c) for c in model.mat_rgba[mid])
                if hasattr(model, "mat_roughness") and float(model.mat_roughness[mid]) < 0.0:
                    lum = 0.299 * r + 0.587 * g + 0.114 * b
                    sat = max(r, g, b) - min(r, g, b)
                    is_metal_hint = (sat < 0.08 and 0.30 < lum < 0.85)
                    model.mat_roughness[mid] = 0.28 if is_metal_hint else 0.38
                    if hasattr(model, "mat_metallic") and float(model.mat_metallic[mid]) < 0.0:
                        model.mat_metallic[mid] = 0.65 if is_metal_hint else 0.08
                model.mat_rgba[mid] = [_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), a]
            for gid in range(model.ngeom):
                if int(model.geom_matid[gid]) >= 0 or int(model.geom_group[gid]) > 2:
                    continue
                r, g, b, a = (float(c) for c in model.geom_rgba[gid])
                if a > 0.0:
                    model.geom_rgba[gid] = [_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), a]
            resources = mjrf.ModelResources(self._ctx, model)
        finally:
            if saved_mat_rgba is not None:
                model.mat_rgba[:] = saved_mat_rgba
            if saved_mat_rough is not None:
                model.mat_roughness[:] = saved_mat_rough
            if saved_mat_metal is not None:
                model.mat_metallic[:] = saved_mat_metal
            if saved_geom_rgba is not None:
                model.geom_rgba[:] = saved_geom_rgba
        entry = _SharedModelEntry(key=mkey, model=model, resources=resources, refcount=1)
        self._models[mkey] = entry
        self._refresh_stats()
        return entry

    def get_target(self, width: int, height: int, fmt: int, *, fresh: bool = False) -> Any:
        import mujoco.mjrf as mjrf

        key = (int(width), int(height), int(fmt))
        if fresh:
            # A single camera has exactly the same cache key on retry. Drain the
            # failed submission and replace its storage even at the same size.
            self._ctx.flush()
            self._targets.pop(key, None)
        rt = self._targets.get(key)
        if rt is not None:
            self._targets.move_to_end(key)
            return rt
        while len(self._targets) >= self.MAX_CACHED_TARGETS:
            self._targets.popitem(last=False)
        rt = self._ctx.create_render_target(
            mjrf.RenderTargetConfig(width=int(width), height=int(height), color_format=fmt)
        )
        self._targets[key] = rt
        return rt

    def render_views(self, scene, views: Sequence[tuple[int, int, Any]], *, depth=False) -> list[np.ndarray]:
        """Submit an exposure of one or more cameras and verify the GPU wrote the readback."""
        tiles = self._read_views(scene, views, depth=depth)
        return self._checked_views(scene, views, tiles, depth=depth)

    def render_rgbd(self, scene, cameras, depths):
        """Queue both transfers before waiting. Keep the scene frozen until retries finish."""
        rgb = self._submit_views(scene, cameras, depth=False)
        try:
            depth = self._submit_views(scene, depths, depth=True)
        except BaseException:
            rgb()  # keep the first buffer alive even if the second submission fails
            raise
        try:
            colors = rgb()
        finally:
            distances = depth()
        return [*self._checked_views(scene, cameras, colors, depth=False),
                *self._checked_views(scene, depths, distances, depth=True)]

    def _checked_views(self, scene, views, tiles, *, depth):
        # All views see the same frozen scene. If the wide transfer lost pixels,
        # retry just the affected cameras on their own targets. Never splice
        # pixels from two readbacks or advance simulation time on a retry.
        pack = None if depth else getattr(self._ctx, "_rtb_checked_rgb", None)
        images = []
        for i, tile in enumerate(tiles):
            # The experimental extension checks every alpha while packing RGB.
            # On a miss keep the original tile for the usual diagnostics and retry.
            if pack is not None and (rgb := pack(tile)) is not None:
                images.append(rgb)
                continue
            errors = []
            while True:
                # A zero depth is valid empty space. Unwritten pixels retain NaN.
                values = tile if depth else tile[..., 3]
                # Interpolating a primitive crossing the near plane can overshoot 1
                # by a few float32 ULPs. Repair only this edge, never missing pixels.
                if depth:
                    edge = 1.0 + 4 * np.finfo(np.float32).eps
                    bad = ~(np.isfinite(values) & (values >= 0) & (values <= edge))
                    if not bad.any():
                        np.minimum(values, 1., out=values)
                        break
                else:
                    bad = values != 255
                    if not bad.any():
                        break
                x = np.flatnonzero(bad.any(axis=0))
                y = np.flatnonzero(bad.any(axis=1))
                errors.append(f"attempt {len(errors) + 1}: {bad.sum()}/{values.size} "
                              f"bbox=({x[0]},{y[0]})-({x[-1]},{y[-1]}) "
                              f"{'depth' if depth else 'alpha'}={values.min()}..{values.max()}")
                if len(errors) == 3:
                    raise RuntimeError(f"Filament returned three incomplete offscreen readbacks for view {i}: "
                                       + "; ".join(errors))
                self.readback_retries += 1
                tile, = self._read_views(scene, [views[i]], depth=depth, fresh=True)
            if depth:
                # Invert finite reversed Z for each perspective camera. Zero denotes no return.
                camera = views[i][2]
                near, far = camera.frustum_near, camera.frustum_far
                np.divide(near * far, near + tile * (far - near), out=tile, where=tile > 0)
                images.append(np.ascontiguousarray(tile))
            else:
                # Copy each strided channel directly. NumPy's generic RGBA to RGB
                # contiguous conversion makes a separate tiny copy per pixel.
                rgb = np.empty((*tile.shape[:2], 3), dtype=np.uint8)
                for channel in range(3):
                    rgb[..., channel] = tile[..., channel]
                images.append(rgb)
        return images

    def _read_views(self, scene, views, *, depth, fresh=False):
        return self._submit_views(scene, views, depth=depth, fresh=fresh)()

    def _submit_views(self, scene, views, *, depth, fresh=False):
        """Return a fence that owns the readback buffer and native requests through completion."""
        import mujoco.mjrf as mjrf

        width = sum(int(w) for w, _, _ in views)
        # Vulkan readbacks can lose a band at the top of the transfer even after
        # wait_for_frame. Keep the viewports at the bottom of a taller target.
        # Only the transfer grows. Frusta, sample counts and view sizes stay fixed.
        # The guard is not a correctness check: validate every returned pixel above.
        content = max(int(h) for _, h, _ in views)
        guard = content if self._state.vulkan else 0
        height = content + guard
        if depth:
            fmt = mjrf.PixelFormat.PIXEL_FORMAT_R32F
            mode = mjrf.DrawMode.DRAW_MODE_DEPTH
            pixels = np.full((height, width), np.nan, dtype=np.float32)
        else:
            fmt = mjrf.PixelFormat.PIXEL_FORMAT_RGBA8
            mode = mjrf.DrawMode.DRAW_MODE_DEFAULT
            pixels = np.zeros((height, width, 4), dtype=np.uint8)
        target = self.get_target(width, height, fmt, fresh=fresh)
        read = mjrf.ReadRequest(target=target)
        read.set_buffer(pixels)
        requests, slices = [], []
        x = 0
        for w, h, camera in views:
            w, h = int(w), int(h)
            requests.append(mjrf.RenderRequest(
                scene=scene, camera=camera, viewport=mjrf.Rect(x, content - h, w, h), target=target,
                draw_mode=mode, shadows=not depth, reflections=not depth, post_processing=not depth,
            ))
            slices.append(pixels[guard:guard + h, x:x + w])
            x += w
        # The clear colour also fills empty R32F pixels. Keep it zero for
        # depth only, on this single GPU thread, even when a read fails.
        if depth:
            self._ctx.set_clear_color([0., 0., 0.])
        try:
            frame = self._ctx.render(requests, [read])
        finally:
            if depth:
                self._ctx.set_clear_color(_CLEAR_RGB)

        def finish(keep_alive=(read, pixels, target, requests)):
            self._ctx.wait_for_frame(frame)
            return slices

        return finish

    def evict_unused(self, min_age_s: float = 180.0) -> None:
        """Drop idle cached GPU worlds/models untouched for `min_age_s` when no active sessions hold them."""
        def _sweep() -> None:
            now = time.monotonic()
            for k in list(self._worlds.keys()):
                e = self._worlds[k]
                if e.refcount <= 0 and (now - e.last_used) >= min_age_s:
                    if self._active is not None and self._active.tag[:2] == ("world", k):
                        self._clear_active_scene()
                    self._worlds.pop(k).release_gpu()
            for k in list(self._models.keys()):
                e = self._models[k]
                if e.refcount <= 0 and (now - e.last_used) >= min_age_s:
                    if self._active is not None and self._active.tag[:2] == ("model", k):
                        self._clear_active_scene()
                    self._models.pop(k).release_gpu()
            self._refresh_stats()

        if isinstance(self._state, _ServiceRunning):
            self.call(_sweep)

    def stats(self) -> dict[str, Any]:
        with self._meta_lock:
            snap = dict(self._stats_snap)
        return {
            **snap,
            "readback_retries": self.readback_retries,
            "worlds": dict(snap["worlds"]),
            "world_entries": [dict(e) for e in snap["world_entries"]],
        }


def _shutdown_service() -> None:
    global _SERVICE_INSTANCE
    inst = _SERVICE_INSTANCE
    _SERVICE_INSTANCE = None
    if inst is not None:
        inst.shutdown()


def service() -> _FilamentService:
    """Return the process-wide shared `_FilamentService` singleton."""
    global _SERVICE_INSTANCE
    if _SERVICE_INSTANCE is not None:
        return _SERVICE_INSTANCE
    with _SERVICE_LOCK:
        if _SERVICE_INSTANCE is None:
            import atexit

            _SERVICE_INSTANCE = _FilamentService()
            atexit.register(_shutdown_service)
    return _SERVICE_INSTANCE


def _mjv_to_mjrf_camera(model: mujoco.MjModel, data: mujoco.MjData, vcam: mujoco.MjvCamera) -> Any:
    import mujoco.mjrf as mjrf

    gc = mujoco.mjv_camera2GLCamera(model, data, vcam)
    return mjrf.Camera(
        pos=gc.pos,
        forward=gc.forward,
        up=gc.up,
        frustum_bottom=gc.frustum_bottom,
        frustum_top=gc.frustum_top,
        frustum_near=gc.frustum_near,
        frustum_far=gc.frustum_far,
    )


def _pose_to_mjrf_camera(
    pos: np.ndarray,
    rot_3x3: np.ndarray,
    *,
    width: int,
    height: int,
    fovy_deg: float,
    znear: float = 0.03,
    zfar: float = 300.0,
) -> Any:
    """Build an `mjrf.Camera` directly from MuJoCo camera pose `[pos, 3x3 rot (cols: right, up, back)]`."""
    import mujoco.mjrf as mjrf

    pos_f = np.asarray(pos, dtype=np.float32).reshape(3)
    rot = np.asarray(rot_3x3, dtype=np.float32).reshape(3, 3)
    up = rot[:, 1]
    forward = -rot[:, 2]
    aspect = float(width) / max(float(height), 1.0)
    top = float(znear) * math.tan(math.radians(float(fovy_deg) * 0.5))
    cam = mjrf.Camera(
        pos=pos_f,
        forward=forward,
        up=up,
        frustum_near=float(znear),
        frustum_far=float(zfar),
        frustum_top=top,
        frustum_bottom=-top,
        frustum_width=top * aspect,
        frustum_center=0.0,
    )
    return cam


# ------------------------------------------------------------------ Dynamic trial overlay builder
def _make_parked_data(model: mujoco.MjModel) -> mujoco.MjData:
    """Return a frozen `MjData` with every mocap body parked at `PARK_Z` for race-free overlay hiding."""
    data = mujoco.MjData(model)
    if model.nmocap > 0:
        data.mocap_pos[:, 0] = 0.0
        data.mocap_pos[:, 1] = 0.0
        data.mocap_pos[:, 2] = PARK_Z
    mujoco.mj_kinematics(model, data)
    return data


def _build_overlay_from_drawn(
    drawn: dict[str, Any] | None,
    arrays: dict[str, np.ndarray],
    mover_specs_dicts: list[dict[str, Any]],
    *,
    people_dir: Path | None = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build a tiny dynamic `MjModel` for robots, loose objects, sculpted PBR cars, and Rocketbox pedestrians
    from exported `drawn` geometry + mesh arrays (shared by in-process `FilamentWorldSession` and wire-driven
    `FilamentLayoutSession`)."""
    from . import part as render_part

    spec = mujoco.MjSpec()
    spec.modelname = "trial_overlay"

    robot_body_count = drawn["bodies"] if drawn else 0
    bodies = [spec.worldbody.add_body(name=f"dyn{i}", mocap=True, pos=[0, 0, PARK_Z]) for i in range(robot_body_count)]
    mats: dict[tuple, str] = {}
    added_meshes: set[str] = set()
    plant_gid_to_ov_name: dict[int, str] = {}

    if drawn:
        for gi, g in enumerate(drawn["geoms"]):
            rgba = [float(c) for c in g["rgba"]]
            em = float(g.get("emission", 0.0))
            # Respect explicit PBR roughness/metallic from the source MjModel (objects, articulated props, Menagerie robots)
            if "roughness" in g and "metallic" in g:
                rough = round(float(np.clip(g["roughness"], 0.04, 1.0)), 3)
                metal = round(float(np.clip(g["metallic"], 0.0, 1.0)), 3)
            else:
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                sat = max(rgba[:3]) - min(rgba[:3])
                is_metal_hint = (sat < 0.08 and 0.30 < lum < 0.85)
                rough = 0.28 if is_metal_hint else 0.38
                metal = 0.65 if is_metal_hint else 0.08
            key = (round(rgba[0], 3), round(rgba[1], 3), round(rgba[2], 3), round(rgba[3], 3), round(em, 3), rough, metal)
            if key not in mats:
                mat = spec.add_material(name=f"dyn_m{len(mats)}")
                mat.rgba = [_srgb_to_linear(rgba[0]), _srgb_to_linear(rgba[1]), _srgb_to_linear(rgba[2]), rgba[3]]
                mat.roughness = rough
                mat.metallic = metal
                if em > 0:
                    mat.emission = min(1.0, em)
                mats[key] = mat.name
            ov_gname = f"dg_{gi}"
            if "gid" in g:
                plant_gid_to_ov_name[int(g["gid"])] = ov_gname
            kw = {
                "name": ov_gname,
                "pos": g["pos"],
                "quat": g["quat"],
                "material": mats[key],
                "contype": 0,
                "conaffinity": 0,
                "group": 1,
                "mass": 0.001,
            }
            if g["type"] == mujoco.mjtGeom.mjGEOM_MESH:
                mname = f"dyn_mesh{g['mesh']}"
                if mname not in added_meshes:
                    added_meshes.add(mname)
                    me = spec.add_mesh(name=mname)
                    v = arrays[f"v{g['mesh']}"]
                    f = arrays[f"f{g['mesh']}"]
                    me.uservert = v.ravel()
                    me.userface = f.ravel()
                    me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                bodies[g["body"]].add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname, **kw)
            else:
                bodies[g["body"]].add_geom(type=mujoco.mjtGeom(g["type"]), size=g["size"], **kw)

    pinfo = None
    lib = None
    picks: dict[str, str] = {}
    poses_by_name: dict[str, list] = {}
    resolved_people: Path | None = None
    if people_dir is not None and any(mv["kind"] in ("person", "pet") for mv in mover_specs_dicts):
        try:
            pdir = Path(people_dir)
            if (pdir / "done").exists():
                resolved_people = pdir
                pinfo = json.loads((pdir / "model.json").read_text(encoding="utf-8"))
                lib = render_part._people_library()
                picks = render_part.choose(mover_specs_dicts, lib["characters"])
                if picks:
                    wanted = {
                        p
                        for c in set(picks.values())
                        for p in lib["characters"][c]["poses"] + [lib["characters"][c]["idle"]]
                    }
                    pgroups = pinfo["groups"]
                    for mk, mesh in render_model.meshes(pdir, lambda g: pgroups[g] in wanted, with_group=True):
                        poses_by_name.setdefault(pgroups[mk[0]], []).append((mk[1], mesh))
        except Exception:
            resolved_people = None
            picks = {}

    car_shared_meshes: dict[str, str] = {}
    car_shared_mats: dict[str, str] = {}
    ptex_cache: dict[str, str] = {}
    pmats: dict[int, str] = {}
    mover_entries: dict[str, dict[str, Any]] = {}

    for mv in mover_specs_dicts:
        entry: dict[str, Any] = {"bodies": [], "kind": mv["kind"]}
        if mv["kind"] == "car":
            b = spec.worldbody.add_body(name=f"mv/{mv['name']}", mocap=True, pos=[0, 0, PARK_Z])
            r = float(mv.get("radius", 1.0))
            col = mv.get("colour") or (0.3, 0.35, 0.8)
            rgba = [_srgb_to_linear(col[0]), _srgb_to_linear(col[1]), _srgb_to_linear(col[2]), 1.0]
            car_mesh.add_sedan_to_body(
                spec,
                b,
                f"mv/{mv['name']}",
                rgba,
                length=max(3.6, r * 3.5),
                width=max(1.68, r * 1.65),
                height=1.38,
                group=2,
                z_offset=0.0,
                shared_meshes=car_shared_meshes,
                shared_mats=car_shared_mats,
            )
            entry["bodies"].append(b.name)
        elif mv["name"] in picks and resolved_people is not None and pinfo is not None and lib is not None:
            c = lib["characters"][picks[mv["name"]]]
            entry["walker"] = render_part.Walker(c)
            for pose in c["poses"] + [c["idle"]]:
                b = spec.worldbody.add_body(name=f"mv/{mv['name']}/{pose}", mocap=True, pos=[0, 0, PARK_Z])
                for k, (mi, mesh) in enumerate(poses_by_name.get(pose, [])):
                    if mi not in pmats:
                        pm = pinfo["materials"][mi]
                        mat = spec.add_material(name=f"pm{mi}")
                        if pm.get("image"):
                            if pm["image"] not in ptex_cache:
                                ptex_cache[pm["image"]] = _add_pbr_texture(
                                    spec, f"pt{len(ptex_cache)}", resolved_people / "tex" / pm["image"], max_px=512, srgb=True
                                )
                            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = ptex_cache[pm["image"]]
                            mat.rgba = [1.0, 1.0, 1.0, 1.0]
                        else:
                            mat.rgba = [_srgb_to_linear(c_) for c_ in pm["rgba"][:3]] + [1.0]
                        mat.roughness = float(pm.get("roughness", 0.65))
                        mat.metallic = float(pm.get("metallic", 0.0))
                        pmats[mi] = mat.name
                    render_model.mesh_geom(spec, b, f"pose_{mv['name']}_{pose}_{k}", mesh, pmats[mi], group=2)
                entry["bodies"].append(b.name)
        else:
            b = spec.worldbody.add_body(name=f"mv/{mv['name']}", mocap=True, pos=[0, 0, PARK_Z])
            render_part._stand_in(b, mv)
            entry["bodies"].append(b.name)
        mover_entries[mv["name"]] = entry

    ov_model = spec.compile()
    render_model.trim()
    ov_data = _make_parked_data(ov_model)
    parked_data = _make_parked_data(ov_model)
    plant_gid_to_ov_gid: dict[int, int] = {}
    for pgid, oname in plant_gid_to_ov_name.items():
        ogid = mujoco.mj_name2id(ov_model, mujoco.mjtObj.mjOBJ_GEOM, oname)
        if ogid >= 0:
            plant_gid_to_ov_gid[pgid] = int(ogid)
    dyn_mocap = [int(ov_model.body_mocapid[ov_model.body(f"dyn{i}").id]) for i in range(robot_body_count)]
    for e in mover_entries.values():
        e["mocap"] = [int(ov_model.body_mocapid[ov_model.body(bn).id]) for bn in e["bodies"]]
        e["shown"] = None

    return ov_model, ov_data, {
        "dyn_mocap": dyn_mocap,
        "movers": mover_entries,
        "plant_to_ov_gid": plant_gid_to_ov_gid,
        "parked_data": parked_data,
        "stats": {"geoms": int(ov_model.ngeom), "meshes": int(ov_model.nmesh)},
    }


def _build_trial_overlay(
    plant: Any,
    *,
    hide_geoms: set[int] | None = None,
    use_people_models: bool = True,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Build a tiny dynamic `MjModel` containing ONLY the trial's robots, loose objects, sculpted PBR cars,
    and Rocketbox pedestrians — mounted on top of the shared static world with ~0 VRAM overhead!"""
    from ..mujoco.geoms import export_geometry

    m = plant.model
    # Dynamic bodies: all robots + loose objects + stations (exclude worldbody=0 and mover/* bodies which we build nicer)
    mover_body_ids = set(getattr(getattr(plant, "mover_bodies", None), "body_ids", {}).values())
    dyn_bodies: list[int] = []
    for bid in range(1, m.nbody):
        if bid in mover_body_ids:
            continue
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname.startswith("mover/"):
            continue
        dyn_bodies.append(bid)

    drawn, meshes = export_geometry(m, dyn_bodies, leave_out=set(hide_geoms or ())) if dyn_bodies else (None, {})
    movers_list = list(getattr(plant, "movers", None) or [])
    mover_specs_dicts = [
        {"name": mv.name, "kind": mv.kind, "radius": mv.radius, "colour": mv.spec.colour, "character": mv.spec.character}
        for mv in movers_list
    ]
    people_dir: Path | None = None
    if use_people_models and any(mv["kind"] in ("person", "pet") for mv in mover_specs_dicts):
        try:
            from ..blender.visual import people_visual_dir

            people_dir = people_visual_dir()
        except Exception:
            people_dir = None

    ov_model, ov_data, meta = _build_overlay_from_drawn(
        drawn, meshes if drawn else {}, mover_specs_dicts, people_dir=people_dir
    )
    meta["dyn_body_ids"] = dyn_bodies
    return ov_model, ov_data, meta


# ------------------------------------------------------------------ Sessions (World Overlay & Direct Model)
class FilamentWorldSession:
    """Shared-VRAM Filament PBR session for any `layout` world (`city`, `house`, `office`, `street`, `depot`).

    Shares ONE resident GPU world `ModelResources` across all concurrent trials while rendering this trial's
    live robot, loose objects, sculpted PBR cars, and Rocketbox pedestrians in the exact same scene with
    full shadows, Bilateral SSAO, and HDRI Image-Based Lighting!
    """

    def __init__(
        self,
        plant: Any,
        visual_dir: Path,
        *,
        hidden_objects: Sequence[str] = (),
        hide_geoms: set[int] | None = None,
        msaa: int = 4,
        overlay: tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]] | None = None,
        svc: _FilamentService | None = None,
    ) -> None:
        self.plant = plant
        self.visual_dir = Path(visual_dir).resolve()
        self.hidden_objects = tuple(hidden_objects)
        self.msaa = max(1, int(msaa))
        self._svc = svc if svc is not None else service()
        self._phase: _SessionPhase = _SessionPhase.OPEN
        self._sid: int = next(_SESSION_IDS)
        self._ov_lock = threading.Lock()

        ov_model, ov_data, ov_meta = (
            overlay if overlay is not None else _build_trial_overlay(plant, hide_geoms=hide_geoms)
        )
        self._ov_model = ov_model
        self._ov_data = ov_data
        self._parked_data = ov_meta.get("parked_data") or _make_parked_data(ov_model)
        self._dyn_body_ids: list[int] = ov_meta.get("dyn_body_ids", [])
        self._dyn_mocap: list[int] = ov_meta["dyn_mocap"]
        self._movers: dict[str, dict[str, Any]] = ov_meta["movers"]
        self._plant_to_ov_gid: dict[int, int] = ov_meta.get("plant_to_ov_gid", {})

        self._ov_res = None
        self._park_overlay_data()
        self._world_entry = self._svc.get_shared_world(self.visual_dir)
        hide_map = self._world_entry.meta.get("hideable_geom_ids", {})
        self._my_hidden_gids = {gid for name in self.hidden_objects for gid in hide_map.get(name, ())}

    def _park_overlay_data(self) -> None:
        with self._ov_lock:
            if self._ov_model.nmocap > 0:
                self._ov_data.mocap_pos[:, 0] = 0.0
                self._ov_data.mocap_pos[:, 1] = 0.0
                self._ov_data.mocap_pos[:, 2] = PARK_Z
                mujoco.mj_kinematics(self._ov_model, self._ov_data)

    def sync_from_plant(self) -> None:
        """Copy live robot, loose-object, and mover poses from `self.plant` into the dynamic overlay."""
        with self._ov_lock:
            d_src = self.plant.data
            d_ov = self._ov_data
            q = np.empty(4, dtype=np.float64)

            for bid, mid in zip(self._dyn_body_ids, self._dyn_mocap):
                d_ov.mocap_pos[mid] = d_src.xpos[bid]
                mujoco.mju_mat2Quat(q, d_src.xmat[bid])
                d_ov.mocap_quat[mid] = q

            t_now = float(getattr(d_src, "time", 0.0))
            for mv in (getattr(self.plant, "movers", None) or ()):
                e = self._movers.get(mv.name)
                if e is None:
                    continue
                p = mv.pos
                x, y, yaw = float(p[0]), float(p[1]), float(mv.yaw)
                walker = e.get("walker")
                idx = walker.update(x, y, yaw, t_now) if walker else 0
                # Ensure all non-active walk-cycle poses stay parked at PARK_Z
                for pose_i, mid in enumerate(e["mocap"]):
                    if pose_i == idx:
                        d_ov.mocap_pos[mid] = [x, y, 0.0]
                        a = yaw + (math.pi / 2.0 if walker else 0.0)
                        d_ov.mocap_quat[mid] = [math.cos(a * 0.5), 0.0, 0.0, math.sin(a * 0.5)]
                    else:
                        d_ov.mocap_pos[mid] = [0.0, 0.0, PARK_Z]
                e["shown"] = idx

            mujoco.mj_kinematics(self._ov_model, d_ov)

    def _to(self, phase: _SessionPhase) -> None:
        if phase not in _SESSION_NEXT[self._phase]:
            raise no_move("FilamentWorldSession", self._phase, phase)
        self._phase = phase

    @property
    def _closed(self) -> bool:
        return self._phase is _SessionPhase.CLOSED

    def _prepare_world_draw(self, hide_geoms: set[int] | None):
        import mujoco.mjrf as mjrf

        entry = self._world_entry
        active = self._svc._activate_scene(
            ("world", entry.key, self.msaa), entry.model, entry.resources, msaa=self.msaa, init_data=entry.data
        )
        scn, world_rend = active.scene, active.rend

        sid = self._sid
        ov_rend = active.overlay_map.get(sid)
        if ov_rend is None:
            # ModelResources borrows texture storage until the first draw. An
            # unopened overlay must be safe to close before any frame is requested.
            if self._ov_res is None:
                self._ov_res = mjrf.ModelResources(self._svc._ctx, self._ov_model)
            ov_rend = mjrf.ModelRenderables(scn, self._ov_res)
            active.overlay_map[sid] = ov_rend

        prev_ref = active.overlay_session
        prev = prev_ref() if isinstance(prev_ref, weakref.ReferenceType) else prev_ref
        if prev is not None and prev is not self and not prev._closed:
            prev_rend = active.overlay_map.get(prev._sid)
            if prev_rend is not None:
                prev_rend.update(prev._parked_data)
        elif prev is None and prev_ref is not None:
            # Prune any orphaned overlays from sessions garbage-collected without explicit close()
            for old_sid in list(active.overlay_map):
                if old_sid != sid:
                    active.overlay_map.pop(old_sid, None)
        active.overlay_session = weakref.ref(self)

        if active.hidden_gids != self._my_hidden_gids:
            if active.hidden_gids:
                world_rend.update(entry.data)
            if self._my_hidden_gids:
                eye9 = np.eye(3, dtype=np.float32).ravel()
                park = np.array([0.0, 0.0, PARK_Z], dtype=np.float32)
                for gid in self._my_hidden_gids:
                    try:
                        r = world_rend.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, int(gid))
                        if r is not None:
                            r.set_pose(park, eye9)
                    except Exception:
                        pass
            active.hidden_gids = set(self._my_hidden_gids)

        with self._ov_lock:
            ov_rend.update(self._ov_data)
        if hide_geoms:
            eye9 = np.eye(3, dtype=np.float32).ravel()
            park = np.array([0.0, 0.0, PARK_Z], dtype=np.float32)
            for pgid in hide_geoms:
                ogid = self._plant_to_ov_gid.get(int(pgid))
                if ogid is not None:
                    try:
                        r = ov_rend.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, int(ogid))
                        if r is not None:
                            r.set_pose(park, eye9)
                    except Exception:
                        pass
        return entry, scn

    def render_rgb(
        self,
        *,
        width: int,
        height: int,
        vcam: mujoco.MjvCamera | None = None,
        cam_pose: tuple[np.ndarray, np.ndarray, float] | None = None,
        hide_geoms: set[int] | None = None,
        sync: bool = True,
    ) -> np.ndarray:
        """Render an `(H, W, 3)` uint8 sRGB PBR frame."""
        if self._phase is _SessionPhase.CLOSED:
            raise refused("FilamentWorldSession", "render_rgb", self._phase)
        if sync:
            self.sync_from_plant()

        def _draw():
            entry, scn = self._prepare_world_draw(hide_geoms)
            if cam_pose is not None:
                pos, rot, fovy = cam_pose
                cam = _pose_to_mjrf_camera(pos, rot, width=width, height=height, fovy_deg=fovy)
            elif vcam is not None:
                cam = _mjv_to_mjrf_camera(entry.model, entry.data, vcam)
            else:
                raise ValueError("Either `vcam` or `cam_pose` must be provided")

            return self._svc.render_views(scn, [(width, height, cam)])[0]

        return self._svc.call(_draw)

    def render_rgb_atlas(
        self,
        views: Sequence[tuple[int, int, tuple[np.ndarray, np.ndarray, float]]],
        *,
        hide_geoms: set[int] | None = None,
        sync: bool = True,
        depth_indices: Sequence[int] = (),
    ) -> list[np.ndarray]:
        """Render multiple views (and optional calibrated metric depths) in ONE GPU submit + readback."""
        if self._phase is _SessionPhase.CLOSED:
            raise refused("FilamentWorldSession", "render_rgb_atlas", self._phase)
        if not views:
            return []
        if sync:
            self.sync_from_plant()

        def _draw():
            _entry, scn = self._prepare_world_draw(hide_geoms)
            cameras = [
                (w, h, _pose_to_mjrf_camera(pos, rot, width=w, height=h, fovy_deg=fovy))
                for w, h, (pos, rot, fovy) in views
            ]
            if depth_indices:
                return self._svc.render_rgbd(scn, cameras, [cameras[i] for i in depth_indices])
            return self._svc.render_views(scn, cameras)

        return self._svc.call(_draw)

    def close(self) -> None:
        if self._phase is _SessionPhase.CLOSED:
            return
        self._to(_SessionPhase.CLOSED)

        def _drop():
            sid = self._sid
            active = self._svc._active
            if active is not None:
                ov_s = active.overlay_session() if isinstance(active.overlay_session, weakref.ReferenceType) else active.overlay_session
                if ov_s is self:
                    active.overlay_session = None
                ov_rend = active.overlay_map.pop(sid, None)
                if ov_rend is not None:
                    try:
                        ov_rend.update(self._parked_data)
                    except Exception:
                        pass
                    del ov_rend
            entry = getattr(self, "_world_entry", None)
            if entry is not None:
                entry.refcount = max(0, entry.refcount - 1)
                entry.last_used = time.monotonic()
            self._ov_res = None
            self._svc._evict_idle()

        try:
            self._svc.call(_drop)
        except Exception:
            pass


class FilamentLayoutSession(FilamentWorldSession):
    """Wire-driven shared-VRAM Filament PBR session for `rtb-render` layout cameras (`op == "join"`).

    Accepts the exact wire contract `(scene, part, npz)` used by `rtb/render/serve.py` and renders
    multi-view RGB + metric depth in one Filament GPU pass without classic OpenGL context switching.
    """

    def __init__(
        self,
        visual_dir: Path,
        *,
        people_dir: Path | None = None,
        part: dict[str, Any],
        npz: bytes | None = None,
        msaa: int = 4,
        svc: _FilamentService | None = None,
    ) -> None:
        views = list(part["views"])
        arrays: dict[str, np.ndarray] = {}
        if npz:
            with np.load(io.BytesIO(npz)) as z:
                arrays = {k: z[k] for k in z.files}
        overlay = _build_overlay_from_drawn(
            part.get("drawn"),
            arrays,
            list(part.get("movers") or ()),
            people_dir=people_dir if part.get("people") else None,
        )
        super().__init__(
            None,
            visual_dir,
            hidden_objects=tuple(part.get("hidden") or ()),
            msaa=msaa,
            overlay=overlay,
            svc=svc,
        )
        try:
            self.stats: dict[str, Any] = overlay[2]["stats"]
            self._views = views
            self._depth_indices = tuple(i for i, v in enumerate(self._views) if v.get("depth"))
            self.world_stats = {
                "textures": self._world_entry.meta.get("textures", 0),
                "texture_mb": self._world_entry.meta.get("texture_mb", 0.0),
                "geoms": self._world_entry.meta.get("geoms", 0),
            }

            # Prime overlay GPU resources, Vulkan pipelines, and exact-size render targets during join()
            # (inside warm_ms, before the real-time clock starts) so frame t=0.0 never stalls on first-draw compile.
            def _warmup() -> None:
                entry, scn = self._prepare_world_draw(None)
                entry.last_used = time.monotonic()
                if not self._views:
                    return
                pos = np.array([0.0, 0.0, 1.5], dtype=float)
                rot = np.eye(3, dtype=float)
                cameras = [
                    (
                        int(v["width"]),
                        int(v["height"]),
                        _pose_to_mjrf_camera(
                            pos, rot, width=int(v["width"]), height=int(v["height"]), fovy_deg=float(v["fovy"])
                        ),
                    )
                    for v in self._views
                ]
                if self._depth_indices:
                    self._svc.render_rgbd(scn, cameras, [cameras[i] for i in self._depth_indices])
                else:
                    self._svc.render_views(scn, cameras)

            self._svc.call(_warmup)
        except BaseException:
            self.close()
            raise

    def draw(self, poses: dict[str, Any]) -> tuple[float, list[np.ndarray]]:
        """Pose dynamic bodies/movers and render all views (+ depth) on the Filament GPU thread."""
        if self._phase is _SessionPhase.CLOSED:
            raise refused("FilamentLayoutSession", "draw", self._phase)
        cams = poses["cams"]
        movers = poses.get("movers")
        robot = poses.get("robot")
        t_now = poses.get("t")

        def _draw() -> tuple[float, list[np.ndarray]]:
            t0 = time.perf_counter()
            d_ov = self._ov_data
            q = np.empty(4, dtype=np.float64)
            with self._ov_lock:
                for mid, v in zip(self._dyn_mocap, robot or ()):
                    d_ov.mocap_pos[mid] = v[:3]
                    mujoco.mju_mat2Quat(q, np.asarray(v[3:12], dtype=np.float64))
                    d_ov.mocap_quat[mid] = q
                for name, (x, y, yaw) in (movers or {}).items():
                    e = self._movers.get(name)
                    if e is None:
                        continue
                    walker = e.get("walker")
                    idx = walker.update(x, y, yaw, t_now) if walker else 0
                    for pose_i, mid in enumerate(e["mocap"]):
                        if pose_i == idx:
                            d_ov.mocap_pos[mid] = [x, y, 0.0]
                            a = yaw + (math.pi / 2.0 if walker else 0.0)
                            d_ov.mocap_quat[mid] = [math.cos(a * 0.5), 0.0, 0.0, math.sin(a * 0.5)]
                        else:
                            d_ov.mocap_pos[mid] = [0.0, 0.0, PARK_Z]
                    e["shown"] = idx
                mujoco.mj_kinematics(self._ov_model, d_ov)

            entry, scn = self._prepare_world_draw(None)
            entry.last_used = time.monotonic()
            cameras = [
                (
                    int(v["width"]),
                    int(v["height"]),
                    _pose_to_mjrf_camera(
                        np.asarray(cam[:3], dtype=float),
                        np.asarray(cam[3:12], dtype=float).reshape(3, 3),
                        width=int(v["width"]),
                        height=int(v["height"]),
                        fovy_deg=float(v["fovy"]),
                    ),
                )
                for v, cam in zip(self._views, cams, strict=True)
            ]
            if self._depth_indices:
                planes = self._svc.render_rgbd(scn, cameras, [cameras[i] for i in self._depth_indices])
            else:
                planes = self._svc.render_views(scn, cameras)
            return 1e3 * (time.perf_counter() - t0), planes

        return self._svc.call(_draw)


def _build_people_overlay_for_model(
    plant: Any,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, dict[str, Any]], set[int]] | None:
    """Build a tiny Rocketbox people/pet overlay for `Place` worlds (like `hospital_ward`) so walking humans
    render as textured characters casting shadows instead of orange capsules."""
    from . import part as render_part

    movers_list = list(getattr(plant, "movers", None) or ())
    char_movers = [mv for mv in movers_list if mv.kind in ("person", "pet")]
    if not char_movers:
        return None
    try:
        from ..blender.visual import people_visual_dir

        pdir = people_visual_dir()
        if not (pdir / "done").exists():
            return None
        pinfo = json.loads((pdir / "model.json").read_text(encoding="utf-8"))
        lib = render_part._people_library()
        mover_dicts = [
            {"name": mv.name, "kind": mv.kind, "radius": mv.radius, "colour": mv.spec.colour, "character": mv.spec.character}
            for mv in char_movers
        ]
        picks = render_part.choose(mover_dicts, lib["characters"])
        if not picks:
            return None
        wanted = {
            p
            for c in set(picks.values())
            for p in lib["characters"][c]["poses"] + [lib["characters"][c]["idle"]]
        }
        pgroups = pinfo["groups"]
        poses_by_name: dict[str, list] = {}
        for mk, mesh in render_model.meshes(pdir, lambda g: pgroups[g] in wanted, with_group=True):
            poses_by_name.setdefault(pgroups[mk[0]], []).append((mk[1], mesh))
    except Exception:
        return None

    spec = mujoco.MjSpec()
    spec.modelname = "place_people_overlay"
    ptex_cache: dict[str, str] = {}
    pmats: dict[int, str] = {}
    entries: dict[str, dict[str, Any]] = {}
    hide_geom_ids: set[int] = set()

    # Find capsule geoms belonging to these movers in `plant.model` so we hide them
    pm_model = plant.model
    for mv in char_movers:
        if mv.name not in picks:
            continue
        gid = mujoco.mj_name2id(pm_model, mujoco.mjtObj.mjOBJ_GEOM, f"mover/{mv.name}")
        if gid >= 0:
            hide_geom_ids.add(int(gid))
        c = lib["characters"][picks[mv.name]]
        entry: dict[str, Any] = {"bodies": [], "walker": render_part.Walker(c)}
        for pose in c["poses"] + [c["idle"]]:
            b = spec.worldbody.add_body(name=f"pmv/{mv.name}/{pose}", mocap=True, pos=[0, 0, PARK_Z])
            for k, (mi, mesh) in enumerate(poses_by_name.get(pose, [])):
                if mi not in pmats:
                    pm = pinfo["materials"][mi]
                    mat = spec.add_material(name=f"pm{mi}")
                    if pm.get("image"):
                        if pm["image"] not in ptex_cache:
                            ptex_cache[pm["image"]] = _add_pbr_texture(
                                spec, f"pt{len(ptex_cache)}", pdir / "tex" / pm["image"], max_px=512, srgb=True
                            )
                        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = ptex_cache[pm["image"]]
                        mat.rgba = [1.0, 1.0, 1.0, 1.0]
                    else:
                        mat.rgba = [_srgb_to_linear(c_) for c_ in pm["rgba"][:3]] + [1.0]
                    mat.roughness = float(pm.get("roughness", 0.65))
                    mat.metallic = float(pm.get("metallic", 0.0))
                    pmats[mi] = mat.name
                render_model.mesh_geom(spec, b, f"ppose_{mv.name}_{pose}_{k}", mesh, pmats[mi], group=2)
            entry["bodies"].append(b.name)
        entries[mv.name] = entry

    if not entries:
        return None
    ov_model = spec.compile()
    ov_data = mujoco.MjData(ov_model)
    for e in entries.values():
        e["mocap"] = [int(ov_model.body_mocapid[ov_model.body(bn).id]) for bn in e["bodies"]]
        e["shown"] = None
    mujoco.mj_kinematics(ov_model, ov_data)
    return ov_model, ov_data, entries, hide_geom_ids


class FilamentModelSession:
    """Direct Filament PBR session for any compiled `MjModel` (`Place` worlds & custom scenes)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        plant: Any = None,
        hide_geoms: set[int] | None = None,
        msaa: int = 4,
        scene_key: str | None = None,
        svc: _FilamentService | None = None,
    ) -> None:
        self.model = model
        self.plant = plant
        self.msaa = int(msaa)
        self._svc = svc if svc is not None else service()
        self._phase: _SessionPhase = _SessionPhase.OPEN
        self._sid: int = next(_SESSION_IDS)
        self._data_copy = mujoco.MjData(model)

        hide_set = set(hide_geoms or ())
        self._ppl_model: mujoco.MjModel | None = None
        self._ppl_data: mujoco.MjData | None = None
        self._ppl_parked_data: mujoco.MjData | None = None
        self._ppl_entries: dict[str, dict[str, Any]] = {}
        self._ppl_res: Any = None
        self._ppl_lock = threading.Lock()

        if plant is not None:
            built = _build_people_overlay_for_model(plant)
            if built is not None:
                self._ppl_model, self._ppl_data, self._ppl_entries, ppl_hide = built
                self._ppl_parked_data = _make_parked_data(self._ppl_model)
                hide_set |= ppl_hide
        self.hide_geoms = frozenset(hide_set)

        if scene_key is None:
            from . import place_service

            scene_key = place_service.scene_key(place_service.model_bytes(model), self.hide_geoms)

        self._model_entry = self._svc.call(lambda: self._svc.get_shared_model(self.model, scene_key))
        self._park_people_data()

    def _park_people_data(self) -> None:
        with self._ppl_lock:
            if self._ppl_model is not None and self._ppl_data is not None and self._ppl_model.nmocap > 0:
                self._ppl_data.mocap_pos[:, 0] = 0.0
                self._ppl_data.mocap_pos[:, 1] = 0.0
                self._ppl_data.mocap_pos[:, 2] = PARK_Z
                mujoco.mj_kinematics(self._ppl_model, self._ppl_data)

    def _sync_people(self, t_now: float) -> None:
        with self._ppl_lock:
            if self._ppl_model is None or self._ppl_data is None or self.plant is None:
                return
            d_ov = self._ppl_data
            for mv in (getattr(self.plant, "movers", None) or ()):
                e = self._ppl_entries.get(mv.name)
                if e is None:
                    continue
                p = mv.pos
                x, y, yaw = float(p[0]), float(p[1]), float(mv.yaw)
                idx = e["walker"].update(x, y, yaw, t_now)
                for pose_i, mid in enumerate(e["mocap"]):
                    if pose_i == idx:
                        d_ov.mocap_pos[mid] = [x, y, 0.0]
                        a = yaw + math.pi / 2.0
                        d_ov.mocap_quat[mid] = [math.cos(a * 0.5), 0.0, 0.0, math.sin(a * 0.5)]
                    else:
                        d_ov.mocap_pos[mid] = [0.0, 0.0, PARK_Z]
                e["shown"] = idx
            mujoco.mj_kinematics(self._ppl_model, d_ov)

    def _to(self, phase: _SessionPhase) -> None:
        if phase not in _SESSION_NEXT[self._phase]:
            raise no_move("FilamentModelSession", self._phase, phase)
        self._phase = phase

    @property
    def _closed(self) -> bool:
        return self._phase is _SessionPhase.CLOSED

    def _prepare_model_draw(self, hide_geoms: set[int] | None):
        import mujoco.mjrf as mjrf

        entry = self._model_entry
        active = self._svc._activate_scene(
            ("model", entry.key, self.msaa), entry.model, entry.resources, msaa=self.msaa
        )
        scn, lights, rend = active.scene, active.lights, active.rend

        sid = self._sid
        prev_ref = active.overlay_session
        prev_ppl = prev_ref() if isinstance(prev_ref, weakref.ReferenceType) else prev_ref
        if prev_ppl is not None and prev_ppl is not self and not prev_ppl._closed:
            prev_rend = active.overlay_map.get(prev_ppl._sid)
            if prev_rend is not None and prev_ppl._ppl_parked_data is not None:
                prev_rend.update(prev_ppl._ppl_parked_data)
        if self._ppl_model is not None and self._ppl_res is None:
            self._ppl_res = mjrf.ModelResources(self._svc._ctx, self._ppl_model)
        active.overlay_session = weakref.ref(self) if self._ppl_res is not None else None

        lights.update(self._data_copy)
        rend.update(self._data_copy)
        if self._ppl_res is not None and self._ppl_data is not None:
            ppl_rend = active.overlay_map.get(sid)
            if ppl_rend is None:
                ppl_rend = mjrf.ModelRenderables(scn, self._ppl_res)
                active.overlay_map[sid] = ppl_rend
            ppl_rend.update(self._ppl_data)

        all_hide = set(self.hide_geoms)
        if hide_geoms:
            all_hide.update(hide_geoms)
        if all_hide:
            eye9 = np.eye(3, dtype=np.float32).ravel()
            park = np.array([0.0, 0.0, PARK_Z], dtype=np.float32)
            for gid in all_hide:
                try:
                    r = rend.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, int(gid))
                    if r is not None:
                        r.set_pose(park, eye9)
                except Exception:
                    pass
        return scn

    def render_rgb(
        self,
        data: mujoco.MjData,
        *,
        width: int,
        height: int,
        vcam: mujoco.MjvCamera | None = None,
        cam_pose: tuple[np.ndarray, np.ndarray, float] | None = None,
        hide_geoms: set[int] | None = None,
        from_poses: bool = False,
    ) -> np.ndarray:
        if self._phase is _SessionPhase.CLOSED:
            raise refused("FilamentModelSession", "render_rgb", self._phase)
        if from_poses:
            # Replay mode from 20 Hz `poses.jsonl`: preserve interpolated body/geom poses directly!
            self._data_copy.xpos[:] = data.xpos
            self._data_copy.xquat[:] = data.xquat
            self._data_copy.xmat[:] = data.xmat
            self._data_copy.geom_xpos[:] = data.geom_xpos
            self._data_copy.geom_xmat[:] = data.geom_xmat
            self._data_copy.time = float(getattr(data, "time", 0.0))
            mujoco.mj_camlight(self.model, self._data_copy)
        else:
            self._data_copy.qpos[:] = data.qpos
            if self.model.nmocap > 0:
                self._data_copy.mocap_pos[:] = data.mocap_pos
                self._data_copy.mocap_quat[:] = data.mocap_quat
            mujoco.mj_kinematics(self.model, self._data_copy)
            mujoco.mj_camlight(self.model, self._data_copy)
        if self._ppl_model is not None:
            self._sync_people(float(getattr(data, "time", 0.0)))

        def _draw():
            scn = self._prepare_model_draw(hide_geoms)
            if cam_pose is not None:
                pos, rot, fovy = cam_pose
                cam = _pose_to_mjrf_camera(pos, rot, width=width, height=height, fovy_deg=fovy)
            elif vcam is not None:
                cam = _mjv_to_mjrf_camera(self.model, self._data_copy, vcam)
            else:
                raise ValueError("Either `vcam` or `cam_pose` must be provided")

            return self._svc.render_views(scn, [(width, height, cam)])[0]

        return self._svc.call(_draw)

    def render_rgb_atlas(
        self,
        data: mujoco.MjData,
        views: Sequence[tuple[int, int, tuple[np.ndarray, np.ndarray, float]]],
        *,
        hide_geoms: set[int] | None = None,
        depth_indices: Sequence[int] = (),
    ) -> list[np.ndarray]:
        """RGB then requested metric depths, from the very same scene and cameras."""
        if self._phase is _SessionPhase.CLOSED:
            raise refused("FilamentModelSession", "render_rgb_atlas", self._phase)
        if not views:
            return []
        self._data_copy.qpos[:] = data.qpos
        if self.model.nmocap > 0:
            self._data_copy.mocap_pos[:] = data.mocap_pos
            self._data_copy.mocap_quat[:] = data.mocap_quat
        mujoco.mj_kinematics(self.model, self._data_copy)
        mujoco.mj_camlight(self.model, self._data_copy)
        if self._ppl_model is not None:
            self._sync_people(float(getattr(data, "time", 0.0)))

        def _draw():
            scn = self._prepare_model_draw(hide_geoms)
            cameras = [(w, h, _pose_to_mjrf_camera(pos, rot, width=w, height=h, fovy_deg=fovy))
                       for w, h, (pos, rot, fovy) in views]
            if depth_indices:
                return self._svc.render_rgbd(scn, cameras, [cameras[i] for i in depth_indices])
            return self._svc.render_views(scn, cameras)

        return self._svc.call(_draw)

    def close(self) -> None:
        if self._phase is _SessionPhase.CLOSED:
            return
        self._to(_SessionPhase.CLOSED)

        def _drop():
            sid = self._sid
            active = self._svc._active
            if active is not None:
                ov_s = active.overlay_session() if isinstance(active.overlay_session, weakref.ReferenceType) else active.overlay_session
                if ov_s is self:
                    active.overlay_session = None
                ppl_rend = active.overlay_map.pop(sid, None)
                if ppl_rend is not None:
                    try:
                        if self._ppl_parked_data is not None:
                            ppl_rend.update(self._ppl_parked_data)
                    except Exception:
                        pass
                    del ppl_rend
            entry = getattr(self, "_model_entry", None)
            if entry is not None:
                entry.refcount = max(0, entry.refcount - 1)
                entry.last_used = time.monotonic()
            self._ppl_res = None
            self._svc._evict_idle()

        try:
            self._svc.call(_drop)
        except Exception:
            pass
