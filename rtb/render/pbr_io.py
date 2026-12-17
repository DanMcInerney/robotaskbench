"""Shared PBR texture & color-space utilities (`rtb/render/pbr_io.py`).

Single source of truth for sRGB->linear conversion, LANCZOS image loading, ORM channel packing, and `MjSpec`
2D texture upload, shared across `filament`, `native_scene`, `places/pbr_materials`, and `places/assets`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def srgb_to_linear(c: float) -> float:
    """IEC 61966-2-1 scalar sRGB to linear light conversion."""
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def load_rgb_resized(path: Path, max_px: int) -> np.ndarray:
    """Load an image as uint8 `(H, W, 3)` RGB, downscaling smoothly with LANCZOS if `max(w, h) > max_px`."""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max_px > 0 and max(im.size) > max_px:
            scale = max_px / max(im.size)
            im = im.resize(
                (max(1, round(im.size[0] * scale)), max(1, round(im.size[1] * scale))),
                Image.Resampling.LANCZOS,
            )
        return np.asarray(im, dtype=np.uint8)


def upload_spec_texture(
    spec: Any,
    tex_cache: dict[Any, str],
    key: Any,
    arr: np.ndarray,
    *,
    srgb: bool,
    prefix: str = "rtb_t",
) -> str:
    """Upload a `(H, W, 3)` uint8 texture once onto `spec` and return its registered MuJoCo texture name."""
    import mujoco

    if key in tex_cache:
        return tex_cache[key]
    h = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:10]
    tname = f"{prefix}_{h}_{len(tex_cache)}"
    tex = spec.add_texture(
        name=tname,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        nchannel=3,
    )
    tex.colorspace = (
        mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
    )
    tex.data = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    tex_cache[key] = tex.name
    return tex.name
