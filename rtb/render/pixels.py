"""Colours between what a screen shows (sRGB) and light as it adds up (linear), and an image file's pixels."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def load_rgb(path: Path, most_px: int) -> np.ndarray:
    """(height, width, 3), no side longer than `most_px`."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((most_px, most_px), Image.Resampling.LANCZOS)
        return np.asarray(image)


def picture_size(view: dict) -> dict:
    """A view's picture's width and height, swapped where it is turned on its side."""
    w, h = view["width"], view["height"]
    return {"width": h, "height": w} if view.get("rotate", 0) % 180 else {"width": w, "height": h}
