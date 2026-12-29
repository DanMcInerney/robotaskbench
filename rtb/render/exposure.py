"""How a camera sets its own exposure, as those of RTB's robots do. The renderer lights a world once, so a dim one comes
out dark, and this brightens it over a few pictures. A bright picture is left as it is."""

from __future__ import annotations

import numpy as np

LIGHT = 0.6  # linear, of full scale: where the 98th percentile of a picture's brightness is put
MOST = 8.0  # three stops, about what a small sensor has left indoors in gain
SETTLES = 0.3  # of the way to the exposure it wants, in stops, each picture
EVERY = 8  # pixels, across and down, between those it measures

_S = np.arange(256) / 255
_LINEAR = np.where(_S <= 0.04045, _S / 12.92, ((_S + 0.055) / 1.055) ** 2.4)


class AutoExposure:
    """One camera's, over its pictures (sRGB, 8 bits)."""

    def __init__(self):
        self.gain: float | None = None  # linear, 1 or more; None until its first picture

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        bright = (rgb[::EVERY, ::EVERY] @ np.array([54, 183, 19])) >> 8
        wants = float(np.clip(LIGHT / max(_LINEAR[int(np.percentile(bright, 98))], 1e-4), 1.0, MOST))
        self.gain = wants if self.gain is None else self.gain * (wants / self.gain) ** SETTLES
        if self.gain < 1.01:
            return rgb
        x = np.minimum(_LINEAR * self.gain, 1.0)
        table = np.round(255 * np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)).astype(np.uint8)
        return np.frombuffer(rgb.tobytes().translate(table.tobytes()), np.uint8).reshape(rgb.shape)
