"""How a camera reaches the engine that draws it: in a trial's world, the renderer's socket (`Remote`), as its container
has no GPU; anywhere else, this process's own engine (`Local`). The same code draws either way."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..core.paths import cache_root
from . import wire
from .wire import SOCKET

JOIN_S = 150.0  # for a camera's things to reach the GPU, its world's perhaps first
DRAW_S = 120.0


class Remote:
    def __init__(self, path: Path, world: Path, models: Sequence[bytes], views: list[dict]):
        self.pipe, self.views = wire.connect(path), views
        try:
            self.pipe.send({"op": "join", "world": str(world.relative_to(cache_root())), "views": views,
                            "sizes": [len(m) for m in models]}, models)
            answer, _ = self.pipe.receive(JOIN_S)
            if "joined" not in answer:
                raise RuntimeError(f"the renderer at {path} took no camera: {answer.get('refused', answer)}")
        except BaseException:
            self.pipe.close()
            raise
        self.said = answer["joined"]

    def draw(self, poses: np.ndarray, cams: list, frame_timing: list | None = None) -> tuple[float, list[np.ndarray]]:
        """The views from `cams` with the bodies at `poses`: the ms drawing took, then the pictures and the depths."""
        self.pipe.send({"op": "draw", "cams": cams, "frame_timing": frame_timing}, [np.ascontiguousarray(poses)])
        answer, pixels = self.pipe.receive(DRAW_S)
        if "drawn" not in answer:
            raise RuntimeError(f"the renderer drew no picture: {answer.get('failed', answer)}")
        return float(answer["drawn"]["ms"]), wire.unpack_pixels(wire.pixel_layout(self.views), pixels)

    def close(self) -> None:
        self.pipe.close()


class Local:
    def __init__(self, world: Path, models: Sequence[bytes], views: list[dict]):
        from . import filament

        self.session, self.views = filament.Session(filament.engine(), world, models), views
        self.said = self.session.said

    def draw(self, poses: np.ndarray, cams: list, frame_timing: list | None = None) -> tuple[float, list[np.ndarray]]:
        return self.session.draw(poses, [{**v, "pose": c} for v, c in zip(self.views, cams, strict=True)])

    def close(self) -> None:
        self.session.close()


def join(world: Path, models: Sequence[bytes], views: list[dict]) -> Remote | Local:
    """A camera of `views` in the world whose picture is at `world`, with a trial's `models` (rtb/mujoco/picture.py)."""
    if path := os.environ.get(SOCKET):
        return Remote(Path(path), world, models, views)
    return Local(world, models, views)
