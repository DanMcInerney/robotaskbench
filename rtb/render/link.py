"""How a camera reaches the renderer that draws it (renderer.py): `join`.

- **In a trial's world** (`SOCKET`, set by the trial's owner: start.py's `world_args`): the renderer of the device
  the keeper gave the trial, over its socket (`Remote`). The world's container has no GPU and draws nothing.
- **Anywhere else** (the stills, a run's record drawn again, the tests): a renderer of the process's own, made on
  first use for the device the setting chooses (rtb/hosts/gpus.py's `chosen`), its GPU judged once as it is made
  (health.py's `check_gpu`), and kept for the process's life (`Local`).

Either way a camera's part is the same (part.py), drawn in the same scene for the same world, so its pictures are the
same to the bit.
"""

from __future__ import annotations

import atexit
import os
import threading
from pathlib import Path

import numpy as np

from . import wire
from .renderer import UPLOAD_S, Renderer
from .scene import FIRST_S, LOAD_S
from .wire import SOCKET

JOIN_S = LOAD_S + FIRST_S + UPLOAD_S + 30.0  # for a part to join: its scene may load first
DRAW_S = 120.0  # for a picture, at the most: its renderer fails one far sooner where its scene stalls


class Remote:
    """A camera's part on the renderer at `path`, over a connection of its own (wire.py)."""

    def __init__(self, path: Path, scene: dict, part: dict, npz: bytes | None):
        self.pipe = wire.connect(path)
        try:
            self.pipe.send({"op": "join", "scene": scene, "part": part}, [npz] if npz else ())
            answer, _ = self.pipe.receive(JOIN_S)
        except BaseException:
            self.pipe.close()
            raise
        if "joined" not in answer:
            self.pipe.close()
            raise RuntimeError(f"the renderer at {path} took no camera: {answer.get('refused', answer)}")
        self.said = answer["joined"]
        self.bottom_up = bool(self.said.get("bottom_up", True))
        self.layout = list(wire.pixel_layout(part["views"]))

    def draw(self, poses: dict) -> tuple[float, list[np.ndarray]]:
        """The views drawn at `poses` (renderer.py's `draw`): the renderer's time drawing them, in ms, and each view's
        picture followed by the requested metric depth planes, top row first."""
        self.pipe.send({"op": "draw", **poses})
        answer, pixels = self.pipe.receive(DRAW_S)
        if "drawn" not in answer:
            raise RuntimeError(f"the renderer drew no picture: {answer.get('failed', answer)}")
        return float(answer["drawn"]["ms"]), wire.unpack_pixels(self.layout, pixels, bottom_up=self.bottom_up)

    def close(self) -> None:
        self.pipe.close()


class Local:
    """A camera's part on this process's own renderer of `device` (the module's text)."""

    def __init__(self, device: str, scene: dict, part: dict, npz: bytes | None):
        self.renderer = own(device)
        self.joined = self.renderer.join(scene, part, npz)
        self.said = self.joined.said

    def draw(self, poses: dict) -> tuple[float, list[np.ndarray]]:
        """As `Remote.draw`; each picture valid until the next."""
        ms = self.renderer.draw(self.joined, poses)
        p = self.joined.part
        return ms, [p.read(i) for i in range(len(p.out))]

    def close(self) -> None:
        self.renderer.leave(self.joined)


_OWN: dict[tuple[str, Path], Renderer] = {}
_OWN_LOCK = threading.Lock()


def own(device: str) -> Renderer:
    """This process's renderer of `device` for the render cache it reads now, made on first use, its GPU judged then
    (the module's text)."""
    from ..core.paths import cache_root
    from ..hosts import gpus
    from .health import check_gpu

    key = (device, cache_root().resolve())
    with _OWN_LOCK:
        renderer = _OWN.get(key)
        if renderer is None:
            gpu = gpus.named(device)
            if gpu is not None:
                check_gpu(smi=gpu.smi)
            if not _OWN:
                atexit.register(_close_own)  # its scenes' contexts freed before the interpreter goes
            renderer = _OWN[key] = Renderer(device, key[1])
        return renderer


def _close_own() -> None:
    with _OWN_LOCK:
        made = list(_OWN.values())
        _OWN.clear()
    for renderer in made:
        renderer.close()


def join(scene: dict, part: dict, npz: bytes | None = None) -> Remote | Local:
    """A camera's part (renderer.py's `join`: `scene` and `part` as said there, `npz` the drawn geoms' meshes) on
    the renderer that draws for this process (the module's text)."""
    from ..hosts import gpus

    path = os.environ.get(SOCKET)
    if path:
        return Remote(Path(path), scene, part, npz)
    return Local(gpus.chosen(), scene, part, npz)
