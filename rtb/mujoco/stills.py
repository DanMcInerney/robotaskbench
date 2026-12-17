"""Still images of a world's visual model, for people reviewing a world: a plan view and eye-level views.

    python -m rtb dev render house [--out runs/render/house] [--width 960 --height 720 --samples 8]

The plan view hides the ceiling and looks straight down from high above with a narrow lens, so it reads almost like
a floor plan. Eye-level views stand at each map spot and look across the room toward the room's centre, or at a given
point. Frames come from the camera the robots' cameras use (rtb/render/camera.py).
"""

from __future__ import annotations

import base64
import math
from pathlib import Path

import numpy as np

from ..core.layout import overhead_names
from ..core.world import REPO, WorldMap
from ..core.world_layout import layout_of
from ..render.camera import Camera
from .camera import look_at


def render_stills(world_name: str, out: Path, width: int = 960, height: int = 720, samples: int = 8,
                  eye_z: float = 1.5) -> list[Path]:
    world = WorldMap.load(world_name)
    layout = layout_of(world)
    out.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = layout.size()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    written = []

    def save(cam: Camera, name: str, pose) -> None:
        frame = cam.draw(60.0, 0.0, pose)  # this view's own, or it raises and no file says it was drawn
        path = out / f"{name}.jpg"
        path.write_bytes(base64.b64decode(frame["data"]))
        written.append(path)

    height_m = 30.0
    half_y = max((y1 - y0) / 2, (x1 - x0) / 2 * height / width) + 0.8  # fit the wider side too
    fovy = 2 * math.degrees(math.atan(half_y / height_m))
    plan = Camera(world, width=width, height=height, fovy=fovy, samples=samples, quality=92,
                  hide=overhead_names(layout))
    try:
        save(plan, "plan", look_at((cx, cy, height_m), (cx, cy, 0.0)))
    finally:
        plan.close()

    eye = Camera(world, width=width, height=height, fovy=60.0, samples=samples, quality=92)
    try:
        for name, p in world.spots.items():
            room = next((r for r in world.regions.values() if r.contains(p)), None)
            target = room.center() if room is not None else np.array([cx, cy, 0.0])
            if np.linalg.norm(target[:2] - p[:2]) < 0.8:  # standing at the centre: look along the room's long side
                target = target + (np.array([1.5, 0, 0]) if (room.max[0] - room.min[0]) > (room.max[1] - room.min[1])
                                   else np.array([0, 1.5, 0]))
            save(eye, f"eye_{name}", look_at((p[0], p[1], eye_z), (target[0], target[1], 0.9)))
    finally:
        eye.close()
    return written


def default_out(world_name: str) -> Path:
    return REPO / "runs" / "render" / world_name
