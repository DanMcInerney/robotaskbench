"""Things added to a scene only so a person can look at it: the map's region boxes and an overview camera.

Neither collides with anything or changes what the robot senses. Regions are drawn in group 5, which is hidden by
default. Each world builder supplies its own overview camera's numbers (`overview(world_map)`).
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..core.world import WorldMap


def add_region_markers(spec: mujoco.MjSpec, world: WorldMap) -> None:
    for name, region in world.regions.items():
        lo, hi = np.array(region.min[:2], float), np.array(region.max[:2], float)
        spec.worldbody.add_site(name=f"region_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, group=5,
                                pos=[*(lo + hi) / 2, 0.01], size=[*(hi - lo) / 2, 0.01], rgba=[0, 1, 0, 0.1])


def add_overview_camera(spec: mujoco.MjSpec, pos: list[float], xyaxes: list[float], fovy: float) -> None:
    spec.worldbody.add_camera(name="overview", pos=pos, xyaxes=xyaxes, fovy=fovy)
