"""What stands in a world, as a robot or a person would hit it: each solid shape's outline on the floor."""

from __future__ import annotations

import json

import mujoco
import numpy as np

from ..core.footprints import convex_hull
from ..core.world import WorldMap
from .compiler import build


def footprints(world: WorldMap) -> list[tuple[np.ndarray, float, float]]:
    """Each solid shape's footprint, with its bottom and top."""
    model = build(world, None).compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    shapes, corner = mujoco.mjtGeom, np.array(list(np.ndindex(2, 2, 2))) * 2.0 - 1.0
    turn = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = np.array([[np.cos(a), np.sin(a), z] for a in turn for z in (-1, 1)])
    out = []
    for g in np.flatnonzero(model.geom_contype | model.geom_conaffinity):
        kind, size = mujoco.mjtGeom(model.geom_type[g]), model.geom_size[g]
        if kind in (shapes.mjGEOM_PLANE, shapes.mjGEOM_HFIELD):
            continue  # the ground
        if kind == shapes.mjGEOM_MESH:
            first, n = model.mesh_vertadr[model.geom_dataid[g]], model.mesh_vertnum[model.geom_dataid[g]]
            points = model.mesh_vert[first:first + n]
        elif kind == shapes.mjGEOM_BOX:
            points = corner * size
        else:  # a cylinder's, and round a capsule or a ball
            tall = {shapes.mjGEOM_CYLINDER: size[1], shapes.mjGEOM_CAPSULE: size[0] + size[1]}.get(kind, size[0])
            points = ring * (size[0], size[0], tall)
        points = points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        poly = convex_hull(points[:, :2])
        poly.setflags(write=False)  # shared by every ask: none may move it
        out.append((poly, float(points[:, 2].min()), float(points[:, 2].max())))
    return out


def obstacle_polygons(world: WorldMap, z_range=(0.02, 2.0)) -> list[np.ndarray]:
    """The footprints (convex polygons, Nx2, read-only) of everything a robot or person could hit in `z_range`."""
    lo, hi = z_range
    key = json.dumps(world.extra["place"], sort_keys=True)
    if key not in _EVERY:
        _EVERY[key] = footprints(world)
    return [poly for poly, bottom, top in _EVERY[key] if top > lo and bottom < hi]


_EVERY: dict[str, list[tuple[np.ndarray, float, float]]] = {}  # by the world's `place`
