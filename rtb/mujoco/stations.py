"""A station in the scene (rtb/core/stations.py): its boxes and tray on one static body `station/<name>`, built only
when a case's robot spawns there. The world's picture has none, so the plant hands these bodies to the cameras and the
record.
"""

from __future__ import annotations

import mujoco

from ..core.materials import made_of
from ..core.stations import all_boxes, stations_of, worked
from ..core.world import WorldMap

PREFIX = "station/"


def add_station(spec: mujoco.MjSpec, case, world: WorldMap) -> None:
    for name, station in stations_of(case, world):
        body = spec.worldbody.add_body(name=f"{PREFIX}{name}")
        for label, box in all_boxes(station).items():
            made_of(body.add_geom(name=f"{PREFIX}{name}/{label}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(box.pos),
                                  size=list(box.half), rgba=list(box.rgba)), "plastic_matte" if "tray" in label else "wood")


def station_bodies(model: mujoco.MjModel) -> list[int]:
    return [b for b in range(model.nbody) if model.body(b).name.startswith(PREFIX)]


def worked_geoms(model: mujoco.MjModel, case, world: WorldMap) -> list[int]:
    """The board and the tray of the case's stations, which its robots' touch is no bump of."""
    geoms: list[int] = []
    for name, station in stations_of(case, world):
        geoms.extend(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}{name}/{label}") for label in
                     sorted(worked(station)))
    return geoms
