"""A station in the MuJoCo scene (rtb/core/stations.py): its boxes and its tray, each a box geom on one static body
`station/<name>`, drawn and felt, built only when a case's solver spawns at the station.

The body has no joint, so MuJoCo welds it to the world: what rests on it is borne by something static (the `held`
check's `touching_static`), and it meets no other static geom. Its board and tray are its robot's to touch
(`worked_geoms`): the plant's contacts count no bump of them, as of the floor. The world's own model, which the cameras
draw from Blender, has no station in it, so the plant hands the cameras and the record these bodies (`station_bodies`)
as it hands them the robots and the loose objects.
"""

from __future__ import annotations

import mujoco

from ..core.stations import all_boxes, stations_of, worked
from ..core.world import WorldMap

PREFIX = "station/"


def add_station(spec: mujoco.MjSpec, case, world: WorldMap) -> None:
    """Every station any robot of the case spawns at (0, 1, or more in heterogeneous rosters): its boxes & tray."""
    for name, station in stations_of(case, world):
        body = spec.worldbody.add_body(name=f"{PREFIX}{name}")
        for label, box in all_boxes(station).items():
            body.add_geom(name=f"{PREFIX}{name}/{label}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(box.pos),
                          size=list(box.half), rgba=list(box.rgba))


def station_bodies(model: mujoco.MjModel) -> list[int]:
    """The scene's station bodies (none in a case on the floor)."""
    return [b for b in range(model.nbody) if model.body(b).name.startswith(PREFIX)]


def worked_geoms(model: mujoco.MjModel, case, world: WorldMap) -> list[int]:
    """The geoms of the case's station(s) that its robot works on (`stations.worked`: its board and its tray); none in a
    case on the floor."""
    geoms: list[int] = []
    for name, station in stations_of(case, world):
        geoms.extend(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{PREFIX}{name}/{label}") for label in
                     sorted(worked(station)))
    return geoms
