"""Movers as mocap bodies: the shared MoverSet decides where they are; this writes it into MuJoCo.

Each mover is one mocap body with one collision geom, so robot-mover contacts come from MuJoCo. Mocap geoms do not
collide with static geometry or with each other. People are upright capsules whose radius is the mover's footprint
radius; pets are capsules lying along their heading; objects are balls of their radius resting on the ground.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..actors.kinds import PERSON_HEIGHT
from ..actors.movers import MoverSet

FLOOR_GAP = 0.02
COLOURS = {"person": [0.9, 0.6, 0.4, 1], "pet": [0.6, 0.4, 0.2, 1], "car": [0.3, 0.3, 0.8, 1],
           "object": [0.5, 0.5, 0.5, 1]}


def body_name(mover_name: str) -> str:
    return f"mover/{mover_name}"


def add_mover_bodies(spec: mujoco.MjSpec, movers: MoverSet) -> None:
    car_meshes: dict[str, str] = {}
    car_mats: dict[str, str] = {}
    for m in movers:
        r = m.radius
        rgba = [*m.spec.colour, 1] if m.spec.colour is not None else COLOURS.get(m.kind, COLOURS["object"])
        if m.kind == "car":
            from ..render import car_mesh

            hl = max(1.6, r * 1.75)  # half-length (~1.8–2.1m -> 3.6–4.2m sedan)
            hw = max(0.75, r * 0.85)  # half-width (~0.85m -> 1.7m wide)
            chassis_z = 0.58
            b = spec.worldbody.add_body(name=body_name(m.name), mocap=True, pos=[*m.pos[:2], chassis_z])
            # Full-height 2-box sedan collision hull: lower body [0.06..0.80 m] + cabin [0.80..1.38 m]
            # Prevents small rovers driving underneath or drones flying through the visual roof!
            b.add_geom(name=body_name(m.name), type=mujoco.mjtGeom.mjGEOM_BOX, size=[hl, hw, 0.37],
                       pos=[0.0, 0.0, 0.43 - chassis_z], rgba=[0.0, 0.0, 0.0, 0.0])
            b.add_geom(name=f"{body_name(m.name)}/cabin_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[hl * 0.54, hw * 0.88, 0.29], pos=[-hl * 0.06, 0.0, 1.09 - chassis_z],
                       rgba=[0.0, 0.0, 0.0, 0.0])
            # Sculpted multi-part PBR sedan visual mesh resting cleanly on z=0
            car_mesh.add_sedan_to_body(
                spec,
                b,
                body_name(m.name),
                rgba,
                length=hl * 2.0,
                width=hw * 2.0,
                height=1.38,
                group=2,
                z_offset=-chassis_z,
                shared_meshes=car_meshes,
                shared_mats=car_mats,
            )
            continue
        shape = mujoco.mjtGeom.mjGEOM_CAPSULE
        if m.kind == "pet":
            half_len, z, quat = r, 0.7 * r + FLOOR_GAP, [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]
            size = [0.7 * r, half_len, 0]
        elif m.kind == "object":
            shape, z, quat, size = mujoco.mjtGeom.mjGEOM_SPHERE, r + FLOOR_GAP, [1, 0, 0, 0], [r, 0, 0]
        else:
            half_len = max(PERSON_HEIGHT / 2 - r, 0.05)
            z, quat, size = half_len + r + FLOOR_GAP, [1, 0, 0, 0], [r, half_len, 0]
        b = spec.worldbody.add_body(name=body_name(m.name), mocap=True, pos=[*m.pos[:2], z])
        b.add_geom(name=body_name(m.name), type=shape, size=size, quat=quat, rgba=rgba)


def mover_zspan(kind: str, radius: float) -> tuple[float, float]:
    """Vertical extent of a mover's capsule, matching add_mover_bodies."""
    if kind == "pet":
        return (0.0, 1.4 * radius + FLOOR_GAP)
    if kind == "object":
        return (0.0, 2 * radius + FLOOR_GAP)
    return (0.0, max(PERSON_HEIGHT, 2 * radius) + FLOOR_GAP)


class MoverBodies:
    """Writes MoverSet positions and headings into the mocap bodies."""

    def __init__(self, model: mujoco.MjModel, movers: MoverSet):
        self.movers = movers
        self.ids = []
        for m in movers:
            b = model.body(body_name(m.name)).id
            self.ids.append((int(model.body_mocapid[b]), float(model.body_pos[b][2])))
        self.body_ids = {m.name: model.body(body_name(m.name)).id for m in movers}

    def write(self, data: mujoco.MjData) -> None:
        for m, (mocap, z) in zip(self.movers, self.ids):
            p = m.pos
            data.mocap_pos[mocap] = [p[0], p[1], z]
            data.mocap_quat[mocap] = [math.cos(m.yaw / 2), 0.0, 0.0, math.sin(m.yaw / 2)]
