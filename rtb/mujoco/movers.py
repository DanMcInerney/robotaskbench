"""Movers as mocap bodies: the shared MoverSet decides where they are, and this writes it into MuJoCo. Mocap geoms do
not collide with static geometry or with each other. People are upright capsules of their footprint's radius, pets
capsules along their heading, objects balls resting on the ground."""

from __future__ import annotations

import json
import math

import mujoco

from ..actors.kinds import PERSON_HEIGHT
from ..actors.movers import MoverSet
from ..core.case import SHAPES_DIR
from ..places.assets import add_asset, resolve_asset

FLOOR_GAP = 0.02
LOOKS = "movers"  # the model's text that says whom its people and animals look like (`looks`)
COLOURS = {"person": [0.9, 0.6, 0.4, 1], "pet": [0.6, 0.4, 0.2, 1], "car": [0.3, 0.3, 0.8, 1],
           "object": [0.5, 0.5, 0.5, 1]}


def body_name(mover_name: str) -> str:
    return f"mover/{mover_name}"


def look(mover) -> dict:
    """What a renderer draws a mover from."""
    return {"name": mover.name, "kind": mover.kind, "radius": mover.radius, "colour": mover.spec.colour,
            "character": mover.spec.character}


def looks(model: mujoco.MjModel) -> list[dict]:
    """The `look` of each person and animal of a model, which carries them for a renderer that has nothing else."""
    at = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, LOOKS)
    if at < 0:
        return []
    start = int(model.text_adr[at])
    return json.loads(bytes(model.text_data[start:start + int(model.text_size[at]) - 1]))


def add_mover_bodies(spec: mujoco.MjSpec, movers: MoverSet) -> None:
    if folk := [look(m) for m in movers if m.kind in ("person", "pet")]:
        spec.add_text(name=LOOKS, data=json.dumps(folk))
    for m in movers:
        r = m.radius
        rgba = [*m.spec.colour, 1] if m.spec.colour is not None else COLOURS.get(m.kind, COLOURS["object"])
        if m.kind == "car":
            hl = max(1.6, r * 1.75)  # half-length (~1.8–2.1m -> 3.6–4.2m sedan)
            hw = max(0.75, r * 0.85)  # half-width (~0.85m -> 1.7m wide)
            chassis_z = 0.58
            b = spec.worldbody.add_body(name=body_name(m.name), mocap=True, pos=[*m.pos[:2], chassis_z])
            # the lower body (0.06 to 0.80 m) and the cabin (to 1.38 m): no rover drives under it, no drone flies
            # through it
            b.add_geom(name=body_name(m.name), type=mujoco.mjtGeom.mjGEOM_BOX, size=[hl, hw, 0.37],
                       pos=[0.0, 0.0, 0.43 - chassis_z], rgba=[0.0, 0.0, 0.0, 0.0])
            b.add_geom(name=f"{body_name(m.name)}/cabin_col", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=[hl * 0.54, hw * 0.88, 0.29], pos=[-hl * 0.06, 0.0, 1.09 - chassis_z],
                       rgba=[0.0, 0.0, 0.0, 0.0])
            add_asset(spec, b, resolve_asset(str(SHAPES_DIR / "car.glb")), body_name(m.name), pos=(0, 0, -chassis_z),
                      scale=(hl / 2.1, hw / 0.91, 1.0), shaped=False, colour=rgba)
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
