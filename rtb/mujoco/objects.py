"""A case's loose objects as MuJoCo free bodies `object/<name>`, placed for the seed. A shape is a primitive, a `knife`
in its stand, one of RTB's own models (rtb/objects/shapes/shapes.yaml) or any other 3D model, an `asset`. A friction the
case gives has priority 1, so it holds even where it is lower than the surface's: MuJoCo otherwise takes the larger.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..core.case import KNIFE_BLADE, KNIFE_BOLSTER, KNIFE_STAND, SHAPES, SHAPES_DIR, Case, ObjectSpec
from ..core.materials import GIVEN, Material, made_of, material
from ..core.placement import object_starts, object_velocities, objects_present
from ..core.world import WorldMap
from ..places.assets import add_asset, resolve_asset
from ..places.looks import Looks, look

ROLLING = (0.01, 0.002)  # torsional and rolling friction for spheres and cylinders
KNIFE_SHARES = (0.5, 0.05, 0.45)  # a knife's mass in its handle, bolster and blade
BLADE_BITS, STAND_BITS = (2, 1), (4, 1)  # (contype, conaffinity): blade and stand pass through each other alone
STAND = Material("wood", (0.42, 0.27, 0.15), roughness=0.5, metallic=0.02)
HANDLE = Material("wood", tinted=True, roughness=0.52, metallic=0.04)
BOLSTER = Material("steel_smooth", (0.64, 0.66, 0.70), roughness=0.22, metallic=0.88)
BLADE = Material("steel_smooth", (0.84, 0.86, 0.90), roughness=0.14, metallic=0.94)


def touch_of(o: ObjectSpec, part: str) -> str:
    """What a part of it is to what touches it: what its shape says of that part, or else its own material."""
    if o.shape == "knife":
        return "steel_smooth" if part in ("bolster", "blade") else material(o.material or "wood").touch
    row = SHAPES.get(o.shape, {})
    own = next((t["material"] for t in row.get("touch", ()) if t["name"] == part and "material" in t), None)
    return material(own or o.material or row.get("material", "plastic_matte")).touch


def _touched(g, o: ObjectSpec, part: str, *, rolls: bool = False) -> None:
    if o.friction is not None:
        g.priority, g.friction = GIVEN, [o.friction, *g.friction[1:]]
    made_of(g, touch_of(o, part))
    if rolls:
        g.condim, g.friction = 6, [g.friction[0], *ROLLING]


def add_objects(spec: mujoco.MjSpec, case: Case, world: WorldMap, seed: int) -> None:
    starts, looks = object_starts(case, world, seed), Looks(spec, tag="object_")
    for o in objects_present(case, seed):
        x, y, z, yaw = starts[o.name]
        sx, sy, sz = o.extent()
        b = spec.worldbody.add_body(name=f"object/{o.name}", pos=[x, y, z],
                                    quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        b.add_freejoint()
        if o.shape == "knife":
            _knife(spec, b, o, (x, y, yaw), looks)
            continue
        if o.shape in SHAPES:
            _modelled(spec, b, o)
            continue
        if o.shape == "asset":
            add_asset(spec, b, resolve_asset(o.asset), f"object/{o.name}", size=o.extent(), centred=True, mass=o.mass,
                      each=lambda geom, o=o: _touched(geom, o, "col", rolls=True))
            continue
        if o.shape == "sphere":
            kind, size = mujoco.mjtGeom.mjGEOM_SPHERE, [sx / 2, 0.0, 0.0]
        elif o.shape == "cylinder":
            kind, size = mujoco.mjtGeom.mjGEOM_CYLINDER, [sx / 2, sz / 2, 0.0]
        else:
            kind, size = mujoco.mjtGeom.mjGEOM_BOX, [sx / 2, sy / 2, sz / 2]
        g = b.add_geom(name=f"object/{o.name}/geom", type=kind, size=size, mass=o.mass, material=looks.material(look(o.material, o.colour)))
        _touched(g, o, "geom", rolls=o.shape != "box")


def _modelled(spec: mujoco.MjSpec, b, o: ObjectSpec) -> None:
    """One of RTB's own shapes: the picture its model gives, and the boxes and cylinders that touch."""
    size = np.array(o.extent())
    add_asset(spec, b, resolve_asset(str(SHAPES_DIR / f"{o.shape}.glb")), f"object/{o.name}", size=size, centred=True, shaped=False, colour=o.colour)
    for part in SHAPES[o.shape]["touch"]:
        box = "box" in part
        x, y, z = size * part["box" if box else "cylinder"]
        g = b.add_geom(name=f"object/{o.name}/{part['name']}", pos=size * part.get("at", (0, 0, 0)), rgba=[0.0] * 4, group=3,
                       type=mujoco.mjtGeom.mjGEOM_BOX if box else mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=[x, y, z] if box else [x, z, 0.0], mass=o.mass * part.get("mass", 1.0),
                       **{k: part[k] for k in ("condim", "friction", "priority") if k in part})
        if "friction" not in part:
            _touched(g, o, part["name"], rolls=not box)


def _knife(spec: mujoco.MjSpec, b, o: ObjectSpec, at: tuple[float, float, float], looks: Looks) -> None:
    (handle_d, handle_l, blade_l), (bol_r, bol_t), (blade_w, blade_t) = o.size, KNIFE_BOLSTER, KNIFE_BLADE
    handle, bolster, blade = (o.mass * k for k in KNIFE_SHARES)
    g_handle = b.add_geom(name=f"object/{o.name}/handle", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[handle_d / 2, handle_l / 2, 0.0],
                          pos=[0.0, 0.0, handle_l / 2], mass=handle, material=looks.material(look(o.material, o.colour, plain=HANDLE)))
    _touched(g_handle, o, "handle", rolls=True)
    g_bolster = b.add_geom(name=f"object/{o.name}/bolster", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[bol_r, bol_t / 2, 0.0],
               pos=[0.0, 0.0, -bol_t / 2], mass=bolster, material=looks.material(BOLSTER))
    g_blade = b.add_geom(name=f"object/{o.name}/blade", type=mujoco.mjtGeom.mjGEOM_BOX,
               size=[blade_t / 2, blade_w / 2, blade_l / 2], pos=[0.0, 0.0, -bol_t - blade_l / 2], mass=blade,
               material=looks.material(BLADE), contype=BLADE_BITS[0], conaffinity=BLADE_BITS[1])
    _touched(g_bolster, o, "bolster")
    _touched(g_blade, o, "blade")
    b.add_site(name=f"object/{o.name}/tip", pos=[0.0, 0.0, -bol_t - blade_l])
    x, y, yaw = at
    side, clear = KNIFE_STAND
    h = blade_l + clear
    stand = spec.worldbody.add_body(name=f"stand/{o.name}", pos=[x, y, b.pos[2] - bol_t - h / 2],
                                    quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    stand.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[side / 2, side / 2, h / 2], material=looks.material(STAND),
                   contype=STAND_BITS[0], conaffinity=STAND_BITS[1])


def place_objects(model: mujoco.MjModel, data: mujoco.MjData, case: Case, world: WorldMap, seed: int) -> dict[str, int]:
    """Puts each where the seed starts it, so that every seed shares one compiled model, and gives its body by name. A
    knife stands in its stand, which is compiled where it is."""
    starts = object_starts(case, world, seed)
    bodies = {o.name: model.body(f"object/{o.name}").id for o in objects_present(case, seed)}
    for o in objects_present(case, seed):
        if o.shape != "knife":
            x, y, z, yaw = map(float, starts[o.name])
            at = int(model.jnt_qposadr[model.body_jntadr[bodies[o.name]]])
            data.qpos[at:at + 7] = model.qpos0[at:at + 7] = [x, y, z, math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]
    return bodies


class Releases:
    """The case's objects that are set going, each released once. `at` keeps when (None until then), the truth's
    `released_t`."""

    def __init__(self, model: mujoco.MjModel, case: Case, seed: int):
        velocity = object_velocities(case, seed)
        self.objects = {o.name: (o, velocity[o.name], model.body(f"object/{o.name}").id)
                        for o in objects_present(case, seed) if o.name in velocity}
        self.at: dict[str, float | None] = {name: None for name in self.objects}

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, t: float, robot: tuple | None) -> None:
        """`robot`: the solver's (xy, footprint radius), which an object that waits for the robot measures from."""
        for name, (o, (vx, vy), body) in self.objects.items():
            if self.at[name] is not None:
                continue
            if o.waits_for_robot_m > 0:
                half = 0.5 * max(o.extent()[:2])
                if robot is None or math.dist(robot[0][:2], data.xpos[body][:2]) - robot[1] - half > o.waits_for_robot_m:
                    continue
            dof = model.jnt_dofadr[model.body_jntadr[body]]
            data.qvel[dof:dof + 2] = (vx, vy)
            if o.shape == "sphere":  # rolling: the spin about the level axis across its way, in the body's own frame
                r = o.extent()[0] / 2
                data.qvel[dof + 3:dof + 6] = data.xmat[body].reshape(3, 3).T @ (-vy / r, vx / r, 0.0)
            self.at[name] = round(t, 3)
