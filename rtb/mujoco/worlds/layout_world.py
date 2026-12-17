"""MuJoCo geometry for a world described by a layout (rtb/core/layout.py), such as worlds/house.yaml.

The same layout feeds Blender's render scene (rtb/blender/scene.py), so what a camera sees is what the robot hits:
- walls, lintels, sills, glass and closed doors from `wall_boxes`; procedural fixtures (counters, a bath...) from
  `fixture_boxes`;
- every prebuilt model from its collision file, worlds/assets/<id>.json (written by `rtb dev assets`): one box for
  `box`, convex meshes for `hulls`, nothing for `none`; a per-seed thing (`choices`) only at the seed's place, while
  `obstacle_polygons` (rtb/core/footprints.py) keeps every place it may take, so the map stays clear of all of them;
- a floor plane named "floor" and a ceiling at wall height (or at the layout's `lid`: outdoors, high above the
  fronts). The ceiling is invisible here but collides, so a drone cannot leave through the top, and touching it
  counts as a bump. Outdoors it reaches 20 m past the boundary, so a drone over a hoarding still meets it. Rugs and
  floors (a road, a pavement) are flat and do not collide.

Case options: `furniture` (default true) drops every model and fixture when false. Any other option is refused. Region
markers, loose objects and the overview camera are added by scene assembly (rtb/mujoco/scene.py).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ...core.case import Case
from ...core.layout import Box, Layout, chosen, fixture_boxes, unchosen, wall_boxes
from ...core.world import WorldMap
from ...core.world_layout import asset_shapes, layout_of, resolved_placements

OPTIONS = {"furniture"}
RGBA = {"wall": [0.92, 0.9, 0.86, 1], "glass": [0.7, 0.85, 0.95, 0.25], "door_wood": [0.5, 0.33, 0.2, 1],
        "cabinet": [0.55, 0.4, 0.25, 1], "countertop": [0.85, 0.85, 0.82, 1], "appliance": [0.92, 0.92, 0.9, 1],
        "ceramic": [0.97, 0.97, 0.97, 1], "ceramic_off": [0.95, 0.95, 0.92, 1], "cabinet_white": [0.95, 0.95, 0.95, 1],
        "steel": [0.7, 0.7, 0.72, 1], "frame": [0.97, 0.97, 0.95, 1], "model": [0.6, 0.45, 0.3, 1],
        "shutter": [0.62, 0.64, 0.66, 1], "plastic_dark": [0.1, 0.1, 0.11, 1],
        "plastic_red": [0.75, 0.12, 0.1, 1], "plastic_blue": [0.12, 0.3, 0.75, 1], "plastic_green": [0.15, 0.6, 0.25, 1]}


def _quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _rgba(material: str) -> list[float]:
    if material.startswith("rgb:"):  # a plain colour, "rgb:r,g,b"
        return [*(float(v) for v in material[4:].split(",")), 1.0]
    return RGBA.get(material, RGBA["model"])


def _add_box(wb, b: Box, group: int = 0) -> None:
    rgba = _rgba(b.material)
    wb.add_geom(name=b.name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(b.centre), size=list(b.half),
                quat=_quat(b.yaw), rgba=rgba, group=group)


def build(case: Case, world: WorldMap, seed: int) -> mujoco.MjSpec:
    unknown = set(case.options) - OPTIONS
    if unknown:
        raise ValueError(f"world {world.name}: unknown case options {sorted(unknown)}; it accepts {sorted(OPTIONS)}")
    layout = layout_of(world)
    x0, y0, x1, y1 = layout.size()
    spec = mujoco.MjSpec()
    spec.modelname = world.name
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.visual.quality.shadowsize = 0
    spec.stat.extent, spec.stat.center = float(max(x1 - x0, y1 - y0)) + 2, [(x0 + x1) / 2, (y0 + y1) / 2, 1]
    tex = spec.add_texture(name="floor_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=256, height=256,
                           rgb1=[0.55, 0.45, 0.35], rgb2=[0.5, 0.4, 0.3])
    spec.add_material(name="floor_mat", textures=["", tex.name], texrepeat=[x1 - x0, y1 - y0], texuniform=True)
    wb = spec.worldbody
    wb.add_light(name="sun", pos=[(x0 + x1) / 2, (y0 + y1) / 2, 8], dir=[0, 0, -1],
                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7, 0.7, 0.7], castshadow=False)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0], material="floor_mat")
    t = layout.thickness["exterior"] if layout.ceiling else 20.0
    wb.add_geom(name="ceiling", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2 + t, (y1 - y0) / 2 + t, 0.05],
                pos=[(x0 + x1) / 2, (y0 + y1) / 2, layout.lid_z() + 0.05], rgba=[1, 1, 1, 0], group=5)
    for b in wall_boxes(layout):
        if b.collide:
            _add_box(wb, b)
    if case.options.get("furniture", True):
        for b in fixture_boxes(layout):
            if b.choice is not None and b.option != chosen(layout, seed)[b.choice]:
                continue  # a per-seed fixture at a place this seed leaves empty
            if b.collide:
                _add_box(wb, b)
        _add_models(spec, layout, seed)
    return spec


def overview(world: WorldMap) -> dict:
    """Looks down on the layout from 15 m, from 1.5 m south of its edge."""
    x0, y0, x1, y1 = layout_of(world).size()
    return {"pos": [(x0 + x1) / 2, y0 - 1.5, 15.0], "xyaxes": [1, 0, 0, 0, 0.95, 0.31], "fovy": 55}


def _add_models(spec: mujoco.MjSpec, layout: Layout, seed: int | None = None) -> None:
    """Each placed model's collision shapes, in its normalised frame, moved by the placement. A per-seed thing
    (layout.choices) stands only at the place this seed picks."""
    wb = spec.worldbody
    places, _ = resolved_placements(layout)
    skip = {p.name for p in unchosen(layout, places, seed)}
    meshes: set[str] = set()
    for p in places:
        if p.name in skip:
            continue
        shapes = asset_shapes(p.asset)
        mode = shapes["collision"]["mode"]
        sx, sy, sz = (v * p.scale for v in shapes["bbox"])
        if mode == "box":
            wb.add_geom(name=f"model/{p.name}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[p.x, p.y, p.z + sz / 2],
                        size=[sx / 2, sy / 2, sz / 2], quat=_quat(p.yaw), rgba=RGBA["model"])
        elif mode == "hulls":
            c, s = math.cos(p.yaw), math.sin(p.yaw)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            for k, hull in enumerate(shapes["collision"]["hulls"]):
                # Vertices are placed in world coordinates, so MuJoCo's own re-centring of meshes cannot move them.
                v = (np.asarray(hull, float) * p.scale) @ rot.T + [p.x, p.y, p.z]
                mesh = f"hull/{p.name}/{k}"
                if mesh not in meshes:
                    spec.add_mesh(name=mesh, uservert=v.ravel().tolist())
                    meshes.add(mesh)
                wb.add_geom(name=f"model/{p.name}/{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh,
                            rgba=RGBA["model"])
        elif mode != "none":
            raise ValueError(f"asset {p.asset}: unknown collision mode {mode!r}")
