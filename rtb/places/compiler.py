"""A world's `place:` block as MuJoCo models of the same shapes: `build`, what a trial's physics touches and its lasers
meet, and `picture`, what is fixed to the world as the cameras see it. What can move has its textures in `build`: a
trial's cameras draw it from there (rtb/mujoco/picture.py)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import mujoco
import numpy as np

from ..core.cachefile import path_digest
from ..core.ground import covers
from ..core.materials import MATERIALS, Material, made_of, material
from ..core.rng import rng_stream
from ..core.world import WorldMap, stand_of
from ..objects.articulated import add_articulated_object
from ..render.pixels import load_rgb
from .assets import add_asset, resolve_asset
from .catalog import fetch_missing
from .lighting import PRESETS, light, preset_of
from .looks import Looks, look, sign, texture_maps
from .schema import (
    ARTICULATED_KINDS, HeightfieldSpec, Opening, PlaceDefinition, PolygonRoom, PropSpec, RampSpec, StairsSpec, Stand, SurfaceSpec,
)
from .walls import LEAST_M, Wall, walls

# What a thing looks like where its world names no material.
FLOOR, WALL, TABLE, SLOPE, GROUND = (material(name) for name in ("floor_tile", "white_plaster", "oak_wood", "anti_slip_concrete", "gravel"))
_GEOM = mujoco.mjtGeom


def _turned(yaw: float, pitch: float = 0.0) -> list[float]:
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([yaw, pitch, 0.0]), "zyx")
    return quat.tolist()


LEAF_M = 0.045  # the thickness of a door's leaf
PANE_M = 0.024
BAR_M = 0.07  # between two panes
FRAME_M = 0.035  # the width of a casing
PROUD_M = 0.014  # how far a casing stands out of its wall


def _add_wall(looks: Looks, body, wall: Wall, of: Material, baseboard: Material | None) -> None:
    """The wall's pieces: whole between its openings, and what is left below and above each."""
    def piece(name: str, lo: float, hi: float, bottom: float, top: float, of: Material, thick: float = wall.thickness) -> None:
        if hi - lo > LEAST_M and top - bottom > LEAST_M:
            looks.box(body, f"place/{wall.owner}/{name}", [(hi - lo) / 2, thick / 2, (top - bottom) / 2],
                      [*wall.at((lo + hi) / 2, wall.aside), wall.base + (bottom + top) / 2], of, quat=_turned(wall.yaw))

    for k, (lo, hi) in enumerate(wall.solid()):
        piece(f"wall_{wall.index}_{k}", lo, hi, 0.0, wall.height, of)
        if baseboard:
            piece(f"baseboard_{wall.index}_{k}", lo, hi, 0.0, 0.11, baseboard, wall.thickness + 0.024)
    for lo, hi, op in wall.cuts:
        at = f"{wall.index}_{round((lo + hi) / 2, 2)}"
        piece(f"sill_{at}", lo, hi, 0.0, op.sill_m, of)
        piece(f"lintel_{at}", lo, hi, op.height_m, wall.height, of)


def _add_opening(looks: Looks, body, wall: Wall, lo: float, hi: float, op: Opening) -> None:
    """Its casing, and a door's leaf or a window's panes. All of it is solid: a robot meets what its camera sees."""
    window = op.sill_m > 0
    frame, fill = op.frame or ("wood_trim" if window else None), op.fill or ("daylight" if window else None)
    bottom, top = op.sill_m, min(op.height_m, wall.height)

    def piece(name: str, s0: float, s1: float, z0: float, z1: float, of: str, thick: float) -> None:
        body.add_geom(name=f"place/{wall.owner}/{name}_{wall.index}_{round((lo + hi) / 2, 2)}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[(s1 - s0) / 2, thick / 2, (z1 - z0) / 2], pos=[*wall.at((s0 + s1) / 2), wall.base + (z0 + z1) / 2],
                      quat=_turned(wall.yaw), material=looks.material(material(of)))

    if fill:
        piece("pane" if window else "leaf", lo, hi, bottom, top, fill, PANE_M if window else LEAF_M)
    if frame and top - bottom > FRAME_M:
        deep = wall.across + 2 * PROUD_M
        piece("frame_l", lo, lo + FRAME_M, bottom, top, frame, deep)
        piece("frame_r", hi - FRAME_M, hi, bottom, top, frame, deep)
        if not window:  # over it, so that a doorway is as high as it says
            piece("frame_t", lo, hi, top, top + FRAME_M, frame, deep)
        else:
            piece("frame_t", lo + FRAME_M, hi - FRAME_M, top - FRAME_M, top, frame, deep)
            piece("frame_b", lo + FRAME_M, hi - FRAME_M, bottom, bottom + FRAME_M, frame, deep)
            for k in range(1, op.panes):
                s = lo + (hi - lo) * k / op.panes
                piece(f"frame_{k}", s - FRAME_M / 2, s + FRAME_M / 2, bottom + FRAME_M, top - FRAME_M, frame, BAR_M)


def _add_walls(spec: mujoco.MjSpec, place: PlaceDefinition, looks: Looks) -> None:
    body, done = spec.worldbody, set()
    rooms, lines = {r.name: r for r in place.rooms}, {w.name: w for w in place.walls}
    for wall in walls(place):
        room, line = rooms.get(wall.owner), lines.get(wall.owner)
        of = look(room.wall_material, room.wall_color, plain=WALL) if room else look(line.material, line.color, plain=WALL)
        _add_wall(looks, body, wall, of, material("wood_trim") if room and room.baseboard else None)
        for lo, hi, op in wall.cuts:
            if id(op) not in done:  # the other room's side of the wall has the same one
                done.add(id(op))
                _add_opening(looks, body, wall, lo, hi, op)
        if line and line.posts_m:
            n = max(1, round(wall.length / line.posts_m))
            for k, s in enumerate(np.linspace(0.0, wall.length, n + 1)):
                if not any(lo < s < hi for lo, hi, _ in wall.cuts):
                    body.add_geom(name=f"place/{line.name}/post_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, quat=_turned(wall.yaw),
                                  size=[0.045, wall.thickness / 2 + 0.02, wall.height / 2 + 0.025],
                                  pos=[*wall.at(float(s)), wall.height / 2 + 0.025], material=looks.material(of))


def _add_floor(spec: mujoco.MjSpec, room: PolygonRoom, looks: Looks) -> None:
    """A room's own floor, where it has one: a slab up to its height, or a sheet on the ground."""
    raised = room.floor_z > 0.01
    if not raised and (room.floor_material is None or looks.plain):  # a sheet is for the picture (rtb/core/ground.py)
        return
    (x0, y0), (x1, y1) = np.min(room.vertices, 0), np.max(room.vertices, 0)
    top = room.floor_z if raised else 0.0022
    looks.box(spec.worldbody, f"place/{room.name}/{'raised_floor' if raised else 'room_floor'}", [(x1 - x0) / 2, (y1 - y0) / 2, top / 2 if raised else 0.001],
              [(x0 + x1) / 2, (y0 + y1) / 2, top / 2 if raised else 0.0012], look(room.floor_material, room.floor_color, plain=FLOOR), touched=raised)


def _add_ceiling(spec: mujoco.MjSpec, place: PlaceDefinition, looks: Looks) -> None:
    """Solid, and in the picture only its underside, so that a view from above sees in."""
    x, y = place.size[0] / 2, place.size[1] / 2
    geom = {"name": "place/ceiling", "pos": [x, y, max(r.height_m for r in place.rooms) + 0.03],
            "material": looks.material(Material("concrete_asphalt", (0.94, 0.94, 0.93), roughness=0.88))}
    if looks.plain:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[x, y, 0.03], **geom)
        return
    corners = [(sx * x, sy * y, z) for z in (-0.03, 0.03) for sx, sy in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    spec.add_mesh(name="ceiling", uservert=np.array(corners).ravel(), userface=[0, 1, 2, 0, 2, 3],
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="ceiling", **geom)


def _add_surface(spec: mujoco.MjSpec, surf: SurfaceSpec, looks: Looks) -> None:
    (x, y, z), (wide, deep, thick), body = surf.pos, surf.size, spec.worldbody
    looks.box(body, f"place/{surf.name}/top", [wide / 2, deep / 2, thick / 2], [x, y, z - thick / 2],
              look(surf.material, surf.color, plain=TABLE, roughness=surf.roughness, metallic=surf.metallic), px=1024)
    if surf.legs and z > thick + 0.04:
        of = looks.material(material(surf.leg_material) if surf.leg_material else Material("metal_brushed", (0.28, 0.30, 0.34), roughness=0.28, metallic=0.82))
        for dx in (0.06 - wide / 2, wide / 2 - 0.06):
            for dy in (0.06 - deep / 2, deep / 2 - 0.06):
                body.add_geom(name=f"place/{surf.name}/leg_{round(dx, 2)}_{round(dy, 2)}", type=_GEOM.mjGEOM_BOX, size=[0.025, 0.025, (z - thick) / 2],
                              pos=[x + dx, y + dy, (z - thick) / 2], material=of)


def _add_ramp(spec: mujoco.MjSpec, ramp: RampSpec, looks: Looks) -> None:
    (x0, y0), (x1, y1) = ramp.start, ramp.end
    along, up = math.dist(ramp.start, ramp.end), ramp.z1 - ramp.z0
    pitch = -math.atan2(up, max(along, 1e-4))
    looks.box(spec.worldbody, f"place/ramp/{ramp.name}", [math.hypot(along, up) / 2, ramp.width_m / 2, ramp.thickness_m / 2],
              [(x0 + x1) / 2, (y0 + y1) / 2, (ramp.z0 + ramp.z1 - ramp.thickness_m * math.cos(pitch)) / 2], look(ramp.material, ramp.color, plain=SLOPE),
              quat=_turned(math.atan2(y1 - y0, x1 - x0), pitch))


def _add_stairs(spec: mujoco.MjSpec, stairs: StairsSpec, looks: Looks) -> None:
    (x0, y0), (x1, y1) = stairs.start, stairs.end
    for k in range(stairs.steps):
        along, high = (k + 0.5) / stairs.steps, max(0.02, (k + 1) * (stairs.z1 - stairs.z0) / stairs.steps)
        looks.box(spec.worldbody, f"place/stairs/{stairs.name}/step_{k}", [0.52 * math.dist(stairs.start, stairs.end) / stairs.steps, stairs.width_m / 2, high / 2],
                  [x0 + (x1 - x0) * along, y0 + (y1 - y0) * along, stairs.z0 + high / 2], look(stairs.material, stairs.color, plain=SLOPE),
                  quat=_turned(math.atan2(y1 - y0, x1 - x0)))


def _add_ground(spec: mujoco.MjSpec, ground: HeightfieldSpec, looks: Looks) -> None:
    grid = ground.shares()
    spec.add_hfield(name=f"hf_{ground.name}", nrow=grid.shape[0], ncol=grid.shape[1], userdata=grid.ravel(),
                    size=[ground.size_xy[0] / 2, ground.size_xy[1] / 2, ground.max_z, ground.base_z])
    of = look(ground.material, ground.color, plain=GROUND)
    made_of(spec.worldbody.add_geom(name=f"place/hfield/{ground.name}", type=_GEOM.mjGEOM_HFIELD, hfieldname=f"hf_{ground.name}", pos=list(ground.pos),
                                    material=looks.material(of)), of.touch)


def _moves(p: PropSpec) -> bool:
    return p.kind in ARTICULATED_KINDS or (p.movable and not p.visual_only)


def _add_prop(spec: mujoco.MjSpec, p: PropSpec, shift: tuple[float, float, float], fixed: Looks, moving: Looks | None, folder: Path, parent=None) -> None:
    """`shift`: how far the seed moves and turns it. `moving`: the looks of what can move; None leaves that out.
    `parent`: the body it is fixed to, if not the world's own."""
    looks, name = moving if _moves(p) else fixed, f"prop/{p.name}"
    if looks is None or looks.plain and covers(p.model_dump()):
        return
    (x, y, z), yaw = p.pos, p.yaw + shift[2]
    x, y, own = x + shift[0], y + shift[1], parent is not None or _moves(p)
    if p.kind in ARTICULATED_KINDS:
        add_articulated_object(spec, p.model_copy(update={"pos": (x, y, z), "yaw": yaw}), looks)
        return

    wide, deep, high = p.size
    kind, half = {"sphere": (_GEOM.mjGEOM_SPHERE, [wide / 2, 0, 0]), "cylinder": (_GEOM.mjGEOM_CYLINDER, [wide / 2, high / 2, 0]),
                  "capsule": (_GEOM.mjGEOM_CAPSULE, [wide / 2, max(0.005, (high - wide) / 2), 0])}.get(p.kind, (_GEOM.mjGEOM_BOX, [wide / 2, deep / 2, high / 2]))
    if not p.asset and p.kind != "tube":
        z += {"sphere": half[0], "capsule": half[0] + half[1]}.get(p.kind, high / 2)
    at = {"pos": [x, y, z], "quat": _turned(yaw)}
    body = parent or spec.worldbody
    if _moves(p):
        body, at = spec.worldbody.add_body(name=name, **at), {}
        body.add_freejoint()

    if p.asset:
        sized = {"scale": p.scale, "height": p.height_m, "size": p.size if "size" in p.model_fields_set else None}
        asset = resolve_asset(p.asset, beside=folder)
        # fixed: its shapes in the physics, its looks in the picture; a trial's own has both in the physics
        add_asset(spec, body, asset, name, touched=not p.visual_only, mass=p.mass if _moves(p) else 0.0, colour=p.color,
                  each=lambda geom: made_of(geom, p.material or "wood"),
                  drawn=asset.path is not None if own else not looks.plain, shaped=own or looks.plain, **sized, **at)
        return
    through = {"contype": 0, "conaffinity": 0} if p.visual_only else {}
    of = look(p.material, p.color, roughness=p.roughness, metallic=p.metallic, emission=p.emission or None, tile_m=p.tile_m)
    if p.kind == "tube":
        for i, (a, b) in enumerate(zip(p.points, p.points[1:])):
            made_of(body.add_geom(name=f"{name}/{i}", type=_GEOM.mjGEOM_CAPSULE, fromto=[*np.add(a, p.pos), *np.add(b, p.pos)], size=[p.radius_m, 0, 0],
                                  material=looks.material(of), **through), of.touch)
        return
    if p.kind != "box" or _moves(p):
        made_of(body.add_geom(name=f"{name}/geom" if _moves(p) else name, type=kind, size=half, material=looks.material(of),
                              **({"mass": p.mass} if _moves(p) else {}), **through, **at), of.touch)
        return
    picture = None
    if p.text is not None:
        picture, of = sign(p.text, p.color, p.ink, wide / high), Material(of.touch, p.color, roughness=0.45)
    elif p.texture_file:
        picture, of = load_rgb(folder / p.texture_file, 1024), Material(of.touch, p.color, roughness=p.roughness or 0.72, metallic=p.metallic or 0.02)
    looks.box(body, name, half, at.pop("pos"), of, touched=not p.visual_only, picture=picture, round_m=p.corner_radius_m, **at)


def build(world: WorldMap, seed: int | None) -> mujoco.MjSpec:
    """The world's physics; without a seed, with each of its `choices` at every one of its stands."""
    return _compile(world, seed, pictured=False)


def picture(world: WorldMap, seed: int) -> mujoco.MjSpec:
    return _compile(world, seed, pictured=True)


def _folder(world: WorldMap) -> Path:
    return Path(world.extra.get("_source_dir") or ".")


def _shown(world: WorldMap, objects: Sequence) -> set[tuple[str, str]]:
    """What the pictures of a place and of a case's `objects` in it are made from, beside their own text: (kind, name)."""
    place = PlaceDefinition.model_validate(world.extra["place"])
    found = {("texture", of.texture) for of in (FLOOR, WALL, TABLE, SLOPE, GROUND)}
    if hdri := place.hdri or PRESETS.get(preset_of(place), {}).get("hdri"):
        found.add(("hdri", hdri))

    def collect(value, key: str = "") -> None:
        if isinstance(value, (dict, list, tuple)):
            for k, v in value.items() if isinstance(value, dict) else ((key, v) for v in value):
                collect(v, k)
        elif isinstance(value, str) and key.endswith("material") and value in MATERIALS and MATERIALS[value].texture:
            found.add(("texture", MATERIALS[value].texture))
        elif value and key in ("texture_file", "asset"):
            found.add((key, value))

    collect(world.extra["place"])
    collect([o.model_dump(include={"material", "asset"}) for o in objects])
    return found


def fetch(world: WorldMap, objects: Sequence = ()) -> None:
    """Downloads what a picture of these needs and isn't here yet."""
    fetch_missing({name for _, name in _shown(world, objects)})


def inputs(world: WorldMap, objects: Sequence = ()) -> list[str]:
    """The digests of what `_shown` names, as far as it is here."""
    files: set[Path | None] = set()
    for kind, name in _shown(world, objects):
        if kind == "texture":
            files.update(texture_maps(name).values())
        elif kind == "asset":
            files.add(resolve_asset(name, beside=_folder(world)).path)
        elif (_folder(world) / name).is_file():
            files.add(_folder(world) / name)
    return sorted(path_digest(p) for p in files - {None})


def _compile(world: WorldMap, seed: int | None, *, pictured: bool) -> mujoco.MjSpec:
    if not (raw := world.extra.get("place")):
        raise ValueError(f"world {world.name!r} has no `place` block")
    place, folder, rng = PlaceDefinition.model_validate(raw), _folder(world), rng_stream(seed or 0, "place")
    spec = mujoco.MjSpec()
    spec.modelname, spec.compiler.degree = place.name, False
    spec.option.timestep, spec.option.integrator = 0.002, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone, spec.option.noslip_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 3

    def drawn(most: float) -> float:
        return float(rng.uniform(-most, most)) if most else 0.0

    rand = place.randomize
    if place.wind is not None:
        gust = rand.wind_jitter_mps if rand else 0.0
        x, y, z = place.wind.velocity_mps
        spec.option.wind = [x + drawn(gust), y + drawn(gust), z]
        spec.option.density, spec.option.viscosity = place.wind.density, place.wind.viscosity

    looks, moving = Looks(spec, plain=not pictured), None if pictured else Looks(spec, tag="own_")
    if pictured:
        light(spec, place, folder, rng_stream(seed, "place/lights"))
    wide, deep = place.size
    of = look(place.floor_material, place.floor_color, plain=FLOOR)
    made_of(spec.worldbody.add_geom(name="floor", type=_GEOM.mjGEOM_PLANE, size=[max(wide, 20.0), max(deep, 20.0), 0.1], pos=[wide / 2, deep / 2, 0.0],
                                    material=looks.material(of)), of.touch)
    for room in place.rooms:
        _add_floor(spec, room, looks)
    _add_walls(spec, place, looks)
    if place.ceiling and place.rooms:
        _add_ceiling(spec, place, looks)
    for kind, add in (("ramps", _add_ramp), ("stairs", _add_stairs), ("heightfields", _add_ground), ("surfaces", _add_surface)):
        for one in getattr(place, kind):
            add(spec, one, looks)
    for prop in place.props:
        xy, turn = (rand.prop_xy_m, rand.prop_yaw_rad) if rand else (0.0, 0.0)
        _add_prop(spec, prop, (drawn(xy), drawn(xy), drawn(turn)), looks, moving, folder)
    if not pictured:  # the trial's own, so that one picture of the world serves every seed
        for name, choice in place.choices.items():
            for k, stand in enumerate(choice.stands if seed is None else [Stand.model_validate(stand_of(name, raw["choices"][name], seed))]):
                body = spec.worldbody.add_body(name=f"choice/{name}{k or ''}", pos=[*stand.at, 0.0], quat=_turned(stand.yaw))
                for prop in choice.props:
                    _add_prop(spec, prop if k == 0 else prop.model_copy(update={"name": f"{prop.name}_at_{k}"}), (0.0, 0.0, 0.0), moving, moving, folder, body)
    return spec
