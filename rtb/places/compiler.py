"""Unified `MjSpec` Place compiler (`rtb/places/compiler.py`, Phase 5.1).

Compiles any `PlaceDefinition` directly into a `mujoco.MjSpec` (zero Blender required!):
- Non-orthogonal polygon rooms with punched doorway openings
- Sloped ramps and multi-step staircases
- Elevation heightfields (`mjGEOM_HFIELD`)
- Multi-segment roads with curbs & lane markings
- Elevated tabletops/desks/workbenches with optional sorting trays
- Articulated objects (`drawer_cabinet`, `lidded_bin`, `hinged_door`, `push_button`, `lever_switch`)
- Imported mesh object packages (`kind: "mesh"`)
- Dynamic lights, native MuJoCo aerodynamic wind, and deterministic per-seed randomization
- Declarative `PlaceDefinition` rooms, walls, ramps, stairs, heightfields, surfaces, props, and Filament PBR lighting
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..core.case import Case
from ..core.rng import rng_stream
from ..core.world import WorldMap
from ..objects.articulated import add_articulated_object
from .pbr_materials import PlaceMaterialBank, configure_place_lighting_and_filament, is_outdoor_place
from .schema import (
    LightSpec,
    PlaceDefinition,
    PolygonRoom,
    PropSpec,
    SurfaceSpec,
    WallOpening,
)


def _quat_z(yaw: float) -> list[float]:
    return [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]


def _quat_from_euler_zyx(yaw: float, pitch: float, roll: float = 0.0) -> list[float]:
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def _add_polygon_room(spec: mujoco.MjSpec, room: PolygonRoom, bank: PlaceMaterialBank) -> None:
    """Compile arbitrary polygon room walls (splitting around openings), optional baseboards, and raised floor slab."""
    n = len(room.vertices)
    wall_mat = bank.wall_material(room.name, room.wall_color, explicit=room.wall_material)
    trim_mat = bank.preset_material("wood_trim") if room.baseboard else None
    open_by_edge: dict[int, list[WallOpening]] = {}
    for op in room.openings:
        open_by_edge.setdefault(op.edge_index % n, []).append(op)

    for i in range(n):
        p0 = room.vertices[i]
        p1 = room.vertices[(i + 1) % n]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        if L < 1e-4:
            continue
        ux, uy = dx / L, dy / L
        yaw = math.atan2(dy, dx)
        cuts: list[tuple[float, float, WallOpening]] = []
        for op in open_by_edge.get(i, []):
            mid = L * 0.5 if op.offset_m is None else op.offset_m
            lo = max(0.0, mid - op.width_m * 0.5)
            hi = min(L, mid + op.width_m * 0.5)
            cuts.append((lo, hi, op))
        cuts.sort(key=lambda item: item[0])

        spans: list[tuple[float, float]] = []
        cur = 0.0
        for lo, hi, op in cuts:
            if lo > cur + 0.02:
                spans.append((cur, lo))
            # Optional header lintel above doorway/window opening
            if op.height_m < room.height_m - 0.05 and hi > lo + 0.05:
                lintel_h = room.height_m - op.height_m
                mid_s = 0.5 * (lo + hi)
                bank.add_uv_box(
                    spec.worldbody,
                    name=f"place/{room.name}/lintel_{i}_{round(mid_s, 2)}",
                    size=[0.5 * (hi - lo), room.wall_thickness_m * 0.5, lintel_h * 0.5],
                    pos=[p0[0] + ux * mid_s, p0[1] + uy * mid_s, room.floor_z + op.height_m + lintel_h * 0.5],
                    quat=_quat_z(yaw),
                    material=wall_mat,
                )
            # Architectural window: solid sill wall below sill_m + crisp white frame/mullions + bright daylight pane
            if op.kind == "window" and hi > lo + 0.08:
                mid_s = 0.5 * (lo + hi)
                win_w = hi - lo
                sill_h = min(max(float(op.sill_m), 0.12), max(0.12, op.height_m - 0.25))
                win_h = max(0.20, op.height_m - sill_h)
                win_cz = room.floor_z + sill_h + win_h * 0.5
                bank.add_uv_box(
                    spec.worldbody,
                    name=f"place/{room.name}/sill_{i}_{round(mid_s, 2)}",
                    size=[win_w * 0.5, room.wall_thickness_m * 0.5, sill_h * 0.5],
                    pos=[p0[0] + ux * mid_s, p0[1] + uy * mid_s, room.floor_z + sill_h * 0.5],
                    quat=_quat_z(yaw),
                    material=wall_mat,
                )
                wtrim = trim_mat or bank.preset_material("wood_trim")
                glass_mat = bank.solid_pbr_material(
                    "p_window_daylight", (0.88, 0.94, 0.99, 1.0), roughness=0.08, metallic=0.05, emission=0.85
                )
                # Daylight glass plane recessed in the middle of the wall (visual + solid safety barrier)
                spec.worldbody.add_geom(
                    name=f"place/{room.name}/window_glass_{i}_{round(mid_s, 2)}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[win_w * 0.49, 0.012, win_h * 0.49],
                    pos=[p0[0] + ux * mid_s, p0[1] + uy * mid_s, win_cz],
                    quat=_quat_z(yaw),
                    material=glass_mat,
                )
                # Perimeter white casing + vertical/horizontal mullions
                ft = 0.032
                fd = room.wall_thickness_m * 0.5 + 0.014
                for tag_s, s_off, z_off, sx, sz in (
                    ("bot", mid_s, room.floor_z + sill_h + ft * 0.5, win_w * 0.5 + 0.02, ft * 0.5),
                    ("top", mid_s, room.floor_z + op.height_m - ft * 0.5, win_w * 0.5 + 0.02, ft * 0.5),
                    ("left", lo + ft * 0.5, win_cz, ft * 0.5, win_h * 0.5),
                    ("right", hi - ft * 0.5, win_cz, ft * 0.5, win_h * 0.5),
                    ("hbar", mid_s, room.floor_z + sill_h + win_h * 0.42, win_w * 0.48, 0.014),
                ):
                    spec.worldbody.add_geom(
                        name=f"place/{room.name}/win_{tag_s}_{i}_{round(mid_s, 2)}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[sx, fd, sz],
                        pos=[p0[0] + ux * s_off, p0[1] + uy * s_off, z_off],
                        quat=_quat_z(yaw),
                        material=wtrim,
                        contype=0,
                        conaffinity=0,
                    )
                for p_idx in range(1, int(op.panes)):
                    ms = lo + win_w * (p_idx / int(op.panes))
                    spec.worldbody.add_geom(
                        name=f"place/{room.name}/win_mull_{i}_{round(mid_s, 2)}_{p_idx}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[0.018, fd * 0.88, win_h * 0.48],
                        pos=[p0[0] + ux * ms, p0[1] + uy * ms, win_cz],
                        quat=_quat_z(yaw),
                        material=wtrim,
                        contype=0,
                        conaffinity=0,
                    )
            elif op.kind == "doorway" and op.trim and hi > lo + 0.15:
                dtrim = trim_mat or bank.preset_material("wood_trim")
                dt = 0.028
                dd = room.wall_thickness_m * 0.5 + 0.012
                for tag_s, s_off, z_off, sx, sz in (
                    ("jl", lo + dt * 0.5, room.floor_z + op.height_m * 0.5, dt * 0.5, op.height_m * 0.5),
                    ("jr", hi - dt * 0.5, room.floor_z + op.height_m * 0.5, dt * 0.5, op.height_m * 0.5),
                    ("jt", 0.5 * (lo + hi), room.floor_z + op.height_m - dt * 0.5, 0.5 * (hi - lo), dt * 0.5),
                ):
                    spec.worldbody.add_geom(
                        name=f"place/{room.name}/door_{tag_s}_{i}_{round(lo, 2)}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[sx, dd, sz],
                        pos=[p0[0] + ux * s_off, p0[1] + uy * s_off, z_off],
                        quat=_quat_z(yaw),
                        material=dtrim,
                        contype=0,
                        conaffinity=0,
                    )
            cur = max(cur, hi)
        if cur < L - 0.02:
            spans.append((cur, L))

        for k, (s0, s1) in enumerate(spans):
            seg_len = s1 - s0
            mid_s = 0.5 * (s0 + s1)
            bank.add_uv_box(
                spec.worldbody,
                name=f"place/{room.name}/wall_{i}_{k}",
                size=[seg_len * 0.5, room.wall_thickness_m * 0.5, room.height_m * 0.5],
                pos=[p0[0] + ux * mid_s, p0[1] + uy * mid_s, room.floor_z + room.height_m * 0.5],
                quat=_quat_z(yaw),
                material=wall_mat,
            )
            if trim_mat is not None and seg_len > 0.15:
                # Visual-only architectural baseboard skirt along the wall foot (zero collision/nav impact!)
                spec.worldbody.add_geom(
                    name=f"place/{room.name}/baseboard_{i}_{k}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[seg_len * 0.5, room.wall_thickness_m * 0.5 + 0.012, 0.055],
                    pos=[p0[0] + ux * mid_s, p0[1] + uy * mid_s, room.floor_z + 0.055],
                    quat=_quat_z(yaw),
                    material=trim_mat,
                    contype=0,
                    conaffinity=0,
                )

    if room.floor_z > 0.01:
        xs = [v[0] for v in room.vertices]
        ys = [v[1] for v in room.vertices]
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        bank.add_uv_box(
            spec.worldbody,
            name=f"place/{room.name}/raised_floor",
            size=[0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys)), room.floor_z * 0.5],
            pos=[cx, cy, room.floor_z * 0.5],
            material=bank.floor_material(room.floor_color, explicit=room.floor_material),
        )
    elif room.floor_material is not None:
        xs = [v[0] for v in room.vertices]
        ys = [v[1] for v in room.vertices]
        cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        bank.add_uv_box(
            spec.worldbody,
            name=f"place/{room.name}/room_floor",
            size=[0.5 * (max(xs) - min(xs)), 0.5 * (max(ys) - min(ys)), 0.001],
            pos=[cx, cy, 0.0012],
            material=bank.floor_material(room.floor_color, explicit=room.floor_material),
            contype=0,
            conaffinity=0,
        )


def _add_surface(spec: mujoco.MjSpec, surf: SurfaceSpec, bank: PlaceMaterialBank) -> None:
    """Add a tabletop/desk/workbench surface plus optional legs and rimmed sorting tray."""
    sx, sy, sz = [float(x) for x in surf.pos]
    wx, wy, thick = [float(x) for x in surf.size]
    bank.add_uv_box(
        spec.worldbody,
        name=f"place/{surf.name}/top",
        size=[wx * 0.5, wy * 0.5, thick * 0.5],
        pos=[sx, sy, sz - thick * 0.5],
        material=bank.surface_material(
            surf.name, surf.color, explicit=surf.material, roughness=surf.roughness, metallic=surf.metallic
        ),
    )
    if surf.legs and sz > thick + 0.04:
        leg_h = sz - thick
        leg_r = 0.025
        leg_mat = (
            bank.preset_material(surf.leg_material)
            if surf.leg_material
            else bank.solid_pbr_material("p_surf_legs", (0.28, 0.30, 0.34, 1.0), roughness=0.28, metallic=0.82)
        )
        for lx in (-wx * 0.5 + 0.06, wx * 0.5 - 0.06):
            for ly in (-wy * 0.5 + 0.06, wy * 0.5 - 0.06):
                spec.worldbody.add_geom(
                    name=f"place/{surf.name}/leg_{round(lx, 2)}_{round(ly, 2)}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[leg_r, leg_r, leg_h * 0.5],
                    pos=[sx + lx, sy + ly, leg_h * 0.5],
                    material=leg_mat,
                )
    if surf.tray_pos is not None:
        tx, ty = sx + surf.tray_pos[0], sy + surf.tray_pos[1]
        tw, td = surf.tray_size
        rim_h = 0.028
        rim_t = 0.012
        tray_rim_mat = bank.solid_pbr_material("p_tray_rim", (0.18, 0.44, 0.72, 1.0), roughness=0.32, metallic=0.25)
        tray_floor_mat = bank.solid_pbr_material("p_tray_floor", (0.82, 0.87, 0.94, 1.0), roughness=0.36, metallic=0.15)
        # Low tray floor visual + 4 rim walls so sorted items stay inside the tray
        spec.worldbody.add_geom(
            name=f"place/{surf.name}/tray_floor",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[tw * 0.5, td * 0.5, 0.002],
            pos=[tx, ty, sz + 0.002],
            material=tray_floor_mat,
            contype=0,
            conaffinity=0,
        )
        for side_name, px, py, hx, hy in (
            ("n", tx, ty + td * 0.5, tw * 0.5, rim_t * 0.5),
            ("s", tx, ty - td * 0.5, tw * 0.5, rim_t * 0.5),
            ("e", tx + tw * 0.5, ty, rim_t * 0.5, td * 0.5),
            ("w", tx - tw * 0.5, ty, rim_t * 0.5, td * 0.5),
        ):
            spec.worldbody.add_geom(
                name=f"place/{surf.name}/tray_rim_{side_name}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[hx, hy, rim_h * 0.5],
                pos=[px, py, sz + rim_h * 0.5],
                material=tray_rim_mat,
            )


def _attach_gltf_prop(
    spec: mujoco.MjSpec, p: PropSpec, resolved, *, explicit_size: bool, include_visuals: bool = True
) -> None:
    from .assets import attach_gltf_to_body

    target_sz = p.size if (p.scale is None and p.height_m is None and explicit_size) else None
    if p.movable and not p.visual_only:
        body = spec.worldbody.add_body(
            name=f"prop/{p.name}",
            pos=list(p.pos),
            quat=_quat_z(p.yaw),
        )
        body.add_freejoint()
        attach_gltf_to_body(
            spec, body, resolved, name_prefix=f"prop/{p.name}",
            pos=(0.0, 0.0, 0.0), quat=None,
            target_size=target_sz, height_m=p.height_m, scale=p.scale,
            center_origin=False, visual_only=False, mass=p.mass,
            include_visuals=include_visuals,
        )
    else:
        attach_gltf_to_body(
            spec, spec.worldbody, resolved, name_prefix=f"prop/{p.name}",
            pos=p.pos, quat=_quat_z(p.yaw),
            target_size=target_sz, height_m=p.height_m, scale=p.scale,
            center_origin=False, visual_only=bool(p.visual_only), mass=0.0,
            include_visuals=include_visuals,
        )


def _add_prop(spec: mujoco.MjSpec, prop: PropSpec, rng: np.random.Generator, rand_xy: float, rand_yaw: float,
              bank: PlaceMaterialBank, *, source_dir: Path | None = None, include_visuals: bool = True) -> None:
    dx = float(rng.uniform(-rand_xy, rand_xy)) if rand_xy > 0 else 0.0
    dy = float(rng.uniform(-rand_xy, rand_xy)) if rand_xy > 0 else 0.0
    dyaw = float(rng.uniform(-rand_yaw, rand_yaw)) if rand_yaw > 0 else 0.0
    if not include_visuals and bool(prop.visual_only) and prop.kind not in (
        "drawer_cabinet", "lidded_bin", "hinged_door", "push_button", "lever_switch"
    ):
        return
    explicit_size = ("size" in prop.model_fields_set) and (tuple(float(v) for v in prop.size) != (0.4, 0.4, 0.4))
    p = prop.model_copy(update={"pos": (prop.pos[0] + dx, prop.pos[1] + dy, prop.pos[2]), "yaw": prop.yaw + dyaw})

    if p.kind in ("drawer_cabinet", "lidded_bin", "hinged_door", "push_button", "lever_switch"):
        add_articulated_object(spec, p, bank=bank)
        return

    # Full-PBR 3D glTF / Poly Haven asset props (`asset: dining_chair_02` or `asset: ./custom.glb`)
    asset_ref = p.asset or (p.mesh_package if p.kind in ("asset", "mesh") else None)
    if (p.asset is not None or p.kind == "asset") and asset_ref:
        from .assets import resolve_asset

        resolved = resolve_asset(asset_ref, source_dir=source_dir)
        if resolved.kind == "gltf":
            _attach_gltf_prop(spec, p, resolved, explicit_size=explicit_size, include_visuals=include_visuals)
            return

    if p.kind == "mesh" and p.mesh_package:
        from .assets import resolve_asset

        try:
            resolved = resolve_asset(p.mesh_package, source_dir=source_dir)
        except FileNotFoundError:
            resolved = None
        if resolved is not None and resolved.kind == "gltf":
            _attach_gltf_prop(spec, p, resolved, explicit_size=explicit_size, include_visuals=include_visuals)
            return
        pkg = Path(p.mesh_package)
        if not pkg.is_absolute() and source_dir is not None and (source_dir / pkg).exists():
            pkg = (source_dir / pkg).resolve()
        else:
            pkg = pkg.resolve()
        model_xml = pkg / "model.xml"
        if model_xml.is_file():
            child = mujoco.MjSpec.from_file(str(model_xml))
            frame = spec.worldbody.add_frame(pos=list(p.pos), quat=_quat_z(p.yaw))
            frame.attach_body(child.worldbody.bodies[0], f"prop/{p.name}/", "")
            return

    # Smooth curved Catmull-Rom tube / cable / wire / hose / pipe (`kind: "tube"` + `points: [...]`)
    if p.kind == "tube" or (p.points is not None and len(p.points) >= 2):
        if not p.points or len(p.points) < 2:
            raise ValueError(f"prop {p.name}: kind='tube' requires at least 2 3D `points`")
        tmat = bank.prop_material(
            p.name, p.color, explicit=p.material,
            roughness=0.48 if p.roughness is None else p.roughness,
            metallic=0.06 if p.metallic is None else p.metallic,
            emission=p.emission, tile_m=p.tile_m,
        )
        bank.add_tube_mesh(
            spec.worldbody,
            name=f"prop/{p.name}",
            points=p.points,
            radius_m=float(p.radius_m),
            material=tmat,
            pos=p.pos,
            quat=_quat_z(p.yaw) if abs(p.yaw) > 1e-6 else None,
            visual_only=bool(p.visual_only),
        )
        return

    sx, sy, sz = [float(x) for x in p.size]
    px, py, pz = [float(x) for x in p.pos]
    geom_type = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    }.get(p.kind, mujoco.mjtGeom.mjGEOM_BOX)
    gsize = (
        [sx * 0.5, 0.0, 0.0]
        if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE
        else [sx * 0.5, max(0.005, (sz - sx) * 0.5), 0.0]
        if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
        else [sx * 0.5, sz * 0.5, 0.0]
        if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
        else [sx * 0.5, sy * 0.5, sz * 0.5]
    )
    # Match bottom elevation `pz` exactly for spheres (half-h = radius) & capsules (half-h = radius + half_len)
    if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        pos_z = pz + gsize[0]
    elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        pos_z = pz + gsize[0] + gsize[1]
    else:
        pos_z = pz + sz * 0.5
    tex_path: Path | None = None
    if p.texture_file:
        tp = Path(p.texture_file)
        if not tp.is_absolute() and source_dir is not None:
            tp = (source_dir / tp).resolve()
        if tp.is_file():
            tex_path = tp

    if tex_path is not None:
        pmat = bank.image_texture_material(
            f"p_tex_{p.name}",
            tex_path,
            roughness=0.72 if p.roughness is None else float(p.roughness),
            metallic=0.02 if p.metallic is None else float(p.metallic),
        )
    else:
        pmat = bank.prop_material(
            p.name,
            p.color,
            explicit=p.material,
            roughness=p.roughness,
            metallic=p.metallic,
            emission=p.emission,
            tile_m=p.tile_m,
        )
    ct_kw: dict[str, Any] = {"contype": 0, "conaffinity": 0} if p.visual_only else {}
    if p.movable and not p.visual_only:
        body = spec.worldbody.add_body(
            name=f"prop/{p.name}",
            pos=[px, py, pos_z],
            quat=_quat_z(p.yaw),
        )
        body.add_freejoint()
        body.add_geom(name=f"prop/{p.name}/geom", type=geom_type, size=gsize, mass=p.mass, material=pmat)
    elif geom_type == mujoco.mjtGeom.mjGEOM_BOX and p.corner_radius_m > 1e-4:
        bank.add_rounded_uv_pad(
            spec.worldbody,
            name=f"prop/{p.name}",
            size=gsize,
            pos=[px, py, pos_z],
            quat=_quat_z(p.yaw),
            material=pmat,
            corner_radius_m=float(p.corner_radius_m),
            fit_uv=tex_path is not None,
            **ct_kw,
        )
    elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        bank.add_uv_box(
            spec.worldbody,
            name=f"prop/{p.name}",
            size=gsize,
            pos=[px, py, pos_z],
            quat=_quat_z(p.yaw),
            material=pmat,
            fit_uv=tex_path is not None,
            **ct_kw,
        )
    else:
        spec.worldbody.add_geom(
            name=f"prop/{p.name}",
            type=geom_type,
            size=gsize,
            pos=[px, py, pos_z],
            quat=_quat_z(p.yaw),
            material=pmat,
            **ct_kw,
        )


def build(case: Case, world: WorldMap, seed: int, *, include_visuals: bool = True) -> mujoco.MjSpec:
    """Compile a `WorldMap` carrying a `place:` block directly into a ready-to-compile `mujoco.MjSpec`."""
    raw = world.extra.get("place")
    if not raw:
        raise ValueError(f"world {world.name!r} has no `place` block")
    place = PlaceDefinition.model_validate(raw)
    rng = rng_stream(seed, "place")
    rand = place.randomize

    spec = mujoco.MjSpec()
    spec.modelname = place.name
    spec.compiler.degree = False
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.noslip_iterations = 3

    # Wind (plus optional per-seed wind jitter)
    if place.wind is not None:
        wj = float(rand.wind_jitter_mps) if rand else 0.0
        vx, vy, vz = place.wind.velocity_mps
        if wj > 0:
            vx += float(rng.uniform(-wj, wj))
            vy += float(rng.uniform(-wj, wj))
        spec.option.wind = [vx, vy, vz]
        spec.option.density = float(place.wind.density)
        spec.option.viscosity = float(place.wind.viscosity)

    # Resolve relative `place.hdri` file paths against the world YAML directory before configuring lighting
    src_dir_raw = world.extra.get("_source_dir")
    src_dir = Path(src_dir_raw) if src_dir_raw else None
    if place.hdri and src_dir is not None and not Path(place.hdri).is_absolute():
        cand_h = (src_dir / place.hdri).resolve()
        if cand_h.is_file():
            place = place.model_copy(update={"hdri": str(cand_h)})

    # Physically based PBR material library + Filament SSAO/HDRI/shadow-casting lights
    outdoor = is_outdoor_place(place.name, place.wind is not None, explicit_outdoor=place.outdoor)
    bank = PlaceMaterialBank(spec, place.name, outdoor=outdoor, headless=not include_visuals)
    if include_visuals:
        configure_place_lighting_and_filament(spec, place, rng, outdoor=outdoor)

    # Dedicated 6-DOF eye camera & 720p+ offscreen buffer for zero-Blender GPU live camera streaming
    spec.worldbody.add_camera(name="rtb_eye", pos=[0.0, 0.0, 1.0], fovy=70.0)
    spec.visual.global_.offwidth = max(1280, int(spec.visual.global_.offwidth or 0))
    spec.visual.global_.offheight = max(960, int(spec.visual.global_.offheight or 0))

    # Base ground plane (with optional per-seed friction jitter)
    if place.floor:
        fj = float(rand.friction_jitter) if rand else 0.0
        mu = 1.0 * (float(rng.uniform(1.0 - fj, 1.0 + fj)) if fj > 0 else 1.0)
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[max(place.size[0], 20.0), max(place.size[1], 20.0), 0.1],
            pos=[place.size[0] * 0.5, place.size[1] * 0.5, 0.0],
            material=bank.floor_material(place.floor_color, explicit=place.floor_material),
            friction=[mu, 0.005, 0.0001],
        )

    # 1. Non-orthogonal polygon rooms
    for room in place.rooms:
        _add_polygon_room(spec, room, bank)

    # Optional visual ceiling slab for enclosed interiors (`place.ceiling = True`)
    if place.ceiling and not outdoor and place.rooms:
        ceil_h = max(float(r.height_m) for r in place.rooms)
        ceil_mat = bank.solid_pbr_material("p_ceiling", (0.94, 0.94, 0.93, 1.0), roughness=0.88, metallic=0.0)
        spec.worldbody.add_geom(
            name="place/ceiling",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[place.size[0] * 0.5, place.size[1] * 0.5, 0.03],
            pos=[place.size[0] * 0.5, place.size[1] * 0.5, ceil_h + 0.03],
            material=ceil_mat,
            contype=0,
            conaffinity=0,
        )

    # 2. Inclined ramps
    for ramp in place.ramps:
        dx = ramp.end[0] - ramp.start[0]
        dy = ramp.end[1] - ramp.start[1]
        dz = ramp.z1 - ramp.z0
        horiz = math.hypot(dx, dy)
        length = math.hypot(horiz, dz)
        yaw = math.atan2(dy, dx)
        pitch = -math.atan2(dz, max(horiz, 1e-4))
        mx = 0.5 * (ramp.start[0] + ramp.end[0])
        my = 0.5 * (ramp.start[1] + ramp.end[1])
        mz = 0.5 * (ramp.z0 + ramp.z1) - ramp.thickness_m * 0.5 * math.cos(pitch)
        bank.add_uv_box(
            spec.worldbody,
            name=f"place/ramp/{ramp.name}",
            size=[length * 0.5, ramp.width_m * 0.5, ramp.thickness_m * 0.5],
            pos=[mx, my, mz],
            quat=_quat_from_euler_zyx(yaw, pitch),
            material=bank.ramp_or_stair_material(ramp.name, ramp.color, explicit=ramp.material),
        )

    # 3. Multi-step stairs
    for st in place.stairs:
        dx = st.end[0] - st.start[0]
        dy = st.end[1] - st.start[1]
        horiz = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        tread = horiz / st.steps
        rise = (st.z1 - st.z0) / st.steps
        st_mat = bank.ramp_or_stair_material(st.name, st.color, explicit=st.material)
        for k in range(st.steps):
            frac = (k + 0.5) / st.steps
            sx = st.start[0] + dx * frac
            sy = st.start[1] + dy * frac
            top_z = st.z0 + (k + 1) * rise
            h = max(0.02, top_z - st.z0)
            bank.add_uv_box(
                spec.worldbody,
                name=f"place/stairs/{st.name}/step_{k}",
                size=[tread * 0.52, st.width_m * 0.5, h * 0.5],
                pos=[sx, sy, st.z0 + h * 0.5],
                quat=_quat_z(yaw),
                material=st_mat,
            )

    # 4. Elevation heightfields (`mjGEOM_HFIELD`)
    for hf in place.heightfields:
        grid = np.asarray(hf.heights, dtype=float)
        rows, cols = grid.shape
        gmin, gmax = float(grid.min()), float(grid.max())
        # Preserve grids already authored in canonical [0, 1] scale instead of stretching gentle hills to full max_z
        if gmin >= 0.0 and gmax <= 1.0:
            norm = grid
        else:
            norm = (grid - gmin) / max(gmax - gmin, 1e-6) if gmax > gmin else np.zeros_like(grid)
        hfield = spec.add_hfield()
        hfield.name = f"hf_{hf.name}"
        hfield.nrow = int(rows)
        hfield.ncol = int(cols)
        hfield.size = [hf.size_xy[0] * 0.5, hf.size_xy[1] * 0.5, hf.max_z, hf.base_z]
        hfield.userdata = [float(v) for v in norm.ravel()]
        spec.worldbody.add_geom(
            name=f"place/hfield/{hf.name}",
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=hfield.name,
            pos=list(hf.pos),
            material=bank.heightfield_material(hf.name, hf.color, explicit=hf.material),
        )

    # 5. Roads (asphalt ribbon + optional curbs + lane centerline markings)
    for road in place.roads:
        road_mat = bank.road_material(road.name, road.surface_color, explicit=road.material)
        lane_mat = bank.solid_pbr_material(f"p_lane_{road.name}", (0.95, 0.85, 0.22, 1.0), roughness=0.65)
        curb_mat = bank.ramp_or_stair_material(f"curb_{road.name}", road.curb_color)
        for i in range(len(road.points) - 1):
            p0, p1 = road.points[i], road.points[i + 1]
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            L = math.hypot(dx, dy)
            if L < 1e-4:
                continue
            yaw = math.atan2(dy, dx)
            mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
            spec.worldbody.add_geom(
                name=f"place/road/{road.name}/seg_{i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[L * 0.5 + road.width_m * 0.25, road.width_m * 0.5, 0.004],
                pos=[mx, my, 0.004],
                quat=_quat_z(yaw),
                material=road_mat,
                contype=0,
                conaffinity=0,
            )
            if road.lane_markings:
                spec.worldbody.add_geom(
                    name=f"place/road/{road.name}/lane_{i}",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[L * 0.48, 0.06, 0.005],
                    pos=[mx, my, 0.005],
                    quat=_quat_z(yaw),
                    material=lane_mat,
                    contype=0,
                    conaffinity=0,
                )
            if road.curb_height_m > 0.01:
                nx_v, ny_v = -dy / L, dx / L
                off = road.width_m * 0.5 + 0.12
                for side_s, sgn in (("l", 1.0), ("r", -1.0)):
                    spec.worldbody.add_geom(
                        name=f"place/road/{road.name}/curb_{i}_{side_s}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[L * 0.5, 0.10, road.curb_height_m * 0.5],
                        pos=[mx + nx_v * off * sgn, my + ny_v * off * sgn, road.curb_height_m * 0.5],
                        quat=_quat_z(yaw),
                        material=curb_mat,
                    )

    # 6. Surfaces (tables/desks/workbenches)
    for surf in place.surfaces:
        _add_surface(spec, surf, bank)

    # 7. Props & articulated objects
    r_xy = float(rand.prop_xy_m) if rand else 0.0
    r_yaw = float(rand.prop_yaw_rad) if rand else 0.0
    src_dir_raw = world.extra.get("_source_dir")
    src_dir = Path(src_dir_raw) if src_dir_raw else None
    for prop in place.props:
        _add_prop(spec, prop, rng, r_xy, r_yaw, bank, source_dir=src_dir, include_visuals=include_visuals)

    return spec


def overview(world: WorldMap) -> dict[str, Any]:
    """Compute top-down overview camera parameters matching `layout_world.overview()`."""
    raw = world.extra.get("place") or {}
    sx, sy = raw.get("size") or (12.0, 10.0)
    span = max(float(sx), float(sy), 4.0)
    return {
        "pos": (float(sx) * 0.5, float(sy) * 0.5, span * 1.15),
        "xyaxes": (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        "fovy": 55.0,
    }
