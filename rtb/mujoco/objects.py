"""A case's loose objects as MuJoCo free bodies, the same in every world builder.

Each object is one body `object/<name>` with a free joint and one or more geoms of its shape, colour, mass and
friction, placed by `object_starts` (rtb/core/placement.py) for the seed. A given friction has priority 1, so it is the
contact's even where it is lower than the surface's (MuJoCo otherwise takes the larger of the two). Round objects get
rolling friction (condim 6), so a ball dropped in a bowl settles instead of rolling for ever. A cup is a solid
cylinder with a dark disc on its top (and a subtle ceramic rim ring), drawn but not felt, so from above it reads as an
open cup rather than a red ball.

Built-in shapes include primitives (`box`, `sphere`, `cylinder`, `cup`, `knife`), multi-material procedural tableware
(`fork`, `spoon`, `dinner_knife`, `plate`, `bowl`), and arbitrary custom 3D meshes (`mesh` + `mesh_package` pointing to
an `rtb objects import` package or `.obj`/`.stl`/`.glb` file).

Every loose object automatically receives a physically calibrated PBR material (`roughness`, `metallic`) matched to
its semantic type with zero physics impact.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from ..core.case import KNIFE_BLADE, KNIFE_BOLSTER, KNIFE_STAND, Case, ObjectSpec
from ..core.materials import material_pbr
from ..core.placement import object_starts, object_velocities, objects_present
from ..core.world import WorldMap

ROLLING = (0.01, 0.002)  # torsional and rolling friction for spheres and cylinders
KNIFE_SHARES = (0.5, 0.05, 0.45)  # a knife's mass in its handle, bolster and blade
CUTLERY_SHARES = (0.55, 0.45)  # a cutlery item's mass in its round handle and flat head
BLADE_BITS, STAND_BITS = (2, 1), (4, 1)  # (contype, conaffinity): blade and stand pass through each other alone
STAND_RGBA = (0.42, 0.27, 0.15, 1.0)  # a wooden block
STEEL_RGBA = (0.86, 0.88, 0.91, 1.0)  # polished stainless steel (sRGB; Filament linearizes -> gleaming metal!)
SPOON_STEEL_RGBA = (0.90, 0.92, 0.94, 1.0)  # mirror-polished concave stainless spoon steel
STEEL_EDGE_RGBA = (0.78, 0.80, 0.84, 1.0)  # satin bevel/spine steel contrast
BOLSTER_RGBA = (0.88, 0.90, 0.93, 1.0)  # mirror chrome/stainless ferrule & bolster
RIVET_RGBA = (0.92, 0.94, 0.96, 1.0)  # bright polished stainless handle rivet pins


def _object_pbr_params(name: str, shape: str, material: str | None = None) -> tuple[float, float]:
    """Return physically calibrated `(roughness, metallic)` for a loose task object."""
    if material:
        return material_pbr(material)
    if shape == "cutlery":
        return material_pbr("steel_smooth")
    low = name.lower()
    if shape in ("cup", "plate", "bowl") or any(
        k in low for k in ("cup", "mug", "plate", "bowl", "ceramic", "dish", "bottle", "vial")
    ):
        return (0.14, 0.05)
    if shape in ("fork", "spoon", "dinner_knife") or any(
        k in low for k in ("tin", "can", "metal", "wrench", "bolt", "steel", "silver", "aluminum", "fork", "spoon")
    ):
        return (0.24, 0.78)
    if any(k in low for k in ("carton", "parcel", "packet", "cardboard", "paper", "mail", "envelope")):
        return (0.82, 0.0)
    if any(k in low for k in ("wood", "block")):
        return (0.44, 0.04)
    if any(k in low for k in ("toy", "part", "module", "crate", "tote", "ball", "apple", "peel")):
        return (0.34, 0.08)
    return (0.42, 0.06)


def _add_obj_material(
    spec: mujoco.MjSpec,
    mat_name: str,
    rgba: list[float],
    *,
    roughness: float,
    metallic: float,
    emission: float = 0.0,
) -> str:
    mat = spec.add_material(name=mat_name)
    mat.rgba = [float(c) for c in rgba[:4]]
    mat.roughness = float(roughness)
    mat.metallic = float(metallic)
    if emission > 0.0:
        mat.emission = float(emission)
    return mat.name


def _apply_friction(g, o: ObjectSpec, *, rolling: bool = False) -> None:
    if o.friction is not None:
        # priority 2: beats both default floors (priority 0) AND high-priority gripper jaws (priority 1, e.g.
        # SO-101 / Stretch 3) so an explicit low `friction` on a graspable object is never clobbered by max().
        g.priority = 2
        g.friction = [o.friction, g.friction[1], g.friction[2]]
    if rolling:
        g.condim = 6
        g.friction = [g.friction[0], *ROLLING]


def add_objects(spec: mujoco.MjSpec, case: Case, world: WorldMap, seed: int) -> None:
    starts = object_starts(case, world, seed)
    for o in objects_present(case, seed):
        x, y, z, yaw = starts[o.name]
        sx, sy, sz = o.extent()
        b = spec.worldbody.add_body(name=f"object/{o.name}", pos=[x, y, z],
                                    quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        b.add_freejoint()
        if o.shape == "knife":
            _knife(spec, b, o, (x, y, yaw))
            continue
        if o.shape == "cutlery":
            _cutlery(spec, b, o)
            continue
        if o.shape == "fork":
            _fork(spec, b, o, (sx, sy, sz))
            continue
        if o.shape == "spoon":
            _spoon(spec, b, o, (sx, sy, sz))
            continue
        if o.shape == "dinner_knife":
            _dinner_knife(spec, b, o, (sx, sy, sz))
            continue
        if o.shape == "plate":
            _plate(spec, b, o, (sx, sz))
            continue
        if o.shape == "bowl":
            _bowl(spec, b, o, (sx, sz))
            continue
        if o.shape == "christmas_tree":
            _christmas_tree(spec, b, o, (sx, sz))
            continue
        if o.shape == "agv_shuttle":
            _agv_shuttle(spec, b, o, (sx, sy, sz))
            continue
        if o.shape == "mesh":
            _mesh_object(spec, b, o, (sx, sy, sz))
            continue
        if o.shape == "asset":
            _asset_object(spec, b, o, (sx, sy, sz))
            continue
        if o.shape == "cup":
            _cup(spec, b, o, (sx, sz))
            continue
        if o.shape == "sphere":
            kind, size = mujoco.mjtGeom.mjGEOM_SPHERE, [sx / 2, 0.0, 0.0]
        elif o.shape == "cylinder":
            kind, size = mujoco.mjtGeom.mjGEOM_CYLINDER, [sx / 2, sz / 2, 0.0]
        else:
            kind, size = mujoco.mjtGeom.mjGEOM_BOX, [sx / 2, sy / 2, sz / 2]
        rough, metal = _object_pbr_params(o.name, o.shape, o.material)
        mname = _add_obj_material(spec, f"objmat/{o.name}", [*o.colour, 1.0], roughness=rough, metallic=metal)
        g = b.add_geom(name=f"object/{o.name}/geom", type=kind, size=size, mass=o.mass, material=mname)
        _apply_friction(g, o, rolling=(o.shape != "box"))
        if any(k in o.name.lower() for k in ("cup", "mug")) and o.shape == "cylinder":
            in_mat = _add_obj_material(
                spec, f"objmat/{o.name}/inside", [*(0.24 * c for c in o.colour), 1.0], roughness=0.22, metallic=0.02
            )
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.8 * sx / 2, 0.001, 0.0], pos=[0.0, 0.0, sz / 2 + 0.0005],
                       material=in_mat, contype=0, conaffinity=0, mass=0.0, group=1)


def _cutlery_materials(spec: mujoco.MjSpec, o: ObjectSpec) -> tuple[str, str, str, str, str]:
    """Create calibrated PBR handle, bolster, polished-steel, mirror-steel, and rivet materials for flatware."""
    m_handle = _add_obj_material(spec, f"objmat/{o.name}/handle", [*o.colour, 1.0], roughness=0.28, metallic=0.04)
    m_bolster = _add_obj_material(spec, f"objmat/{o.name}/bolster", list(BOLSTER_RGBA), roughness=0.11, metallic=0.96)
    m_steel = _add_obj_material(spec, f"objmat/{o.name}/steel", list(STEEL_RGBA), roughness=0.14, metallic=0.95)
    m_mirror = _add_obj_material(spec, f"objmat/{o.name}/mirror", list(SPOON_STEEL_RGBA), roughness=0.09, metallic=0.97)
    m_rivet = _add_obj_material(spec, f"objmat/{o.name}/rivet", list(RIVET_RGBA), roughness=0.12, metallic=0.95)
    return m_handle, m_bolster, m_steel, m_mirror, m_rivet


def _add_cutlery_handle_visuals(
    spec: mujoco.MjSpec,
    b,
    o: ObjectSpec,
    L: float,
    W: float,
    H: float,
    m_handle: str,
    m_bolster: str,
    m_rivet: str,
    *,
    handle_frac: float = 0.45,
) -> float:
    """Attach smooth-shaded sculpted Laguiole-style handle meshes; returns front bolster x."""
    from .procedural_meshes import add_procedural_mesh, build_cutlery_handle_meshes

    meshes, x_front = build_cutlery_handle_meshes(L, W, H, handle_frac=handle_frac)
    for tag, mat in (("scales", m_handle), ("bolster", m_bolster), ("rivets", m_rivet)):
        V, N, F = meshes[tag]
        add_procedural_mesh(spec, b, name=f"object/{o.name}/vis_{tag}", V=V, N=N, F=F, material=mat)
    return x_front


def _fork(spec: mujoco.MjSpec, b, o: ObjectSpec, ext: tuple[float, float, float]) -> None:
    """Flat dinner fork aligned along local +x (sculpted Laguiole handle at -x, curved 4-tine steel head at +x)."""
    from .procedural_meshes import add_procedural_mesh, build_fork_head_mesh

    L, W, H = ext
    m_handle, m_bolster, m_steel, _, m_rivet = _cutlery_materials(spec, o)
    # Step-free flat-bottomed collision: continuous uniform handle+neck bar + wide flat tine pad (zero step-hook creep!)
    col_kw = {"group": 3, "rgba": [0.0, 0.0, 0.0, 0.0]}
    hz_h = H * 0.48
    hz_t = max(0.0020, H * 0.22)
    g_h = b.add_geom(name=f"object/{o.name}/col_handle", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[L * 0.34, min(W * 0.42, 0.0095), hz_h], pos=[-L * 0.16, 0.0, -H * 0.5 + hz_h],
                     mass=o.mass * 0.68, **col_kw)
    g_t = b.add_geom(name=f"object/{o.name}/col_head", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[L * 0.16, W * 0.48, hz_t], pos=[L * 0.34, 0.0, -H * 0.5 + hz_t],
                     mass=o.mass * 0.32, **col_kw)
    for g in (g_h, g_t):
        _apply_friction(g, o, rolling=False)

    x_neck0 = _add_cutlery_handle_visuals(spec, b, o, L, W, H, m_handle, m_bolster, m_rivet, handle_frac=0.45)
    V, N, F = build_fork_head_mesh(x_neck0 - 0.002, L, W, H)
    add_procedural_mesh(spec, b, name=f"object/{o.name}/vis_head", V=V, N=N, F=F, material=m_steel)


def _dinner_knife(spec: mujoco.MjSpec, b, o: ObjectSpec, ext: tuple[float, float, float]) -> None:
    """Flat table/steak knife aligned along local +x (sculpted riveted handle at -x, beveled stainless blade at +x)."""
    from .procedural_meshes import add_procedural_mesh, build_dinner_knife_blade_mesh

    L, W, H = ext
    m_handle, m_bolster, m_steel, _, m_rivet = _cutlery_materials(spec, o)
    # Step-free uniform-height flat collision bar along full knife length so stacked cutlery rests level with zero wedge creep!
    col_kw = {"group": 3, "rgba": [0.0, 0.0, 0.0, 0.0]}
    hz_h = H * 0.48
    g_h = b.add_geom(name=f"object/{o.name}/col_handle", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[L * 0.25, min(W * 0.45, 0.0095), hz_h], pos=[-L * 0.25, 0.0, -H * 0.5 + hz_h],
                     mass=o.mass * 0.58, **col_kw)
    g_b = b.add_geom(name=f"object/{o.name}/col_blade", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[L * 0.24, W * 0.42, hz_h], pos=[L * 0.24, 0.0, -H * 0.5 + hz_h],
                     mass=o.mass * 0.42, **col_kw)
    for g in (g_h, g_b):
        _apply_friction(g, o, rolling=False)

    x_blade0 = _add_cutlery_handle_visuals(spec, b, o, L, W, H, m_handle, m_bolster, m_rivet, handle_frac=0.45)
    V, N, F = build_dinner_knife_blade_mesh(x_blade0 - 0.002, L, W, H)
    add_procedural_mesh(spec, b, name=f"object/{o.name}/vis_blade", V=V, N=N, F=F, material=m_steel)


def _spoon(spec: mujoco.MjSpec, b, o: ObjectSpec, ext: tuple[float, float, float]) -> None:
    """Flat dinner tablespoon aligned along local +x (sculpted handle at -x, concave mirror-stainless bowl at +x)."""
    from .procedural_meshes import add_procedural_mesh, build_spoon_head_mesh

    L, W, H = ext
    m_handle, m_bolster, _, m_mirror, m_rivet = _cutlery_materials(spec, o)
    # Step-free flat-bottomed collision: continuous uniform handle+neck bar + wide flat bowl pad (zero wedge creep!)
    col_kw = {"group": 3, "rgba": [0.0, 0.0, 0.0, 0.0]}
    hz_h = H * 0.48
    hz_b = max(0.0025, H * 0.24)
    g_h = b.add_geom(name=f"object/{o.name}/col_handle", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[L * 0.34, min(W * 0.36, 0.0095), hz_h], pos=[-L * 0.16, 0.0, -H * 0.5 + hz_h],
                     mass=o.mass * 0.64, **col_kw)
    g_b = b.add_geom(name=f"object/{o.name}/col_bowl", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[L * 0.16, W * 0.45, hz_b], pos=[L * 0.34, 0.0, -H * 0.5 + hz_b],
                     mass=o.mass * 0.36, **col_kw)
    for g in (g_h, g_b):
        _apply_friction(g, o, rolling=False)

    x_neck0 = _add_cutlery_handle_visuals(spec, b, o, L, W, H, m_handle, m_bolster, m_rivet, handle_frac=0.44)
    V, N, F = build_spoon_head_mesh(x_neck0 - 0.002, L, W, H)
    add_procedural_mesh(spec, b, name=f"object/{o.name}/vis_bowl", V=V, N=N, F=F, material=m_mirror)


def _plate(spec: mujoco.MjSpec, b, o: ObjectSpec, ext_dh: tuple[float, float]) -> None:
    """Smooth lathe-revolved glossy porcelain dinner plate (`size: [diameter, height]`)."""
    from .procedural_meshes import add_procedural_mesh, build_plate_mesh

    diam, h = ext_dh
    r = diam / 2
    m_main = _add_obj_material(spec, f"objmat/{o.name}", [*o.colour, 1.0], roughness=0.11, metallic=0.04)
    g = b.add_geom(name=f"object/{o.name}/col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h / 2, 0.0],
                   mass=o.mass, rgba=[0.0, 0.0, 0.0, 0.0], group=3)
    _apply_friction(g, o, rolling=True)
    V, N, F = build_plate_mesh(diam, h)
    add_procedural_mesh(spec, b, name=f"object/{o.name}/vis", V=V, N=N, F=F, material=m_main)


def _bowl(spec: mujoco.MjSpec, b, o: ObjectSpec, ext_dh: tuple[float, float]) -> None:
    """Smooth lathe-revolved glossy hollow ceramic bowl (`size: [diameter, height]`)."""
    from .procedural_meshes import add_procedural_mesh, build_bowl_mesh

    diam, h = ext_dh
    r = diam / 2
    m_main = _add_obj_material(spec, f"objmat/{o.name}", [*o.colour, 1.0], roughness=0.12, metallic=0.04)
    g = b.add_geom(name=f"object/{o.name}/col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h / 2, 0.0],
                   mass=o.mass, rgba=[0.0, 0.0, 0.0, 0.0], group=3)
    _apply_friction(g, o, rolling=True)
    V, N, F = build_bowl_mesh(diam, h)
    add_procedural_mesh(spec, b, name=f"object/{o.name}/vis", V=V, N=N, F=F, material=m_main)


def _christmas_tree(spec: mujoco.MjSpec, b, o: ObjectSpec, ext_dh: tuple[float, float]) -> None:
    """Sculpted multi-material decorated Christmas tree (`size: [base_diameter, height]`).

    Low-CG collision cylinder keeps the tree rock-solid against mobile robot bumps and 2D LiDAR scans,
    while layered drooping spruce boughs, emissive fairy lights, metallic baubles, gold starburst topper,
    and pleated skirt render photorealistically under Filament PBR.
    """
    from .procedural_meshes import add_procedural_mesh, build_christmas_tree_meshes

    diam, h = ext_dh
    r = diam * 0.5
    is_tall = h >= 1.75
    col_mass = max(float(o.mass), 18.0)
    base_half_h = min(0.20, h * 0.14)
    # Heavy low base cylinder for physical stability + upper trunk cylinder for 2D/3D collision & LiDAR hits
    g_base = b.add_geom(
        name=f"object/{o.name}/col_base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[max(0.14, r * 0.68), base_half_h, 0.0],
        pos=[0.0, 0.0, -h * 0.5 + base_half_h],
        mass=col_mass * 0.92,
        rgba=[0.0, 0.0, 0.0, 0.0],
        group=3,
    )
    b.add_geom(
        name=f"object/{o.name}/col_body",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[max(0.08, r * 0.34), max(0.10, h * 0.42), 0.0],
        pos=[0.0, 0.0, 0.0],
        mass=col_mass * 0.08,
        rgba=[0.0, 0.0, 0.0, 0.0],
        group=3,
    )
    _apply_friction(g_base, o, rolling=False)

    # Rich evergreen foliage tinted by o.colour if explicitly green, else deep spruce green
    fol_rgba = [*o.colour, 1.0] if (o.colour[1] > o.colour[0] and o.colour[1] > o.colour[2]) else [0.06, 0.21, 0.08, 1.0]
    skirt_rgba = [0.74, 0.65, 0.52, 1.0] if is_tall else [0.64, 0.09, 0.09, 1.0]
    mats = {
        "foliage": _add_obj_material(spec, f"objmat/{o.name}/foliage", fol_rgba, roughness=0.80, metallic=0.02),
        "trunk": _add_obj_material(spec, f"objmat/{o.name}/trunk", [0.22, 0.14, 0.08, 1.0], roughness=0.88, metallic=0.0),
        "skirt": _add_obj_material(spec, f"objmat/{o.name}/skirt", skirt_rgba, roughness=0.86, metallic=0.0),
        "lights": _add_obj_material(spec, f"objmat/{o.name}/lights", [1.0, 0.88, 0.42, 1.0], roughness=0.08, metallic=0.0, emission=6.5),
        "ornaments_red": _add_obj_material(spec, f"objmat/{o.name}/orn_red", [0.68, 0.06, 0.09, 1.0], roughness=0.12, metallic=0.86),
        "ornaments_gold": _add_obj_material(spec, f"objmat/{o.name}/orn_gold", [0.92, 0.74, 0.26, 1.0], roughness=0.14, metallic=0.94),
    }
    seed_val = sum(ord(ch) for ch in o.name) % 997
    meshes = build_christmas_tree_meshes(diam, h, seed=seed_val)
    for part, mat_name in mats.items():
        V, N, F = meshes[part]
        add_procedural_mesh(spec, b, name=f"object/{o.name}/vis_{part}", V=V, N=N, F=F, material=mat_name)


def _agv_shuttle(spec: mujoco.MjSpec, b, o: ObjectSpec, ext: tuple[float, float, float]) -> None:
    """Compact autonomous tabletop micro-AGV flatbed carrier aligned along local +x.

    Uses a low-friction recessed lower wheel-skid pad for smooth rolling across workcells and a full-width
    upper graspable body + flat rubberized cargo top deck at `+H/2` (so loose parcels sit cleanly on top
    via `on_top_of` and parallel grippers get firm side grip).
    """
    L, W, H = ext
    skid_h = min(0.006, H * 0.22)
    body_h = max(0.008, H - skid_h)
    rough, metal = _object_pbr_params(o.name, "box", o.material)
    m_shell = _add_obj_material(spec, f"objmat/{o.name}/shell", [*o.colour, 1.0], roughness=rough, metallic=max(0.18, metal))
    m_deck = _add_obj_material(spec, f"objmat/{o.name}/deck", [0.16, 0.18, 0.21, 1.0], roughness=0.80, metallic=0.05)
    m_wheel = _add_obj_material(spec, f"objmat/{o.name}/wheel", [0.10, 0.10, 0.12, 1.0], roughness=0.85, metallic=0.04)
    m_hub = _add_obj_material(spec, f"objmat/{o.name}/hub", [0.80, 0.83, 0.88, 1.0], roughness=0.18, metallic=0.90)
    m_head = _add_obj_material(spec, f"objmat/{o.name}/headlight", [0.96, 0.98, 1.0, 1.0], roughness=0.10, metallic=0.0, emission=1.4)
    m_beacon = _add_obj_material(spec, f"objmat/{o.name}/beacon", [1.0, 0.68, 0.10, 1.0], roughness=0.14, metallic=0.0, emission=1.2)

    # Low-friction lower rolling skid (inset slightly in Y so jaws pinch the upper grip chassis)
    g_skid = b.add_geom(
        name=f"object/{o.name}/skid",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[L * 0.44, max(0.008, W * 0.40), skid_h * 0.5],
        pos=[0.0, 0.0, -H * 0.5 + skid_h * 0.5],
        mass=o.mass * 0.45,
        material=m_wheel,
        condim=3,
        friction=[0.035, 0.001, 0.0002],
        priority=2,
    )
    _ = g_skid
    # Upper graspable chassis & flat cargo deck (top surface exactly at +H/2)
    g_body = b.add_geom(
        name=f"object/{o.name}/body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[L * 0.50, W * 0.50, body_h * 0.5],
        pos=[0.0, 0.0, -H * 0.5 + skid_h + body_h * 0.5],
        mass=o.mass * 0.55,
        material=m_shell,
        condim=6,
    )
    _apply_friction(g_body, o, rolling=False)
    # Visual non-slip cargo deck mat on top + 4 wheels + headlights & amber beacon
    b.add_geom(
        name=f"object/{o.name}/deck_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[L * 0.40, W * 0.42, 0.0005],
        pos=[0.0, 0.0, H * 0.5 + 0.0003],
        material=m_deck,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    wr = min(0.0085, H * 0.30)
    wt = 0.004
    q_y = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]  # cylinder axis along local Y
    for wx in (-L * 0.30, L * 0.30):
        for wy in (-W * 0.47, W * 0.47):
            b.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[wr, wt, 0.0],
                pos=[wx, wy, -H * 0.5 + wr],
                quat=q_y,
                material=m_wheel,
                contype=0,
                conaffinity=0,
                mass=0.0,
            )
            b.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[wr * 0.48, wt + 0.0006, 0.0],
                pos=[wx, wy, -H * 0.5 + wr],
                quat=q_y,
                material=m_hub,
                contype=0,
                conaffinity=0,
                mass=0.0,
            )
    b.add_geom(
        name=f"object/{o.name}/headlight_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.0012, W * 0.34, body_h * 0.18],
        pos=[L * 0.50 + 0.0006, 0.0, -H * 0.5 + skid_h + body_h * 0.55],
        material=m_head,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    b.add_geom(
        name=f"object/{o.name}/beacon_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.004, W * 0.32, 0.002],
        pos=[-L * 0.44, 0.0, H * 0.5 + 0.001],
        material=m_beacon,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )


def _cup(spec: mujoco.MjSpec, b, o: ObjectSpec, ext_dh: tuple[float, float]) -> None:
    """Smooth lathe-revolved glossy hollow ceramic cup/mug (`size: [diameter, height]`)."""
    from .procedural_meshes import add_procedural_mesh, build_cup_mesh

    diam, h = ext_dh
    r = diam / 2
    rough, metal = _object_pbr_params(o.name, "cup", o.material)
    m_main = _add_obj_material(spec, f"objmat/{o.name}", [*o.colour, 1.0], roughness=rough, metallic=metal)
    g = b.add_geom(name=f"object/{o.name}/geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, h / 2, 0.0],
                   mass=o.mass, rgba=[0.0, 0.0, 0.0, 0.0], group=3)
    _apply_friction(g, o, rolling=True)
    V, N, F = build_cup_mesh(diam, h)
    add_procedural_mesh(spec, b, name=f"object/{o.name}/vis", V=V, N=N, F=F, material=m_main)


def _asset_object(spec: mujoco.MjSpec, b, o: ObjectSpec, ext: tuple[float, float, float]) -> None:
    """Attach a full-PBR multi-material Poly Haven model ID or `.glb`/`.gltf` file as a dynamic loose task object."""
    from ..places.assets import attach_gltf_to_body, resolve_asset

    resolved = resolve_asset(o.asset or "")
    if resolved.kind != "gltf":
        raise ValueError(f"object {o.name}: asset {o.asset!r} resolved to {resolved.kind!r}, expected .glb/.gltf or Poly Haven model")
    attach_gltf_to_body(
        spec,
        b,
        resolved,
        name_prefix=f"object/{o.name}",
        pos=(0.0, 0.0, 0.0),
        target_size=ext,
        center_origin=True,
        visual_only=False,
        mass=o.mass,
        friction_cb=lambda g: _apply_friction(g, o, rolling=True),
    )


def _mesh_object(spec: mujoco.MjSpec, b, o: ObjectSpec, ext: tuple[float, float, float]) -> None:
    """Load a local imported object package (`object.yaml` + `mesh.glb`/`mesh.obj`) or raw `.obj`/`.stl`/`.glb`/`.gltf`."""
    from ..objects.importer import _load_glb, _load_obj, _load_stl
    from ..places.assets import attach_gltf_to_body, resolve_asset

    try:
        resolved = resolve_asset(o.mesh_package or "")
    except FileNotFoundError:
        resolved = None
    if resolved is not None and resolved.kind == "gltf":
        attach_gltf_to_body(
            spec,
            b,
            resolved,
            name_prefix=f"object/{o.name}",
            pos=(0.0, 0.0, 0.0),
            target_size=ext,
            center_origin=True,
            visual_only=False,
            mass=o.mass,
            friction_cb=lambda g: _apply_friction(g, o, rolling=True),
        )
        return

    src = Path(o.mesh_package or "").resolve()
    mesh_file = (src / "mesh.obj") if src.is_dir() else src
    if not mesh_file.is_file():
        raise FileNotFoundError(f"object {o.name}: mesh file not found at {mesh_file}")

    pbr_meta: dict = {}
    suffix = mesh_file.suffix.lower()
    if suffix == ".obj":
        verts, faces = _load_obj(mesh_file)
    elif suffix == ".stl":
        verts, faces = _load_stl(mesh_file)
    elif suffix == ".glb":
        verts, faces, pbr_meta = _load_glb(mesh_file)
    else:
        raise ValueError(f"object {o.name}: unsupported mesh format {suffix!r} (expected .obj, .stl, .glb, or .gltf)")

    # Center vertices at local body origin `(0, 0, 0)` and scale to requested `ext`
    v_min = verts.min(axis=0)
    v_max = verts.max(axis=0)
    v_span = np.maximum(v_max - v_min, 1e-6)
    v_center = 0.5 * (v_min + v_max)
    verts_centered = verts - v_center
    scale = np.asarray(ext, dtype=float) / v_span
    verts_scaled = verts_centered * scale

    mname = f"objmesh/{o.name}"
    mesh = spec.add_mesh(name=mname)
    mesh.uservert = verts_scaled.astype(np.float32).ravel().tolist()
    mesh.userface = faces.astype(np.int32).ravel().tolist()

    rough_def, metal_def = _object_pbr_params(o.name, o.shape)
    rgba = list(pbr_meta.get("rgba") or pbr_meta.get("color") or [*o.colour, 1.0])
    if len(rgba) == 3:
        rgba.append(1.0)
    rough = float(pbr_meta.get("roughness", rough_def))
    metal = float(pbr_meta.get("metallic", metal_def))
    mat_name = _add_obj_material(spec, f"objmat/{o.name}", rgba, roughness=rough, metallic=metal)

    # Visual mesh geom (group=0, rendered in Filament & classic MuJoCo) + convex-hull mesh collision (group=3)
    b.add_geom(name=f"object/{o.name}/visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
               material=mat_name, contype=0, conaffinity=0, mass=0.0, group=0)
    g_col = b.add_geom(name=f"object/{o.name}/col", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mname,
                       mass=o.mass, rgba=[0.0, 0.0, 0.0, 0.0], group=3)
    _apply_friction(g_col, o, rolling=True)


def _cutlery(spec: mujoco.MjSpec, b, o: ObjectSpec) -> None:
    """Slender round-handled cutlery (fork/spoon/butter-knife) lying flat along local +x.

    Two primitive geoms (capsule handle + flat head box): zero mesh overhead, realistic off-center
    mass distribution, and `condim=6` cylindrical contact so smooth handles can pivot/roll in jaws.
    """
    handle_d, handle_l, head_l = o.size
    total_l = handle_l + head_l
    head_w = min(0.032, max(handle_d * 2.0, head_l * 0.42))
    head_t = min(0.004, handle_d * 0.35)
    m_handle, m_head = (o.mass * k for k in CUTLERY_SHARES)

    rough, metal = _object_pbr_params(o.name, "cutlery", o.material)
    rgba = [*o.colour, 1.0]
    mat_handle = _add_obj_material(spec, f"objmat/{o.name}/handle", rgba, roughness=rough, metallic=metal)
    mat_head = _add_obj_material(
        spec, f"objmat/{o.name}/head", [min(1.0, c * 1.05) for c in o.colour] + [1.0], roughness=max(0.08, rough * 0.85), metallic=metal
    )

    r = handle_d / 2.0
    cap_half = max(0.002, (handle_l - handle_d) / 2.0)
    handle_cx = -total_l / 2.0 + handle_l / 2.0
    head_cx = -total_l / 2.0 + handle_l + head_l / 2.0

    # Capsule aligned along local +x (rotate +90 deg around y: quat = [cos(pi/4), 0, sin(pi/4), 0])
    q_x = [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]
    g_handle = b.add_geom(
        name=f"object/{o.name}/handle",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[r, cap_half, 0.0],
        pos=[handle_cx, 0.0, 0.0],
        quat=q_x,
        mass=m_handle,
        material=mat_handle,
        condim=6,
        friction=[1.0, 0.003, 0.0005],
    )
    g_head = b.add_geom(
        name=f"object/{o.name}/head",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[head_l / 2.0, head_w / 2.0, head_t / 2.0],
        pos=[head_cx, 0.0, -(r - head_t / 2.0) * 0.5],
        mass=m_head,
        material=mat_head,
        condim=6,
        friction=[1.0, 0.003, 0.0005],
    )
    if o.friction is not None:
        for g in (g_handle, g_head):
            g.priority = 2
            g.friction = [o.friction, g.friction[1], g.friction[2]]


def _knife(spec: mujoco.MjSpec, b, o: ObjectSpec, at: tuple[float, float, float]) -> None:
    (handle_d, handle_l, blade_l), (bol_r, bol_t), (blade_w, blade_t) = o.size, KNIFE_BOLSTER, KNIFE_BLADE
    handle, bolster, blade = (o.mass * k for k in KNIFE_SHARES)
    h_rough, h_metal = material_pbr(o.material) if o.material else (0.52, 0.04)
    m_handle = _add_obj_material(spec, f"objmat/{o.name}/handle", [*o.colour, 1.0], roughness=h_rough, metallic=h_metal)
    m_bolster = _add_obj_material(spec, f"objmat/{o.name}/bolster", [0.64, 0.66, 0.70, 1.0], roughness=0.22, metallic=0.88)
    m_blade = _add_obj_material(spec, f"objmat/{o.name}/blade", [0.84, 0.86, 0.90, 1.0], roughness=0.14, metallic=0.94)
    m_stand = _add_obj_material(spec, f"objmat/{o.name}/stand", list(STAND_RGBA), roughness=0.50, metallic=0.02)

    g_handle = b.add_geom(name=f"object/{o.name}/handle", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[handle_d / 2, handle_l / 2, 0.0],
                          pos=[0.0, 0.0, handle_l / 2], mass=handle, material=m_handle, condim=6,
                          friction=[1.0, *ROLLING])
    if o.friction is not None:
        g_handle.priority = 2
        g_handle.friction = [o.friction, *ROLLING]
    b.add_geom(name=f"object/{o.name}/bolster", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[bol_r, bol_t / 2, 0.0],
               pos=[0.0, 0.0, -bol_t / 2], mass=bolster, material=m_bolster)
    b.add_geom(name=f"object/{o.name}/blade", type=mujoco.mjtGeom.mjGEOM_BOX,
               size=[blade_t / 2, blade_w / 2, blade_l / 2], pos=[0.0, 0.0, -bol_t - blade_l / 2], mass=blade,
               material=m_blade, contype=BLADE_BITS[0], conaffinity=BLADE_BITS[1])
    b.add_site(name=f"object/{o.name}/tip", pos=[0.0, 0.0, -bol_t - blade_l])
    x, y, yaw = at
    side, clear = KNIFE_STAND
    h = blade_l + clear
    stand = spec.worldbody.add_body(name=f"stand/{o.name}", pos=[x, y, b.pos[2] - bol_t - h / 2],
                                    quat=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    stand.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[side / 2, side / 2, h / 2], material=m_stand,
                   contype=STAND_BITS[0], conaffinity=STAND_BITS[1])


def object_bodies(model: mujoco.MjModel, case: Case, seed: int) -> dict[str, int]:
    """The body id of each loose object present, by name, in the order `add_objects` added them."""
    return {o.name: model.body(f"object/{o.name}").id for o in objects_present(case, seed)}


class Releases:
    """The case's objects that are set going (`ObjectSpec.velocity`), each released once: `step` gives an object its
    velocity when its time has come, and `at` keeps when that was (None until then), which the truth reports as the
    object's `released_t`."""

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
