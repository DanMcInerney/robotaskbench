"""Native MuJoCo pairwise tribology compiler & O(1) spatial floor friction tracker (`rtb/mujoco/tribology.py`).

Design goals:
- **Maximum physical realism**: compiles calibrated material-pair `<contact><pair>` entries for
  manipulator jaws/fingers, loose objects, articulated handles, work surfaces, wheels, feet, and
  terrain directly into `MjSpec` so MuJoCo's C collision solver computes exact pairwise sliding,
  torsional, rolling, and contact-compliance physics.
- **Minimal resource usage**:
  - Zero extra collision geoms, zero extra bodies/DOFs.
  - Emits pairs ONLY for physically interacting dynamic combinations (typically 10–60 pairs total),
    never $O(N^2)$ over static architecture, and compiles once into the `.mjb` model cache.
  - Spatially varying floors (layout rooms/rugs/mats, Place polygon rooms & asphalt roads on the
    seamless `"floor"` plane) update ONLY the ~2–8 dynamic floor-contacting bodies via a 5 mm
    motion deadband + cached zone ID, costing < 1 µs/step.
- On `physics: basic`, scenes with no explicit `ObjectSpec.material`,
  `jaw_material`, or `wheel_material` are untouched (0 pairs added).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from ..core.case import Case, ObjectSpec, RobotSpec
from ..core.materials import (
    MATERIALS,
    ContactParams,
    contact_pair,
    infer_object_material,
    infer_surface_material,
    resolve_material,
)
from ..core.placement import objects_present
from ..core.world import WorldMap

# Default end-effector (jaw/finger) material per robot kit.
ROBOT_JAW_MATERIAL: dict[str, str] = {
    "so101": "pla_plastic",         # 3D-printed PLA jaws (low friction on smooth metal/ceramic!)
    "lekiwi": "pla_plastic",        # LeKiwi carries the SO-101 3D-printed PLA arm
    "b601": "rubber_grip",          # B601 silicone/elastomer finger pads
    "stretch3": "rubber_grip",      # Hello Robot Stretch 3 rubber-tipped compliant gripper
    "aloha": "rubber_grip",         # ViperX 300 rubber/foam-padded fingers
    "franka_panda": "rubber_grip",  # Franka Hand elastomer finger pads
    "unitree_g1": "rubber_grip",    # G1 dexterous hand rubberized fingertips
}

# Default wheel/foot ground-contact material per robot kit.
ROBOT_WHEEL_MATERIAL: dict[str, str] = {
    "turtlebot3": "rubber_tire",
    "stretch3": "rubber_tire",
    "delivery_rover": "rubber_tire",
    "microduck": "rubber_tire",
    "pupper": "rubber_tire",
    "unitree_go2": "rubber_tire",
    "unitree_g1": "rubber_tire",
    "lekiwi": "omni_roller",        # Hard TPU/nylon omniwheel rollers (used by LeKiwi calibrated base law)
}

_JAW_BODY_TOKENS = (
    "gripper",
    "moving_jaw",
    "finger",
    "rubber_tip",
    "hand_thumb",
    "hand_index",
    "hand_middle",
    "hand_ring",
    "hand_pinky",
    "end_link",
)
_JAW_GEOM_TOKENS = ("jaw", "finger", "palm", "rubber_tip", "pad")
_WHEEL_BODY_TOKENS = ("wheel", "ankle_left", "ankle_right", "ankle_roll", "foot", "tire")
_WHEEL_GEOM_TOKENS = ("wheel", "foot", "tire")
_QUAD_FOOT_NAMES = frozenset({"fl", "fr", "rl", "rr"})


def _ensure_geom_name(geom, body_name: str, counter: list[int], existing: set[str]) -> str:
    if geom.name:
        return geom.name
    while True:
        idx = counter[0]
        counter[0] += 1
        cand = f"rtb_trib/{body_name}/{idx}"
        if cand not in existing:
            geom.name = cand
            existing.add(cand)
            return cand


def _is_colliding(geom) -> bool:
    return int(geom.contype) != 0 or int(geom.conaffinity) != 0


def _is_skid_or_caster(geom) -> bool:
    """True for intentional frictionless skids/casters (`lekiwi` skids, `turtlebot3` caster, non-rolling steer skids)."""
    if int(geom.condim) == 1:
        return True
    name = (geom.name or "").lower()
    bname = (geom.parent.name or "").lower()
    if "skid" in name or "caster" in name:
        return True
    if "steer_" in bname and "wheel" not in bname:
        return True
    return float(geom.friction[0]) <= 0.06


def _bitmask_compatible(g1, g2) -> bool:
    return ((int(g1.contype) & int(g2.conaffinity)) != 0) or ((int(g2.contype) & int(g1.conaffinity)) != 0)


def _classify_robot_geom(
    geom,
    body_name: str,
    robot_name: str,
    jaw_mat: str,
    wheel_mat: str,
) -> tuple[str | None, str]:
    """Return `(role, material)` where role is `'jaw'`, `'wheel'`, or `None` for a robot colliding geom."""
    if _is_skid_or_caster(geom):
        return (None, "plastic_matte")
    g_low = (geom.name or "").lower()
    b_low = body_name.lower()
    # Tail segment after prefix (e.g. `robot/FL` -> `fl`, `robot/arm/gripper` -> `gripper`)
    g_leaf = g_low.rsplit("/", 1)[-1]
    b_leaf = b_low.rsplit("/", 1)[-1]

    # Exclude camera mounts bolted to the gripper body (e.g. SO-101 camera_mount / B601 wrist_cam),
    # assigning realistic low-priority PLA friction so grazing objects never snags at mu=1.0.
    if "camera" in b_leaf or "cam" in g_leaf or "d405" in g_leaf or "aruco" in b_leaf:
        if "camera_box" in g_leaf or "camera_mount" in b_leaf:
            pla = MATERIALS["pla_plastic"]
            geom.friction = [pla.default_mu, pla.torsion, pla.roll]
            geom.priority = 0
        return (None, "pla_plastic")

    # End-effector jaws / fingers
    if robot_name in ROBOT_JAW_MATERIAL or any(k in b_low for k in _JAW_BODY_TOKENS):
        if any(k in b_leaf for k in _JAW_BODY_TOKENS) or any(k in g_leaf for k in _JAW_GEOM_TOKENS):
            # On SO-101/LeKiwi the gripper body carries both gripper housing & jaw geoms; all are 3D-printed PLA
            # On Stretch 3, ignore the wrist mount housing (`link_SG3_gripper_body`) if rubber tips exist, or keep rubber
            return ("jaw", jaw_mat)

    # Wheels and ground-contacting feet
    if robot_name == "microduck":
        # Microduck's ankle bodies carry 3 unnamed bracket meshes plus `left_foot_collision` / `right_foot_collision`;
        # only pair the named foot-sole geoms so ankle brackets do not generate redundant explicit floor pairs.
        if "foot" in g_leaf:
            return ("wheel", wheel_mat)
        return (None, "plastic_matte")
    if any(k in b_leaf for k in _WHEEL_BODY_TOKENS) or any(k in g_leaf for k in _WHEEL_GEOM_TOKENS):
        return ("wheel", wheel_mat)
    # Unitree Go2 foot spheres (`robot/FL`, `robot/FR`, `robot/RL`, `robot/RR`)
    if g_leaf in _QUAD_FOOT_NAMES and int(geom.type) == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return ("wheel", wheel_mat)
    # Pupper spherical feet (`robot/leg_*_3`) and lower shins (`robot/leg_*_2`)
    if b_leaf.startswith("leg_") and b_leaf.endswith("_3") and int(geom.type) == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return ("wheel", wheel_mat)
    if b_leaf.startswith("leg_") and b_leaf.endswith("_2"):
        return ("wheel", "plastic_matte")

    return (None, "plastic_matte")


def _object_geom_material(spec_o: Any, gname: str) -> str:
    """Shared per-geom material classifier for loose objects (cutlery handles stay wood, blades stay steel)."""
    if spec_o.shape in ("knife", "dinner_knife", "fork", "spoon"):
        if gname.endswith(("/blade", "/bolster", "/col_blade", "/col_head", "/col_bowl")):
            return "steel_smooth"
        return resolve_material(spec_o.material, default="wood") if spec_o.material else "wood"
    return infer_object_material(spec_o.name, spec_o.shape, spec_o.material)


def _place_material_lookup(world: WorldMap) -> dict[str, str]:
    """Extract material classes for named `Place` elements (`floor`, `surface`, `ramp`, `stairs`, `hfield`, `prop`, `room`)."""
    raw = world.extra.get("place")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, str] = {}
    outdoor = bool(raw.get("outdoor", False))
    base_default = "concrete_asphalt" if outdoor else "wood"
    out["floor"] = infer_surface_material(raw.get("floor_material"), name=str(raw.get("name", "")), default=base_default)
    for surf in raw.get("surfaces") or ():
        name = str(surf.get("name", ""))
        out[f"surface:{name}"] = infer_surface_material(surf.get("material"), name=name, default="wood")
    for ramp in raw.get("ramps") or ():
        name = str(ramp.get("name", ""))
        out[f"ramp:{name}"] = infer_surface_material(ramp.get("material"), name=name, default="concrete_asphalt")
    for st in raw.get("stairs") or ():
        name = str(st.get("name", ""))
        out[f"stairs:{name}"] = infer_surface_material(st.get("material"), name=name, default="concrete_asphalt")
    for hf in raw.get("heightfields") or ():
        name = str(hf.get("name", ""))
        out[f"hfield:{name}"] = infer_surface_material(hf.get("material"), name=name, default="concrete_asphalt")
    for room in raw.get("rooms") or ():
        name = str(room.get("name", ""))
        out[f"room:{name}"] = infer_surface_material(room.get("floor_material"), name=name, default=out["floor"])
    for prop in raw.get("props") or ():
        name = str(prop.get("name", ""))
        out[f"prop:{name}"] = infer_surface_material(prop.get("material"), name=name, default="metal_brushed")
    return out


def _layout_base_floor_material(world: WorldMap) -> str:
    """Default floor material for a layout world (before runtime spatial overrides)."""
    raw = world.extra.get("layout")
    if not isinstance(raw, dict):
        return "wood"
    ground = raw.get("ground")
    if isinstance(ground, dict) and ground.get("texture"):
        return infer_surface_material(ground["texture"], default="concrete_asphalt")
    floors = raw.get("floors")
    if isinstance(floors, list) and floors:
        first = floors[0]
        if isinstance(first, (list, tuple)) and len(first) >= 5:
            return infer_surface_material(first[4], default="wood")
    return "wood"


@dataclass
class _GeomInfo:
    geom: Any
    name: str
    body_name: str
    role: str
    material: str
    explicit_friction: float | None = None
    explicit_annotated: bool = False


def apply_tribology(
    spec: mujoco.MjSpec,
    case: Case,
    world: WorldMap,
    solvers: list[RobotSpec],
    seed: int,
    *,
    adapters: dict[str, Any] | None = None,
) -> int:
    """Compile pairwise material `<contact><pair>` entries into `spec`. Returns the number of pairs added.

    On `physics: basic`, acts ONLY on geoms with explicit `ObjectSpec.material`, `jaw_material`, or
    `wheel_material`, using MuJoCo defaults for other pairs.
    On `physics: calibrated`, applies full scene-wide pairwise tribology across jaws, loose objects,
    articulated handles, work surfaces, floors, wheels/feet, ramps, stairs, and heightfields.
    """
    is_calibrated = case.physics == "calibrated"
    present_objs: dict[str, ObjectSpec] = {o.name: o for o in objects_present(case, seed)}
    robot_by_prefix: dict[str, RobotSpec] = {f"{r.entity}/": r for r in solvers}

    # Fast bailout on basic when no explicit material annotations exist
    has_explicit_obj_mat = any(o.material is not None for o in present_objs.values())
    has_explicit_robot_mat = any(
        ("jaw_material" in r.options) or ("wheel_material" in r.options) for r in solvers
    )
    if not is_calibrated and not has_explicit_obj_mat and not has_explicit_robot_mat:
        return 0

    place_mats = _place_material_lookup(world)
    base_floor_mat = place_mats.get("floor") or _layout_base_floor_material(world)

    # Resolve per-robot jaw & wheel materials (options override traits override defaults)
    robot_jaw_mat: dict[str, str] = {}
    robot_wheel_mat: dict[str, str] = {}
    robot_jaw_explicit: dict[str, bool] = {}
    robot_wheel_explicit: dict[str, bool] = {}
    for r in solvers:
        pref = f"{r.entity}/"
        adapter = (adapters or {}).get(r.entity)
        traits = getattr(adapter, "traits", None)
        trait_mats = getattr(traits, "contact_materials", None) or {}
        if "jaw_material" in r.options:
            robot_jaw_mat[pref] = resolve_material(r.options["jaw_material"], default="rubber_grip")
            robot_jaw_explicit[pref] = True
        elif "jaw" in trait_mats:
            robot_jaw_mat[pref] = resolve_material(trait_mats["jaw"], default="rubber_grip")
            robot_jaw_explicit[pref] = False
        else:
            robot_jaw_mat[pref] = ROBOT_JAW_MATERIAL.get(r.name, "rubber_grip")
            robot_jaw_explicit[pref] = False

        if "wheel_material" in r.options:
            robot_wheel_mat[pref] = resolve_material(r.options["wheel_material"], default="rubber_tire")
            robot_wheel_explicit[pref] = True
        elif "wheel" in trait_mats:
            robot_wheel_mat[pref] = resolve_material(trait_mats["wheel"], default="rubber_tire")
            robot_wheel_explicit[pref] = False
        else:
            robot_wheel_mat[pref] = ROBOT_WHEEL_MATERIAL.get(r.name, "rubber_tire")
            robot_wheel_explicit[pref] = False

    # Existing names, pairs, and excluded body pairs
    existing_names: set[str] = {g.name for g in spec.geoms if g.name}
    existing_pairs: set[tuple[str, str]] = set()
    for p in spec.pairs:
        a, b = p.geomname1, p.geomname2
        existing_pairs.add((a, b) if a <= b else (b, a))
    excluded_bodies: set[tuple[str, str]] = set()
    for ex in spec.excludes:
        a, b = ex.bodyname1, ex.bodyname2
        excluded_bodies.add((a, b) if a <= b else (b, a))

    counter = [0]
    jaws: list[_GeomInfo] = []
    wheels: list[_GeomInfo] = []
    objects: list[_GeomInfo] = []
    articulated: list[_GeomInfo] = []
    movable_props: list[_GeomInfo] = []
    work_surfaces: list[_GeomInfo] = []
    walkables: list[_GeomInfo] = []
    floor_info: _GeomInfo | None = None

    for g in spec.geoms:
        if not _is_colliding(g):
            continue
        bname = g.parent.name or "world"
        gname = g.name or ""

        # 1. Floor plane
        if gname == "floor":
            if is_calibrated:
                # Set calibrated geom-level fallback friction on floor (runtime tracker refines per room/rug)
                fm = MATERIALS[base_floor_mat]
                g.friction = [fm.default_mu, fm.torsion, fm.roll]
            floor_info = _GeomInfo(g, gname, bname, "floor", base_floor_mat)
            continue

        # 2. Loose objects (`object/<name>`)
        if bname.startswith("object/"):
            obj_name = bname.split("/", 1)[1]
            spec_o = present_objs.get(obj_name)
            if spec_o is None:
                continue
            if spec_o.shape == "agv_shuttle" and gname.endswith("/skid"):
                continue  # preserve intentional low-friction rolling skid on tabletop micro-AGV
            if spec_o.shape == "agv_shuttle" and spec_o.material is None:
                mat = "rubber_grip"
            else:
                mat = _object_geom_material(spec_o, gname)
            nm = _ensure_geom_name(g, bname, counter, existing_names)
            if is_calibrated and spec_o.friction is None:
                ms = MATERIALS[mat]
                g.friction = [ms.default_mu, ms.torsion, ms.roll]
            objects.append(
                _GeomInfo(
                    g, nm, bname, "object", mat,
                    explicit_friction=spec_o.friction,
                    explicit_annotated=(spec_o.material is not None),
                )
            )
            continue

        # 3. Articulated handles/doors/drawers & moving fixture support decks (`articulated/<name>/...`)
        if bname.startswith("articulated/") or gname.startswith("articulated/"):
            parts = (gname or bname).split("/")
            aname = parts[1] if len(parts) > 1 else ""
            if gname.endswith(("/platter_mat", "/belt_deck", "/cradle_pad", "/deck_mat")):
                mat = "rubber_grip"
            else:
                mat = place_mats.get(f"prop:{aname}", "metal_brushed" if "handle" in gname or "lever" in gname else "wood")
            nm = _ensure_geom_name(g, bname, counter, existing_names)
            if is_calibrated:
                ms = MATERIALS[mat]
                g.friction = [ms.default_mu, ms.torsion, ms.roll]
            info = _GeomInfo(g, nm, bname, "articulated", mat)
            articulated.append(info)
            if gname.endswith(("/platter_mat", "/belt_deck", "/cradle_pad", "/deck_mat")):
                work_surfaces.append(info)
            continue

        # 4. Movable Place props (`prop/<name>`)
        if bname.startswith("prop/"):
            pname = bname.split("/", 1)[1]
            mat = place_mats.get(f"prop:{pname}", infer_object_material(pname))
            nm = _ensure_geom_name(g, bname, counter, existing_names)
            if is_calibrated:
                ms = MATERIALS[mat]
                g.friction = [ms.default_mu, ms.torsion, ms.roll]
            movable_props.append(_GeomInfo(g, nm, bname, "movable_prop", mat))
            continue

        # 5. Station board & tray (`station/<name>/<part>`)
        if bname.startswith("station/") or gname.startswith("station/"):
            mat = "plastic_matte" if "tray" in gname.lower() else "wood"
            nm = _ensure_geom_name(g, bname, counter, existing_names)
            if is_calibrated:
                ms = MATERIALS[mat]
                g.friction = [ms.default_mu, ms.torsion, ms.roll]
            work_surfaces.append(_GeomInfo(g, nm, bname, "work_surface", mat))
            continue

        # 6. Place surfaces, ramps, stairs, heightfields, raised floors
        if gname.startswith("place/"):
            if gname.endswith("/top"):
                sname = gname.split("/")[1]
                mat = place_mats.get(f"surface:{sname}", infer_surface_material(None, name=sname, default="wood"))
                if is_calibrated:
                    ms = MATERIALS[mat]
                    g.friction = [ms.default_mu, ms.torsion, ms.roll]
                info = _GeomInfo(g, gname, bname, "work_surface", mat)
                work_surfaces.append(info)
                # Low platforms / decks (top <= 0.55 m) are also walkable by wheeled/legged robots
                top_z = float(g.pos[2]) + float(g.size[2])
                if top_z <= 0.55:
                    walkables.append(info)
                continue
            if "/tray_rim_" in gname:
                if is_calibrated:
                    ms = MATERIALS["plastic_matte"]
                    g.friction = [ms.default_mu, ms.torsion, ms.roll]
                work_surfaces.append(_GeomInfo(g, gname, bname, "work_surface", "plastic_matte"))
                continue
            if gname.startswith("place/ramp/"):
                rname = gname.split("/")[2]
                mat = place_mats.get(f"ramp:{rname}", "concrete_asphalt")
                if is_calibrated:
                    ms = MATERIALS[mat]
                    g.friction = [ms.default_mu, ms.torsion, ms.roll]
                walkables.append(_GeomInfo(g, gname, bname, "walkable", mat))
                continue
            if gname.startswith("place/stairs/"):
                sname = gname.split("/")[2]
                mat = place_mats.get(f"stairs:{sname}", "concrete_asphalt")
                if is_calibrated:
                    ms = MATERIALS[mat]
                    g.friction = [ms.default_mu, ms.torsion, ms.roll]
                walkables.append(_GeomInfo(g, gname, bname, "walkable", mat))
                continue
            if gname.startswith("place/hfield/"):
                hname = gname.split("/")[2]
                mat = place_mats.get(f"hfield:{hname}", "concrete_asphalt")
                if is_calibrated:
                    ms = MATERIALS[mat]
                    g.friction = [ms.default_mu, ms.torsion, ms.roll]
                walkables.append(_GeomInfo(g, gname, bname, "walkable", mat))
                continue
            if gname.endswith("/raised_floor"):
                rname = gname.split("/")[1]
                mat = place_mats.get(f"room:{rname}", base_floor_mat)
                if is_calibrated:
                    ms = MATERIALS[mat]
                    g.friction = [ms.default_mu, ms.torsion, ms.roll]
                walkables.append(_GeomInfo(g, gname, bname, "walkable", mat))
                continue

        # 7. Layout world horizontal work fixtures (countertops, tables, desks, islands — skip multi-hull clutter)
        if bname == "world" and gname and not gname.startswith("hull/"):
            low = gname.lower()
            if any(k in low for k in ("counter", "table", "desk", "island", "bench")):
                mat = infer_surface_material(None, name=low, default="wood")
                if is_calibrated:
                    ms = MATERIALS[mat]
                    g.friction = [ms.default_mu, ms.torsion, ms.roll]
                work_surfaces.append(_GeomInfo(g, gname, bname, "work_surface", mat))
                continue

        # 8. Robot colliding geoms (jaws/fingers and wheels/feet)
        for pref, rspec in robot_by_prefix.items():
            if bname.startswith(pref):
                role, mat = _classify_robot_geom(
                    g, bname, rspec.name, robot_jaw_mat[pref], robot_wheel_mat[pref]
                )
                if role == "jaw":
                    nm = _ensure_geom_name(g, bname, counter, existing_names)
                    if is_calibrated or robot_jaw_explicit[pref]:
                        ms = MATERIALS[mat]
                        g.friction = [ms.default_mu, ms.torsion, ms.roll]
                    jaws.append(
                        _GeomInfo(g, nm, bname, "jaw", mat, explicit_annotated=robot_jaw_explicit[pref])
                    )
                elif role == "wheel":
                    nm = _ensure_geom_name(g, bname, counter, existing_names)
                    if is_calibrated or robot_wheel_explicit[pref]:
                        ms = MATERIALS[mat]
                        g.friction = [ms.default_mu, ms.torsion, ms.roll]
                    wheels.append(
                        _GeomInfo(g, nm, bname, "wheel", mat, explicit_annotated=robot_wheel_explicit[pref])
                    )
                break

    added = 0

    def _emit(a: _GeomInfo, b: _GeomInfo) -> None:
        nonlocal added
        if not is_calibrated and not (a.explicit_annotated or b.explicit_annotated):
            return
        if a.body_name == b.body_name:
            return
        bkey = (a.body_name, b.body_name) if a.body_name <= b.body_name else (b.body_name, a.body_name)
        if bkey in excluded_bodies:
            return
        if not _bitmask_compatible(a.geom, b.geom):
            return
        gkey = (a.name, b.name) if a.name <= b.name else (b.name, a.name)
        if gkey in existing_pairs:
            return
        existing_pairs.add(gkey)

        params: ContactParams = contact_pair(a.material, b.material)
        f5 = list(params.mujoco_friction5())
        # Explicit scalar `ObjectSpec.friction` always wins for sliding μ if provided
        explicit_mu = a.explicit_friction if a.explicit_friction is not None else b.explicit_friction
        if explicit_mu is not None:
            f5[0] = max(0.01, float(explicit_mu))
            f5[1] = max(0.01, float(explicit_mu))

        pair = spec.add_pair(geomname1=a.name, geomname2=b.name)
        pair.condim = params.condim
        pair.friction = f5
        pair.solref = list(params.solref)
        pair.solimp = list(params.solimp)
        added += 1

    # 1. Manipulator jaws/fingers <-> loose objects, articulated handles, movable props
    for jaw in jaws:
        for obj in objects:
            _emit(jaw, obj)
        for art in articulated:
            _emit(jaw, art)
        for mp in movable_props:
            _emit(jaw, mp)

    # 2. Loose objects <-> floor, work surfaces, walkables, and other loose objects
    obj_body_pos = {b.name: (float(b.pos[0]), float(b.pos[1])) for b in spec.bodies if b.name.startswith("object/")}
    for i, obj in enumerate(objects):
        if floor_info is not None:
            _emit(obj, floor_info)
        oxy = obj_body_pos.get(obj.body_name)
        for surf in work_surfaces:
            # Always pair with station & Place work surfaces; for large layout worlds only pair nearby fixtures
            if surf.body_name == "world" and not surf.name.startswith("place/") and oxy is not None:
                sx, sy = float(surf.geom.pos[0]), float(surf.geom.pos[1])
                hx, hy = float(surf.geom.size[0]), float(surf.geom.size[1])
                if abs(oxy[0] - sx) > hx + 2.5 or abs(oxy[1] - sy) > hy + 2.5:
                    continue
            _emit(obj, surf)
        for wk in walkables:
            _emit(obj, wk)
        for other in objects[i + 1 :]:
            _emit(obj, other)

    # 3. Movable Place props <-> floor & work surfaces
    for mp in movable_props:
        if floor_info is not None:
            _emit(mp, floor_info)
        for surf in work_surfaces:
            _emit(mp, surf)

    # 4. Wheels / feet <-> floor & walkable surfaces (ramps, stairs, heightfields, raised floors, decks)
    for wh in wheels:
        if floor_info is not None:
            _emit(wh, floor_info)
        for wk in walkables:
            _emit(wh, wk)

    return added


# ----------------------------------------------------------------------------------- O(1) spatial floor tracker


def _point_in_poly(x: float, y: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> bool:
    inside = False
    n = len(xs)
    j = n - 1
    for i in range(n):
        yi, yj = ys[i], ys[j]
        if (yi > y) != (yj > y):
            xi, xj = xs[i], xs[j]
            if x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
        j = i
    return inside


@dataclass
class _TrackedBody:
    body_id: int
    last_x: float
    last_y: float
    last_zone: int
    # List of `(pair_id, table_index)` where `table[table_index][zone_id] -> (f5_arr, sr_arr)`
    pairs: list[tuple[int, int]]


class SpatialFloorFriction:
    """Zero-extra-geom runtime spatial floor friction tracker for layout worlds & `Place` worlds.

    On worlds with room-by-room floor materials, area rugs, docking mats, or visual road ribbons on
    the single seamless `"floor"` plane:
    - Exposes `surface_at(x, y) -> MaterialClass` (used by wheels, feet, objects, and LeKiwi calibrated base).
    - Tracks ONLY dynamic bodies paired with `"floor"` (~2–8 bodies) using a 5 mm movement deadband
      and cached zone ID, mutating `model.pair_friction[pid]` & `model.pair_solref[pid]` ONLY when
      a body crosses into a new floor/rug/road zone.
    """

    MOVE_DEADBAND_M = 0.005

    def __init__(
        self,
        zones: list[str],
        *,
        rugs: list[tuple[float, float, float, float, float, float, int]] = (),
        floors: list[tuple[float, float, float, float, int]] = (),
        roads: list[tuple[float, float, float, float, float, float, int]] = (),
        rooms: list[tuple[tuple[float, ...], tuple[float, ...], float, float, float, float, int]] = (),
        default_zone: int = 0,
        tracked: list[_TrackedBody] = (),
        pair_tables: list[list[tuple[np.ndarray, np.ndarray]]] = (),
        friction_scale: float = 1.0,
    ):
        self.zones = zones
        self._rugs = list(rugs)
        self._floors = list(floors)
        self._roads = list(roads)
        self._rooms = list(rooms)
        self._default_zone = default_zone
        self._tracked = list(tracked)
        self._pair_tables = list(pair_tables)
        self.friction_scale = float(friction_scale)
        self.updates = 0  # diagnostic counter: how many actual pair writes happened

    @property
    def active(self) -> bool:
        return bool(self._tracked)

    def _zone_at(self, x: float, y: float) -> int:
        # Precedence matches `rtb/kits/surfaces.py:Floors`: rugs/mats over roads over floors/rooms over ground.
        for cx, cy, hx, hy, c, s, zid in self._rugs:
            dx, dy = x - cx, y - cy
            u = c * dx + s * dy
            if abs(u) <= hx:
                v = -s * dx + c * dy
                if abs(v) <= hy:
                    return zid
        for mx, my, hl, hw, c, s, zid in self._roads:
            dx, dy = x - mx, y - my
            u = c * dx + s * dy
            if abs(u) <= hl:
                v = -s * dx + c * dy
                if abs(v) <= hw:
                    return zid
        for x0, y0, x1, y1, zid in self._floors:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return zid
        for xs, ys, xmin, xmax, ymin, ymax, zid in self._rooms:
            if xmin <= x <= xmax and ymin <= y <= ymax and _point_in_poly(x, y, xs, ys):
                return zid
        return self._default_zone

    def surface_at(self, x: float, y: float) -> str:
        """Canonical physical material class of the floor/rug/road at world `(x, y)`."""
        return self.zones[self._zone_at(x, y)]

    def sync(self, model: mujoco.MjModel, data: mujoco.MjData, *, force: bool = False) -> None:
        """Update `model.pair_friction` and `model.pair_solref` for any tracked body that crossed zones."""
        if not self._tracked:
            return
        xpos = data.xpos
        pf = model.pair_friction
        psr = model.pair_solref
        tables = self._pair_tables
        deadband = self.MOVE_DEADBAND_M
        for tb in self._tracked:
            p = xpos[tb.body_id]
            x, y = float(p[0]), float(p[1])
            if not force and (abs(x - tb.last_x) + abs(y - tb.last_y)) < deadband:
                continue
            tb.last_x, tb.last_y = x, y
            zid = self._zone_at(x, y)
            if not force and zid == tb.last_zone:
                continue
            tb.last_zone = zid
            for pid, tidx in tb.pairs:
                f5, sr = tables[tidx][zid]
                pf[pid] = f5
                psr[pid] = sr
                self.updates += 1

    @classmethod
    def from_scene(
        cls,
        model: mujoco.MjModel,
        case: Case,
        world: WorldMap,
        seed: int,
        *,
        friction_scale: float = 1.0,
        adapters: dict[str, Any] | None = None,
    ) -> "SpatialFloorFriction | None":
        """Build a spatial floor map & pair tracker for `(model, case, world)`.

        Returns `None` on `physics: basic` when there are no floor pairs to track (zero runtime cost).
        On `physics: calibrated`, always builds at least the zone map (so `surface_at(x, y)` is available to
        wheeled kits like LeKiwi even when no wheel geoms are paired with `"floor"`).
        """
        zones: list[str] = []
        zone_idx: dict[str, int] = {}

        def _zid(mat: str) -> int:
            m = resolve_material(mat, default="wood")
            if m not in zone_idx:
                zone_idx[m] = len(zones)
                zones.append(m)
            return zone_idx[m]

        rugs: list[tuple[float, float, float, float, float, float, int]] = []
        floors: list[tuple[float, float, float, float, int]] = []
        roads: list[tuple[float, float, float, float, float, float, int]] = []
        rooms: list[tuple[tuple[float, ...], tuple[float, ...], float, float, float, float, int]] = []
        default_zone = _zid("wood")

        if "layout" in world.extra:
            from ..core.world_layout import layout_of

            layout = layout_of(world)
            ground_mat = _layout_base_floor_material(world)
            default_zone = _zid(ground_mat)
            # Reversed draw order so the topmost floor laid at `(x, y)` matches first
            for f in reversed(layout.floors):
                x0, y0, x1, y1, tex = float(f[0]), float(f[1]), float(f[2]), float(f[3]), f[4]
                floors.append((x0, y0, x1, y1, _zid(infer_surface_material(tex, default=ground_mat))))
            for rname, rvals in layout.rugs.items():
                cx, cy, sx, sy, yaw_deg, tex = rvals
                rad = math.radians(float(yaw_deg))
                mat = infer_surface_material(tex, name=str(rname), default="fabric_rug")
                rugs.append((float(cx), float(cy), float(sx) * 0.5, float(sy) * 0.5, math.cos(rad), math.sin(rad), _zid(mat)))
        elif "place" in world.extra and isinstance(world.extra["place"], dict):
            raw = world.extra["place"]
            outdoor = bool(raw.get("outdoor", False))
            base_mat = infer_surface_material(
                raw.get("floor_material"),
                name=str(raw.get("name", "")),
                default="concrete_asphalt" if outdoor else "wood",
            )
            default_zone = _zid(base_mat)
            for room in raw.get("rooms") or ():
                if float(room.get("floor_z", 0.0)) > 0.01:
                    continue
                verts = room.get("vertices") or ()
                if len(verts) < 3:
                    continue
                rmat = infer_surface_material(room.get("floor_material"), name=str(room.get("name", "")), default=base_mat)
                xs = tuple(float(v[0]) for v in verts)
                ys = tuple(float(v[1]) for v in verts)
                rooms.append((xs, ys, min(xs), max(xs), min(ys), max(ys), _zid(rmat)))
            for road in raw.get("roads") or ():
                pts = road.get("points") or ()
                w = float(road.get("width_m", 4.2))
                rmat = infer_surface_material(road.get("material"), name=str(road.get("name", "")), default="concrete_asphalt")
                rzid = _zid(rmat)
                for i in range(len(pts) - 1):
                    p0, p1 = pts[i], pts[i + 1]
                    dx, dy = float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
                    L = math.hypot(dx, dy)
                    if L < 1e-4:
                        continue
                    yaw = math.atan2(dy, dx)
                    mx, my = 0.5 * (float(p0[0]) + float(p1[0])), 0.5 * (float(p0[1]) + float(p1[1]))
                    roads.append((mx, my, L * 0.5 + w * 0.25, w * 0.5, math.cos(yaw), math.sin(yaw), rzid))

        # Fast bailout on basic if there are no floor pairs
        floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if case.physics != "calibrated" and (floor_gid < 0 or model.npair == 0):
            return None

        # Only track dynamic floor pairs if the world actually has > 1 floor zone
        tracked_by_body: dict[int, list[tuple[int, int]]] = {}
        pair_tables: list[list[tuple[np.ndarray, np.ndarray]]] = []

        if floor_gid >= 0 and model.npair > 0 and len(zones) > 1:
            present_objs = {o.name: o for o in objects_present(case, seed)}
            robot_wheel_mat: dict[str, str] = {}
            for r in case.robots:
                pref = f"{r.entity}/"
                adapter = (adapters or {}).get(r.entity)
                traits = getattr(adapter, "traits", None)
                trait_mats = getattr(traits, "contact_materials", None) or {}
                if "wheel_material" in r.options:
                    robot_wheel_mat[pref] = resolve_material(r.options["wheel_material"], default="rubber_tire")
                elif "wheel" in trait_mats:
                    robot_wheel_mat[pref] = resolve_material(trait_mats["wheel"], default="rubber_tire")
                else:
                    robot_wheel_mat[pref] = ROBOT_WHEEL_MATERIAL.get(r.name, "rubber_tire")

            for pid in range(model.npair):
                g1, g2 = int(model.pair_geom1[pid]), int(model.pair_geom2[pid])
                if g1 == floor_gid:
                    other = g2
                elif g2 == floor_gid:
                    other = g1
                else:
                    continue
                bid = int(model.geom_bodyid[other])
                if bid <= 0:
                    continue
                bname = model.body(bid).name or ""
                gname = model.geom(other).name or ""

                # Resolve the dynamic geom's material; skip objects with an explicit scalar `friction` override
                dyn_mat: str | None = None
                if bname.startswith("object/"):
                    oname = bname.split("/", 1)[1]
                    spec_o = present_objs.get(oname)
                    if spec_o is None or spec_o.friction is not None:
                        continue
                    dyn_mat = _object_geom_material(spec_o, gname)
                elif bname.startswith("prop/"):
                    dyn_mat = infer_object_material(bname.split("/", 1)[1])
                else:
                    for pref, wmat in robot_wheel_mat.items():
                        if bname.startswith(pref):
                            dyn_mat = wmat
                            break
                if dyn_mat is None:
                    continue

                # Precompute `(f5, solref)` per floor zone for O(1) lookup at runtime
                tidx = len(pair_tables)
                z_entries: list[tuple[np.ndarray, np.ndarray]] = []
                for zmat in zones:
                    cp = contact_pair(dyn_mat, zmat)
                    f5 = np.asarray(cp.mujoco_friction5(scale=1.0), dtype=np.float64)
                    f5[:2] *= float(friction_scale)
                    sr = np.asarray(cp.solref, dtype=np.float64)
                    z_entries.append((f5, sr))
                pair_tables.append(z_entries)
                tracked_by_body.setdefault(bid, []).append((pid, tidx))

        tracked = [
            _TrackedBody(body_id=bid, last_x=1e9, last_y=1e9, last_zone=-1, pairs=plist)
            for bid, plist in tracked_by_body.items()
        ]
        if case.physics != "calibrated" and not tracked:
            return None

        return cls(
            zones,
            rugs=rugs,
            floors=floors,
            roads=roads,
            rooms=rooms,
            default_zone=default_zone,
            tracked=tracked,
            pair_tables=pair_tables,
            friction_scale=friction_scale,
        )
