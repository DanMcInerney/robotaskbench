"""Articulated MuJoCo objects with real joints, affordances & PBR materials (Phase 5.2 / Phase 13).

Every articulated object compiled into an `MjSpec` follows one clean naming contract:
- Body root: `articulated/<name>`
- Joints: `articulated/<name>/<joint>` (read automatically by `MujocoPlant.truth()` into
  `state.extra["objects"][name]["joints"][joint]`, so `joint_state` checks score drawer/lid/door/button
  manipulation natively with continuous STL margins!)
- Handle / interaction site: `articulated/<name>/handle` (exposed in `state.pos[f"{name}/handle"]`)

All visual hardware accents (hinge knuckles, bezels, lever grips) are strictly visual-only
(`contype=0, conaffinity=0, mass=0.0`) so collision physics and joint kinematics remain 100% clean.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco

from ..places.schema import PropSpec

DEFAULT_AFFORDANCES: dict[str, tuple[str, ...]] = {
    "drawer_cabinet": ("openable", "container", "surface", "pushable"),
    "lidded_bin": ("openable", "container"),
    "hinged_door": ("openable", "pushable"),
    "push_button": ("pressable",),
    "lever_switch": ("openable", "pushable"),
}


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)]


def _pbr_mat(
    spec: mujoco.MjSpec,
    bank: Any | None,
    key: str,
    rgba: list[float],
    *,
    preset: str | None = None,
    roughness: float = 0.42,
    metallic: float = 0.08,
    emission: float = 0.0,
) -> str:
    if bank is not None:
        if preset:
            return bank.preset_material(
                preset,
                mat_key=key,
                color_override=rgba,
                roughness=roughness,
                metallic=metallic,
                emission=emission if emission > 0 else None,
            )
        return bank.solid_pbr_material(key, rgba, roughness=roughness, metallic=metallic, emission=emission)
    # Standalone fallback (no PlaceMaterialBank): create a deduplicated PBR material directly on `spec`
    existing = {m.name for m in spec.materials}
    if key in existing:
        return key
    mat = spec.add_material(name=key)
    mat.rgba = [float(c) for c in rgba[:4]] if len(rgba) >= 4 else [float(c) for c in rgba] + [1.0]
    mat.roughness = float(roughness)
    mat.metallic = float(metallic)
    if emission > 0.0:
        mat.emission = float(emission)
    return mat.name


def add_articulated_object(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Compile an articulated `PropSpec` into `spec` and return its metadata (joints, affordances, handle)."""
    kind = prop.kind
    if kind == "drawer_cabinet":
        return _add_drawer_cabinet(spec, prop, bank=bank)
    if kind == "lidded_bin":
        return _add_lidded_bin(spec, prop, bank=bank)
    if kind == "hinged_door":
        return _add_hinged_door(spec, prop, bank=bank)
    if kind == "push_button":
        return _add_push_button(spec, prop, bank=bank)
    if kind == "lever_switch":
        return _add_lever_switch(spec, prop, bank=bank)
    raise ValueError(f"unsupported articulated object kind {kind!r}")


def _add_drawer_cabinet(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Cabinet housing with a real sliding drawer (`articulated/<name>/drawer`, +x pull direction)."""
    dx, dy, dz = [float(x) for x in prop.size]  # depth_x, width_y, height_z
    t = min(0.025, max(0.010, dz * 0.12))  # panel thickness scaled cleanly for short tabletop cabinets
    travel = float(prop.params.get("travel_m", max(0.18, dx * 0.65)))
    damping = float(prop.params.get("damping", 3.0))
    px, py, pz = [float(x) for x in prop.pos]
    rgba = list(prop.color)
    drawer_rgba = list(prop.params.get("drawer_color", [0.82, 0.78, 0.72, 1.0]))
    handle_rgba = [0.76, 0.79, 0.82, 1.0]

    shell_mat = _pbr_mat(
        spec, bank, f"art_{prop.name}_shell", rgba,
        preset=prop.material,
        roughness=0.40 if prop.roughness is None else float(prop.roughness),
        metallic=0.14 if prop.metallic is None else float(prop.metallic),
    )
    front_mat = _pbr_mat(spec, bank, f"art_{prop.name}_front", drawer_rgba, roughness=0.34, metallic=0.10)
    handle_mat = _pbr_mat(spec, bank, f"art_{prop.name}_handle", handle_rgba, roughness=0.20, metallic=0.88)

    root = spec.worldbody.add_body(
        name=f"articulated/{prop.name}",
        pos=[px, py, pz],
        quat=_yaw_quat(prop.yaw),
    )
    # Cabinet outer shell: bottom, top, back, left, right (open at +x front for drawer)
    root.add_geom(name=f"articulated/{prop.name}/base", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, dy * 0.5, t * 0.5], pos=[0.0, 0.0, t * 0.5], material=shell_mat)
    root.add_geom(name=f"articulated/{prop.name}/top", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, dy * 0.5, t * 0.5], pos=[0.0, 0.0, dz - t * 0.5], material=shell_mat)
    root.add_geom(name=f"articulated/{prop.name}/back", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[t * 0.5, dy * 0.5, dz * 0.5], pos=[-dx * 0.5 + t * 0.5, 0.0, dz * 0.5], material=shell_mat)
    root.add_geom(name=f"articulated/{prop.name}/side_l", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, t * 0.5, dz * 0.5], pos=[0.0, dy * 0.5 - t * 0.5, dz * 0.5], material=shell_mat)
    root.add_geom(name=f"articulated/{prop.name}/side_r", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, t * 0.5, dz * 0.5], pos=[0.0, -dy * 0.5 + t * 0.5, dz * 0.5], material=shell_mat)

    # Sliding drawer box inside cabinet cavity (strict >= 6 mm clearance from top, bottom, and side panels)
    dw_x = max(0.08, dx - 2.0 * t - 0.018)
    dw_y = max(0.08, dy - 2.0 * t - 0.024)
    inner_h = max(0.024, dz - 2.0 * t - 0.012)
    dw_z = min(inner_h, max(0.04, dz * 0.52))
    z_lo = t + dw_z * 0.5 + 0.006
    z_hi = dz - t - dw_z * 0.5 - 0.006
    drawer_z = 0.5 * (z_lo + z_hi) if z_hi <= z_lo else min(z_hi, max(z_lo, dz * 0.55))
    floor_h = min(0.008, dw_z * 0.14)
    drawer = root.add_body(
        name=f"articulated/{prop.name}/drawer_body",
        pos=[0.006, 0.0, drawer_z],
    )
    j = drawer.add_joint(
        name=f"articulated/{prop.name}/drawer",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1.0, 0.0, 0.0],
        limited=True,
        range=[0.0, travel],
        damping=damping,
    )
    j.frictionloss = float(prop.params.get("frictionloss", 0.3))
    # Drawer bottom + side/back containment walls + front faceplate + standoff metallic handle bar (zero self-penetration)
    side_t = 0.006
    side_h = max(0.012, dw_z * 0.42)
    drawer.add_geom(name=f"articulated/{prop.name}/drawer_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[dw_x * 0.5, dw_y * 0.5, floor_h], pos=[0.0, 0.0, -dw_z * 0.5 + floor_h],
                    mass=0.35, material=front_mat)
    drawer.add_geom(name=f"articulated/{prop.name}/drawer_back", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[side_t, dw_y * 0.5, side_h], pos=[-dw_x * 0.5 + side_t, 0.0, -dw_z * 0.5 + floor_h + side_h],
                    mass=0.06, material=front_mat)
    drawer.add_geom(name=f"articulated/{prop.name}/drawer_wall_l", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[dw_x * 0.48, side_t, side_h], pos=[0.0, dw_y * 0.5 - side_t, -dw_z * 0.5 + floor_h + side_h],
                    mass=0.06, material=front_mat)
    drawer.add_geom(name=f"articulated/{prop.name}/drawer_wall_r", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[dw_x * 0.48, side_t, side_h], pos=[0.0, -dw_y * 0.5 + side_t, -dw_z * 0.5 + floor_h + side_h],
                    mass=0.06, material=front_mat)
    drawer.add_geom(name=f"articulated/{prop.name}/drawer_front", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.012, dw_y * 0.5, dw_z * 0.48], pos=[dw_x * 0.5, 0.0, 0.0],
                    mass=0.30, material=front_mat)
    # 22 mm finger standoff gap behind drawer handle so parallel grippers can cleanly hook/pinch it
    drawer.add_geom(name=f"articulated/{prop.name}/drawer_handle", type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[0.010, min(0.12, dw_y * 0.35), min(0.012, dw_z * 0.25)], pos=[dw_x * 0.5 + 0.044, 0.0, 0.0],
                    mass=0.1, material=handle_mat)
    drawer.add_site(name=f"articulated/{prop.name}/handle", pos=[dw_x * 0.5 + 0.044, 0.0, 0.0], size=[0.015, 0.015, 0.015])

    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["drawer"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }


def _add_lidded_bin(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Open-top bin with a rear-hinged lid (`articulated/<name>/lid`, rotates open from 0 to 1.85 rad)."""
    dx, dy, dz = [float(x) for x in prop.size]
    t = 0.02
    px, py, pz = [float(x) for x in prop.pos]
    rgba = list(prop.color)
    lid_rgba = list(prop.params.get("lid_color", [0.22, 0.46, 0.68, 1.0]))
    damping = float(prop.params.get("damping", 0.6))

    body_mat = _pbr_mat(spec, bank, f"art_{prop.name}_body", rgba, preset=prop.material, roughness=0.44, metallic=0.06)
    lid_mat = _pbr_mat(spec, bank, f"art_{prop.name}_lid", lid_rgba, roughness=0.26, metallic=0.08)
    tab_mat = _pbr_mat(spec, bank, f"art_{prop.name}_tab", [0.92, 0.68, 0.14, 1.0], roughness=0.24, metallic=0.15)
    hinge_mat = _pbr_mat(spec, bank, f"art_{prop.name}_hinge", [0.68, 0.70, 0.74, 1.0], roughness=0.22, metallic=0.88)

    root = spec.worldbody.add_body(
        name=f"articulated/{prop.name}",
        pos=[px, py, pz],
        quat=_yaw_quat(prop.yaw),
    )
    # 4 walls + floor
    root.add_geom(name=f"articulated/{prop.name}/floor", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, dy * 0.5, t * 0.5], pos=[0.0, 0.0, t * 0.5], material=body_mat)
    root.add_geom(name=f"articulated/{prop.name}/wall_f", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[t * 0.5, dy * 0.5, dz * 0.5], pos=[dx * 0.5 - t * 0.5, 0.0, dz * 0.5], material=body_mat)
    root.add_geom(name=f"articulated/{prop.name}/wall_b", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[t * 0.5, dy * 0.5, dz * 0.5], pos=[-dx * 0.5 + t * 0.5, 0.0, dz * 0.5], material=body_mat)
    root.add_geom(name=f"articulated/{prop.name}/wall_l", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, t * 0.5, dz * 0.5], pos=[0.0, dy * 0.5 - t * 0.5, dz * 0.5], material=body_mat)
    root.add_geom(name=f"articulated/{prop.name}/wall_r", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, t * 0.5, dz * 0.5], pos=[0.0, -dy * 0.5 + t * 0.5, dz * 0.5], material=body_mat)
    # Visual-only brushed steel hinge bar along the rear pivot
    root.add_geom(name=f"articulated/{prop.name}/hinge_bar", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                  fromto=[-dx * 0.5, -dy * 0.34, dz + 0.012, -dx * 0.5, dy * 0.34, dz + 0.012],
                  size=[0.008, 0.0, 0.0], material=hinge_mat, contype=0, conaffinity=0, mass=0.0)

    # Rear-hinged lid body mounted flush at top-rear rim (zero 20mm midair hover, clean rotational clearance)
    lid = root.add_body(
        name=f"articulated/{prop.name}/lid_body",
        pos=[-dx * 0.5, 0.0, dz + 0.002],
    )
    is_deg = bool(getattr(spec.compiler, "degree", False))
    lid_max = math.degrees(1.85) if is_deg else 1.85
    j = lid.add_joint(
        name=f"articulated/{prop.name}/lid",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, -1.0, 0.0],
        limited=True,
        range=[0.0, lid_max],
        damping=damping,
    )
    j.frictionloss = float(prop.params.get("frictionloss", 0.05))
    lid.add_geom(name=f"articulated/{prop.name}/lid_plate", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[dx * 0.47, dy * 0.48, 0.010], pos=[dx * 0.51, 0.0, 0.010],
                 mass=0.20, material=lid_mat)
    lid.add_geom(name=f"articulated/{prop.name}/lid_tab", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[0.035, min(0.09, dy * 0.35), 0.012], pos=[dx + 0.02, 0.0, 0.010],
                 mass=0.04, material=tab_mat)
    lid.add_site(name=f"articulated/{prop.name}/handle", pos=[dx + 0.02, 0.0, 0.010], size=[0.015, 0.015, 0.015])

    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["lid"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }


def _add_hinged_door(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Doorframe with swinging door leaf (`articulated/<name>/hinge`, 0 to 1.65 rad)."""
    thick, width, height = [float(x) for x in prop.size]
    px, py, pz = [float(x) for x in prop.pos]
    rgba = list(prop.color)
    post_mat = _pbr_mat(spec, bank, f"art_{prop.name}_post", [0.38, 0.32, 0.26, 1.0], roughness=0.52, metallic=0.05)
    panel_mat = _pbr_mat(spec, bank, f"art_{prop.name}_panel", rgba, preset=prop.material or "oak_wood", roughness=0.40, metallic=0.04)
    lever_mat = _pbr_mat(spec, bank, f"art_{prop.name}_lever", [0.82, 0.84, 0.88, 1.0], roughness=0.14, metallic=0.92)

    root = spec.worldbody.add_body(
        name=f"articulated/{prop.name}",
        pos=[px, py, pz],
        quat=_yaw_quat(prop.yaw),
    )
    # Offset door post clear of swinging panel thickness and exclude post-leaf hinge contact (prevents 28mm jam!)
    half_t = max(0.02, thick * 0.5)
    root.add_geom(name=f"articulated/{prop.name}/post", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[0.04, 0.04, height * 0.5], pos=[0.0, -width * 0.5 - 0.04 - half_t - 0.008, height * 0.5],
                  material=post_mat)
    leaf = root.add_body(name=f"articulated/{prop.name}/leaf", pos=[0.0, -width * 0.5, 0.0])
    is_deg = bool(getattr(spec.compiler, "degree", False))
    door_max = math.degrees(1.65) if is_deg else 1.65
    leaf.add_joint(
        name=f"articulated/{prop.name}/hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        limited=True,
        range=[0.0, door_max],
        damping=float(prop.params.get("damping", 1.2)),
    )
    leaf.add_geom(name=f"articulated/{prop.name}/panel", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[half_t, width * 0.5, height * 0.5],
                  pos=[0.0, width * 0.5, height * 0.5], mass=4.0, material=panel_mat)
    spec.add_exclude(bodyname1=f"articulated/{prop.name}", bodyname2=f"articulated/{prop.name}/leaf")
    # Visual-only brushed chrome door lever handle
    hz = min(0.95, height * 0.5)
    leaf.add_geom(name=f"articulated/{prop.name}/lever_vis", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                  fromto=[thick * 0.5 + 0.035, width * 0.78, hz, thick * 0.5 + 0.035, width * 0.90, hz],
                  size=[0.012, 0.0, 0.0], material=lever_mat, contype=0, conaffinity=0, mass=0.0)
    leaf.add_site(name=f"articulated/{prop.name}/handle", pos=[thick * 0.5 + 0.04, width * 0.85, hz],
                  size=[0.02, 0.02, 0.02])
    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["hinge"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }


def _add_push_button(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Spring-return push button (`articulated/<name>/press`, 0 to 0.032 m downward travel)."""
    dx, dy, dz = [float(x) for x in prop.size]
    px, py, pz = [float(x) for x in prop.pos]
    cap_rgba = list(prop.params.get("cap_color", prop.color))
    base_mat = _pbr_mat(spec, bank, f"art_{prop.name}_base", [0.16, 0.17, 0.20, 1.0], roughness=0.34, metallic=0.62)
    bezel_mat = _pbr_mat(spec, bank, f"art_{prop.name}_bezel", [0.76, 0.79, 0.83, 1.0], roughness=0.16, metallic=0.92)
    cap_mat = _pbr_mat(spec, bank, f"art_{prop.name}_cap", cap_rgba, roughness=0.14, metallic=0.05, emission=0.08)

    root = spec.worldbody.add_body(
        name=f"articulated/{prop.name}",
        pos=[px, py, pz],
        quat=_yaw_quat(prop.yaw),
    )
    base_h = max(0.016, dz * 0.40)
    cap_half = 0.012
    travel_gap = 0.032
    root.add_geom(name=f"articulated/{prop.name}/base", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, dy * 0.5, base_h * 0.5], pos=[0.0, 0.0, base_h * 0.5], material=base_mat)
    # Visual-only metallic bezel ring around the plunger stem
    root.add_geom(name=f"articulated/{prop.name}/bezel", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[min(dx, dy) * 0.42, 0.004, 0.0], pos=[0.0, 0.0, base_h + 0.003],
                  material=bezel_mat, contype=0, conaffinity=0, mass=0.0)
    cap = root.add_body(name=f"articulated/{prop.name}/cap", pos=[0.0, 0.0, base_h + cap_half + travel_gap])
    j = cap.add_joint(
        name=f"articulated/{prop.name}/press",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 0.0, -1.0],
        limited=True,
        range=[0.0, travel_gap],
        damping=float(prop.params.get("damping", 1.5)),
    )
    j.stiffness = [float(prop.params.get("stiffness", 150.0)), 0.0, 0.0]
    cap.add_geom(name=f"articulated/{prop.name}/plunger", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                 size=[min(dx, dy) * 0.36, cap_half, 0.0], mass=0.025, material=cap_mat)
    cap.add_site(name=f"articulated/{prop.name}/handle", pos=[0.0, 0.0, cap_half], size=[0.015, 0.015, 0.015])
    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["press"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }


def _add_lever_switch(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Rotating lever switch (`articulated/<name>/lever`, -0.8 to +0.8 rad)."""
    dx, dy, dz = [float(x) for x in prop.size]
    px, py, pz = [float(x) for x in prop.pos]
    lever_rgba = list(prop.params.get("lever_color", prop.color))
    mount_mat = _pbr_mat(spec, bank, f"art_{prop.name}_mount", [0.22, 0.24, 0.28, 1.0], roughness=0.30, metallic=0.74)
    rod_mat = _pbr_mat(spec, bank, f"art_{prop.name}_rod", lever_rgba, roughness=0.22, metallic=0.18)
    knob_mat = _pbr_mat(spec, bank, f"art_{prop.name}_knob", lever_rgba, roughness=0.16, metallic=0.08, emission=0.05)

    root = spec.worldbody.add_body(
        name=f"articulated/{prop.name}",
        pos=[px, py, pz],
        quat=_yaw_quat(prop.yaw),
    )
    mount_h = max(0.018, dz * 0.42)
    rod_len = max(0.055, dz * 1.10)
    root.add_geom(name=f"articulated/{prop.name}/mount", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[dx * 0.5, dy * 0.5, mount_h * 0.5], pos=[0.0, 0.0, mount_h * 0.5], material=mount_mat)
    arm = root.add_body(name=f"articulated/{prop.name}/arm", pos=[0.0, 0.0, mount_h + 0.012])
    is_deg = bool(getattr(spec.compiler, "degree", False))
    lev_lim = math.degrees(0.8) if is_deg else 0.8
    lj = arm.add_joint(
        name=f"articulated/{prop.name}/lever",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        limited=True,
        range=[-lev_lim, lev_lim],
        damping=float(prop.params.get("damping", 0.5)),
    )
    # Detent friction holds switch against gravity collapse at small deflections
    lj.frictionloss = float(prop.params.get("frictionloss", 0.08))
    arm.add_geom(name=f"articulated/{prop.name}/rod", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                 fromto=[0.0, 0.0, 0.008, 0.0, 0.0, rod_len], size=[0.010, 0.0, 0.0], mass=0.10, material=rod_mat)
    # Visual-only spherical toggle knob on the lever tip
    arm.add_geom(name=f"articulated/{prop.name}/knob_vis", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                 pos=[0.0, 0.0, rod_len + 0.004], size=[0.015, 0.0, 0.0],
                 material=knob_mat, contype=0, conaffinity=0, mass=0.0)
    arm.add_site(name=f"articulated/{prop.name}/handle", pos=[0.0, 0.0, rod_len], size=[0.015, 0.015, 0.015])
    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["lever"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }
