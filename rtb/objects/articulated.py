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
    "turntable": ("surface", "moving"),
    "shuttle_track": ("surface", "moving"),
    "pendulum_cradle": ("surface", "moving"),
    "wave_deck": ("surface", "moving"),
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
    if kind == "turntable":
        return _add_turntable(spec, prop, bank=bank)
    if kind == "shuttle_track":
        return _add_shuttle_track(spec, prop, bank=bank)
    if kind == "pendulum_cradle":
        return _add_pendulum_cradle(spec, prop, bank=bank)
    if kind == "wave_deck":
        return _add_wave_deck(spec, prop, bank=bank)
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


def _add_turntable(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Motorized rotary lazy Susan / indexing platter (`articulated/<name>/spin`, continuous hinge about Z).

    Top resting surface sits at `prop.pos[2] + prop.size[2]`.
    """
    dx, dy, dz = [float(x) for x in prop.size]
    radius = max(0.06, 0.5 * min(dx, dy))
    total_h = max(0.020, dz)
    base_h = total_h * 0.46
    platter_h = total_h - base_h
    px, py, pz = [float(x) for x in prop.pos]

    base_mat = _pbr_mat(spec, bank, f"art_{prop.name}_base", [0.20, 0.22, 0.25, 1.0], roughness=0.32, metallic=0.78)
    platter_mat = _pbr_mat(
        spec, bank, f"art_{prop.name}_platter", list(prop.color),
        preset=prop.material or "oak_wood",
        roughness=0.52 if prop.roughness is None else float(prop.roughness),
        metallic=0.04 if prop.metallic is None else float(prop.metallic),
    )
    rim_mat = _pbr_mat(spec, bank, f"art_{prop.name}_rim", [0.76, 0.79, 0.83, 1.0], roughness=0.22, metallic=0.86)
    tick_mat = _pbr_mat(spec, bank, f"art_{prop.name}_tick", [0.94, 0.76, 0.20, 1.0], roughness=0.35, metallic=0.10)

    root = spec.worldbody.add_body(name=f"articulated/{prop.name}", pos=[px, py, pz], quat=_yaw_quat(prop.yaw))
    root.add_geom(
        name=f"articulated/{prop.name}/base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius * 0.72, base_h * 0.5, 0.0],
        pos=[0.0, 0.0, base_h * 0.5],
        material=base_mat,
    )

    platter = root.add_body(name=f"articulated/{prop.name}/platter", pos=[0.0, 0.0, base_h])
    platter.add_joint(
        name=f"articulated/{prop.name}/spin",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 0.0, 1.0],
        limited=False,
        damping=float(prop.params.get("damping", 0.35)),
    )
    platter.add_geom(
        name=f"articulated/{prop.name}/platter_mat",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius, platter_h * 0.5, 0.0],
        pos=[0.0, 0.0, platter_h * 0.5],
        mass=float(prop.params.get("platter_mass", 1.2)),
        material=platter_mat,
        condim=6,
        friction=[0.95, 0.018, 0.004],
    )
    # Visual outer bevel collar + 4 radial index bars so rotation is clear in camera frames
    platter.add_geom(
        name=f"articulated/{prop.name}/rim_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[radius + 0.003, platter_h * 0.36, 0.0],
        pos=[0.0, 0.0, platter_h * 0.42],
        material=rim_mat,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    for idx, ang in enumerate((0.0, math.pi * 0.5, math.pi, 1.5 * math.pi)):
        r_mid = radius * 0.62
        platter.add_geom(
            name=f"articulated/{prop.name}/tick_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[radius * 0.24, 0.004, 0.0005],
            pos=[r_mid * math.cos(ang), r_mid * math.sin(ang), platter_h + 0.0004],
            quat=_yaw_quat(ang),
            material=tick_mat if idx == 0 else rim_mat,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
    platter.add_site(name=f"articulated/{prop.name}/handle", pos=[radius * 0.65, 0.0, platter_h], size=[0.012, 0.012, 0.012])
    spec.add_exclude(bodyname1=f"articulated/{prop.name}", bodyname2=f"articulated/{prop.name}/platter")
    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["spin"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }


def _add_shuttle_track(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Motorized linear shuttle conveyor (`articulated/<name>/slide`, prismatic along local X).

    Top resting surface of the moving belt carriage sits at `prop.pos[2] + prop.size[2]`.
    """
    dx, dy, dz = [float(x) for x in prop.size]
    total_h = max(0.022, dz)
    base_h = total_h * 0.52
    deck_h = total_h - base_h
    travel = float(prop.params.get("travel_m", max(0.16, dx - 0.18)))
    carriage_len = float(prop.params.get("carriage_len_m", min(0.22, max(0.12, dx - travel))))
    carriage_w = float(prop.params.get("carriage_width_m", dy))
    px, py, pz = [float(x) for x in prop.pos]

    rail_mat = _pbr_mat(spec, bank, f"art_{prop.name}_rail", [0.22, 0.24, 0.28, 1.0], roughness=0.34, metallic=0.76)
    rod_mat = _pbr_mat(spec, bank, f"art_{prop.name}_rod", [0.80, 0.83, 0.87, 1.0], roughness=0.16, metallic=0.92)
    belt_mat = _pbr_mat(
        spec, bank, f"art_{prop.name}_belt", list(prop.color),
        preset=prop.material or "esd_mat",
        roughness=0.76 if prop.roughness is None else float(prop.roughness),
        metallic=0.04 if prop.metallic is None else float(prop.metallic),
    )
    stripe_mat = _pbr_mat(spec, bank, f"art_{prop.name}_stripe", [0.95, 0.78, 0.12, 1.0], roughness=0.40, metallic=0.05)

    root = spec.worldbody.add_body(name=f"articulated/{prop.name}", pos=[px, py, pz], quat=_yaw_quat(prop.yaw))
    root.add_geom(
        name=f"articulated/{prop.name}/rail_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[dx * 0.5, dy * 0.42, base_h * 0.5],
        pos=[0.0, 0.0, base_h * 0.5],
        material=rail_mat,
    )
    for side_tag, sy_off in (("l", dy * 0.36), ("r", -dy * 0.36)):
        root.add_geom(
            name=f"articulated/{prop.name}/rod_{side_tag}",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[-dx * 0.48, sy_off, base_h * 0.78, dx * 0.48, sy_off, base_h * 0.78],
            size=[0.004, 0.0, 0.0],
            material=rod_mat,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
    for end_tag, sx_off in (("l", -dx * 0.5 + 0.008), ("r", dx * 0.5 - 0.008)):
        root.add_geom(
            name=f"articulated/{prop.name}/stop_{end_tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.008, dy * 0.46, total_h * 0.45],
            pos=[sx_off, 0.0, total_h * 0.45],
            material=rail_mat,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )

    carriage = root.add_body(name=f"articulated/{prop.name}/carriage", pos=[0.0, 0.0, base_h])
    carriage.add_joint(
        name=f"articulated/{prop.name}/slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1.0, 0.0, 0.0],
        limited=True,
        range=[-travel * 0.5 - 0.01, travel * 0.5 + 0.01],
        damping=float(prop.params.get("damping", 1.5)),
    )
    carriage.add_geom(
        name=f"articulated/{prop.name}/belt_deck",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[carriage_len * 0.5, carriage_w * 0.5, deck_h * 0.5],
        pos=[0.0, 0.0, deck_h * 0.5],
        mass=float(prop.params.get("carriage_mass", 1.0)),
        material=belt_mat,
        condim=6,
        friction=[0.98, 0.018, 0.004],
    )
    for stag, sy_off in (("f", -carriage_w * 0.5 + 0.006), ("b", carriage_w * 0.5 - 0.006)):
        carriage.add_geom(
            name=f"articulated/{prop.name}/stripe_{stag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[carriage_len * 0.46, 0.005, 0.0006],
            pos=[0.0, sy_off, deck_h + 0.0004],
            material=stripe_mat,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
    carriage.add_site(name=f"articulated/{prop.name}/handle", pos=[0.0, 0.0, deck_h], size=[0.012, 0.012, 0.012])
    spec.add_exclude(bodyname1=f"articulated/{prop.name}", bodyname2=f"articulated/{prop.name}/carriage")
    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["slide"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }


def _add_pendulum_cradle(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """Overhead monorail gantry with a 2-DOF swinging C-hook cradle (`swing_x`, `swing_y`).

    The cradle pad rests level in mid-air at `z = prop.pos[2] + gantry_h - rod_len` with an unobstructed
    top and front opening (the suspension strut wraps behind the cradle along local +y).
    """
    span_x, depth_y, gantry_h = [float(x) for x in prop.size]
    rod_len = float(prop.params.get("rod_len_m", max(0.24, gantry_h - 0.24)))
    cradle_w = float(prop.params.get("cradle_size_m", 0.076))
    back_off = float(prop.params.get("back_offset_y", max(0.14, depth_y * 0.5)))
    pad_h = 0.010
    rail_h = float(prop.params.get("rail_height_m", 0.011))
    rail_t = 0.006
    px, py, pz = [float(x) for x in prop.pos]

    frame_mat = _pbr_mat(spec, bank, f"art_{prop.name}_frame", [0.20, 0.22, 0.26, 1.0], roughness=0.34, metallic=0.80)
    steel_mat = _pbr_mat(spec, bank, f"art_{prop.name}_steel", [0.76, 0.79, 0.84, 1.0], roughness=0.20, metallic=0.90)
    pad_mat = _pbr_mat(
        spec, bank, f"art_{prop.name}_pad", list(prop.color),
        preset=prop.material or "rubber",
        roughness=0.80 if prop.roughness is None else float(prop.roughness),
        metallic=0.04 if prop.metallic is None else float(prop.metallic),
    )
    accent_mat = _pbr_mat(spec, bank, f"art_{prop.name}_accent", [0.94, 0.52, 0.10, 1.0], roughness=0.32, metallic=0.18)

    root = spec.worldbody.add_body(name=f"articulated/{prop.name}", pos=[px, py, pz], quat=_yaw_quat(prop.yaw))
    post_r = 0.018
    for tag, sx in (("l", -span_x * 0.5), ("r", span_x * 0.5)):
        root.add_geom(
            name=f"articulated/{prop.name}/post_{tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[post_r, post_r, gantry_h * 0.5],
            pos=[sx, back_off, gantry_h * 0.5],
            material=frame_mat,
        )
        root.add_geom(
            name=f"articulated/{prop.name}/foot_{tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.042, 0.042, 0.006],
            pos=[sx, back_off, 0.006],
            material=frame_mat,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
    # Rear crossbeam + cantilevered overhead trolley boom to (0, 0, gantry_h)
    root.add_geom(
        name=f"articulated/{prop.name}/crossbeam",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[span_x * 0.5 + post_r, post_r, post_r],
        pos=[0.0, back_off, gantry_h],
        material=frame_mat,
    )
    root.add_geom(
        name=f"articulated/{prop.name}/boom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.022, back_off * 0.5 + 0.02, 0.018],
        pos=[0.0, back_off * 0.5, gantry_h],
        material=frame_mat,
    )
    root.add_geom(
        name=f"articulated/{prop.name}/trolley_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.036, 0.036, 0.022],
        pos=[0.0, 0.0, gantry_h - 0.004],
        material=accent_mat,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    is_deg = bool(getattr(spec.compiler, "degree", False))
    lim_rad = float(prop.params.get("max_angle_rad", 0.72))
    lim = math.degrees(lim_rad) if is_deg else lim_rad
    damp = float(prop.params.get("damping", 0.08))

    gimbal_x = root.add_body(name=f"articulated/{prop.name}/gimbal_x", pos=[0.0, 0.0, gantry_h])
    gimbal_x.add_joint(
        name=f"articulated/{prop.name}/swing_x",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        limited=True,
        range=[-lim, lim],
        damping=damp,
    )
    gimbal_x.add_geom(
        name=f"articulated/{prop.name}/yoke_vis",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.018, 0.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        mass=0.08,
        material=steel_mat,
        contype=0,
        conaffinity=0,
    )

    rod = gimbal_x.add_body(name=f"articulated/{prop.name}/rod", pos=[0.0, 0.0, 0.0])
    rod.add_joint(
        name=f"articulated/{prop.name}/swing_y",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1.0, 0.0, 0.0],
        limited=True,
        range=[-lim, lim],
        damping=damp,
    )

    # Rear-offset wide-throat C-hook hanger keeps top and front (-y) 100% open for gripper approach
    c_back = cradle_w * 0.5 + float(prop.params.get("c_hook_clearance_m", 0.12))
    top_z = -0.022
    bot_z = -rod_len - pad_h * 0.5
    rod.add_geom(
        name=f"articulated/{prop.name}/hanger_top",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, top_z, 0.0, c_back, top_z],
        size=[0.006, 0.0, 0.0],
        mass=0.04,
        material=steel_mat,
        contype=0,
        conaffinity=0,
    )
    rod.add_geom(
        name=f"articulated/{prop.name}/hanger_spine",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, c_back, top_z, 0.0, c_back, bot_z],
        size=[0.006, 0.0, 0.0],
        mass=0.08,
        material=steel_mat,
    )
    rod.add_geom(
        name=f"articulated/{prop.name}/hanger_bot",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, c_back, bot_z, 0.0, 0.0, bot_z],
        size=[0.006, 0.0, 0.0],
        mass=0.04,
        material=steel_mat,
        contype=0,
        conaffinity=0,
    )
    # Balance counterweight slightly forward underneath pad so C-hook rests exactly level at qpos=0
    cw_mass = 0.42
    cw_y = -(0.04 * 0.5 + 0.08 + 0.04 * 0.5) * c_back / cw_mass
    rod.add_geom(
        name=f"articulated/{prop.name}/counterweight",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.018, 0.014, 0.006],
        pos=[0.0, cw_y, -rod_len - pad_h - 0.006],
        mass=cw_mass,
        material=frame_mat,
        contype=0,
        conaffinity=0,
    )
    # High-friction open cradle floor pad (top exactly at z = -rod_len)
    rod.add_geom(
        name=f"articulated/{prop.name}/cradle_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[cradle_w * 0.5, cradle_w * 0.5, pad_h * 0.5],
        pos=[0.0, 0.0, -rod_len - pad_h * 0.5],
        mass=0.36,
        material=pad_mat,
        condim=6,
        friction=[1.05, 0.020, 0.004],
    )
    # Low perimeter retaining lips (11 mm sides/back, 5 mm front) keep payload seated while allowing overhead grasp
    half_c = cradle_w * 0.5
    for rtag, rpos, rsz in (
        ("rail_l", [-half_c - rail_t * 0.5, 0.0, -rod_len + rail_h * 0.5], [rail_t * 0.5, half_c + rail_t, rail_h * 0.5]),
        ("rail_r", [half_c + rail_t * 0.5, 0.0, -rod_len + rail_h * 0.5], [rail_t * 0.5, half_c + rail_t, rail_h * 0.5]),
        ("rail_b", [0.0, half_c + rail_t * 0.5, -rod_len + rail_h * 0.5], [half_c + rail_t, rail_t * 0.5, rail_h * 0.5]),
        ("rail_f", [0.0, -half_c - rail_t * 0.5, -rod_len + 0.0025], [half_c + rail_t, rail_t * 0.5, 0.0025]),
    ):
        rod.add_geom(
            name=f"articulated/{prop.name}/{rtag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=rsz,
            pos=rpos,
            mass=0.02,
            material=accent_mat,
        )
    rod.add_site(name=f"articulated/{prop.name}/handle", pos=[0.0, 0.0, -rod_len], size=[0.012, 0.012, 0.012])

    spec.add_exclude(bodyname1=f"articulated/{prop.name}", bodyname2=f"articulated/{prop.name}/gimbal_x")
    spec.add_exclude(bodyname1=f"articulated/{prop.name}", bodyname2=f"articulated/{prop.name}/rod")
    spec.add_exclude(bodyname1=f"articulated/{prop.name}/gimbal_x", bodyname2=f"articulated/{prop.name}/rod")
    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["swing_x", "swing_y"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }


def _add_wave_deck(spec: mujoco.MjSpec, prop: PropSpec, *, bank: Any | None = None) -> dict[str, Any]:
    """3-DOF offshore maritime vessel deck (`heave` Z slide + `pitch` Y hinge + `roll` X hinge).

    Top resting surface of the non-slip marine deck sits at `prop.pos[2] + prop.size[2]` at neutral pose.
    """
    deck_x, deck_y, rest_h = [float(x) for x in prop.size]
    rest_h = max(0.085, rest_h)
    heave_lim = float(prop.params.get("heave_max_m", 0.065))
    pitch_lim_rad = float(prop.params.get("pitch_max_rad", 0.30))
    roll_lim_rad = float(prop.params.get("roll_max_rad", 0.32))
    coaming_h = float(prop.params.get("coaming_height_m", 0.010))
    deck_t = 0.014
    px, py, pz = [float(x) for x in prop.pos]

    base_mat = _pbr_mat(spec, bank, f"art_{prop.name}_base", [0.18, 0.22, 0.28, 1.0], roughness=0.38, metallic=0.72)
    piston_mat = _pbr_mat(spec, bank, f"art_{prop.name}_piston", [0.80, 0.84, 0.88, 1.0], roughness=0.14, metallic=0.94)
    deck_mat = _pbr_mat(
        spec, bank, f"art_{prop.name}_deck", list(prop.color),
        preset=prop.material or "rubber",
        roughness=0.80 if prop.roughness is None else float(prop.roughness),
        metallic=0.06 if prop.metallic is None else float(prop.metallic),
    )
    coam_mat = _pbr_mat(spec, bank, f"art_{prop.name}_coam", [0.92, 0.72, 0.14, 1.0], roughness=0.36, metallic=0.22)

    root = spec.worldbody.add_body(name=f"articulated/{prop.name}", pos=[px, py, pz], quat=_yaw_quat(prop.yaw))
    base_h = min(0.036, rest_h * 0.32)
    root.add_geom(
        name=f"articulated/{prop.name}/base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[deck_x * 0.34, deck_y * 0.34, base_h * 0.5],
        pos=[0.0, 0.0, base_h * 0.5],
        material=base_mat,
    )
    root.add_geom(
        name=f"articulated/{prop.name}/piston_outer",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.022, base_h * 0.55, 0.0],
        pos=[0.0, 0.0, base_h * 0.85],
        material=base_mat,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    heave_stage = root.add_body(name=f"articulated/{prop.name}/heave_stage", pos=[0.0, 0.0, rest_h - deck_t])
    heave_stage.add_joint(
        name=f"articulated/{prop.name}/heave",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 0.0, 1.0],
        limited=True,
        range=[-heave_lim, heave_lim],
        damping=float(prop.params.get("heave_damping", 3.0)),
    )
    heave_stage.add_geom(
        name=f"articulated/{prop.name}/piston_rod",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.014, (rest_h - deck_t) * 0.45, 0.0],
        pos=[0.0, 0.0, -(rest_h - deck_t) * 0.45],
        mass=0.25,
        material=piston_mat,
        contype=0,
        conaffinity=0,
    )

    is_deg = bool(getattr(spec.compiler, "degree", False))
    p_lim = math.degrees(pitch_lim_rad) if is_deg else pitch_lim_rad
    r_lim = math.degrees(roll_lim_rad) if is_deg else roll_lim_rad

    pitch_stage = heave_stage.add_body(name=f"articulated/{prop.name}/pitch_stage", pos=[0.0, 0.0, 0.0])
    pitch_stage.add_joint(
        name=f"articulated/{prop.name}/pitch",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        limited=True,
        range=[-p_lim, p_lim],
        damping=float(prop.params.get("rot_damping", 0.35)),
    )
    pitch_stage.add_geom(
        name=f"articulated/{prop.name}/gimbal_hub",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.018, 0.0, 0.0],
        pos=[0.0, 0.0, 0.0],
        mass=0.15,
        material=piston_mat,
        contype=0,
        conaffinity=0,
    )

    deck = pitch_stage.add_body(name=f"articulated/{prop.name}/deck", pos=[0.0, 0.0, 0.0])
    deck.add_joint(
        name=f"articulated/{prop.name}/roll",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1.0, 0.0, 0.0],
        limited=True,
        range=[-r_lim, r_lim],
        damping=float(prop.params.get("rot_damping", 0.35)),
    )
    # Non-slip marine vessel deck slab (top sits at z_local = deck_t => z_world = pz + rest_h)
    deck.add_geom(
        name=f"articulated/{prop.name}/deck_mat",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[deck_x * 0.5, deck_y * 0.5, deck_t * 0.5],
        pos=[0.0, 0.0, deck_t * 0.5],
        mass=float(prop.params.get("deck_mass", 1.2)),
        material=deck_mat,
        condim=6,
        friction=[1.15, 0.022, 0.004],
    )
    # Low marine deck coaming rails around outer edge so payloads stay on deck during rough swells
    ct = 0.007
    hx, hy = deck_x * 0.5, deck_y * 0.5
    for ctag, cpos, csz in (
        ("coam_n", [0.0, hy - ct * 0.5, deck_t + coaming_h * 0.5], [hx, ct * 0.5, coaming_h * 0.5]),
        ("coam_s", [0.0, -hy + ct * 0.5, deck_t + coaming_h * 0.5], [hx, ct * 0.5, coaming_h * 0.5]),
        ("coam_e", [hx - ct * 0.5, 0.0, deck_t + coaming_h * 0.5], [ct * 0.5, hy - ct, coaming_h * 0.5]),
        ("coam_w", [-hx + ct * 0.5, 0.0, deck_t + coaming_h * 0.5], [ct * 0.5, hy - ct, coaming_h * 0.5]),
    ):
        deck.add_geom(
            name=f"articulated/{prop.name}/{ctag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=csz,
            pos=cpos,
            mass=0.03,
            material=coam_mat,
        )
    # Visual center helideck/cargo target cross so wave tilt/heave is legible in camera views
    deck.add_geom(
        name=f"articulated/{prop.name}/mark_h",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[deck_x * 0.28, 0.004, 0.0005],
        pos=[0.0, 0.0, deck_t + 0.0004],
        material=coam_mat,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    deck.add_geom(
        name=f"articulated/{prop.name}/mark_v",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.004, deck_y * 0.28, 0.0005],
        pos=[0.0, 0.0, deck_t + 0.0004],
        material=coam_mat,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    deck.add_site(name=f"articulated/{prop.name}/handle", pos=[0.0, 0.0, deck_t], size=[0.012, 0.012, 0.012])

    bnames = (
        f"articulated/{prop.name}",
        f"articulated/{prop.name}/heave_stage",
        f"articulated/{prop.name}/pitch_stage",
        f"articulated/{prop.name}/deck",
    )
    for i in range(len(bnames)):
        for j in range(i + 1, len(bnames)):
            spec.add_exclude(bodyname1=bnames[i], bodyname2=bnames[j])
    return {
        "name": prop.name,
        "kind": prop.kind,
        "joints": ["heave", "pitch", "roll"],
        "affordances": list(prop.affordances or DEFAULT_AFFORDANCES[prop.kind]),
    }
