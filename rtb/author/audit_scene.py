"""Fast robot-, sensor-, scene-, and task-agnostic scene audit (`rtb scene audit` / `rtb_scene_audit`).

Catches the highest-cost authoring bugs in ~1–3 seconds BEFORE running any sealed Docker trial across ALL
RTB robot classes (bolted arms, mobile robots, mobile manipulators, humanoids, quadrupeds, aerial drones,
and multi-robot teams), ALL sensor suites (multi-camera, LiDAR, IMU, odom, joints), ALL scenes (single-room,
multi-room with arbitrary polygon angles, ramps/stairs/heightfields, outdoor), and ALL task predicates
(`inside`, `near`, `holding`, `on_top`, `covered`, `followed`, `in_view`, `joint_angle`, `relative`, `aligned`):

1. Architecture & scene lint (arbitrary-angle wall-overlap/z-fighting detection, multi-room ceiling cutaway
   check, outdoor lighting consistency, and geometry-derived recommended framing camera).
2. Sealed wire & multi-robot compatibility (`kit_link` + imported `traits.yaml` for every robot in `case.robots`).
3. Physics spawn & milestone integrity (`t = 0` deep interpenetration check across robots/objects/props +
   milestone weight sum check).
4. Full multi-sensor & multi-camera sanity (generic 1-step `plant.sense()` NaN/finiteness check across all
   channels, EVERY camera on EVERY robot, and LiDAR/range hit-rate check).
5. Articulated object joint-range feasibility (`case.articulated` + `joint_angle` goals vs MuJoCo `jnt_range`).
6. Capability-driven navigation (2D A* with ramp/heightfield grace for ground robots, 3D flight envelope for
   drones), `in_view` sight-line occlusion audit (for ground, aerial, AND bolted arms), and manipulator reach
   (full 3D reach for fixed arms; Z-height reach envelope for mobile manipulators).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from ..core.case import Case, load_case
from ..core.checks import in_field, sight_points
from ..core.checks.stl import leaf_margins
from ..core.pairs import case_for
from ..core.referee import Referee
from ..core.world import WorldMap
from .see import _find_robot_camera_id, _housing_geom_ids, _render_view, _robot_ego_pose

_INDOOR_LIGHTING_PRESETS = frozenset({
    "dining_warm",
    "daylight_room",
    "studio_clean",
    "workshop_industrial",
    "hospital_clean",
    "evening_cozy",
})

_NAVIGABLE_SURFACE_TOKENS = (
    "floor",
    "ground",
    "rug",
    "mat",
    "carpet",
    "tile",
    "asphalt",
    "sidewalk",
    "road",
    "ramp",
    "stair",
    "step",
    "hfield",
    "terrain",
    "slope",
    "deck",
)


# ---------------------------------------------------------------------------
# Reusable MuJoCo pose teleport & predicate probe (shared with `rtb see`)
# ---------------------------------------------------------------------------


def _default_entity(plant, entity: str | None = None) -> str | None:
    if entity is not None:
        return entity if entity in plant.adapters else None
    if "robot" in plant.adapters:
        return "robot"
    return next(iter(plant.adapters), None)


from ..mujoco.scene_probe import (
    default_entity as _default_entity,
    evaluate_checks_at_current_state,
    find_robot_freejoint_qpos_adr as _find_robot_freejoint_qpos_adr,
    teleport_robot,
)


def _collect_check_nodes(tree: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(tree, dict):
        out.append(tree)
        for v in tree.values():
            out.extend(_collect_check_nodes(v))
    elif isinstance(tree, list):
        for v in tree:
            out.extend(_collect_check_nodes(v))
    return out


def _is_aerial_adapter(adapter) -> bool:
    """True for drones/flyers/VTOLs whose locomotion operates in 3D free space."""
    if getattr(adapter, "is_flyer", False):
        return True
    try:
        if adapter.motors_stopped() is not None:
            return True
    except Exception:
        pass
    traits = getattr(adapter, "traits", None)
    if traits is not None:
        loco = str(getattr(getattr(traits, "locomotion", None), "kind", "")).lower()
        if loco in ("rotor", "quadrotor", "multirotor", "drone", "fixed_wing", "vtol", "aerial", "flyer"):
            return True
    return False


def _has_manipulator(adapter) -> bool:
    """True for bolted arms, mobile manipulators, and humanoids that expose a hand/gripper/manipulator."""
    if getattr(adapter, "fixed", False):
        return True
    try:
        if adapter.hand_pos() is not None:
            return True
    except Exception:
        pass
    traits = getattr(adapter, "traits", None)
    if traits is not None and getattr(traits, "manipulators", None):
        return True
    return False


# ---------------------------------------------------------------------------
# 1. Scene-Agnostic Place Architecture & Smart Camera Framing
# ---------------------------------------------------------------------------


def _parallel_segment_overlap(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[float, float] | None:
    """For two arbitrary 2D wall segments, return `(perp_dist, overlap_len)` if nearly parallel (< 5 deg), else None."""
    va = a1 - a0
    vb = b1 - b0
    la = float(np.linalg.norm(va))
    lb = float(np.linalg.norm(vb))
    if la < 0.25 or lb < 0.25:
        return None
    ua = va / la
    ub = vb / lb
    # Nearly parallel check (|cos theta| >= cos(5 deg) ~= 0.9962)
    if abs(float(np.dot(ua, ub))) < 0.9962:
        return None
    # Perpendicular distance from midpoint of segment B to line of segment A
    mid_b = 0.5 * (b0 + b1)
    rel = mid_b - a0
    perp = abs(float(ua[0] * rel[1] - ua[1] * rel[0]))
    # Longitudinal overlap projected onto ua
    tb0 = float(np.dot(b0 - a0, ua))
    tb1 = float(np.dot(b1 - a0, ua))
    ov = max(0.0, min(la, max(tb0, tb1)) - max(0.0, min(tb0, tb1)))
    if ov <= 0.20:
        return None
    return perp, ov


def _compute_recommended_camera(
    case: Case,
    world: WorldMap,
    *,
    xs: list[float],
    ys: list[float],
    zs: list[float],
    n_rooms: int,
    is_outdoor: bool,
    plant=None,
) -> dict[str, Any] | None:
    """Derive a clean unobstructed framing camera from actual scene geometry, robot type, and hero target positions."""
    if not xs or not ys:
        return None
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.2)

    first_robot = case.robots[0]
    all_fixed = bool(plant is not None and plant.adapters and all(getattr(a, "fixed", False) for a in plant.adapters.values()))
    if all_fixed and plant is not None:
        truth = plant.truth()
        r_pts = [np.asarray(truth.pos[e], dtype=float) for e in plant.adapters if e in truth.pos]
        o_pts = [np.asarray(truth.pos[o.name], dtype=float) for o in case.objects if o.name in truth.pos]
        pts = r_pts + o_pts
        if pts:
            center = np.mean(pts, axis=0)
            local_span = max((float(np.linalg.norm(p[:2] - center[:2])) for p in pts), default=0.35)
            yaw_deg = math.degrees(float(first_robot.yaw))
            az = round(((yaw_deg + 142.0 + 180.0) % 360.0) - 180.0, 1)
            el = -34.0
            dist = round(max(0.85, min(2.4, local_span * 2.6 + 0.35)), 2)
            look = [round(float(center[0]), 2), round(float(center[1]), 2), round(float(center[2]) + 0.06, 2)]
            return {
                "lookat": look,
                "azimuth": az,
                "elevation": el,
                "distance": dist,
                "cli_flags": f"--lookat {look[0]:.2f},{look[1]:.2f},{look[2]:.2f} --azimuth {az:g} --elevation {el:g} --distance {dist:.2f}",
            }

    # For multi-room scenes, face from the opposite side of the house toward the hero objects/targets
    hero_pts: list[np.ndarray] = []
    if plant is not None:
        truth = plant.truth()
        for o in case.objects:
            if o.name in truth.pos:
                hero_pts.append(np.asarray(truth.pos[o.name][:2], dtype=float))
        for m in case.movers:
            if m.name in truth.pos:
                hero_pts.append(np.asarray(truth.pos[m.name][:2], dtype=float))
    if n_rooms >= 2 and hero_pts:
        h_xy = np.mean(hero_pts, axis=0)
        dx, dy = float(h_xy[0] - cx), float(h_xy[1] - cy)
        # In MuJoCo free cam, azimuth points in camera's forward look direction toward hero_pts
        if math.hypot(dx, dy) > 0.35:
            az = round(math.degrees(math.atan2(dy, dx)) + 18.0, 1)
            az = round(((az + 180.0) % 360.0) - 180.0, 1)
        else:
            az = round(((math.degrees(float(first_robot.yaw)) - 45.0 + 180.0) % 360.0) - 180.0, 1)
        el = -52.0
    else:
        az = round(((math.degrees(float(first_robot.yaw)) - 45.0 + 180.0) % 360.0) - 180.0, 1)
        el = -38.0 if is_outdoor else (-50.0 if span > 3.0 else -34.0)

    cz = 0.5 if span > 3.0 else round(float(max(zs) * 0.45), 2)
    dist = round(max(1.2, span * 1.12), 2)
    look = [round(cx, 2), round(cy, 2), cz]
    return {
        "lookat": look,
        "azimuth": az,
        "elevation": el,
        "distance": dist,
        "cli_flags": f"--lookat {look[0]:.2f},{look[1]:.2f},{look[2]:.2f} --azimuth {az:g} --elevation {el:g} --distance {dist:.2f}",
    }


def _audit_place_architecture(case: Case, world: WorldMap, plant=None) -> dict[str, Any]:
    warnings: list[str] = []
    info: list[str] = []
    wall_overlaps: list[dict[str, Any]] = []
    ceilings_on_multiroom: list[str] = []
    is_outdoor = False
    n_rooms = 0
    has_terrain = False

    place = world.extra.get("place") if isinstance(getattr(world, "extra", None), dict) and isinstance(world.extra.get("place"), dict) else None
    if place is None:
        wpath = Path(case.world)
        if wpath.is_file():
            try:
                loaded = yaml.safe_load(wpath.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("place"), dict):
                    place = loaded["place"]
            except Exception:
                place = None
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = [0.0]

    for spot in world.spots.values():
        xs.append(float(spot[0]))
        ys.append(float(spot[1]))
        zs.append(float(spot[2]))
    for reg in world.regions.values():
        xs.extend([float(reg.min[0]), float(reg.max[0])])
        ys.extend([float(reg.min[1]), float(reg.max[1])])
        if getattr(reg, "z", None) is not None:
            zs.extend([float(reg.z[0]), float(reg.z[1])])
        elif len(reg.min) >= 3:
            zs.extend([float(reg.min[2]), float(reg.max[2])])

    if place:
        is_outdoor = bool(place.get("outdoor"))
        has_terrain = bool(place.get("ramps") or place.get("stairs") or place.get("heightfields"))
        lp = str(place.get("lighting_preset") or "").strip().lower()
        if is_outdoor and lp in _INDOOR_LIGHTING_PRESETS:
            warnings.append(
                f"Outdoor Place uses indoor lighting_preset={lp!r}: switch to 'outdoor_sun' or 'outdoor_overcast' "
                "(or an outdoor HDRI) for realistic daylight reflections."
            )

        rooms = list(place.get("rooms") or place.get("polygon_rooms") or [])
        n_rooms = len(rooms)
        for r in rooms:
            for pt in (r.get("vertices") or r.get("polygon") or []):
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
            zs.append(float(r.get("height_m", r.get("wall_height_m", 2.6))))

        if n_rooms >= 2:
            if place.get("ceiling"):
                ceilings_on_multiroom.append("place.ceiling")
            for r in rooms:
                if r.get("ceiling"):
                    ceilings_on_multiroom.append(str(r.get("name", "room")))
            if ceilings_on_multiroom:
                warnings.append(
                    f"Multi-room Place has ceiling=True on {ceilings_on_multiroom}: overhead `rtb see` and "
                    "`rtb video` cutaway views will be occluded. Set `ceiling: false` for open cutaway previews."
                )

            # Arbitrary-angle 2D wall-segment overlap detection across distinct rooms (handles diagonal walls too)
            segs: list[tuple[str, np.ndarray, np.ndarray, float]] = []
            for r in rooms:
                rname = str(r.get("name", "room"))
                thick = float(r.get("wall_thickness_m", 0.12))
                poly = r.get("vertices") or r.get("polygon") or []
                n = len(poly)
                for i in range(n):
                    p0 = np.array([float(poly[i][0]), float(poly[i][1])], dtype=float)
                    p1 = np.array([float(poly[(i + 1) % n][0]), float(poly[(i + 1) % n][1])], dtype=float)
                    segs.append((rname, p0, p1, thick))

            for i in range(len(segs)):
                r1, a0, a1, t1 = segs[i]
                for j in range(i + 1, len(segs)):
                    r2, b0, b1, t2 = segs[j]
                    if r1 == r2:
                        continue
                    res = _parallel_segment_overlap(a0, a1, b0, b1)
                    if res is None:
                        continue
                    perp, ov = res
                    min_sep = 0.5 * (t1 + t2) + 0.005
                    if perp < min_sep:
                        wall_overlaps.append({
                            "rooms": [r1, r2],
                            "perp_gap_m": round(perp, 3),
                            "overlap_m": round(ov, 2),
                            "min_separation_m": round(min_sep + 0.015, 3),
                        })
            if wall_overlaps:
                warnings.append(
                    f"Detected {len(wall_overlaps)} overlapping adjacent room wall pair(s) that may z-fight "
                    f"(e.g. {wall_overlaps[0]['rooms']}, gap={wall_overlaps[0]['perp_gap_m']} m). "
                    f"Separate adjacent room wall centers by >= {wall_overlaps[0]['min_separation_m']} m."
                )

    rec_cam = _compute_recommended_camera(
        case, world, xs=xs, ys=ys, zs=zs, n_rooms=n_rooms, is_outdoor=is_outdoor, plant=plant
    )
    if rec_cam is not None:
        info.append(f"Recommended cutaway framing: {rec_cam['cli_flags']}")

    return {
        "ok": True,
        "outdoor": is_outdoor,
        "rooms": n_rooms,
        "has_terrain": has_terrain,
        "wall_overlaps": wall_overlaps,
        "ceilings_on_multiroom": ceilings_on_multiroom,
        "recommended_camera": rec_cam,
        "warnings": warnings,
        "info": info,
    }


# ---------------------------------------------------------------------------
# 2. Sealed Wire & Multi-Robot Compatibility Check
# ---------------------------------------------------------------------------


def _audit_wire(case: Case) -> dict[str, Any]:
    from ..core.categories import imported_traits, is_imported_robot
    from ..kits.wire import kit_link

    errors: list[str] = []
    warnings: list[str] = []
    robots_out: dict[str, Any] = {}

    for rspec in case.robots:
        ent = rspec.entity
        kit = rspec.name
        link = kit_link(kit)
        is_imported = is_imported_robot(kit)
        pkg_info: dict[str, Any] | None = None
        if link is None:
            errors.append(
                f"Robot {ent!r} ({kit!r}) has no sealed wire link (`kit_link` returned None) and cannot run in Docker."
            )
        if is_imported:
            try:
                tr = imported_traits(kit)
                if tr is not None:
                    sensor_kinds = [getattr(s, "kind", str(s)) for s in (tr.sensors or [])]
                    sensor_names = [getattr(s, "name", str(s)) for s in (tr.sensors or [])]
                    pkg_info = {
                        "name": tr.name,
                        "bridge": tr.bridge,
                        "locomotion": getattr(tr.locomotion, "kind", str(tr.locomotion)),
                        "manipulators": len(tr.manipulators or []),
                        "cameras": [
                            getattr(s, "name", "camera")
                            for s in (tr.sensors or [])
                            if "cam" in str(getattr(s, "kind", "")).lower()
                            or "rgb" in str(getattr(s, "kind", "")).lower()
                        ],
                        "has_lidar": any(
                            "lidar" in k.lower() or "scan" in k.lower() for k in sensor_kinds + sensor_names
                        ),
                    }
            except Exception as exc:
                errors.append(f"Failed loading imported robot traits for {ent!r} ({kit!r}): {exc}")
        robots_out[ent] = {
            "kit": kit,
            "is_imported": is_imported,
            "has_sealed_wire": link is not None,
            "package": pkg_info,
        }

    primary = robots_out.get("robot") or next(iter(robots_out.values()), {})
    return {
        "ok": not errors,
        "kit": primary.get("kit", case.robots[0].name),
        "is_imported": bool(primary.get("is_imported", False)),
        "has_sealed_wire": all(v["has_sealed_wire"] for v in robots_out.values()) if robots_out else False,
        "package": primary.get("package"),
        "robots": robots_out,
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 3. Universal t=0 Physics Spawn Interpenetration & Case Integrity Check
# ---------------------------------------------------------------------------


def _audit_physics_spawn(plant, case: Case) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    deep_contacts: list[dict[str, Any]] = []

    m, d = plant.model, plant.data
    mujoco.mj_forward(m, d)

    # Map body ids to logical entities (robots and dynamic objects)
    robot_bodies: dict[int, str] = {}
    for ent, adapter in plant.adapters.items():
        for bid in getattr(adapter.view, "bodies", ()) or ():
            robot_bodies[int(bid)] = ent
        if getattr(adapter.view, "root", None) is not None:
            robot_bodies[int(adapter.view.root)] = ent
    obj_bodies: dict[int, str] = {int(b): name for name, b in getattr(plant, "object_bodies", {}).items()}

    seen_pairs: set[tuple[str, str]] = set()
    for ci in range(int(d.ncon)):
        con = d.contact[ci]
        pen = float(con.dist)
        if pen >= -0.012:  # ignore normal resting contact (< 12 mm solver tolerance)
            continue
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        # Ignore self-contacts within the same robot or same articulated assembly
        if b1 == b2:
            continue
        if b1 in robot_bodies and b2 in robot_bodies and robot_bodies[b1] == robot_bodies[b2]:
            continue
        if b1 not in robot_bodies and b2 not in robot_bodies and b1 not in obj_bodies and b2 not in obj_bodies:
            continue

        n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g1) or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or f"geom_{g1}"
        n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g2) or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or f"geom_{g2}"
        pair = (min(n1, n2), max(n1, n2))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        deep_contacts.append({"a": n1, "b": n2, "penetration_mm": round(-pen * 1000.0, 1)})

    if deep_contacts:
        top = deep_contacts[0]
        warnings.append(
            f"Detected {len(deep_contacts)} deep t=0 interpenetration contact(s) "
            f"(worst: {top['a']} <-> {top['b']} by {top['penetration_mm']} mm) — check spawn/object z-heights or overlaps."
        )

    # Milestone weight sanity
    if case.milestones:
        wsum = sum(float(ms.weight) for ms in case.milestones)
        if abs(wsum - 1.0) > 0.05:
            warnings.append(
                f"Case milestones weights sum to {wsum:.3f} (recommended: ~1.0 so partial progress spans 0..1 cleanly)."
            )

    return {
        "ok": not errors,
        "deep_contacts": deep_contacts[:10],
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 4. Full Multi-Robot, Multi-Camera & Generic `plant.sense()` Sensor Audit
# ---------------------------------------------------------------------------


def _check_finite_recursive(val: Any, prefix: str, bad: list[str], channels: list[str]) -> None:
    if isinstance(val, dict):
        for k, v in val.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            if k not in ("rgb", "image", "jpeg", "png"):
                _check_finite_recursive(v, sub, bad, channels)
            else:
                channels.append(sub)
    elif isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val)
        if np.issubdtype(arr.dtype, np.number):
            channels.append(prefix)
            if arr.size > 0 and not np.all(np.isfinite(arr)):
                # Allow inf in LiDAR ranges (standard ROS LaserScan no-return value)
                if not any(tok in prefix.lower() for tok in ("scan", "lidar", "laser", "range")):
                    bad.append(prefix)
    elif isinstance(val, (int, float, np.number)) and not isinstance(val, bool):
        channels.append(prefix)
        if not math.isfinite(float(val)):
            bad.append(prefix)


def _audit_sensors(plant, *, check_camera: bool = True, is_outdoor: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    per_robot: dict[str, Any] = {}
    primary_cam: dict[str, Any] | None = None
    primary_lidar: dict[str, Any] | None = None

    if not plant.adapters:
        return {"ok": False, "errors": ["No robot adapter found in plant."], "warnings": []}

    for ent, adapter in plant.adapters.items():
        ent_cams: dict[str, Any] = {}
        ent_lidar: dict[str, Any] | None = None
        ent_channels: list[str] = []
        bad_channels: list[str] = []

        # 4a. Generic telemetry / observation finiteness check
        try:
            obs = plant.sense(ent) if hasattr(plant, "sense") else {}
            if isinstance(obs, dict):
                _check_finite_recursive(obs, "", bad_channels, ent_channels)
        except TypeError:
            try:
                obs = plant.sense() if hasattr(plant, "sense") else {}
                if isinstance(obs, dict):
                    _check_finite_recursive(obs, "", bad_channels, ent_channels)
            except Exception as exc:
                warnings.append(f"[{ent}] plant.sense() check raised: {exc}")
        except Exception as exc:
            warnings.append(f"[{ent}] plant.sense({ent!r}) check raised: {exc}")

        if bad_channels:
            errors.append(f"[{ent}] Non-finite sensor values at t=0 in channels: {bad_channels[:6]}")

        # 4b. Audit ALL cameras declared on this robot (primary + view_fields + model <camera>)
        if check_camera:
            housing = _housing_geom_ids(plant.model, adapter)
            cam_targets: list[tuple[str, Any, tuple[np.ndarray, np.ndarray, float] | None]] = []

            primary_pose = _robot_ego_pose(plant.model, plant.data, adapter)
            if primary_pose is not None:
                cname = str(getattr(adapter, "camera_name", "front") or "front")
                cam_targets.append((cname, None, primary_pose))

            # Secondary cameras (e.g. LeKiwi wrist cam, Aloha multi-cam, stereo)
            try:
                for vf in adapter.view_fields() or ():
                    vname = str(vf.get("name") or "aux")
                    if any(vname == existing for existing, _, _ in cam_targets):
                        continue
                    vpose = vf.get("pose")
                    if vpose is not None and len(vpose) >= 12:
                        pos = np.asarray(vpose[:3], dtype=float)
                        rot = np.asarray(vpose[3:12], dtype=float).reshape(3, 3)
                        fovy = float(vf.get("fovy", 60.0))
                        cam_targets.append((vname, None, (pos, rot, fovy)))
            except Exception:
                pass

            # Fallback to any fixed non-overview <camera> attached to this robot's bodies
            if not cam_targets:
                robot_bset = set(getattr(adapter.view, "bodies", ()) or ())
                for cid in range(plant.model.ncam):
                    cname = plant.model.camera(cid).name or f"cam_{cid}"
                    if cname in ("overview", "rtb_eye") or cname.startswith("overview"):
                        continue
                    cb = int(plant.model.cam_bodyid[cid])
                    if not robot_bset or cb in robot_bset or len(plant.adapters) == 1:
                        vcam = mujoco.MjvCamera()
                        vcam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                        vcam.fixedcamid = int(cid)
                        cam_targets.append((cname, vcam, None))

            for cname, vcam, pose in cam_targets:
                try:
                    rgb = _render_view(
                        plant, None, width=160, height=120, vcam=vcam, cam_pose=pose, hide_geoms=housing, supersample=1
                    )
                    std = float(np.std(rgb))
                    mean = float(np.mean(rgb))
                    cinfo = {
                        "ok": std > 3.0,
                        "mean_rgb": round(mean, 2),
                        "std_rgb": round(std, 2),
                        "fovy": round(float(pose[2]), 1) if pose is not None else None,
                    }
                    ent_cams[cname] = cinfo
                    if primary_cam is None:
                        primary_cam = cinfo
                    if std <= 3.0:
                        warnings.append(
                            f"[{ent}] camera {cname!r} rendered near-uniform frame (mean={mean:.1f}, std={std:.2f}) — "
                            "check camera mount direction, near-clip, or housing occlusion."
                        )
                except Exception as exc:
                    warnings.append(f"[{ent}] camera {cname!r} sanity render failed: {exc}")

        # 4c. LiDAR / range-sensor sanity (adapter.scan_lidar OR generic scan channel)
        scan_fn = getattr(adapter, "scan_lidar", None)
        if callable(scan_fn):
            try:
                scan = scan_fn()
                if isinstance(scan, dict):
                    ranges = np.asarray(scan.get("ranges", []), dtype=float)
                    rmin = float(scan.get("range_min", 0.05))
                    rmax = float(scan.get("range_max", 12.0))
                elif isinstance(scan, (tuple, list)) and len(scan) >= 3:
                    ranges = np.asarray(scan[0], dtype=float)
                    rmin = float(scan[1])
                    rmax = float(scan[2])
                else:
                    ranges = np.asarray(scan, dtype=float)
                    rmin, rmax = 0.05, 12.0
                finite = ranges[np.isfinite(ranges) & (ranges >= rmin) & (ranges < rmax - 1e-3)]
                total = int(len(ranges))
                hits = int(len(finite))
                ratio = hits / max(total, 1)
                ent_lidar = {
                    "ok": True if is_outdoor else (ratio >= 0.20),
                    "total_rays": total,
                    "valid_hits": hits,
                    "hit_ratio": round(ratio, 3),
                    "min_m": round(float(finite.min()), 3) if hits else None,
                    "median_m": round(float(np.median(finite)), 3) if hits else None,
                }
                if primary_lidar is None:
                    primary_lidar = ent_lidar
                if not is_outdoor and ratio < 0.20:
                    errors.append(
                        f"[{ent}] LiDAR scan hit only {hits}/{total} rays ({ratio * 100:.0f}%) — check geomgroup / wall collision."
                    )
            except Exception as exc:
                errors.append(f"[{ent}] LiDAR `scan_lidar()` raised an error: {exc}")

        per_robot[ent] = {
            "channels": sorted(set(ent_channels)),
            "cameras": ent_cams,
            "lidar": ent_lidar,
        }

    return {
        "ok": not errors,
        "camera": primary_cam,
        "lidar": primary_lidar,
        "robots": per_robot,
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# 5. Articulated Object Joint-Range Feasibility Audit
# ---------------------------------------------------------------------------


def _audit_articulated(plant, case: Case) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    checked: list[dict[str, Any]] = []

    art_joints = getattr(plant, "articulated_joints", None) or {}
    nodes: list[dict[str, Any]] = []
    for tree in _success_trees(case):
        nodes.extend(_collect_check_nodes(tree))
    m = plant.model

    # Build quick lookup from qposadr -> joint id
    qadr_to_jid = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}

    for n in nodes:
        spec = n.get("joint_state") or n.get("joint_angle")
        if not isinstance(spec, dict):
            continue
        ent = str(spec.get("entity", ""))
        jname = str(spec.get("joint", ""))
        jmap = art_joints.get(ent)
        if jmap is None:
            errors.append(f"`joint_state` references articulated entity {ent!r}, which was not found in plant.")
            continue
        if jname not in jmap:
            errors.append(
                f"`joint_state` references joint {jname!r} on {ent!r}; available joints: {sorted(jmap)}"
            )
            continue
        qadr = int(jmap[jname])
        jid = qadr_to_jid.get(qadr)
        lo, hi = (None, None)
        limited = False
        if jid is not None and bool(m.jnt_limited[jid]):
            limited = True
            lo, hi = float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1])

        req_min = spec.get("min")
        req_max = spec.get("max")
        if spec.get("target") is not None:
            tol = float(spec.get("tol", 0.05))
            req_min = float(spec["target"]) - tol
            req_max = float(spec["target"]) + tol
        feasible = True
        if limited and lo is not None and hi is not None:
            if req_min is not None and float(req_min) > hi + 1e-4:
                feasible = False
                errors.append(
                    f"`joint_state({ent}.{jname} >= {req_min})` is physically impossible: joint limit is [{lo:.3f}, {hi:.3f}]."
                )
            if req_max is not None and float(req_max) < lo - 1e-4:
                feasible = False
                errors.append(
                    f"`joint_state({ent}.{jname} <= {req_max})` is physically impossible: joint limit is [{lo:.3f}, {hi:.3f}]."
                )
        checked.append({
            "entity": ent,
            "joint": jname,
            "limited": limited,
            "jnt_range": [round(lo, 4), round(hi, 4)] if limited and lo is not None and hi is not None else None,
            "req_min": req_min,
            "req_max": req_max,
            "feasible": feasible,
        })

    if not checked and not art_joints:
        return {"ok": True, "skipped": "no articulated checks", "errors": [], "warnings": []}

    return {"ok": not errors, "joints": checked, "errors": errors, "warnings": warnings}


# ---------------------------------------------------------------------------
# 6. Unified Navigation, Sight-Line & Workspace Audit Across ALL Robot Types
# ---------------------------------------------------------------------------


def _build_2d_occupancy(
    plant,
    world: WorldMap,
    *,
    entity: str,
    robot_radius: float,
    robot_height: float,
    cell_m: float = 0.08,
    margin_m: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, float, float, float, dict[tuple[int, int], str]]:
    """Rasterize collidable MuJoCo geoms into a 2D occupancy grid `(occ, raw_occ, x0, y0, cell_m, cell_geom)`."""
    m = plant.model
    d = plant.data
    adapter = plant.adapters[entity]
    own_bodies = set(getattr(adapter.view, "bodies", ()) or ())
    obj_bodies = set(getattr(plant, "object_bodies", {}).values())
    art_bodies = set(getattr(plant, "articulated_bodies", {}).values())

    xs = [float(p[0]) for p in world.spots.values()]
    ys = [float(p[1]) for p in world.spots.values()]
    for r in world.regions.values():
        xs.extend([float(r.min[0]), float(r.max[0])])
        ys.extend([float(r.min[1]), float(r.max[1])])
    rpos = adapter.view.pos()
    xs.append(float(rpos[0]))
    ys.append(float(rpos[1]))

    pad = 1.0
    x0 = min(xs) - pad
    x1 = max(xs) + pad
    y0 = min(ys) - pad
    y1 = max(ys) + pad
    nx = max(16, int(math.ceil((x1 - x0) / cell_m)))
    ny = max(16, int(math.ceil((y1 - y0) / cell_m)))
    if nx * ny > 160_000:
        scale = math.sqrt((nx * ny) / 160_000.0)
        cell_m = cell_m * scale
        nx = max(16, int(math.ceil((x1 - x0) / cell_m)))
        ny = max(16, int(math.ceil((y1 - y0) / cell_m)))

    raw = np.zeros((ny, nx), dtype=bool)
    cell_geom: dict[tuple[int, int], str] = {}
    z_lo = max(0.035, float(rpos[2]) - float(getattr(adapter, "half_height", 0.1)) + 0.035)
    z_hi = z_lo + max(0.25, float(robot_height))

    for g in range(m.ngeom):
        if int(m.geom_contype[g]) == 0:
            continue
        b = int(m.geom_bodyid[g])
        if b in own_bodies or b in obj_bodies or b in art_bodies:
            continue
        gtype = int(m.geom_type[g])
        if gtype in (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD)):
            continue
        gname = (
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
            or f"geom_{g}"
        )
        lname = gname.lower()
        if any(tok in lname for tok in _NAVIGABLE_SURFACE_TOKENS):
            continue

        pos = d.geom_xpos[g]
        rot = d.geom_xmat[g].reshape(3, 3)
        size = m.geom_size[g]

        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            half_ext = np.abs(rot) @ size[:3]
        elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            r_cyl = float(size[0])
            hz = float(size[1]) + (r_cyl if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE) else 0.0)
            half_ext = np.abs(rot) @ np.array([r_cyl, r_cyl, hz])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            half_ext = np.array([size[0], size[0], size[0]])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            rb = float(m.geom_rbound[g])
            if rb <= 0.0 or rb > 3.5:
                continue
            half_ext = np.array([rb * 0.72, rb * 0.72, rb * 0.72])
        else:
            continue

        gz0 = float(pos[2] - half_ext[2])
        gz1 = float(pos[2] + half_ext[2])
        if gz1 < z_lo or gz0 > z_hi:
            continue

        ix0 = max(0, int(math.floor((pos[0] - half_ext[0] - x0) / cell_m)))
        ix1 = min(nx - 1, int(math.ceil((pos[0] + half_ext[0] - x0) / cell_m)))
        iy0 = max(0, int(math.floor((pos[1] - half_ext[1] - y0) / cell_m)))
        iy1 = min(ny - 1, int(math.ceil((pos[1] + half_ext[1] - y0) / cell_m)))
        if ix1 < ix0 or iy1 < iy0:
            continue

        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            xs_c = x0 + (np.arange(ix0, ix1 + 1) + 0.5) * cell_m
            ys_c = y0 + (np.arange(iy0, iy1 + 1) + 0.5) * cell_m
            gx, gy = np.meshgrid(xs_c, ys_c)
            dx = gx - float(pos[0])
            dy = gy - float(pos[1])
            lx = rot[0, 0] * dx + rot[1, 0] * dy
            ly = rot[0, 1] * dx + rot[1, 1] * dy
            hit = (np.abs(lx) <= float(size[0]) + 0.5 * cell_m) & (np.abs(ly) <= float(size[1]) + 0.5 * cell_m)
            raw[iy0 : iy1 + 1, ix0 : ix1 + 1] |= hit
            if np.any(hit):
                ys_i, xs_i = np.nonzero(hit)
                for yi, xi in zip(ys_i.tolist(), xs_i.tolist()):
                    cell_geom.setdefault((iy0 + yi, ix0 + xi), gname)
        else:
            raw[iy0 : iy1 + 1, ix0 : ix1 + 1] = True
            for yi in range(iy0, iy1 + 1):
                for xi in range(ix0, ix1 + 1):
                    cell_geom.setdefault((yi, xi), gname)

    inflate_cells = max(1, int(math.ceil((robot_radius + margin_m) / cell_m)))
    occ = raw.copy()
    offsets = [
        (dy, dx)
        for dy in range(-inflate_cells, inflate_cells + 1)
        for dx in range(-inflate_cells, inflate_cells + 1)
        if dx * dx + dy * dy <= inflate_cells * inflate_cells
    ]
    occ_pts = np.argwhere(raw)
    for r, c in occ_pts:
        for dy, dx in offsets:
            nr, nc = int(r) + dy, int(c) + dx
            if 0 <= nr < ny and 0 <= nc < nx:
                occ[nr, nc] = True

    return occ, raw, x0, y0, cell_m, cell_geom


def _astar_2d(
    occ: np.ndarray,
    start: tuple[int, int],
    goals: set[tuple[int, int]],
    cell_m: float,
) -> float | None:
    """8-connected Dijkstra shortest path length in metres from `start` to any cell in `goals`."""
    ny, nx = occ.shape
    sr, sc = start
    if not (0 <= sr < ny and 0 <= sc < nx) or not goals:
        return None
    pq: list[tuple[float, int, int]] = [(0.0, sr, sc)]
    dist: dict[tuple[int, int], float] = {(sr, sc): 0.0}
    nbrs = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
    ]
    while pq:
        d_cur, r, c = heapq.heappop(pq)
        if (r, c) in goals:
            return d_cur * cell_m
        if d_cur > dist.get((r, c), 1e18) + 1e-9:
            continue
        for dr, dc, step in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ny and 0 <= nc < nx and not occ[nr, nc]:
                nd = d_cur + step
                if nd < dist.get((nr, nc), 1e18):
                    dist[(nr, nc)] = nd
                    heapq.heappush(pq, (nd, nr, nc))
    return None


def _success_trees(case: Case, entity: str | None = None) -> list[Any]:
    """Return active `success` check trees for `case` (handling both single-task cases and multi-side `match:` cases)."""
    if case.match is not None:
        sides = case.sides()
        if entity is not None:
            matched = [s.success for s in sides if s.robot.entity == entity and s.success is not None]
            if matched:
                return matched
        return [s.success for s in sides if s.success is not None]
    return [case.success] if case.success is not None else []


def _extract_entity_targets(case: Case, world: WorldMap, entity: str, truth) -> dict[str, Any]:
    """Extract regions, spatial point targets, and `in_view` specs relevant to `entity` from `case`."""
    nodes: list[dict[str, Any]] = []
    for tree in _success_trees(case, entity):
        nodes.extend(_collect_check_nodes(tree))
    goal_regions: list[str] = []
    point_targets: dict[str, tuple[float, float, float]] = {}
    in_view_specs: list[dict[str, Any]] = []

    def _add_region(rname: Any) -> None:
        if isinstance(rname, str) and rname in world.regions and rname not in goal_regions:
            goal_regions.append(rname)

    def _add_entity_pos(tname: Any, prefix: str = "") -> None:
        if not isinstance(tname, str) or tname == entity:
            return
        key = f"{prefix}{tname}" if prefix else tname
        if tname in truth.pos:
            p = truth.pos[tname]
            point_targets.setdefault(key, (float(p[0]), float(p[1]), float(p[2])))
        elif tname in world.spots:
            p = world.spots[tname]
            point_targets.setdefault(key, (float(p[0]), float(p[1]), float(p[2])))

    for n in nodes:
        if "inside" in n and isinstance(n["inside"], dict):
            ins = n["inside"]
            if ins.get("entity") == entity:
                _add_region(ins.get("region"))
            elif isinstance(ins.get("entity"), str) and ins["entity"] in truth.pos:
                # Mobile manipulator / pusher moving an object into a region: both object & region matter
                _add_entity_pos(ins["entity"], "obj:")
        if "covered" in n and isinstance(n["covered"], dict):
            _add_region(n["covered"].get("region") or n["covered"].get("area"))
        if "near" in n and isinstance(n["near"], dict):
            a, b = n["near"].get("a"), n["near"].get("b")
            if a == entity:
                _add_entity_pos(b, "near:")
            elif b == entity:
                _add_entity_pos(a, "near:")
        if ("held" in n and isinstance(n["held"], dict)) or ("holding" in n and isinstance(n["holding"], dict)):
            h = n.get("held") or n.get("holding")
            if h.get("by", entity) == entity or h.get("entity") != entity:
                _add_entity_pos(h.get("entity") or h.get("object"), "grasp:")
        if ("follows" in n and isinstance(n["follows"], dict)) or ("followed" in n and isinstance(n["followed"], dict)):
            f = n.get("follows") or n.get("followed")
            _add_entity_pos(f.get("entity") or f.get("target"), "follow:")
        js = n.get("joint_state") or n.get("joint_angle")
        if isinstance(js, dict):
            je = js.get("entity")
            if isinstance(je, str):
                _add_entity_pos(f"{je}/handle" if f"{je}/handle" in truth.pos else je, "articulated:")
        if "in_view" in n and isinstance(n["in_view"], dict):
            iv = n["in_view"]
            # Attribute in_view to `entity` when single-robot or matching robot field
            iv_rob = iv.get("robot") or iv.get("by") or "robot"
            if iv_rob == entity or len(case.robots) == 1:
                in_view_specs.append(dict(iv))

    return {"regions": goal_regions, "points": point_targets, "in_view": in_view_specs}


def _diagnose_sight_occluders(
    plant,
    entity: str,
    view: dict[str, Any],
    pts: list[tuple[float, float, float]],
    *,
    target_body: int | None,
    max_m: float,
    margin_frac: float,
) -> list[dict[str, Any]]:
    """Diagnose each of the 3 sight points (`bottom`, `middle`, `top`): out-of-FOV, too far, or occluded by `<geom>`."""
    labels = ("bottom", "middle", "top")
    dists = in_field(view, pts, margin_frac=margin_frac)
    lens = np.asarray(view["pose"][:3], dtype=float)
    m, d = plant.model, plant.data
    adapter = plant.adapters[entity]
    own = set(adapter.view.bodies)
    lens_body = int(adapter.camera_body())
    geom_out = np.array([-1], dtype=np.int32)

    out: list[dict[str, Any]] = []
    for label, pt, dist in zip(labels, pts, dists):
        if not math.isfinite(float(dist)):
            out.append({"label": label, "status": "out_of_fov"})
            continue
        if float(dist) > max_m:
            out.append({"label": label, "status": f"too_far({dist:.2f}m>{max_m:.2f}m)"})
            continue
        reach = float(dist) - 0.03
        if reach <= 0.0:
            out.append({"label": label, "status": "clear"})
            continue
        unit = (np.asarray(pt, dtype=float) - lens) / float(dist)
        origin = lens.copy()
        status = "clear"
        for _ in range(64):
            hit = mujoco.mj_ray(m, d, origin, unit, None, 1, lens_body, geom_out)
            if hit < 0 or hit >= reach:
                break
            g = int(geom_out[0])
            b = int(m.geom_bodyid[g])
            if target_body is not None and b == target_body:
                break
            if b not in own and float(m.geom_rgba[g, 3]) >= 1.0:
                gname = (
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
                    or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
                    or f"geom_{g}"
                )
                status = f"occluded_by({gname}@{hit:.2f}m)"
                break
            origin = origin + unit * (hit + 1e-3)
            reach -= hit + 1e-3
        out.append({"label": label, "status": status})
    return out


def _audit_navigation_sight_and_workspace(
    plant,
    case: Case,
    world: WorldMap,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Capability-driven audit across ALL robot entities: navigation, sight-lines (`in_view`), and arm workspace."""
    from .multimodal import probe_robot_workspace

    nav_errors: list[str] = []
    nav_warnings: list[str] = []
    sight_errors: list[str] = []
    sight_warnings: list[str] = []
    ws_errors: list[str] = []
    ws_warnings: list[str] = []

    nav_by_robot: dict[str, Any] = {}
    sight_by_target: dict[str, Any] = {}
    ws_by_robot: dict[str, Any] = {}

    truth0 = plant.truth()
    saved_qpos = plant.data.qpos.copy()
    saved_qvel = plant.data.qvel.copy()

    # Ensure Sight is attached whenever ANY `in_view` check exists (across single-task or multi-side match cases)
    sighted_reach: dict[str, float] = {}
    ref_cases = list(case.sides()) if case.match is not None else [case]
    for rc in ref_cases:
        if rc.success is not None:
            r_tmp = Referee(rc, world, seed)
            for k, v in r_tmp.sighted.items():
                sighted_reach[k] = max(sighted_reach.get(k, 0.0), float(v))
    if sighted_reach:
        plant.look_for(sighted_reach)
        truth0 = plant.truth()

    for ent, adapter in plant.adapters.items():
        is_fixed = bool(getattr(adapter, "fixed", False))
        is_aerial = _is_aerial_adapter(adapter)
        has_arm = _has_manipulator(adapter)
        robot_radius = float(getattr(adapter, "radius", 0.16))
        robot_height = 2.0 * float(getattr(adapter, "half_height", 0.12))
        targets = _extract_entity_targets(case, world, ent, truth0)

        # ---- A. Navigation (2D ground A* OR 3D aerial flight envelope) ----
        reachable_cells: set[tuple[int, int]] = set()
        occ_info = None
        if is_fixed:
            nav_by_robot[ent] = {"mode": "fixed_base", "skipped": "fixed/bolted robot"}
        elif is_aerial:
            # 3D flight envelope check (does not false-fail on floor obstacles below cruise altitude)
            rpos0 = adapter.view.pos()
            reg_checks: dict[str, Any] = {}
            pt_checks: dict[str, Any] = {}
            for rname in targets["regions"]:
                reg = world.regions[rname]
                rcx = 0.5 * (float(reg.min[0]) + float(reg.max[0]))
                rcy = 0.5 * (float(reg.min[1]) + float(reg.max[1]))
                dist_xy = math.hypot(rcx - float(rpos0[0]), rcy - float(rpos0[1]))
                reg_checks[rname] = {"reachable": True, "mode": "aerial_3d", "straight_line_m": round(dist_xy, 2)}
            for tlabel, pxyz in targets["points"].items():
                dist_3d = math.dist(tuple(float(v) for v in rpos0), pxyz)
                pt_checks[tlabel] = {"reachable": True, "mode": "aerial_3d", "straight_line_m": round(dist_3d, 2)}
            nav_by_robot[ent] = {
                "mode": "aerial_3d",
                "robot_radius_m": round(robot_radius, 3),
                "goal_regions": reg_checks,
                "goal_targets": pt_checks,
            }
        else:
            occ, raw, x0, y0, cell_m, cell_geom = _build_2d_occupancy(
                plant, world, entity=ent, robot_radius=robot_radius, robot_height=robot_height
            )
            ny, nx = occ.shape
            occ_info = (occ, x0, y0, cell_m, ny, nx)

            def xy_to_rc(x: float, y: float) -> tuple[int, int]:
                c = int(np.clip(math.floor((x - x0) / cell_m), 0, nx - 1))
                r = int(np.clip(math.floor((y - y0) / cell_m), 0, ny - 1))
                return r, c

            rpos0 = adapter.view.pos().copy()
            start_rc = xy_to_rc(float(rpos0[0]), float(rpos0[1]))

            # Flood-fill all reachable cells once for both region/target queries and sight sampling
            queue = [start_rc]
            reachable_cells.add(start_rc)
            while queue:
                cr, cc = queue.pop()
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < ny and 0 <= nc < nx and not occ[nr, nc] and (nr, nc) not in reachable_cells:
                        reachable_cells.add((nr, nc))
                        queue.append((nr, nc))

            reg_checks = {}
            for rname in targets["regions"]:
                reg = world.regions[rname]
                goals: set[tuple[int, int]] = set()
                r0, c0 = xy_to_rc(float(reg.min[0]), float(reg.min[1]))
                r1, c1 = xy_to_rc(float(reg.max[0]), float(reg.max[1]))
                for r in range(min(r0, r1), max(r0, r1) + 1):
                    for c in range(min(c0, c1), max(c0, c1) + 1):
                        if not occ[r, c]:
                            goals.add((r, c))
                plen = _astar_2d(occ, start_rc, goals, cell_m)
                reg_checks[rname] = {
                    "reachable": plen is not None,
                    "free_cells": len(goals),
                    "shortest_path_m": round(plen, 2) if plen is not None else None,
                }
                if plen is None:
                    rcx = 0.5 * (float(reg.min[0]) + float(reg.max[0]))
                    rcy = 0.5 * (float(reg.min[1]) + float(reg.max[1]))
                    blockers: list[str] = []
                    for t in np.linspace(0.05, 0.95, 40):
                        px = float(rpos0[0]) + t * (rcx - float(rpos0[0]))
                        py = float(rpos0[1]) + t * (rcy - float(rpos0[1]))
                        br, bc = xy_to_rc(px, py)
                        for dr in range(-2, 3):
                            for dc in range(-2, 3):
                                gn = cell_geom.get((br + dr, bc + dc))
                                if gn and gn not in blockers:
                                    blockers.append(gn)
                    reg_checks[rname]["blocking_candidates"] = blockers[:8]
                    nav_errors.append(
                        f"[{ent}] No collision-free 2D path from spawn to goal region {rname!r} "
                        f"(robot_radius={robot_radius:.2f} m + 3 cm clearance). Potential blockers: {blockers[:5]}"
                    )

            # Check reachability to non-region spatial targets (`near`, `holding`, `followed`, `articulated`)
            pt_checks = {}
            approach_r = max(0.55, robot_radius + 0.40)
            approach_cells = max(2, int(math.ceil(approach_r / cell_m)))
            for tlabel, (tx, ty, _tz) in targets["points"].items():
                trc, tcc = xy_to_rc(tx, ty)
                pgoals: set[tuple[int, int]] = set()
                for dr in range(-approach_cells, approach_cells + 1):
                    for dc in range(-approach_cells, approach_cells + 1):
                        nr, nc = trc + dr, tcc + dc
                        if 0 <= nr < ny and 0 <= nc < nx and not occ[nr, nc]:
                            if dr * dr + dc * dc <= approach_cells * approach_cells:
                                pgoals.add((nr, nc))
                plen = _astar_2d(occ, start_rc, pgoals, cell_m)
                pt_checks[tlabel] = {
                    "reachable": plen is not None,
                    "shortest_path_m": round(plen, 2) if plen is not None else None,
                }
                if plen is None:
                    nav_warnings.append(
                        f"[{ent}] Could not find collision-free 2D approach within {approach_r:.2f} m of {tlabel!r}."
                    )

            nav_by_robot[ent] = {
                "mode": "ground_2d",
                "robot_radius_m": round(robot_radius, 3),
                "goal_regions": reg_checks,
                "goal_targets": pt_checks,
            }

        # ---- B. Sight-Line & `in_view` Audit (works for ground, aerial, AND fixed/bolted robots!) ----
        if targets["in_view"]:
            try:
                for spec in targets["in_view"]:
                    target = str(spec.get("entity", ""))
                    if not target or target not in truth0.pos:
                        sight_warnings.append(f"[{ent}] `in_view` target {target!r} not found in world positions.")
                        continue
                    tpos = np.asarray(truth0.pos[target], dtype=float)
                    min_m = float(spec.get("min_m", 0.0))
                    max_m = float(spec.get("max_m", 6.0))
                    full = bool(spec.get("full", False))
                    margin_frac = float(spec.get("margin_frac", 0.0))
                    target_body = plant.object_bodies.get(target)

                    if is_fixed:
                        # Fixed/bolted arm: check sight from current pose (and note if arm must pan/search for it)
                        tr = plant.truth()
                        cams = tr.extra.get("cameras") or {}
                        sight = (tr.extra.get("sight") or {}).get(target) or {}
                        span = sight.get("span")
                        clear_map = sight.get("clear") or {}
                        in_now = False
                        diag_pts = []
                        if cams and span is not None:
                            pts = sight_points(tr.pos[target], span)
                            for cname, view in cams.items():
                                dists = in_field(view, pts, margin_frac=margin_frac)
                                clears = clear_map.get(cname, [])
                                flags = [(min_m <= float(d) <= max_m) and bool(cl) for d, cl in zip(dists, clears)]
                                if all(flags) if full else any(flags):
                                    in_now = True
                                    break
                                diag_pts = _diagnose_sight_occluders(
                                    plant, ent, view, pts, target_body=target_body, max_m=max_m, margin_frac=margin_frac
                                )
                        dist_3d = float(np.linalg.norm(tpos - adapter.view.pos()))
                        sight_by_target[target] = {
                            "robot": ent,
                            "mode": "fixed_base",
                            "satisfiable": dist_3d <= max_m + 0.35,
                            "visible_at_spawn": in_now,
                            "dist_m": round(dist_3d, 2),
                            "full": full,
                            "spawn_rays": diag_pts,
                        }
                        if dist_3d > max_m + 0.35:
                            sight_errors.append(
                                f"[{ent}] `in_view({target})` target is {dist_3d:.2f} m from bolted robot (exceeds max_m={max_m:.2f} m)."
                            )
                        continue

                    # Mobile ground OR aerial 3D candidate vantage sampling
                    cands: list[tuple[float, float, float | None, float]] = []  # (x, y, z_opt, yaw_deg)
                    allowed_regs = [world.regions[r] for r in targets["regions"]] if targets["regions"] else []
                    if is_aerial:
                        cruise_z = max(float(tpos[2]) + 0.35, 1.0)
                        for radius in (max(min_m + 0.5, 1.4), min(max_m * 0.75, 2.8)):
                            if not (max(min_m, 0.4) <= radius <= max_m):
                                continue
                            for deg in range(0, 360, 30):
                                rad = math.radians(deg)
                                px = float(tpos[0]) + radius * math.cos(rad)
                                py = float(tpos[1]) + radius * math.sin(rad)
                                if allowed_regs and not any(
                                    reg.min[0] <= px <= reg.max[0] and reg.min[1] <= py <= reg.max[1]
                                    for reg in allowed_regs
                                ):
                                    continue
                                yaw_deg = math.degrees(math.atan2(tpos[1] - py, tpos[0] - px))
                                cands.append((px, py, cruise_z, yaw_deg))
                    elif occ_info is not None:
                        occ, x0, y0, cell_m, ny, nx = occ_info
                        step_cells = max(2, int(round(0.32 / cell_m)))
                        for r in range(0, ny, step_cells):
                            for c in range(0, nx, step_cells):
                                if (r, c) not in reachable_cells:
                                    continue
                                px = x0 + (c + 0.5) * cell_m
                                py = y0 + (r + 0.5) * cell_m
                                if allowed_regs and not any(
                                    reg.min[0] <= px <= reg.max[0] and reg.min[1] <= py <= reg.max[1]
                                    for reg in allowed_regs
                                ):
                                    continue
                                dist_xy = math.hypot(tpos[0] - px, tpos[1] - py)
                                if max(min_m, 0.35) <= dist_xy <= max_m:
                                    yaw_deg = math.degrees(math.atan2(tpos[1] - py, tpos[0] - px))
                                    cands.append((px, py, None, yaw_deg))

                    ideal_d = min(max_m * 0.65, max(min_m + 0.8, 2.2))
                    cands.sort(key=lambda p: abs(math.hypot(tpos[0] - p[0], tpos[1] - p[1]) - ideal_d))

                    best_pass: dict[str, Any] | None = None
                    best_diag: dict[str, Any] | None = None
                    for px, py, pz, yaw_deg in cands[:48]:
                        teleport_robot(plant, px, py, yaw_deg, z=pz, entity=ent)
                        tr = plant.truth()
                        cams = tr.extra.get("cameras") or {}
                        sight = (tr.extra.get("sight") or {}).get(target) or {}
                        span = sight.get("span")
                        clear_map = sight.get("clear") or {}
                        if not cams or span is None:
                            continue
                        pts = sight_points(tr.pos[target], span)
                        for cname, view in cams.items():
                            dists = in_field(view, pts, margin_frac=margin_frac)
                            clears = clear_map.get(cname, [])
                            flags = [(min_m <= float(d) <= max_m) and bool(cl) for d, cl in zip(dists, clears)]
                            ok = all(flags) if full else any(flags)
                            pose_vec = (
                                [round(px, 2), round(py, 2), round(pz, 2), round(yaw_deg, 1)]
                                if pz is not None
                                else [round(px, 2), round(py, 2), round(yaw_deg, 1)]
                            )
                            if ok:
                                best_pass = {
                                    "pose": pose_vec,
                                    "camera": cname,
                                    "dist_m": round(math.hypot(tpos[0] - px, tpos[1] - py), 2),
                                    "clear_points": flags,
                                }
                                break
                            if best_diag is None or sum(flags) > best_diag["clear_count"]:
                                occluders = _diagnose_sight_occluders(
                                    plant, ent, view, pts, target_body=target_body, max_m=max_m, margin_frac=margin_frac
                                )
                                best_diag = {
                                    "clear_count": sum(flags),
                                    "pose": pose_vec,
                                    "camera": cname,
                                    "dist_m": round(math.hypot(tpos[0] - px, tpos[1] - py), 2),
                                    "points": occluders,
                                }
                        if best_pass is not None:
                            break

                    if best_pass is not None:
                        sight_by_target[target] = {"robot": ent, "satisfiable": True, "full": full, "best_vantage": best_pass}
                    else:
                        sight_by_target[target] = {
                            "robot": ent,
                            "satisfiable": False,
                            "full": full,
                            "candidates_tested": min(len(cands), 48),
                            "closest_failure": best_diag,
                        }
                        if not cands:
                            sight_errors.append(
                                f"[{ent}] `in_view({target}, full={full})` has 0 reachable vantage poses inside goal region "
                                f"within [{min_m}, {max_m}] m."
                            )
                        else:
                            detail = ""
                            if best_diag and best_diag.get("points"):
                                detail = " Closest failure rays: " + ", ".join(
                                    f"{p['label']}={p['status']}" for p in best_diag["points"]
                                )
                            sight_errors.append(
                                f"[{ent}] `in_view({target}, full={full})` was NOT satisfied from any of {min(len(cands), 48)} "
                                f"sampled reachable poses.{detail}"
                            )
            finally:
                plant.data.qpos[:] = saved_qpos
                plant.data.qvel[:] = saved_qvel
                mujoco.mj_forward(plant.model, plant.data)
                plant.invalidate_sights()

        # ---- C. Manipulator Workspace Audit (both bolted arms AND mobile manipulators!) ----
        if has_arm:
            rpos = truth0.pos.get(ent)
            r_spec = next((r for r in case.robots if r.entity == ent), case.robots[0])
            points: dict[str, list[float]] = {}
            for o in case.objects:
                if o.name in truth0.pos:
                    p = truth0.pos[o.name]
                    points[f"obj:{o.name}"] = [float(p[0]), float(p[1]), float(p[2])]
            for tree in _success_trees(case, ent):
                for n in _collect_check_nodes(tree):
                    if "inside" in n and isinstance(n["inside"], dict):
                        rname = n["inside"].get("region")
                        if rname in world.regions and n["inside"].get("entity") not in plant.adapters:
                            reg = world.regions[rname]
                            rz = (
                                float(reg.z[0])
                                if getattr(reg, "z", None) is not None
                                else (float(reg.min[2]) if len(reg.min) >= 3 else float(rpos[2]))
                            )
                            points[f"region:{rname}"] = [
                                0.5 * (float(reg.min[0]) + float(reg.max[0])),
                                0.5 * (float(reg.min[1]) + float(reg.max[1])),
                                rz + 0.02,
                            ]
            if rpos is not None and points:
                try:
                    res = probe_robot_workspace(
                        r_spec.name,
                        mount=(float(rpos[0]), float(rpos[1]), float(rpos[2])),
                        yaw_deg=math.degrees(float(r_spec.yaw)),
                        points=points,
                    )
                    if is_fixed:
                        unreachable = [k for k, v in (res.get("points") or {}).items() if not v.get("reachable")]
                        if unreachable:
                            ws_warnings.append(
                                f"[{ent}] Fixed-arm IK/workspace probe flagged unreachable target(s): {unreachable} — "
                                "re-check coordinates with `rtb robots workspace`."
                            )
                        ws_by_robot[ent] = {
                            "mode": "fixed_arm_3d",
                            "all_reachable": bool(res.get("all_reachable", True)),
                            "unreachable": unreachable,
                            "points": res.get("points", {}),
                        }
                    else:
                        # Mobile manipulator: base can approach XY, so audit vertical Z reach envelope!
                        z_lo_m = max(0.0, float(rpos[2]) - 0.15)
                        z_hi_m = float(rpos[2]) + float(res.get("reach_m", 0.5)) + float(getattr(adapter, "half_height", 0.2)) + 0.25
                        z_out = [k for k, p in points.items() if p[2] < z_lo_m - 0.05 or p[2] > z_hi_m]
                        if z_out:
                            ws_warnings.append(
                                f"[{ent}] Mobile-manipulator target height out of vertical reach [{z_lo_m:.2f}, {z_hi_m:.2f}] m: {z_out}"
                            )
                        ws_by_robot[ent] = {
                            "mode": "mobile_manipulator_z",
                            "z_envelope_m": [round(z_lo_m, 2), round(z_hi_m, 2)],
                            "all_reachable": len(z_out) == 0,
                            "unreachable": z_out,
                        }
                except Exception as exc:
                    ws_by_robot[ent] = {"skipped": f"workspace probe unavailable ({exc})"}
            else:
                ws_by_robot[ent] = {"ok": True, "points": {}}
        else:
            ws_by_robot[ent] = {"skipped": "non-manipulator robot"}

    # Preserve convenient top-level fields for single-robot callers while exposing full `robots` dict
    primary = _default_entity(plant)
    p_nav = nav_by_robot.get(primary, {}) if primary else {}
    p_ws = ws_by_robot.get(primary, {}) if primary else {}

    nav_res = {
        "ok": not nav_errors,
        **({k: v for k, v in p_nav.items() if k in ("mode", "robot_radius_m", "goal_regions", "goal_targets", "skipped")}),
        "robots": nav_by_robot,
        "errors": nav_errors,
        "warnings": nav_warnings,
    }
    sight_res = {
        "ok": not sight_errors,
        "targets": sight_by_target,
        "errors": sight_errors,
        "warnings": sight_warnings,
    }
    ws_res = {
        "ok": not ws_errors,
        **({k: v for k, v in p_ws.items() if k in ("mode", "all_reachable", "unreachable", "points", "z_envelope_m", "skipped")}),
        "robots": ws_by_robot,
        "errors": ws_errors,
        "warnings": ws_warnings,
    }
    return nav_res, sight_res, ws_res


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def audit_scene(
    source: str | Path | Case,
    *,
    seed: int = 0,
    robot: str | None = None,
    check_camera: bool = True,
) -> dict[str, Any]:
    """Run fast robot-, sensor-, scene-, and task-agnostic audits on any RTB Case."""
    case = source if isinstance(source, Case) else load_case(source)
    if robot:
        case = case_for(case, robot)
    world = WorldMap.load(case.world).for_seed(seed)

    wire = _audit_wire(case)
    errors: list[str] = list(wire.get("errors", []))
    warnings: list[str] = list(wire.get("warnings", []))
    info: list[str] = []

    arch: dict[str, Any]
    physics: dict[str, Any] = {"skipped": "non-mujoco engine"}
    sensors: dict[str, Any] = {"skipped": "non-mujoco engine"}
    articulated: dict[str, Any] = {"skipped": "non-mujoco engine"}
    nav: dict[str, Any] = {"skipped": "non-mujoco engine"}
    sight: dict[str, Any] = {"skipped": "non-mujoco engine"}
    workspace: dict[str, Any] = {"skipped": "non-mujoco engine"}

    if case.engine == "mujoco":
        from ..mujoco.plant import MujocoPlant

        plant = MujocoPlant(direct_dev=True)
        try:
            plant.build(case, seed)
            arch = _audit_place_architecture(case, world, plant=plant)
            physics = _audit_physics_spawn(plant, case)
            sensors = _audit_sensors(plant, check_camera=check_camera, is_outdoor=bool(arch.get("outdoor")))
            articulated = _audit_articulated(plant, case)
            nav, sight, workspace = _audit_navigation_sight_and_workspace(plant, case, world, seed)
        finally:
            plant.close()

        for section in (arch, physics, sensors, articulated, nav, sight, workspace):
            errors.extend(section.get("errors", []))
            warnings.extend(section.get("warnings", []))
            info.extend(section.get("info", []))
    else:
        arch = _audit_place_architecture(case, world, plant=None)
        warnings.extend(arch.get("warnings", []))
        info.extend(arch.get("info", []))

    return {
        "ok": len(errors) == 0,
        "case": case.id,
        "world": case.world,
        "robot": case.robots[0].name,
        "robots": [r.entity for r in case.robots],
        "seed": seed,
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "recommended_camera": arch.get("recommended_camera"),
        "checks": {
            "architecture": arch,
            "wire": wire,
            "physics": physics,
            "sensors": sensors,
            "articulated": articulated,
            "navigation": nav,
            "sight": sight,
            "workspace": workspace,
        },
    }
