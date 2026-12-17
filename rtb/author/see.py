"""Fast headless visual preview (`rtb see` / `rtb.author.see`) using MuJoCo / Filament PBR rendering (zero Blender).

Supports single viewpoints (`overhead`, `camera`, `iso`, `front`, `side`), custom camera angles
(`azimuth`, `elevation`, `distance`, `lookat`), and a single-pass 2x2 labeled contact sheet (`sheet`)
for multimodal visual closed-loop verification against user-uploaded photos and video frames.
"""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..core.case import Case, load_case
from ..core.pairs import case_for
from ..core.world import WorldMap

VALID_VIEWS: tuple[str, ...] = ("overhead", "camera", "iso", "front", "side", "sheet")


def _load_or_build_case(source: str | Path | Case, robot: str | None = None) -> Case:
    if isinstance(source, Case):
        return case_for(source, robot) if robot else source
    s = str(source)
    try:
        case = load_case(source)
        return case_for(case, robot) if robot else case
    except (OSError, ValueError) as exc:
        # Allow passing a bare world name or world YAML (has `spots` / `place`) -> synthesize preview case;
        # otherwise re-raise the real Case validation error instead of masking it with MapFile errors.
        p = Path(s)
        if p.is_file():
            import yaml

            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
            if not (isinstance(raw, dict) and ("spots" in raw or "place" in raw) and "success" not in raw):
                raise exc
        w = WorldMap.load(s)
        spot = next(iter(w.spots))
        region = next(iter(w.regions))
        return Case.model_validate({
            "id": f"preview-{w.name}",
            "engine": "mujoco",
            "world": s,
            "robot": {"name": robot or "crazyflie", "spawn": spot},
            "say": "Preview",
            "category": ["go"],
            "success": {"inside": {"entity": "robot", "region": region}},
            "limit_s": 10.0,
            "seeds": {"dev": [0], "test": [1]},
            "reference": {"kind": "route", "goal": spot},
        })


def _housing_geom_ids(model, adapter, plant=None) -> set[int]:
    """Return geom ids belonging to `adapter.camera_housing` & `Eye.lens_housing()` so ego views never render their own lens."""
    hidden: set[int] = set()
    if plant is not None:
        for eye in (getattr(plant, "eyes", None) or {}).values():
            if hasattr(eye, "lens_housing"):
                try:
                    hidden.update(int(g) for g in eye.lens_housing())
                except Exception:
                    pass
    housing = tuple(getattr(adapter, "camera_housing", ()) or ())
    if housing:
        prefix = getattr(adapter, "prefix", "") or ""
        body_ids: set[int] = set()
        for bname in housing:
            for cand in (f"{prefix}{bname}", bname):
                try:
                    body_ids.add(int(model.body(cand).id))
                    break
                except KeyError:
                    pass
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) in body_ids:
                hidden.add(int(g))
    return hidden


def _find_robot_camera_id(model) -> int | None:
    """Return the first non-overview robot camera id in `model`, or None."""
    for i in range(model.ncam):
        cname = model.camera(i).name or ""
        if cname not in ("overview", "rtb_eye") and not cname.startswith("overview"):
            return i
    return None


def _robot_ego_pose(model, data, adapter) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute exact world `(pos, rot_3x3, fovy_deg)` for `adapter`'s real configured camera (honoring case camera options)."""
    from ..mujoco.camera import camera_pose

    cam_opt = (getattr(adapter, "options", None) or {}).get("camera")
    try:
        cfg = adapter.camera_config(cam_opt if cam_opt is not None else True)
    except Exception:
        cfg = None
    if not cfg:
        mount = getattr(adapter, "camera_mount", None) or {"pos": (0.12, 0.0, 0.14), "pitch_deg": -10.0, "fovy": 65.0}
        cfg = {"pos": mount.get("pos", (0.12, 0.0, 0.14)), "pitch_deg": mount.get("pitch_deg", -10.0),
               "fovy": mount.get("fovy", 65.0)}
    try:
        raw = camera_pose(adapter, cfg)
    except Exception:
        return None
    pos = np.asarray(raw[:3], dtype=float)
    rot = np.asarray(raw[3:12], dtype=float).reshape(3, 3)
    fovy = float(cfg.get("fovy", 60.0))
    return pos, rot, fovy


def _pose_to_mjv_camera(pos: np.ndarray, rot: np.ndarray):
    """Approximate an exact camera `(pos, rot)` (cols: right, up, -forward) as an `MjvCamera` for classic fallback."""
    import mujoco

    fwd = -rot[:, 2]
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-9:
        fwd = np.array([1.0, 0.0, 0.0])
    else:
        fwd = fwd / fwd_norm
    dist = 0.5
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = pos + dist * fwd
    cam.distance = dist
    # In MuJoCo free camera, camera sits at lookat - distance * dir(az, el) => dir = +fwd
    cam.azimuth = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
    cam.elevation = math.degrees(math.asin(float(np.clip(fwd[2], -0.999, 0.999))))
    return cam


def _free_camera(focus: np.ndarray, distance: float, azimuth: float, elevation: float):
    import mujoco

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = focus[:3]
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _workspace_focus(truth, adapters, case: Case, entity: str | None = None) -> tuple[np.ndarray, float, float]:
    """Compute a smart `(focus_xyz, base_distance, robot_yaw_deg)` framing the robot(s) and nearby task objects."""
    ent = entity if (entity and entity in truth.pos) else ("robot" if "robot" in truth.pos else next(iter(adapters), None))
    robot_pos = np.asarray(truth.pos.get(ent, [0.0, 0.0, 0.5]), dtype=float) if ent else np.array([0.0, 0.0, 0.5])
    is_station = bool(adapters) and all(a.fixed for a in adapters.values())
    rspec = next((r for r in case.robots if r.entity == ent), case.robots[0])
    robot_yaw = float(rspec.yaw)
    yaw_deg = math.degrees(robot_yaw)

    obj_pts = [np.asarray(truth.pos[o.name], dtype=float) for o in case.objects if o.name in truth.pos]
    all_robot_pts = [np.asarray(truth.pos[e], dtype=float) for e in adapters if e in truth.pos]
    if is_station:
        if obj_pts:
            obj_center = np.mean(obj_pts, axis=0)
            focus = 0.35 * robot_pos + 0.65 * obj_center
            focus[2] = float(robot_pos[2]) + 0.06
            span = max(float(np.linalg.norm(p[:2] - focus[:2])) for p in [*all_robot_pts, *obj_pts])
            dist = max(0.75, min(1.8, span * 2.4 + 0.25))
        else:
            focus = robot_pos + np.array([0.22 * math.cos(robot_yaw), 0.22 * math.sin(robot_yaw), 0.08])
            dist = 0.85
    elif len(all_robot_pts) > 1 and entity is None:
        focus = np.mean(all_robot_pts, axis=0)
        span = max(float(np.linalg.norm(p[:2] - focus[:2])) for p in all_robot_pts)
        dist = max(4.5, span * 2.4 + 1.5)
    else:
        focus = robot_pos.copy()
        dist = 4.5
    return focus, float(dist), float(yaw_deg)


def _label_tile(rgb: np.ndarray, title: str) -> Image.Image:
    """Attach a crisp high-contrast corner label to one panel of a `--view sheet` contact sheet."""
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    pad_x, pad_y = 8, 5
    box_w = min(im.width - 8, max(92, len(title) * 7 + 18))
    draw.rectangle([6, 6, 6 + box_w, 6 + 20], fill=(16, 20, 26))
    draw.text((6 + pad_x, 6 + pad_y), title, fill=(242, 246, 250))
    return im


def _fallback_topdown_diagram(world: WorldMap, case: Case, width: int, height: int) -> np.ndarray:
    """Pure-NumPy/PIL schematic fallback for `engine=fake` worlds with no MuJoCo mesh."""
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    pts = [np.asarray(p[:2], dtype=float) for p in world.spots.values()]
    for r in world.regions.values():
        pts.append(np.asarray(r.min[:2], dtype=float))
        pts.append(np.asarray(r.max[:2], dtype=float))
    if not pts:
        return img
    arr = np.array(pts)
    lo = arr.min(axis=0) - 1.0
    hi = arr.max(axis=0) + 1.0
    span = np.maximum(hi - lo, 1e-3)

    def to_px(xy):
        u = int(np.clip((xy[0] - lo[0]) / span[0] * (width - 40) + 20, 0, width - 1))
        v = int(np.clip((1.0 - (xy[1] - lo[1]) / span[1]) * (height - 40) + 20, 0, height - 1))
        return u, v

    for r in world.regions.values():
        u0, v1 = to_px(r.min[:2])
        u1, v0 = to_px(r.max[:2])
        img[min(v0, v1):max(v0, v1) + 1, min(u0, u1):max(u0, u1) + 1] = (200, 225, 250)
    for spot in world.spots.values():
        u, v = to_px(spot[:2])
        img[max(0, v - 3):min(height, v + 4), max(0, u - 3):min(width, u + 4)] = (40, 90, 200)
    return img


def _render_view(
    plant,
    fcam,
    *,
    width: int,
    height: int,
    vcam=None,
    cam_pose: tuple[np.ndarray, np.ndarray, float] | None = None,
    hide_geoms: set[int] | None = None,
    supersample: int = 2,
) -> np.ndarray:
    """Render one RGB frame via Filament PBR (with 2x SSAA when GPU active) or classic MuJoCo fallback."""
    import mujoco

    rgb = None
    if fcam is not None:
        try:
            rgb = fcam.render_pose(
                width=width,
                height=height,
                vcam=vcam,
                cam_pose=cam_pose,
                hide_geoms=hide_geoms,
                supersample=supersample,
            )
        except Exception:
            rgb = None

    if rgb is None:
        m = plant.model
        saved_rgba = None
        if hide_geoms:
            saved_rgba = {g: m.geom_rgba[g].copy() for g in hide_geoms}
            for g in hide_geoms:
                m.geom_rgba[g, 3] = 0.0
        try:
            if int(m.vis.global_.offwidth) < width:
                m.vis.global_.offwidth = width
            if int(m.vis.global_.offheight) < height:
                m.vis.global_.offheight = height
            use_cam = vcam if vcam is not None else _pose_to_mjv_camera(cam_pose[0], cam_pose[1])
            renderer = mujoco.Renderer(m, height=height, width=width)
            try:
                renderer.update_scene(plant.data, camera=use_cam)
                rgb = renderer.render()
            finally:
                renderer.close()
        finally:
            if saved_rgba:
                for g, rgba in saved_rgba.items():
                    m.geom_rgba[g] = rgba
    return rgb


def see(
    source: str | Path | Case,
    *,
    out_png: str | Path,
    seed: int = 0,
    robot: str | None = None,
    view: str = "overhead",
    width: int = 640,
    height: int = 480,
    azimuth: float | None = None,
    elevation: float | None = None,
    distance: float | None = None,
    lookat: tuple[float, float, float] | None = None,
    pose: tuple[float, ...] | None = None,
    entity: str | None = None,
    camera: str | None = None,
    eval_checks: bool = False,
    include_base64: bool = False,
) -> dict[str, Any]:
    """Render a PNG preview of `source` (world name, case YAML, chain string, or `Case`) without Blender.

    `view` supports `overhead`, `camera`, `iso`, `front`, `side`, and `sheet` (2x2 labeled contact sheet).
    Optional `pose=(x, y, yaw_deg)` or `(x, y, z, yaw_deg)` teleports a mobile/aerial robot before rendering
    (specify `entity` in multi-robot scenes and `camera` to select among multiple onboard cameras);
    `eval_checks=True` evaluates live `Referee` leaves and `in_view` rays at that state.
    """
    if view not in VALID_VIEWS:
        raise ValueError(f"unknown view {view!r}; choices: {', '.join(VALID_VIEWS)}")
    case = _load_or_build_case(source, robot=robot)
    world = WorldMap.load(case.world).for_seed(seed)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)

    entities: dict[str, list[float]] = {}
    check_probe: dict[str, Any] | None = None
    teleported = False
    if case.engine == "fake":
        rgb = _fallback_topdown_diagram(world, case, width, height)
        for rspec in case.robots:
            entities[rspec.entity] = [round(float(v), 3) for v in rspec.start(world)]
    else:
        import mujoco

        from ..mujoco.fast_camera import FastMuJoCoCamera
        from ..mujoco.plant import MujocoPlant

        plant = MujocoPlant(direct_dev=True)
        try:
            plant.build(case, seed)
            target_entity = entity if (entity and entity in plant.adapters) else (
                "robot" if "robot" in plant.adapters else next(iter(plant.adapters), None)
            )
            pose_yaw = None
            if pose is not None:
                from ..mujoco.scene_probe import teleport_robot

                if len(pose) == 4:
                    px, py, pz, pyaw = float(pose[0]), float(pose[1]), float(pose[2]), float(pose[3])
                    teleported = teleport_robot(plant, px, py, pyaw, z=pz, entity=target_entity)
                    pose_yaw = pyaw
                elif len(pose) == 3:
                    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
                    teleported = teleport_robot(plant, px, py, pyaw, entity=target_entity)
                    pose_yaw = pyaw
                else:
                    raise ValueError("pose must have 3 values `(x, y, yaw_deg)` or 4 values `(x, y, z, yaw_deg)`")
            if eval_checks:
                from ..mujoco.scene_probe import evaluate_checks_at_current_state

                check_probe = evaluate_checks_at_current_state(plant, case, world, seed=seed)
            truth = plant.truth()
            entities = {k: [round(float(x), 3) for x in v] for k, v in truth.pos.items()}
            focus_default, dist_default, yaw_deg = _workspace_focus(truth, plant.adapters, case, entity=target_entity)
            if teleported and pose_yaw is not None:
                yaw_deg = float(pose_yaw)
            focus = np.asarray(lookat, dtype=float) if lookat is not None else focus_default
            dist = float(distance) if distance is not None else dist_default

            first_adapter = plant.adapters.get(target_entity) if target_entity else next(iter(plant.adapters.values()), None)
            housing_geoms = _housing_geom_ids(plant.model, first_adapter) if first_adapter is not None else set()

            def _make_ego_args():
                # 0. Explicit named camera selection (`--camera wrist|front|left|...`)
                if camera and first_adapter is not None:
                    # Check secondary view_fields first (e.g. LeKiwi wrist, Aloha multi-cam)
                    try:
                        for vf in first_adapter.view_fields() or ():
                            if str(vf.get("name", "")) == camera and vf.get("pose") is not None:
                                raw_p = vf["pose"]
                                return (
                                    None,
                                    (np.asarray(raw_p[:3], dtype=float), np.asarray(raw_p[3:12], dtype=float).reshape(3, 3), float(vf.get("fovy", 60.0))),
                                    housing_geoms,
                                )
                    except Exception:
                        pass
                    # Check named MuJoCo <camera>
                    for cid in range(plant.model.ncam):
                        cname = plant.model.camera(cid).name or ""
                        if cname == camera or cname.endswith(f"/{camera}") or cname.endswith(f"_{camera}"):
                            cam = mujoco.MjvCamera()
                            cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                            cam.fixedcamid = int(cid)
                            return cam, None, housing_geoms
                # 1. Prefer the robot kit's configured camera rig (e.g., B601 D405 wrist_cam, SO-101, LeKiwi)
                if first_adapter is not None:
                    pose_cam = _robot_ego_pose(plant.model, plant.data, first_adapter)
                    if pose_cam is not None:
                        return None, pose_cam, housing_geoms
                # 2. Otherwise use a named non-overview <camera> in the MuJoCo model (e.g., Menagerie/imported robot)
                cam_id = _find_robot_camera_id(plant.model)
                if cam_id is not None:
                    cam = mujoco.MjvCamera()
                    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    cam.fixedcamid = int(cam_id)
                    return cam, None, housing_geoms
                # 3. Last fallback: forward-looking view from robot base
                return _free_camera(focus, max(0.6, dist * 0.8), yaw_deg, -25.0), None, set()

            tile_w = width // 2 if view == "sheet" else width
            tile_h = height // 2 if view == "sheet" else height

            fcam = None
            try:
                fcam = FastMuJoCoCamera(plant, width=tile_w, height=tile_h, backend="auto")
            except Exception:
                fcam = None

            try:
                if view == "sheet":
                    ego_vcam, ego_pose, ego_hide = _make_ego_args()
                    panels = [
                        ("Overhead", _free_camera(focus, dist, yaw_deg, -72.0), None, None),
                        ("3/4 Perspective", _free_camera(focus, dist * 1.15, yaw_deg - 42.0, -32.0), None, None),
                        ("Side View", _free_camera(focus, dist * 1.10, yaw_deg - 90.0, -18.0), None, None),
                        ("Robot Camera", ego_vcam, ego_pose, ego_hide),
                    ]
                    canvas = Image.new("RGB", (tile_w * 2, tile_h * 2), (16, 20, 26))
                    coords = [(0, 0), (tile_w, 0), (0, tile_h), (tile_w, tile_h)]
                    for (title, pvcam, ppose, phide), (ox, oy) in zip(panels, coords):
                        prgb = _render_view(
                            plant, fcam, width=tile_w, height=tile_h,
                            vcam=pvcam, cam_pose=ppose, hide_geoms=phide,
                        )
                        canvas.paste(_label_tile(prgb, title), (ox, oy))
                    rgb = np.asarray(canvas, dtype=np.uint8)
                elif view == "camera":
                    vcam, cam_pose, hide = _make_ego_args()
                    rgb = _render_view(plant, fcam, width=width, height=height, vcam=vcam, cam_pose=cam_pose, hide_geoms=hide)
                elif view == "iso":
                    az = float(azimuth) if azimuth is not None else (yaw_deg - 42.0)
                    el = float(elevation) if elevation is not None else -32.0
                    rgb = _render_view(plant, fcam, width=width, height=height, vcam=_free_camera(focus, dist * 1.15, az, el))
                elif view == "front":
                    az = float(azimuth) if azimuth is not None else (yaw_deg + 180.0)
                    el = float(elevation) if elevation is not None else -28.0
                    rgb = _render_view(plant, fcam, width=width, height=height, vcam=_free_camera(focus, dist * 1.05, az, el))
                elif view == "side":
                    az = float(azimuth) if azimuth is not None else (yaw_deg - 90.0)
                    el = float(elevation) if elevation is not None else -18.0
                    rgb = _render_view(plant, fcam, width=width, height=height, vcam=_free_camera(focus, dist * 1.10, az, el))
                else:  # overhead
                    az = float(azimuth) if azimuth is not None else yaw_deg
                    el = float(elevation) if elevation is not None else -68.0
                    rgb = _render_view(plant, fcam, width=width, height=height, vcam=_free_camera(focus, dist, az, el))
            finally:
                if fcam is not None:
                    fcam.close()
        finally:
            plant.close()

    Image.fromarray(rgb).save(out, format="PNG")
    res: dict[str, Any] = {
        "ok": True,
        "path": str(out),
        "case": case.id,
        "world": case.world,
        "robot": case.robots[0].name,
        "seed": seed,
        "view": view,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "entities": entities,
    }
    if pose is not None:
        res["pose"] = [round(float(v), 3) for v in pose]
        res["teleported"] = teleported
    if check_probe is not None:
        res["checks"] = check_probe
    if include_base64:
        res["png_base64"] = base64.b64encode(out.read_bytes()).decode("ascii")
    return res
