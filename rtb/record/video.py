"""Filament PBR trial video exporter (`rtb video TRIAL_DIR -o OUT.mp4`).

Replays any RTB MuJoCo trial folder (from 20 Hz `world/poses.jsonl` or 1 Hz `world/keyframes.mjstate`)
through RTB's Shared-VRAM Google Filament PBR renderer (`FilamentModelSession`) and encodes an H.264 MP4
video with synchronized live robot-camera Picture-in-Picture (`eyes/`), live simulation clock, adaptive
speed-up over idle thinking phases, and real-time predicate/milestone HUD from `world/predicates.jsonl`.
"""

from __future__ import annotations

import bisect
import json
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import record
from ..author.see import _free_camera, _workspace_focus
from ..core.case import Case
from .capture import KEYFRAME_SPEC, read_keyframes
from .poses import POSES, SCENE


@dataclass
class VideoOptions:
    width: int = 1280
    height: int = 720
    fps: int = 24
    view: str = "iso"  # iso | overhead | front | side
    azimuth: float | None = None
    elevation: float | None = None
    distance: float | None = None
    lookat: tuple[float, float, float] | None = None
    follow: bool | None = None  # None = auto smooth-follow non-fixed mobile robots unless lookat is fixed
    speed: float = 0.0  # >0 for fixed speed; 0 = adaptive timelapse
    idle_speed: float = 12.0
    active_speed: float = 2.0
    hud: bool = True
    title: str | None = None
    solver_label: str | None = None
    end_hold_s: float = 2.5
    storyboard: Path | None = None
    msaa: int = 4
    bundle: Path | None = None


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
    )
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _find_ffmpeg() -> str:
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("No ffmpeg executable found (install ffmpeg or imageio-ffmpeg)") from exc


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _load_eye_index(trial_dir: Path) -> tuple[str | None, list[float], list[Path]]:
    # Scan both `trial_dir/eyes/` and `trial_dir/world/eyes/` (supporting step_locked `frame_*.png` & multi-robot subdirs!)
    roots = [d for d in (trial_dir / "eyes", trial_dir / "world" / "eyes") if d.is_dir()]
    for eyes_dir in roots:
        for cam_dir in sorted(d for d in eyes_dir.iterdir() if d.is_dir()):
            idx = cam_dir / "index.jsonl"
            if idx.is_file():
                ts: list[float] = []
                paths: list[Path] = []
                for line in idx.read_text(encoding="utf-8").splitlines():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    f = cam_dir / str(row.get("file", ""))
                    if f.is_file():
                        ts.append(float(row["t"]))
                        paths.append(f)
                if ts:
                    return cam_dir.name, ts, paths
            pngs = sorted(cam_dir.glob("frame_*.png"))
            if pngs:
                ts = [i * 0.1 for i in range(len(pngs))]
                return cam_dir.name, ts, pngs
    return None, [], []


def _load_predicates(world_dir: Path) -> tuple[list[float], list[dict[str, Any]]]:
    for cand in (world_dir / "predicates.jsonl", *sorted(world_dir.glob("predicates-*.jsonl"))):
        if not cand.is_file():
            continue
        ts: list[float] = []
        rows: list[dict[str, Any]] = []
        for line in cand.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "t" in r:
                ts.append(float(r["t"]))
                rows.append(r)
        if ts:
            return ts, rows
    return [], []


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = q0 / max(1e-12, float(np.linalg.norm(q0)))
    q1 = q1 / max(1e-12, float(np.linalg.norm(q1)))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        return out / max(1e-12, float(np.linalg.norm(out)))
    theta = math.acos(min(1.0, max(-1.0, dot)))
    sin_t = math.sin(theta)
    w0 = math.sin((1.0 - alpha) * theta) / sin_t
    w1 = math.sin(alpha * theta) / sin_t
    out = w0 * q0 + w1 * q1
    return out / max(1e-12, float(np.linalg.norm(out)))


def _interp_qpos(model: mujoco.MjModel, q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate `qpos` cleanly with SLERP for free/ball quaternions and linear for hinge/slide joints."""
    q = (1.0 - alpha) * q0 + alpha * q1
    for j in range(model.njnt):
        jtype = int(model.jnt_type[j])
        adr = int(model.jnt_qposadr[j])
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            q[adr + 3:adr + 7] = _quat_slerp(q0[adr + 3:adr + 7], q1[adr + 3:adr + 7], alpha)
        elif jtype == int(mujoco.mjtJoint.mjJNT_BALL):
            q[adr:adr + 4] = _quat_slerp(q0[adr:adr + 4], q1[adr:adr + 4], alpha)
    return q


def _build_timeline(
    times: list[float],
    activity: list[float],
    *,
    fps: int,
    fixed_speed: float,
    idle_speed: float,
    active_speed: float,
) -> list[tuple[float, float]]:
    """Build video frame schedule `[(sim_t, local_speed), ...]`."""
    t_end = times[-1]
    if t_end <= 0.0:
        return [(0.0, 1.0)]
    dt_video = 1.0 / float(fps)
    out: list[tuple[float, float]] = []
    sim_t = times[0]
    if fixed_speed > 0.0:
        while sim_t <= t_end + 1e-6:
            out.append((min(sim_t, t_end), fixed_speed))
            sim_t += dt_video * fixed_speed
        return out

    # Smooth activity over a ±1.5 s window so transitions between thinking & active motion look cinematic
    n = len(times)
    smooth_act = [0.0] * n
    for i in range(n):
        ti = times[i]
        lo = bisect.bisect_left(times, ti - 1.5)
        hi = bisect.bisect_right(times, ti + 1.5)
        smooth_act[i] = max(activity[lo:hi]) if hi > lo else activity[i]

    while sim_t <= t_end + 1e-6:
        idx = min(n - 1, max(0, bisect.bisect_right(times, sim_t) - 1))
        act = smooth_act[idx]
        # Map activity in [0, 1] -> active_speed .. idle_speed
        blend = min(1.0, max(0.0, act))
        spd = idle_speed * (1.0 - blend) + active_speed * blend
        out.append((min(sim_t, t_end), spd))
        sim_t += dt_video * spd
    if out and out[-1][0] < t_end - 0.05:
        out.append((t_end, active_speed))
    return out


def _summarize_leaves(
    pred_row: dict[str, Any] | None,
    negated_names: set[str],
) -> list[tuple[str, bool, float]]:
    """Extract compact, readable HUD checklist rows `(label, satisfied, margin)` from a predicates snapshot."""
    if not pred_row:
        return []
    leaves = pred_row.get("leaves") or {}
    out: list[tuple[str, bool, float]] = []
    for name, raw_m in leaves.items():
        m = float(raw_m)
        is_neg = name in negated_names
        sat = (m < 0.0) if is_neg else (m >= 0.0)
        label = f"not {name}" if is_neg else name
        # Clean long verbose predicate labels generically for crisp HUD readability
        label = (
            label.replace("aligned(", "align(")
            .replace("inside(", "in(")
            .replace("contact(", "touch(")
            .replace("upright(", "flat(")
            .replace("at_rest(", "rest(")
            .replace("relative(", "order(")
            .replace("joint_state(", "joint(")
        )
        if len(label) > 32:
            for suffix in ("<=20deg)", "<=25deg)", "<0.02)", "+/-20deg", "+/-25deg"):
                label = label.replace(suffix, ")" if suffix.endswith(")") else "")
        out.append((label, sat, m))
    return out


def _collect_negated_leaves(check_spec: Any, neg: bool = False) -> set[str]:
    """Walk case success check dict to identify negated leaf predicates (e.g. `not: {contact: ...}`)."""
    out: set[str] = set()
    if not isinstance(check_spec, dict):
        return out
    if "held_for" in check_spec and isinstance(check_spec["held_for"], dict):
        return _collect_negated_leaves(check_spec["held_for"].get("check"), neg=neg)
    if "not" in check_spec:
        return _collect_negated_leaves(check_spec["not"], neg=not neg)
    if "all" in check_spec and isinstance(check_spec["all"], list):
        for item in check_spec["all"]:
            out |= _collect_negated_leaves(item, neg=neg)
        return out
    if "any" in check_spec and isinstance(check_spec["any"], list):
        for item in check_spec["any"]:
            out |= _collect_negated_leaves(item, neg=neg)
        return out
    if neg:
        if "contact" in check_spec:
            c = check_spec["contact"]
            out.add(f"contact({c.get('a')},{c.get('b')})")
    return out


def _compose_frame(
    main_rgb: np.ndarray,
    *,
    width: int,
    height: int,
    eye_img: Image.Image | None,
    eye_name: str | None,
    sim_t: float,
    limit_s: float,
    speed: float,
    title: str,
    robot_name: str,
    solver_label: str,
    leaves: list[tuple[str, bool, float]],
    verdict: str | None,
    score_val: float | None,
    hud: bool,
    fonts: dict[str, Any],
) -> Image.Image:
    if not hud:
        img = Image.fromarray(main_rgb, mode="RGB")
        if img.size != (width, height):
            img = img.resize((width, height), Image.Resampling.LANCZOS)
        return img

    sidebar_w = max(320, int(round(width * 0.285)))
    main_w = width - sidebar_w

    canvas = Image.new("RGB", (width, height), (14, 17, 23))
    main_im = Image.fromarray(main_rgb, mode="RGB")
    if main_im.size != (main_w, height):
        main_im = main_im.resize((main_w, height), Image.Resampling.LANCZOS)
    canvas.paste(main_im, (0, 0))

    draw = ImageDraw.Draw(canvas)
    # Subtle divider line between 3D PBR stage and HUD sidebar
    draw.rectangle([main_w, 0, main_w + 1, height], fill=(42, 52, 68))

    # Top-left floating pill on 3D view: time + speed
    pill_text = f"t = {sim_t:5.1f}s / {limit_s:.0f}s   •   {speed:.1f}x" + (" (thinking)" if speed >= 5.0 else "")
    draw.rounded_rectangle([16, 14, 16 + 370, 50], radius=10, fill=(12, 16, 24), outline=(58, 72, 92), width=1)
    draw.text((28, 23), pill_text, fill=(235, 242, 250), font=fonts["mono_sm"])

    # Bottom-left subtle watermark
    draw.rounded_rectangle([16, height - 42, 305, height - 12], radius=8, fill=(12, 16, 24))
    draw.text((26, height - 35), "RoboTaskBench  •  Filament PBR", fill=(165, 180, 200), font=fonts["sm"])

    # Sidebar content
    x0 = main_w + 16
    inner_w = sidebar_w - 32
    y = 14

    # 1. Header
    draw.text((x0, y), title[:34], fill=(244, 247, 252), font=fonts["title"])
    y += 24
    robot_disp = Path(robot_name).name if ("/" in str(robot_name) or "\\" in str(robot_name)) else str(robot_name)
    draw.text((x0, y), f"Robot: {robot_disp}  •  {solver_label}"[:44], fill=(142, 162, 190), font=fonts["xs"])
    y += 22

    # 2. Live Robot Camera PiP
    cam_h = int(round(inner_w * 0.72))
    cam_box = [x0, y, x0 + inner_w, y + cam_h]
    draw.rounded_rectangle([x0 - 2, y - 2, x0 + inner_w + 2, y + cam_h + 2], radius=8, fill=(24, 30, 42),
                           outline=(62, 78, 102), width=1)
    if eye_img is not None:
        # Preserve native camera aspect ratio (letterbox/pillarbox portrait 480x640 SO-101 & 16:9 drones cleanly!)
        draw.rectangle(cam_box, fill=(14, 18, 26))
        ew, eh = eye_img.size
        scale = min(inner_w / max(1, ew), cam_h / max(1, eh))
        pw, ph = max(1, int(round(ew * scale))), max(1, int(round(eh * scale)))
        pip = eye_img.resize((pw, ph), Image.Resampling.BILINEAR)
        canvas.paste(pip, (x0 + (inner_w - pw) // 2, y + (cam_h - ph) // 2))
    else:
        draw.rectangle(cam_box, fill=(20, 25, 34))
        draw.text((x0 + 18, y + cam_h // 2 - 8), "No live camera frames", fill=(120, 134, 154), font=fonts["sm"])
    # Live badge on PiP
    cam_lbl = f"LIVE {(eye_name or 'EGO').upper()} CAM"
    draw.rounded_rectangle([x0 + 8, y + 8, x0 + 158, y + 28], radius=6, fill=(15, 20, 28))
    draw.ellipse([x0 + 14, y + 14, x0 + 22, y + 22], fill=(239, 68, 68))
    draw.text((x0 + 28, y + 11), cam_lbl, fill=(240, 244, 250), font=fonts["xxs"])
    y += cam_h + 14

    # 3. Live Check Progress Bar
    total_leaves = len(leaves)
    sat_leaves = sum(1 for _, ok, _ in leaves if ok)
    frac = (sat_leaves / total_leaves) if total_leaves else 0.0
    draw.text((x0, y), f"Task Checks  ({sat_leaves}/{total_leaves})", fill=(216, 226, 240), font=fonts["bold_sm"])
    y += 20
    draw.rounded_rectangle([x0, y, x0 + inner_w, y + 10], radius=5, fill=(30, 38, 52))
    bar_w = max(8, int(round(inner_w * frac))) if frac > 0 else 0
    if bar_w > 0:
        bar_col = (34, 197, 94) if sat_leaves == total_leaves else (56, 189, 248)
        draw.rounded_rectangle([x0, y, x0 + bar_w, y + 10], radius=5, fill=bar_col)
    y += 18

    # 4. Live Check List (prioritize spatial/alignment checks if >12 leaves)
    max_rows = max(6, (height - y - 78) // 21)
    shown_leaves = leaves[:max_rows]
    for lbl, ok, _m in shown_leaves:
        dot_col = (34, 197, 94) if ok else (100, 116, 139)
        txt_col = (224, 242, 231) if ok else (160, 174, 194)
        draw.ellipse([x0 + 2, y + 4, x0 + 12, y + 14], fill=dot_col)
        draw.text((x0 + 20, y + 1), lbl[:34], fill=txt_col, font=fonts["mono_xs"])
        y += 20

    # 5. Bottom Status / Verdict Pill
    by = height - 62
    if verdict == "PASS":
        bg, fg, border = (16, 78, 44), (210, 255, 224), (34, 197, 94)
        vtxt = f"PASSED   •   score {score_val:.2f}" if score_val is not None else "PASSED"
    elif verdict == "FAIL":
        bg, fg, border = (96, 28, 34), (255, 218, 222), (239, 68, 68)
        vtxt = f"FAILED   •   score {score_val:.2f}" if score_val is not None else "FAILED"
    else:
        bg, fg, border = (24, 34, 48), (186, 214, 246), (56, 124, 196)
        vtxt = "EXECUTING POLICY..."
    draw.rounded_rectangle([x0, by, x0 + inner_w, by + 44], radius=10, fill=bg, outline=border, width=2)
    draw.text((x0 + 16, by + 13), vtxt, fill=fg, font=fonts["bold_md"])

    return canvas


def render_trial_video(trial_dir: str | Path, out_mp4: str | Path, opts: VideoOptions | None = None) -> dict[str, Any]:
    """Render an RTB trial folder into a Filament PBR H.264 MP4 video."""
    from ..mujoco.plant import MujocoPlant
    from ..render import filament

    opts = opts or VideoOptions()
    run = Path(trial_dir).resolve()
    out_path = Path(out_mp4).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    world_dir = record.world(run)
    from .inputs import for_video

    trial_meta = _read_json(run / record.TRIAL)
    case = for_video(trial_meta, opts.bundle)
    world_res = _read_json(world_dir / "result.json")
    top_res = _read_json(run / "result.json")

    seed = int(trial_meta.get("seed", 0))
    limit_s = float(case.limit_s or 120.0)
    success = bool(world_res.get("success", False))
    score_obj = world_res.get("score")
    score_val = float(score_obj["value"]) if isinstance(score_obj, dict) and "value" in score_obj else None

    # Resolve source trajectory: prefer 20 Hz `poses.jsonl` (captures full 3 Hz legged gaits, wheel spin,
    # articulated drawers/lids, and 20 Hz movers without 1 Hz keyframe aliasing!), falling back to
    # `keyframes.mjstate` only when `poses.jsonl` is absent or incompatible.
    poses_path = world_dir / POSES
    kf_path = world_dir / "keyframes.mjstate"
    use_poses = poses_path.is_file() and (world_dir / SCENE).is_file()
    if not use_poses and not kf_path.is_file():
        raise FileNotFoundError(f"{run} has neither {POSES} nor keyframes.mjstate to replay")

    plant = MujocoPlant(render=False, direct_dev=True)
    sess = None
    world_sess = None
    classic_ren = None
    try:
        plant.reset(case, seed)
        truth = plant.truth()
        model, data = plant.model, plant.data

        # Camera framing
        focus, base_dist, yaw_deg = _workspace_focus(truth, plant.adapters, case)
        if opts.lookat is not None:
            focus = np.asarray(opts.lookat, dtype=float)
        if opts.view == "overhead":
            az, el, dist = yaw_deg - 90.0, -88.0, base_dist * 1.15
        elif opts.view == "front":
            az, el, dist = yaw_deg + 180.0, -24.0, base_dist * 1.15
        elif opts.view == "side":
            az, el, dist = yaw_deg - 90.0, -22.0, base_dist * 1.15
        else:  # iso (3/4 over-the-shoulder / dining-table angle)
            az, el, dist = yaw_deg + 145.0, -40.0, base_dist * 1.08
        if opts.azimuth is not None:
            az = float(opts.azimuth)
        if opts.elevation is not None:
            el = float(opts.elevation)
        if opts.distance is not None:
            dist = float(opts.distance)
        mjv_cam = _free_camera(focus, dist, az, el)

        # Render dimensions for main 3D panel
        sidebar_w = max(320, int(round(opts.width * 0.285))) if opts.hud else 0
        main_w = opts.width - sidebar_w
        main_h = opts.height

        # Init Filament PBR: prefer full textured `FilamentWorldSession` on Blender layout worlds (`city`, `house`,
        # `office`, `street`, `depot`) when local PBR assets are cached, else `FilamentModelSession`, else classic.
        if filament.is_available():
            world = getattr(plant, "world", None)
            extra = getattr(world, "extra", None) or {}
            if world is not None and "layout" in extra:
                try:
                    from ..mujoco.camera import hidden_models
                    from ..render.native_scene import ensure_visual_pbr

                    vdir = ensure_visual_pbr(world, auto_fetch=False)
                    hidden = hidden_models(world, seed)
                    world_sess = filament.FilamentWorldSession(plant, vdir, hidden_objects=hidden, msaa=opts.msaa)
                except Exception:
                    world_sess = None
            if world_sess is None:
                sess = filament.FilamentModelSession(model, plant=plant, msaa=opts.msaa)
        else:
            classic_ren = mujoco.Renderer(model, height=main_h, width=main_w)

        # Resolve smooth EMA tracking target for mobile robots (auto-enabled unless lookat is explicitly fixed)
        primary_adapter = next(iter(plant.adapters.values()), None)
        is_mobile = primary_adapter is not None and not bool(getattr(primary_adapter, "fixed", False))
        do_follow = opts.follow if opts.follow is not None else (is_mobile and opts.lookat is None)
        follow_bid: int | None = int(primary_adapter.view.root) if (do_follow and primary_adapter is not None) else None
        follow_ema: np.ndarray | None = None
        is_flyer = bool(
            primary_adapter is not None
            and getattr(getattr(primary_adapter, "traits", None), "locomotion", None) is not None
            and getattr(primary_adapter.traits.locomotion, "kind", "") in ("rotor", "vtol")
        )

        # Load keyframes or poses
        pose_rows: list[dict[str, Any]] = []
        pose_ids: np.ndarray | None = None
        geom_body = model.geom_bodyid
        geom_pos = model.geom_pos
        geom_rmat = np.zeros((model.ngeom, 3, 3), dtype=np.float64)
        for g in range(model.ngeom):
            m9 = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(m9, model.geom_quat[g])
            geom_rmat[g] = m9.reshape(3, 3)

        kfs: list[tuple[float, np.ndarray]] = []
        if use_poses:
            with tempfile.TemporaryDirectory(prefix="rtb-vid-") as td:
                pose_ids = np.array(plant.record_geometry(Path(td) / "g.npz")["ids"], dtype=int)
            for line in poses_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if "t" in row and "bodies" in row:
                    pose_rows.append(row)
            if not pose_rows or len(pose_rows[0]["bodies"]) != len(pose_ids):
                use_poses = False
        if not use_poses:
            kfs = read_keyframes(kf_path)
            if not kfs:
                raise ValueError(f"{kf_path} has no keyframes")

        # Build motion activity signal for adaptive timelapse
        movers_arr: list[list[list[float]]] = []
        if use_poses:
            times = [float(r["t"]) for r in pose_rows]
            bodies_arr = [np.asarray(r["bodies"], dtype=np.float64) for r in pose_rows]
            movers_arr = [r.get("movers") or [] for r in pose_rows]
            activity = [0.0] * len(times)
            for i in range(1, len(times)):
                dt = max(1e-3, times[i] - times[i - 1])
                dp = float(np.linalg.norm(bodies_arr[i][:, :3] - bodies_arr[i - 1][:, :3], axis=1).max()) / dt
                activity[i] = min(1.0, dp / 0.04)  # >= 4 cm/s max body motion -> full active speed
        else:
            times = [t for t, _ in kfs]
            qpos_list = []
            for _, sv in kfs:
                mujoco.mj_setState(model, data, sv, KEYFRAME_SPEC)
                qpos_list.append(data.qpos.copy())
            activity = [0.0] * len(times)
            for i in range(1, len(times)):
                dt = max(1e-3, times[i] - times[i - 1])
                dq = float(np.abs(qpos_list[i] - qpos_list[i - 1]).max()) / dt
                activity[i] = min(1.0, dq / 0.05)  # >= 0.05 rad/s or m/s -> full active speed

        schedule = _build_timeline(
            times,
            activity,
            fps=opts.fps,
            fixed_speed=opts.speed,
            idle_speed=opts.idle_speed,
            active_speed=opts.active_speed,
        )

        # Load synced wrist/ego eye frames + predicates
        eye_name, eye_ts, eye_paths = _load_eye_index(run)
        pred_ts, pred_rows = _load_predicates(world_dir)
        neg_leaves = _collect_negated_leaves(case.success)

        # Resolve title & solver label
        title = opts.title or case.id.replace("-", " ").title()
        solver_label = opts.solver_label or str(
            (trial_meta.get("players") or {}).get("robot")
            or top_res.get("solver")
            or "solver"
        )
        robot_name = case.robot.name

        fonts = {
            "title": _load_font(17, bold=True),
            "bold_md": _load_font(15, bold=True),
            "bold_sm": _load_font(13, bold=True),
            "sm": _load_font(12, bold=False),
            "xs": _load_font(11, bold=False),
            "xxs": _load_font(10, bold=True),
            "mono_sm": _load_mono_font(13),
            "mono_xs": _load_mono_font(11),
        }

        def _apply_state(sim_t: float) -> None:
            if use_poses:
                idx = bisect.bisect_right(times, sim_t) - 1
                idx = min(len(times) - 1, max(0, idx))
                has_next = idx < len(times) - 1 and times[idx + 1] > times[idx]
                alpha = (sim_t - times[idx]) / (times[idx + 1] - times[idx]) if has_next else 0.0
                if has_next:
                    b0, b1 = bodies_arr[idx], bodies_arr[idx + 1]
                    pos = (1.0 - alpha) * b0[:, :3] + alpha * b1[:, :3]
                    quats = np.array([_quat_slerp(b0[k, 3:7], b1[k, 3:7], alpha) for k in range(len(pose_ids))])
                else:
                    pos = bodies_arr[idx][:, :3]
                    quats = bodies_arr[idx][:, 3:7]
                data.xpos[pose_ids] = pos
                data.xquat[pose_ids] = quats
                m9 = np.zeros(9, dtype=np.float64)
                for b, q in zip(pose_ids, quats):
                    mujoco.mju_quat2Mat(m9, q)
                    data.xmat[b] = m9
                # Smoothly interpolate 20 Hz movers (cars, pedestrians, pets) into plant.movers & MuJoCo mocap/xpos
                m_list = list(getattr(plant, "movers", None) or ())
                if m_list and idx < len(movers_arr) and len(movers_arr[idx]) == len(m_list):
                    mv0 = movers_arr[idx]
                    mv1 = movers_arr[idx + 1] if (has_next and len(movers_arr[idx + 1]) == len(m_list)) else mv0
                    mb = getattr(plant, "mover_bodies", None)
                    mb_ids = getattr(mb, "body_ids", {}) if mb is not None else {}
                    for mi, mv in enumerate(m_list):
                        x0, y0, yaw0 = float(mv0[mi][0]), float(mv0[mi][1]), float(mv0[mi][2])
                        x1, y1, yaw1 = float(mv1[mi][0]), float(mv1[mi][1]), float(mv1[mi][2])
                        dyaw = (yaw1 - yaw0 + math.pi) % math.tau - math.pi
                        mx = (1.0 - alpha) * x0 + alpha * x1
                        my = (1.0 - alpha) * y0 + alpha * y1
                        myaw = yaw0 + alpha * dyaw
                        mv.walker.track = np.array([mx, my, 0.0], dtype=float)
                        mv.yielder.offset = np.zeros(3, dtype=float)
                        mv._lane_offset = np.zeros(3, dtype=float)
                        mv.walker.yaw = myaw
                        if mv.kind == "car":
                            mv._smooth_yaw = myaw
                        bid = mb_ids.get(mv.name)
                        if bid is not None:
                            z_m = float(model.body_pos[bid][2])
                            q_m = np.array([math.cos(myaw * 0.5), 0.0, 0.0, math.sin(myaw * 0.5)], dtype=np.float64)
                            data.xpos[bid] = [mx, my, z_m]
                            data.xquat[bid] = q_m
                            mujoco.mju_quat2Mat(m9, q_m)
                            data.xmat[bid] = m9
                            mocap_i = int(model.body_mocapid[bid])
                            if mocap_i >= 0:
                                data.mocap_pos[mocap_i] = [mx, my, z_m]
                                data.mocap_quat[mocap_i] = q_m
                # Propagate updated body poses to geom_xpos / geom_xmat for Filament renderables
                for g in range(model.ngeom):
                    b = int(geom_body[g])
                    if b == 0:
                        continue
                    rot = data.xmat[b].reshape(3, 3)
                    data.geom_xpos[g] = data.xpos[b] + rot @ geom_pos[g]
                    data.geom_xmat[g] = (rot @ geom_rmat[g]).ravel()
                data.time = sim_t
            else:
                idx = bisect.bisect_right(times, sim_t) - 1
                idx = min(len(times) - 1, max(0, idx))
                if idx < len(times) - 1 and times[idx + 1] > times[idx]:
                    alpha = (sim_t - times[idx]) / (times[idx + 1] - times[idx])
                    data.qpos[:] = _interp_qpos(model, qpos_list[idx], qpos_list[idx + 1], alpha)
                else:
                    data.qpos[:] = qpos_list[idx]
                data.time = sim_t
                mujoco.mj_forward(model, data)

        ss = 2 if ((sess is not None or world_sess is not None) and main_w <= 1280 and main_h <= 960) else 1

        def _render_main() -> np.ndarray:
            nonlocal follow_ema
            if follow_bid is not None:
                target = data.xpos[follow_bid].astype(np.float64).copy()
                if is_flyer:
                    target[2] = max(0.35, target[2] - 1.2)
                else:
                    target[2] = max(0.25, target[2] + 0.25)
                follow_ema = target.copy() if follow_ema is None else (0.82 * follow_ema + 0.18 * target)
                mjv_cam.lookat[:] = follow_ema
            if world_sess is not None:
                raw = world_sess.render_rgb(width=main_w * ss, height=main_h * ss, vcam=mjv_cam, sync=True)
                if ss > 1:
                    return np.asarray(
                        Image.fromarray(raw).resize((main_w, main_h), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                return raw
            if sess is not None:
                raw = sess.render_rgb(data, width=main_w * ss, height=main_h * ss, vcam=mjv_cam, from_poses=use_poses)
                if ss > 1:
                    return np.asarray(
                        Image.fromarray(raw).resize((main_w, main_h), Image.Resampling.LANCZOS),
                        dtype=np.uint8,
                    )
                return raw
            classic_ren.update_scene(data, camera=mjv_cam)
            return np.ascontiguousarray(classic_ren.render())

        ffmpeg_exe = _find_ffmpeg()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{opts.width}x{opts.height}",
            "-r", str(opts.fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            "-crf", "18",
            "-movflags", "+faststart",
            str(out_path),
        ]
        stderr_tmp = tempfile.TemporaryFile(mode="w+b")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_tmp)
        assert proc.stdin is not None

        eye_cache_idx = -1
        eye_cache_img: Image.Image | None = None
        storyboard_picks: list[Image.Image] = []
        n_sched = len(schedule)
        sb_indices = {int(round(k * (n_sched - 1) / 5.0)) for k in range(6)} if opts.storyboard else set()

        last_composed: Image.Image | None = None
        try:
            for fi, (sim_t, spd) in enumerate(schedule):
                _apply_state(sim_t)
                rgb = _render_main()

                # Synced robot eye image
                if eye_ts:
                    ei = min(len(eye_ts) - 1, max(0, bisect.bisect_right(eye_ts, sim_t) - 1))
                    if ei != eye_cache_idx:
                        eye_cache_idx = ei
                        with Image.open(eye_paths[ei]) as im:
                            eye_cache_img = im.convert("RGB")

                # Synced predicates row
                prow = None
                if pred_ts:
                    pi = min(len(pred_ts) - 1, max(0, bisect.bisect_right(pred_ts, sim_t) - 1))
                    prow = pred_rows[pi]
                leaves = _summarize_leaves(prow, neg_leaves)
                is_final = fi >= n_sched - 2
                verdict = ("PASS" if success else "FAIL") if is_final else None

                frame_im = _compose_frame(
                    rgb,
                    width=opts.width,
                    height=opts.height,
                    eye_img=eye_cache_img,
                    eye_name=eye_name,
                    sim_t=sim_t,
                    limit_s=limit_s,
                    speed=spd,
                    title=title,
                    robot_name=robot_name,
                    solver_label=solver_label,
                    leaves=leaves,
                    verdict=verdict,
                    score_val=score_val,
                    hud=opts.hud,
                    fonts=fonts,
                )
                proc.stdin.write(frame_im.tobytes())
                last_composed = frame_im
                if fi in sb_indices:
                    storyboard_picks.append(frame_im.copy())

            # Hold final verdict frame cleanly
            hold_frames = max(0, int(round(opts.end_hold_s * opts.fps)))
            if last_composed is not None and hold_frames > 0:
                raw_last = last_composed.tobytes()
                for _ in range(hold_frames):
                    proc.stdin.write(raw_last)
            proc.stdin.close()
            rc = proc.wait(timeout=120)
            stderr_tmp.seek(0)
            stderr_txt = stderr_tmp.read().decode("utf-8", errors="replace")
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr_txt[-500:]}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            stderr_tmp.close()

        # Optional 2x3 storyboard contact sheet
        if opts.storyboard and storyboard_picks:
            sb_path = Path(opts.storyboard).resolve()
            sb_path.parent.mkdir(parents=True, exist_ok=True)
            tw, th = 640, 360
            cols, rows_n = 3, 2
            sheet = Image.new("RGB", (tw * cols, th * rows_n), (10, 12, 16))
            for k, im in enumerate(storyboard_picks[:6]):
                r, c = divmod(k, cols)
                sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (c * tw, r * th))
            sheet.save(sb_path)

        total_frames = n_sched + max(0, int(round(opts.end_hold_s * opts.fps)))
        return {
            "ok": True,
            "video": str(out_path),
            "storyboard": str(Path(opts.storyboard).resolve()) if opts.storyboard else None,
            "frames": total_frames,
            "fps": opts.fps,
            "video_s": round(total_frames / opts.fps, 2),
            "sim_s": round(times[-1], 2),
            "source": "poses.jsonl" if use_poses else "keyframes.mjstate",
            "renderer": "filament_world" if world_sess is not None else ("filament" if sess is not None else "classic"),
            "success": success,
            "score": score_val,
        }
    finally:
        if world_sess is not None:
            world_sess.close()
        if sess is not None:
            sess.close()
        if classic_ren is not None:
            classic_ren.close()
        plant.close()
