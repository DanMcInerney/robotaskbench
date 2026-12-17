"""Multimodal task authoring helpers (`rtb/author/multimodal.py`):

1. `inspect_media()` — inspect an uploaded photo or video (extracting timestamped keyframes + storyboard contact
   sheet + color palette + PBR material hints) so any coding agent can ground environment & task design.
2. `match_robot()` — match a natural-language or visual robot description to RTB's 7 built-in kits, 7 Rung-4
   suite robots, 6 procedural templates, and popular MuJoCo Menagerie models.
3. `probe_robot_workspace()` — query exact tabletop IK / reachability & footprint bounds for `b601`, `so101`,
   suite robots, or imported robot packages so object start & goal placements succeed on try 1.
4. `register_task()` — validate, soundness-prove, preview-render, and register a newly authored task bundle
   into RTB (`cases/custom/<id>/` or custom destination / suite) so `rtb tasks`, `rtb check`, `rtb see`,
   `rtb prove`, and `rtb run` discover it by id immediately.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from PIL import Image, ImageDraw

from ..core.case import Case, load_case
from ..core.world import REPO
from ..hosts.machine import Lock
from .auditor import audit_case
from .prove import prove
from .see import see

IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif"})


# --------------------------------------------------------------------------- 1. Media inspection
def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _dominant_palette(im: Image.Image, n_colors: int = 5) -> list[dict[str, Any]]:
    """Extract top dominant RGB swatches via Pillow median-cut quantization (zero extra deps)."""
    small = im.convert("RGB").resize((120, 90))
    pal_im = small.quantize(colors=max(2, n_colors), method=Image.Quantize.MEDIANCUT)
    palette = pal_im.getpalette() or []
    counts = sorted(pal_im.getcolors() or [], key=lambda kv: kv[0], reverse=True)
    total = sum(c for c, _ in counts) or 1
    out: list[dict[str, Any]] = []
    for count, idx in counts[:n_colors]:
        r, g, b = int(palette[3 * idx]), int(palette[3 * idx + 1]), int(palette[3 * idx + 2])
        out.append({
            "hex": _rgb_to_hex((r, g, b)),
            "rgb255": [r, g, b],
            "linear_rgb": [round((r / 255.0) ** 2.2, 3), round((g / 255.0) ** 2.2, 3), round((b / 255.0) ** 2.2, 3)],
            "share": round(count / total, 3),
        })
    return out


def _material_hints_from_palette(palette: list[dict[str, Any]]) -> list[str]:
    """Suggest curated RTB PBR materials that match the image's dominant tones."""
    hints: list[str] = []
    for sw in palette:
        r, g, b = [c / 255.0 for c in sw["rgb255"]]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        if r > g > b and (r - b) > 0.08 and lum < 0.55:
            hints.extend(["kitchen_wood", "oak_wood", "wood_plank"])
        elif b > r + 0.06 and g > r + 0.04 and lum < 0.45:
            hints.extend(["esd_mat", "painted_metal"])
        elif lum > 0.78 and max(r, g, b) - min(r, g, b) < 0.08:
            hints.extend(["white_plaster", "marble", "glossy_ceramic"])
        elif 0.35 <= lum <= 0.75 and max(r, g, b) - min(r, g, b) < 0.06:
            hints.extend(["stainless_steel", "brushed_steel", "concrete_worn"])
        elif g > r + 0.08 and g > b + 0.06:
            hints.extend(["grass", "matte_plastic"])
    if not hints:
        hints = ["oak_wood", "white_plaster", "wood_plank", "stainless_steel"]
    return list(dict.fromkeys(hints))[:8]


def _make_labeled_contact_sheet(
    items: list[tuple[str, Image.Image]],
    out_png: Path,
    tile_size: tuple[int, int] = (360, 270),
) -> Path:
    """Stitch labeled images (multi-photo uploads or video keyframes) into a crisp contact sheet PNG."""
    n = max(1, len(items))
    cols = min(4 if n > 6 else 3, n)
    rows = int(math.ceil(n / cols))
    tw, th = tile_size
    canvas = Image.new("RGB", (cols * tw, rows * th), (16, 20, 26))
    for i, (label, im) in enumerate(items):
        r, c = divmod(i, cols)
        tile = im.convert("RGB").copy()
        tile.thumbnail((tw, th), Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (tw, th), (16, 20, 26))
        ox = (tw - tile.width) // 2
        oy = (th - tile.height) // 2
        panel.paste(tile, (ox, oy))
        draw = ImageDraw.Draw(panel)
        lbl = label[:36]
        draw.rectangle([6, 6, min(tw - 6, 14 + len(lbl) * 7), 26], fill=(16, 20, 26))
        draw.text((11, 10), lbl, fill=(242, 246, 250))
        canvas.paste(panel, (c * tw, r * th))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG")
    return out_png


def _make_storyboard(frames: list[tuple[float, Image.Image]], out_png: Path, tile_size: tuple[int, int] = (320, 240)) -> Path:
    """Stitch timestamped video keyframes into a labeled grid contact sheet for 1-call multimodal inspection."""
    n = max(1, len(frames))
    labeled = [(f"t = {t_s:.2f}s  (#{i + 1}/{n})", im) for i, (t_s, im) in enumerate(frames)]
    return _make_labeled_contact_sheet(labeled, out_png, tile_size=tile_size)


def _probe_video_ffmpeg(path: Path) -> tuple[float, float, int, int, int] | None:
    if not shutil.which("ffprobe"):
        # The redistributable ffmpeg binary used by the recorder ships without ffprobe.
        import imageio_ffmpeg

        try:
            with closing(imageio_ffmpeg.read_frames(str(path))) as frames:
                meta = next(frames)
            duration, fps = meta["duration"], meta["fps"]
            return duration, fps, *meta["size"], round(duration * fps)
        except (OSError, RuntimeError, StopIteration, ValueError):
            return None
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration:format=duration",
        "-of", "json", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    try:
        info = json.loads(proc.stdout)
        stream = (info.get("streams") or [{}])[0]
        w = int(stream.get("width") or 0)
        h = int(stream.get("height") or 0)
        fps_str = str(stream.get("r_frame_rate") or "30/1")
        if "/" in fps_str:
            num, den = fps_str.split("/", 1)
            fps = float(num) / max(float(den), 1e-6)
        else:
            fps = float(fps_str)
        dur_raw = stream.get("duration") or (info.get("format") or {}).get("duration")
        dur = float(dur_raw) if dur_raw not in (None, "N/A") else 0.0
        nframes_raw = stream.get("nb_frames")
        nframes = int(nframes_raw) if nframes_raw not in (None, "N/A") else int(round(dur * fps))
        if dur <= 0.0 and nframes > 0 and fps > 0:
            dur = nframes / fps
        return dur, fps, w, h, nframes
    except Exception:
        return None


def inspect_media(
    media_path: str | Path | Sequence[str | Path],
    *,
    out_dir: str | Path | None = None,
    max_frames: int = 6,
) -> dict[str, Any]:
    """Inspect a photo, video, directory of photos, or list of photos/videos and return visual grounding metadata."""
    # Expand directory or multi-path inputs into a labeled batch inspection + contact sheet
    batch_paths: list[Path] | None = None
    if isinstance(media_path, (list, tuple)):
        expanded: list[Path] = []
        for item in media_path:
            ip = Path(item).resolve()
            if ip.is_dir():
                expanded.extend(sorted(c for c in ip.iterdir() if c.is_file() and c.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS)))
            else:
                expanded.append(ip)
        if not expanded:
            raise FileNotFoundError("no supported image or video files found in media batch")
        if len(expanded) == 1:
            media_path = expanded[0]
        else:
            batch_paths = expanded
    else:
        single = Path(media_path).resolve()
        if single.is_dir():
            found = sorted(c for c in single.iterdir() if c.is_file() and c.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS))
            if not found:
                raise FileNotFoundError(f"no supported image or video files found in directory: {single}")
            if len(found) == 1:
                media_path = found[0]
            else:
                batch_paths = found

    if batch_paths is not None:
        items_meta: list[dict[str, Any]] = []
        tiles: list[tuple[str, Image.Image]] = []
        lums: list[float] = []
        all_mats: list[str] = []
        dest = Path(out_dir).resolve() if out_dir is not None else (batch_paths[0].parent / "media_batch_out")
        for idx, bp in enumerate(batch_paths):
            sub_out = dest / f"item_{idx:02d}" if bp.suffix.lower() in VIDEO_EXTS else None
            meta = inspect_media(bp, out_dir=sub_out, max_frames=max_frames)
            items_meta.append(meta)
            if "mean_luminance" in meta:
                lums.append(float(meta["mean_luminance"]))
            for m in meta.get("suggested_materials", []):
                if m not in all_mats:
                    all_mats.append(m)
            if bp.suffix.lower() in IMAGE_EXTS:
                with Image.open(bp) as im_b:
                    tiles.append((f"#{idx + 1} {bp.name}", im_b.convert("RGB")))
            else:
                sb_path = meta.get("storyboard_png") or meta.get("storyboard")
                if sb_path and Path(sb_path).is_file():
                    with Image.open(sb_path) as im_sb:
                        tiles.append((f"#{idx + 1} {bp.name} (video)", im_sb.convert("RGB")))
        storyboard_path = None
        if tiles:
            dest.mkdir(parents=True, exist_ok=True)
            storyboard_path = str(_make_labeled_contact_sheet(tiles, dest / "storyboard.png"))
        mean_lum = float(np.mean(lums)) if lums else 0.45
        return {
            "ok": True,
            "kind": "media_batch",
            "count": len(items_meta),
            "storyboard_png": storyboard_path,
            "storyboard": storyboard_path,
            "mean_luminance": round(mean_lum, 3),
            "lighting_cue": "bright_outdoor_or_studio" if mean_lum > 0.62 else "indoor_warm_or_shaded",
            "suggested_materials": all_mats[:10],
            "items": items_meta,
        }

    p = Path(media_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"media file not found: {p}")
    ext = p.suffix.lower()

    if ext in IMAGE_EXTS:
        with Image.open(p) as raw_im:
            im = raw_im.convert("RGB")
        w, h = im.size
        arr = np.asarray(im.resize((96, 72)), dtype=float) / 255.0
        mean_lum = float(arr.mean())
        palette = _dominant_palette(im, n_colors=5)
        return {
            "ok": True,
            "kind": "image",
            "path": str(p),
            "width": int(w),
            "height": int(h),
            "aspect": round(w / max(h, 1), 3),
            "mean_luminance": round(mean_lum, 3),
            "lighting_cue": "bright_outdoor_or_studio" if mean_lum > 0.62 else "indoor_warm_or_shaded",
            "palette": palette,
            "suggested_materials": _material_hints_from_palette(palette),
        }

    if ext in VIDEO_EXTS:
        dest = Path(out_dir).resolve() if out_dir is not None else (p.parent / f"{p.stem}_frames")
        dest.mkdir(parents=True, exist_ok=True)
        extracted: list[tuple[float, Image.Image]] = []
        duration_s = 0.0
        fps = 0.0
        w = h = frame_count = 0

        if ext == ".gif":
            with Image.open(p) as gif:
                n_total = int(getattr(gif, "n_frames", 1))
                frame_count = n_total
                w, h = gif.size
                durations_ms = []
                for idx in range(n_total):
                    gif.seek(idx)
                    durations_ms.append(float(gif.info.get("duration", 100)))
                total_ms = sum(durations_ms) or (n_total * 100.0)
                duration_s = total_ms / 1000.0
                fps = n_total / max(duration_s, 1e-3)
                picks = sorted({int(round(i * (n_total - 1) / max(1, min(max_frames, n_total) - 1)))
                                for i in range(min(max_frames, n_total))}) if n_total > 1 else [0]
                cum = np.cumsum([0.0, *durations_ms[:-1]]) / 1000.0
                for idx in picks:
                    gif.seek(idx)
                    extracted.append((float(cum[idx]), gif.convert("RGB").copy()))
        else:
            # Prefer ffmpeg/ffprobe, falling back to OpenCV if installed
            meta = _probe_video_ffmpeg(p)
            if meta is not None:
                import imageio_ffmpeg

                ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
                duration_s, fps, w, h, frame_count = meta
                k = max(1, min(int(max_frames), max(1, frame_count or int(max_frames))))
                times = (
                    [0.0]
                    if k == 1 or duration_s <= 0.05
                    else [round(i * max(0.0, duration_s - 0.05) / (k - 1), 3) for i in range(k)]
                )
                for idx, t_s in enumerate(times):
                    fp = dest / f"frame_{idx:02d}_{t_s:.2f}s.png"
                    fp.unlink(missing_ok=True)
                    decoded = subprocess.run(
                        [ffmpeg, "-y", "-v", "error", "-ss", f"{t_s:.3f}", "-i", str(p), "-frames:v", "1", str(fp)],
                        capture_output=True, check=False,
                    )
                    if decoded.returncode == 0 and fp.is_file():
                        with Image.open(fp) as im_f:
                            extracted.append((t_s, im_f.convert("RGB")))
            else:
                try:
                    import cv2  # type: ignore

                    cap = cv2.VideoCapture(str(p))
                    try:
                        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
                        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                        duration_s = frame_count / max(fps, 1e-3)
                        k = max(1, min(int(max_frames), max(1, frame_count)))
                        picks = sorted({int(round(i * max(0, frame_count - 1) / max(1, k - 1))) for i in range(k)})
                        for idx in picks:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                            ok, bgr = cap.read()
                            if ok:
                                extracted.append((idx / max(fps, 1e-3), Image.fromarray(bgr[:, :, ::-1])))
                    finally:
                        cap.release()
                except Exception as exc:
                    raise RuntimeError(
                        f"cannot decode video {p.name}: install ffmpeg or opencv-python ({exc})"
                    ) from exc

        if not extracted:
            raise RuntimeError(f"failed to extract any frames from video {p}")

        frame_records: list[dict[str, Any]] = []
        for idx, (t_s, im) in enumerate(extracted):
            fp = dest / f"frame_{idx:02d}_{t_s:.2f}s.png"
            if not fp.is_file():
                im.save(fp, format="PNG")
            frame_records.append({"index": idx, "t_s": round(t_s, 3), "path": str(fp)})

        storyboard = _make_storyboard(extracted, dest / "storyboard.png")
        mid_im = extracted[len(extracted) // 2][1]
        palette = _dominant_palette(mid_im, n_colors=5)
        suggested_limit_s = round(max(30.0, min(300.0, max(duration_s, 5.0) * 3.0)), 1)
        return {
            "ok": True,
            "kind": "video",
            "path": str(p),
            "width": int(w or mid_im.width),
            "height": int(h or mid_im.height),
            "duration_s": round(float(duration_s), 3),
            "fps": round(float(fps), 2),
            "frame_count": int(frame_count or len(extracted)),
            "frames": frame_records,
            "storyboard_png": str(storyboard),
            "palette": palette,
            "suggested_materials": _material_hints_from_palette(palette),
            "suggested_limit_s": suggested_limit_s,
        }

    raise ValueError(
        f"unsupported media extension {ext!r}; supported images: {sorted(IMAGE_EXTS)}, videos: {sorted(VIDEO_EXTS)}"
    )


# --------------------------------------------------------------------------- 2. Robot catalog matcher
_ROBOT_CATALOG: tuple[dict[str, Any], ...] = (
    # 7 built-in hardware-protocol kits
    {
        "id": "b601",
        "source": "builtin",
        "case_robot_name": "b601",
        "setting": "station",
        "station_required": True,
        "capabilities": ["arm", "gripper", "camera.wrist"],
        "summary": "Seeed Studio reBot Arm B601-DM: 6-DOF desktop arm with Damiao motors, lime-yellow parallel gripper & RealSense D405 wrist camera.",
        "keywords": ["b601", "b601-dm", "b601dm", "dm", "damiao", "seeed", "rebot", "arm", "desktop", "tabletop", "manipulator", "gripper", "cutlery", "d405", "6dof", "lerobot"],
    },
    {
        "id": "so101",
        "source": "builtin",
        "case_robot_name": "so101",
        "setting": "station",
        "station_required": True,
        "capabilities": ["arm", "gripper", "camera.wrist"],
        "summary": "SO-101 Follower: 5-DOF Feetech STS3215 desktop arm with parallel jaw gripper & wrist camera (LeRobot).",
        "keywords": ["so101", "so-101", "so_101", "feetech", "sts3215", "lerobot", "arm", "desktop", "tabletop", "manipulator", "gripper", "sorting"],
    },
    {
        "id": "lekiwi",
        "source": "builtin",
        "case_robot_name": "lekiwi",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.omni", "arm", "gripper", "camera.front", "camera.wrist"],
        "summary": "LeKiwi: 3-wheel omni-directional mobile manipulator with SO-101 arm, front & wrist cameras (LeRobot).",
        "keywords": ["lekiwi", "mobile", "manipulator", "omni", "wheel", "arm", "carry", "fetch", "pickup", "push", "lerobot", "indoor"],
    },
    {
        "id": "turtlebot3",
        "source": "builtin",
        "case_robot_name": "turtlebot3",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.diff", "lidar", "camera.front"],
        "summary": "TurtleBot3 Burger: differential-drive ROS 2 indoor navigation robot with 360° LDS LiDAR & front camera.",
        "keywords": ["turtlebot", "turtlebot3", "burger", "wheeled", "diff", "differential", "lidar", "ros2", "navigation", "indoor", "vacuum", "roomba", "rover"],
    },
    {
        "id": "crazyflie",
        "source": "builtin",
        "case_robot_name": "crazyflie",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.flight", "camera.front"],
        "summary": "Bitcraze Crazyflie 2.1: lightweight nano quadrotor drone with onboard camera & STM32 firmware.",
        "keywords": ["crazyflie", "drone", "quadrotor", "quadcopter", "fly", "flying", "aerial", "uav", "indoor", "nano"],
    },
    {
        "id": "pupper",
        "source": "builtin",
        "case_robot_name": "pupper",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.legged", "camera.front"],
        "summary": "Stanford Pupper v3: 12-DOF ROS 2 quadruped robot dog with wide-angle fisheye camera.",
        "keywords": ["pupper", "quadruped", "dog", "legged", "four-legged", "ros2", "walk"],
    },
    {
        "id": "microduck",
        "source": "builtin",
        "case_robot_name": "microduck",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.legged", "camera.front"],
        "summary": "Open Duck Mini (MicroDuck): compact bipedal walking robot with articulated head & front camera.",
        "keywords": ["microduck", "duck", "biped", "bipedal", "two-legged", "walker", "small", "humanoid"],
    },
    # 7 Rung-4 suite robots (`suites/standard/robots/`)
    {
        "id": "aloha",
        "source": "suite:standard",
        "case_robot_name": "suites/standard/robots/aloha",
        "setting": "station",
        "station_required": False,
        "capabilities": ["arm.bimanual", "gripper", "camera.overhead", "camera.wrist"],
        "summary": "ALOHA bimanual dual-arm tabletop workstation (Trossen ViperX, LeRobot bridge, Rung-4 qualified).",
        "keywords": ["aloha", "bimanual", "dual-arm", "two-arm", "viperx", "trossen", "tabletop", "kitchen", "manipulation", "lerobot"],
    },
    {
        "id": "franka_panda",
        "source": "suite:standard",
        "case_robot_name": "suites/standard/robots/franka_panda",
        "setting": "station",
        "station_required": False,
        "capabilities": ["arm.7dof", "gripper", "camera.front"],
        "summary": "Franka Emika Panda: 7-DOF collaborative robot arm with parallel gripper (ROS 2 bridge, Rung-4 qualified).",
        "keywords": ["franka", "panda", "7dof", "arm", "industrial", "cobot", "tabletop", "workbench", "drawer", "manipulation", "ros2"],
    },
    {
        "id": "stretch3",
        "source": "suite:standard",
        "case_robot_name": "suites/standard/robots/stretch3",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.diff", "arm.telescoping", "gripper", "camera.front"],
        "summary": "Hello Robot Stretch 3: tall telescoping mobile manipulator for home, office & hospital tasks (ROS 2).",
        "keywords": ["stretch", "stretch3", "hello", "mobile", "manipulator", "home", "hospital", "telescoping", "ros2"],
    },
    {
        "id": "unitree_g1",
        "source": "suite:standard",
        "case_robot_name": "suites/standard/robots/unitree_g1",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.humanoid", "arm.bimanual", "camera.front"],
        "summary": "Unitree G1: full-body bipedal humanoid robot (ROS 2 bridge, Rung-4 qualified).",
        "keywords": ["unitree", "g1", "humanoid", "biped", "walking", "person-sized", "ros2"],
    },
    {
        "id": "unitree_go2",
        "source": "suite:standard",
        "case_robot_name": "suites/standard/robots/unitree_go2",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.legged", "camera.front"],
        "summary": "Unitree Go2: rugged all-terrain quadruped robot dog for stairs, ramps & outdoor sites (ROS 2).",
        "keywords": ["unitree", "go2", "quadruped", "dog", "outdoor", "rough", "terrain", "stairs", "ramps", "inspection", "ros2"],
    },
    {
        "id": "scout_drone",
        "source": "suite:standard",
        "case_robot_name": "suites/standard/robots/scout_drone",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.flight", "camera.front"],
        "summary": "Skydio X2 Scout Drone: outdoor autonomous quadrotor for aerial survey & pursuit (ArduPilot).",
        "keywords": ["skydio", "x2", "scout", "drone", "quadrotor", "uav", "outdoor", "aerial", "survey", "pursuit", "ardupilot"],
    },
    {
        "id": "delivery_rover",
        "source": "suite:standard",
        "case_robot_name": "suites/standard/robots/delivery_rover",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.ackermann", "camera.front"],
        "summary": "Ackermann Delivery Rover: 4-wheel steerable outdoor street/sidewalk courier vehicle (ROS 2).",
        "keywords": ["delivery", "rover", "ackermann", "car", "vehicle", "4-wheel", "street", "road", "courier", "outdoor", "ros2"],
    },
    # Templates & Menagerie
    {
        "id": "template:microros_esp32_car",
        "source": "template",
        "case_robot_name": "./microros_esp32_car",
        "import_cmd": "rtb robots import template:microros_esp32_car --out ./microros_esp32_car --bridge ros2",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.planar", "camera.front", "lidar"],
        "summary": "Compact 4WD micro-ROS ESP32 indoor robot car with 360° 2D LiDAR + upward-angled wide camera (ROS 2).",
        "keywords": ["microros", "micro-ros", "esp32", "car", "4wd", "lidar", "indoor", "ros2", "yahboom", "fishbot", "rover"],
    },
    {
        "id": "template:ackermann_car",
        "source": "template",
        "case_robot_name": "./robot_pkg",
        "import_cmd": "rtb robots import template:ackermann_car --out ./robot_pkg --bridge ros2",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.ackermann", "camera.front"],
        "summary": "Procedural Ackermann 4-wheel car template (zero downloads).",
        "keywords": ["ackermann", "car", "automobile", "sedan", "vehicle", "drive", "driving", "road"],
    },
    {
        "id": "template:vtol",
        "source": "template",
        "case_robot_name": "./robot_pkg",
        "import_cmd": "rtb robots import template:vtol --out ./robot_pkg --bridge px4",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.flight", "camera.front"],
        "summary": "Procedural fixed-wing VTOL aircraft template (PX4 bridge, zero downloads).",
        "keywords": ["vtol", "plane", "fixed-wing", "aircraft", "uav", "px4", "fly"],
    },
    {
        "id": "template:boat",
        "source": "template",
        "case_robot_name": "./robot_pkg",
        "import_cmd": "rtb robots import template:boat --out ./robot_pkg --bridge ardupilot",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.marine", "camera.front"],
        "summary": "Procedural surface vessel / marine ASV boat template (ArduPilot bridge, zero downloads).",
        "keywords": ["boat", "ship", "vessel", "marine", "water", "asv", "usv", "harbor", "dock"],
    },
    {
        "id": "menagerie:universal_robots_ur5e",
        "source": "menagerie",
        "case_robot_name": "./robot_pkg",
        "import_cmd": "rtb robots import menagerie:universal_robots_ur5e --out ./robot_pkg --bridge ros2",
        "setting": "station",
        "station_required": False,
        "capabilities": ["arm.6dof"],
        "summary": "Universal Robots UR5e 6-DOF industrial collaborative arm (MuJoCo Menagerie).",
        "keywords": ["ur5", "ur5e", "universal", "robots", "arm", "industrial", "6dof", "cobot"],
    },
    {
        "id": "menagerie:boston_dynamics_spot",
        "source": "menagerie",
        "case_robot_name": "./robot_pkg",
        "import_cmd": "rtb robots import menagerie:boston_dynamics_spot --out ./robot_pkg --bridge ros2",
        "setting": "floor",
        "station_required": False,
        "capabilities": ["base.legged"],
        "summary": "Boston Dynamics Spot quadruped robot (MuJoCo Menagerie).",
        "keywords": ["spot", "boston", "dynamics", "quadruped", "yellow", "dog", "legged"],
    },
    {
        "id": "menagerie:kuka_iiwa_14",
        "source": "menagerie",
        "case_robot_name": "./robot_pkg",
        "import_cmd": "rtb robots import menagerie:kuka_iiwa_14 --out ./robot_pkg --bridge ros2",
        "setting": "station",
        "station_required": False,
        "capabilities": ["arm.7dof"],
        "summary": "KUKA LBR iiwa 14 7-DOF industrial arm (MuJoCo Menagerie).",
        "keywords": ["kuka", "iiwa", "7dof", "arm", "industrial", "orange"],
    },
)


def match_robot(query: str, *, limit: int = 5) -> dict[str, Any]:
    """Rank RTB built-in kits, suite robots, procedural templates, and Menagerie models matching `query`."""
    low = query.lower().strip()
    tokens = {t for t in re.split(r"[^a-z0-9]+", low) if len(t) >= 2}
    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in _ROBOT_CATALOG:
        score = 0.0
        eid = entry["id"].lower()
        kws = [k.lower() for k in entry["keywords"]]
        if low == eid or any(low == k for k in kws):
            score += 20.0
        if eid.split(":")[-1] in low:
            score += 12.0
        for kw in kws:
            if kw in tokens:
                score += 4.5
            elif len(kw) >= 4 and kw in low:
                score += 2.5
        # Small preference for ready-to-use built-in & suite robots on ties
        if entry["source"] == "builtin":
            score += 0.6
        elif entry["source"].startswith("suite:"):
            score += 0.3
        if score > 0.6:
            scored.append((score, entry))
    scored.sort(key=lambda item: item[0], reverse=True)
    matches = [
        {
            "id": e["id"],
            "score": round(s, 2),
            "source": e["source"],
            "case_robot_name": e["case_robot_name"],
            "setting": e["setting"],
            "station_required": e["station_required"],
            "capabilities": e["capabilities"],
            "summary": e["summary"],
            **({"import_cmd": e["import_cmd"]} if "import_cmd" in e else {}),
        }
        for s, e in scored[: max(1, int(limit))]
    ]
    return {"ok": True, "query": query, "matches": matches}


# --------------------------------------------------------------------------- 3. Workspace / reachability probe
def probe_robot_workspace(
    robot: str,
    *,
    mount: tuple[float, float, float] = (0.0, 0.0, 0.76),
    yaw_deg: float = 0.0,
    points: dict[str, tuple[float, float, float]] | list[tuple[float, float, float]] | None = None,
) -> dict[str, Any]:
    """Query exact reachability & workspace bounds for `robot` mounted at `mount` facing `yaw_deg`."""
    mount_xyz = tuple(float(v) for v in mount)
    yaw_rad = math.radians(float(yaw_deg))
    pts_map: dict[str, tuple[float, float, float]] = {}
    if isinstance(points, dict):
        pts_map = {str(k): tuple(float(x) for x in v) for k, v in points.items()}
    elif isinstance(points, list):
        pts_map = {f"p{i}": tuple(float(x) for x in v) for i, v in enumerate(points)}

    if robot == "b601":
        from ..robots.b601.arm import Arm, hand_down

        arm = Arm(mount_xyz, yaw_rad)
        q0 = np.zeros(6)
        p_grasp, _ = arm.pose(q0, "grasp")
        p_lens, _ = arm.pose(q0, "lens")
        checked: dict[str, Any] = {}
        for pname, p in pts_map.items():
            ok_yaws = [
                deg for deg in range(-180, 180, 15)
                if arm.solve("grasp", p, hand_down(math.radians(deg)), q0) is not None
            ]
            local = arm.local(p)
            checked[pname] = {
                "world_xyz": [round(v, 4) for v in p],
                "local_xyz": [round(float(v), 4) for v in local],
                "dist_m": round(float(np.linalg.norm(local[:2])), 4),
                "reachable": len(ok_yaws) > 0,
                "reachable_yaws_deg": ok_yaws,
            }
        return {
            "ok": True,
            "robot": "b601",
            "setting": "station",
            "station_required": True,
            "mount": list(mount_xyz),
            "yaw_deg": float(yaw_deg),
            "reach_m": round(float(arm.reach), 4),
            "recommended_local_box": {"x_m": [0.12, 0.45], "y_m": [-0.28, 0.28], "z_above_surface_m": [0.008, 0.30]},
            "sit_down_grasp_world": [round(float(v), 4) for v in p_grasp],
            "sit_down_lens_world": [round(float(v), 4) for v in p_lens],
            "points": checked,
            "all_reachable": all(v["reachable"] for v in checked.values()) if checked else True,
        }

    # Generic capability- & traits-driven probe for ALL other built-in kits, suite robots, and imported packages
    from ..core.categories import _kit_class, footprint_radius, imported_traits, own_capabilities

    reach_min, reach_max, z_max = 0.12, 0.40, 0.35
    setting = "floor"
    station_required = False
    has_manipulator = False
    footprint_r = float(footprint_radius(robot) or 0.16)

    traits = imported_traits(robot)
    if traits is not None:
        loco = str(getattr(getattr(traits, "locomotion", None), "kind", "none")).lower()
        is_fixed = bool(getattr(traits, "fixed_base", False)) or loco == "none"
        setting = "station" if is_fixed else "floor"
        station_required = is_fixed
        footprint_r = float(getattr(traits, "footprint_radius_m", footprint_r) or footprint_r)
        manips = list(getattr(traits, "manipulators", None) or ())
        if manips:
            has_manipulator = True
            reach_vals = [float(getattr(m, "reach_m", 0.0) or 0.0) for m in manips]
            if any(v > 0.0 for v in reach_vals):
                reach_max = max(reach_vals)
                reach_min = min(0.18, reach_max * 0.22)
                z_max = reach_max * 0.90
    else:
        kcls = _kit_class(robot)
        caps = own_capabilities(robot)
        is_fixed = bool(getattr(kcls, "fixed", False)) if kcls is not None else ("move" not in caps and "fly" not in caps)
        setting = "station" if is_fixed else "floor"
        station_required = is_fixed
        has_manipulator = bool(is_fixed or ("pick" in caps) or ("grasp" in caps) or ("carry" in caps))
        if kcls is not None and getattr(kcls, "reach", None):
            reach_max = float(kcls.reach)
            reach_min = min(0.14, reach_max * 0.25)
            z_max = reach_max * 0.85

    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rot_t = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    mount_arr = np.asarray(mount_xyz, dtype=float)
    checked = {}
    for pname, p in pts_map.items():
        local = rot_t @ (np.asarray(p, dtype=float) - mount_arr)
        r_xy = float(np.linalg.norm(local[:2]))
        dz = float(local[2])
        if setting == "station":
            ok = reach_min <= r_xy <= reach_max and -0.04 <= dz <= z_max
        elif has_manipulator:
            ok = -0.15 <= dz <= (z_max + 0.35)
        else:
            ok = True
        checked[pname] = {
            "world_xyz": [round(v, 4) for v in p],
            "local_xyz": [round(float(v), 4) for v in local],
            "dist_m": round(r_xy, 4),
            "reachable": bool(ok),
        }
    return {
        "ok": True,
        "robot": robot,
        "setting": setting,
        "station_required": station_required,
        "has_manipulator": has_manipulator,
        "mount": list(mount_xyz),
        "yaw_deg": float(yaw_deg),
        "footprint_radius_m": round(footprint_r, 4),
        "reach_m": round(reach_max, 4),
        "recommended_local_box": {
            "x_m": [round(reach_min, 3), round(reach_max * 0.92, 3)],
            "y_m": [round(-reach_max * 0.68, 3), round(reach_max * 0.68, 3)],
            "z_above_surface_m": [0.008, round(z_max, 3)],
        },
        "points": checked,
        "all_reachable": all(v["reachable"] for v in checked.values()) if checked else True,
    }


# --------------------------------------------------------------------------- 4. One-step task registration
def _copy_if_local_dep(src_path: Path, dest_dir: Path, subdir: str) -> str:
    """Copy a local file or package directory into `dest_dir / subdir / name` and return its relative POSIX path."""
    target_parent = dest_dir / subdir
    target_parent.mkdir(parents=True, exist_ok=True)
    target = target_parent / src_path.name
    if src_path.resolve() != target.resolve():
        if src_path.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(src_path, target)
        else:
            shutil.copy2(src_path, target)
    return f"./{subdir}/{src_path.name}"


def register_task(
    case_path: str | Path,
    *,
    dest_root: str | Path | None = None,
    task_id: str | None = None,
    suite: str | Path | None = None,
    verify: bool = True,
    render_sheet: bool = True,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Validate, soundness-prove, preview-render, and register a custom RTB task bundle into `cases/custom/<id>/`."""
    src_case = Path(case_path).resolve()
    if not src_case.is_file():
        raise FileNotFoundError(f"case file not found: {src_case}")

    # 1. Load & statically audit before touching destination
    from ..core.pairs import require_attempt

    case_obj = load_case(src_case)
    require_attempt(case_obj)
    audit_gate, audit_findings = audit_case(case_obj, strict=False)
    if not audit_gate.passed:
        return {
            "ok": False,
            "error": f"case failed static audit: {audit_gate.detail}",
            "audit": {"passed": False, "detail": audit_gate.detail, "findings": audit_findings},
        }

    tid = (task_id or case_obj.id).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", tid):
        raise ValueError(f"invalid task id {tid!r}; use letters, digits, '-', '_', '.'")

    root = Path(dest_root).resolve() if dest_root is not None else (REPO / "cases" / "custom")
    dest = root / tid
    root.mkdir(parents=True, exist_ok=True)
    dest_case, bench_path = dest / "case.yaml", dest / "bench.yaml"
    seeds = list(case_obj.seeds.dev)
    proof = None
    suite_path = Path(suite).resolve() if suite is not None else None

    # Only direct children with a case.yaml are discoverable. Build one level deeper
    # on the destination filesystem so publishing never exposes a half-written task.
    with Lock.wait_for(root / ".register.tmp"), tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / tid
        backup = root / ".previous" / tid
        if backup.exists():  # interrupted between the two directory renames
            if dest.exists():
                shutil.rmtree(backup)
            else:
                backup.rename(dest)
        if dest.exists():
            if not overwrite:
                raise FileExistsError(f"task directory already exists: {dest} (pass overwrite=True to replace)")
            shutil.copytree(dest, staged)
            for generated in ("proof.json", "case.proof.json", "preview_sheet.png"):
                (staged / generated).unlink(missing_ok=True)
        else:
            staged.mkdir()
        _write_bundle(src_case, case_obj, staged)
        if verify:
            proof = prove(staged / "case.yaml", seeds=seeds, require_reference=False)
            if not proof.passed:
                return {
                    "ok": False,
                    "id": tid,
                    "dest": str(dest),
                    "case_yaml": str(src_case),
                    "error": "task failed soundness proof gates before registration",
                    "proof": proof.model_dump(mode="json"),
                }
            # The loader resolved local paths against the temporary directory.
            for field in ("robot", "world"):
                value = getattr(proof, field)
                if value and Path(value).is_relative_to(staged):
                    setattr(proof, field, str(dest / Path(value).relative_to(staged)))
            proof.save(staged / "proof.json")
        if render_sheet:
            see(staged / "case.yaml", out_png=staged / "preview_sheet.png", view="sheet", width=960, height=720)

        if dest.exists():
            backup.parent.mkdir(exist_ok=True)
            dest.rename(backup)
        try:
            staged.rename(dest)
            if suite_path is not None:
                _append_to_suite(suite_path, dest_case, seeds)
        except BaseException:
            if not staged.exists():
                dest.rename(staged)
            if backup.exists():
                backup.rename(dest)
            raise
        if backup.exists():
            shutil.rmtree(backup)

    return {
        "ok": True,
        "id": tid,
        "dest": str(dest),
        "case_yaml": str(dest_case),
        "bench_yaml": str(bench_path),
        "proof_json": str(dest / "proof.json") if verify else None,
        "preview_sheet": str(dest / "preview_sheet.png") if render_sheet else None,
        "suite_updated": str(suite_path) if suite_path else None,
        "proof": proof.model_dump(mode="json") if proof else None,
        "audit": {"passed": audit_gate.passed, "detail": audit_gate.detail, "findings": audit_findings},
        "next_commands": [
            f"rtb check {bench_path}",
            f"rtb see {tid} -o preview.png --view sheet",
            f"rtb run {dest_case} --clock step_locked",
        ],
    }


def _write_bundle(src_case: Path, case_obj: Case, dest: Path) -> None:
    tid = dest.name

    # Rewrite case YAML into a clean self-contained bundle with relative deps copied alongside
    raw = yaml.safe_load(src_case.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{src_case}: expected a YAML mapping")
    raw = dict(raw)
    raw["id"] = tid
    src_dir = src_case.parent

    # Copy external world YAML if it points to a local file (built-in world names like 'house' stay untouched)
    w_raw = raw.get("world")
    if isinstance(w_raw, str):
        w_cand = Path(w_raw) if Path(w_raw).is_absolute() else (src_dir / w_raw)
        if w_cand.is_file():
            # Keep repo-internal official suite/world paths relative if already inside REPO/suites or REPO/worlds;
            # copy custom local worlds right into the task bundle so the bundle is 100% portable!
            try:
                rel_repo = w_cand.resolve().relative_to(REPO.resolve())
                if rel_repo.parts[0] in ("worlds", "suites"):
                    raw["world"] = rel_repo.as_posix()
                else:
                    shutil.copy2(w_cand, dest / "world.yaml")
                    raw["world"] = "./world.yaml"
            except ValueError:
                shutil.copy2(w_cand, dest / "world.yaml")
                raw["world"] = "./world.yaml"

    # Copy external robot package(s) if local directories
    def _bundle_robot(r_entry: Any) -> Any:
        if isinstance(r_entry, dict) and isinstance(r_entry.get("name"), str):
            rname = r_entry["name"]
            rcand = Path(rname) if Path(rname).is_absolute() else (src_dir / rname)
            if rcand.is_dir() and (rcand / "traits.yaml").is_file():
                try:
                    rel_repo = rcand.resolve().relative_to(REPO.resolve())
                    if rel_repo.parts[0] == "suites":
                        return {**r_entry, "name": rel_repo.as_posix()}
                except ValueError:
                    pass
                return {**r_entry, "name": _copy_if_local_dep(rcand, dest, "robots")}
        return r_entry

    if isinstance(raw.get("robot"), dict):
        raw["robot"] = _bundle_robot(raw["robot"])
    if isinstance(raw.get("robots"), list):
        raw["robots"] = [_bundle_robot(r) for r in raw["robots"]]

    # Copy local object mesh_packages into `./objects/`
    if isinstance(raw.get("objects"), list):
        new_objs = []
        for o in raw["objects"]:
            if isinstance(o, dict) and isinstance(o.get("mesh_package"), str):
                mcand = Path(o["mesh_package"]) if Path(o["mesh_package"]).is_absolute() else (src_dir / o["mesh_package"])
                if mcand.exists():
                    o = {**o, "mesh_package": _copy_if_local_dep(mcand, dest, "objects")}
            new_objs.append(o)
        raw["objects"] = new_objs

    # Copy optional python reference module
    ref = raw.get("reference")
    if isinstance(ref, dict) and ref.get("kind") == "python" and isinstance(ref.get("module"), str):
        mcand = Path(ref["module"]) if Path(ref["module"]).is_absolute() else (src_dir / ref["module"])
        if mcand.is_file():
            shutil.copy2(mcand, dest / mcand.name)
            raw["reference"] = {**ref, "module": f"./{mcand.name}"}

    dest_case = dest / "case.yaml"
    dest_case.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    # Write ready-to-run bench.yaml beside case.yaml
    robot_name = raw["robot"]["name"] if isinstance(raw.get("robot"), dict) else case_obj.kit
    seeds = list(case_obj.seeds.dev or [0])
    bench_path = dest / "bench.yaml"
    bench_path.write_text(
        yaml.safe_dump({"name": tid, "robots": [robot_name], "trials": [{"case": "./case.yaml", "seeds": seeds}]},
                       sort_keys=False),
        encoding="utf-8",
    )


def _append_to_suite(sp: Path, dest_case: Path, seeds: list[int]) -> None:
    with Lock.wait_for(sp.with_name(f".{sp.name}.tmp")):
        if not sp.is_file():
            raise FileNotFoundError(f"suite YAML not found: {sp}")
        sdata = yaml.safe_load(sp.read_text(encoding="utf-8")) or {}
        trials = list(sdata.get("trials") or [])
        try:
            rel_case = dest_case.relative_to(sp.parent).as_posix()
        except ValueError:
            rel_case = str(dest_case)
        if not any(isinstance(t, dict) and t.get("case") in (rel_case, str(dest_case), dest_case.parent.name) for t in trials):
            trials.append({"case": rel_case, "seeds": seeds})
            sdata["trials"] = trials
            with tempfile.TemporaryDirectory(dir=sp.parent) as tmp:
                staged = Path(tmp) / sp.name
                staged.write_text(yaml.safe_dump(sdata, sort_keys=False), encoding="utf-8")
                staged.replace(sp)
