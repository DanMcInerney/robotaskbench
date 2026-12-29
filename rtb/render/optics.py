"""A robot's camera rig: its configuration, its poses, its sensors' degradation, and `start`, which makes its `Camera`.
A kit's camera and mount are its sheet's, and a case sets only their rate and quality. A pose is [x, y, z, r00..r22],
the rotation's columns right, up and backward (MuJoCo's camera frame).
"""

from __future__ import annotations

import base64
import copy
import math
from collections import deque
from pathlib import Path

import numpy as np

from ..core.png import png
from ..core.rng import rng_stream

CAMERA_DEFAULTS = {"hz": 10.0, "width": 640, "height": 480}
DEPTH_M = (0.08, 10.0)  # the range of a depth camera whose robot gives none
CAMERA_KEYS = {
    "hz", "width", "height", "fovy", "pitch_deg", "yaw_deg", "pos", "quality",
    "noise_std", "blur_radius", "grayscale", "lens", "depth", "seed",
}

# A calibrated 222-degree Double-Sphere fisheye (IMX296 with an M12 lens, 1400x1050), which `resolve_lens` scales
_FISHEYE = {"fx": 228.81, "fy": 228.81, "cx": 680.0, "cy": 479.0, "xi": -0.00092, "alpha": 0.62007, "field_deg": 222.0}
_FISHEYE_SIZE = (1400.0, 1050.0)


def resolve_lens(lens_opt, width: int, height: int) -> dict | None:
    """A camera's `lens` option, a preset's name or a dict, as a `DoubleSphere` dict."""
    if lens_opt is None or lens_opt is False:
        return None
    if isinstance(lens_opt, dict):
        return dict(lens_opt)
    if str(lens_opt).strip().lower() not in ("fisheye", "double_sphere", "wide_fisheye"):
        raise ValueError(f"camera lens: unknown preset {lens_opt!r}; expected 'fisheye' or DoubleSphere dict")
    sx, sy = width / _FISHEYE_SIZE[0], height / _FISHEYE_SIZE[1]
    by = {"fx": min(sx, sy), "fy": min(sx, sy), "cx": sx, "cy": sy}
    return {**_FISHEYE, **{name: round(_FISHEYE[name] * k, 4) for name, k in by.items()},
            "width": int(width), "height": int(height)}


def degrade_rgb(rgb: np.ndarray, *, noise_std: float = 0.0, blur_radius: float = 0.0, grayscale: bool = False,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """`rng` draws the noise."""
    if blur_radius > 0.0:
        from PIL import Image, ImageFilter

        rgb = np.asarray(Image.fromarray(np.ascontiguousarray(rgb)).filter(ImageFilter.GaussianBlur(blur_radius)))
    if grayscale:
        # Rec.601 luma in all three channels, so every consumer keeps its shape, and one channel's noise in them all
        gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        if noise_std > 0.0:
            gray += rng.standard_normal(gray.shape, dtype=np.float32) * np.float32(noise_std)
        rgb = np.repeat(np.clip(gray + 0.5, 0.0, 255.0).astype(np.uint8)[..., None], 3, axis=-1)
    elif noise_std > 0.0:
        noisy = rng.standard_normal(rgb.shape, dtype=np.float32)
        noisy *= np.float32(noise_std)
        noisy += rgb
        noisy += np.float32(0.5)
        rgb = np.clip(noisy, 0.0, 255.0, out=noisy).astype(np.uint8)
    return rgb


class DepthSensor:
    """A depth camera's range and noise, one draw an exposure. A sample is its millimetres (`mm`, 16UC1 little-endian, 0
    for no reading) and the same as a base64 PNG (`data`), the dearest part, which `png` turns off."""

    def __init__(self, limits: tuple[float, float], seed: int):
        self.near, self.far = limits
        self.seed = seed
        self.png = True

    def capture(self, projection, planes: list[np.ndarray], exposure: int) -> dict:
        if len(planes) != len(projection.views):
            raise ValueError("incomplete depth exposure")
        rng = rng_stream(self.seed, "depth", exposure)
        depth = degrade_depth(projection.depth(planes), min_m=self.near, max_m=self.far, rng=rng)
        mm = np.rint(depth * np.float32(1000.0)).astype("<u2")
        h, w = mm.shape
        return {"format": "png16_mm", "width": w, "height": h, "mm": mm.tobytes(),
                "data": base64.b64encode(png_mm(mm)).decode("ascii") if self.png else None}


def degrade_depth(depth_m: np.ndarray, *, min_m: float, max_m: float, rng: np.random.Generator) -> np.ndarray:
    """A stereo or ToF sensor's noise of 1.5 mm + 0.0025 z², its range, and 0.3 % of its pixels lost (0)."""
    true = np.asarray(depth_m, dtype=np.float32)
    low, high = np.float32(min_m), np.float32(max_m)
    valid = (true >= low) & (true <= high)  # false for a NaN
    arr = np.where(valid, true, np.float32(0.0))
    noise = rng.standard_normal(arr.shape, dtype=np.float32)
    noise *= np.float32(0.0015) + np.float32(0.0025) * (arr * arr)
    arr += noise
    arr *= valid & (arr >= low) & (arr <= high)
    lost = rng.binomial(arr.size, 0.003)  # as many as independent pixels would lose
    arr.flat[rng.choice(arr.size, lost, replace=False, shuffle=False)] = 0.0
    return arr


def png_mm(mm: np.ndarray) -> bytes:
    # The Sub filter predicts neighbouring depths well. Chosen once: Pillow tries several a row.
    h, w = mm.shape
    raw = np.ascontiguousarray(mm, dtype=">u2").view(np.uint8)
    rows = np.empty((h, 1 + 2 * w), dtype=np.uint8)
    rows[:, 0] = 1
    rows[:, 1:3] = raw[:, :2]
    np.subtract(raw[:, 2:], raw[:, :-2], out=rows[:, 3:])
    return png(w, h, rows, bits=16, colour=0, level=1)


def checked(option: dict) -> dict:
    unknown = set(option) - CAMERA_KEYS
    if unknown:
        raise ValueError(f"camera: unknown keys {sorted(unknown)}; known: {sorted(CAMERA_KEYS)}")
    return option


def imported_views(traits, options: dict | None = None) -> list[dict]:
    """An imported robot's cameras, the primary first, resolved before anything is drawn or sized."""
    options = options or {}
    option = options.get("camera")
    sensors = options.get("sensors") or {}
    cameras = [s for s in traits.sensors if s.kind in ("camera", "rgbd")]
    if not traits.camera_enabled(options):
        return []
    overrides = checked(dict(option)) if isinstance(option, dict) else {}
    if not cameras:  # explicit camera option on a package without a declared mount
        from ..robots.traits import SensorTrait

        cameras = [SensorTrait(name="front", kind="camera", hz=CAMERA_DEFAULTS["hz"])]
    primary = next((c for c in cameras if c.name in ("front", "head", "overhead")), cameras[0])
    hz = float(overrides.get("hz", primary.hz))
    views = []
    for camera in [primary, *(c for c in cameras if c is not primary)]:
        ex = camera.extra
        if camera is not primary:
            pos, pitch, fovy = (0.0, 0.0, 0.04), -15.0, 72.0
        elif ex or camera.kind == "rgbd":
            pos, pitch, fovy = (0.12, 0.0, 0.14), -12.0, 74.0
        elif traits.locomotion.kind in ("rotor", "vtol"):
            pos, pitch, fovy = (0.14, 0.0, -0.04), -28.0, 78.0
        elif traits.fixed_base:
            pos, pitch, fovy = (0.08, 0.0, 0.36), -32.0, 72.0
        else:
            pos = (max(0.14, traits.footprint_radius_m * 0.65), 0.0, max(0.16, traits.height_m * 0.55))
            pitch, fovy = -10.0, 74.0
        cfg = {
            "name": camera.name, "body": camera.body or traits.root_body, "hz": hz,
            "width": int(ex.get("width", ex.get("w", CAMERA_DEFAULTS["width"]))),
            "height": int(ex.get("height", ex.get("h", CAMERA_DEFAULTS["height"]))),
            "pos": tuple(ex.get("pos", pos)), "pitch_deg": float(ex.get("pitch_deg", pitch)),
            "yaw_deg": float(ex.get("yaw_deg", 0.0)), "fovy": float(ex.get("fovy", fovy)),
            "depth": False,
        }
        if camera is primary:
            cfg["depth"] = camera.kind == "rgbd" or bool(ex.get("depth"))
            if "lens" in ex:
                cfg["lens"] = ex["lens"]
            cfg.update(overrides)
            if "depth" in sensors:
                cfg["depth"] = sensors["depth"] is not False
        views.append(cfg)
    return views


def served_hz(option, camera=None) -> float | None:
    """The rate a robot's camera is served at, or None if it is off: its sheet's, else the case's, else the default."""
    if option is False:
        return None
    asked = checked({} if option in (None, True) else dict(option)).get("hz", CAMERA_DEFAULTS["hz"])
    return asked if camera is None or camera.hz is None else float(camera.hz)


class FrameDelay:
    """Completed frames, given only once they are `latency_s` old. The camera's lock guards it."""

    def __init__(self, latency_s: float = 0.0, hz: float = CAMERA_DEFAULTS["hz"]):
        self.latency_s = latency_s
        self.frames: deque[dict] = deque(maxlen=math.ceil(hz * latency_s) + 2 if latency_s else 1)

    def push(self, frame: dict) -> None:
        self.frames.append(frame)

    def ready(self, now: float) -> dict | None:
        for frame in reversed(self.frames):
            if frame["t"] + self.latency_s <= now + 1e-9:
                return copy.deepcopy(frame)
        return None


def camera_matrix(pos, body_rot: np.ndarray, mount_pos, pitch: float, yaw: float = 0.0) -> list[float]:
    """The world pose of a camera at `mount_pos` in its body's frame (x forward, y left, z up), turned by `yaw` (CCW
    about +z) and `pitch` (negative looks down), in radians."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    f = np.array([cy * cp, sy * cp, sp])
    u = np.array([-cy * sp, -sy * sp, cp])
    r = np.cross(f, u)
    rc = body_rot @ np.stack([r, u, -f], axis=1)
    p = np.asarray(pos, float) + body_rot @ np.asarray(mount_pos, float)
    return [*p.tolist(), *rc.ravel().tolist()]


def look_at(pos, target) -> list[float]:
    """The pose of a camera at `pos` looking at `target`, world z up."""
    p, t = np.asarray(pos, float), np.asarray(target, float)
    f = t - p
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    if np.linalg.norm(r) < 1e-6:  # straight down: image up is +y
        r = np.array([1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    rot = np.stack([r, u, -f], axis=1)
    return [*p.tolist(), *rot.ravel().tolist()]


def camera_pose(adapter, cfg: dict, *, data=None) -> list[float]:
    pos, rot = adapter.camera_frame(data=data)
    return camera_matrix(pos, rot, cfg["pos"], math.radians(cfg["pitch_deg"]), math.radians(cfg.get("yaw_deg", 0.0)))


def start(world: Path, models: list[bytes], cfg: dict, adapter, record_dir: Path | None):
    """The camera of `adapter`'s robot as `cfg` has it, drawing the trial's `models` in `world`."""
    from .camera import Camera

    w, h = int(cfg["width"]), int(cfg["height"])
    return Camera(world, models, width=w, height=h, fovy=float(cfg["fovy"]), quality=int(cfg.get("quality", 85)),
                  record_dir=record_dir, name=adapter.camera_name, views=adapter.camera_views(),
                  encoding=cfg.get("encoding", "jpeg"), raw=bool(cfg.get("raw")), tap=cfg.get("tap"),
                  lens=resolve_lens(cfg.get("lens"), w, h),
                  depth=cfg.get("depth_m", DEPTH_M) if cfg.get("depth") else None,
                  noise_std=float(cfg.get("noise_std", 0.0)), blur_radius=float(cfg.get("blur_radius", 0.0)),
                  grayscale=bool(cfg.get("grayscale", False)), seed=int(cfg.get("seed", 0)))
