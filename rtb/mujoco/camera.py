"""The robot's camera rig: its configuration, its pose, and the camera that draws what it sees.

- Configuration: a robot option `camera: {hz, width, height, fovy, pitch_deg, pos, samples, quality}` gives the robot
  its front camera, mounted where its adapter says (`camera_mount`); `samples` is the picture's multisampling (default
  4) and `quality` its JPEG quality. A kit (rtb/kits, a real product) has the sheet's camera on
  the body the sheet names, and the case sets only its rate, samples and quality. The robot merges the option over
  `CAMERA_DEFAULTS` (`Robot.camera_config`); this module holds the defaults and the key check.
- The camera (`start_worker`, rtb/render/camera.py): the renderer of its device draws the world's visual model from
  the poses at each frame time, the case's movers, and, as `drawn`, the loose objects and the robot's own links when
  its camera can see them (an arm's gripper; `geoms.py` exports them). With `record_dir`, every frame is also saved
  there. A robot's further cameras (`Robot.camera_views`: LeKiwi's wrist camera) are drawn by the same camera after
  the first, from the same moment's poses, so a robot has one camera whatever cameras it has.
- Poses: `camera_matrix` (a camera mounted on a body) and `look_at` (a spectator's), as [x, y, z, r00..r22] with the
  rotation's columns right, up and backward (MuJoCo's camera frame).
- `FrameDelay`: a product's video latency (`Camera.latency_s`): a frame reaches `observe` only once it is that old.
- `hidden_models`: the visual model's objects a seed leaves out, which the camera hides.

The plant owns the camera (`plant.camera`), asks it for frames and reads the newest one; see rtb/mujoco/plant.py.
"""

from __future__ import annotations

import base64
import copy
import math
from collections import deque
from pathlib import Path

import numpy as np

from ..actors.movers import MoverSet
from ..core.png import png
from ..core.rng import rng_stream
from ..core.world import WorldMap

CAMERA_DEFAULTS = {"hz": 10.0, "width": 640, "height": 480}
CAMERA_KEYS = {
    "hz", "width", "height", "fovy", "pitch_deg", "yaw_deg", "pos", "samples", "quality",
    "noise_std", "blur_radius", "grayscale", "lens", "depth", "seed",
}

# Reference calibrated 222-degree Double-Sphere fisheye (IMX296 + M12 fisheye @ 1400x1050),
# scalable to any camera resolution via `resolve_lens("fisheye", w, h)`.
_FISHEYE_REF = {
    "fx": 228.81,
    "fy": 228.81,
    "cx": 680.0,
    "cy": 479.0,
    "xi": -0.00092,
    "alpha": 0.62007,
    "field_deg": 222.0,
    "ref_w": 1400.0,
    "ref_h": 1050.0,
}


def resolve_lens(lens_opt, width: int, height: int) -> dict | None:
    """Resolve a camera `lens` option (`"fisheye"` / `"double_sphere"` preset or explicit dict) to a `DoubleSphere` dict."""
    if lens_opt is None or lens_opt is False:
        return None
    if isinstance(lens_opt, str):
        key = lens_opt.strip().lower()
        if key in ("fisheye", "double_sphere", "wide_fisheye"):
            sx = float(width) / _FISHEYE_REF["ref_w"]
            sy = float(height) / _FISHEYE_REF["ref_h"]
            s = min(sx, sy)
            return {
                "fx": round(_FISHEYE_REF["fx"] * s, 4),
                "fy": round(_FISHEYE_REF["fy"] * s, 4),
                "cx": round(_FISHEYE_REF["cx"] * sx, 4),
                "cy": round(_FISHEYE_REF["cy"] * sy, 4),
                "xi": _FISHEYE_REF["xi"],
                "alpha": _FISHEYE_REF["alpha"],
                "field_deg": _FISHEYE_REF["field_deg"],
                "width": int(width),
                "height": int(height),
            }
        raise ValueError(f"camera lens: unknown preset {lens_opt!r}; expected 'fisheye' or DoubleSphere dict")
    if isinstance(lens_opt, dict):
        return dict(lens_opt)
    raise ValueError(f"camera lens: expected preset name or dict, got {lens_opt!r}")


def degrade_rgb(
    rgb: np.ndarray,
    *,
    noise_std: float = 0.0,
    blur_radius: float = 0.0,
    grayscale: bool = False,
    quality: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply deterministic cheap-sensor camera degradations (optical blur, monochrome, readout noise, JPEG compression)."""
    has_q = quality is not None and 1 <= int(quality) < 85
    if blur_radius <= 0.0 and not grayscale and noise_std <= 0.0 and not has_q:
        return rgb
    out = np.ascontiguousarray(rgb, dtype=np.uint8)
    if blur_radius > 0.0:
        from PIL import Image, ImageFilter

        im = Image.fromarray(out, mode="RGB").filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
        out = np.asarray(im, dtype=np.uint8)
    if grayscale:
        # Rec.601 luma replicated across 3 channels so RGB/BGR/JPEG consumers stay shape-compatible
        gray = (
            0.299 * out[..., 0].astype(np.float32)
            + 0.587 * out[..., 1].astype(np.float32)
            + 0.114 * out[..., 2].astype(np.float32)
        )
        if noise_std > 0.0:
            # Draw 1-channel monochrome readout noise so R==G==B stays strictly grayscale (zero chromatic speckles!)
            gen = rng if rng is not None else np.random.default_rng(0)
            gray = gray + gen.normal(0.0, float(noise_std), size=gray.shape).astype(np.float32)
        g8 = np.clip(gray + 0.5, 0.0, 255.0).astype(np.uint8)
        out = np.stack([g8, g8, g8], axis=-1)
    elif noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng(0)
        noisy = out.astype(np.float32) + gen.normal(0.0, float(noise_std), size=out.shape).astype(np.float32)
        out = np.clip(noisy + 0.5, 0.0, 255.0).astype(np.uint8)
    if has_q:
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(out, mode="RGB").save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(out)


def depth_limits(robot: str) -> tuple[float, float]:
    """Calibrated near and far limits in metres, shared by live and explicit depth renders."""
    name = (robot or "").lower()
    if "b601" in name:
        return 0.07, 0.50
    if any(k in name for k in ("stretch", "franka", "g1", "aloha")):
        return 0.12, 6.0
    return 0.08, 10.0


class DepthSensor:
    """One sample per primary camera exposure, with an independent stream of sensor noise."""

    def __init__(self, limits: tuple[float, float], seed: int):
        self.near, self.far = limits
        self.seed = seed

    def capture(self, projection, planes: list[np.ndarray], exposure: int) -> dict:
        if len(planes) != len(projection.views):
            raise ValueError("incomplete depth exposure")
        rng = rng_stream(self.seed, "depth", exposure)
        depth = degrade_depth(projection.depth(planes), min_m=self.near, max_m=self.far, rng=rng)
        h, w = depth.shape
        return {"format": "png16_mm", "width": w, "height": h,
                "data": base64.b64encode(encode_depth_png16(depth)).decode("ascii")}


def degrade_depth(
    depth_m: np.ndarray,
    *,
    min_m: float = 0.07,
    max_m: float = 8.0,
    base_noise_m: float = 0.0015,
    quad_noise: float = 0.0025,
    dropout_prob: float = 0.003,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply authentic stereo/ToF metric depth physics: valid range clipping, quadratic noise `a + b*z^2`,
    and sparse flying-pixel / invalid dropout (0.0 m = invalid)."""
    arr = np.asarray(depth_m, dtype=np.float32).copy()
    valid = np.isfinite(arr) & (arr >= float(min_m)) & (arr <= float(max_m))
    gen = rng if rng is not None else np.random.default_rng(0)
    if base_noise_m > 0.0 or quad_noise > 0.0:
        z_safe = np.where(valid, arr, 0.0)
        sigma = float(base_noise_m) + float(quad_noise) * (z_safe * z_safe)
        arr = arr + gen.normal(0.0, 1.0, size=arr.shape).astype(np.float32) * sigma
    if dropout_prob > 0.0:
        valid = valid & (gen.random(size=arr.shape) >= float(dropout_prob))
    valid = valid & (arr >= float(min_m)) & (arr <= float(max_m))
    return np.where(valid, arr, 0.0).astype(np.float32)


def encode_depth_png16(depth_m: np.ndarray, *, min_m: float = 0.05, max_m: float = 10.0) -> bytes:
    """Encode a float32 metric depth map (metres) into lossless 16-bit millimetre PNG (`16UC1`, 0 = out-of-range)."""
    arr = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(arr) & (arr >= float(min_m)) & (arr <= float(max_m))
    mm = np.where(valid, np.clip(np.rint(arr * 1000.0), 1.0, 65535.0), 0.0)
    # PNG Sub is a good predictor for neighbouring depths. Choosing it once avoids
    # Pillow testing several filters per scanline. Predict the two bytes separately.
    h, w = mm.shape
    raw = np.ascontiguousarray(mm, dtype=">u2").view(np.uint8)
    rows = np.empty((h, 1 + 2 * w), dtype=np.uint8)
    rows[:, 0] = 1
    rows[:, 1:3] = raw[:, :2]
    np.subtract(raw[:, 2:], raw[:, :-2], out=rows[:, 3:])
    return png(w, h, rows, bits=16, colour=0, level=1)


def decode_depth_png16(png_bytes: bytes) -> np.ndarray:
    """Decode a 16-bit millimetre depth PNG back into float32 metres (0 mm -> 0.0 m invalid)."""
    return depth_mm(png_bytes).astype(np.float32) * 0.001


def depth_mm(png_bytes: bytes) -> np.ndarray:
    """Native 16UC1 depth, in millimetres, little-endian."""
    import io
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png_bytes)), dtype="<u2")


def checked(option: dict) -> dict:
    """A case's camera option with only keys the rig knows, or the error naming them."""
    unknown = set(option) - CAMERA_KEYS
    if unknown:
        raise ValueError(f"camera: unknown keys {sorted(unknown)}; known: {sorted(CAMERA_KEYS)}")
    return option


def imported_views(traits, options: dict | None = None) -> list[dict]:
    """One synchronized rig for an imported robot. Resolve mounts, rates and dimensions before rendering or sizing it."""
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


def served_hz(option, look: str = "basic", camera=None) -> float | None:
    """Return the delivered camera rate or None if the camera is disabled.

    Basic optics use the configured rate. Calibrated optics require the first camera's measured rate.
    The renderer, operator information and host budget all use this value.
    """
    if option is False:
        return None
    hz = checked({} if option in (None, True) else dict(option)).get("hz", CAMERA_DEFAULTS["hz"])
    if look == "basic":
        return hz
    if camera is None or camera.real_hz is None:
        raise ValueError(f"look {look} serves a camera at its product's own rate, and "
                         f"{'this robot has no camera' if camera is None else camera.name + ' states none'}")
    return float(camera.real_hz)


class FrameDelay:
    """Completed exposures, in capture order. Only the producer advances the bounded history.

    At most ceil(hz * latency) in flight plus a delivered frame and one slot for late captures.
    The camera's lock protects publication and lookup. Strings (the image payloads) are immutable.
    """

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
    """World pose of a camera mounted at `mount_pos` (body frame: x forward, y left, z up), rotated by optional
    `yaw` (CCW around body +z) and pitched by `pitch` radians (negative looks down). Returns [x, y, z, r00..r22]."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    f = np.array([cy * cp, sy * cp, sp])
    u = np.array([-cy * sp, -sy * sp, cp])
    r = np.cross(f, u)
    rc = body_rot @ np.stack([r, u, -f], axis=1)
    p = np.asarray(pos, float) + body_rot @ np.asarray(mount_pos, float)
    return [*p.tolist(), *rc.ravel().tolist()]


def look_at(pos, target) -> list[float]:
    """[x, y, z, r00..r22] for a camera at pos looking at target, with world z up."""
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


def start_worker(world: WorldMap, cfg: dict, movers: MoverSet, drawn: dict | None, npz: bytes | None,
                 hidden: list[str], record_dir: Path | None, views: list[dict] | None = None, shots: bool = False,
                 name: str = "front", robot_name: str = ""):
    """The camera for this world's visual model, started with the movers and what it draws besides the world
    (`drawn` and its meshes `npz`, from `geoms.export_geometry`), through the product's lens where its configuration
    has one (`lens`, look calibrated's: rtb/mujoco/lens.py). `views` are the robot's further cameras (`Robot.camera_views`):
    the same camera draws them after the first, as one part in its renderer. `record_dir`: the robot's `eyes/`,
    where each camera's pictures are kept in a folder of its name (`name` the first's). A kit's camera may ask for its
    pictures uncompressed (`encoding: rgb` in its configuration), and take them itself as they're drawn (`raw`, a
    callable; rtb/render/camera.py), or look at them as they're drawn (`tap`). `shots`: whether it draws pellets'
    streaks and marks (rtb/render/part.py): where a robot fires."""
    from ..render.camera import Camera

    w, h = int(cfg["width"]), int(cfg["height"])
    return Camera(world, width=w, height=h, fovy=float(cfg["fovy"]),
                  samples=int(cfg.get("samples", 4)), quality=int(cfg.get("quality", 85)),
                  movers=[{"name": mv.name, "kind": mv.kind, "radius": mv.radius,
                           "colour": mv.spec.colour, "character": mv.spec.character} for mv in movers],
                  record_dir=record_dir, name=name, robot=drawn, npz=npz, hide=hidden, views=views,
                  encoding=cfg.get("encoding", "jpeg"), raw=cfg.get("raw"), tap=cfg.get("tap"), shots=shots,
                  lens=resolve_lens(cfg.get("lens"), w, h),
                  depth=depth_limits(robot_name) if cfg.get("depth") else None,
                  noise_std=float(cfg.get("noise_std", 0.0)),
                  blur_radius=float(cfg.get("blur_radius", 0.0)),
                  grayscale=bool(cfg.get("grayscale", False)),
                  seed=int(cfg.get("seed", 0)))


def hidden_models(world: WorldMap, seed: int) -> list[str]:
    """The visual model's objects this seed leaves out: the places of per-seed things it does not use."""
    if "layout" not in world.extra:
        return []
    from ..core.layout import fixture_boxes, unchosen
    from ..core.world_layout import layout_of, resolved_placements

    layout = layout_of(world)
    return [p.name for p in unchosen(layout, resolved_placements(layout)[0] + fixture_boxes(layout), seed)]
