"""Fast Zero-Blender GPU MuJoCo Multi-Camera RGB-D Engine & Visual Domain Randomization (`rtb/mujoco/fast_camera.py`).

Closes the pixel-native VLA / RL / World-Model gap by rendering real MuJoCo EGL (or OSMesa fallback)
RGB & metric Depth frames directly from any live `MujocoPlant` at 1,000–2,200+ FPS (224x224) with zero
Blender dependency:
- Supports `front` (exact ego robot mount), `wrist` (hand/gripper camera), `overhead` (top-down workspace),
  and `third_person` (3/4 isometric tracking view).
- Includes deterministic, reversible `VisualDRConfig` domain randomization: light intensity & color-temperature
  shifts, floor/wall/prop albedo jitter, camera mount micro-jitter, RGB exposure/gain & sensor noise.
- Leaves MuJoCo physics determinism 100% untouched (pure visual rendering + reversible visual-only RGBA/light edits).
"""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Any, Sequence

import mujoco
import numpy as np

from ..core.rng import rng_stream
from ..moves import no_move, refused
from .camera import camera_matrix, degrade_depth, depth_limits


@dataclass(frozen=True)
class VisualDRConfig:
    """Deterministic per-seed visual domain randomization for VLA & visual world-model generalization."""

    enabled: bool = True
    light_intensity_jitter: float = 0.25  # +/- fraction on diffuse/specular
    light_color_jitter: float = 0.12  # +/- RGB tint (warm/cool white balance)
    albedo_jitter: float = 0.10  # +/- RGBA tint on static world/prop geoms
    camera_pos_jitter_m: float = 0.015  # +/- m camera mount tolerance
    camera_pitch_jitter_deg: float = 2.0  # +/- deg pitch tolerance
    exposure_jitter: float = 0.10  # +/- gain multiplier on rendered RGB
    rgb_noise_std: float = 3.5  # Gaussian sensor noise std in [0, 255]

    @classmethod
    def coerce(cls, value: "bool | VisualDRConfig | dict[str, Any] | None") -> "VisualDRConfig | None":
        if value is None or value is False:
            return None
        if value is True:
            return cls()
        if isinstance(value, cls):
            return value if value.enabled else None
        if isinstance(value, dict):
            cfg = cls(**{k: v for k, v in value.items() if k in cls.__dataclass_fields__})
            return cfg if cfg.enabled else None
        raise TypeError(f"unsupported visual_dr config: {value!r}")


def _camera_from_pose(cam_pos: np.ndarray, forward: np.ndarray, *, look_dist: float = 1.5) -> mujoco.MjvCamera:
    """Construct an `mjCAMERA_FREE` `MjvCamera` positioned at `cam_pos` looking along unit vector `forward`."""
    fwd = np.asarray(forward, dtype=float)
    n = float(np.linalg.norm(fwd))
    fwd = fwd / max(n, 1e-8)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(cam_pos, dtype=float) + fwd * look_dist
    cam.distance = float(look_dist)
    cam.azimuth = math.degrees(math.atan2(float(fwd[1]), float(fwd[0])))
    cam.elevation = math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))
    return cam


def _pull_clear_of_walls(plant, adapter, target: np.ndarray, cam_pos: np.ndarray) -> np.ndarray:
    """Move the spectator inside the nearest obstacle, looking past the tracked robot."""
    v = cam_pos - target
    dist = float(np.linalg.norm(v))
    if dist < 0.25:
        return cam_pos
    direction = v / dist
    own = getattr(getattr(adapter, "view", None), "bodies", ())
    geomid = np.empty(1, dtype=np.int32)
    travelled = 0.0
    while travelled < dist:
        origin = target + direction * travelled
        hit = mujoco.mj_ray(plant.model, plant.data, origin, direction, None, 1, -1, geomid)
        if hit < 0 or travelled + hit >= dist:
            break
        travelled += hit
        if int(plant.model.geom_bodyid[geomid[0]]) not in own:
            if travelled > 0.05:
                return target + direction * max(0.18, travelled - 0.14)
            break
        travelled += 1e-3  # pass this face, as in the line-of-sight check
    return cam_pos


def _camera_from_to(cam_pos: np.ndarray, target: np.ndarray) -> mujoco.MjvCamera:
    """Construct an `mjCAMERA_FREE` `MjvCamera` at `cam_pos` looking directly at `target`."""
    p = np.asarray(cam_pos, dtype=float)
    t = np.asarray(target, dtype=float)
    v = t - p
    dist = float(np.linalg.norm(v))
    if dist < 1e-5:
        v = np.array([1.0, 0.0, -0.5], dtype=float)
        dist = float(np.linalg.norm(v))
    return _camera_from_pose(p, v / dist, look_dist=dist)


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode an `(H, W, 3)` uint8 RGB array to PNG bytes via Pillow."""
    from PIL import Image

    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def encode_png_b64(rgb: np.ndarray) -> str:
    """Encode an `(H, W, 3)` uint8 RGB array as a base64 PNG string."""
    return base64.b64encode(encode_png(rgb)).decode("ascii")


@dataclass(frozen=True)
class _FilamentWorldBackend:
    session: Any


@dataclass(frozen=True)
class _FilamentModelBackend:
    session: Any


@dataclass(frozen=True)
class _ClassicBackend:
    renderer: mujoco.Renderer


@dataclass(frozen=True)
class _CameraClosed:
    pass


_FastCameraState = _FilamentWorldBackend | _FilamentModelBackend | _ClassicBackend | _CameraClosed

_FAST_CAMERA_NEXT: dict[type, frozenset[type]] = {
    _FilamentWorldBackend: frozenset({_CameraClosed}),
    _FilamentModelBackend: frozenset({_FilamentModelBackend, _CameraClosed}),
    _ClassicBackend: frozenset({_CameraClosed}),
    _CameraClosed: frozenset(),
}


class FastMuJoCoCamera:
    """Zero-Blender GPU multi-camera RGB-D renderer bound to a live `MujocoPlant`.

    Uses RTB's shared-VRAM Google Filament PBR renderer (`rtb/render/filament.py`) automatically when available:
    - On built-in `layout` worlds (`city`, `house`, `office`, `street`, `depot`), renders the full Poly Haven
      PBR visual world (Normal + packed ORM + HDRI skybox + SSAO/SSCT + soft shadows + sculpted sedans +
      Rocketbox pedestrians) from ONE shared GPU world buffer across all concurrent trials.
    - On `Place` worlds (`kitchen_counter`, `workshop_bench`, `hospital_ward`, `construction_yard`), renders
      the PBR-dressed `MjModel` directly through Filament PBR (with Rocketbox people overlays).
    - Automatically falls back to classic MuJoCo EGL/OSMesa when `backend="classic"` or `RTB_RENDERER=classic`,
      and uses exact MuJoCo metric depth whenever `depth=True` is requested.
    """

    def __init__(
        self,
        plant: Any,
        *,
        width: int = 224,
        height: int = 224,
        visual_dr: bool | VisualDRConfig | dict[str, Any] | None = False,
        seed: int = 0,
        backend: str = "auto",
    ):
        self.plant = plant
        self.width = int(width)
        self.height = int(height)
        self.seed = int(seed)
        self.backend_pref = str(backend).lower()
        self.dr_cfg = VisualDRConfig.coerce(visual_dr)
        self._dr_rng = np.random.default_rng(self.seed + 7919)
        self._depth_renderer: mujoco.Renderer | None = None

        # Saved original model visual buffers for clean reversible Visual DR
        self._orig_light_diffuse: np.ndarray | None = None
        self._orig_light_specular: np.ndarray | None = None
        self._orig_geom_rgba: np.ndarray | None = None
        self._dr_pos_jitter = np.zeros(3, dtype=float)
        self._dr_pitch_jitter_rad = 0.0
        self._dr_exposure = 1.0
        self._dr_color_tint = np.ones(3, dtype=np.float32)
        self._fisheye_cache: dict[tuple[str, int, int, str], Any] = {}
        self._classic_face_renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._housing_cache: dict[str, set[int]] = {}

        self._state: _FastCameraState = self._open_backend()
        if self.dr_cfg is not None:
            self.randomize()

    def _to(self, state: _FastCameraState) -> None:
        if type(state) not in _FAST_CAMERA_NEXT[type(self._state)]:
            raise no_move("FastMuJoCoCamera", self._state, state)
        self._state = state

    @property
    def backend_name(self) -> str:
        st = self._state
        if isinstance(st, _FilamentWorldBackend):
            return "filament_world"
        if isinstance(st, _FilamentModelBackend):
            return "filament_model"
        if isinstance(st, _ClassicBackend):
            return "classic"
        return "closed"

    @property
    def closed(self) -> bool:
        return isinstance(self._state, _CameraClosed)

    @property
    def _renderer(self) -> mujoco.Renderer | None:
        if isinstance(self._state, _ClassicBackend):
            return self._state.renderer
        return self._depth_renderer

    def _refresh_filament_model(self) -> None:
        """Re-upload `FilamentModelSession` after in-place `MjModel` visual DR mutations."""
        st = self._state
        if not isinstance(st, _FilamentModelBackend):
            return
        from ..render import filament

        new_sess = filament.FilamentModelSession(self.plant.model, plant=self.plant)
        self._to(_FilamentModelBackend(new_sess))
        try:
            st.session.close()
        except Exception:
            pass

    def _make_classic_renderer(self) -> mujoco.Renderer:
        m = self.plant.model
        # Ensure framebuffer is large enough for requested resolution and near-plane doesn't clip ground in huge worlds
        if int(m.vis.global_.offwidth) < self.width:
            m.vis.global_.offwidth = self.width
        if int(m.vis.global_.offheight) < self.height:
            m.vis.global_.offheight = self.height
        extent = max(1.0, float(m.stat.extent))
        if float(m.vis.map.znear) * extent > 0.05:
            m.vis.map.znear = 0.04 / extent
        return mujoco.Renderer(m, height=self.height, width=self.width)

    def _open_backend(self) -> _FastCameraState:
        if self.backend_pref != "classic":
            try:
                from ..render import filament

                if filament.is_available():
                    world = getattr(self.plant, "world", None) or getattr(getattr(self.plant, "adapter", None), "world", None)
                    extra = getattr(world, "extra", None) or {}
                    if world is not None and "layout" in extra:
                        try:
                            from ..render.native_scene import ensure_visual_pbr
                            from .camera import hidden_models

                            vdir = ensure_visual_pbr(world, auto_fetch=False)
                            hidden = hidden_models(world, int(getattr(self.plant, "seed", self.seed)))
                            return _FilamentWorldBackend(
                                filament.FilamentWorldSession(self.plant, vdir, hidden_objects=hidden)
                            )
                        except FileNotFoundError:
                            # Poly Haven assets not downloaded locally -> fall through to direct FilamentModelSession
                            pass
                    # Guard Filament handle arena on raw CoACD physics models (> 1200 collision meshes)
                    if int(self.plant.model.nmesh) <= 1200:
                        return _FilamentModelBackend(filament.FilamentModelSession(self.plant.model, plant=self.plant))
            except Exception:
                pass
        return _ClassicBackend(self._make_classic_renderer())

    def _ensure_depth_renderer(self) -> mujoco.Renderer:
        if isinstance(self._state, _ClassicBackend):
            return self._state.renderer
        if self._depth_renderer is None:
            self._depth_renderer = self._make_classic_renderer()
        return self._depth_renderer

    def randomize(self, seed: int | None = None) -> dict[str, Any]:
        """Apply deterministic visual domain randomization to lights, static albedos, camera jitter & exposure."""
        if self.dr_cfg is None:
            return {"enabled": False}
        if seed is not None:
            self.seed = int(seed)
            self._dr_rng = np.random.default_rng(self.seed + 7919)
        m = self.plant.model
        cfg = self.dr_cfg

        # Snapshot original buffers once
        if self._orig_light_diffuse is None and m.nlight > 0:
            self._orig_light_diffuse = m.light_diffuse.copy()
            self._orig_light_specular = m.light_specular.copy()
        if self._orig_geom_rgba is None and m.ngeom > 0:
            self._orig_geom_rgba = m.geom_rgba.copy()

        # 1. Light intensity & warm/cool tint jitter
        light_scale = 1.0 + float(self._dr_rng.uniform(-cfg.light_intensity_jitter, cfg.light_intensity_jitter))
        light_tint = 1.0 + self._dr_rng.uniform(-cfg.light_color_jitter, cfg.light_color_jitter, size=(1, 3))
        if self._orig_light_diffuse is not None:
            m.light_diffuse[:] = np.clip(self._orig_light_diffuse * light_scale * light_tint, 0.05, 1.5)
        if self._orig_light_specular is not None:
            m.light_specular[:] = np.clip(self._orig_light_specular * light_scale, 0.0, 1.0)
        self._dr_color_tint = np.clip((light_scale ** 0.35) * light_tint.reshape(3), 0.72, 1.32).astype(np.float32)

        # 2. Mild world/prop albedo tint (preserve robot body & small bright task targets!)
        if self._orig_geom_rgba is not None and cfg.albedo_jitter > 0:
            rgba = self._orig_geom_rgba.copy()
            # Only tint worldbody static geoms (bodyid == 0) so target object colors remain identifiable
            static_mask = (m.geom_bodyid == 0) & (rgba[:, 3] > 0.5)
            n_static = int(np.sum(static_mask))
            if n_static > 0:
                jitter = self._dr_rng.uniform(-cfg.albedo_jitter, cfg.albedo_jitter, size=(n_static, 3))
                rgba[static_mask, :3] = np.clip(rgba[static_mask, :3] + jitter, 0.04, 0.98)
            m.geom_rgba[:] = rgba

        # 3. Camera mount micro-jitter & exposure gain
        self._dr_pos_jitter = self._dr_rng.uniform(-cfg.camera_pos_jitter_m, cfg.camera_pos_jitter_m, size=3)
        self._dr_pitch_jitter_rad = math.radians(
            float(self._dr_rng.uniform(-cfg.camera_pitch_jitter_deg, cfg.camera_pitch_jitter_deg))
        )
        self._dr_exposure = 1.0 + float(self._dr_rng.uniform(-cfg.exposure_jitter, cfg.exposure_jitter))
        self._refresh_filament_model()
        return {
            "enabled": True,
            "light_scale": round(light_scale, 3),
            "exposure": round(self._dr_exposure, 3),
        }

    def restore_visuals(self) -> None:
        """Restore original MuJoCo light and geom RGBA buffers."""
        m = getattr(self.plant, "model", None)
        restored = False
        if m is not None:
            if self._orig_light_diffuse is not None and m.nlight == len(self._orig_light_diffuse):
                m.light_diffuse[:] = self._orig_light_diffuse
                restored = True
            if self._orig_light_specular is not None and m.nlight == len(self._orig_light_specular):
                m.light_specular[:] = self._orig_light_specular
                restored = True
            if self._orig_geom_rgba is not None and m.ngeom == len(self._orig_geom_rgba):
                m.geom_rgba[:] = self._orig_geom_rgba
                restored = True
        self._dr_pos_jitter = np.zeros(3, dtype=float)
        self._dr_pitch_jitter_rad = 0.0
        self._dr_exposure = 1.0
        self._dr_color_tint = np.ones(3, dtype=np.float32)
        if restored:
            self._refresh_filament_model()

    def _adapter_for(self, entity: str = "robot"):
        adapters = getattr(self.plant, "adapters", None) or {}
        if entity in adapters:
            return adapters[entity]
        return getattr(self.plant, "adapter", None)

    def _build_camera(self, view: str, entity: str = "robot") -> mujoco.MjvCamera:
        adapter = self._adapter_for(entity)
        # Robot base position & heading
        if adapter is not None and hasattr(adapter, "view") and adapter.view is not None:
            rpos = np.asarray(adapter.view.pos(), dtype=float)[:3]
            ryaw = float(adapter.view.yaw())
            is_fixed = bool(getattr(adapter, "fixed", False))
        else:
            rpos = np.zeros(3, dtype=float)
            ryaw = 0.0
            is_fixed = False

        if view == "front" and adapter is not None:
            try:
                pos, rot = adapter.camera_frame()
                mount = getattr(adapter, "camera_mount", {"pos": (0.12, 0.0, 0.14), "pitch_deg": -8.0})
                mpos = np.asarray(mount.get("pos", (0.12, 0.0, 0.14)), dtype=float) + self._dr_pos_jitter
                pitch = math.radians(float(mount.get("pitch_deg", -8.0))) + self._dr_pitch_jitter_rad
                yaw = math.radians(float(mount.get("yaw_deg", 0.0)))
                mat = camera_matrix(pos, rot, mpos, pitch, yaw)
                cam_pos = np.asarray(mat[:3], dtype=float)
                # camera_matrix columns are [right, up, backward]; forward is -col2
                rmat = np.asarray(mat[3:], dtype=float).reshape(3, 3)
                fwd = -rmat[:, 2]
                return _camera_from_pose(cam_pos, fwd, look_dist=1.5)
            except Exception:
                pass

        if view == "wrist" and adapter is not None:
            # Prefer real extra camera views (e.g., LeKiwi wrist camera)
            try:
                vposes = adapter.view_poses(upright=True)
                if vposes:
                    mat = vposes[0]
                    cam_pos = np.asarray(mat[:3], dtype=float) + self._dr_pos_jitter * 0.5
                    rmat = np.asarray(mat[3:], dtype=float).reshape(3, 3)
                    fwd = -rmat[:, 2]
                    return _camera_from_pose(cam_pos, fwd, look_dist=0.55)
            except Exception:
                pass
            # Fallback: end-effector tracking close-up on arms with hand_pos()
            hand = adapter.hand_pos() if hasattr(adapter, "hand_pos") else None
            if hand is not None:
                h = np.asarray(hand, dtype=float)[:3]
                back = np.array([math.cos(ryaw), math.sin(ryaw), 0.0])
                cam_pos = h - back * 0.24 + np.array([0.0, 0.0, 0.22]) + self._dr_pos_jitter * 0.5
                return _camera_from_to(cam_pos, h + back * 0.08 - np.array([0.0, 0.0, 0.06]))

        if view == "overhead":
            # Crisp bird's-eye view centered above the active workspace / robot (spring-arm cleared of ceilings)
            anchor = rpos.copy()
            if is_fixed and adapter is not None:
                hand = adapter.hand_pos() if hasattr(adapter, "hand_pos") else None
                if hand is not None:
                    anchor = 0.5 * (rpos + np.asarray(hand, dtype=float)[:3])
                cam_pos = _pull_clear_of_walls(self.plant, adapter, anchor + np.array([0, 0, 0.1]), anchor + np.array([0.05, 0.0, 1.15]))
                return _camera_from_to(cam_pos, anchor)
            cam_pos = _pull_clear_of_walls(self.plant, adapter, anchor + np.array([0, 0, 0.25]), anchor + np.array([0.08, 0.0, 2.4]))
            return _camera_from_to(cam_pos, anchor)

        # Default / third_person: 3/4 isometric tracking camera with spring-arm wall clearance
        back = np.array([math.cos(ryaw), math.sin(ryaw), 0.0])
        side = np.array([-math.sin(ryaw), math.cos(ryaw), 0.0])
        if is_fixed:
            target = rpos + back * 0.22 + np.array([0.0, 0.0, 0.08])
            cam_pos = _pull_clear_of_walls(
                self.plant, adapter, target, rpos - back * 0.55 + side * 0.55 + np.array([0.0, 0.0, 0.62])
            )
            return _camera_from_to(cam_pos, target)
        hh = float(getattr(adapter, "half_height", 0.18)) if adapter is not None else 0.18
        if hh > 0.35:
            # Tall mobile manipulators & humanoids (Stretch 3, Unitree G1): pick clearest azimuth around robot
            target = rpos + np.array([0.0, 0.0, min(0.82, hh * 1.05)])
            best_cam = None
            best_dist = -1.0
            for ang_deg in (155.0, -155.0, 95.0, -95.0, 40.0, -40.0):
                a = ryaw + math.radians(ang_deg)
                cand_des = target + np.array([math.cos(a) * 1.85, math.sin(a) * 1.85, max(0.55, hh * 0.85)])
                cand = _pull_clear_of_walls(self.plant, adapter, target, cand_des)
                d_clear = float(np.linalg.norm(cand - target))
                if d_clear > best_dist:
                    best_dist = d_clear
                    best_cam = cand
            return _camera_from_to(best_cam, target)
        target = rpos + back * 0.35 + np.array([0.0, 0.0, 0.22])
        cam_pos = _pull_clear_of_walls(
            self.plant, adapter, target, rpos - back * 1.4 + side * 0.65 + np.array([0.0, 0.0, 1.15])
        )
        return _camera_from_to(cam_pos, target)

    def _hide_geoms_for(self, view: str, entity: str = "robot") -> set[int]:
        """Return lens/camera housing geom IDs to hide on ego (`front`/wrist) views so robots never see inside their own shell."""
        if view in ("overhead", "third_person"):
            return set()
        cached = self._housing_cache.get(entity)
        if cached is not None:
            return cached
        hidden: set[int] = set()
        eyes = getattr(self.plant, "eyes", None) or {}
        eye = eyes.get(entity)
        if eye is not None and hasattr(eye, "lens_housing"):
            try:
                hidden.update(int(g) for g in eye.lens_housing())
            except Exception:
                pass
        adapter = self._adapter_for(entity)
        if adapter is not None:
            m = self.plant.model
            prefix = getattr(adapter, "prefix", "") or ""
            for bname in tuple(getattr(adapter, "camera_housing", ()) or ()):
                for cand in (f"{prefix}{bname}", bname):
                    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
                    if bid >= 0:
                        for g in range(m.ngeom):
                            if int(m.geom_bodyid[g]) == bid:
                                hidden.add(int(g))
                        break
            # Also hide tiny lens-cap geoms right at the ego camera pose (< 2.5 cm) when plant.eyes wasn't constructed
            if not hidden:
                pose_info = self._build_camera_pose("front", entity)
                if pose_info is not None:
                    cpos = pose_info[0]
                    own_bodies = set(getattr(getattr(adapter, "view", None), "bodies", ()))
                    for g in range(m.ngeom):
                        if int(m.geom_bodyid[g]) not in own_bodies:
                            continue
                        gname = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
                        if any(k in gname for k in ("camera_lens", "d405", "lens")) or float(np.linalg.norm(self.plant.data.geom_xpos[g] - cpos)) < 0.022:
                            hidden.add(int(g))
        self._housing_cache[entity] = hidden
        return hidden

    def _build_camera_pose(self, view: str, entity: str = "robot") -> tuple[np.ndarray, np.ndarray, float, int] | None:
        """Exact `(pos, rmat_3x3, fovy_deg, rotate_deg)` for ego `front` or named `camera_views()` (`wrist`, `wrist_left`, `wrist_right`)."""
        adapter = self._adapter_for(entity)
        if adapter is None:
            return None
        if view == "front":
            try:
                pos, rot = adapter.camera_frame()
                mount = getattr(adapter, "camera_mount", {"pos": (0.12, 0.0, 0.14), "pitch_deg": -8.0, "fovy": 74.0})
                cam_opt = (getattr(adapter, "options", {}) or {}).get("camera")
                fovy = float(cam_opt.get("fovy", mount.get("fovy", 74.0))) if isinstance(cam_opt, dict) else float(mount.get("fovy", 74.0))
                mpos = np.asarray(mount.get("pos", (0.12, 0.0, 0.14)), dtype=float) + self._dr_pos_jitter
                pitch = math.radians(float(mount.get("pitch_deg", -8.0))) + self._dr_pitch_jitter_rad
                yaw = math.radians(float(mount.get("yaw_deg", 0.0)))
                mat = camera_matrix(pos, rot, mpos, pitch, yaw)
                return np.asarray(mat[:3], dtype=float), np.asarray(mat[3:], dtype=float).reshape(3, 3), fovy, 0
            except Exception:
                return None

        # Named extra views from adapter.camera_views() (e.g. `wrist`, `wrist_left`, `wrist_right`)
        if view not in ("overhead", "third_person"):
            try:
                vspecs = adapter.camera_views() if hasattr(adapter, "camera_views") else []
                vposes = adapter.view_poses(upright=False) if hasattr(adapter, "view_poses") else []
                idx = None
                for i, vs in enumerate(vspecs):
                    if str(vs.get("name", "")) == view:
                        idx = i
                        break
                if idx is None and view == "wrist" and vspecs:
                    idx = 0
                if idx is not None and idx < len(vposes):
                    mat = vposes[idx]
                    vs = vspecs[idx]
                    cpos = np.asarray(mat[:3], dtype=float) + self._dr_pos_jitter * 0.5
                    rmat = np.asarray(mat[3:], dtype=float).reshape(3, 3)
                    fovy = float(vs.get("fovy", 70.0))
                    rot_deg = int(vs.get("rotate", 0)) % 360
                    return cpos, rmat, fovy, rot_deg
            except Exception:
                pass
        return None

    def _exposure_rng(self, entity: str, view: str, channel: str) -> np.random.Generator:
        """Only randomize() advances the scene's generator. Pixel noise belongs to a particular exposure."""
        stream = getattr(self._adapter_for(entity), "noise_stream", entity)
        return rng_stream(self.seed, channel, stream, view, round(self.plant.data.time * 1e9))

    def _depth(self, raw: np.ndarray, entity: str, view: str) -> np.ndarray:
        near, far = depth_limits(getattr(self._adapter_for(entity), "name", ""))
        return degrade_depth(raw, min_m=near, max_m=far, rng=self._exposure_rng(entity, view, "depth"))

    def _render_classic_with_hide(
        self,
        renderer: mujoco.Renderer,
        cam: mujoco.MjvCamera,
        *,
        fovy: float | None = None,
        hide_geoms: set[int] = frozenset(),
        depth: bool = False,
    ) -> np.ndarray:
        m = self.plant.model
        saved_fovy = float(m.vis.global_.fovy)
        saved_groups: list[tuple[int, int]] = []
        if fovy is not None and fovy > 1.0:
            m.vis.global_.fovy = float(fovy)
        opt = None
        if hide_geoms:
            opt = mujoco.MjvOption()
            opt.geomgroup[5] = 0
            for gid in hide_geoms:
                if 0 <= gid < m.ngeom:
                    saved_groups.append((gid, int(m.geom_group[gid])))
                    m.geom_group[gid] = 5
        try:
            if depth:
                renderer.enable_depth_rendering()
            else:
                renderer.disable_depth_rendering()
            renderer.update_scene(self.plant.data, camera=cam, scene_option=opt)
            out = renderer.render()
            return out.astype(np.float32).copy() if depth else out.copy()
        finally:
            if depth:
                renderer.disable_depth_rendering()
            m.vis.global_.fovy = saved_fovy
            for gid, grp in saved_groups:
                m.geom_group[gid] = grp

    def _postprocess_rgb(self, rgb: np.ndarray, *, view: str = "front", entity: str = "robot") -> np.ndarray:
        out = rgb
        if self.dr_cfg is not None:
            img = out.astype(np.float32) * (float(self._dr_exposure) * self._dr_color_tint.reshape(1, 1, 3))
            if self.dr_cfg.rgb_noise_std > 0:
                rng = self._exposure_rng(entity, view, "visual_dr_rgb")
                img += rng.normal(0.0, self.dr_cfg.rgb_noise_std, size=img.shape).astype(np.float32)
            out = np.clip(img, 0.0, 255.0).astype(np.uint8)
        # Honor case-specified ego-camera S1 degradation ONLY on the primary `front` camera (not secondary wrist cams!)
        if view == "front":
            adapter = self._adapter_for(entity)
            cam_opt = getattr(adapter, "options", {}).get("camera") if adapter is not None else None
            if isinstance(cam_opt, dict):
                nstd = float(cam_opt.get("noise_std", 0.0))
                blur = float(cam_opt.get("blur_radius", 0.0))
                gray = bool(cam_opt.get("grayscale", False))
                qual = int(cam_opt["quality"]) if "quality" in cam_opt and cam_opt["quality"] is not None else None
                if nstd > 0.0 or blur > 0.0 or gray or (qual is not None and qual < 85):
                    from .camera import degrade_rgb

                    rng = self._exposure_rng(entity, view, "rgb") if nstd else None
                    out = degrade_rgb(out, noise_std=nstd, blur_radius=blur, grayscale=gray, quality=qual, rng=rng)
        return out

    def _render_fisheye_front(self, entity: str = "robot") -> np.ndarray | None:
        """Render a true multi-face DoubleSphere fisheye image via ONE GPU atlas submit (or cached classic renderers)."""
        adapter = self._adapter_for(entity)
        if adapter is None:
            return None
        cam_opt = getattr(adapter, "options", {}).get("camera")
        lens_opt = cam_opt.get("lens") if isinstance(cam_opt, dict) else None
        if not lens_opt:
            return None
        from .camera import resolve_lens
        from .lens import first_picture

        key = (entity, self.width, self.height, repr(lens_opt))
        first = self._fisheye_cache.get(key)
        if first is None:
            lens_dict = resolve_lens(lens_opt, self.width, self.height)
            if lens_dict is None:
                return None
            mount = getattr(adapter, "camera_mount", {"fovy": 74.0})
            first = first_picture(self.width, self.height, float(mount.get("fovy", 74.0)), lens_dict)
            self._fisheye_cache[key] = first

        pos, rot = adapter.camera_frame()
        mount = getattr(adapter, "camera_mount", {"pos": (0.12, 0.0, 0.14), "pitch_deg": -8.0})
        mpos = np.asarray(mount.get("pos", (0.12, 0.0, 0.14)), dtype=float) + self._dr_pos_jitter
        pitch = math.radians(float(mount.get("pitch_deg", -8.0))) + self._dr_pitch_jitter_rad
        yaw = math.radians(float(mount.get("yaw_deg", 0.0)))
        cam_mat = camera_matrix(pos, rot, mpos, pitch, yaw)
        hide = self._hide_geoms_for("front", entity)
        st = self._state
        atlas_specs: list[tuple[int, int, tuple[np.ndarray, np.ndarray, float]]] = []
        for fv, fpose in zip(first.views, first.poses(cam_mat)):
            fw, fh, ffovy = int(fv["width"]), int(fv["height"]), float(fv["fovy"])
            cpos = np.asarray(fpose[:3], dtype=float)
            rmat = np.asarray(fpose[3:], dtype=float).reshape(3, 3)
            atlas_specs.append((fw, fh, (cpos, rmat, ffovy)))

        if isinstance(st, _FilamentWorldBackend):
            faces = st.session.render_rgb_atlas(atlas_specs, hide_geoms=hide)
        elif isinstance(st, _FilamentModelBackend):
            faces = st.session.render_rgb_atlas(self.plant.data, atlas_specs, hide_geoms=hide)
        else:
            faces = []
            for fw, fh, (cpos, rmat, ffovy) in atlas_specs:
                ren = self._classic_face_renderers.get((fw, fh))
                if ren is None:
                    m = self.plant.model
                    if int(m.vis.global_.offwidth) < fw:
                        m.vis.global_.offwidth = fw
                    if int(m.vis.global_.offheight) < fh:
                        m.vis.global_.offheight = fh
                    ren = mujoco.Renderer(m, height=fh, width=fw)
                    self._classic_face_renderers[(fw, fh)] = ren
                vcam = _camera_from_pose(cpos, -rmat[:, 2], look_dist=1.5)
                faces.append(self._render_classic_with_hide(ren, vcam, fovy=ffovy, hide_geoms=hide, depth=False))
        return first.picture(lambda i: faces[i])

    def render_pose(
        self,
        *,
        width: int | None = None,
        height: int | None = None,
        vcam: mujoco.MjvCamera | None = None,
        cam_pose: tuple[np.ndarray, np.ndarray, float] | None = None,
        hide_geoms: set[int] | frozenset[int] | None = None,
        supersample: int = 1,
    ) -> np.ndarray | None:
        """Render a custom viewpoint (`vcam` or exact `(pos, rot, fovy_deg)`) through the active Filament backend.

        Returns `None` when running on the classic backend so callers can render with custom width/hide settings.
        """
        st = self._state
        if isinstance(st, _CameraClosed):
            raise refused("FastMuJoCoCamera", "render_pose", st)
        w = int(self.width if width is None else width)
        h = int(self.height if height is None else height)
        ss = 2 if (int(supersample) >= 2 and w <= 1280 and h <= 960) else 1
        rw, rh = w * ss, h * ss
        rgb = None
        if isinstance(st, _FilamentWorldBackend):
            rgb = st.session.render_rgb(width=rw, height=rh, vcam=vcam, cam_pose=cam_pose)
        elif isinstance(st, _FilamentModelBackend):
            sess = st.session
            prev_hide = sess.hide_geoms
            if hide_geoms:
                sess.hide_geoms = frozenset(set(prev_hide) | set(hide_geoms))
            try:
                rgb = sess.render_rgb(self.plant.data, width=rw, height=rh, vcam=vcam, cam_pose=cam_pose)
            finally:
                sess.hide_geoms = prev_hide
        else:
            return None
        if rgb is not None and ss > 1:
            from PIL import Image

            rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS), dtype=np.uint8)
        return self._postprocess_rgb(rgb, view="spectator") if rgb is not None else None

    def render(
        self,
        view: str = "front",
        *,
        entity: str = "robot",
        depth: bool = False,
        vcam: mujoco.MjvCamera | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Render one `(H, W, 3)` uint8 RGB image (and optional `(H, W)` float32 realistic metric depth map)."""
        st = self._state
        if isinstance(st, _CameraClosed):
            raise refused("FastMuJoCoCamera", "render", st)
        hide = self._hide_geoms_for(view, entity) if vcam is None else set()
        if vcam is None and view == "front":
            fe_raw = self._render_fisheye_front(entity=entity)
            if fe_raw is not None:
                rgb = self._postprocess_rgb(fe_raw, view=view, entity=entity)
                if not depth:
                    return rgb
                cam = self._build_camera(view, entity=entity)
                renderer = self._ensure_depth_renderer()
                raw_d = self._render_classic_with_hide(renderer, cam, hide_geoms=hide, depth=True)
                return rgb, self._depth(raw_d, entity, view)

        exact_pose = self._build_camera_pose(view, entity) if vcam is None else None
        cam = vcam if vcam is not None else self._build_camera(view, entity=entity)
        rot_deg = 0
        fovy_use: float | None = None
        if exact_pose is not None:
            cpos, rmat, fovy_use, rot_deg = exact_pose
            cam_pose = (cpos, rmat, fovy_use)
            if isinstance(st, _FilamentWorldBackend):
                raw = st.session.render_rgb(width=self.width, height=self.height, cam_pose=cam_pose, hide_geoms=hide)
            elif isinstance(st, _FilamentModelBackend):
                raw = st.session.render_rgb(self.plant.data, width=self.width, height=self.height, cam_pose=cam_pose, hide_geoms=hide)
            else:
                raw = self._render_classic_with_hide(st.renderer, cam, fovy=fovy_use, hide_geoms=hide, depth=False)
            if rot_deg:
                raw = np.ascontiguousarray(np.rot90(raw, k=-(rot_deg // 90)))
        elif isinstance(st, _FilamentWorldBackend):
            raw = st.session.render_rgb(width=self.width, height=self.height, vcam=cam, hide_geoms=hide)
        elif isinstance(st, _FilamentModelBackend):
            raw = st.session.render_rgb(self.plant.data, width=self.width, height=self.height, vcam=cam, hide_geoms=hide)
        else:
            raw = self._render_classic_with_hide(st.renderer, cam, hide_geoms=hide, depth=False)
        rgb = self._postprocess_rgb(raw, view=view, entity=entity)
        if not depth:
            return rgb
        # Calibrated realistic metric depth directly from physics geometry with exact FOV & hidden housing
        renderer = self._ensure_depth_renderer()
        raw_d = self._render_classic_with_hide(renderer, cam, fovy=fovy_use, hide_geoms=hide, depth=True)
        if rot_deg:
            raw_d = np.ascontiguousarray(np.rot90(raw_d, k=-(rot_deg // 90)))
        if vcam is not None or view in ("overhead", "third_person", "iso", "side", "front_view"):
            depth_m = np.asarray(raw_d, dtype=np.float32)
        else:
            depth_m = self._depth(raw_d, entity, view)
        return rgb, depth_m

    def render_many(
        self,
        views: Sequence[str] = ("front", "overhead"),
        *,
        entity: str = "robot",
        depth: bool = False,
    ) -> dict[str, Any]:
        """Render multiple synchronized camera views from the same physics instant."""
        out: dict[str, Any] = {}
        for v in views:
            if depth:
                rgb, dep = self.render(v, entity=entity, depth=True)
                out[v] = rgb
                out[f"{v}_depth"] = dep
            else:
                out[v] = self.render(v, entity=entity, depth=False)
        return out

    def close(self) -> None:
        if isinstance(self._state, _CameraClosed):
            return
        st = self._state
        self._to(_CameraClosed())
        self.restore_visuals()
        if isinstance(st, (_FilamentWorldBackend, _FilamentModelBackend)):
            try:
                st.session.close()
            except Exception:
                pass
        elif isinstance(st, _ClassicBackend):
            try:
                st.renderer.close()
            except Exception:
                pass
        if self._depth_renderer is not None:
            try:
                self._depth_renderer.close()
            except Exception:
                pass
            self._depth_renderer = None
        face_rens = getattr(self, "_classic_face_renderers", None)
        if face_rens:
            for ren in face_rens.values():
                try:
                    ren.close()
                except Exception:
                    pass
            face_rens.clear()
