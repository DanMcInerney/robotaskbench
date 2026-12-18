"""Shared-VRAM `Place` scene pool for the `rtb-render` daemon (`rtb/render/place_service.py`).

Routes zero-Blender `Place` worlds (`kitchen_counter`, `workshop_bench`, `hospital_ward`, `construction_yard`,
`dining_desk`, `outdoor_trail`, `parking_lot`, and user-authored places) through the SAME single shared GPU
`rtb-render` daemon that serves layout worlds:

- Eliminates per-trial container GPU passthrough and duplicate Vulkan/OpenGL Filament contexts (~500 MB -> ~8 MB VRAM).
- Caches one `MjModel` + `FilamentModelSession` per unique `(scene_key)` across concurrent trials and reuses it on
  subsequent `join_place` requests with zero model re-upload.
- Supports synchronized multi-view RGB (including cube-face `DoubleSphere` fisheye views) plus calibrated metric depth
  on the daemon's GPU.
"""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

UNUSED_S = 180.0


def model_bytes(model: mujoco.MjModel) -> np.ndarray:
    """Serialize the draw model, keeping absolute free-joint poses in the exposure only.

    Every draw supplies the whole qpos. A cold compile also bakes a free joint's
    start into the body, spring and derived dynamics arrays. Strip those from the
    renderer's copy only. Hinge and slide references still affect kinematics.
    """
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if free.size:
        model = copy.copy(model)
        bodies = model.jnt_bodyid[free]
        model.body_pos[bodies] = 0
        model.body_quat[bodies] = (1, 0, 0, 0)
        model.body_invweight0[bodies] = 0
        for joint in free:
            q, d = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
            model.qpos0[q:q + 7] = (0, 0, 0, 1, 0, 0, 0)
            model.qpos_spring[q:q + 7] = model.qpos0[q:q + 7]
            model.dof_M0[d:d + 6] = 0
            model.dof_invweight0[d:d + 6] = 0
        # Only TRACKCOM uses the offset from the initial centre of mass in mj_camlight.
        track = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM
        model.cam_poscom0[model.cam_mode != track] = 0
        model.light_poscom0[model.light_mode != track] = 0
    mjb = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=mjb)
    return mjb


def scene_key(mjb, hide_geoms) -> str:
    """The compiled scene plus persistent visibility. View parameters and poses travel with every draw."""
    digest = hashlib.sha256(mjb)
    digest.update(repr(sorted(hide_geoms)).encode("ascii"))
    return digest.hexdigest()


def renderer_for(model, renderers, width: int, height: int) -> mujoco.Renderer:
    """Get a renderer on the calling GL thread, one per image size for this model."""
    key = width, height
    if key not in renderers:
        settings = model.vis.global_
        settings.offwidth = max(settings.offwidth, width)
        settings.offheight = max(settings.offheight, height)
        renderers[key] = mujoco.Renderer(model, height=height, width=width)
    return renderers[key]


def draw_pose(model, data, renderers, pose, width: int, height: int, fovy: float, *,
              hide_geoms, session=None, depth: bool = False) -> np.ndarray:
    """Use the same pose for both local and shared views. Restore temporary visibility and camera edits."""
    pos = np.asarray(pose[:3], dtype=float)
    rot = np.asarray(pose[3:12], dtype=float).reshape(3, 3)
    if not depth and session is not None:
        # Only supersample when the backend does not already do hardware multisampling.
        scale = 2 if getattr(session, "msaa", 0) < 4 and width <= 800 and height <= 600 else 1
        rgb = session.render_rgb(data, width=width * scale, height=height * scale, cam_pose=(pos, rot, fovy))
        if scale == 2:
            rgb = ((rgb[::2, ::2].astype(np.uint16) + rgb[::2, 1::2] +
                    rgb[1::2, ::2] + rgb[1::2, 1::2] + 2) >> 2).astype(np.uint8)
        return np.ascontiguousarray(rgb)

    ren = renderer_for(model, renderers, width, height)
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rtb_eye")
    if cid >= 0:
        saved = model.cam_fovy[cid], data.cam_xpos[cid].copy(), data.cam_xmat[cid].copy()
    else:
        saved_fovy = model.vis.global_.fovy
    groups = {}
    opt = None
    try:
        if hide_geoms:
            opt = mujoco.MjvOption()
            opt.geomgroup[5] = 0
            for gid in hide_geoms:
                if 0 <= gid < model.ngeom:
                    groups[gid] = int(model.geom_group[gid])
                    model.geom_group[gid] = 5
        if cid >= 0:
            model.cam_fovy[cid] = fovy
            data.cam_xpos[cid] = pos
            data.cam_xmat[cid] = rot.ravel()
            camera = cid
        else:
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            fwd = -rot[:, 2]
            camera.lookat[:] = pos + fwd
            camera.distance = 1.0
            camera.azimuth = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
            camera.elevation = float(np.degrees(np.arcsin(np.clip(fwd[2], -1.0, 1.0))))
            model.vis.global_.fovy = fovy
        if depth:
            ren.enable_depth_rendering()
        ren.update_scene(data, camera=camera, scene_option=opt)
        return np.ascontiguousarray(ren.render(), dtype=np.float32 if depth else np.uint8)
    finally:
        if cid >= 0:
            model.cam_fovy[cid], data.cam_xpos[cid], data.cam_xmat[cid] = saved
        else:
            model.vis.global_.fovy = saved_fovy
        for gid, group in groups.items():
            model.geom_group[gid] = group
        if depth:
            ren.disable_depth_rendering()


def draw_views(session, data, views: list[dict], render) -> list[np.ndarray]:
    """Produce RGB and metric depth in wire order from one immutable exposure."""
    if session is not None:
        tiles = [(int(v["width"]), int(v["height"]),
                  (np.asarray(v["pose"][:3], dtype=float), np.asarray(v["pose"][3:12], dtype=float).reshape(3, 3),
                   float(v["fovy"]))) for v in views]
        depths = [i for i, v in enumerate(views) if v.get("depth")]
        return session.render_rgb_atlas(data, tiles, depth_indices=depths)
    rgb = [render(v, depth=False) for v in views]
    return [*rgb, *(render(v, depth=True) for v in views if v.get("depth"))]


@dataclass
class _PlaceEntry:
    key: str
    model: mujoco.MjModel
    data: mujoco.MjData
    hide_geoms: frozenset[int]
    filament_sess: Any = None
    renderers: dict[tuple[int, int], mujoco.Renderer] = field(default_factory=dict)
    gl: str = "mujoco.Renderer"
    users: int = 0
    last_used: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)
    pending: dict[tuple, list] = field(default_factory=dict)
    batched: int = 0


_UNSET = object()


class PlacePool:
    """Thread-safe shared GPU pool of compiled MuJoCo `Place` models inside `rtb-render`."""

    def __init__(self, device: str = "gpu:0", *, say: Callable[[str], None] = print, filament_service: Any = _UNSET):
        self.device = str(device)
        self._say = say
        # Creating the native GPU context can hold the GIL for hundreds of ms.
        # Decide once, before Door listens, even if the first camera uses OpenGL.
        self._filament_session = None
        self._filament_service = None
        if self.device != "cpu":
            from . import filament

            if filament_service is not _UNSET:
                self._filament_service = filament_service
                if filament_service is not None:
                    self._filament_session = filament.FilamentModelSession
            elif filament.is_available():
                try:
                    self._filament_service = filament.service()
                    self._filament_session = filament.FilamentModelSession
                except Exception as exc:
                    say(f"Filament startup failed, using mujoco.Renderer for Place cameras: {exc}")
        self._entries: dict[str, _PlaceEntry] = {}
        self._inflight = weakref.WeakValueDictionary()
        self._lock = threading.Lock()
        # Single dedicated GL thread guarantees OpenGL/EGL context affinity across arbitrary concurrent trials!
        self._gl_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="place-gl")

    def acquire(self, key: str, mjb_bytes: bytes | None, hide_geoms: list[int]) -> dict[str, Any] | None:
        """Take a reference atomically. A miss without a payload asks the caller to send it."""
        hset = frozenset(int(g) for g in hide_geoms)
        if mjb_bytes is not None and scene_key(mjb_bytes, hset) != key:
            raise ValueError("Place model or visibility does not match its key")
        with self._lock:
            build_lock = self._inflight.setdefault(key, threading.Lock())
        with build_lock:
            with self._lock:
                entry = self._entries.get(key)
                if entry is not None:
                    if entry.hide_geoms != hset:
                        raise ValueError("Place visibility does not match the cached scene")
                    entry.users += 1
                    entry.last_used = time.monotonic()
                    return {"device": self.device, "gl": entry.gl, "cached": True, "key": key}
            if mjb_bytes is None:
                return None
            model = mujoco.MjModel.from_binary_path("place.mjb", assets={"place.mjb": mjb_bytes})
            data = mujoco.MjData(model)
            fsess = None
            gl_name = "mujoco.Renderer"
            if self._filament_session is not None and model.nmesh <= 1200:
                try:
                    fsess = self._filament_session(model, hide_geoms=set(hset), scene_key=key,
                                                   svc=self._filament_service)
                    gl_name = "mujoco.mjrf (Filament PBR shared)"
                except Exception as exc:
                    self._say(f"Filament failed for model {key[:16]}, using mujoco.Renderer: {exc}")

            entry = _PlaceEntry(
                key=key,
                model=model,
                data=data,
                hide_geoms=hset,
                filament_sess=fsess,
                gl=gl_name,
                users=1,
            )
            with self._lock:
                self._entries[key] = entry
            return {"device": self.device, "gl": entry.gl, "cached": False, "key": key}

    def release(self, key: str) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.users = max(0, entry.users - 1)
                entry.last_used = time.monotonic()

    def draw(
        self,
        key: str,
        *,
        qpos: list[float],
        mocap_pos: list[list[float]] | None,
        mocap_quat: list[list[float]] | None,
        views: list[dict[str, Any]],
        t: float,
    ) -> tuple[float, list[np.ndarray]]:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"place scene {key!r} is no longer loaded")
        # Validate and freeze the entire state before it can enter a shared atlas.
        state = {}
        for field, values in (("qpos", qpos), ("mocap_pos", mocap_pos), ("mocap_quat", mocap_quat)):
            dest = getattr(entry.data, field)
            if not dest.size and values is None:
                continue
            source = np.array(values, dtype=np.float64)
            if source.shape != dest.shape or not np.isfinite(source).all():
                raise ValueError(f"incomplete or invalid Place {field}, expected {dest.shape}")
            state[field] = source
        if entry.filament_sess is None:
            with entry.lock:
                return self._gl_exec.submit(self._draw, entry, state, views, t).result(timeout=60.)

        # Only merge requests already queued behind another draw. No coalescing delay.
        # A single native scene can expose several cameras, but only at one pose.
        snapshot = (t, *(v.tobytes() for v in state.values()))
        result = concurrent.futures.Future()
        with self._lock:
            batch = entry.pending.get(snapshot, [])
            width = sum(int(v["width"]) for v in views)
            if batch and width + sum(int(v["width"]) for rig, _ in batch for v in rig) > 4096:
                batch = []
            leader = not batch
            batch.append((views, result))
            entry.pending[snapshot] = batch
        if leader:
            with entry.lock:
                with self._lock:
                    if entry.pending.get(snapshot) is batch:
                        del entry.pending[snapshot]
                    entry.batched += len(batch) - 1
                combined = [v for rig, _ in batch for v in rig]
                try:
                    # Time service on the device thread. Timing from here charges every waiting
                    # camera for the other scenes ahead of it on the shared renderer.
                    def draw():
                        return self._draw(entry, state, combined, t)

                    ms, planes = self._filament_service.call(draw)
                    rgb, depth = 0, len(combined)
                    for rig, done in batch:
                        n = sum(bool(v.get("depth")) for v in rig)
                        done.set_result((ms, planes[rgb:rgb + len(rig)] + planes[depth:depth + n]))
                        rgb += len(rig)
                        depth += n
                except BaseException as exc:
                    for _, done in batch:
                        if not done.done():
                            done.set_exception(exc)
        return result.result(timeout=120.)

    def _draw(self, entry, state, views, t):
        t0 = time.monotonic()
        d = entry.data
        for field, values in state.items():
            getattr(d, field)[:] = values
        d.time = t
        if entry.filament_sess is None:  # Filament poses its private copy once per exposure
            mujoco.mj_kinematics(entry.model, d)
            mujoco.mj_camlight(entry.model, d)

        def render(view, *, depth):
            return draw_pose(entry.model, d, entry.renderers, view["pose"], int(view["width"]),
                             int(view["height"]), float(view["fovy"]), hide_geoms=entry.hide_geoms, depth=depth)

        planes = draw_views(entry.filament_sess, d, views, render)
        entry.last_used = time.monotonic()
        return 1e3 * (entry.last_used - t0), planes

    def status(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"key": e.key[:16], "kind": "place", "parts": e.users, "gl": e.gl, "batched": e.batched,
                 "textures": e.model.ntex, "meshes": e.model.nmesh}
                for e in self._entries.values()
            ]

    def _close_entry(self, entry: _PlaceEntry) -> None:
        if entry.filament_sess is not None:
            try:
                entry.filament_sess.close()
            except Exception:
                pass
            entry.filament_sess = None
        if entry.renderers:
            def _close_rens():
                for ren in entry.renderers.values():
                    try:
                        ren.close()
                    except Exception:
                        pass
                entry.renderers.clear()
            try:
                self._gl_exec.submit(_close_rens).result(timeout=10.0)
            except Exception:
                entry.renderers.clear()

    def free_unused(self) -> None:
        now = time.monotonic()
        stale: list[_PlaceEntry] = []
        with self._lock:
            for k, e in list(self._entries.items()):
                if e.users <= 0 and (now - e.last_used) > UNUSED_S:
                    stale.append(self._entries.pop(k))
        for e in stale:
            with e.lock:
                self._close_entry(e)

    def close(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for e in entries:
            with e.lock:
                self._close_entry(e)
        self._gl_exec.shutdown(wait=True, cancel_futures=True)
