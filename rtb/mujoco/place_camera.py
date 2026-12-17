"""Zero-Blender GPU MuJoCo camera worker for custom `Place` worlds (`MujocoPlaceCamera`).

Implements the exact `rtb.render.camera.Camera` contract (`refuses`, `request`, `draw`, `latest`, `report`, `close`)
using `mujoco.Renderer` on a dedicated thread that owns its OpenGL/EGL context and private `MjData` copy.

When a world is defined via `PlaceDefinition` (`place:` in world YAML, no Blender `layout:`), `Eye.start()` seamlessly
uses `MujocoPlaceCamera` so every built-in robot (SO-101, B601, TurtleBot3, LeKiwi, Microduck, Pupper, Crazyflie) gets
live real-time camera streams (ROS 2 `/camera/image_raw`, LeRobot webcam, RealSense D405, WebRTC, AI-deck) even inside
sealed Docker trials with zero Blender scenes.
"""

from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..render.camera import CameraStream
from ..render.place_service import draw_pose, draw_views, model_bytes, renderer_for, scene_key


class MujocoPlaceCamera(CameraStream):
    """A Place camera with a private pose snapshot or a connection to the shared renderer."""

    def __init__(
        self,
        plant,
        cfg: dict[str, Any],
        *,
        record_dir: Path | None = None,
        views: list[dict[str, Any]] | None = None,
        name: str = "front",
        hide_geoms: set[int] | None = None,
        robot_name: str = "",
    ):
        from .camera import depth_limits, resolve_lens

        width, height = int(cfg["width"]), int(cfg["height"])
        super().__init__(width=width, height=height, fovy=float(cfg["fovy"]), quality=int(cfg.get("quality", 85)),
                         record_dir=record_dir, name=name, views=views, encoding=cfg.get("encoding", "jpeg"),
                         raw=cfg.get("raw"), tap=cfg.get("tap"), lens=resolve_lens(cfg.get("lens"), width, height),
                         noise_std=cfg.get("noise_std", 0.0), blur_radius=cfg.get("blur_radius", 0.0),
                         grayscale=cfg.get("grayscale", False), seed=int(cfg.get("seed", 0)),
                         depth=depth_limits(robot_name) if cfg.get("depth") else None)
        self.plant, self.model = plant, plant.model
        self.hide_geoms = frozenset(hide_geoms or ())
        self.ready_info.update(device="mujoco_gpu", gl="mujoco.Renderer")
        self._filament_sess = self._remote_pipe = self._remote_key = None
        self._start(self._source(), 30.0)

    def _snapshot(self, movers, robot, shots) -> dict:
        d = self.plant.data
        return {"qpos": d.qpos.copy(),
                "mocap_pos": d.mocap_pos.copy() if d.mocap_pos.size else None,
                "mocap_quat": d.mocap_quat.copy() if d.mocap_quat.size else None}

    def _render_depth_pose(self, renderers, data, pose, w, h, fovy) -> np.ndarray:
        return draw_pose(self.model, data, renderers, pose, w, h, fovy, hide_geoms=self.hide_geoms, depth=True)

    def _render_pose(self, renderers, data, pose, w, h, fovy) -> np.ndarray:
        return draw_pose(self.model, data, renderers, pose, w, h, fovy, hide_geoms=self.hide_geoms,
                         session=self._filament_sess)

    def _connect_shared_daemon(self) -> bool:
        """If `RTB_RENDER` is set, attach this `Place` camera to the shared-VRAM `rtb-render` daemon."""
        import os

        from ..render import wire as rwire
        from ..render.wire import SOCKET

        sock_path = os.environ.get(SOCKET)
        if not sock_path:
            return False
        mjb = model_bytes(self.model)
        key = scene_key(mjb, self.hide_geoms)

        pipe = rwire.connect(Path(sock_path))
        try:
            pipe.send({"op": "join_place", "key": key, "hide_geoms": sorted(self.hide_geoms)})
            ans, _ = pipe.receive(60.0)
            if ans.get("need_model"):
                pipe.send({"op": "place_model"}, [memoryview(mjb)])
                ans, _ = pipe.receive(120.0)
            if "joined_place" not in ans:
                pipe.close()
                raise RuntimeError(f"shared rtb-render rejected Place scene: {ans.get('refused', ans)}")
            said = ans["joined_place"]
            self._remote_pipe = pipe
            self._remote_key = key
            self.ready_info["device"] = said.get("device", "gpu:0")
            self.ready_info["gl"] = said.get("gl", "rtb-render shared Place")
            return True
        except BaseException:
            pipe.close()
            raise

    @contextmanager
    def _source(self):
        renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        data: mujoco.MjData | None = None
        try:
            if not self._connect_shared_daemon():
                # draw_pose temporarily edits geometry groups and intrinsics. Other eyes and physics run concurrently.
                self.model = copy.copy(self.model)
                data = mujoco.MjData(self.model)
                # Local in-process GPU Filament PBR backend (for step_locked, tests, rtb see)
                try:
                    from ..render import filament

                    if filament.is_available():
                        self._filament_sess = filament.FilamentModelSession(
                            self.model, plant=self.plant, hide_geoms=set(self.hide_geoms)
                        )
                        self.ready_info["gl"] = "mujoco.mjrf (Filament PBR)"
                except Exception:
                    self._filament_sess = None
                if self._filament_sess is None:
                    for view in self.render_views:
                        renderer_for(self.model, renderers, view["width"], view["height"])
            yield partial(self._render, renderers, data)
        finally:
            if self._remote_pipe is not None:
                try:
                    self._remote_pipe.close()
                except Exception:
                    pass
                self._remote_pipe = None
            if self._filament_sess is not None:
                try:
                    self._filament_sess.close()
                except Exception:
                    pass
                self._filament_sess = None
            for ren in renderers.values():
                try:
                    ren.close()
                except Exception:
                    pass

    def _render(self, renderers, data, req: dict) -> tuple[float, list[np.ndarray]]:
        from ..render import wire

        start = time.perf_counter()
        if self._remote_pipe is None and data is not None:
            data.time = req["t"]
            data.qpos[:] = req["qpos"]
            if req["mocap_pos"] is not None and data.mocap_pos.size:
                data.mocap_pos[:] = req["mocap_pos"]
            if req["mocap_quat"] is not None and data.mocap_quat.size:
                data.mocap_quat[:] = req["mocap_quat"]
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_camlight(self.model, data)

        views = [dict(v, pose=[float(x) for x in pose])
                 for v, pose in zip(self.render_views, req["cams"], strict=True)]
        if self._remote_pipe is not None:
            self._remote_pipe.send({
                "op": "draw_place", "t": req["t"], "views": views,
                "frame_timing": req.get("frame_timing"),
                "qpos": np.asarray(req["qpos"], dtype=float).tolist(),
                "mocap_pos": np.asarray(req["mocap_pos"], dtype=float).tolist() if req["mocap_pos"] is not None else None,
                "mocap_quat": np.asarray(req["mocap_quat"], dtype=float).tolist() if req["mocap_quat"] is not None else None,
            })
            ans, blob = self._remote_pipe.receive(120.0)
            if "drawn_place" not in ans:
                raise RuntimeError(f"shared rtb-render failed Place draw: {ans.get('failed', ans)}")
            planes = wire.unpack_pixels(wire.pixel_layout(views), blob, bottom_up=False)
            draw_ms = round(float(ans["drawn_place"]["ms"]), 2)
        else:
            assert data is not None

            def render(view, *, depth):
                draw = self._render_depth_pose if depth else self._render_pose
                return draw(renderers, data, view["pose"], view["width"], view["height"], view["fovy"])

            planes = draw_views(self._filament_sess, data, views, render)
            draw_ms = round(1e3 * (time.perf_counter() - start), 2)

        return draw_ms, planes
