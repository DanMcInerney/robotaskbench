"""Compare the actual motion and camera products of development sweeps without storing every sample."""

from __future__ import annotations

import hashlib
import json
import time

from .plant import MujocoPlant


class SweepPlant(MujocoPlant):
    def __init__(self, camera: bool):
        super().__init__(render=camera, direct_dev=True, headless_physics=not camera)
        self.motion = hashlib.sha256()
        self.pictures = hashlib.sha256()
        self.ticks = self.exposures = 0

    def _start_camera(self, case, world, seed):
        super()._start_camera(case, world, seed)
        if self.render and not self.exposures:
            raise ValueError("this robot and case have no camera enabled")

    def on_exposure(self, frame: dict) -> None:
        if not frame.get("data"):
            raise ValueError("the development camera returned no image")
        self.pictures.update(json.dumps(frame, sort_keys=True, allow_nan=False).encode())
        self.exposures += 1

    def step(self, dt: float) -> None:
        if not self.ticks:
            self.start = time.monotonic_ns()
        super().step(dt)
        self.stop = time.monotonic_ns()
        d = self.data
        self.motion.update(d.qpos.tobytes())
        self.motion.update(d.qvel.tobytes())
        self.motion.update(int(d.ncon).to_bytes(4, "little"))
        self.motion.update(d.contact.geom.tobytes())
        self.ticks += 1

    def measurements(self, report: dict) -> dict:
        out = dict(ticks=self.ticks, motion_sha256=self.motion.hexdigest())
        if self.ticks:
            out["_interval"] = (self.start, self.stop)
        if self.render:
            camera = report["camera"]
            if camera.get("error") or camera["skipped_requests"] or camera["frames"] != self.exposures:
                raise RuntimeError("incomplete camera stream")
            out["camera"] = dict(frames=self.exposures, hz=camera["hz"], sha256=self.pictures.hexdigest(),
                                 width=self.cam_cfg["width"], height=self.cam_cfg["height"],
                                 device=camera.get("device"), renderer=camera.get("gl"))
        return out
