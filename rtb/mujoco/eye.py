"""One robot's camera in the MuJoCo plant (`Eye`). In a match each side has its own, and neither is served the other's
pictures. It draws the world, all that moves and its robot's own body, but for the camera's housing: the links the
adapter names and the parts wholly within a lens's near clip.

A frame is asked for when one is due and the last has been drawn, before each physics step and at the end of each tick,
so its rate is not held to the ticks. On the real-time host a tick's last picture is up to one physics step early.
"""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from ..core.schedule import Slots
from ..core.voids import camera_minimum
from ..render.filament import NEAR_M
from ..render.optics import FrameDelay, camera_pose, start
from .geoms import geom_within
from .picture import TrialPicture, world_picture


class Eye:
    def __init__(self, plant, entity: str, cfg: dict, *, on_exposure=None):
        self.on_exposure = on_exposure
        self.plant, self.entity, self.cfg = plant, entity, cfg
        self.adapter = plant.adapters[entity]
        self.slots = Slots(cfg["hz"])  # when its frames are due (`tick`)
        self.camera = self.picture = None  # until `start`: for good on a plant that does not render

    def start(self, world, seed: int, record_dir: Path | None) -> None:
        """Starts the camera and draws its first frame, of t = 0, before the clock starts. One that can't is the
        machine's fault (`MachineUnready`), and the start is tried again: no solver starts on a camera that has
        failed."""
        from ..hosts.room import MachineUnready
        from ..render.camera import READY_TIMEOUT_S

        picture = TrialPicture(self.plant.model, self.housing())
        try:
            camera = start(world_picture(world, seed), picture.models, self.cfg, self.adapter, record_dir)
        except RuntimeError as e:  # its renderer took no camera: gone, or ending as it asked (rtb/render/pool.py)
            why = e.__cause__ or e
            raise MachineUnready(f"the robot's camera did not start: {type(why).__name__}: {why}", "camera_failed") from e
        camera.frames = FrameDelay(self.adapter.camera_latency_s, self.slots.hz)
        if self.on_exposure is None:
            camera.live_hz = self.slots.hz
        shown = self._shown(picture, self.plant.data)
        try:
            first = camera.draw(READY_TIMEOUT_S, **shown)
            if self.on_exposure is not None:
                self.on_exposure(first)
        except Exception as e:
            camera.close()
            raise MachineUnready(f"the robot's camera couldn't draw its first picture: {type(e).__name__}: {e}",
                                 "camera_failed") from e
        self.camera, self.picture = camera, picture
        self.slots.take(shown["t"])
        self.adapter.camera_feed = self.ready
        self.adapter.camera_report = self.report

    def pose(self, data=None) -> list[float]:
        return camera_pose(self.adapter, self.cfg, data=data)

    def housing(self) -> set[int]:
        m, d, a = self.plant.model, self.plant.data, self.adapter
        shell = {m.body(a.view.prefix + name).id for name in a.camera_housing}
        cams = [self.pose(), *(a.view_poses() or [])]
        return {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in shell or int(m.geom_bodyid[g]) in a.view.bodies
                and any(geom_within(m, d, g, c[:3], NEAR_M) for c in cams)}

    def _now(self):
        """A copy of the plant's data with every body, site and camera where its joints are now: `mj_step` leaves them
        at the pose before, and the next controller must see that."""
        return self.adapter.sensor_geometry.at(self.plant.model, self.plant.data)

    def _shown(self, picture: TrialPicture, d) -> dict:
        pose, views = camera_pose(self.adapter, self.cfg, data=d), self.adapter.view_poses(data=d)
        return {"t": float(self.plant.data.time), "cam": pose, "poses": picture.poses(d), "views": views,
                "mounts": self.adapter.optical_mounts(d, [pose, *views])}

    def draw(self) -> dict:
        """The frame of the plant's data as it is, waited for (a record drawn again)."""
        from ..render.camera import READY_TIMEOUT_S

        return self.camera.draw(READY_TIMEOUT_S, **self._shown(self.picture, self.plant.data))

    def look(self) -> dict[str, np.ndarray]:
        """What each of its cameras sees now, by name, on a plant that does not render: for people."""
        if self.camera is None:
            self.cfg = {**{k: v for k, v in self.cfg.items() if k not in ("tap", "raw")}, "encoding": "rgb"}
            self.start(self.plant.world, self.plant.seed, None)
        frame = self.draw()
        return {name: np.frombuffer(base64.b64decode(f["data"]), np.uint8).reshape(f["height"], f["width"], 3)
                for name, f in ((self.adapter.camera_name, frame), *(frame.get("views") or {}).items())}

    def tick(self) -> None:
        """Asks for a frame of now if one is due. While the last is still being drawn it is refused before any pose is
        read."""
        t = float(self.plant.data.time)
        if self.camera is None or not self.slots.due(t):
            return
        if self.on_exposure is not None:
            from ..render.camera import READY_TIMEOUT_S

            # in simulation time the image is due now, and the camera's own delivery delay still holds
            self.on_exposure(self.camera.draw(READY_TIMEOUT_S, **self._shown(self.picture, self._now())))
        elif self.camera.refuses(t) or self.camera.request(**self._shown(self.picture, self._now())) is None:
            return
        self.slots.take(t)

    def failed(self, realtime: bool) -> bool:
        camera = self.camera
        if camera is None:
            return False
        wall = realtime or self.adapter.on_wall_clock
        return camera.error is not None or (wall and camera.fewest_accepted < camera_minimum(self.slots.hz))

    def report(self) -> dict | None:
        return None if self.camera is None else {"hz": self.slots.hz, **self.camera.report()}

    def ready(self, now: float) -> dict | None:
        """The newest frame the video link has delivered at simulation time `now` (math.inf: the newest)."""
        return self.camera.latest(now)

    def close(self) -> None:
        camera, self.camera = self.camera, None
        if camera is not None:
            camera.close()
