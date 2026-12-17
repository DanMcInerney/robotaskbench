"""One robot's camera in the MuJoCo plant (`Eye`): its configuration, the renderer that draws for it, its video link's
delay and the slots its frames are due in. The plant keeps one for each robot that has a camera (`MujocoPlant.eyes`, by
entity): a lone solver's, or each side's of a match, so in a match each side's camera has a part of its own in the
renderer, its own pictures and its own frames folder, and neither side is served the other's (rtb/mujoco/plant.py says
the rest).

- What it draws besides the world and the movers (`bodies`): the case's other robots (in a match, the other side's
  drone), the loose objects, the station the robot is bolted to (its board and tray: rtb/mujoco/stations.py), and the
  robot's own links when its camera can see them, but for its housing and the parts
  within the render's near clip of one of its lenses (`lens_housing`).
- The shots: where any robot fires, each eye draws every pellet's streak and mark, and its own robot's shots from
  `pellets.OWN_CLEAR_M` past the muzzle (`Pellets.drawn`'s `own`).
- A frame is asked for when one is due, at the camera's `hz` (rtb/core/schedule.py's `Slots`), and the last one has
  been drawn. The plant asks (`tick`) before each physics step, once the robots' controls have run, and at the end of
  each tick; so no camera's rate is held to the ticks, whatever host its robot is on. On the real-time host the controls
  wait for the step's moment on the wall, so a picture asked for before a step is never early, and one asked for at a
  tick's end, whose state is the next step's, is up to one physics step early. When a robot's programs get it is not
  decided here: the picture ring gives a picture once its moment and the camera's delay have passed
  (rtb/kits/picture_ring.py's `shown`). It asks in its own steps alone, which are the episode's: a robot's boot steps
  the physics itself, on a clock the episode's starts over.
- Its `report` is its camera's (rtb/render/camera.py) with the rate asked of it, `hz`, which rtb/core/voids.py judges
  it by.
- Its phase (`Eye.phase`, its moves in `_NEXT`): `Unstarted` as the plant makes it, and so for good on a plant that
  does not render; `Drawing` once started, with its camera; `Closed` when the plant closes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..core.schedule import Slots
from ..core.voids import camera_minimum
from ..moves import no_move, refused
from .camera import FrameDelay, camera_pose, hidden_models, start_worker
from .geoms import body_poses, export_geometry, geom_within, npz_bytes


@dataclass(frozen=True)
class Unstarted:
    """Made, with its configuration and what it draws, drawing nothing yet."""


@dataclass(frozen=True)
class Drawing:
    """Its camera (`start_worker`), drawing."""

    camera: object


@dataclass(frozen=True)
class Closed:
    """Its camera closed: it draws no more."""


EyePhase = Unstarted | Drawing | Closed
_NEXT: dict[type, frozenset[type]] = {Unstarted: frozenset({Drawing, Closed}), Drawing: frozenset({Closed}),
                                      Closed: frozenset()}


class Eye:
    """The camera of the robot `entity` of `plant`, with configuration `cfg` (`Robot.camera_config`), in its `phase`
    (the module's text)."""

    def __init__(self, plant, entity: str, cfg: dict, *, on_exposure=None):
        self.on_exposure = on_exposure
        self.plant, self.entity, self.cfg = plant, entity, cfg
        self.adapter = plant.adapters[entity]
        self.slots = Slots(cfg["hz"])  # when its frames are due (`tick`)
        self.bodies = self.camera_bodies()  # what it draws besides the world and the movers
        self.phase: EyePhase = Unstarted()
        self._poses = None

    @property
    def camera(self):
        """Its camera while it draws; None before it starts (on a plant that does not render, always) and once it is
        closed."""
        phase = self.phase
        return phase.camera if isinstance(phase, Drawing) else None

    def _to(self, new: EyePhase) -> None:
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move(f"{self.entity}'s eye", self.phase, new)
        self.phase = new

    def start(self, world, seed: int, record_dir: Path | None) -> None:
        """The camera, drawing from now on; its first frame, of t = 0, drawn before the clock starts, and the robot
        told where its frames and its report are (`camera_feed`, `camera_report`). Only from `Unstarted`. A camera that
        does not start, or whose first frame can't be drawn, is the machine's `MachineUnready`, `camera_failed` as it
        would be in the run (rtb/core/voids.py): no solver is started on a camera that has failed, and the start is
        tried again."""
        from ..core.ending import MachineUnready
        from ..render.camera import READY_TIMEOUT_S

        if Drawing not in _NEXT[type(self.phase)]:
            raise no_move(f"{self.entity}'s eye", self.phase, Drawing)
        p = self.plant
        from ..core.world import uses_place

        if uses_place(world):
            from .place_camera import MujocoPlaceCamera

            try:
                camera = MujocoPlaceCamera(
                    p,
                    self.cfg,
                    record_dir=record_dir,
                    views=self.adapter.camera_views(),
                    name=self.adapter.camera_name,
                    hide_geoms=self.lens_housing(),
                    robot_name=getattr(self.adapter, "name", ""),
                )
            except RuntimeError as e:
                why = e.__cause__ or e
                raise MachineUnready(f"the robot's camera did not start: {type(why).__name__}: {why}",
                                     "camera_failed") from e
        else:
            drawn, meshes = (export_geometry(p.model, self.bodies, leave_out=self.lens_housing()) if self.bodies
                             else (None, {}))
            try:
                camera = start_worker(world, self.cfg, p.movers, drawn, npz_bytes(meshes) if drawn else None,
                                      hidden_models(world, seed), record_dir, self.adapter.camera_views(),
                                      shots=p.pellets is not None, name=self.adapter.camera_name,
                                      robot_name=getattr(self.adapter, "name", ""))
            except RuntimeError as e:  # its renderer took no camera: gone, or ending as it asked (rtb/render/serve.py)
                why = e.__cause__ or e
                raise MachineUnready(f"the robot's camera did not start: {type(why).__name__}: {why}",
                                     "camera_failed") from e
        camera.frames = FrameDelay(self.adapter.camera_latency_s, self.slots.hz)
        if self.on_exposure is None:
            camera.live_hz = self.slots.hz
        shown = self._shown()
        try:
            first = camera.draw(READY_TIMEOUT_S, **shown)
            if self.on_exposure is not None:
                self.on_exposure(first)
            self._poses = self.adapter.sensor_geometry
        except Exception as e:
            camera.close()
            raise MachineUnready(f"the robot's camera couldn't draw its first picture: {type(e).__name__}: {e}",
                                 "camera_failed") from e
        self._to(Drawing(camera))
        self.slots.take(shown["t"])
        self.adapter.camera_feed = self.ready
        self.adapter.camera_report = self.report

    def pose(self) -> list[float]:
        return camera_pose(self.adapter, self.cfg)

    def camera_bodies(self) -> list[int]:
        """What its camera draws besides the scene and movers (the module's text)."""
        p, a = self.plant, self.adapter
        housing = {p.model.body(a.view.prefix + n).id for n in a.camera_housing}
        own = [b for b in sorted(a.view.bodies) if b not in housing] if a.camera_sees_self else []
        others = [b for e, r in p.adapters.items() if e != self.entity for b in sorted(r.view.bodies)]
        return own + others + list(p.object_bodies.values()) + list(p.station_bodies)

    def lens_housing(self) -> set[int]:
        """The robot's own geoms that lie wholly within the render's near clip (rtb/render/model.py's `NEAR_M`) of
        one of its cameras, at the reset's pose: a lens's housing or cover, rigid with it. The near clip keeps them out
        of that camera's picture; a renderer without one (Warp's, until 1 December 2026) drew LeKiwi's front lens box
        over most of its frames. No camera draws them."""
        from ..render.model import NEAR_M

        m, d, a = self.plant.model, self.plant.data, self.adapter
        cams = [self.pose(), *(a.view_poses() or [])]
        own = set(a.view.bodies)
        return {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in own
                and any(geom_within(m, d, g, c[:3], NEAR_M) for c in cams)}

    def _shown(self) -> dict:
        """What a frame of now shows: `Camera.request`'s arguments."""
        p = self.plant
        t = float(p.data.time)
        movers = {mv.name: (float(mv.pos[0]), float(mv.pos[1]), float(mv.yaw)) for mv in p.movers}
        # mj_step advances qpos but leaves body, site and camera transforms at the previous pose.
        # Refresh those on accepted exposures only, without changing what the next controller sees.
        d = self._poses
        if d is None:  # first draw follows mj_forward
            d, pose, views = p.data, self.pose(), self.adapter.view_poses()
        else:
            d = self._poses.at(p.model, p.data)
            pose = camera_pose(self.adapter, self.cfg, data=d)
            views = self.adapter.view_poses(data=d)
        bodies = body_poses(d, self.bodies) if self.bodies else None
        # its own shots' streaks from OWN_CLEAR_M past the muzzle: nearer, the tube fills its own lens (pellets.py)
        shots = p.pellets.drawn(t, own=self.entity) if p.pellets is not None else None
        shown = {"t": t, "cam": pose, "movers": movers, "robot": bodies, "views": views, "shots": shots}
        if hasattr(self.adapter, "optical_mounts"):
            shown["mounts"] = self.adapter.optical_mounts(d, [pose, *views])
        return shown

    def tick(self) -> None:
        """A frame of now if one is due (the module's text), while it draws. Refused while the last frame is still
        being drawn, before any pose is read (this is the world's thread, each physics step); asked again next time."""
        phase = self.phase
        if isinstance(phase, Drawing):
            t = float(self.plant.data.time)
            if not self.slots.due(t):
                return
            if self.on_exposure is not None:
                from ..render.camera import READY_TIMEOUT_S

                # In simulation time the image is due now. Preserve the camera's own delivery delay.
                self.on_exposure(phase.camera.draw(READY_TIMEOUT_S, **self._shown()))
            elif phase.camera.refuses(t) or phase.camera.request(**self._shown()) is None:
                return
            self.slots.take(t)

    def failed(self, realtime: bool) -> bool:
        camera = self.camera
        if camera is None:
            return False
        wall = realtime or getattr(self.adapter, "on_wall_clock", False)
        return camera.error is not None or (wall and camera.fewest_accepted < camera_minimum(self.slots.hz))

    def report(self) -> dict | None:
        """Its camera's report with the rate asked of it (the module's text), while it draws; else None."""
        phase = self.phase
        return {"hz": self.slots.hz, **phase.camera.report()} if isinstance(phase, Drawing) else None

    def ready(self, now: float) -> dict | None:
        """The newest frame the video link has delivered at simulation time `now` (math.inf: the newest), while it
        draws."""
        phase = self.phase
        if not isinstance(phase, Drawing):
            raise refused(f"{self.entity}'s eye", "ready", phase)
        return phase.camera.latest(now)

    def close(self) -> None:
        """Closed: its camera closed, where it drew."""
        phase = self.phase
        self._to(Closed())
        if isinstance(phase, Drawing):
            phase.camera.close()
