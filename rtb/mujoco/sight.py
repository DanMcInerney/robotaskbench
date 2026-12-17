"""Lines of sight from the robot's cameras, with no rendering: what the `in_view` check reads (rtb/core/checks/).

The episode tells the plant once, after reset, which entities the case's `in_view` checks and the in-process agent look
for and how far (`MujocoPlant.look_for`). Only then, and only for those entities, the truth carries two extras:
- `cameras`: each of the robot's cameras by name (`sight_views`): the first one's, as the camera draws it,
  then the further ones (`Robot.view_fields`: LeKiwi's wrist camera), each as the agent gets its picture (turned
  upright: 480 x 640). Each is the lens's pose (`pose`: [x, y, z, r00..r22], the rotation's columns right, up,
  backward), its vertical field `fovy` (degrees) and `aspect` (width over height);
- `sight`: per entity, its vertical extent `span` (a mover's capsule, an object upright about its centre) and, per
  camera, for each of its three points (`sight_points`: the bottom, middle and top of the span), whether the line
  from that camera's lens to it is `clear`.

A line is a ray (mj_ray). It looks past the robot's own bodies, as the K1's pilot does (`solid_within`), and through
glass (a translucent geom); it ends clear at the entity's own geoms, or a few centimetres short of the point, so the
floor under a person's feet or the table under a cup does not hide it. Anything else on the way hides the point. A
point outside a camera's field of view or beyond the farthest any check looks is not looked for, and is not clear:
the check needs it in the field and within its own `max_m` anyway.

A case whose checks name no `in_view` computes none of this. With one, each tick costs each camera's pose (about
16 us) and, per entity looked for and camera, three field tests (about 1 us) and a ray for each point in the field and
in reach (about 10 us each in the house, more where a ray passes the robot's own limbs): 20 to 50 us a tick for one
entity and one camera, against about 2 ms of physics. The result is kept per simulated time, so a pilot's own read of
the truth at the same tick costs nothing more.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..core.checks import in_field, sight_points
from .camera import camera_pose
from .movers import mover_zspan

END_M = 0.03  # a ray ends this short of its point: what the point rests on does not hide it
GLASS_ALPHA = 1.0  # a geom more transparent than this (a window's pane) does not block a line


class Sight:
    """One robot's cameras' views and their lines of sight to the entities in `reach` (name: farthest check distance)."""

    def __init__(self, plant, reach: dict[str, float], entity: str = "robot"):
        self.entity = entity
        self.model, self.data = plant.model, plant.data
        self.robot = plant.body(entity)
        eye = plant.eyes.get(entity)
        self.cfg = eye.cfg if eye is not None else plant.cam_cfg
        self.own = set(self.robot.view.bodies)
        self.lens_bodies = {self.robot.camera_name: int(self.robot.camera_body()),  # each camera's, by name
                            **{v["name"]: v["body"] for v in self.robot.view_fields()}}
        self.targets = {}  # name: (its body or body set, its span from its position)
        for mv in plant.movers:
            if mv.name in reach:
                span = mover_zspan(mv.kind, mv.radius)
                self.targets[mv.name] = ({int(plant.mover_bodies.body_ids[mv.name])}, lambda p, span=span: span)
        for name, body in plant.object_bodies.items():
            if name in reach:
                self.targets[name] = ({int(body)}, lambda p, o=plant.objects[name]: o.zspan(float(p[2])))
        for name, body in getattr(plant, "articulated_bodies", {}).items():
            if name in reach and name not in self.targets:
                self.targets[name] = (
                    {int(body)},
                    lambda p: (float(p[2]) - 0.12, float(p[2]) + 0.12),
                )
        for other_entity, other_adapter in plant.adapters.items():
            if other_entity != entity and other_entity in reach and other_entity not in self.targets:
                hh = float(other_adapter.half_height)
                self.targets[other_entity] = (
                    set(int(b) for b in other_adapter.view.bodies),
                    lambda p, hh=hh: (float(p[2]) - hh, float(p[2]) + hh),
                )
        self.reach = {name: float(reach[name]) for name in self.targets}
        self.see_through = self.model.geom_rgba[:, 3] < GLASS_ALPHA
        self._geom = np.array([-1], dtype=np.int32)
        self._t: float | None = None
        self._last: tuple[dict, dict] | None = None

    def invalidate(self) -> None:
        self._t = self._last = None

    def now(self, pos: dict) -> tuple[dict, dict]:
        """(cameras, sight) for the truth's positions at the current simulated time."""
        t = float(self.data.time)
        if self._t == t and self._last is not None:
            return self._last
        cameras = sight_views(self.robot, self.cfg)
        lenses = {cam: np.asarray(view["pose"][:3], float) for cam, view in cameras.items()}
        sight = {}
        for name, (bodies, span_at) in self.targets.items():
            if name not in pos:
                continue
            span = span_at(pos[name])
            points = sight_points(pos[name], span)
            reach = self.reach[name]
            sight[name] = {"span": span, "clear": {
                cam: [d <= reach and self._clear(lenses[cam], self.lens_bodies[cam], np.array(p), d, bodies)
                      for p, d in zip(points, in_field(view, points))] for cam, view in cameras.items()}}
        self._t, self._last = t, (cameras, sight)
        return cameras, sight

    def _clear(self, lens: np.ndarray, lens_body: int, point: np.ndarray, dist: float, targets: set[int]) -> bool:
        """Whether the line from the lens to the point meets nothing but the robot, glass and the target itself."""
        reach = dist - END_M
        if reach <= 0.0:
            return True
        unit = (point - lens) / dist
        origin, m = lens, self.model
        while True:
            hit = mujoco.mj_ray(m, self.data, origin, unit, None, 1, lens_body, self._geom)
            if hit < 0 or hit >= reach:
                return True
            geom = int(self._geom[0])
            body = int(m.geom_bodyid[geom])
            if body in targets:
                return True
            if body not in self.own and not self.see_through[geom]:
                return False
            origin, reach = origin + unit * (hit + 1e-3), reach - hit - 1e-3  # its own limb, or glass: look past it


def sight_views(adapter, cfg: dict) -> dict:
    """The truth's `cameras` extra: each of the robot's cameras by name, the first one (`camera_config`, as the worker
    renders it) and then its further ones (`Robot.view_fields`, as the agent gets their pictures), each the lens's
    pose, vertical field (degrees) and aspect (width over height); or for a first camera drawn through its product's
    lens (look calibrated: rtb/mujoco/lens.py), the pose and `circle_deg`, the lens's field across its circle, which its
    picture holds whole."""
    pose = camera_pose(adapter, cfg)
    first = ({"pose": pose, "circle_deg": float(cfg["lens"]["field_deg"])} if "lens" in cfg else
             {"pose": pose, "fovy": float(cfg["fovy"]), "aspect": float(cfg["width"]) / float(cfg["height"])})
    return {adapter.camera_name: first, **{v["name"]: {k: v[k] for k in ("pose", "fovy", "aspect")}
                                           for v in adapter.view_fields()}}
