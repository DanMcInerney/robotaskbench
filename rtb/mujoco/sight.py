"""Lines of sight from the robot's cameras, with no rendering, for the `in_view` check. For the entities
`MujocoPlant.look_for` names, the truth then carries two extras:
- `cameras`: each camera by name, as the agent gets its picture: the lens's pose ([x, y, z, r00..r22], the rotation's
  columns right, up, backward), its vertical field `fovy` (degrees) and `aspect` (width over height);
- `sight`: for each entity its vertical extent `span` and, for each camera, whether the line from the lens to the
  bottom, middle and top of the span is `clear`.

A line looks past the robot's own bodies and through glass, and ends clear at the entity's own geoms or END_M short of
the point, so what the entity rests on does not hide it. A point outside the camera's field, or beyond the farthest any
check looks, is not clear.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..core.checks import in_field, sight_points
from ..render.optics import camera_pose
from .geoms import GLASS_ALPHA, colours

END_M = 0.03  # a ray ends this short of its point


class Sight:
    """One robot's lines of sight to the entities in `reach` (name: the farthest check distance)."""

    def __init__(self, plant, reach: dict[str, float], entity: str):
        self.model, self.data = plant.model, plant.data
        self.robot, self.cfg = plant.body(entity), plant.eyes[entity].cfg
        self.own = self.robot.view.bodies
        self.lens_bodies = {self.robot.camera_name: int(self.robot.camera_body()),  # each camera's, by name
                            **{v["name"]: v["body"] for v in self.robot.view_fields()}}
        bodies = {mv.name: {int(plant.mover_bodies.body_ids[mv.name])} for mv in plant.movers}
        bodies |= {name: {body} for name, body in (plant.articulated.bodies | plant.object_bodies).items()}
        bodies |= {other: robot.view.bodies for other, robot in plant.adapters.items() if other != entity}
        self.targets = {name: own for name, own in bodies.items() if name in reach}
        self.reach = reach
        self.see_through = colours(self.model)[:, 3] < GLASS_ALPHA
        self._geom = np.array([-1], dtype=np.int32)
        self.invalidate()

    def invalidate(self) -> None:
        self._last: tuple[float, tuple[dict, dict]] | None = None  # when, and what it was

    def now(self, pos: dict, zspan: dict) -> tuple[dict, dict]:
        t = float(self.data.time)
        if self._last is not None and self._last[0] == t:
            return self._last[1]
        cameras = sight_views(self.robot, self.cfg)
        lenses = {cam: np.asarray(view["pose"][:3], float) for cam, view in cameras.items()}
        sight = {}
        for name, bodies in self.targets.items():
            points = sight_points(pos[name], zspan[name])
            sight[name] = {"span": zspan[name], "clear": {
                cam: [d <= self.reach[name] and self._clear(lenses[cam], self.lens_bodies[cam], np.array(p), d, bodies)
                      for p, d in zip(points, in_field(view, points))] for cam, view in cameras.items()}}
        self._last = t, (cameras, sight)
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
    """The truth's `cameras`. A fisheye has `circle_deg`, the field across its circle, in place of `fovy` and
    `aspect`."""
    pose = camera_pose(adapter, cfg)
    first = ({"pose": pose, "circle_deg": float(cfg["lens"]["field_deg"])} if "lens" in cfg else
             {"pose": pose, "fovy": float(cfg["fovy"]), "aspect": float(cfg["width"]) / float(cfg["height"])})
    return {adapter.camera_name: first, **{v["name"]: {k: v[k] for k in ("pose", "fovy", "aspect")}
                                           for v in adapter.view_fields()}}
