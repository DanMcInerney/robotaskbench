"""Pictures of a plant from outside it, for people. What a robot sees is its own camera's (eye.py)."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..core.case import Case
from ..render.exposure import AutoExposure
from ..render.filament import Session, engine
from ..render.optics import look_at
from .picture import TrialPicture, world_picture

FOVY = 45.0
FINER = 2  # each picture is drawn this many times as large, for its edges


def orbit(focus, distance: float, azimuth: float, elevation: float) -> list[float]:
    """The pose of a camera `distance` from `focus`, looking at it along `azimuth` and `elevation` (degrees, below 0:
    down)."""
    a, e = math.radians(azimuth), math.radians(elevation)
    ahead = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    return look_at(np.asarray(focus, float) - distance * ahead, focus)


def framing(plant, case: Case, entity: str | None = None) -> tuple[np.ndarray, float, float]:
    """The point to look at, from how far, and the robot's heading in degrees, to see its robots and what they work
    on."""
    truth, adapters = plant.truth(), plant.adapters
    ent = entity or ("robot" if "robot" in adapters else next(iter(adapters)))
    robot = np.asarray(truth.pos[ent], float)
    yaw = float(next(r for r in case.robots if r.entity == ent).yaw)
    everyone = [np.asarray(truth.pos[e], float) for e in adapters]
    things = [np.asarray(truth.pos[o.name], float) for o in case.objects if o.name in truth.pos]

    def span(focus, points) -> float:
        return max(float(np.linalg.norm(p[:2] - focus[:2])) for p in points)

    if all(a.fixed for a in adapters.values()):
        if not things:
            return robot + [0.22 * math.cos(yaw), 0.22 * math.sin(yaw), 0.08], 0.85, math.degrees(yaw)
        focus = 0.35 * robot + 0.65 * np.mean(things, axis=0)
        focus[2] = robot[2] + 0.06
        return focus, float(np.clip(span(focus, [*everyone, *things]) * 2.4 + 0.25, 0.75, 1.8)), math.degrees(yaw)
    if len(everyone) > 1 and entity is None:
        focus = np.mean(everyone, axis=0)
        return focus, max(4.5, span(focus, everyone) * 2.4 + 1.5), math.degrees(yaw)
    return robot, 4.5, math.degrees(yaw)


def _clear(plant, adapter, target: np.ndarray, direction: np.ndarray, distance: float) -> float:
    """How far from `target` a camera along `direction` can stand, up to `distance`, before something hides it."""
    hit_geom, travelled = np.empty(1, np.int32), 0.0
    while travelled < distance:
        hit = mujoco.mj_ray(plant.model, plant.data, target + direction * travelled, direction, None, 1, -1, hit_geom)
        if hit < 0 or travelled + hit >= distance:
            break
        travelled += hit
        if int(plant.model.geom_bodyid[hit_geom[0]]) not in adapter.view.bodies:
            return max(0.18, travelled - 0.14) if travelled > 0.05 else distance
        travelled += 1e-3  # past its own body's face
    return distance


def clear_view(plant, adapter, target: np.ndarray, azimuth: float, elevation: float, distance: float,
               held: tuple[float, float, float] | None = None) -> tuple[float, float, float]:
    """The azimuth, elevation and distance of a camera that sees `target`, as near to the view asked for as there is.
    `held`, the last answer, is kept while it still sees the target, so that a replay cuts seldom."""
    def seen_from(az: float, el: float) -> float:
        a, e = math.radians(az), math.radians(el)
        back = -np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        return _clear(plant, adapter, target, back, distance)

    if held is not None and (far := seen_from(*held[:2])) >= distance / 2:
        return (*held[:2], far)
    best = (0.0, azimuth, elevation)
    for el in (elevation, min(elevation, -65.0)):
        for turn in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
            far = seen_from(azimuth + turn, el)
            if far >= 0.9 * distance:
                return azimuth + turn, el, far
            best = max(best, (far, azimuth + turn, el))
    return best[1], best[2], best[0]


class Spectator:
    def __init__(self, plant):
        self.plant, self.picture = plant, TrialPicture(plant.model)
        self.session = Session(engine(), world_picture(plant.world, plant.seed), self.picture.models)

    def look(self, pose: list[float], width: int, height: int, *, fovy: float = FOVY, exposure: AutoExposure | None = None
             ) -> np.ndarray:
        """What it sees from `pose` now: height x width x 3. A film's pictures share an `exposure`."""
        from PIL import Image

        _, (rgb,) = self.session.draw(self.picture.poses(self.plant.data), [
            {"width": FINER * width, "height": FINER * height, "fovy": fovy, "pose": pose}])
        return (exposure or AutoExposure())(np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.LANCZOS)))

    def close(self) -> None:
        self.session.close()
