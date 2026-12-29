"""The world as the robots' lidars and depth sensors see it: what each surface is, how bright the world is, and what a
ray gets back (`Returns`).

Glass passes a ray on, unless met within `SQUARE_DEG` of square: its mirror reflection then answers. Any other surface
answers with its reflectance times the cosine of incidence over the distance squared, and a sensor reports it from the
signal its reference target gives at its reach in the world's light (`Reach`). Not modelled: what a pane or mirror
reflects from beside it, multiple returns, and flicker near the threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.ground import Covering, Ground
from ..core.materials import material


@dataclass(frozen=True)
class Surface:
    """A material's `laser` (rtb/core/materials.yaml), RTB's reading of its texture by eye."""

    shine: float  # 0 matt, 1 a mirror
    albedo: float  # diffuse reflectance in the near infrared (905 to 940 nm)


DEFAULT_FLOOR = Surface(0.2, 0.45)


class Floors:
    def __init__(self, place: dict | None = None):
        self.outdoors = bool((place or {}).get("outdoor"))
        self._ground = Ground(place)
        # less the share the shine sends away as a mirror's
        self._albedo = np.array([s.albedo * (1.0 - 0.5 * s.shine) for s in map(_surface, self._ground.coverings)])

    def albedo_at(self, xy: np.ndarray) -> np.ndarray:
        return self._albedo[self._ground.at(xy[:, 0], xy[:, 1])]


def _surface(covering: Covering) -> Surface:
    of = material(covering.material) if covering.material else None
    if of and of.laser:
        return Surface(*of.laser)
    colour = covering.colour if of is None else of.colour if covering.material.startswith("rgb:") else None
    return Surface(0.1, float(np.mean(colour[:3]))) if colour else DEFAULT_FLOOR


AMBIENT_INDOORS = 0.25                       # RTB's: a lit room with windows, as a share of a datasheet's bright light
AMBIENT_OUTDOORS = 1.0


SQUARE_DEG = 5.0  # RTB's: no maker says how near square a pane's reflection reaches the receiver
SQUARE_ANSWER = 1.0  # RTB's: the reflectance it then answers with, at least a white wall's
FACE_PASSED = (1.0 - 0.04) ** 2  # out and back through one glass face (derived: Fresnel, n = 1.5)
FACES = 8  # that a ray is followed through: four panes
STEP_M = 1e-4  # past a face, to cast on from
NEAREST_M = 0.02  # under it a return grows no stronger


@dataclass(frozen=True)
class Reach:
    """How far a sensor sees a target of `reflectance`, in the dark and in its datasheet's bright light."""

    reflectance: float
    dark_m: float
    bright_m: float

    def at(self, ambient: float) -> float:
        """The reach in this light, a share of the bright figure's."""
        return self.dark_m ** (1.0 - ambient) * self.bright_m ** ambient

    def weakest(self, ambient: float) -> float:
        return self.reflectance / self.at(ambient) ** 2


class Returns:
    """A sensor's rays, from the world in `data` as it stands: each one's distance to what answers (inf: none in
    `cutoff`), and its signal as a share of the weakest the sensor reports. `exclude` is a body they pass through."""

    def __init__(self, model, data, floors: Floors, reach: Reach, exclude: int = -1):
        import mujoco  # not at the top: the Microduck's devices process imports this module without MuJoCo

        from ..mujoco.geoms import GLASS_ALPHA, colours

        self.mujoco, self.m, self.d, self.floors, self.exclude = mujoco, model, data, floors, exclude
        rgba = colours(model)
        self.pane = rgba[:, 3] < GLASS_ALPHA
        self.reflectance = rgba[:, :3].mean(axis=1)
        self.floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.weakest = reach.weakest(AMBIENT_OUTDOORS if floors.outdoors else AMBIENT_INDOORS)
        self.square = math.cos(math.radians(SQUARE_DEG))
        self._geom = np.array([-1], dtype=np.int32)
        self._normal = np.zeros(3)

    def __call__(self, origin: np.ndarray, dirs: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
        n = len(dirs)
        geom, dist, normal = np.empty(n, np.int32), np.empty(n), np.empty(3 * n)
        self.mujoco.mj_multiRay(self.m, self.d, origin, dirs.ravel(), None, 1, self.exclude, geom, dist, normal, n,
                                cutoff)
        cos = np.abs(np.einsum("ij,ij->i", normal.reshape(n, 3), dirs))
        kept = np.ones(n)
        for i in np.nonzero((geom >= 0) & self.pane[np.maximum(geom, 0)] & (cos < self.square))[0]:
            geom[i], dist[i], cos[i], kept[i] = self._past_glass(origin, dirs[i], float(dist[i]), cutoff)
        hit = geom >= 0
        at = np.maximum(geom, 0)
        rho = np.where(self.pane[at], SQUARE_ANSWER, self.reflectance[at])
        floor = np.nonzero(hit & (geom == self.floor))[0]  # by the material laid where the ray meets it
        if floor.size:
            rho[floor] = self.floors.albedo_at(origin[:2] + dirs[floor, :2] * dist[floor, None])
        far = np.where(hit, np.maximum(dist, NEAREST_M), 1.0)
        share = np.where(hit, kept * rho * cos / far ** 2 / self.weakest, 0.0)
        return np.where(hit, dist, np.inf), share

    def _past_glass(self, origin: np.ndarray, direction: np.ndarray, dist: float, cutoff: float):
        """A ray that met glass askew: its geom (-1: none), distance from the origin, cosine there, and light kept."""
        kept, travelled = 1.0, 0.0
        for _ in range(FACES):
            kept *= FACE_PASSED
            travelled += dist + STEP_M
            dist = self.mujoco.mj_ray(self.m, self.d, origin + direction * travelled, direction, None, 1, self.exclude,
                                      self._geom, self._normal)
            g = int(self._geom[0])
            if g < 0 or travelled + dist > cutoff:
                return -1, math.inf, 0.0, kept
            cos = abs(float(self._normal @ direction))
            if not self.pane[g] or cos >= self.square:
                return g, travelled + dist, cos, kept
        return -1, math.inf, 0.0, kept
