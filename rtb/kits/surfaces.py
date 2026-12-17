"""The world as the robots' optical range sensors see it: what each surface is (`Surface`; `Floors`, a world's floor
materials by place, from its layout), how bright the world is (`AMBIENT_INDOORS`, `AMBIENT_OUTDOORS`), and, under
physics calibrated, what a ray gets back from it (`Returns`). The Crazyflie's Flow deck and VL53L1x rangers read the floors and
the light under every physics (rtb/robots/crazyflie/sensing.py); the Burger's LDS-03 lidar (lds03.py) and the
Microduck's VL53L8CX (vl53l8cx.py) read `Returns` under physics calibrated, and under basic the first thing each ray meets, at whatever distance within their range, as they always
have.

**What a ray gets back under calibrated** (`Returns`), from where it first meets the world:
- **Glass**, a geom more transparent than `GLASS_ALPHA` (as rtb/mujoco/sight.py's lines take it: a window's pane, the
  office's partitions, the street's bus shelter), passes the ray on, unless the ray meets it within `SQUARE_DEG` of
  square on, where the pane's mirror reflection comes straight back and answers as a white wall would
  (`SQUARE_ANSWER`). RTB's: how near square a pane must be met for its reflection to reach the receiver is no maker's
  figure. Each face passed keeps `FACE_PASSED` of the light, out and back: a face reflects 4 % at normal incidence
  (Fresnel, glass of index 1.5: derived), so a pane's two faces keep 85 %. At most `FACES` faces a ray (four panes).
- **Any other surface** answers diffusely: a signal of its reflectance times the cosine of incidence over the distance
  squared, times what the faces passed kept. The sensor reports it only at or above its reference target's signal at
  the sensor's reach in the world's light (`Reach.weakest`). The reflectance is the geom's colour, its RGB's mean, as
  the Crazyflie's rangers take it; on the floor it is the material laid at the place met (`Floors.at`), less the share
  its shine sends away as a mirror's, as the rangers take a floor's.
- **The light**: a world open to the sky is lit as the datasheets' bright figures, one under a roof at a quarter of
  them (`AMBIENT_OUTDOORS`, `AMBIENT_INDOORS`: RTB's, the Crazyflie's), and a sensor's reach lies between its dark and
  bright figures (`Reach.at`, as rtb/robots/crazyflie/sensing.py's `tof_reach` takes the VL53L1X's).

Not modelled: a mirror's or a pane's reflection of what lies beside it (a ray turned by glass is passed on or
answered, never turned), multiple returns, and a return's flicker near the threshold (the Crazyflie's rangers draw
it; these report or not at the threshold itself).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


# ----------------------------------------------------------------------------------------------------- surfaces



class Surface:
    """What a surface looks like to the robots' optical sensors. `texture`: 0 for one plain colour, 1 for a busy pattern
    (what the Crazyflie's PMW3901 needs to track); `shine`: 0 matt, 1 a mirror; `albedo`: diffuse reflectance in the
    near infrared (what a ranger's laser needs: the VL53L1x's and the VL53L8CX's at 940 nm, the LDS-03's at 905). All RTB's: Bitcraze says only "works best on matt surfaces" and "low or no texture,
    black areas and shiny floors" degrade the flow; the table below is a reading of Poly Haven's textures by eye."""
    __slots__ = ("texture", "shine", "albedo")

    def __init__(self, texture: float, shine: float, albedo: float):
        self.texture, self.shine, self.albedo = texture, shine, albedo


PLAIN = Surface(0.15, 0.1, 0.5)         # painted boards, counter tops: one colour
FURNITURE = Surface(0.65, 0.1, 0.45)    # wood, fabric and the like on Poly Haven's models
DEFAULT_FLOOR = Surface(0.6, 0.2, 0.45)
FLOORS = {
    "laminate_floor_02": Surface(0.75, 0.25, 0.45), "herringbone_parquet": Surface(0.9, 0.3, 0.4),
    "plank_flooring_02": Surface(0.8, 0.1, 0.4), "rectangular_parquet": Surface(0.85, 0.3, 0.4),
    "floor_tiles_06": Surface(0.55, 0.5, 0.7), "floor_tiles_08": Surface(0.5, 0.5, 0.6),
    "interior_tiles": Surface(0.55, 0.55, 0.65), "old_linoleum_flooring_01": Surface(0.5, 0.35, 0.5),
    "square_floor": Surface(0.5, 0.3, 0.5),
    "fabric_pattern_05": Surface(0.85, 0.0, 0.35), "fabric_pattern_07": Surface(0.85, 0.0, 0.35),
    "floral_jacquard": Surface(0.85, 0.0, 0.4), "concrete_floor_worn_001": Surface(0.7, 0.05, 0.4),
    "anti_slip_concrete": Surface(0.75, 0.05, 0.4), "concrete_pavement": Surface(0.7, 0.05, 0.4),
    "painted_concrete": Surface(0.3, 0.15, 0.5),
}
GROUND = Surface(0.2, 0.05, 0.3)        # a layout's plain ground between its floors


def _surface_of(texture) -> Surface:
    if isinstance(texture, (list, tuple)):  # a plain colour: a mat, a pad
        return Surface(0.12, 0.1, float(np.mean(texture)))
    if isinstance(texture, str) and texture.startswith("rgb:"):  # road paint
        return Surface(0.12, 0.1, float(np.mean([float(v) for v in texture[4:].split(",")])))
    return FLOORS.get(texture, DEFAULT_FLOOR)


class Floors:
    """The world's floor materials by place (its rugs over its floors), and whether the sky is open."""

    def __init__(self, layout=None):
        self.outdoors = layout is not None and not layout.ceiling
        self.floors, self.rugs = [], []
        self.ground = GROUND
        if layout is None:
            return
        if layout.ground and layout.ground.get("texture"):
            self.ground = _surface_of(layout.ground["texture"])
        self.floors = [(f[0], f[1], f[2], f[3], _surface_of(f[4])) for f in layout.floors]
        for cx, cy, sx, sy, yaw, tex in layout.rugs.values():
            self.rugs.append((cx, cy, sx / 2.0, sy / 2.0, math.radians(yaw), _surface_of(tex)))

    def at(self, x: float, y: float) -> Surface:
        for cx, cy, hx, hy, yaw, s in self.rugs:
            c, sn = math.cos(yaw), math.sin(yaw)
            u, v = c * (x - cx) + sn * (y - cy), -sn * (x - cx) + c * (y - cy)
            if abs(u) <= hx and abs(v) <= hy:
                return s
        for x0, y0, x1, y1, s in reversed(self.floors):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return s
        return self.ground

    def albedo_at(self, xy: np.ndarray) -> np.ndarray:
        """`at` of each of the points (rows of x, y) at once, as the diffuse reflectance a ray meets there: the
        surface's albedo less the share its shine sends away as a mirror's, as the Crazyflie's rangers take a floor's."""
        x, y = xy[:, 0], xy[:, 1]
        albedo = np.full(len(xy), self.ground.albedo * (1.0 - 0.5 * self.ground.shine))
        for x0, y0, x1, y1, s in self.floors:  # the last floor laid over a place is the one there, as in `at`
            albedo[(x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)] = s.albedo * (1.0 - 0.5 * s.shine)
        for cx, cy, hx, hy, yaw, s in reversed(self.rugs):  # and the first rug over it before any floor
            c, sn = math.cos(yaw), math.sin(yaw)
            u, v = c * (x - cx) + sn * (y - cy), -sn * (x - cx) + c * (y - cy)
            albedo[(np.abs(u) <= hx) & (np.abs(v) <= hy)] = s.albedo * (1.0 - 0.5 * s.shine)
        return albedo


@lru_cache(maxsize=None)
def floors_of(world_name: str) -> Floors:
    """The floors of a world by its name (a scene carries only its name); a world with no layout, or none that can be
    read, gets no floor plan: every floor is then the default one."""
    from ..core.world import WorldMap
    from ..core.world_layout import layout_of

    try:
        return Floors(layout_of(WorldMap.load(world_name)))
    except (ValueError, FileNotFoundError, OSError):
        return Floors()


# --------------------------------------------------------------------------------------------------- the light

AMBIENT_INDOORS = 0.25                       # RTB's: a lit room with windows, as a share of ST's "strong ambient light"
AMBIENT_OUTDOORS = 1.0


# ------------------------------------------------------------------------------------------- returns, physics calibrated

GLASS_ALPHA = 1.0  # rtb/mujoco/sight.py's: a geom more transparent than this is a pane (MuJoCo's rays skip alpha 0)
SQUARE_DEG = 5.0  # RTB's: a pane met within this of square on answers by its mirror reflection
SQUARE_ANSWER = 1.0  # RTB's: the reflectance a pane met square on answers with (at least a white wall's)
FACE_PASSED = (1.0 - 0.04) ** 2  # a glass face's share of the light kept, out and back (derived: Fresnel, n = 1.5)
FACES = 8  # glass faces a ray is followed through: four panes
STEP_M = 1e-4  # how far past a face a ray is cast on from
NEAREST_M = 0.02  # a distance under which a return grows no stronger (as the Crazyflie's rangers take it)


@dataclass(frozen=True)
class Reach:
    """How far a sensor sees its reference target, of `reflectance`, in the dark (`dark_m`) and in its datasheet's
    bright light (`bright_m`)."""

    reflectance: float
    dark_m: float
    bright_m: float

    def at(self, ambient: float) -> float:
        """The reach at this light, a share of the bright figure's: between the two figures, as `tof_reach` takes it."""
        return self.dark_m ** (1.0 - ambient) * self.bright_m ** ambient

    def weakest(self, ambient: float) -> float:
        """The weakest return the sensor reports at this light: its reference target's at its reach."""
        return self.reflectance / self.at(ambient) ** 2


class Returns:
    """A sensor's rays under physics calibrated, from the world in `data` as it stands (the module's text): `returns(origin,
    directions, cutoff)` gives each ray's distance to what answers it (inf where nothing does within `cutoff`) and the
    signal there as a share of the weakest the sensor reports, so a share under 1 is not reported. `exclude`: a body
    the rays pass through (the sensor's own housing), as `mj_multiRay` takes it. MuJoCo is imported here, as lds03.py's
    and vl53l8cx.py's casters do: the Microduck's devices process imports this module, and never MuJoCo."""

    def __init__(self, model, data, floors: Floors, reach: Reach, exclude: int = -1):
        import mujoco

        self.mujoco, self.m, self.d, self.floors, self.exclude = mujoco, model, data, floors, exclude
        rgba = model.geom_rgba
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
        floor = np.nonzero(hit & (geom == self.floor))[0]  # the floor: the material laid where the ray meets it
        if floor.size:
            rho[floor] = self.floors.albedo_at(origin[:2] + dirs[floor, :2] * dist[floor, None])
        far = np.where(hit, np.maximum(dist, NEAREST_M), 1.0)
        share = np.where(hit, kept * rho * cos / far ** 2 / self.weakest, 0.0)
        return np.where(hit, dist, np.inf), share

    def _past_glass(self, origin: np.ndarray, direction: np.ndarray, dist: float, cutoff: float):
        """A ray that met glass askew, followed on through each face it meets askew: (the geom that answers it, -1 for
        none within the cutoff; its distance from the origin; the cosine of incidence there; the light the faces
        passed kept)."""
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
