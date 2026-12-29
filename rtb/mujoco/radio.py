"""Whether a wall or the ground stands between two robots' antennas, for `RadioMedium`."""

from __future__ import annotations

import mujoco
import numpy as np

from ..core.radio import LosCallback
from .geoms import GLASS_ALPHA, colours

ANTENNA_Z_OFFSET_M = 0.15  # default transceiver antenna height above robot root origin
# the names of what stops a radio: a place's ground, walls, ceiling and decks, and a town's buildings. The rest is
# furniture.
WALLS = ("floor", "place/", "prop/block", "prop/roof")


def mujoco_los_fn(plant, *, antenna_z_offset: float = ANTENNA_Z_OFFSET_M) -> LosCallback:
    """A `(sender, recipient, pos_a, pos_b) -> bool` predicate, by a ray through `plant`'s model. Furniture, robots,
    people and glass don't stop a radio."""
    model, data = plant.model, plant.data
    fixed = model.body_weldid[model.geom_bodyid] == 0
    walls = np.array([model.geom(g).name.startswith(WALLS) for g in range(model.ngeom)], dtype=bool)
    stops = fixed & walls & (colours(model)[:, 3] >= GLASS_ALPHA)
    geom_buf = np.array([-1], dtype=np.int32)

    def _los(sender: str, recipient: str, pos_a: np.ndarray, pos_b: np.ndarray) -> bool:
        origin = np.asarray(pos_a, dtype=float) + (0.0, 0.0, antenna_z_offset)
        vec = np.asarray(pos_b, dtype=float) + (0.0, 0.0, antenna_z_offset) - origin
        remaining = float(np.linalg.norm(vec))
        if remaining <= 1e-4:
            return True
        unit = vec / remaining
        while remaining > 0.0:
            hit = mujoco.mj_ray(model, data, origin, unit, None, 1, -1, geom_buf)
            if hit < 0.0 or hit >= remaining:
                return True
            if stops[geom_buf[0]]:
                return False
            origin, remaining = origin + unit * (hit + 1e-3), remaining - (hit + 1e-3)
        return True

    return _los
