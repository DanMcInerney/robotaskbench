"""MuJoCo geometry line-of-sight raycaster for `RadioMedium` (Phase 3.3).

Uses `mujoco.mj_ray` to determine whether an opaque static wall or structure blocks radio propagation between two
robots' antenna heights, ignoring both robots' own bodies and transparent glass panes.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..core.radio import LosCallback

ANTENNA_Z_OFFSET_M = 0.15  # default transceiver antenna height above robot root origin
GLASS_ALPHA = 1.0  # translucent window panes do not occlude RF


def mujoco_los_fn(plant, *, antenna_z_offset: float = ANTENNA_Z_OFFSET_M) -> LosCallback:
    """Return a `(sender, recipient, pos_a, pos_b) -> bool` raycast LOS predicate backed by `plant`'s MuJoCo model."""
    model = plant.model
    data = plant.data
    see_through = model.geom_rgba[:, 3] < GLASS_ALPHA
    geom_buf = np.array([-1], dtype=np.int32)

    body_sets = {entity: set(adapter.view.bodies) for entity, adapter in plant.adapters.items()}
    root_ids = {entity: int(adapter.view.root) for entity, adapter in plant.adapters.items()}
    # Include attachments on each robot as part of that robot's ignored bodies
    for entity, adapter in plant.adapters.items():
        body_sets[entity].update(adapter.attachments.values())

    def _los(sender: str, recipient: str, pos_a: np.ndarray, pos_b: np.ndarray) -> bool:
        p0 = np.asarray(pos_a, dtype=float).copy()
        p1 = np.asarray(pos_b, dtype=float).copy()
        p0[2] += antenna_z_offset
        p1[2] += antenna_z_offset
        vec = p1 - p0
        dist = float(np.linalg.norm(vec))
        if dist <= 1e-4:
            return True
        unit = vec / dist
        ignore = body_sets.get(sender, set()) | body_sets.get(recipient, set())
        exclude_body = root_ids.get(sender, -1)
        origin = p0
        remaining = max(0.0, dist - 0.03)
        for _ in range(32):
            if remaining <= 0.0:
                return True
            hit = mujoco.mj_ray(model, data, origin, unit, None, 1, exclude_body, geom_buf)
            if hit < 0.0 or hit >= remaining:
                return True
            geom = int(geom_buf[0])
            body = int(model.geom_bodyid[geom])
            if body in ignore or see_through[geom]:
                advance = hit + 1e-3
                origin = origin + unit * advance
                remaining -= advance
                exclude_body = body
                continue
            return False
        return False

    return _los
