"""`rtb robots workspace`: whether an arm bolted somewhere gets its fingers to a point, and turned which ways."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.categories import _kit_class
from ..robots import imported_traits
from ..exits import Refused

HEADINGS = range(-180, 180, 45)


def reach(robot: str, mount, yaw_deg: float, points: dict[str, Any]) -> dict[str, Any]:
    """The headings at which `robot`, bolted at `mount`, gets to each of `points` (world x, y, z) with its fingers down.
    An imported arm answers by its reach alone (`traits.yaml`), at every heading."""
    mount, yaw = np.asarray(mount, float), math.radians(yaw_deg)
    if traits := imported_traits(robot):
        def gets(p, heading):
            return any(m.reach_min_m <= np.linalg.norm(p - mount) <= m.reach_m for m in traits.manipulators)
    elif (reaching := getattr(_kit_class(robot), "reaching", None)) is None:
        raise Refused(f"{robot} is no bolted arm: it moves up to things, and `rtb prove` shows what it can do there")
    else:
        gets = reaching(tuple(mount), yaw)
    found = {name: [deg for deg in HEADINGS if gets(np.asarray(p, float), math.radians(deg))] for name, p in points.items()}
    return {"robot": robot, "mount": mount.tolist(), "yaw_deg": yaw_deg, "all_reachable": all(found.values()),
            "points": {name: {"at": list(map(float, points[name])), "reachable": bool(degs), "headings_deg": degs}
                       for name, degs in found.items()}}
