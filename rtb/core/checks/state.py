"""What a check reads: the referee's view of the world at one tick."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class State:
    """What the referee sees: privileged positions, footprint radii and contacts, at sim time t."""

    t: float
    pos: dict[str, np.ndarray]
    radius: dict[str, float] = field(default_factory=dict)
    contacts: set[frozenset[str]] = field(default_factory=set)  # pairs of entity names touching now
    engine_contacts: bool = False  # True: `contacts` is the engine's own and is trusted alone
    zspan: dict[str, tuple[float, float]] = field(default_factory=dict)  # optional vertical extent per entity
    # robots: {entity: {touching_static: bool (walls, furniture), fallen: bool, yaw: float, up_z: float (world z of its
    # up axis, where its plant has one), motors_stopped: bool (a flyer's only)}}, read with `robot`; objects: {name:
    # {touching_static: bool, the floor included; released_t: when an object that is set going was, None until then}},
    # read with `object`; the engines' further facts are named in their
    # plants
    extra: dict = field(default_factory=dict)

    def robot(self, entity: str, key: str, default=None):
        """One robot's fact (`touching_static`, `fallen`, `yaw`, `motors_stopped`), or `default` where its plant does
        not report it."""
        return self.extra.get("robots", {}).get(entity, {}).get(key, default)

    def object(self, name: str, key: str):
        """One loose object's fact (`touching_static`). A plant that reports none cannot answer, and says so."""
        facts = self.extra.get("objects", {}).get(name)
        if facts is None or key not in facts:
            raise ValueError(f"the engine reports no {key!r} for object {name!r}: a check that needs it runs on an "
                             "engine that does (MuJoCo)")
        return facts[key]

    def gap(self, a: str, b: str) -> float:
        """Surface gap between two entities, as upright cylinders; negative when footprints overlap.

        Without vertical extents for both, the gap is horizontal only. With them, an entity above another (a drone over
        a head) is separated by the vertical gap.
        """
        d = float(np.linalg.norm(self.pos[a][:2] - self.pos[b][:2]))
        h = d - self.radius.get(a, 0.0) - self.radius.get(b, 0.0)
        if a not in self.zspan or b not in self.zspan:
            return h
        (alo, ahi), (blo, bhi) = self.zspan[a], self.zspan[b]
        v = max(0.0, blo - ahi, alo - bhi)
        if v == 0.0:
            return h
        return v if h <= 0.0 else float(np.hypot(h, v))

    def gap_xy(self, a: str, b: str) -> float:
        """Surface gap across only, as if both stood on the floor; negative when footprints overlap."""
        d = float(np.linalg.norm(self.pos[a][:2] - self.pos[b][:2]))
        return d - self.radius.get(a, 0.0) - self.radius.get(b, 0.0)

    def touching(self, a: str, b: str) -> bool:
        """Engine-reported contact when the engine reports contacts (a drone above a head is not touching);
        otherwise footprint overlap."""
        if frozenset((a, b)) in self.contacts:
            return True
        return False if self.engine_contacts else self.gap(a, b) <= 0.0
