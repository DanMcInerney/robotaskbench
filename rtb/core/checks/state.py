"""What a check reads: the referee's view of the world at one tick."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class State:
    """The referee's view at sim time t: privileged positions, footprint radii and contacts."""

    t: float
    pos: dict[str, np.ndarray]
    radius: dict[str, float] = field(default_factory=dict)
    contacts: set[frozenset[str]] = field(default_factory=set)  # pairs of entity names touching now
    engine_contacts: bool = False  # `contacts` is the engine's own, and is trusted alone
    zspan: dict[str, tuple[float, float]] = field(default_factory=dict)  # vertical extents, where known
    # robots: {entity: {touching_static (walls, furniture), fallen, yaw, up_z (world z of its up axis), motors_stopped
    # (a flyer's)}}; objects: {name: {touching_static (the floor too), released_t (None until it is set going)}}
    extra: dict = field(default_factory=dict)

    def robot(self, entity: str, key: str, default=None):
        return self.extra.get("robots", {}).get(entity, {}).get(key, default)

    def object(self, name: str, key: str):
        """A plant that reports no such fact cannot answer, and says so."""
        facts = self.extra.get("objects", {}).get(name)
        if facts is None or key not in facts:
            raise ValueError(f"the engine reports no {key!r} for object {name!r}: a check that needs it runs on an "
                             "engine that does (MuJoCo)")
        return facts[key]

    def gap(self, a: str, b: str) -> float:
        """Surface gap between upright cylinders, negative when they overlap; horizontal only without both heights."""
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
        d = float(np.linalg.norm(self.pos[a][:2] - self.pos[b][:2]))
        return d - self.radius.get(a, 0.0) - self.radius.get(b, 0.0)

    def touching(self, a: str, b: str) -> bool:
        """Contact as the engine reports it, else footprint overlap."""
        if frozenset((a, b)) in self.contacts:
            return True
        return False if self.engine_contacts else self.gap(a, b) <= 0.0
