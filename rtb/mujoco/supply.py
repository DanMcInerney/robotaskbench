"""Supply pads: the hunt's pit stop.

A pad is one of the case's loose objects, a flat square on the ground. A robot that fires (the Crazyflie with its
launcher deck) and lands on one, its centre over the pad and its motors stopped, and stays so for `park_s`, is served
once: its launcher loaded and its tank filled, and its battery swapped (the kit's `resupply`). It is served again only
after it has left the pad (its motors on, or its centre off it) and landed again. Either robot may use either pad, as
often as it likes. With `start_empty`, every robot that fires starts with its magazine empty (the kit's
`start_empty`), as the plan's drones do.

The service is the world's, judged on the truth at the end of each control step (`Supply.step`), so a replay serves
at the same ticks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Stay:
    """A robot parked on a pad, motors stopped: since when, and whether this stay has been served."""

    since: float
    served: bool = False


@dataclass
class Supply:
    """The pads of one episode: each pad's centre (x, y) and half side, the time to stay, and each robot's stay on a pad
    while it is parked on one (`stays`, by entity: none while it is off every pad or flying)."""
    pads: dict[str, tuple[float, float, float]]
    park_s: float
    stays: dict[str, Stay] = field(default_factory=dict)

    def on_pad(self, xy: np.ndarray) -> str | None:
        """The pad whose square holds the point, or None: the one rule of where a pad is. The service reads it, and so
        does the referee, through each robot's fact `on_pad` (plant.py) and the check of that name."""
        for name, (x, y, half) in self.pads.items():
            if abs(float(xy[0]) - x) <= half and abs(float(xy[1]) - y) <= half:
                return name
        return None

    def step(self, t: float, robots: dict) -> None:
        """After a control step at time t: each robot that fires (`robots`, by entity) served if it has stayed its
        `park_s` on a pad, motors stopped."""
        for entity, robot in robots.items():
            if not robot.fires:
                continue
            here = robot.motors_stopped() and self.on_pad(robot.view.pos()[:2]) is not None
            if not here:
                self.stays.pop(entity, None)
                continue
            stay = self.stays.get(entity)
            if stay is None:
                self.stays[entity] = stay = Stay(t)
            if not stay.served and t - stay.since >= self.park_s - 1e-9:
                robot.resupply()
                self.stays[entity] = Stay(stay.since, served=True)
