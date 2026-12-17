"""Where a mover heads next: its schedule, then wandering between spots with seeded dwell times.

The engines (MuJoCo, the fake plant) walk the movers themselves: `scheduled` and `wander` say where to head, and
`finished_path` draws the dwell on reaching a path's end.
"""

from __future__ import annotations

import numpy as np

from ..core.case import MoverSpec


class GoalPolicy:
    def __init__(self, spec: MoverSpec, rng: np.random.Generator, first: str):
        """`first` is the start spot, already drawn from `rng`: the dwell draw below must come after that one."""
        self.spec, self.rng = spec, rng
        self.goal: str | None = first
        self.idle_until = float(rng.uniform(*spec.dwell_s)) if spec.wander else 0.0
        self.schedule_i = 0

    def _due(self, t: float) -> list[str]:
        """The schedule's spots whose times have come, in order."""
        sched, due = self.spec.schedule, []
        while self.schedule_i < len(sched) and sched[self.schedule_i][0] <= t:
            due.append(sched[self.schedule_i][1])
            self.schedule_i += 1
        return due

    def _pick(self) -> str:
        choices = [s for s in self.spec.wander if s != self.goal] or list(self.spec.wander)
        return str(self.rng.choice(choices))

    def scheduled(self, t: float) -> list[str]:
        """Spots to head for now, in schedule order; the last becomes the goal."""
        due = self._due(t)
        if due:
            self.goal = due[-1]
        return due

    def wander(self, t: float) -> str | None:
        """For a mover with no path: a new spot once it has dwelled long enough, else None."""
        if not self.spec.wander or t < self.idle_until:
            return None
        self.goal = self._pick()
        return self.goal

    def finished_path(self, t: float) -> None:
        """The mover reached the end of its path: a wanderer dwells for a seeded time."""
        if self.spec.wander:
            self.idle_until = t + float(self.rng.uniform(*self.spec.dwell_s))
