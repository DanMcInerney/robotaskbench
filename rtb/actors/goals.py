"""Where a mover heads next: its schedule, then wandering between spots with seeded dwell times."""

from __future__ import annotations

import numpy as np

from ..core.case import MoverSpec


class GoalPolicy:
    def __init__(self, spec: MoverSpec, rng: np.random.Generator, first: str):
        """`first` is already drawn from `rng`: the dwell drawn below must come after it."""
        self.spec, self.rng = spec, rng
        self.goal: str | None = first
        self.idle_until = float(rng.uniform(*spec.dwell_s)) if spec.wander else 0.0
        self.schedule_i = 0
        self.put_off: str | None = None  # a spot of the schedule's that it found no way to, and tries again

    def _due(self, t: float) -> list[str]:
        sched, due = self.spec.schedule, []
        while self.schedule_i < len(sched) and sched[self.schedule_i][0] <= t:
            due.append(sched[self.schedule_i][1])
            self.schedule_i += 1
        return due

    def _pick(self) -> str:
        spots = list(self.spec.wander) or self.spec.spots()
        return str(self.rng.choice([s for s in spots if s != self.goal] or spots))

    def scheduled(self, t: float) -> list[str]:
        """Spots to head for now, in order; the last becomes the goal."""
        due = self._due(t)
        if due:
            self.goal, self.put_off = due[-1], None
        return due

    def wander(self, t: float) -> str | None:
        """For a mover with no path: a new spot once it has dwelled long enough."""
        if self.put_off:
            self.goal, self.put_off = self.put_off, None
            return self.goal
        if not self.spec.wander or t < self.idle_until:
            return None
        self.goal = self._pick()
        return self.goal

    def elsewhere(self) -> str:
        """Another of its spots, the way to its goal being blocked. A schedule's spot it only puts off."""
        if not self.spec.wander:
            self.put_off = self.put_off or self.goal
        self.goal = self._pick()
        return self.goal

    def finished_path(self, t: float) -> None:
        if self.spec.wander:
            self.idle_until = t + float(self.rng.uniform(*self.spec.dwell_s))
