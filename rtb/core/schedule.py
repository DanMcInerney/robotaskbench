"""When a periodic job is due on the simulated clock: at the first physics step at or after its time.
- `Ticker` counts from the last due time, so it doesn't drift: the movers;
- `Slots` has slots at n/hz and skips the ones gone by, so a slow job lowers its rate: a camera's frames;
- `Every` counts from the last due time but never bunches up after a gap: a kit's sensors.
"""

from __future__ import annotations

import math

# Rounding skips no tick this close before its time. After minutes of small steps the clock's own rounding passes this,
# and then a tick comes one step late.
TOLERANCE_S = 1e-9


class Ticker:
    def __init__(self, period_s: float):
        self.period_s = period_s
        self.next_t = 0.0

    def fire(self, t: float) -> bool:
        if t + TOLERANCE_S >= self.next_t:
            self.next_t += self.period_s
            return True
        return False


SLOT_TOLERANCE_S = 1e-6  # far over the rounding that a run's clock gathers


class Slots:
    """A job `hz` times a second: ask `due`, then `take`. One slot taken a step late makes none after it late."""

    def __init__(self, hz: float):
        self.hz = float(hz)
        self.n = 0  # the next slot

    def due(self, t: float) -> bool:
        return t + SLOT_TOLERANCE_S >= self.n / self.hz

    def take(self, t: float) -> None:
        """The next slot is then the first after `t`."""
        self.n = max(self.n, math.floor((t + SLOT_TOLERANCE_S) * self.hz)) + 1


class Every:
    def __init__(self, hz: float):
        self.period, self.next = 1.0 / hz, 0.0

    def due(self, t: float) -> bool:
        if t + 1e-9 >= self.next:
            self.next = max(self.next + self.period, t)
            return True
        return False
