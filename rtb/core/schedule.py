"""Rate schedulers: when a periodic job is due on the simulated clock, and the rate of every job in the MuJoCo plant.

An engine steps physics at its own timestep and runs slower jobs on the steps where they fall due. Each job's rate and
its due-time rule, as the code runs them (no rule is shared, so none is unified here):
- Physics: whole steps at the robot's timestep (0.5 ms for the Pupper, 1 ms for the Crazyflie, 2 ms for the TurtleBot3
  and the B601, 5 ms for LeKiwi and the Microduck), up to the requested time (`MujocoPlant.step`).
- The robot's control tick: 50 Hz, before the physics step, re-anchored: the next tick is due `control_dt` after the one
  that ran, not after the one that was due (`Robot.control`). A kit's settling loop calls `control` itself.
- The movers: 50 Hz, accumulated: the next due time is a period after the last due time, so a rate that is not a
  multiple of the timestep does not drift (`Ticker`, below).
- Camera frames: at the camera's `hz`, in slots at n/hz from the episode's 0, so the rate holds on average whatever the
  timestep (`Slots`, below); asked for at the first physics step at or past the slot, or at the end of a
  `MujocoPlant.step`. While the last frame is still being drawn the slot stays due and is asked for again at the next
  step; the slots gone by when one is taken are skipped, so a slow renderer lowers the rate (rtb/mujoco/eye.py).
- The trace: 10 Hz, accumulated, `t >= next - 1e-9` (rtb/core/recorder.py).
- A kit's sensor clocks: a period each, re-anchored with catch-up (`Every`, below).
"""

from __future__ import annotations

import math

# A step this close before the due time already counts as due, so rounding cannot skip a tick. That holds only until
# the physics clock's accumulated rounding error passes this. The movers' 50 Hz tick then fires one step late, measured
# first at 187.52 s with 0.5 ms steps (the Pupper), 335.22 s with 1 ms and 639.22 s with 2 ms, and not within an hour
# with 5 ms. It is never more than the one step: the error after an hour is under 1 us.
TOLERANCE_S = 1e-9


class Ticker:
    def __init__(self, period_s: float):
        self.period_s = period_s
        self.next_t = 0.0

    def fire(self, t: float) -> bool:
        """True when a tick falls due at simulated time t; the following tick is then one period later."""
        if t + TOLERANCE_S >= self.next_t:
            self.next_t += self.period_s
            return True
        return False


SLOT_TOLERANCE_S = 1e-6  # a step this close before a slot is in it: far over the rounding a run's clock gathers


class Slots:
    """A job `hz` times a second, in slots at n/hz from 0 (`due`, then `take`), each worked out from its number, so
    nothing drifts: a slot between two physics steps is taken at the second, and the next is no later for it."""

    def __init__(self, hz: float):
        self.hz = float(hz)
        self.n = 0  # the next slot

    def due(self, t: float) -> bool:
        return t + SLOT_TOLERANCE_S >= self.n / self.hz

    def take(self, t: float) -> None:
        """The slot due is taken at `t`: the next is the first after `t`, those between them skipped."""
        self.n = max(self.n, math.floor((t + SLOT_TOLERANCE_S) * self.hz)) + 1


class Every:
    """A sensor's sampling clock: `due(t)` is true once per period."""

    def __init__(self, hz: float):
        self.period, self.next = 1.0 / hz, 0.0

    def due(self, t: float) -> bool:
        if t + 1e-9 >= self.next:
            self.next = max(self.next + self.period, t)
            return True
        return False
