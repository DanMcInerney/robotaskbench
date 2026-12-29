"""The physics' thread held, busy, once in an episode on the real-time host, as a host that stalls holds it."""

from __future__ import annotations

import time


class Stall:
    """Holds `kit`'s next step from `at_s` of the episode on for `ms`. `made` is the hold as `[(t, held ms)]`. The run
    goes on to its end, though the gate voids it."""

    def __init__(self, kit, ms: float, at_s: float):
        self.made: list[tuple[float, float]] = []
        self.at_s = at_s
        advance = kit.advance

        def held(t: float) -> None:
            advance(t)
            if self.made or t < at_s or not kit.in_episode:
                return
            began = time.perf_counter_ns()
            while time.perf_counter_ns() < began + round(ms * 1e6):  # busy: the thread keeps running
                pass
            self.made.append((t, (time.perf_counter_ns() - began) / 1e6))

        kit.advance, kit._void = held, lambda: False
