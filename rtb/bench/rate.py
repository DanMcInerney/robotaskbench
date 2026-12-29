"""How many of a run's trials may be under way at once, by what the model's provider says.

A run plays all that its machine holds until the provider refuses a call (429, 529). The solver makes that call again, so
its trial goes on, only slower. From then on the run plays one fewer than were under way, and one more for each trial that
ends without a refusal: it settles at what the provider takes, with no number to set."""

from __future__ import annotations

import math


class RateLimit:
    """The run's lock guards it."""

    def __init__(self) -> None:
        self.most = math.inf

    def room(self, flying: int) -> float:
        """How many more may start now, beside the `flying`."""
        return max(0, self.most - flying)

    def refused(self, flying: int) -> bool:
        """The provider refused a call of one of the `flying`. Whether fewer may be under way now."""
        before, self.most = self.most, max(1, min(self.most, flying - 1))
        return self.most < before

    def ended_well(self) -> None:
        """A trial ended whose calls were all answered."""
        self.most += 1

    def said(self) -> dict:
        """For the report and the terminal: empty where nothing was refused."""
        return {"at_once": self.most} if self.most < math.inf else {}
