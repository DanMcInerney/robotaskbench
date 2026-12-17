"""The machine's ways of refusing a run, by what running it again would do (30 November 2026). `NoRoom` and `NoAnswer`
are each the machine's of the moment (rtb/core/ending.py's `MachineUnready`): a void, by name, run again. `TooSmall`
would only happen again. Each is raised before any solver has run, so none is ever scored.

Until then only the wait for a stack's room ended in a `NoRoom`. A GPU that stayed busy, Docker's disk and a Docker
that didn't answer all ended in a plain `RuntimeError`, which a run filed as a runner's error and didn't run
again, and a stack this machine could never hold waited an hour and was then run again, twice.

Since 1 December 2026 room is the machine's keeper's to give, and a trial's line to it raises all three
(rtb/keeper/client.py's `TrialLine`)."""

from __future__ import annotations

import time
from collections.abc import Callable

from ..core.ending import MachineUnready
from .machine import Absent, Answered, Unanswered

ASK_S = 30.0  # how long a question the machine must answer is put to it again, after its first answer's time
ASK_AGAIN_S = 1.0


class NoRoom(MachineUnready):
    """The machine had no room for a run in the time it was given to wait: for a trial (the keeper's room rule,
    rtb/keeper/room.py), or on the GPU its cameras draw on (rtb/render/health.py). It's the machine's, as a void is, so
    the trial is played again (rtb/bench/run.py), never scored."""

    failure = "no_room"


class NoAnswer(MachineUnready):
    """Something each start needs of the machine for a moment never came: `nvidia-smi` didn't answer (`sure`), the
    machine's keeper didn't start or answer (rtb/keeper/client.py), or its tree's renderer (rtb/render/start.py).
    There may be room, and no one can say. Run again, as `NoRoom` is."""

    failure = "no_answer"


class TooSmall(RuntimeError):
    """This machine could never hold this, with nothing else on it: it is refused at once, and running it again here
    would change nothing."""


def sure(ask: Callable[[], Answered | Absent | Unanswered], wait_s: float | None = None):
    """What `ask` answers, for a decision that needs it (what draws a camera): its value, or None where what would
    answer is `Absent`. `Unanswered` is neither: it is asked again for `wait_s` (ASK_S), and then `NoAnswer`, by
    name, so that one slow answer under load never stands for a machine without the thing. Until 30 November 2026
    one slow `docker info` did, for the rest of its process: its containers ran unplaced over other worlds' cores,
    held to another machine's counts."""
    end = time.monotonic() + (ASK_S if wait_s is None else wait_s)
    while isinstance(said := ask(), Unanswered):
        if time.monotonic() >= end:
            raise NoAnswer(f"nothing can start on this machine until this is answered: {said.why}")
        time.sleep(ASK_AGAIN_S)
    return said.value if isinstance(said, Answered) else None
