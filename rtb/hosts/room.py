"""The machine's ways of refusing a run, before any solver has run: a `MachineUnready` is the machine's of the moment, a
void that is run again, and `TooSmall` would only happen again."""

from __future__ import annotations

import time
from collections.abc import Callable

from .machine import Absent, Answered, Unanswered

ASK_S = 30.0  # how long a question the machine must answer is put to it again, after its first answer's time
ASK_AGAIN_S = 1.0


class MachineUnready(RuntimeError):
    """The machine couldn't start the run, and may be able to later. `failure` names the void."""

    failure: str

    def __init__(self, why: str, failure: str | None = None):
        super().__init__(why)
        if failure is not None:
            self.failure = failure


class WorldKilled(MachineUnready):
    """The kernel killed a process of the world's container for memory before the world was ready."""

    failure = "memory_killed"


class WorldGone(MachineUnready):
    """The world's container was removed under its trial, by the keeper or by hand: no solver reaches Docker."""

    failure = "world_gone"


class BootFailed(MachineUnready):
    """A real-time robot didn't boot. No solver has seen it, and it's tried once more with new containers."""

    failure = "boot_failed"


class NoRoom(MachineUnready):
    """No room for a run in the time it could wait: on the machine, or on the GPU its cameras draw on."""

    failure = "no_room"


class NoAnswer(MachineUnready):
    """Something each start needs of the machine never answered: `nvidia-smi`, the machine's keeper or its renderer."""

    failure = "no_answer"


class TooSmall(RuntimeError):
    """This machine could never hold this, with nothing else on it."""


def sure(ask: Callable[[], Answered | Absent | Unanswered], wait_s: float | None = None):
    """What `ask` answers, its value, or None where that is `Absent`. `Unanswered` is asked again for `wait_s` (ASK_S),
    then `NoAnswer`: one slow answer under load never stands for a machine without the thing."""
    end = time.monotonic() + (ASK_S if wait_s is None else wait_s)
    while isinstance(said := ask(), Unanswered):
        if time.monotonic() >= end:
            raise NoAnswer(f"nothing can start on this machine until this is answered: {said.why}")
        time.sleep(ASK_AGAIN_S)
    return said.value if isinstance(said, Answered) else None
