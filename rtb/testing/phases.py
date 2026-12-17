"""A recording's phase, and the runs under way in it (rtb/testing/recording.py, `rtb dev baseline`).

Each run has a thread of its own, and everything else is the recording's one thread's: it starts the runs, hears how
each ended, moves the phase and says it ended. A signal only leaves its word (`Phases.stop`, what the recording gives
rtb/hosts/teardown.py's `owner`), which that thread hears like a run's end. So no exception of a signal's cuts that
thread short, and nothing here needs a lock. What may take long is worked out in a thread of its own (`Phases.aside`:
what the machine has room for, room.py), and its answer is heard the same way. The threads, the stop and the hearing
are rtb/core/runs.py's `Runs`, which every other command that starts several runs has too (its `Pool`).

The phases (`_NEXT`): `Running`, where runs start; `Draining`, where none starts and those under way go on to their
ends; `Stopping`, where those have been asked to end (rtb/core/stopping.py); and `Ended`. A run starts while Running
alone, and the phases end only with no run under way: each is refused otherwise. A recording goes from Running to
`Stopping` with no drain (`stop`): it writes no pair that isn't whole, so its runs under way are worth no wait.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from ..core.runs import LOOK_S, Runs  # noqa: F401 - LOOK_S: how long `play` waits before it looks again
from ..hosts.teardown import say
from ..moves import named, no_move, refused


@dataclass(frozen=True)
class Running:
    """Runs start, as there's room for them."""


@dataclass(frozen=True)
class Draining:
    """No run starts, a void one's next try neither, and those under way go on to their ends. `why` is what stopped
    it, which its caller hears once it ended: what a run or the recording's own thread raised."""

    why: BaseException


@dataclass(frozen=True)
class Stopping:
    """As `Draining`, with the runs under way asked to end (`stop`: a signal, or a run that failed its pair)."""

    why: BaseException


@dataclass(frozen=True)
class Ended:
    """No run is under way. `stopped` says why it didn't make every run; None where it did."""

    stopped: str | None


Phase = Running | Draining | Stopping | Ended
_NEXT: dict[type, frozenset[type]] = {Running: frozenset({Draining, Stopping, Ended}),
                                      Draining: frozenset({Stopping, Ended}),
                                      Stopping: frozenset({Ended}), Ended: frozenset()}


class Phases:
    """The module's text. `update` is told each phase as it moves (`phase=`, and `ended=` at the end)."""

    def __init__(self, update: Callable[..., None]):
        self._update = update
        self._all = Runs()  # the threads, the stop and what is heard of them (rtb/core/runs.py)
        self.phase: Phase = Running()
        self._update(phase=named(self.phase).lower())

    @property
    def under_way(self) -> int:
        """The runs under way."""
        return self._all.under_way

    @property
    def why(self) -> BaseException | None:
        """What stopped it, or None."""
        return getattr(self.phase, "why", None)

    def _to(self, new: Phase) -> None:
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move("Phases", self.phase, new)
        if isinstance(new, Ended) and self.under_way:
            raise RuntimeError(f"Phases: no move from {named(self.phase)} to {named(new)} with "
                               f"{self.under_way} runs under way")
        self.phase = new
        self._update(phase=named(new).lower(), **({"ended": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                   **({"stopped": new.stopped} if new.stopped else {})}
                                                  if isinstance(new, Ended) else {}))

    def start(self, run: Callable[[], object], then: Callable[[object, BaseException | None], None]) -> None:
        """`run` in a thread of its own, under the phases' stop. Once it ended, the recording's thread calls `then` with
        what it returned and None, or None and what it raised."""
        if not isinstance(self.phase, Running):
            raise refused("Phases", "start", self.phase)

        self._all.start(run, lambda got, error: self._ended(then, got, error))

    def aside(self, about: object, work: Callable[[], object]) -> object:
        """What `work` returns or raises, worked out in a thread of its own, one at a time; None until it has been
        heard. `about` is all it goes by. `play` asks again once it has been, and gets the answer once; one that is
        about anything else by then is let go, and asked anew. Phases that end don't wait for it."""
        return self._all.aside(about, work)

    def stop(self, why: BaseException) -> None:
        """`Stopping` for `why`, with no drain before it, from a signal's handler too (the module's text). Nothing more
        where it is stopping or has ended already."""
        self._all.tell(lambda: self._stopping(why))

    def drain(self, why: BaseException) -> None:
        """`Draining`, for `why`, which it says where runs are under way; nothing where runs have stopped starting
        already."""
        if isinstance(self.phase, Running):
            self._to(Draining(why))
            if self.under_way:
                say(f"It stops early ({type(why).__name__}: {why}): {self._goes_on()}")

    def play(self, more: Callable[[], bool], waits: Callable[[], bool] = lambda: False) -> None:
        """Run until no run is under way and none more starts. While Running, `more` starts one run that may start now,
        or takes one that never will off what waits, and says whether it did either. It is asked once all that came has
        been heard (so nothing starts after a Ctrl-C), again at once when it did, and otherwise after the next thing
        heard, or LOOK_S. `waits` says, while Running with no run under way, whether one is still to start, at its time.
        What `more` or a run's `then` raises drains them: nothing leaves this with a run under way."""
        while True:
            while self._hear(0.0):
                pass
            if isinstance(self.phase, Running):
                try:
                    if more():
                        continue
                except Exception as e:
                    self.drain(e)
            if not self.under_way and not (isinstance(self.phase, Running) and waits()):
                return
            self._hear(LOOK_S)

    def end(self, stopped: str | None) -> None:
        """`Ended`; refused while a run is under way."""
        self._to(Ended(stopped))

    def _hear(self, wait_s: float) -> bool:
        """One thing heard in up to `wait_s`: a run's end, a Ctrl-C, or what was asked aside. Whether there was one."""
        return self._all.hear(wait_s)

    def _ended(self, then: Callable[[object, BaseException | None], None], got: object,
               error: BaseException | None) -> None:
        try:
            then(got, error)
        except Exception as e:
            self.drain(e)

    def _stopping(self, why: BaseException, after: str = "") -> None:
        if isinstance(self.phase, (Running, Draining)):
            self._to(Stopping(why))
            say(f"{after}stopping the {self._runs()}, and removing what they made")
            self._all.stop()

    def _runs(self) -> str:
        return f"{self.under_way} run{'' if self.under_way == 1 else 's'} under way"

    def _goes_on(self) -> str:
        return f"nothing more starts, and the {self._runs()} go{'es' if self.under_way == 1 else ''} on to the end"
