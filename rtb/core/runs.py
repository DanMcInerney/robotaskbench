"""Several runs at once, under one stop: how every command that starts more than one run has them.

Each run has a thread of its own, started under the one `Stop` (stopping.py), so once that is asked whatever waits in
the run leaves its wait (for room at the machine's keeper's door, for a boot's turn) and whatever it runs is ended (a stack's
world, a process). Everything else is one thread's, the one that plays them: it starts the runs, hears how each ended
and hears a signal's word the same way, which the signal's handler only leaves (`tell`). So no exception of a signal's
cuts that thread short, and nothing here needs a lock. What may take long is worked out in a thread of its own
(`aside`: what the machine has room for), and its answer is heard like a run's end.

- `Runs` is that alone: the threads, the stop, and what was heard. A recording's phases are built on it
  (rtb/testing/phases.py), which stop with no drain.
- `Pool` is a `Runs` with the one rule every other command has: a signal (Ctrl-C, SIGTERM, Windows' Ctrl-Break) or
  the first failure stops every run under way, at once, and says so; nothing more starts; and once none is under way
  it is raised, a signal as KeyboardInterrupt. Its caller says which run starts next (`play`'s `more`) and hears each
  that returned. `rtb dev play` and `rtb dev gates` of a robot on the real-time host (rtb/hosts/realtime/lane.py's `counted`
  and `matches`), `rtb dev chance` and `rtb dev staleness` (rtb/testing) are
  each one. Until 30 November 2026 each had a thread pool of its own, under no stop: an interrupt, or one run's
  failure, waited for every stack to end by itself, up to an hour waiting for room and then its episode, and said
  nothing.
- `all_of` is a pool of runs that all start at once: what each returned, in their order.

A pool made in a run that is itself under a stop (a pool inside a pool's run) is stopped with it.

It imports the signals' owner alone of RTB beside stopping.py (rtb/hosts/teardown.py, the standard library only).
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..hosts.teardown import owner, say
from . import stopping

# How long a pool's thread waits for something to hear before it looks again at what may start: room on the machine
# that another process let go of is heard by no one. It is also how late Windows, where no signal cuts a wait short,
# hears one: nothing that asks the machine runs in that thread (`Runs.aside`)
LOOK_S = 2.0


@dataclass(frozen=True)
class _Asked:
    """What is worked out aside, and not heard yet, is about `about`."""

    about: object


@dataclass(frozen=True)
class _Answered:
    """It was heard: `got`, or what it raised (`error`)."""

    about: object
    got: object
    error: BaseException | None


class Runs:
    """Runs under way, each in a thread of its own under one stop, and what one thread hears of them (the module's
    text). All but `tell` is that thread's to call."""

    def __init__(self) -> None:
        # what came, each for the hearing thread to call; its `put` may be called in a signal's handler
        self._heard: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._aside: _Asked | _Answered | None = None
        self._stop = stopping.Stop()
        self.under_way = 0

    @property
    def stopped(self) -> bool:
        """Whether the runs have been asked to end."""
        return self._stop.asked

    def start(self, run: Callable[[], object], then: Callable[[object, BaseException | None], None]) -> None:
        """`run` in a thread of its own, under the stop. Once it ended, the hearing thread calls `then` with what it
        returned and None, or None and what it raised."""

        def work() -> None:
            got = error = None
            try:
                with stopping.under(self._stop):
                    got = run()
            except BaseException as e:  # heard by the hearing thread, whatever it is
                error = e
            self._heard.put(lambda: self._ended(thread, then, got, error))

        thread = threading.Thread(target=work, name="rtb-run")
        thread.start()
        self.under_way += 1

    def tell(self, word: Callable[[], None]) -> None:
        """Leave `word` for the hearing thread to call, from any thread or a signal's handler."""
        self._heard.put(word)

    def aside(self, about: object, work: Callable[[], object]) -> object:
        """What `work` returns or raises, worked out in a thread of its own, one at a time; None until it has been
        heard. `about` is all it goes by. Its caller asks again once it has been, and gets the answer once; one that
        is about anything else by then is let go, and asked anew. Nothing waits for it at the runs' end."""
        was = self._aside
        if isinstance(was, _Asked):
            return None
        self._aside = None
        if was is not None and was.about == about:
            if was.error is not None:
                raise was.error
            return was.got

        def ask() -> None:
            got = error = None
            try:
                got = work()
            except BaseException as e:  # raised to the hearing thread, whatever it is
                error = e
            self._heard.put(lambda: self._answered(_Answered(about, got, error)))

        threading.Thread(target=ask, name="rtb-aside", daemon=True).start()
        self._aside = _Asked(about)
        return None

    def hear(self, wait_s: float) -> bool:
        """One thing heard in up to `wait_s`: a run's end, a word left (`tell`), or what was asked aside. Whether
        there was one."""
        try:
            heard = self._heard.get(timeout=wait_s) if wait_s else self._heard.get_nowait()
        except queue.Empty:
            return False
        heard()
        return True

    def stop(self) -> None:
        """Ask every run under way to end, and any started from now on at its first wait. Asked again, it does
        nothing more."""
        self._stop.ask()

    def _ended(self, thread: threading.Thread, then: Callable[[object, BaseException | None], None], got: object,
               error: BaseException | None) -> None:
        thread.join()  # it has said its last: no run's thread outlives the hearing of its end (a caller may fork next)
        self.under_way -= 1
        then(got, error)

    def _answered(self, answer: _Answered) -> None:
        self._aside = answer


class Pool:
    """Runs that a signal or the first failure stops, all of them (the module's text). `why` is what stopped it, or
    None."""

    def __init__(self) -> None:
        self._runs = Runs()
        self.why: BaseException | None = None

    @property
    def under_way(self) -> int:
        return self._runs.under_way

    def start(self, run: Callable[[], Any], then: Callable[[Any], None] = lambda got: None) -> None:
        """`run` in a thread of its own, under the pool's stop. `then` hears what it returned, in the pool's thread.
        One that raises stops the pool, as does a `then` that raises; in a pool that is stopped already, what a run
        raises is the stop's doing and says nothing. Refused once the pool is stopped."""
        if self.why is not None:
            raise RuntimeError(f"Pool.start: refused once it is stopped ({type(self.why).__name__})")

        def ended(got: object, error: BaseException | None) -> None:
            if error is None:
                try:
                    then(got)
                except BaseException as e:  # its caller's own: nothing may run on past it
                    error = e
            if error is not None:
                self.stop(error)

        self._runs.start(run, ended)

    def aside(self, about: object, work: Callable[[], object]) -> object:
        """`Runs.aside`: what takes long to work out, away from the pool's thread."""
        return self._runs.aside(about, work)

    def stop(self, why: BaseException) -> None:
        """Stop the pool for `why`: every run under way is asked to end, and none starts. The first reason is kept,
        and one after it does nothing. The pool's thread calls it; `interrupt` is for any other."""
        if self.why is not None:
            return
        self.why = why
        if n := self._runs.under_way:
            after = ("interrupted" if isinstance(why, KeyboardInterrupt) else "stopped" if
                     isinstance(why, stopping.Stopped) else f"{type(why).__name__}: {' '.join(str(why).split())[-300:]}")
            say(f"{after}: stopping the {n} run{'' if n == 1 else 's'} under way, and removing what "
                f"{'it' if n == 1 else 'they'} made")
        self._runs.stop()

    def interrupt(self) -> None:
        """An operator's stop, from a signal's handler or any thread: heard by the pool's thread like a run's end, and
        raised by `play` as KeyboardInterrupt once no run is under way."""
        self._runs.tell(lambda: self.stop(KeyboardInterrupt()))

    def _stopped_with(self) -> None:
        """The stop of the run this pool's thread is in was asked (`play`): the pool's is `Stopped`, as that run's."""
        self._runs.tell(lambda: self.stop(stopping.Stopped()))

    def play(self, more: Callable[[], bool] = lambda: False, waits: Callable[[], bool] = lambda: False) -> None:
        """Run until no run is under way and none more starts. `more` starts one run that may start now and says
        whether it did. It is asked once all that came has been heard, again at once when it did, and otherwise after
        the next thing heard, or LOOK_S. `waits` says, with no run under way, whether one is still to start. For
        this long the process's signals are the pool's (rtb/hosts/teardown.py's `owner`, in the main thread), and so
        is a stop of the run this thread is in. What stopped the pool (the module's text), or what `more` raised, is
        raised once no run is under way: nothing leaves this with one."""
        with owner(act=self.interrupt), stopping.current().ending(self._stopped_with):
            while True:
                while self._runs.hear(0.0):
                    pass
                if self.why is None:
                    try:
                        if more():
                            continue
                    except BaseException as e:  # its caller's own: the runs under way end first
                        self.stop(e)
                if not self._runs.under_way and not (self.why is None and waits()):
                    break
                self._runs.hear(LOOK_S)
        if self.why is not None:
            raise self.why


def all_of(works: Sequence[Callable[[], Any]], heard: Callable[[int, Any], None] = lambda i, got: None) -> list:
    """Every one of `works` run at once, each in a thread of its own, in one `Pool`: what each returned, in their
    order. `heard(i, got)` is called in this thread as each ends, with its place among them. A signal or the first
    that raises stops the others, and is raised once they have ended (the module's text)."""
    pool, got, waiting = Pool(), [None] * len(works), list(enumerate(works))

    def keep(i: int) -> Callable[[Any], None]:
        def then(returned: Any) -> None:
            got[i] = returned
            heard(i, returned)

        return then

    def more() -> bool:
        if not waiting:
            return False
        i, work = waiting.pop(0)
        pool.start(work, keep(i))
        return True

    pool.play(more)
    return got
