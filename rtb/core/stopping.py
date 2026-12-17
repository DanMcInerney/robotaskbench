"""An operator's stop of the runs under way: what a run's second Ctrl-C asks (rtb/bench/run.py). A signal's
KeyboardInterrupt reaches the main thread alone, and a run's trials run in threads of their own, so nothing could
end one before its limit.

A `Stop` is asked once and never taken back. A run is under one (`under`, a context variable, so a thread that plays a
part of the run is started in a copy of its context), and then:
- what waits, waits in `sleep`, which raises `Stopped` once the stop is asked (a trial's wait for room, a busy GPU, the
  world's result);
- what runs a program registers how it is ended (`Stop.ending`), which the stop calls at once (the agent's harness).
A run under none, such as a test's, is never stopped, and its `sleep` is `time.sleep`.

The standard library only, and nothing of RTB.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class Stopped(RuntimeError):
    """The operator stopped the run: neither its solver's failure nor the machine's, so it is not scored and not run
    again."""

    def __init__(self) -> None:
        super().__init__("the operator stopped the run")


class Stop:
    def __init__(self) -> None:
        self._asked = threading.Event()
        self._lock = threading.Lock()
        self._ends: dict[int, Callable[[], None]] = {}  # how each program running under it is ended
        self._next = 0

    @property
    def asked(self) -> bool:
        return self._asked.is_set()

    def ask(self) -> None:
        """End every run under it. Asked again, it does nothing more."""
        with self._lock:
            self._asked.set()
            ends, self._ends = list(self._ends.values()), {}
        first_error: Exception | None = None
        for end in ends:
            try:
                end()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def check(self) -> None:
        if self.asked:
            raise Stopped

    @contextmanager
    def ending(self, end: Callable[[], None]) -> Iterator[None]:
        """For the block, a stop calls `end`, once and from another thread. Asked already, it raises `Stopped`."""
        with self._lock:
            self.check()
            self._next += 1
            mine = self._next
            self._ends[mine] = end
        try:
            yield
        finally:
            with self._lock:
                self._ends.pop(mine, None)


_NEVER = Stop()  # a run under none: never asked
_UNDER: ContextVar[Stop] = ContextVar("rtb_stop", default=_NEVER)


def current() -> Stop:
    return _UNDER.get()


@contextmanager
def under(stop: Stop) -> Iterator[None]:
    """The block's run is ended by `stop`."""
    token = _UNDER.set(stop)
    try:
        yield
    finally:
        _UNDER.reset(token)


def sleep(seconds: float) -> None:
    """`time.sleep` for a wait that an operator's stop ends: `Stopped`, at once. Under no stop it is `time.sleep`."""
    stop = current()
    if stop is _NEVER:
        time.sleep(seconds)
    else:
        stop._asked.wait(seconds)
        stop.check()
