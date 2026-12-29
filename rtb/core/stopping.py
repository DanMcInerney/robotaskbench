"""An operator's stop of the runs under way: a signal reaches only the main thread, and trials run in others.

A run is under a `Stop` through a context variable (`under`), so a thread that plays part of it must be started in a
copy of its context. Whatever waits uses `sleep`, and whatever runs a program registers how to end it (`Stop.ending`).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class Stopped(RuntimeError):
    """The operator stopped the run: it is neither scored nor run again."""

    def __init__(self) -> None:
        super().__init__("the operator stopped the run")


class Stop:
    def __init__(self) -> None:
        self._asked = threading.Event()
        self._lock = threading.Lock()
        self._ends: dict[int, Callable[[], None]] = {}  # each program's
        self._next = 0

    @property
    def asked(self) -> bool:
        return self._asked.is_set()

    def ask(self) -> None:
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
        """Within the block, a stop calls `end`, once and from another thread."""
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


_NEVER = Stop()  # for a run under none
_UNDER: ContextVar[Stop] = ContextVar("rtb_stop", default=_NEVER)


def current() -> Stop:
    return _UNDER.get()


@contextmanager
def under(stop: Stop) -> Iterator[None]:
    token = _UNDER.set(stop)
    try:
        yield
    finally:
        _UNDER.reset(token)


def sleep(seconds: float) -> None:
    """`time.sleep`, which an operator's stop ends at once with `Stopped`."""
    stop = current()
    if stop is _NEVER:
        time.sleep(seconds)
    else:
        stop._asked.wait(seconds)
        stop.check()
