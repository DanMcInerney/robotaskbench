"""An episode's teardown runs to its end, whatever signals come, so none of its containers, volumes or networks stay.
What SIGKILL leaves, the machine's keeper removes.

An owner of a trial is stopped by SIGINT, SIGTERM or Windows' Ctrl-Break. In its main thread each raises
KeyboardInterrupt (`owner`), so the teardown runs. A run's trials are in threads, which no KeyboardInterrupt reaches, so
a run takes them by a call of its own (`act`), but for SIGTERM, which ends the process at once (`TERM_ENDS`). While any
teardown runs (`shielded`), signals wait, and each is then raised again, once, in the order they came.
"""

from __future__ import annotations

import signal
import sys
import threading
from collections.abc import Callable
from pathlib import Path

SIGNALS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, name))
TERM_ENDS = tuple(number for number in SIGNALS if number != signal.SIGTERM)  # a run's: SIGTERM keeps its own meaning


def say(text: str) -> None:
    """A line on stderr. A caller that closed its end of the pipe is no reason to stop."""
    try:
        print(text, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _main() -> bool:
    return threading.current_thread() is threading.main_thread()


class _Guard:
    """The signals' state in the process. Only the main thread may install a handler, so a worker's teardown just counts
    itself."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.owners: list[owner] = []  # in place, the innermost last
        self.active = 0  # teardowns under way in the process
        self.waiting: list[int] = []  # signals that came while one was, in order
        self.before: dict[int, object] = {}  # the handlers ours replaced, while ours is installed

    def enter_owner(self, entered: owner) -> None:
        with self.lock:
            self.owners.append(entered)
            self._settle()

    def leave_owner(self) -> None:
        with self.lock:
            self.owners.pop()
            self._settle()

    def begin(self) -> None:
        with self.lock:
            self.active += 1
            self._settle()

    def end(self) -> list[int]:
        with self.lock:
            self.active -= 1
            if self.active:
                return []
            waited, self.waiting = list(dict.fromkeys(self.waiting)), []  # each once, in the order it first came
            self._settle()
            return waited

    def caught(self, signum: int) -> Callable[[], None] | None:
        """What to do on a signal: the innermost taker's `act`, wait (None), KeyboardInterrupt, or what it did
        before."""
        with self.lock:
            takes = next((own for own in reversed(self.owners) if signum in own.numbers), None)
            if takes is not None and takes.act is not None:
                return takes.act
            if self.active:
                self.waiting.append(signum)
                if self.waiting.count(signum) == 1:
                    say(f"{signal.Signals(signum).name}: the episode's teardown is under way and runs to its end first")
                return None
            if takes is not None:
                return _interrupt
            before = self.before.get(signum, signal.SIG_DFL)
            self._settle()
            return lambda: _as_before(signum, before)

    def _settle(self) -> None:
        """Our handlers while an owner or a teardown wants them, else the ones before. Only the main thread changes
        them."""
        if not _main():
            return
        wanted = bool(self.owners or self.active)
        if wanted and not self.before:
            for number in SIGNALS:
                self.before[number] = signal.signal(number, _handler)
        elif not wanted and self.before:
            for number, handler in self.before.items():
                signal.signal(number, handler)
            self.before = {}


_guard = _Guard()


def _interrupt() -> None:
    raise KeyboardInterrupt


def _as_before(signum: int, before) -> None:
    if callable(before):
        before(signum, None)
    elif before == signal.SIG_IGN:
        return
    elif signal.getsignal(signum) is not _handler:  # ours is gone (put back): the default acts
        signal.raise_signal(signum)
    elif signum == signal.SIGINT:
        raise KeyboardInterrupt
    else:  # ours is still wanted by no one here: the default acts for this one signal
        signal.signal(signum, signal.SIG_DFL)
        try:
            signal.raise_signal(signum)
        finally:
            signal.signal(signum, _handler)


def _handler(signum, frame) -> None:
    act = _guard.caught(signum)
    if act is not None:
        act()


def _raise_each(numbers: list[int]) -> None:
    """Each signal raised again, in order, though one before it raises KeyboardInterrupt."""
    if numbers:
        try:
            signal.raise_signal(numbers[0])
        finally:
            _raise_each(numbers[1:])


class owner:
    """An owner of episodes, in its main thread: each of `numbers` raises KeyboardInterrupt, or calls `act` at once.
    SIGINT is among them because Python leaves it ignored in a script's background job. In another thread it does
    nothing."""

    def __init__(self, numbers: tuple[int, ...] = SIGNALS, act: Callable[[], None] | None = None):
        self.numbers, self.act = numbers, act

    def __enter__(self):
        self.installed = _main()
        if self.installed:
            _guard.enter_owner(self)
        return self

    def __exit__(self, *exc):
        if self.installed:
            _guard.leave_owner()


class shielded:
    """One teardown, entered before its first step."""

    def __enter__(self):
        _guard.begin()
        return self

    def __exit__(self, *exc):
        _raise_each(_guard.end())


def run_step(step, log: Path) -> None:
    """One step of a teardown: a failure is said, on stderr and in `log`, and the next step runs."""
    try:
        step()
    except Exception as failed:  # noqa: BLE001 (each step runs whatever the one before it did)
        report = f"a step of the teardown failed: {failed!r}\n"
        say(report.strip())
        try:
            with open(log, "a", encoding="utf-8") as f:
                f.write(report)
        except OSError:
            pass
