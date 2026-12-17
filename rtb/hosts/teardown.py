"""An episode's teardown runs to its end, whatever signals come.

Every owner of a trial (`rtb up`'s test bed, a run's trials, `rtb dev play`'s episode, a match) is stopped by a
signal: SIGINT (Ctrl-C), SIGTERM, Windows' Ctrl-Break. Each, in the owner's main thread, raises KeyboardInterrupt
(`owner`), so the episode's teardown (`Seal.__exit__`) runs however it is stopped. A run's trials run in threads of
their own, which no KeyboardInterrupt reaches, so a run takes SIGINT and Ctrl-Break by a call of its own in its place
(`act`: rtb/bench/run.py's `interrupt`, and a joined machine's `leave`, rtb/bench/machine.py). Both leave SIGTERM what
it was before (`TERM_ENDS`): the process ends at once, the trials it was running left to the keeper. A recording of baselines (rtb/testing/recording.py) takes every one by
its call once its runs start, and ends them. A signal that came while a teardown ran raised there too, and cut it short
at whichever step it was in: the steps after it never ran, and the episode's containers, volumes or networks stayed,
running some of them (found on the development machines, 23 November 2026: a test bed's cutter and proxy running, on their network,
days later, after one SIGINT in its teardown).

So a teardown is `shielded`: from its first step to its last, a signal to the process waits (but for one a run takes
by its call, which cuts nothing short, so it is made at once); once no teardown runs, the
signals that waited are raised again, each once, in the order they came (KeyboardInterrupt under `owner`; Python's own
handling otherwise: SIGTERM's default ends the process). A teardown in a run's worker thread is shielded by the handler
in the main thread, which holds the signal while any teardown in the process runs, and stays installed until none does,
though the main thread has left its `owner` (a SIGTERM then waited for the worker's teardown, and did not end it at exit
143). A teardown in the main thread with no `owner` installs the same handler for its own length. A signal to the whole
process group (a terminal's Ctrl-C) reaches the teardown's Docker commands too, which are run in a session of their own
for that (docker_cli.py's `docker`). SIGKILL can't be held: what it leaves, the machine's keeper removes (rtb/keeper/cleaning.py).

The handler's state is one `_Guard`, changed by its own methods alone, under its lock: the owners in place, the teardowns
under way, the signals waiting, and the handlers ours replaced while ours is installed.

A teardown says, as it begins, that it is removing the episode's things and how long it may take at the most, on stderr,
so a caller knows not to kill it; a caller whose pipe has closed is no reason to stop (`say`).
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
    """A line on stderr; nothing if the caller's end of the pipe is gone."""
    try:
        print(text, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _main() -> bool:
    return threading.current_thread() is threading.main_thread()


class _Guard:
    """The signals' state in the process (the module's text). Python runs a handler in the main thread, and only the main
    thread may install one: a worker thread's teardown counts itself here and leaves the handlers as they are."""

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

    def begin(self) -> bool:
        """A teardown begins; whether it is the outermost."""
        with self.lock:
            self.active += 1
            self._settle()
            return self.active == 1

    def end(self) -> list[int]:
        """A teardown ends; the signals that waited for it, once none is under way."""
        with self.lock:
            self.active -= 1
            if self.active:
                return []
            waited, self.waiting = list(dict.fromkeys(self.waiting)), []  # each once, in the order it first came
            self._settle()
            return waited

    def caught(self, signum: int) -> Callable[[], None] | None:
        """What a signal does now: what the innermost owner that takes it says (`act`), wait (None), raise
        KeyboardInterrupt, or what it did before ours."""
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
        """Ours installed while an owner or a teardown wants it; the handlers before it put back once none does (from the
        main thread only: a worker's teardown leaves it to the main thread's next look, or to the next signal's)."""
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
    """A signal no owner takes, handled as the handler ours replaced would have."""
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
    """Each signal raised again once, in order, though one before it raises KeyboardInterrupt."""
    if numbers:
        try:
            signal.raise_signal(numbers[0])
        finally:
            _raise_each(numbers[1:])


class owner:
    """An owner of episodes, in its main thread: SIGINT, SIGTERM and Ctrl-Break (or `numbers` of them) each raise
    KeyboardInterrupt, unless a teardown is under way, which they wait for (the module's text); or each calls `act`, at
    once, where it's given: a run's, which runs in the signal's handler and only leaves word. SIGINT is taken here, not
    left to Python, which leaves it ignored in a process started with it ignored (a script's background job): an interrupt
    sent to such a test bed did nothing, and the episode ran to its limit. In another thread (a run's trial), nothing:
    the run's own is in place."""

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
    """One teardown, from its first step to its last: signals wait for it (the module's text). Entered before anything
    else the teardown does; `what` and `bound_s` (how long it may take at the most) are then asked of the callables given
    and said, unless a teardown is under way already (a stack's stop inside its seal's teardown is said by the seal's) or
    `what` is None (nothing to remove)."""

    def __init__(self, what: Callable[[], str | None], bound_s: Callable[[], float]):
        self.what, self.bound_s = what, bound_s

    def __enter__(self):
        if _guard.begin():
            try:
                if (what := self.what()) is not None:
                    say(f"removing {what}: this may take up to {self.bound_s():.0f} s; a signal waits for it")
            except Exception as failed:  # noqa: BLE001 (the line is for the caller; the teardown runs without it)
                say(f"removing the episode's things (their bound not known: {failed!r}); a signal waits for it")
        return self

    def __exit__(self, *exc):
        _raise_each(_guard.end())


def run_step(step, log: Path) -> None:
    """One step of a teardown: one that fails is said, on stderr and in `log`, and the next runs."""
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
