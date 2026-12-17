"""A trial's watch over its containers' own writes, and the verdict it and the cut's judge reach (rtb/trial/trial.py)."""

from __future__ import annotations

import json
import threading
import time
from enum import Enum
from pathlib import Path

from ..hosts.docker_cli import WATCH_WAIT_S
from ..moves import no_move

# after the world's result, for a look at the disk begun after it: the look under way past its WATCH_WAIT_S and counting its
# world's and its box's and robot's alone (rtb/keeper/disk.py), then the next; and for a failed boot's watch to end, its last look
LAST_LOOK_S = 6 * WATCH_WAIT_S
DISK_LOOK_S = 2.0  # the least time from one of the watch's looks at the disk to the next
# a look's share of the watch's time at the most: a look that took long (many files to walk) waits the longer for the next
DISK_LOOK_SHARE = 0.1
LOOK_S = 0.05  # how often `last_look` asks whether its look is done


class WatchPhase(Enum):
    """The watch's phase (`Watch`'s text)."""

    READY = "ready"
    WATCHING = "watching"
    VOID = "void"
    FAILED = "failed"
    JUDGED = "judged"
    ENDED = "ended"


_WATCH_NEXT: dict[WatchPhase, frozenset[WatchPhase]] = {
    WatchPhase.READY: frozenset({WatchPhase.WATCHING, WatchPhase.ENDED}),
    WatchPhase.WATCHING: frozenset({WatchPhase.VOID, WatchPhase.FAILED, WatchPhase.JUDGED, WatchPhase.ENDED}),
    WatchPhase.VOID: frozenset({WatchPhase.JUDGED, WatchPhase.ENDED}),
    WatchPhase.FAILED: frozenset({WatchPhase.JUDGED, WatchPhase.ENDED}),
    WatchPhase.JUDGED: frozenset({WatchPhase.ENDED}),
    WatchPhase.ENDED: frozenset(),
}
_FROZEN = frozenset({WatchPhase.JUDGED, WatchPhase.ENDED, WatchPhase.FAILED})  # phases whose verdict nothing changes


class Watch:
    """The trial's watch over its containers' own writes, and the verdict it and the cut's judge reach (the module's text):
    one owner for both, and one lock over what its thread and the caller's share, the phase among it.

    Its phase (`WatchPhase`), moved under the lock by whichever thread makes the move: `READY` as made; `WATCHING` once
    started, its thread looking (`look`, the seal's look at the disk, given the watch), then again after DISK_LOOK_S, or
    longer when the look took more than DISK_LOOK_SHARE of that, but never more than WATCH_WAIT_S, since a solver's files
    make a look slow and it mustn't buy writes unseen by that, or at once when `last_look` asks. Its thread looks while it
    is `WATCHING`, and ends at the episode's void (`VOID`, moved by `void_by`, from the thread's look or the cut's judge),
    at a look that raised (`FAILED`, whose error `last_look` raises; one that raises in any other phase is no part of a
    verdict), or at the next look's end after any other move. `JUDGED` once the seal has judged the episode (`judge`), and
    `ENDED` once `end` (the episode left) or `stop` (a failed boot's watch, waited for) is called, from any phase.

    The verdict: `void`, the first of the seal's voids, kept in `void.json`; the solver's failures it found (`scored`), each
    container's once (`capped`); and its slowest look (`slowest`, the result's `disk_look_s`). Once `JUDGED` or `ENDED` it
    is frozen: a look under way then that finds a void or a container past its cap changes nothing, so the result the seal
    returned and `void.json` say the same. A failed boot's watch is stopped and a new one made for the next boot, which
    carries on only its slowest look: the rest watched containers no solver ever reached."""

    def __init__(self, look, out_dir: Path, slowest: float | None = None):
        self._look, self._out_dir = look, out_dir
        self._lock = threading.Lock()
        self._phase = WatchPhase.READY
        self._void: dict | None = None
        self._scored: list[dict] = []
        self._capped: set[str] = set()
        self._slowest = slowest
        self._looked_from = float("-inf")  # when the newest look it has finished began (time.monotonic)
        self._error: BaseException | None = None  # FAILED's: the look's
        self._want_exact = False  # set by `last_look` so the closing look runs an exact SizeRw check
        self._soon = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _to(self, phase: WatchPhase) -> None:
        """The one move of its phase, by `_WATCH_NEXT`, under the lock."""
        if phase not in _WATCH_NEXT[self._phase]:
            raise no_move(f"the trial's watch over {self._out_dir}", self._phase, phase)
        self._phase = phase

    def start(self) -> None:
        with self._lock:
            self._to(WatchPhase.WATCHING)
        self._thread.start()

    def end(self) -> None:
        """End it, at its next look's end or at once while it waits for one."""
        with self._lock:
            if self._phase is not WatchPhase.ENDED:
                self._to(WatchPhase.ENDED)
        self._soon.set()

    def stop(self) -> None:
        """End it and wait for its thread, LAST_LOOK_S at the most. One that won't end raises: it would go on judging
        containers the next boot doesn't have, into a verdict the next boot's watch doesn't hold."""
        self.end()
        if self._thread.is_alive():
            self._thread.join(LAST_LOOK_S)
            if self._thread.is_alive():
                raise RuntimeError(f"a failed boot's watch over its containers hadn't ended after {LAST_LOOK_S:g} s")

    def _watching(self) -> bool:
        with self._lock:
            return self._phase is WatchPhase.WATCHING

    def _run(self) -> None:
        """Its thread: look, and look again, while it is `WATCHING`, each look begun DISK_LOOK_S after the one before
        or longer (the class's text), or at once when `last_look` asks."""
        try:
            while self._watching():
                began = time.monotonic()
                self._look(self)
                took = time.monotonic() - began
                with self._lock:
                    self._slowest = round(max(self._slowest or 0.0, took), 3)
                    self._looked_from = began
                self._soon.wait(min(WATCH_WAIT_S, max(DISK_LOOK_S, took / DISK_LOOK_SHARE)))
                self._soon.clear()
        except BaseException as e:  # noqa: BLE001 (kept for `last_look`, in the caller's thread)
            with self._lock:
                if self._phase is WatchPhase.WATCHING:
                    self._error = e
                    self._to(WatchPhase.FAILED)

    def judge(self) -> tuple[dict | None, list[dict], float | None]:
        """The verdict, from a look begun after this call (`last_look`), frozen from then on (the class's text): `void`,
        `scored` and `slowest`."""
        self.last_look()
        with self._lock:
            self._to(WatchPhase.JUDGED)
            verdict = self._void, list(self._scored), self._slowest
        self._soon.set()  # its thread ends at once, as it would at `end`
        return verdict

    def last_look(self) -> None:
        """Until it has finished a look begun after this call, so the verdict covers every write the episode made, or the
        episode is void: LAST_LOOK_S at the most. A watch that failed, or made no such look in that time, raises."""
        asked = time.monotonic()
        with self._lock:
            self._want_exact = True
        self._soon.set()
        while True:
            with self._lock:
                if self._void is not None or self._looked_from >= asked:
                    return
                error = self._error if self._phase is WatchPhase.FAILED else None
            if error is not None:
                raise RuntimeError(f"the trial's watch failed: {error!r}") from error
            if time.monotonic() - asked > LAST_LOOK_S:
                raise RuntimeError(f"the trial's watch made no look at the disk in {LAST_LOOK_S:g} s after the world's "
                                   "result")
            time.sleep(LOOK_S)

    @property
    def void(self) -> dict | None:
        with self._lock:
            return self._void

    @property
    def scored(self) -> list[dict]:
        with self._lock:
            return list(self._scored)

    @property
    def capped(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._capped)

    @property
    def want_exact(self) -> bool:
        with self._lock:
            return self._want_exact

    @property
    def slowest(self) -> float | None:
        with self._lock:
            return self._slowest

    def void_by(self, void: dict) -> None:
        """The episode is void by the first of the seal's verdicts (the module's text), kept in `void.json` too, unless the
        verdict is frozen; the thread then ends (`VOID`)."""
        with self._lock:
            if self._void is None and self._phase not in _FROZEN:
                self._void = void
                (self._out_dir / "void.json").write_text(json.dumps(void), encoding="utf-8")
                if self._phase is WatchPhase.WATCHING:
                    self._to(WatchPhase.VOID)

    def capped_by(self, name: str, failure: dict, *, voids: bool) -> None:
        """A container stopped past its cap: the run's void when it `voids`, else the solver's failure, scored, unless the
        verdict is frozen."""
        with self._lock:
            if self._phase in _FROZEN:
                return
            self._capped.add(name)
            if not voids:
                self._scored.append(failure)
        if voids:
            self.void_by(failure)


