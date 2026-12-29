"""A trial's watch over what its containers write, and the one place its voids and scored failures are kept."""

from __future__ import annotations

import threading
import time

from ..hosts.docker_cli import WATCH_WAIT_S

# For a look at the disk begun after the world's result: the one under way may run past its WATCH_WAIT_S, then the next
LAST_LOOK_S = 6 * WATCH_WAIT_S
DISK_LOOK_S = 2.0  # the least time between looks at the disk
DISK_LOOK_SHARE = 0.1  # the most of the time that looks may take: after a long one (many files) the next waits longer
LOOK_S = 0.05


class Watch:
    """The trial's watch and its verdict: `void`, the first found, the solver's failures (`scored`), and the slowest
    look.

    Its thread looks (`look`) again and again, never more than WATCH_WAIT_S apart: a solver's many files make a look
    slow, and must not buy it writes unseen. A look that raises fails the watch. Once it is `closed` (judged, ended or
    failed), a look still under way changes nothing."""

    def __init__(self, look, slowest: float | None = None):
        self._look = look
        self._lock = threading.Lock()  # a look may find a void as the trial is judged
        self.void: dict | None = None
        self.scored: list[dict] = []
        self.capped: set[str] = set()  # the containers stopped past their caps
        self.slowest = slowest
        self.closed = False
        self.want_exact = False  # the closing look counts sizes exactly
        self._error: BaseException | None = None
        self._looked_from = float("-inf")  # when the newest finished look began
        self._soon = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def end(self) -> None:
        with self._lock:
            self.closed = True
        self._soon.set()

    def stop(self) -> None:
        """End it and wait for its thread, or raise: a thread still looking would judge containers that are gone."""
        self.end()
        if self._thread.is_alive():
            self._thread.join(LAST_LOOK_S)
            if self._thread.is_alive():
                raise RuntimeError(f"a failed boot's watch over its containers hadn't ended after {LAST_LOOK_S:g} s")

    def _run(self) -> None:
        try:
            while not self.closed and self.void is None:
                began = time.monotonic()
                self._look(self)
                took = time.monotonic() - began
                self.slowest = round(max(self.slowest or 0.0, took), 3)
                self._looked_from = began
                self._soon.wait(min(WATCH_WAIT_S, max(DISK_LOOK_S, took / DISK_LOOK_SHARE)))
                self._soon.clear()
        except BaseException as e:  # noqa: BLE001 (`judge` raises it, in the caller's thread)
            with self._lock:
                if not self.closed and self.void is None:
                    self._error, self.closed = e, True

    def judge(self) -> tuple[dict | None, list[dict], float | None]:
        """The verdict: `void`, `scored` and `slowest`, once a look begun after this call has covered every write of the
        trial, unless it is void already."""
        asked = time.monotonic()
        self.want_exact = True
        self._soon.set()
        while self.void is None and self._looked_from < asked:
            if self._error is not None:
                raise RuntimeError(f"the trial's watch failed: {self._error!r}") from self._error
            if time.monotonic() - asked > LAST_LOOK_S:
                raise RuntimeError(f"the trial's watch made no look at the disk in {LAST_LOOK_S:g} s after the world's "
                                   "result")
            time.sleep(LOOK_S)
        self.end()
        return self.void, list(self.scored), self.slowest

    def void_by(self, void: dict) -> None:
        """The trial is void, if nothing voided it before."""
        with self._lock:
            if self.void is None and not self.closed:
                self.void = void

    def capped_by(self, name: str, failure: dict, *, voids: bool) -> None:
        """A container was stopped past its cap: a void if it `voids`, else the solver's failure."""
        if voids:
            self.void_by(failure)
        with self._lock:
            if not self.closed:
                self.capped.add(name)
                if not voids:
                    self.scored.append(failure)
