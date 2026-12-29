"""Several runs at once, each on its own thread, under one stop. A signal or the first run that fails ends them all,
even one that waits for room or a boot. The reason is raised once all have ended.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any

from ..hosts.teardown import owner, say
from . import stopping

LOOK_S = 0.5  # how late a signal is heard: its handler only leaves word of it, and takes no lock


def all_of(works: Sequence[Callable[[], Any]], heard: Callable[[int, Any], None] = lambda i, got: None,
           at_once: int | None = None) -> list:
    """What each of `works` returned, in order, with all of them or `at_once` running at once. `heard(i, got)` is called
    in this thread as each ends."""
    if not works:
        return []
    stop, why, got = stopping.Stop(), [], [None] * len(works)

    def run(work: Callable[[], Any]) -> Any:
        with stopping.under(stop):
            stop.check()
            return work()

    with (owner(act=lambda: why.append(KeyboardInterrupt())),
          stopping.current().ending(lambda: why.append(stopping.Stopped())),
          ThreadPoolExecutor(at_once or len(works), "rtb-run") as pool):
        waiting = {pool.submit(run, work): i for i, work in enumerate(works)}
        while waiting:
            for future in wait(waiting, LOOK_S, FIRST_COMPLETED).done:
                i = waiting.pop(future)
                try:
                    got[i] = future.result()
                    heard(i, got[i])
                except BaseException as e:  # noqa: BLE001  whatever it is, the others end before it is raised
                    why.append(e)
            if why and not stop.asked:
                said = ("interrupted" if isinstance(why[0], KeyboardInterrupt)
                        else f"{type(why[0]).__name__}: {' '.join(str(why[0]).split())[-300:]}")
                say(f"{said}: stopping {sum(f.running() for f in waiting)} runs under way, and removing what they made")
                stop.ask()
    if why:
        raise why[0]
    return got
