"""Small files that a running world writes on another thread, in the order they were asked for.

The world's step thread may not wait for the disk: a write can take a tenth of a second or more while the file system
commits what other trials wrote, and a world that late voids its trial.
"""

from __future__ import annotations

import threading
from typing import Callable

_last: threading.Thread | None = None  # each waits for the one before it


def later(write: Callable, *args, **kwargs) -> None:
    global _last
    before = _last

    def run() -> None:
        if before is not None:
            before.join()
        write(*args, **kwargs)

    _last = threading.Thread(target=run, name="rtb-aside")
    _last.start()


def finish() -> None:
    """Wait for every write asked for."""
    if _last is not None:
        _last.join()
