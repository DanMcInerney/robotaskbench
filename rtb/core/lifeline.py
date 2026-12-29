"""A trial's `events.jsonl`: every move of its life, a line each, in order.

    {"at": 1764576000.123, "by": "trial", "state": "booting", "n": 1}
    {"at": 1764576031.456, "by": "world", "state": "running", "k": 2, "t": 41.3}

`at` is the wall clock's, `t` the world's own. The trial's owner and its world both write: a line is one `write` to a
file opened for appending, so their lines never mix, and a reader may follow while the trial runs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

NAME = "events.jsonl"  # in the trial's folder


def append(folder: Path | str, by: str, state: str, **more) -> None:
    """Add one move. A folder that can't be written is passed over, since that is never the trial's failure."""
    line = json.dumps({"at": round(time.time(), 3), "by": by, "state": state, **more}) + "\n"
    try:
        fd = os.open(Path(folder) / NAME, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except OSError:
        pass


def read(folder: Path | str) -> list[dict]:
    """The events in order. A half-written line is passed over."""
    found = []
    try:
        text = (Path(folder) / NAME).read_text(encoding="utf-8")
    except OSError:
        return found
    for line in text.split("\n"):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            found.append(event)
    return found
