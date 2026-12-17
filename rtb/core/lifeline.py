"""A trial's `events.jsonl`: every move of the trial's life, a line each, in the
order they were made.

    {"at": 1764576000.123, "by": "trial", "state": "booting", "n": 1}
    {"at": 1764576031.456, "by": "world", "state": "running", "k": 2, "t": 41.3}

`at` is the wall clock's time as the line was written; `by` says who wrote it, the trial's owner (rtb/trial/life.py)
or its world (rtb/core/bridge.py: the tasks it gives, at the world's own time `t`). A line is one `write` to a file
opened for appending, so two writers' lines never mix, and the file is only ever added to: a reader may follow it
while the trial runs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

NAME = "events.jsonl"  # in the trial's folder


def append(folder: Path | str, by: str, state: str, **more) -> None:
    """One move, added to the folder's events: who made it, the state it moved to, and what goes with it. A folder
    that can't be written says nothing: the record is evidence, and never the trial's failure."""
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
    """The folder's events, in order; a line half written, or none, is passed over."""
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
