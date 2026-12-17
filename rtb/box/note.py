"""What a solver did that names RTB: listed in its trial's record, and nothing more.

A solver has the internet and is told not to look RoboTaskBench up (rtb/box/task.py's `SOFT_BLOCK`). Nothing stops it,
and nothing here judges it: a line it printed (a coding agent's transcript carries its tool calls, so those too) or a
host it asked its proxy for that names RTB is noted, each as it was, for whoever reads the trial. It changes no score.
Whether it should is for the day a benchmark needs it. The soft block's own sentence is no such line where the
solver's transcript only repeats it (a coding agent's stream may carry its task): it is taken out before looking.

What this cannot see: inside HTTPS the proxy logs a host's name and not what was fetched, and a solver need not print
what it does.
"""

from __future__ import annotations

from ..core.world import REPO
from .task import SOFT_BLOCK

# What names RTB: the project's name, and this checkout's own path (a clone's folder may be named anything)
MARKERS = tuple(dict.fromkeys(("robotaskbench", str(REPO).lower(), str(REPO).lower().replace("\\", "/"))))
MOST = 50  # of each kind, the first so many are listed
LINE_CHARS = 300  # of a line, what is listed


def naming(text: str) -> list[str]:
    """The lines of `text` that name RTB, each cut to LINE_CHARS, the first MOST of them."""
    found = []
    for line in text.split("\n"):
        lowered = line.lower()
        if any(marker in lowered for marker in MARKERS):
            found.append(line.strip()[:LINE_CHARS])
            if len(found) == MOST:
                break
    return found


def noted(transcript: str = "", proxy_log: str = "") -> dict:
    """What of a solver's names RTB, for its record's `names_rtb`: the lines it printed (`printed`) and the proxy's
    lines for what it asked for (`asked`). Empty where nothing does."""
    found = {"printed": naming(transcript.replace(SOFT_BLOCK, "")), "asked": naming(proxy_log)}
    return {kind: lines for kind, lines in found.items() if lines}
