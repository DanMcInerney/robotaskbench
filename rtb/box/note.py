"""What a solver did that names RTB: noted in its trial's record, and it changes no score. A solver is told not to look
RTB up (`SOFT_BLOCK`), and nothing stops it. Inside HTTPS the proxy logs only a host's name, and a solver need not print
what it does."""

from __future__ import annotations

from ..core.world import REPO
from .task import SOFT_BLOCK

# The project's name, and this checkout's own path
MARKERS = tuple(dict.fromkeys(("robotaskbench", str(REPO).lower(), str(REPO).lower().replace("\\", "/"))))
MOST = 50  # lines of each kind
LINE_CHARS = 300  # of each


def naming(text: str) -> list[str]:
    """The lines of `text` that name RTB."""
    found = []
    for line in text.split("\n"):
        lowered = line.lower()
        if any(marker in lowered for marker in MARKERS):
            found.append(line.strip()[:LINE_CHARS])
            if len(found) == MOST:
                break
    return found


def noted(transcript: str = "", proxy_log: str = "") -> dict:
    """What names RTB: the lines the solver printed, but for the task's own sentence where it repeats it, and those the
    proxy logged for it."""
    found = {"printed": naming(transcript.replace(SOFT_BLOCK, "")), "asked": naming(proxy_log)}
    return {kind: lines for kind, lines in found.items() if lines}
