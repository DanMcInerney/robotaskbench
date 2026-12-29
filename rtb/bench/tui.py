"""`rtb run`'s live view on a terminal: progress, trials under way and the last lines said."""

from __future__ import annotations

import shutil
import sys
import threading
import time
from collections import Counter, deque
from typing import TextIO

from ..core.voids import void_of
from .player import name_of
from .report import plural

REFRESH_S = 0.25
MOST_ROWS = 8
MOST_SAID = 4
STYLES = {"bold": 1, "dim": 2, "red": 31, "green": 32, "yellow": 33, "cyan": 36}


def _duration(seconds: float) -> str:
    minutes, s = divmod(max(0, int(seconds)), 60)
    h, m = divmod(minutes, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _came_to(trial) -> str:
    """A trial's column in the count."""
    if trial.state != "done":
        return {"playing": "run", "waiting": "wait", "skipped": "skip"}[trial.state]
    record, result = trial.record, trial.record.get("result") or {}
    if result.get("status") == "n/a":
        return "na"
    if void_of(result) is not None or not record.get("valid"):
        return "void"
    won = result.get("outcome") in ("a", "b", "draw") if record.get("match") else result.get("success")
    return "pass" if won else "fail"


def frame(run, said: list[str] = (), *, now: float | None = None, width: int = 90, color: bool = True) -> list[str]:
    """The view's lines."""
    def styled(name: str, text: str) -> str:
        return f"\033[{STYLES[name]}m{text}\033[0m" if color else text

    now = time.monotonic() if now is None else now
    with run.lock:
        counts = Counter(_came_to(trial) for trial in run.standing.values())
        under_way = sorted((trial.since, trial.planned.id, trial.planned.robot, len(trial.tries) + 1)
                           for trial in run.standing.values() if trial.state == "playing")
        provider, spent, budget = run.rate.said(), run.spent, run.bench.budget_usd
    total = counts.total()
    settled = total - counts["run"] - counts["wait"]
    elapsed, played = now - run.began, settled - counts["na"]
    head = [styled("bold", f"RTB Run {run.id}") + f"  •  {run.bench.name}  •  solver={name_of(run.solver)}  •  "
            + _duration(elapsed)]
    if elapsed >= 1 and played:
        head.append(f"{played / elapsed * 3600:.1f} trials/hr")
    if spent or budget is not None:
        head.append(f"${spent:.2f}" + (f" / ${budget:.2f}" if budget is not None else ""))
    asked = styled("red", "  [STOPPING]") if run.stopped else styled("yellow", "  [DRAINING]") if run.drained else ""
    bar = max(12, min(32, width - 58))
    full = round(bar * settled / total) if total else bar
    lines = ["  |  ".join(head) + asked,
             f"[{styled('cyan', '█' * full + '░' * (bar - full))}] {settled}/{total} "
             f"({100 * settled / total if total else 100:4.0f}%)  "
             + "  ".join([styled(style, f"{name}:{counts[name]}") for name, style in
                          (("pass", "green"), ("fail", "red"), ("void", "yellow"))]
                         + [f"{name}:{counts[name]}" for name in ("run", "wait")]
                         + [f"{name}:{counts[name]}" for name in ("na", "skip") if counts[name]])]
    if provider:
        lines.append(styled("dim", "Provider: ") + f"it refused calls: at most {plural(provider['at_once'], 'trial')} at once now")
    if under_way:
        lines.append(styled("dim", f"Active trials ({len(under_way)}):"))
        lines += [f"  ▸ {id_:<28} {robot:<11} try {try_}  {_duration(now - began)}"[:width]
                  for began, id_, robot, try_ in under_way[:MOST_ROWS]]
        if (more := len(under_way) - MOST_ROWS) > 0:
            lines.append(styled("dim", f"  … +{more} more running"))
    if said:
        lines += [styled("dim", "Recent:"), *(styled("dim", f"  {line[:max(20, width - 4)]}") for line in said)]
    return lines


class Dashboard:
    """Draws a run's frames on stderr, in place of the lines the run says."""

    def __init__(self, run, *, stream: TextIO | None = None):
        self.run, self.stream = run, stream or sys.stderr
        self.said: deque[str] = deque(maxlen=MOST_SAID)
        self.drawn = 0  # the last frame's lines
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="rtb-tui", daemon=True)

    def say(self, text: str) -> None:
        self.said.append(text)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        self.thread.join(timeout=2.0)
        self._draw()  # so that it ends on the final state

    def _loop(self) -> None:
        while not self.stopped.wait(REFRESH_S):
            self._draw()

    def _draw(self) -> None:
        lines = frame(self.run, list(self.said), width=shutil.get_terminal_size((96, 24)).columns)
        # Up over the last frame, then each line in place of its own, and nothing of the last below
        text = (f"\033[{self.drawn}A" if self.drawn else "") + "".join(f"\r\033[2K{line}\n" for line in lines) + "\033[J"
        self.drawn = len(lines)
        try:
            self.stream.write(text)
            self.stream.flush()
        except OSError:
            pass
