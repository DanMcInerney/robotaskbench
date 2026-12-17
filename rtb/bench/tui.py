"""Live terminal dashboard for `rtb run` (`rtb/bench/tui.py`).

Pure-stdlib ANSI live view rendered to stderr while a run is active on a TTY:
  - Header with run id, bench name, solver, elapsed wall time, throughput (trials/hr), and spend vs budget
  - Progress bar and outcome counters (`pass`, `fail`, `void`, `na`, `skip`, `run`, `wait`)
  - Per-machine status and active trial rows (trial id, robot, try#, machine, elapsed s)
  - Rolling tail of recent run log lines

Auto-disables cleanly when stderr is not a TTY (CI, pipes, tests) or when `--no-tui` is passed.
"""

from __future__ import annotations

import shutil
import sys
import threading
import time
from collections import deque
from typing import TextIO

from .queue import Done, Leased, Skipped, Waiting, void_of

REFRESH_S = 0.25
MAX_ACTIVE_ROWS = 8
MAX_LOG_LINES = 4

# ANSI escape codes (used only on TTY streams)
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"
_CLEAR_LINE = "\033[2K"


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _outcome_bucket(record: dict) -> str:
    res = record.get("result") or {}
    if res.get("status") == "n/a":
        return "na"
    if void_of(record) is not None or not record.get("valid", False):
        return "void"
    if record.get("match"):
        return "pass" if res.get("outcome") in ("a", "b", "draw") else "fail"
    return "pass" if res.get("success") else "fail"


def render_snapshot(run, *, now: float | None = None, logs: list[str] | tuple[str, ...] = (),
                    started_at: dict[tuple[str, int], float] | None = None,
                    width: int = 90, color: bool = True) -> list[str]:
    """Build the lines of one dashboard frame from a `Run` instance (pure function, easy to test)."""
    now = time.monotonic() if now is None else now
    elapsed = max(0.0, now - run.began)
    c_bold = _BOLD if color else ""
    c_dim = _DIM if color else ""
    c_green = _GREEN if color else ""
    c_red = _RED if color else ""
    c_yellow = _YELLOW if color else ""
    c_cyan = _CYAN if color else ""
    c_reset = _RESET if color else ""

    counts = {"pass": 0, "fail": 0, "void": 0, "na": 0, "skip": 0, "run": 0, "wait": 0}
    active: list[tuple[str, str, int, str, float]] = []
    by_machine_running: dict[str, int] = {}

    with run.lock:
        machines_snap = {name: type(state).__name__.lower() for name, state in run.machines.items()}
        spent = float(run.spent)
        drained = run.drained
        stopped = run.stopped
    for trial, state in run.queue.each():
        if isinstance(state, Done):
            counts[_outcome_bucket(state.record)] += 1
        elif isinstance(state, Skipped):
            counts["skip"] += 1
        elif isinstance(state, Leased):
            counts["run"] += 1
            try_no = len(state.was.tries) + 1
            by_machine_running[state.machine] = by_machine_running.get(state.machine, 0) + 1
            t_start = started_at.get((trial.id, try_no), now) if started_at is not None else now
            active.append((trial.id, trial.robot, try_no, state.machine, max(0.0, now - t_start)))
        elif isinstance(state, Waiting):
            counts["wait"] += 1

    total = sum(counts.values())
    finished = counts["pass"] + counts["fail"] + counts["void"] + counts["na"] + counts["skip"]
    played_finished = finished - counts["na"]
    rate = (played_finished / elapsed * 3600.0) if elapsed >= 1.0 and played_finished > 0 else 0.0
    pct = (100.0 * finished / total) if total else 100.0

    # Header
    budget_part = ""
    if run.bench.budget_usd is not None:
        budget_part = f"  |  ${spent:.2f} / ${run.bench.budget_usd:.2f}"
    elif spent > 0:
        budget_part = f"  |  ${spent:.2f}"
    rate_part = f"  |  {rate:.1f} trials/hr" if rate > 0 else ""
    status_tag = ""
    if stopped:
        status_tag = f"  {c_red}[STOPPING]{c_reset}"
    elif drained:
        status_tag = f"  {c_yellow}[DRAINING]{c_reset}"
    header = (f"{c_bold}RTB Run {run.id}{c_reset}  •  {run.bench.name}  •  solver={run._name()}  •  "
              f"{_fmt_duration(elapsed)}{rate_part}{budget_part}{status_tag}")

    # Progress bar
    bar_w = max(12, min(32, width - 58))
    filled = int(round(bar_w * (finished / total))) if total else bar_w
    bar = "█" * filled + "░" * (bar_w - filled)
    prog = (f"[{c_cyan}{bar}{c_reset}] {finished}/{total} ({pct:4.0f}%)  "
            f"{c_green}pass:{counts['pass']}{c_reset}  "
            f"{c_red}fail:{counts['fail']}{c_reset}  "
            f"{c_yellow}void:{counts['void']}{c_reset}  "
            f"run:{counts['run']}  wait:{counts['wait']}"
            + (f"  na:{counts['na']}" if counts["na"] else "")
            + (f"  skip:{counts['skip']}" if counts["skip"] else ""))

    lines = [header, prog]

    # Machines line (with per-host quarantine badge when applicable)
    if machines_snap:
        hh_snap = run.host_health.snapshot(now) if hasattr(run, "host_health") else {}
        parts = []
        for name, st in sorted(machines_snap.items()):
            hinfo = hh_snap.get(name) or {}
            badge = ""
            if hinfo.get("state") == "quarantined":
                badge = f" {c_yellow}[quarantined {hinfo.get('quarantine_remaining_s', 0):.0f}s]{c_reset}"
            elif hinfo.get("state") == "half_open":
                badge = f" {c_cyan}[canary]{c_reset}"
            parts.append(f"{name} ({st}, {by_machine_running.get(name, 0)} active){badge}")
        lines.append(f"{c_dim}Machines:{c_reset} " + ", ".join(parts))

    # Adaptive concurrency line (shown for external-API bulkheads or whenever congestion was observed)
    if hasattr(run, "bulkheads") and hasattr(run, "_bulkhead"):
        key = run._bulkhead
        unbounded = bool(getattr(run, "_bulkhead_unbounded", False))
        snaps = run.bulkheads.snapshots({key: counts["run"]})
        snap = snaps.get(key)
        if snap and (not unbounded or snap.get("congestions") or snap.get("retries")):
            st_name = snap.get("state", "SlowStart")
            lim_val = snap.get("limit")
            w_max = snap.get("w_max")
            cool = float(snap.get("cooldown_remaining_s") or 0.0)
            st_label = f"{st_name} {cool:.0f}s" if cool > 0 else st_name
            if st_name in ("Cooldown", "TransientCircuitOpen", "FatalCircuitOpen"):
                st_col = f"{c_yellow}[{st_label}]{c_reset}"
            elif st_name == "CubicRecovery":
                st_col = f"{c_cyan}[{st_label}]{c_reset}"
            else:
                st_col = f"{c_green}[{st_label}]{c_reset}"
            w_part = f"W={counts['run']}/{lim_val}" if lim_val is not None else f"W={counts['run']}"
            wmax_part = f" (peak {w_max:g})" if w_max else ""
            cong = int(snap.get("congestions") or 0)
            ret = int(snap.get("retries") or 0)
            extra = []
            if cong:
                extra.append(f"throttles:{cong}")
            if ret:
                extra.append(f"retries:{ret}")
            tail = ("  |  " + "  ".join(extra)) if extra else ""
            lines.append(f"{c_dim}Adaptive:{c_reset} {key} {w_part}{wmax_part} {st_col}{tail}")

    # Active trials
    if active:
        active.sort(key=lambda r: (-r[4], r[0]))
        lines.append(f"{c_dim}Active trials ({len(active)}):{c_reset}")
        for tid, robot, try_, machine, age in active[:MAX_ACTIVE_ROWS]:
            row = f"  ▸ {tid:<28} {robot:<11} try {try_}  @{machine:<12} {_fmt_duration(age)}"
            lines.append(row[:width])
        if len(active) > MAX_ACTIVE_ROWS:
            lines.append(f"  {c_dim}… +{len(active) - MAX_ACTIVE_ROWS} more running{c_reset}")

    # Recent events tail
    if logs:
        lines.append(f"{c_dim}Recent:{c_reset}")
        for msg in list(logs)[-MAX_LOG_LINES:]:
            lines.append(f"  {c_dim}{msg[: max(20, width - 4)]}{c_reset}")

    return lines


class Dashboard:
    """Live ANSI stderr renderer wrapping a `Run`'s `say` callback while `run.wait()` executes."""

    def __init__(self, run, *, stream: TextIO | None = None, refresh_s: float = REFRESH_S):
        self.run = run
        self.stream = sys.stderr if stream is None else stream
        self.refresh_s = refresh_s
        self._logs: deque[str] = deque(maxlen=MAX_LOG_LINES * 2)
        self._started_at: dict[tuple[str, int], float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._drawn_lines = 0

    def say(self, text: str) -> None:
        with self._lock:
            self._logs.append(text)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="rtb-tui", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._draw()
            self._stop.wait(self.refresh_s)

    def _draw(self) -> None:
        cols = shutil.get_terminal_size((96, 24)).columns
        now = time.monotonic()
        # Acquire `run.queue` / `run.lock` OUTSIDE `self._lock` so `Run` threads calling `say()` can never AB-BA deadlock.
        leased_keys = [
            (trial.id, len(state.was.tries) + 1)
            for trial, state in self.run.queue.each()
            if isinstance(state, Leased)
        ]
        with self._lock:
            for key in leased_keys:
                self._started_at.setdefault(key, now)
            logs = list(self._logs)
            started_snap = dict(self._started_at)
        lines = render_snapshot(self.run, now=now, logs=logs, started_at=started_snap, width=cols, color=True)
        with self._lock:
            out = []
            if self._drawn_lines:
                out.append(f"\033[{self._drawn_lines}A")
            total = max(self._drawn_lines, len(lines))
            for i in range(total):
                line = lines[i] if i < len(lines) else ""
                out.append(f"\r{_CLEAR_LINE}{line}\n")
            if len(lines) < self._drawn_lines:
                # Move cursor back up over cleared trailing lines
                out.append(f"\033[{self._drawn_lines - len(lines)}A")
            self._drawn_lines = len(lines)
            try:
                self.stream.write("".join(out))
                self.stream.flush()
            except OSError:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        # Render final frame once so the terminal ends on the 100% state before report.md prints
        self._draw()
