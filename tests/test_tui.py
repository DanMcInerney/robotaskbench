"""Live terminal TUI dashboard (`rtb/bench/tui.py`) and `--no-tui` CLI integration."""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass

from rtb.__main__ import parser
from rtb.bench.queue import Done, Leased, Skipped, Waiting
from rtb.bench.run import Joined
from rtb.bench.tui import Dashboard, render_snapshot


@dataclass
class _FakeBench:
    name: str = "errands"
    budget_usd: float | None = 5.0


@dataclass
class _FakeTrial:
    id: str
    robot: str = "turtlebot3"


class _FakeQueue:
    def __init__(self, items):
        self._items = items

    def each(self):
        return list(self._items)


class _FakeRun:
    def __init__(self, items, *, spent: float = 0.42, drained: str | None = None, stopped: str | None = None):
        self.id = "ab12cd34"
        self.bench = _FakeBench()
        self.lock = threading.RLock()
        self.machines = {"here": Joined(at=100.0)}
        self.spent = spent
        self.drained = drained
        self.stopped = stopped
        self.began = 100.0
        self.queue = _FakeQueue(items)

    def _name(self) -> str:
        return "claude-code"


def test_render_snapshot_shows_progress_counts_rate_budget_and_active_trials():
    items = [
        (_FakeTrial("h1-go.tb3.s0"), Done({"valid": True, "result": {"success": True}})),
        (_FakeTrial("h1-go.tb3.s1"), Done({"valid": True, "result": {"success": False}})),
        (_FakeTrial("h2-find.tb3.s0"), Leased(machine="here", until=190.0, was=Waiting())),
        (_FakeTrial("h3-dock.tb3.s0"), Waiting()),
        (_FakeTrial("h4-skip.tb3.s0"), Skipped(why="budget reached")),
    ]
    run = _FakeRun(items, spent=1.25)
    lines = render_snapshot(run, now=130.0, logs=["here joined run ab12cd34", "h1-go.tb3.s0 passed"],
                            started_at={("h2-find.tb3.s0", 1): 115.0}, width=100, color=False)
    text = "\n".join(lines)

    assert "RTB Run ab12cd34" in text
    assert "errands" in text
    assert "solver=claude-code" in text
    assert "00:30" in text
    assert "$1.25 / $5.00" in text
    assert "trials/hr" in text
    assert "3/5" in text
    assert "pass:1" in text and "fail:1" in text and "run:1" in text and "wait:1" in text and "skip:1" in text
    assert "here (joined, 1 active)" in text
    assert "h2-find.tb3.s0" in text and "try 1" in text and "00:15" in text
    assert "h1-go.tb3.s0 passed" in text


def test_dashboard_draws_and_updates_without_errors():
    buf = io.StringIO()
    items = [(_FakeTrial("t1"), Leased(machine="here", until=160.0, was=Waiting()))]
    run = _FakeRun(items)
    dash = Dashboard(run, stream=buf, refresh_s=0.05)
    dash.say("starting trial t1")
    dash._draw()
    run.queue = _FakeQueue([(_FakeTrial("t1"), Done({"valid": True, "result": {"success": True}}))])
    dash.say("trial t1 passed")
    dash._draw()
    out = buf.getvalue()
    assert "RTB Run ab12cd34" in out
    assert "pass:1" in out
    assert "\033[" in out  # ANSI cursor update emitted on redraw


def test_cli_run_accepts_no_tui_flag():
    p, _ = parser()
    args = p.parse_args(["run", "bench.yaml", "--no-tui"])
    assert args.no_tui is True
    args_default = p.parse_args(["run", "bench.yaml"])
    assert args_default.no_tui is False
