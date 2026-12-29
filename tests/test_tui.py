"""`rtb run`'s live view on a terminal (rtb/bench/tui.py)."""

import io

import pytest

from rtb.bench.bench import of
from rtb.bench.run import Run
from rtb.bench.tui import Dashboard, frame


@pytest.fixture
def run(tmp_path):
    bench = of({"name": "errands", "robots": ["turtlebot3"], "budget_usd": 5, "trials": [{"case": "h1-go", "seeds": list(range(5))}]})
    run = Run(bench, solver="house", out=tmp_path / "run", say=lambda _: None)
    passed, failed, playing, _, skipped = run.standing.values()
    for trial, success in ((passed, True), (failed, False)):
        trial.state, trial.record = "done", {"valid": True, "result": {"success": success}}
    playing.state, playing.since, skipped.state = "playing", run.began + 15, "skipped"
    run.spent = 1.25
    return run


def test_it_shows_how_far_the_run_is_what_it_spent_and_what_is_under_way(run):
    now = run.began + 30
    text = "\n".join(frame(run, ["h1-go passed"], now=now, width=100, color=False))
    for part in (f"RTB Run {run.id}  •  errands  •  solver=house:reference  •  00:30", "360.0 trials/hr", "$1.25 / $5.00",
                 "3/5 (  60%)", "pass:1  fail:1  void:0  run:1  wait:1  skip:1",
                 "▸ 1-h1-go-turtlebot3-seed2", "try 1  00:15", "h1-go passed"):
        assert part in text, (part, text)
    assert "Provider" not in text and "[" not in text.splitlines()[0]


def test_it_shows_why_little_is_under_way(run):
    run.rate.refused(5)
    run.drain("its budget is spent")
    text = "\n".join(frame(run, color=False))
    assert "Provider: it refused calls: at most 4 trials at once now" in text
    assert "[DRAINING]" in text


def test_each_frame_is_drawn_over_the_last(run):
    out = io.StringIO()
    view = Dashboard(run, stream=out)
    view._draw()
    first = out.getvalue().count("\n")
    view.say("a trial passed")
    view._draw()
    again = out.getvalue().split(f"\033[{first}A")
    assert len(again) == 2 and "a trial passed" in again[1] and "a trial passed" not in again[0]
