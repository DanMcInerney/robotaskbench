"""How many trials the model's provider lets a run play at once (rtb/bench/rate.py), and what a run does with a refusal:
it plays fewer at once, or stops to be resumed. No trial is played."""

import math
from types import SimpleNamespace

import pytest

from rtb.bench.bench import of
from rtb.bench.rate import RateLimit
from rtb.bench.run import Run


def test_a_run_never_refused_has_no_limit():
    limit = RateLimit()
    limit.ended_well()
    assert limit.room(10_000) == math.inf and limit.said() == {}


def test_a_refusal_leaves_room_for_one_fewer_and_a_trial_that_ends_without_one_for_one_more():
    limit = RateLimit()
    assert limit.refused(5) and limit.room(5) == 0 and limit.room(3) == 1
    assert not limit.refused(5), "the same burst: however many calls it refuses"
    limit.ended_well()
    assert limit.said() == {"at_once": 5}
    for _ in range(3):
        limit.refused(1)
    assert limit.room(0) == 1, "an outage leaves one, to find its end"


def test_a_provider_with_a_ceiling_is_kept_near_it():
    """It takes 12 trials at once, and a machine that holds 21 plays 200 of about a minute: started together, they end
    together too, which is the worst case."""
    limit, now, playing, refused, left, late = RateLimit(), 0, {}, set(), 200, []
    while left or playing:
        for trial in [trial for trial, ends in playing.items() if ends <= now]:
            del playing[trial]
            if trial not in refused:
                limit.ended_well()
        for _ in range(int(min(limit.room(len(playing)), 21 - len(playing), left))):
            playing[left] = now + 60 + left % 7
            left -= 1
        if over := list(playing)[12:]:
            refused.update(over)
            limit.refused(len(playing))
        late += [len(playing)] if now > 180 and left else []
        now += 1
    assert 12 <= sum(late) / len(late) <= 12 * 1.25 and now < 1.05 * 200 * 63 / 12


# ------------------------------------------------------------------------------------------------- what a run does

@pytest.fixture
def run(tmp_path):
    bench = of({"name": "rate", "robots": ["turtlebot3"], "trials": [{"case": "h1-go", "seeds": list(range(8))}]})
    run = Run(bench, solver="house:idle", out=tmp_path / "run", say=lambda _: None)
    run.folder.mkdir()
    run.machine = SimpleNamespace(take=lambda *_, **__: None, go=lambda _: None, stop=lambda _: None)
    run._look()
    return run


def fit(run, n):
    """This machine has room for `n` more. The trials under way."""
    for trial in run._in("waiting")[:n]:
        run._hear(trial.given, "fits", True)
    return run._in("playing")


def test_a_refused_trial_counts_and_fewer_start_after_it(run):
    first, second, _ = fit(run, 3)
    run._hear(first.given, "refused", "rate_limit: too many")
    run._hear(first.given, "ended", {"valid": True, "problems": [], "upstream": {"kind": "rate_limit"},
                                     "result": {"success": False, "first_motion_t": None}})
    assert first.state == "done" and len(fit(run, 5)) == 2, "2 are under way, the most now"
    run._hear(second.given, "ended", {"valid": True, "problems": [], "result": {"success": True}})
    assert len(run._in("playing")) == 3 and run.rate.said() == {"at_once": 3} and not run.drained


def test_a_spent_quota_ends_the_run_to_be_resumed_but_not_on_the_solvers_word(run):
    [trial] = fit(run, 1)
    run._hear(trial.given, "refused", "quota_exhausted: it says so")
    assert not run.drained
    run._hear(trial.given, "ended", {"valid": False, "problems": ["void"], "result": {
        "void": {"failure": "upstream_quota_exhausted", "why": "402"}}})
    assert "--resume" in run.drained and fit(run, 8) == [] and run.over.is_set()
