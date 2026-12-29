"""`rtb diff` (rtb/bench/diff.py): two runs, or two trials, side by side."""

from __future__ import annotations

import json
from pathlib import Path

from rtb.__main__ import main
from rtb.bench.diff import diff_runs, render_diff
from rtb.exits import Exit

# (passed, score, seconds, metres driven) of each case, in two runs
BEFORE = {"h1-go": (True, 1.0, 20.0, 6.0), "h1-find": (True, 1.0, 30.0, 9.0), "h1-dock": (False, 0.4, 60.0, 12.0),
          "h1-cover": (True, 1.0, 50.0, 15.0)}
AFTER = {"h1-go": (True, 1.0, 18.0, 5.5), "h1-find": (False, 0.5, 60.0, 11.0), "h1-dock": (True, 1.0, 25.0, 8.0),
         "h1-cover": (False, 0.3, 60.0, 14.0)}


def run_of(folder: Path, cases: dict, **first) -> Path:
    """A run's folder, with `first` in its first trial's row."""
    trials = []
    for n, (case, (passed, score, seconds, metres)) in enumerate(cases.items(), 1):
        name = f"{n}-{case}-turtlebot3-seed0"
        trials.append({"id": name, "case": case, "case_digest": f"digest-{case}", "cameras_disabled": False,
                       "robot": "turtlebot3", "seed": 0, "repeat": 0, "outcome": "passed" if passed else "failed",
                       "success": passed, "score": score, "time_s": seconds, "why": "", "cost_usd": 0.10})
        (folder / name / "world").mkdir(parents=True)
        (folder / name / "world/result.json").write_text(json.dumps({
            "success": passed, "metrics": {"path_length_m": metres}}))
    trials[0] |= first
    (folder / "report.json").write_text(json.dumps({"bench": {"name": "b"}, "solver": folder.name, "trials": trials}))
    return folder


def test_two_runs_are_compared_trial_by_trial_with_what_got_worse(tmp_path, capsys):
    a, b = run_of(tmp_path / "a", BEFORE), run_of(tmp_path / "b", AFTER)
    said = diff_runs(a, b)
    assert (said["paired_trials"], said["pass_rate_delta"]) == (4, -0.25)
    low, high = said["pass_rate_ci95"]
    assert low <= -0.25 <= high
    assert [t["case"] for t in said["regressions"]] == ["h1-cover", "h1-find"]
    assert [t["case"] for t in said["fixes"]] == ["h1-dock"] and "path_length_m" in said["metric_deltas"]
    assert all("rtb autopsy " in t["autopsy_cmd"] for t in said["regressions"]) and "Regressions" in render_diff(said)
    assert main(["diff", str(a), str(b), "--json"]) == Exit.PASSED
    assert json.loads(capsys.readouterr().out)["paired_trials"] == 4


def test_trials_with_another_time_limit_are_not_compared(tmp_path):
    said = diff_runs(run_of(tmp_path / "a", BEFORE, limit_override_s=120.0), run_of(tmp_path / "b", AFTER))
    assert said["paired_trials"] == 3 and [t["case"] for t in said["changed_trials"]] == ["h1-go"]


def test_two_trials_of_a_chain_are_compared_milestone_by_milestone(tmp_path):
    def trial(name: str, at_door: float) -> Path:
        partial = [{"method": "milestones", "final_progress": credit, "peak_progress": credit,
                    "milestones": [{"name": what, "credit": credit, "achieved": credit == 1.0}]}
                   for what, credit in (("at_door", at_door), ("docked", 1.0))]
        (tmp_path / name / "world").mkdir(parents=True)
        (tmp_path / name / "world/result.json").write_text(json.dumps({
            "success": True, "score": {"value": 1.0, "progress": 1.0, "of": 2}, "sim_time_s": 20.0,
            "tasks": [{"task": i, "category": "go", "success": True, "partial": p} for i, p in enumerate(partial, 1)],
            "partial": {"method": "chain", "final_progress": 1.0, "peak_progress": 1.0}, "safety": {"factor": 1.0}}))
        return tmp_path / name

    said = diff_runs(trial("a", 1.0), trial("b", 0.4))
    assert [(m["name"], m["delta"]) for m in said["milestone_deltas"]] == [
        ("task 1: at_door", -0.6), ("task 2: docked", 0.0)]
    assert said["score_ci95"] is None, "one pair says nothing of how sure it is"
