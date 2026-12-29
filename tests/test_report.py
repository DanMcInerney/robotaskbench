"""A run's report (rtb/bench/report.py), from records made by hand."""

from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

from rtb.bench import report
from rtb.bench.bench import of, plan
from rtb.bench.playing import failed
from rtb.bench.run import Run

HEAD = {"bench": {"name": "errands", "hash": "abc"}, "rtb": {"tree": "t"}, "solver": "house:idle"}


def rows(case, *records) -> list[dict]:
    [trial] = plan(of({"name": "errands", "robots": ["turtlebot3"], "trials": [{"case": str(case), "seeds": [0]}]}))
    return [report.trial_row(trial.said(), "done", record) for record in records]


def test_a_trial_rtb_cannot_stage_leaves_a_run_without_a_verdict(tmp_path):
    team = tmp_path / "team.yaml"
    source = Path("suites/standard/cases/task-33-team-dexi-home-retrieve.yaml")
    team.write_text(source.read_text().replace("carrier", "boot-1"))  # a name that the trial's own files have
    run = Run(of({"name": "mixed", "trials": [{"case": str(team), "seeds": [0]}, {"case": "h1-go", "seeds": [0]}]}),
              solver="house:idle", out=tmp_path / "run")
    skipped, waiting = run.standing.values()
    roster, solo = skipped.planned, waiting.planned
    assert skipped.state == "skipped" and "roster" in skipped.why and waiting.state == "waiting"
    assert not roster.match and roster.roster == ("dexi3", "lekiwi")
    missing = report.trial_row(roster.said(), "skipped", None, skipped.why)
    passed = report.trial_row(solo.said(), "done", {"valid": True, "result": {"success": True}})
    assert report.verdict([missing, passed], 1.0)[0] is None
    lost = report.trial_row(roster.said(), "done", {"valid": True, "result": {"success": False}})
    assert report.verdict([lost], 1.0)[0] is False


@pytest.mark.parametrize("competing", [False, True])
def test_a_team_is_one_trial_and_a_race_credits_its_winner(tmp_path, competing):
    case = tmp_path / "group.yaml"
    goal = {"inside": {"entity": "one", "region": "study"}}
    case.write_text(yaml.safe_dump({
        "id": "group", "engine": "mujoco", "world": "house", "say": "Head to the study.",
        "roster": [{"id": name, "robot": "lekiwi", "spawn": spot,
                    **({"success": {"inside": {"entity": name, "region": "study"}}} if competing else {})}
                   for name, spot in (("one", "hall"), ("two", "living"), ("three", "kitchen"))],
        **({} if competing else {"success": goal}), "category": ["go"], "limit_s": 60, "seeds": {"dev": [0]}}))
    sides = {name: {"player": "pilot"} for name in ("one", "two", "three")}
    costs = {name: {"cost": {"source": "reported", "usd": 0.25}} for name in sides}

    def built(**result):
        record = {"valid": True, "match": competing, "roster": ["lekiwi"] * 3, "sides": sides,
                  "result": {"sides": costs, **result}}
        return report.build(HEAD, rows(case, record), {}, 1.0)

    if not competing:
        team = built(outcome="team", success=True)
        assert team["lone"][0]["succeeded"] == 1 and not team["matches"] and team["spent_usd"] == 0.75
        return
    won, drawn = built(outcome="three", winner_score=0.98), built(outcome="draw")
    [race] = won["matches"]
    assert race["by_player"] == {"solver": {"won": 1, "lost": 2, "drew": 0}} and not won["lone"]
    assert (race["trials"][0]["winner"], race["trials"][0]["winner_score"]) == ("three", 0.98)
    assert drawn["matches"][0]["by_player"] == {"solver": {"won": 0, "lost": 0, "drew": 3}}


def test_a_trial_no_machine_could_play_is_one_line_and_its_traceback_is_in_its_record():
    said = "RuntimeError: the world stopped: TypeError: render() got an unexpected keyword argument 'depth'"
    trace = "Traceback (most recent call last):\n  File \"play.py\", line 1, in play\n    render()\nTypeError: render()"
    [trial] = plan(of({"name": "errands", "robots": ["turtlebot3"], "trials": [{"case": "h1-go", "seeds": [0]}]}))
    record = failed(trial, f"{said}\n{trace}")
    assert "Traceback" in record["problems"][0]
    record["problems"].append("   \n  its world image\twas missing\n")
    [row] = rows("h1-go", record)
    assert (row["outcome"], row["why"]) == ("not judged", f"it could not be played: {said}; its world image was missing")
    built = report.build(HEAD, [row], {}, 1.0)
    listed = report.markdown(built).split("## Trials")[1].rpartition("\n\n")[0].strip().splitlines()
    assert listed == [f"- `{row['id']}`: not judged, {row['why']}"]
    assert ElementTree.fromstring(report.junit(built)).find(".//error").get("message") == row["why"]


def test_it_says_what_the_provider_refused():
    [row] = rows("h1-go", {"valid": True, "upstream": {"kind": "rate_limit", "waited_s": 12.5}, "result": {"success": True}})
    built = report.build(HEAD, [row], {"wall_s": 12.0, "stopped": None, "rate_limit": {"at_once": 6}}, 1.0)
    said = report.markdown(built)
    assert "The model's provider refused calls in 1 trial. " in said and "waited, 12.5 s at most, so their" in said
    assert "the run played at most 6 trials at once" in said
    assert "(rate_limit by its model's provider: it waited 12.5 s)" in said
    assert built["trials"][0]["upstream"] == {"kind": "rate_limit", "waited_s": 12.5}
