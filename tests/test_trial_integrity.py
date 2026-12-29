"""What a run's record promises whatever its clock, its robots and its solver were: the score's denominator, credit after
a disqualification, a chain's tasks, and which runs may be compared."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from rtb.__main__ import main
from rtb.bench.diff import diff_runs
from rtb.core.agents import DoNothing
from rtb.core.case import Case
from rtb.core.episode import Episode
from rtb.exits import Exit, Refused
from rtb.fake.plant import KinematicPlant
from rtb.record.reader import TrialRecord
from rtb.record.studio import bundle
from rtb.trial.step_locked import StepLockedPolicyClient, run_step_locked


@pytest.mark.parametrize("option, first, second", [("limit_s", 20, 40), ("time_scale", 0.5, 1)])
def test_clock_override_changes_the_score_denominator_and_blocks_mixed_diffs(tmp_path, option, first, second):
    a, b = [run_step_locked("tests/fixtures/f01.yaml", solver="reference", out_dir=tmp_path / name, **{option: value})
            for name, value in (("a", first), ("b", second))]
    assert a["success"] and b["success"] and a["time_to_success_s"] == b["time_to_success_s"]
    assert a["score"]["value"] == round(1 - 0.05 * a["time_to_success_s"] / 20, 4)
    assert b["score"]["value"] == round(1 - 0.05 * b["time_to_success_s"] / 40, 4)
    with pytest.raises(Refused, match="different time limits"):
        diff_runs(tmp_path / "a", tmp_path / "b")


def test_scaled_chain_scores_each_leg_from_its_own_start_and_budget():
    result = run_step_locked("tests/fixtures/f02.yaml", solver="reference", time_scale=1.5)
    assert result["success"] and result["limit_s"] == 109
    scores = []
    for task, budget in zip(result["tasks"], (60, 45), strict=True):
        elapsed = task["time_to_success_s"] - task["given_t"]
        scores.append(round(1 - 0.05 * elapsed / budget, 4))
        assert task["limit_s"] == budget and task["score"]["value"] == scores[-1]
    assert result["score"]["value"] == round(sum(scores) / 2, 4)


@pytest.mark.parametrize("scale", [0.5, 2])
def test_scaled_race_rewards_a_decisive_win_against_the_shared_clock(scale):
    result = run_step_locked("tests/fixtures/v01.yaml", agent={"b": DoNothing()}, solver="reference", time_scale=scale)
    assert result["outcome"] == "a" and result["limit_s"] == 40 * scale
    assert all(side["limit_s"] == result["limit_s"] for side in result["sides"].values())
    assert result["winner_score"] == round(1 - 0.05 * result["sim_time_s"] / (40 * scale), 4)
    assert result["sides"]["a"]["score"]["value"] == result["winner_score"]
    assert result["sides"]["b"]["score"]["value"] == 0


@pytest.mark.parametrize("case, expected", [("tests/fixtures/v01.yaml", Exit.PASSED),
                                             ("suites/standard/cases/task-33-team-dexi-home-retrieve.yaml", Exit.FAILED)])
def test_shared_deadline_distinguishes_a_draw_from_a_team_timeout(case, expected, tmp_path):
    code = main(["run", case, "--solver", "still", "--clock", "step_locked", "--limit-s", "0.4",
                 "--out", str(tmp_path), "--json"])
    result = json.loads((tmp_path / "result.json").read_text())
    assert code == expected and result["sim_time_s"] == 0.4
    assert [s["limit_s"] for s in result["sides"].values()] == [0.4, 0.4]


@pytest.mark.parametrize("contact", [False, True])
def test_team_disqualification_keeps_progress_and_zeroes_credit(contact):
    c = Case.model_validate({
        "id": "team-contact", "seeds": {"dev": [0]}, "world": "house", "engine": "fake",
        "category": ["go"], "limit_s": 8, "hold_s": 1, "say": "Visit living and kitchen.",
        "roster": [{"id": "runner", "robot": "point", "team": "pair", "spawn": "living"},
                   {"id": "helper", "robot": "point", "team": "pair", "spawn": "kitchen"}],
        "movers": [{"name": "resident", "kind": "person", "start": "dining",
                    "wander": ["dining"], "speed": 0}] if contact else [],
        "success": {"then": [{"inside": {"entity": "runner", "region": name}} for name in ("living", "kitchen")]},
    })
    ep = Episode(KinematicPlant(), c, 0)
    try:
        x, y, _ = ep.world.spots["dining"]
        ep.sides["runner"].send({"verb": "move_to_point", "x": x, "y": y})
        while ep.running:
            ep.tick()
        result = ep.result("go", "still")
    finally:
        ep.close()
    safety = result["sides"]["runner"]["safety"]
    assert (safety["disqualified_by"] is not None) == contact
    assert (safety.get("disqualified") is not None) == bool(safety.get("disqualified")) == contact
    assert result["score"]["progress"] > 0.0
    assert (result["score"]["value"] == 0) == contact


def test_a_policy_is_told_each_task_of_a_chain(monkeypatch):
    client, told = StepLockedPolicyClient("policy://example.invalid"), []
    monkeypatch.setattr(client, "_ask", lambda body, *a, **k: told.append(body["say"]) or {})
    client.reset(SimpleNamespace(id="chain", say="First"), None, {})
    client.act({})
    client.give(SimpleNamespace(say="Second"), None, {})
    client.act({})
    assert told == ["First", "Second"]


def _record(folder, **overrides):
    folder.mkdir()
    result = {"success": True, "case": "go", "seed": 0, "robot": "point", "score": {"value": 1.0},
              "sim_time_s": 5.0, **overrides}
    (folder / "result.json").write_text(json.dumps(result))
    return folder


def test_diff_separates_raw_success_from_judgment(tmp_path):
    raw = _record(tmp_path / "raw")
    trial = tmp_path / "boxed"
    trial.mkdir()
    result = TrialRecord.load(raw).world_result
    for wrapper in ({"valid": False}, {"valid": True, "void": {"failure": "host_stalled"}}):
        (trial / "result.json").write_text(json.dumps({**wrapper, "result": result}))
        assert TrialRecord.load(trial).success
        with pytest.raises(Refused, match="unjudged"):
            diff_runs(trial, raw)
    (trial / "result.json").write_text(json.dumps({"valid": True, "result": result}))
    assert diff_runs(trial, raw)["score_delta"] == 0.0
    with_gate_void = _record(tmp_path / "gate", plant={"gate": {"void": {"failure": "host_stalled"}}})
    assert TrialRecord.load(with_gate_void).judged is None


def test_studio_keeps_last_evidence_of_long_runs(tmp_path):
    root = _record(tmp_path / "long")
    rows = "".join(json.dumps({"t": i, "rho": -1 if i == 1781 else 0, "task": 1 if i < 1943 else 2,
                               "pos": {"robot": [0, 0, 0]}}) + "\n" for i in range(2001))
    (root / "world").mkdir()
    for name in ("predicates", "trace"):
        (root / "world" / f"{name}.jsonl").write_text(rows)
    data = bundle(root)
    for name in ("predicates", "trace"):
        assert len(data[name]) == 1000
        assert (data[name][0]["t"], data[name][-1]["t"]) == (0, 2000)
        assert {1781, 1942, 1943} <= {row["t"] for row in data[name]}
