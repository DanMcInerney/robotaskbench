"""End-to-end invariants across RTB's solver, hardware and recording boundaries."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rtb.__main__ import main
from rtb.bench.diff import diff_runs
from rtb.box import policy_client
from rtb.core.agents import DoNothing
from rtb.core.case import Case
from rtb.core.episode import Episode
from rtb.exits import Exit, Refused
from rtb.fake.plant import KinematicPlant
from rtb.record.card import generate_card
from rtb.record.reader import TrialRecord, read_jsonl
from rtb.record.sim2real import compute_sim2real_fidelity
from rtb.record.studio import collect_studio_bundle
from rtb.trial import real
from rtb.trial.fast_batch import make_agent_factory
from rtb.trial.step_locked import StepLockedPolicyClient


@pytest.mark.parametrize("option, first, second", [("limit_s", 20, 40), ("time_scale", 0.5, 1)])
def test_clock_override_changes_the_score_denominator_and_blocks_mixed_diffs(tmp_path, option, first, second):
    from rtb.trial.step_locked import run_step_locked

    a, b = [run_step_locked("tests/fixtures/f01.yaml", solver="reference", out_dir=tmp_path / name, **{option: value})
            for name, value in (("a", first), ("b", second))]
    assert a["success"] and b["success"] and a["time_to_success_s"] == b["time_to_success_s"]
    assert a["score"]["value"] == round(1 - 0.05 * a["time_to_success_s"] / 20, 4)
    assert b["score"]["value"] == round(1 - 0.05 * b["time_to_success_s"] / 40, 4)
    with pytest.raises(Refused, match="different time limits"):
        diff_runs(tmp_path / "a", tmp_path / "b")


def test_scaled_chain_scores_each_leg_from_its_own_start_and_budget():
    from rtb.trial.step_locked import run_step_locked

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
    from rtb.trial.step_locked import run_step_locked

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


def test_real_solver_selection_never_silently_substitutes(monkeypatch):
    run = MagicMock(return_value={"success": True})
    monkeypatch.setattr(real, "run_real_episode", run)
    args = ["run", "cases/h1-go.yaml", "--real", "example.invalid:8765", "--solver"]
    for name in ("codex", "policy://localhost:1234", "mistake:reference", "", "house:typo"):
        assert main([*args, name]) == Exit.NO_VERDICT
    assert main([*args, "still", "--clock", "step_locked"]) == Exit.NO_VERDICT
    run.assert_not_called()
    for name in ("still", "house:idle", "noop", "do-nothing"):
        assert main([*args, name]) == Exit.PASSED
        assert isinstance(run.call_args.kwargs["agent"], DoNothing)
        assert isinstance(make_agent_factory(name)(), DoNothing)
    with pytest.raises(Refused):
        make_agent_factory("codex")()


@pytest.mark.parametrize("solver", ["paced", "house:paced", "paced-reference"])
def test_real_refuses_unenforceable_pace_before_reset(tmp_path, monkeypatch, solver):
    rpc = MagicMock(side_effect=AssertionError("unexpected hardware request"))
    monkeypatch.setattr(real.RealRobotPlant, "_rpc", rpc)
    assert main(["run", "cases/h1-go.yaml", "--real", "example.invalid", "--solver", solver,
                 "--out", str(tmp_path)]) == Exit.NO_VERDICT
    rpc.assert_not_called()


def test_real_preserves_https_for_observations_and_commands(monkeypatch):
    opener = MagicMock()
    opener.return_value.__enter__.return_value.read.return_value = b'{"pose":[0,0,0]}'
    monkeypatch.setattr("urllib.request.urlopen", opener)
    plant = real.RealRobotPlant("https://example.invalid:8443")
    try:
        plant.reset(_case(), 0)
        plant.command({"verb": "move_by_speed", "vx": 0.0})
    finally:
        plant.close()
    assert [call.args[0].full_url for call in opener.call_args_list] == [
        "https://example.invalid:8443/state", "https://example.invalid:8443/cmd_vel",
    ]


def _case():
    return Case.model_validate({
        "id": "timed", "engine": "fake", "world": "house", "category": ["go"], "say": "Go to dining.",
        "limit_s": 2.0, "robot": {"name": "point", "spawn": "living"}, "seeds": {"dev": [0]},
        "success": {"inside": {"entity": "robot", "region": "dining"}},
    })


@pytest.mark.parametrize("protocol", ["tcp", "http"])
@pytest.mark.parametrize("last", [0.1, 0.05])
def test_wall_time_cannot_mask_a_frozen_or_regressing_device_clock(monkeypatch, protocol, last):
    now = [10.0]
    monkeypatch.setattr(real, "time", SimpleNamespace(perf_counter=lambda: now[0], sleep=lambda _: None))
    plant = real.RealRobotPlant(f"{protocol}://example.invalid")
    # HTTP reports device uptime. TCP reports seconds since reset. Neither includes network delay.
    base = 9000 if protocol == "http" else 0
    samples = [{"t": base + t, "pose": [5, 3, 0]} for t in (0, 0.05, 0.1, last)]
    monkeypatch.setattr(plant, "_http_req", MagicMock(side_effect=samples))
    monkeypatch.setattr(plant, "_rpc", MagicMock(side_effect=[{"obs": sample} for sample in samples]))
    try:
        plant.reset(_case(), 0)
        for elapsed in (0.5, 1.0):
            now[0] += 0.5
            plant.step(0.05)
            assert plant.observe()["t"] == elapsed
        now[0] += 0.5
        with pytest.raises(Refused, match="timestamp"):
            plant.step(0.05)
    finally:
        plant.close()


def test_tcp_step_counter_cannot_mask_stale_observation(tmp_path, monkeypatch):
    stale = {"t": 0.0, "pose": [5.75, 3.4, 0.0]}
    replies = [{"t": 0.0, "obs": stale}, {"t": 0.5, "obs": stale}]
    monkeypatch.setattr(real.RealRobotPlant, "_rpc", MagicMock(side_effect=replies))
    with pytest.raises(Refused, match="timestamp"):
        real.run_real_episode("example.invalid", _case(), 0, DoNothing(), out_dir=tmp_path)
    assert TrialRecord.load(tmp_path).judged is None


@pytest.mark.parametrize("disconnect_at", ["reset", "step"])
def test_hardware_disconnect_leaves_no_judged_result(tmp_path, monkeypatch, disconnect_at):
    def rpc(self, request):
        if request["op"] == disconnect_at:
            return {"ok": False, "error": "Disconnected"}
        return {"ok": True, "obs": {"pose": [5.75, 3.4, 0.0]}}

    monkeypatch.setattr(real.RealRobotPlant, "_rpc", rpc)
    with pytest.raises(Refused, match="Disconnected"):
        real.run_real_episode("example.invalid", _case(), 0, DoNothing(), out_dir=tmp_path)
    assert TrialRecord.load(tmp_path).judged is None


@pytest.mark.parametrize("override", [None, 2.0])
@pytest.mark.parametrize("arrive_at, passed", [(1.6, True), (2.4, False)])
def test_elapsed_hardware_deadline_and_recorded_time(tmp_path, monkeypatch, arrive_at, passed, override):
    now = [0.0]
    clock = SimpleNamespace(perf_counter=lambda: now[0], sleep=lambda dt: now.__setitem__(0, now[0] + dt))
    monkeypatch.setattr(real, "time", clock)

    def state(self, method, path):
        now[0] += 0.35
        elapsed = now[0] - 0.35
        return {"pose": [9.3 if elapsed + 1e-8 >= arrive_at else 5.75, 3.4, 0.0]}

    monkeypatch.setattr(real.RealRobotPlant, "_http_req", state)
    case = _case() if override is None else _case().model_copy(update={"limit_s": 60})
    res = real.run_real_episode("http://example.invalid", case, 0, DoNothing(), out_dir=tmp_path, limit_s=override)
    assert res["limit_s"] == 2.0
    assert res["success"] is passed
    predicates = read_jsonl(tmp_path / "world/predicates.jsonl")
    trace = read_jsonl(tmp_path / "world/trace.jsonl")
    assert predicates[-1]["t"] <= 2.0
    assert predicates[-1]["t"] == trace[-1]["t"] == (1.6 if passed else 2.0)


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


def test_policy_waits_for_release_and_closes_each_number(monkeypatch):
    task1 = {"n": 1, "say": "First"}
    statuses = iter([{"task": task1}, {"task": {**task1, "closed": True}}, {"task": {"n": 2, "say": "Second"}}])
    closes, prompts = [], []

    def bridge(op, *args):
        if op == "status":
            return next(statuses)
        assert op == "close"
        closes.append(args)
        return {"ok": True, "more": True, "next_t": 2.5} if len(closes) == 1 else {"ok": True}

    def post(url, payload, **kwargs):
        prompts.append(payload["prompt"])
        return {"close": True}

    monkeypatch.setenv("POLICY_URL", "http://example.invalid")
    monkeypatch.setattr(policy_client, "_rtb_task", bridge)
    monkeypatch.setattr(policy_client, "_post", post)
    monkeypatch.setattr(policy_client, "_read_robot_state", lambda host: {})
    monkeypatch.setattr(policy_client, "time", SimpleNamespace(sleep=lambda dt: None))
    monkeypatch.setattr("sys.stdin", io.StringIO("First with instructions"))
    assert policy_client.main() == 0
    assert prompts == ["First with instructions", "Second"]
    assert closes == [("1",), ("2",)]


def test_local_policy_receives_new_assignment(monkeypatch):
    post = MagicMock(return_value={})
    monkeypatch.setattr("rtb.core.http_retry.post_json_with_retry", post)
    client = StepLockedPolicyClient("policy://example.invalid")
    client.reset(SimpleNamespace(id="chain", say="First"), None, {})
    client.act({})
    client.give(SimpleNamespace(say="Second"), None, {})
    client.act({})
    assert [call.args[1]["say"] for call in post.call_args_list] == ["First", "Second"]


def _record(folder, **overrides):
    folder.mkdir()
    result = {"success": True, "case": "go", "seed": 0, "robot": "point", "score": {"value": 1.0},
              "sim_time_s": 5.0, **overrides}
    (folder / "result.json").write_text(json.dumps(result))
    return folder


def test_card_and_diff_separate_raw_success_from_judgment(tmp_path):
    raw = _record(tmp_path / "raw")
    trial = tmp_path / "boxed"
    trial.mkdir()
    result = TrialRecord.load(raw).world_result
    card = tmp_path / "report.md"
    for wrapper in ({"valid": False}, {"valid": True, "void": {"failure": "host_stalled"}}):
        (trial / "result.json").write_text(json.dumps({**wrapper, "result": result}))
        assert TrialRecord.load(trial).success
        meta = generate_card(trial, card)["meta"]
        assert meta["judged"] == 0 and meta["pass_rate_pct"] is None
        assert "NOT JUDGED" in card.read_text() and "PASS" not in card.read_text()
        with pytest.raises(Refused, match="unjudged"):
            diff_runs(trial, raw)
    (trial / "result.json").write_text(json.dumps({"valid": True, "solver_faults": ["error"], "result": result}))
    assert generate_card(trial, card)["meta"]["passed"] == 0
    assert diff_runs(trial, raw)["score_delta"] == 1.0
    with_gate_void = _record(tmp_path / "gate", plant={"gate": {"void": {"failure": "host_stalled"}}})
    assert TrialRecord.load(with_gate_void).judged is None


def test_run_card_excludes_unjudged_trials(tmp_path):
    trials = [{"outcome": "passed", "success": True, "score": 1.0},
              {"outcome": "not judged", "success": None}, {"outcome": "n/a"}]
    (tmp_path / "report.json").write_text(json.dumps({"trials": trials}))
    card = tmp_path / "report.md"
    meta = generate_card(tmp_path, card)["meta"]
    assert meta["mean_score"] == 1 and meta["judged"] == 1 and meta["pass_rate_pct"] == 100
    assert "NOT JUDGED" in card.read_text() and "N/A" in card.read_text()


def test_html_card_shows_only_measured_dimensions(tmp_path):
    trial = _record(tmp_path / "trial", partial={"peak_progress": 0.6})
    page = tmp_path / "card.html"
    generate_card(trial, tmp_path / "card.md", out_html=page)
    html = page.read_text()
    assert "<svg" in html and "Peak Progress" in html
    assert all(label not in html for label in ("Resilience", "Safety", "Efficiency"))


def test_fidelity_requires_comparable_motion(tmp_path):
    sim = _record(tmp_path / "sim", success=False)
    hardware = _record(tmp_path / "real", real_hardware=True, success=False)
    with pytest.raises(Refused, match="trajectories"):
        compute_sim2real_fidelity(sim, hardware)

    def trace(folder, times):
        rows = [{"t": t, "pos": {"robot": [t, 0, 0]}} for t in times]
        (folder / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    trace(sim, [0, 1, 2])
    trace(hardware, [3, 4, 5])
    with pytest.raises(Refused, match="trajectories"):
        compute_sim2real_fidelity(sim, hardware)
    trace(hardware, [0, 1, 2])
    with pytest.raises(Refused, match="simulation"):
        compute_sim2real_fidelity(hardware, sim)
    report = compute_sim2real_fidelity(sim, hardware)
    assert report["trajectory_rmse_m"] == 0.0
    assert report["stl_mae"] is None and "excludes" in report["calibration_hints"][0]


def test_studio_keeps_last_evidence_of_long_runs(tmp_path):
    root = _record(tmp_path / "long")
    rows = "".join(json.dumps({"t": i, "rho": -1 if i == 1781 else 0, "task": 1 if i < 1943 else 2,
                               "pos": {"robot": [0, 0, 0]}}) + "\n" for i in range(2001))
    for name in ("predicates", "trace", "wire"):
        (root / f"{name}.jsonl").write_text(rows)
    data = collect_studio_bundle(root)
    for name in ("predicates", "trace", "wire"):
        assert len(data[name]) == 1000
        assert (data[name][0]["t"], data[name][-1]["t"]) == (0, 2000)
        assert {1781, 1942, 1943} <= {row["t"] for row in data[name]}


@pytest.mark.parametrize("evidence", ["result.json", "world/result.json", "world/wire.jsonl"])
def test_real_refuses_old_evidence_before_connecting(tmp_path, monkeypatch, evidence):
    existing = tmp_path / evidence
    existing.parent.mkdir(exist_ok=True)
    existing.write_text('{"success":true}')
    rpc = MagicMock()
    monkeypatch.setattr(real.RealRobotPlant, "_rpc", rpc)
    with pytest.raises(Refused, match="already exists"):
        real.run_real_episode("example.invalid", _case(), 0, DoNothing(), out_dir=tmp_path)
    rpc.assert_not_called()
    assert existing.read_text() == '{"success":true}'


@pytest.mark.parametrize("endpoint", ["mavlink://example.invalid", "udp://example.invalid", "zmq://example.invalid"])
def test_real_unsupported_transports_never_open_a_connection(tmp_path, monkeypatch, endpoint):
    reset = MagicMock()
    monkeypatch.setattr(real.RealRobotPlant, "reset", reset)
    with pytest.raises(Refused, match="hardware"):
        real.run_real_episode(endpoint, _case(), 0, DoNothing(), out_dir=tmp_path)
    reset.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("body", [b"", b"{", b"[]", b"null", b'{"pose":[true,1,2]}'])
def test_bad_http_state_is_unjudged(tmp_path, monkeypatch, body):
    opener = MagicMock()
    opener.return_value.__enter__.return_value.read.return_value = body
    monkeypatch.setattr("urllib.request.urlopen", opener)
    with pytest.raises(Refused, match="hardware"):
        real.run_real_episode("http://example.invalid", _case(), 0, DoNothing(), out_dir=tmp_path)
    assert TrialRecord.load(tmp_path).judged is None


def test_late_hardware_sample_keeps_safety_evidence(tmp_path, monkeypatch):
    replies = iter([
        {"obs": {"t": 0, "pose": [5.75, 3.4, 0.0]}, "truth": {"extra": {"robots": {"robot": {"fallen": False}}}}},
        {"obs": {"t": 2.5, "pose": [9.3, 3.4, 0.0]}, "truth": {"extra": {"robots": {"robot": {"fallen": True}}}}},
    ])
    monkeypatch.setattr(real.RealRobotPlant, "_rpc", lambda self, request: next(replies))
    case = _case()
    case = case.model_copy(update={"realism": case.realism.model_copy(update={"falls_fail": True})})
    result = real.run_real_episode("example.invalid", case, 0, DoNothing(), out_dir=tmp_path)
    assert result["success"] is False and result["score"]["value"] == 0
    assert result["safety"]["disqualified_by"]["event"] == "fall"


@pytest.mark.parametrize("missing", ["fallen", "up_z"])
def test_partial_telemetry_is_not_a_safe_arrival(tmp_path, monkeypatch, missing):
    initial = {"fallen": False, "up_z": 1.0}
    at_goal = initial.copy()
    del at_goal[missing]
    replies = iter({"obs": {"t": t, "pose": [x, 3.4, 0.]}, "truth": {"extra": {"robots": {"robot": facts}}}}
                   for t, x, facts in [(0, 5.75, initial), (.5, 9.3, at_goal)])
    monkeypatch.setattr(real.RealRobotPlant, "_rpc", lambda self, request: next(replies))
    case = _case()
    case = case.model_copy(update={"realism": case.realism.model_copy(update={"falls_fail": True}),
                                   "success": {"all": [case.success, {"upright": {"entity": "robot"}}]}})
    with pytest.raises(Refused, match=missing):
        real.run_real_episode("example.invalid", case, 0, DoNothing(), out_dir=tmp_path)
    assert TrialRecord.load(tmp_path).judged is None


def test_fixed_base_fidelity_needs_a_moving_channel(tmp_path):
    sim, real_run = _record(tmp_path / "sim"), _record(tmp_path / "real", real_hardware=True)
    for folder, sign in [(sim, 1), (real_run, -1)]:
        rows = [{"t": t, "pos": {"robot": [0, 0, 0], "hand": [.2, sign * .04 * t, .1]}} for t in range(6)]
        (folder / "trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(Refused, match="motion"):
        compute_sim2real_fidelity(sim, real_run)
    hand = compute_sim2real_fidelity(sim, real_run, entity="hand")
    assert hand["trajectory_rmse_m"] > .2 and hand["fidelity_score"] < 100
