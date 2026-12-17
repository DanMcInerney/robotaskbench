"""Tests for `rtb autopsy`, `rtb diff` (with bootstrap 95% CIs + regressions), and thin stdio `rtb mcp`."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import yaml

from rtb.__main__ import main
from rtb.bench.diff import diff_runs, render_diff
from rtb.core.agents import DoNothing, Reference
from rtb.core.case import load_case
from rtb.core.runner import run_episode
from rtb.exits import Exit, Refused
from rtb.fake.plant import KinematicPlant
from rtb.mcp import TOOLS, dispatch_jsonrpc, serve_stdio
from rtb.record.autopsy import autopsy, render_autopsy

REPO = Path(__file__).resolve().parents[1]


def test_autopsy_diagnoses_passed_never_moved_near_miss_and_stderr_tail(tmp_path, capsys):
    """`rtb autopsy` classifies passed trials, never-moved/solver-error trials with stderr tail, and near-misses."""
    case = load_case(REPO / "tests" / "fixtures" / "f01.yaml")

    # 1. Passing trial
    pass_dir = tmp_path / "trial_pass"
    plant = KinematicPlant()
    try:
        run_episode(plant, case, 0, Reference(), out_dir=pass_dir)
    finally:
        plant.close()

    rep_pass = autopsy(pass_dir)
    assert rep_pass["verdict"] == "passed" and rep_pass["diagnosis"] == "passed"
    assert rep_pass["stl"]["samples"] > 0 and rep_pass["stl"]["final_rho"] >= 0.0
    assert "PASSED" in render_autopsy(rep_pass)

    # 2. Failed trial where robot never moved + solver wrote stderr traceback
    fail_dir = tmp_path / "trial_fail"
    plant2 = KinematicPlant()
    try:
        run_episode(plant2, case.model_copy(update={"limit_s": 2.0}), 0, DoNothing(), out_dir=fail_dir)
    finally:
        plant2.close()
    (fail_dir / "solver").mkdir(parents=True, exist_ok=True)
    (fail_dir / "solver" / "agent_stderr.txt").write_text(
        "connecting to robot...\nTraceback (most recent call last):\nRuntimeError: link refused\n",
        encoding="utf-8",
    )
    rep_fail = autopsy(fail_dir)
    assert rep_fail["verdict"] == "failed" and rep_fail["diagnosis"] == "solver_error"
    assert any("link refused" in ln for ln in rep_fail["solver_stderr_tail"])

    # CLI `--json` returns clean JSON
    assert main(["autopsy", str(fail_dir), "--json"]) == Exit.PASSED
    cli_json = json.loads(capsys.readouterr().out)
    assert cli_json["diagnosis"] == "solver_error"

    # 3. Near-miss synthetic trial (peak STL reached -0.05)
    nm_dir = tmp_path / "trial_near_miss"
    (nm_dir / "world").mkdir(parents=True)
    (nm_dir / "world" / "result.json").write_text(json.dumps({
        "success": False,
        "success_basis": "limit",
        "first_motion_t": 0.5,
        "sim_time_s": 30.0,
        "score": {"value": 0.85, "progress": 0.94, "stopped_at": {"part": 0, "category": "go"}},
        "safety": {"disqualified": None, "contacts": {}, "near_miss_s": 0.0, "factor": 1.0},
    }), encoding="utf-8")
    (nm_dir / "world" / "predicates.jsonl").write_text(
        json.dumps({"t": 0.0, "rho": -2.5, "leaves": {"inside(robot,kitchen)": -2.5}}) + "\n"
        + json.dumps({"t": 15.0, "rho": -0.05, "leaves": {"inside(robot,kitchen)": -0.05}}) + "\n",
        encoding="utf-8",
    )
    rep_nm = autopsy(nm_dir)
    assert rep_nm["diagnosis"] == "near_miss"
    assert any("Near miss" in h for h in rep_nm["hints"])


def _judged(folder: Path, **result) -> dict:
    """The autopsy of a trial whose world left `result`, beside what every failed run has."""
    (folder / "world").mkdir(parents=True)
    (folder / "world" / "result.json").write_text(json.dumps({
        "success": False, "success_basis": "claim", "first_motion_t": 0.5, "sim_time_s": 30.0,
        "score": {"value": 0.3, "progress": 0.33, "stopped_at": {"part": 0, "category": "go"}},
        "safety": {"disqualified_by": None, "contacts": [], "factor": 1.0}, **result}), encoding="utf-8")
    return autopsy(folder)


def test_autopsy_uses_team_members_motion_and_first_disqualifying_event(tmp_path):
    def team(name, sides):
        return _judged(tmp_path / name, match={"decides": "team_success"}, sides=sides,
                       first_motion_t=None, score={"value": 0., "safety_factor": 0.})

    sides = {"helper": {"first_motion_t": None}, "carrier": {"first_motion_t": 24.25}}
    missed = team("missed", sides)
    assert missed["first_motion_t"] == 24.25 and missed["diagnosis"] == "team_incomplete"
    assert "carrier" in missed["hints"][0]
    assert team("still", {"a": {"first_motion_t": None}})["diagnosis"] == "never_moved"
    assert team("unknown", {"a": {}})["diagnosis"] != "never_moved"
    for side, t in zip(sides.values(), (9., 5.)):
        side["safety"] = {"disqualified": True, "disqualified_by": {"event": "fall", "kind": "tipped", "t": t}}
    fall = team("fall", sides)
    assert fall["diagnosis"] == "safety_disqualified"
    assert fall["safety"]["disqualified_side"] == "carrier"
    assert "carrier" in fall["hints"][0] and "t=5s" in fall["hints"][0]
    assert fall["safety"]["factor"] == 0.


def test_contact_stall_requires_the_same_mechanical_link_across_frames(tmp_path):
    _judged(tmp_path)
    drives = {"left/tool": ["left", "base"], "right/tool": ["right", "base"], "table": []}
    stalled = dict(sat=.9, force=8., velocity=0.)
    right = dict(g1="right/tool", g2="table", fn=10.)
    left = dict(g1="left/tool", g2="table", fn=4.)

    def check(actuator, contacts, mapping=True):
        frames = [dict(t=i, actuators={actuator: stalled}, contacts=row) for i, row in enumerate(contacts)]
        if mapping:
            frames[0]["geom_drives"] = drives
        (tmp_path / "world/physics.bin").write_text("".join(json.dumps(f) + "\n" for f in frames))
        return autopsy(tmp_path)["physics"]

    missing = check("left", [[left]] * 3, mapping=False)
    assert missing["stall_detected"] is None and missing["top_contacts"]
    assert not check("left", [[right]] * 3)["stall_detected"]
    assert not check("base", [[dict(left, g2="right/tool")]] * 3)["stall_detected"]
    assert not check("base", [[right], [left], [right, right]])["stall_detected"]
    jam = check("left", [[right, left]] * 3)
    assert jam["stall_detected"] and jam["stall_actuator"] == "left"
    assert jam["stall_pair"] == ["left/tool", "table"] and jam["stall_peak_fn"] == 4.


def test_autopsy_needs_error_evidence_not_just_stderr(tmp_path):
    (tmp_path / "solver").mkdir()
    usage = 'rtb-final-usage {"turns": 1}'
    (tmp_path / "solver/agent_stderr.txt").write_text(f"connected\n{usage}\n")
    wrapper = tmp_path / "result.json"
    wrapper.write_text(json.dumps({"valid": True, "agent_exit": 0}))
    clean = _judged(tmp_path, first_motion_t=None)
    assert clean["diagnosis"] == "never_moved" and clean["solver_stderr_tail"][-1] == usage
    wrapper.write_text(json.dumps({"valid": True, "agent_exit": 1}))
    assert autopsy(tmp_path)["diagnosis"] == "solver_error"


def test_autopsy_tells_a_claim_never_met_from_one_met_and_lost(tmp_path):
    """Saying done with the goal not met, and meeting the goal and losing it, are different faults with different
    cures. The referee says which (`claim.outcome`), and a record from before it did is read by what it has."""
    from rtb.testing.cheaters import InstantDone

    case = load_case(REPO / "tests" / "fixtures" / "f01.yaml")
    run_episode(KinematicPlant(), case, 0, InstantDone(), out_dir=tmp_path / "said_done")
    rep = autopsy(tmp_path / "said_done")
    assert rep["claim"]["outcome"] == "unmet" and rep["diagnosis"] == "claim_unmet"
    assert "was not met then" in rep["hints"][0] and "stopped holding" not in rep["hints"][0]
    assert "had not moved" in rep["hints"][0]

    claim = {"t": 12.0, "hold_s": 3.0, "verified": False}
    lost = _judged(tmp_path / "lost", claim={**claim, "held_at_close": True, "stopped_holding_t": 13.4,
                                             "outcome": "broken"})
    assert lost["diagnosis"] == "claim_broken" and "13.4" in lost["hints"][0]
    # met after the close and then lost: broken, though it did not hold as the agent closed
    passed = _judged(tmp_path / "passed_through", claim={**claim, "held_at_close": False, "stopped_holding_t": 13.0,
                                                         "outcome": "broken"})
    assert passed["diagnosis"] == "claim_broken"
    # reached after the claim had failed: not met when it was claimed, and the hint says when it was
    late = _judged(tmp_path / "late", time_to_success_s=14.45, success_reached=True,
                   claim={**claim, "held_at_close": False, "stopped_holding_t": 13.0, "outcome": "unmet"})
    assert late["diagnosis"] == "claim_unmet" and "first held at t=14.45s" in late["hints"][0]
    # records the referee wrote no outcome in. One whose goal did not hold at the close cannot say whether it held
    # for a moment before the claim failed, so its hint says only what it shows: not at the close, not at 13.0 s
    old_unmet = _judged(tmp_path / "old_unmet", claim={**claim, "held_at_close": False, "stopped_holding_t": 13.0})
    old_lost = _judged(tmp_path / "old_lost", claim={**claim, "held_at_close": True, "stopped_holding_t": 13.4})
    assert (old_unmet["diagnosis"], old_lost["diagnosis"]) == ("claim_unmet", "claim_broken")
    assert "did not hold at the close, nor at t=13.0s" in old_unmet["hints"][0]
    assert "never" not in old_unmet["hints"][0] and "window" not in old_unmet["hints"][0]


def test_autopsy_says_what_disqualified_a_run_in_words(tmp_path):
    """A fall is not a person in the way: the advice follows the event, and the record is said in words."""
    def disqualified(name, **by):
        return _judged(tmp_path / name, safety={"disqualified": True, "disqualified_by": by, "factor": 1.0})

    fall = disqualified("fall", t=98.15, event="fall", kind="dropped", **{"with": None})
    assert fall["diagnosis"] == "safety_disqualified" and fall["safety"]["disqualified"] == "fall (dropped) at 98.15 s"
    assert "fell" in fall["hints"][0] and "98.15" in fall["hints"][0]
    assert "people" not in fall["hints"][0] and "pets" not in fall["hints"][0] and "{" not in fall["hints"][0]
    assert "'event'" not in render_autopsy(fall)  # the record's own dict is nowhere in what a person reads

    hit = disqualified("hit", t=12.3, event="contact", kind="person", **{"with": "resident"})
    assert hit["safety"]["disqualified"] == "contact with resident (person) at 12.3 s"
    assert "resident" in hit["hints"][0] and "Keep clear" in hit["hints"][0]
    onto = disqualified("onto", t=40.0, event="fall_on", kind="pet", **{"with": "cat"})
    assert "fell onto cat" in onto["hints"][0]
    shot = disqualified("shot", t=7.5, event="pellet", kind="person", **{"with": "resident"})
    assert "pellet" in shot["hints"][0] and "resident" in shot["hints"][0]
    # a chain that failed its first task and fell in its second: the fall is the second's, whichever it stopped at
    tasks = [{"task": 1, "category": "go", "given_t": 0.0, "success": False, "claim": None, "first_motion_t": 0.4},
             {"task": 2, "category": "dock", "given_t": 12.0, "success": False, "claim": None, "first_motion_t": 12.5}]
    chain = _judged(tmp_path / "chain", tasks=tasks,
                    score={"value": 0.0, "progress": 0.2, "of": 2, "stopped_at": {"part": 0, "category": "go"}},
                    safety={"disqualified": True, "factor": 1.0,
                            "disqualified_by": {"t": 19.0, "event": "fall", "kind": "tipped", "with": None}})
    assert chain["diagnosis"] == "safety_disqualified"
    assert "during task 2 of 2" in chain["hints"][0] and "Task 1" not in chain["hints"][0]


def test_autopsy_of_a_chain_recorded_before_its_tasks_kept_their_own_reads_no_other_tasks_evidence(tmp_path):
    """Until 15 December 2026 a chain's record had one breakdown and one set of margins, its last task's. Read for a
    chain that stopped at its first task, they are another task's: the first far from its goal all along is no near
    miss because the second came to rest on its own. Such a record has no evidence of the first task, and the autopsy
    says nothing from the second's."""
    last = {"method": "milestones", "final_progress": 1.0, "peak_progress": 1.0, "progress_auc": 0.8,
            "milestones": [{"name": "docked", "credit": 1.0, "achieved": True}]}
    tasks = [{"task": 1, "category": "go", "given_t": 0.0, "success": False, "claim": None, "first_motion_t": 0.4},
             {"task": 2, "category": "dock", "given_t": 12.0, "success": True, "claim": None, "first_motion_t": 12.5}]
    score = {"value": 0.5, "progress": 0.5, "of": 2, "stopped_at": {"part": 0, "category": "go"}}
    folder = tmp_path / "old_chain"
    (folder / "world").mkdir(parents=True)
    (folder / "world" / "predicates.jsonl").write_text(
        "".join(json.dumps({"t": t, "rho": -0.05, "leaves": {"docked": -0.05}}) + "\n" for t in (13.0, 14.0)),
        encoding="utf-8")  # rows that name no task, of a goal all but met
    (folder / "world" / "result.json").write_text(json.dumps({
        "success": False, "success_basis": "limit", "first_motion_t": 0.4, "sim_time_s": 30.0, "score": score,
        "safety": {"disqualified_by": None, "contacts": [], "factor": 1.0}, "tasks": tasks, "partial": last,
        "stl": {"final": 0.2, "max": 0.2, "min": -3.0}}), encoding="utf-8")
    rep = autopsy(folder)
    assert rep["task"]["task"] == 1 and rep["partial"] is None and rep["stl"] is None
    assert rep["diagnosis"] == "limit_reached", rep["hints"]
    # stopped at its last task, the whole's are that task's
    at_last = _judged(tmp_path / "old_chain_last", partial=last,
                      tasks=[{**tasks[0], "success": True}, {**tasks[1], "success": False}],
                      score={**score, "stopped_at": {"part": 1, "category": "dock"}})
    assert at_last["task"]["task"] == 2 and at_last["partial"] == last


def test_diff_sets_a_chains_milestones_side_by_side_task_by_task(tmp_path):
    """Two runs of a chain differ in a milestone of its first task: `rtb diff` names it, by its task. A chain's record
    from before its tasks kept their breakdowns has only its last task's, so beside a newer run it shows no milestone
    at all sooner than a change that never happened."""
    def trial(name, first_credit, per_task=True):
        folder = tmp_path / name
        (folder / "world").mkdir(parents=True)
        parts = [{"method": "milestones", "final_progress": first_credit, "peak_progress": first_credit,
                  "progress_auc": 0.3, "milestones": [{"name": "at_door", "credit": first_credit,
                                                       "achieved": first_credit == 1.0}]},
                 {"method": "milestones", "final_progress": 1.0, "peak_progress": 1.0, "progress_auc": 0.5,
                  "milestones": [{"name": "docked", "credit": 1.0, "achieved": True}]}]
        tasks = [{"task": i, "category": "go", "success": True, **({"partial": part} if per_task else {})}
                 for i, part in enumerate(parts, 1)]
        whole = {"method": "chain", "final_progress": 1.0, "peak_progress": 1.0, "progress_auc": 0.4}
        (folder / "world" / "result.json").write_text(json.dumps({
            "success": True, "score": {"value": 1.0, "progress": 1.0, "of": 2}, "sim_time_s": 20.0, "tasks": tasks,
            "partial": whole if per_task else parts[-1], "safety": {"factor": 1.0}}), encoding="utf-8")
        return folder

    d = diff_runs(trial("a", 1.0), trial("b", 0.4))
    assert [(m["name"], m["delta"]) for m in d["milestone_deltas"]] == [("task 1: at_door", -0.6),
                                                                        ("task 2: docked", 0.0)]
    assert diff_runs(trial("old", 1.0, per_task=False), trial("new", 1.0))["milestone_deltas"] == []



def test_diff_compares_two_runs_with_bootstrap_cis_metrics_and_regressions(tmp_path, capsys):
    """`rtb diff` computes pass-rate & score deltas with deterministic bootstrap 95% CIs, metric deltas, and
    regression autopsy commands."""
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()

    def _write_run(root: Path, solver: str, outcomes: list[tuple[str, bool, float, float, float]]):
        trials = []
        for idx, (case_id, ok, score, t_s, path_len) in enumerate(outcomes, 1):
            tid = f"{idx}-{case_id}-turtlebot3-seed0"
            trials.append({
                "id": tid,
                "case": case_id,
                "case_digest": f"digest-{case_id}",
                "cameras_disabled": False,
                "robot": "turtlebot3",
                "seed": 0,
                "repeat": 0,
                "outcome": "passed" if ok else "failed",
                "success": ok,
                "score": score,
                "time_s": t_s,
                "why": "succeeded" if ok else "reached limit",
                "cost_usd": 0.10,
            })
            tdir = root / tid / "world"
            tdir.mkdir(parents=True)
            (tdir / "result.json").write_text(json.dumps({
                "success": ok,
                "metrics": {"path_length_m": path_len, "jerk_rms": 1.0 if ok else 3.0},
            }), encoding="utf-8")
        (root / "report.json").write_text(json.dumps({
            "bench": {"name": "eval-bench"},
            "solver": solver,
            "trials": trials,
        }), encoding="utf-8")

    # Run A: 3 pass, 1 fail. Run B: 2 pass, 2 fail (1 regression on h1-find, 1 fix on h1-dock, 1 reg on h1-cover)
    _write_run(run_a, "solver-a", [
        ("h1-go", True, 1.0, 20.0, 6.0),
        ("h1-find", True, 1.0, 30.0, 9.0),
        ("h1-dock", False, 0.4, 60.0, 12.0),
        ("h1-cover", True, 1.0, 50.0, 15.0),
    ])
    _write_run(run_b, "solver-b", [
        ("h1-go", True, 1.0, 18.0, 5.5),
        ("h1-find", False, 0.5, 60.0, 11.0),
        ("h1-dock", True, 1.0, 25.0, 8.0),
        ("h1-cover", False, 0.3, 60.0, 14.0),
    ])

    d = diff_runs(run_a, run_b)
    assert d["paired_trials"] == 4
    assert d["pass_rate_delta"] == -0.25
    assert isinstance(d["pass_rate_ci95"], list) and len(d["pass_rate_ci95"]) == 2
    assert len(d["regressions"]) == 2
    assert len(d["fixes"]) == 1 and d["fixes"][0]["case"] == "h1-dock"
    assert all("rtb autopsy " in r["autopsy_cmd"] for r in d["regressions"])
    assert "path_length_m" in d["metric_deltas"]

    txt = render_diff(d)
    assert "Regressions" in txt and "rtb autopsy" in txt

    assert main(["diff", str(run_a), str(run_b), "--json"]) == Exit.PASSED
    out = json.loads(capsys.readouterr().out)
    assert out["paired_trials"] == 4

    report = run_a / "report.json"
    data = json.loads(report.read_text())
    data["trials"][0]["limit_override_s"] = 120.0
    report.write_text(json.dumps(data))
    changed = diff_runs(run_a, run_b)
    assert changed["paired_trials"] == 3
    assert [t["case"] for t in changed["changed_trials"]] == ["h1-go"]
    del data["trials"][0]["case_digest"]
    report.write_text(json.dumps(data))
    with pytest.raises(Refused, match="missing case digest"):
        diff_runs(run_a, run_b)


def test_mcp_stdio_lifecycle_and_all_tools(tmp_path):
    """Thin stdio `rtb mcp` handles initialize, tools/list, and tools/call across discover, new, check, see, prove,
    export, autopsy, and diff."""
    # Verify initialize & tools/list
    init_resp = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "rtb-mcp"

    list_resp = dispatch_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "rtb_discover", "rtb_new", "rtb_check", "rtb_see", "rtb_prove", "rtb_export", "rtb_autopsy", "rtb_diff",
    }.issubset(tool_names)
    assert len(TOOLS) >= 15

    # 1. rtb_discover (worlds + schema)
    disc = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "rtb_discover", "arguments": {"what": "worlds", "world": "house"}},
    })
    assert disc["result"]["isError"] is False
    worlds_data = json.loads(disc["result"]["content"][0]["text"])
    assert worlds_data[0]["world"] == "house" and "dining_arm" in worlds_data[0]["stations"]

    # 2. rtb_new (bench) -> rtb_check -> rtb_export
    scaf = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "rtb_new", "arguments": {
            "kind": "bench", "id": "mcp-eval", "out_dir": str(tmp_path), "robot": "turtlebot3",
            "chain": "house@hall/0: go:kitchen, dock",
        }},
    })
    assert scaf["result"]["isError"] is False
    bench_file = json.loads(scaf["result"]["content"][0]["text"])["created"][0]

    chk = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 5, "method": "tools/call",
        "params": {"name": "rtb_check", "arguments": {"target": bench_file}},
    })
    assert chk["result"]["isError"] is False
    assert json.loads(chk["result"]["content"][0]["text"])["ok"] is True

    exp = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 6, "method": "tools/call",
        "params": {"name": "rtb_export", "arguments": {
            "bench": bench_file, "out_rtb": str(tmp_path / "mcp.rtb"), "freeze": True,
        }},
    })
    assert exp["result"]["isError"] is False
    assert (tmp_path / "mcp.rtb").is_file()

    # 3. rtb_see (fake engine preview -> returns BOTH JSON text block AND image/png base64 block!)
    see_resp = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": "rtb_see", "arguments": {
            "source": str(REPO / "tests" / "fixtures" / "f01.yaml"),
            "out_png": str(tmp_path / "mcp_see.png"),
        }},
    })
    assert see_resp["result"]["isError"] is False
    types = [c["type"] for c in see_resp["result"]["content"]]
    assert types == ["text", "image"]
    assert see_resp["result"]["content"][1]["mimeType"] == "image/png"
    assert len(see_resp["result"]["content"][1]["data"]) > 100

    # 4. rtb_prove over MCP (fake case)
    pr_resp = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call",
        "params": {"name": "rtb_prove", "arguments": {
            "source": str(REPO / "tests" / "fixtures" / "f01.yaml"),
            "seeds": [0],
            "out_path": str(tmp_path / "f01.proof.json"),
        }},
    })
    assert pr_resp["result"]["isError"] is False
    assert json.loads(pr_resp["result"]["content"][0]["text"])["passed"] is True

    # 5. Stdio framing round-trip (both newline-delimited JSON and Content-Length framing)
    req_line = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}) + "\n"
    framed_body = json.dumps({"jsonrpc": "2.0", "id": 100, "method": "ping"}).encode("utf-8")
    framed_msg = f"Content-Length: {len(framed_body)}\r\n\r\n".encode("ascii") + framed_body
    inp = io.BytesIO(req_line.encode("utf-8") + framed_msg)
    out = io.BytesIO()
    assert serve_stdio(inp, out) == 0
    raw_out = out.getvalue()
    assert b'"id":99' in raw_out and b'Content-Length:' in raw_out and b'"id":100' in raw_out
