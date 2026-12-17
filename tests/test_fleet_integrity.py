"""A live run counts only its own real-time trials, including after a restart."""

import json
import shutil
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from rtb.__main__ import main
from rtb.bench import http_worker, report, wire
from rtb.bench.bench import Planned, of
from rtb.bench.machine import Machine, Unfit
from rtb.bench.queue import Skipped
from rtb.bench.run import Run
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.exits import Refused


def _run(folder, *, case="h1-go", solver="house:idle", resume=False):
    bench = of({"name": "integrity", "robots": ["turtlebot3"], "trials": [{"case": case, "seeds": [0]}]})
    return Run(bench, solver=solver, on=["here"], out=folder, resume=resume, say=lambda _: None)


def test_mixed_suite_keeps_unsupported_rosters_unjudged(tmp_path):
    team = tmp_path / "shared.yaml"
    spec = yaml.safe_load(Path("suites/standard/cases/task-33-team-dexi-home-retrieve.yaml").read_bytes())
    team.write_text(yaml.safe_dump({**spec, "topology": "per_team"}))
    bench = of({"name": "mixed", "trials": [{"case": str(team), "seeds": [0]}, {"case": "h1-go", "seeds": [0]}]})
    run = Run(bench, solver="house:idle", on=["here"], out=tmp_path / "run")
    (roster, skipped), (solo, _) = run.queue.each()
    assert isinstance(skipped, Skipped) and "roster" in skipped.why
    assert not roster.match and roster.roster == ("dexi3", "lekiwi")
    assert Planned.of(roster.said()) == roster
    assert run.plan_for_machines()["robots"] == [solo.robot]
    missing = report.trial_row(roster.said(), "skipped", None, skipped.why)
    passed = report.trial_row(solo.said(), "done", {"valid": True, "result": {"success": True}})
    assert report.verdict([missing, passed], 1.0)[0] is None
    failed = report.trial_row(roster.said(), "done", {"valid": True, "result": {"success": False}})
    assert report.verdict([failed], 1.0)[0] is False


@pytest.mark.parametrize("competing", [False, True])
def test_worker_plans_and_plays_the_named_robots_and_scores_the_right_goal(tmp_path, monkeypatch, competing):
    from rtb.trial import play

    case = tmp_path / "group.yaml"
    roster = [{"id": name, "robot": "lekiwi", "spawn": spot}
              for name, spot in (("robot", "hall"), ("helper", "living"), ("porter", "kitchen"))]
    if competing:
        for spec in roster:
            spec["success"] = {"inside": {"entity": spec["id"], "region": "study"}}
    roster.append({"id": "visitor", "robot": "microduck", "role": "scripted", "spawn": "study",
                   "script": {"goal": "hall"}})
    case.write_text(yaml.safe_dump({
        "id": "group", "engine": "mujoco", "world": "house", "roster": roster,
        "say": "Head to the study.", "category": ["go"], "limit_s": 60, "seeds": {"dev": [0]},
        **({} if competing else {"success": {"inside": {"entity": "robot", "region": "study"}}}),
    }))
    run = _run(tmp_path / "run", case=str(case), solver={"name": "pilot", "command": ["solve"]})
    [trial] = run.planned
    assert not trial.na and not trial.worker_limitation and trial.match == competing
    assert Planned.of(trial.said()) == trial
    worker = Machine("unused", into=tmp_path / "worker")
    worker.plan, worker.solver = run.plan_for_machines(), run.solver
    assert worker.plan["robots"] == ["lekiwi", "microduck"]
    active = {"robot", "helper", "porter"}
    assert set(worker._trial(trial, tmp_path).boxed) == active
    monkeypatch.setattr(play, "play_match", lambda path, seed, players, folder, **kw: players)
    players = worker._played(SimpleNamespace(trial=trial, folder=tmp_path, try_=1))
    assert players == dict.fromkeys(active, run.solver)
    sides = {name: {"player": "pilot"} for name in active}
    record = {"match": competing, "roster": list(trial.roster), "sides": sides}
    incomplete = {"valid": True, **record, "result": {"success": True, "sides": {"robot": {}}}}
    assert "roster" in run._ineligible(trial, incomplete)
    result = {"outcome": "helper" if competing else "team",
              "sides": {name: {"cost": {"source": "reported", "usd": 0.25}} for name in active}}
    judged = {**record, "valid": True, "result": {**result, "success": True}}
    if competing:
        for bad in (1.1, "fast", True):
            assert "invalid winner score" in run._ineligible(trial, {**judged, "result": {**result, "winner_score": bad}})
        result["winner_score"] = 0.98
    for conflict, why in (({"valid": False}, "invalid result"), ({"robot": "microduck"}, "different robot")):
        for block in (judged, judged["result"]):
            with monkeypatch.context() as patch:
                patch.setitem(block["sides"], "helper", {**block["sides"]["helper"], **conflict})
                assert why in run._ineligible(trial, judged)
    summary = _complete(run, record=record, result=result)
    assert summary["spent_usd"] == 0.75
    if competing:
        assert summary["matches"][0]["trials"][0]["winner"] == "helper" and not summary["lone"]
        assert summary["matches"][0]["trials"][0]["winner_score"] == 0.98
    else:
        from rtb.bench.check import Checked

        assert summary["lone"][0]["succeeded"] == 1 and not summary["matches"]
        run_result = SimpleNamespace(trials=summary["trials"], records={trial.id: {
            "seed": 0, "result": {"sides": {name: {"held_when_given": True} for name in active}},
        }})
        assert Checked(run.bench, (trial,), run_result).no_task == [f"{trial.id} (seed 0, task 1)"]


def test_arena_report_credits_the_winning_team_and_leaves_unknown_participants_unattributed(tmp_path):
    case = tmp_path / "relay.yaml"
    case.write_text(yaml.safe_dump({
        "id": "relay", "engine": "mujoco", "world": "house", "say": "Race to the study.",
        "roster": [{"id": name, "robot": "lekiwi", "spawn": spot, "team": team}
                   for name, spot, team in (("one", "hall", "red"), ("two", "living", "red"),
                                            ("three", "kitchen", "blue"))],
        "arena": {"template": "relay", "stages": [{"entity": e, "target": "study"} for e in ("one", "two", "three")]},
        "category": ["go"], "limit_s": 60, "seeds": {"dev": [0]},
    }))
    [trial] = _run(tmp_path / "run", case=str(case)).planned
    assert Planned.of(trial.said()) == trial

    def tally(winner):
        record = {"valid": True, "match": True, "result": {"outcome": winner}}
        row = report.trial_row(trial.said(), "done", record)
        return report.build({}, [row], {}, 1.0)["matches"][0]["by_player"]

    assert tally("red") == {"solver": {"won": 2, "lost": 1, "drew": 0}}
    assert tally("three") == {"solver": {"won": 1, "lost": 2, "drew": 0}}
    assert tally("draw") == {"solver": {"won": 0, "lost": 0, "drew": 3}}
    assert tally("unknown") == {}

    for fault, expected in (("one", 0.0), ("two", 0.0), ("three", 0.98)):
        record = {"valid": True, "match": True, "result": {"outcome": "red", "winner_score": 0.98},
                  "sides": {fault: {"solver_faults": ["client hung up"]}}}
        assert report.trial_row(trial.said(), "done", record)["winner_score"] == expected


def test_lone_solver_with_scripted_peer_bypasses_single_robot_slots(tmp_path, monkeypatch):
    from rtb.trial import play

    case = tmp_path / "visitors.yaml"
    case.write_text(yaml.safe_dump({
        "id": "visitors", "engine": "mujoco", "world": "house", "category": ["go"], "limit_s": 60,
        "say": "Go to the study.", "seeds": {"dev": [0]}, "success": {"inside": {"entity": "robot", "region": "study"}},
        "robots": [{"name": "lekiwi", "spawn": "hall"},
                   {"name": "microduck", "entity": "guest", "spawn": "living", "role": "scripted",
                    "script": {"goal": "kitchen"}}],
    }))
    run = Run(of({"name": "visitor", "trials": [{"case": str(case)}]}), solver="house:idle", on=["here"],
              out=tmp_path / "run")
    [trial] = run.planned
    worker = Machine("unused", into=tmp_path / "worker")
    worker.plan = run.plan_for_machines()
    assert worker.plan["robots"] == ["lekiwi", "microduck"] and not trial.worker_limitation
    monkeypatch.setattr(worker, "_use_slots", lambda: True)
    monkeypatch.setattr(worker, "_slot_pool", lambda: pytest.fail("one slot cannot host a peer"))
    monkeypatch.setattr(play, "play", lambda path, robot, seed, player, folder, **kw: (robot, player))
    assert worker._played(SimpleNamespace(trial=Planned.of(trial.said()), folder=tmp_path, try_=1)) == ("lekiwi", "idle")


def test_staging_relative_roster_packages_includes_scripted_robots(tmp_path):
    from rtb.core.case_arg import CaseArg

    src = tmp_path / "author"
    for name in ("leader", "visitor"):
        shutil.copytree("suites/standard/robots/delivery_rover", src / name)
    case = src / "roster.yaml"
    case.write_text(yaml.safe_dump({
        "id": "visitors", "engine": "mujoco", "world": "house", "category": ["go"], "limit_s": 60,
        "say": "Go to the study.", "seeds": {"dev": [0]}, "success": {"inside": {"entity": "leader", "region": "study"}},
        "roster": [{"id": "leader", "robot": "./leader", "spawn": "hall"},
                   {"id": "visitor", "robot": "./visitor", "spawn": "living", "role": "scripted",
                    "script": {"goal": "kitchen"}}],
    }))
    arg = CaseArg.of(case)
    digest = arg.content_digest()
    arg.stage_into(tmp_path / "content")
    staged = CaseArg.of(tmp_path / "content" / arg.digest() / case.name)
    shutil.rmtree(src)
    assert staged.content_digest() == digest
    assert all(Path(r.name).is_relative_to(staged.source.parent) for r in load_case(staged.source).robots)


@pytest.mark.parametrize("corrupt", [False, True])
def test_remote_worker_stages_only_verified_case_dependencies(tmp_path, corrupt):
    src = tmp_path / "author"
    src.mkdir()
    case = yaml.safe_load(Path("cases/h1-go.yaml").read_text())
    case["world"] = "./world.yaml"
    (src / "custom.yaml").write_text(yaml.safe_dump(case))
    shutil.copyfile("worlds/house.yaml", src / "world.yaml")
    (src / "private.txt").write_text("unrelated")
    run = _run(tmp_path / "run", case=str(src / "custom.yaml"))
    worker = Machine("unused", into=tmp_path / "worker")
    sender, receiver = socket.socketpair()
    try:
        worker.line = wire.Line(receiver)
        with ThreadPoolExecutor(max_workers=1) as pool:
            sent = pool.submit(run._send_plan, wire.Line(sender), remote=True)
            worker.plan = worker.line.receive(10)["plan"]
            if corrupt:
                worker.plan["content"]["hash"] = "different"
                with pytest.raises(Unfit, match="transfer"):
                    worker._stage_external_cases()
                assert not worker.external_cases
            else:
                worker._stage_external_cases()
            sent.result(timeout=10)
        if not corrupt:
            shutil.rmtree(src)
            worker._verify_cases()
            arg = worker._case_arg(run.planned[0].case)
            staged = load_case(arg.source)
            assert Path(staged.world).is_relative_to(worker.into)
            assert Path(staged.world).read_bytes() == Path("worlds/house.yaml").read_bytes()
            assert not list(worker.into.rglob("private.txt"))
    finally:
        sender.close()
        receiver.close()
        if worker._content is not None:
            worker._content.cleanup()


def _complete(run, *, record=None, result=None):
    run.queue.join("worker")
    [(trial, n)] = run.queue.lease("worker", {run.planned[0].kind: 1})
    identity = {"seed": trial.seed, "case": run.case_ids[trial.case], "robot": trial.robot}
    rec = {"valid": True, "player": run._name(), **(record or {}),
           "result": {**identity, "success": True, "score": {"value": 1}, "clock": {"mode": "realtime"}, **(result or {})}}
    staging = run.folder / ".playing" / f"{trial.id}.try{n}"
    staging.mkdir(parents=True)
    (staging / "result.json").write_text(json.dumps(rec))
    assert run.ingest_give("worker", trial.id, n, rec)["kept"]
    return run.finish()


def test_http_default_refuses_live_run_before_join_or_lease_and_keeps_plan_private(tmp_path, monkeypatch, capsys):
    secret = "test-private-credential"
    monkeypatch.setenv("RTB_TEST_KEY", secret)
    solver = {"name": "custom", "command": ["solve"], "secrets": ["RTB_TEST_KEY"]}
    run = _run(tmp_path / "run", solver=solver)
    bridge = http_worker.RunHttpBridge(run, host="127.0.0.1")
    url = bridge.start()
    try:
        assert main(["join", url]) == 2
        error = capsys.readouterr().err
        assert "real-time executor" in error and "--on" in error
        assert not run.machines and run.queue.in_flight_count() == 0
        with pytest.raises(RuntimeError, match="checkout mismatch"):
            http_worker.join_http_fleet(url, tree="other", executor=lambda _: {})
        assert not run.machines
        joined = http_worker._http_post(f"{url}/fleet/join", {"machine": "worker", "tree": run.tree})
        assert joined["plan"]["solver"]["name"] == "custom"
        assert secret not in json.dumps(joined)
        assert run.plan_for_machines()["secrets"]["RTB_TEST_KEY"] == secret
    finally:
        bridge.close()


def test_only_the_current_lease_can_stop_the_fleet(tmp_path):
    run = _run(tmp_path / "run")
    run.stop_on_void = True
    run.queue.join("worker")
    [(trial, n)] = run.queue.lease("worker", {run.planned[0].kind: 1})
    notice = {"trial": trial.id, "try": n, "failure": "camera_late"}
    for name, attempt in [("other", n), ("worker", n + 1), ("worker", True)]:
        run._answer(name, {"say": "alive", "world_void": {**notice, "try": attempt}})
    run._answer("worker", {"say": "signal", "signals": [{**notice, "source": "task_channel", "kind": "world_void"}]})
    assert not run.stopped and not run.drained


def test_http_upload_is_received_once_for_the_current_attempt_only(tmp_path):
    run = _run(tmp_path / "run")
    run.queue.join("worker")
    [(trial, n)] = run.queue.lease("worker", {run.planned[0].kind: 1})
    sent = []

    def upload(folder):
        sent.append(folder)
        folder.mkdir()
        (folder / "result.json").write_text('{"valid": false}')
        (folder / "trace.jsonl").write_text("evidence")

    rec = {"valid": True, "player": run._name(), "result": {"clock": "realtime", "success": True,
                                                          "case": "h1-go", "robot": trial.robot, "seed": 0}}
    for worker, name, attempt in [("other", trial.id, n), ("worker", "missing", n), ("worker", trial.id, n + 1)]:
        assert not run.ingest_give(worker, name, attempt, rec, receive=upload)["kept"]
    assert sent == [] and run.queue.in_flight_count() == 1
    for _ in range(2):
        assert run.ingest_give("worker", trial.id, n, rec, receive=upload)["kept"]
    assert len(sent) == 1
    assert (run.folder / trial.id / "trace.jsonl").read_text() == "evidence"
    assert json.loads((run.folder / trial.id / "result.json").read_text())["valid"]
    assert not list(run.folder.glob(".upload-*"))


@pytest.mark.parametrize("missing", ["player", "clock"])
def test_live_http_requires_explicit_player_and_clock_before_counting_a_win(tmp_path, missing):
    run = _run(tmp_path / "run")
    rec = {"valid": True, "player": "house:idle", "result": {"success": True, "clock": {"mode": "realtime"},
                                                            "case": "h1-go", "seed": 0, "robot": "turtlebot3"}}
    (rec if missing == "player" else rec["result"]).pop(missing)
    bridge = http_worker.RunHttpBridge(run, host="127.0.0.1")
    try:
        http_worker.join_http_fleet(bridge.start(), executor=lambda _: rec, tree=run.tree)
        [row] = run.finish()["trials"]
        assert row["outcome"] == "not judged" and row["success"] is None and missing in row["why"]
        assert run.queue.over()
    finally:
        bridge.close()


def test_standalone_heartbeat_keeps_one_attempt_alive_across_multiple_leases():
    import time

    calls = []
    coord = http_worker.HttpFleetCoordinator([{"id": "long"}], lease_s=.5)

    def play(job):
        calls.append(job["id"])
        time.sleep(1.1)
        return {"valid": True}

    try:
        summary = http_worker.join_http_fleet(coord.start(), executor=play, heartbeat_s=.05)
        assert calls == ["long"] and summary["completed"] == 1
        assert coord.results()["long"]["result"] == {"valid": True}
    finally:
        coord.close()


def test_standalone_replacement_owns_its_result_even_when_the_worker_name_is_reused():
    import time

    coord = http_worker.HttpFleetCoordinator([{"id": "only"}], lease_s=.35)
    url = coord.start()

    def post(route, **body):
        return http_worker._http_post(f"{url}/{route}", {"worker": "same", **body})

    try:
        post("workers/register", name="same")
        first = post("work/claim")
        time.sleep(.4)
        second = post("work/claim")
        assert second["try"] == 2
        assert post("workers/heartbeat", leases={"only": first["lease"]})["yours"] == []
        current = {"id": "only", "lease": second["lease"], "result": {"success": False}}
        for bad in ({"id": "unknown"}, {"worker": "wrong"}, {"lease": first["lease"]}, {"lease": None}):
            assert not post("work/complete", **(current | bad))["ok"]
        assert not coord.results() and coord.status()["in_flight"] == 1
        assert post("work/complete", **current)["ok"]
        assert not post("work/complete", **(current | {"result": {"success": True}}))["ok"]
        assert coord.results()["only"]["result"] == {"success": False}
        assert coord.status()["workers"]["same"]["completed"] == 1
    finally:
        coord.close()


def test_standalone_last_worker_loss_finishes_unjudged_without_a_status_reader():
    with pytest.raises(ValueError, match="unique"):
        http_worker.HttpFleetCoordinator([{"id": "a"}, {"id": "a"}])
    coord = http_worker.HttpFleetCoordinator([{"id": "a"}], lease_s=.1, max_retries=1)
    try:
        http_worker._http_post(coord.start() + "/work/claim", {"worker": "lost"})
        assert coord.wait(timeout_s=2)
        result = coord.results()["a"]["result"]
        assert result["valid"] is False and result["error"] == "lease_expired"
    finally:
        coord.close()


def test_standalone_http_uses_requested_local_solver_and_robot_and_refuses_other_clocks(monkeypatch):
    calls = []

    def play(case, *, seed, robot, agent, solver):
        calls.append((case, seed, robot, type(agent), solver))
        return {"clock_mode": "step_locked", "leaderboard_eligible": False}

    monkeypatch.setattr("rtb.trial.step_locked.run_step_locked", play)
    job = {"case": "h1-go", "seed": 3, "robot": "lekiwi", "solver": "house:idle"}
    coord = http_worker.HttpFleetCoordinator([
        {**job, "id": "ok"}, {**job, "id": "live", "clock": "real"}, {**job, "id": "unknown", "solver": "other"},
    ])
    try:
        http_worker.join_http_fleet(coord.start())
        results = coord.results()
        assert calls == [("h1-go", 3, "lekiwi", DoNothing, "house:idle")]
        assert results["ok"]["result"]["leaderboard_eligible"] is False
        assert all(results[key]["result"]["valid"] is False for key in ("live", "unknown"))
    finally:
        coord.close()


def test_standalone_http_plays_every_roster_entity_with_requested_solver(tmp_path):
    path = tmp_path / "roster.yaml"
    path.write_text(yaml.safe_dump({
        "id": "pair", "engine": "fake", "world": "house", "say": "Go to the study.",
        "category": ["go"], "seeds": {"dev": [0]}, "limit_s": 0.5,
        "roster": [{"id": name, "robot": "point", "spawn": spot,
                    "success": {"inside": {"entity": name, "region": "study"}}}
                   for name, spot in (("one", "hall"), ("two", "living"))],
    }))
    coord = http_worker.HttpFleetCoordinator([{"id": "pair", "case": str(path), "solver": "house:idle"}])
    try:
        http_worker.join_http_fleet(coord.start())
        result = coord.results()["pair"]["result"]
        assert {side: item["agent"] for side, item in result["sides"].items()} == {
            "one": "do-nothing", "two": "do-nothing",
        }
    finally:
        coord.close()


@pytest.mark.parametrize("record,result", [
    ({}, {"clock_mode": "step_locked", "leaderboard_eligible": False}),
    ({"clock_mode": "fast_batch"}, {}),
    ({}, {"leaderboard_eligible": False}),
    ({}, {"clock": {"mode": "fast"}}),
    ({}, {"sides": {"b": {"clock_mode": "step_locked"}}}),
    ({"unsealed": True}, {}),
    ({"player": "house:reference"}, {"clock": {"mode": "realtime"}}),
])
def test_ineligible_win_is_never_counted_or_left_valid_in_the_trial_folder(tmp_path, record, result):
    run = _run(tmp_path / "run")
    report = _complete(run, record=record, result=result)
    [row] = report["trials"]
    assert report["verdict"] == "no verdict" and row["outcome"] == "not judged"
    assert row["success"] is None and row["score"] is None
    kept = json.loads((run.folder / row["id"] / "result.json").read_text())
    assert not kept["valid"] and kept["problems"] and kept["result"]["success"]


@pytest.mark.parametrize("result", [None, "{", '{"valid": false}'])
def test_resume_archives_incomplete_trial_before_reusing_its_name(tmp_path, result):
    run = _run(tmp_path / "run")
    run.folder.mkdir()
    run._write_run()
    trial = run.folder / run.planned[0].id
    trial.mkdir()
    (trial / "camera.log").write_text("last frame")
    if result is not None:
        (trial / "result.json").write_text(result)
    resumed = _run(run.folder, resume=True)
    assert not trial.exists()
    [archive] = (run.folder / "voids").iterdir()
    assert (archive / "camera.log").read_text() == "last frame"
    if result is not None:
        assert (archive / "result.json").read_text() == result
    _complete(resumed)
    assert _run(run.folder, resume=True).queue.over()
    assert json.loads((trial / "result.json").read_text())["trial"]["id"] == trial.name
    assert (archive / "camera.log").is_file()


def test_resume_counts_retry_costs_once_even_after_multiple_restarts(tmp_path):
    run = _run(tmp_path / "run")
    run.folder.mkdir()
    run._write_run()
    tid = run.planned[0].id

    def save(folder, usd, **fields):
        folder.mkdir(parents=True)
        record = {"player": "custom", "valid": False, "cost": {"source": "reported", "usd": usd}, **fields}
        (folder / "result.json").write_text(json.dumps(record))

    save(run.folder / "voids" / f"{tid}.try1", 0.25, attempt_id="first")
    save(run.folder / tid, 0.50, attempt_id="retry", void_tries=[{"attempt_id": "first", "cost_usd": 0.25}])
    assert _run(run.folder, resume=True).spent == 0.75
    assert _run(run.folder, resume=True).spent == 0.75
    save(run.folder / "voids" / f"{tid}.try1-next", 0.125, attempt_id="second")
    save(run.folder / tid, 1.0, attempt_id="retry-next", void_tries=[{"attempt_id": "second", "cost_usd": 0.125}])
    assert _run(run.folder, resume=True).spent == 1.875
    assert _run(run.folder, resume=True).spent == 1.875
    # Same price and try number as before, but a distinct attempt on the next resume.
    save(run.folder / tid, 0.125, attempt_id="third", **{"try": 1})
    assert _run(run.folder, resume=True).spent == 2.0

    save(run.folder / tid, 0.125)
    with pytest.raises(Refused, match="no attempt id"):
        _run(run.folder, resume=True)
    assert (run.folder / tid / "result.json").is_file()


def test_resume_checks_budget_before_opening_worker_connections(tmp_path, monkeypatch):
    bench = of({"name": "budget", "robots": ["turtlebot3"], "budget_usd": 0.50,
                "trials": [{"case": "h1-go", "seeds": [0]}]})
    run = Run(bench, solver="house:idle", on=["here"], out=tmp_path / "budget")
    run.folder.mkdir()
    run._write_run()
    prior = run.folder / "voids" / f"{run.planned[0].id}.try1"
    prior.mkdir(parents=True)
    (prior / "result.json").write_text('{"attempt_id":"prior","player":"custom","cost":{"source":"reported","usd":0.50}}')
    resumed = Run(bench, solver="house:idle", on=["here"], out=run.folder, resume=True)
    monkeypatch.setattr(wire, "bind", lambda *args: pytest.fail("a worker could join"))
    resumed.start()
    assert resumed.over.is_set() and "budget" in resumed.drained
    assert resumed.finish()["trials"][0]["outcome"] == "not judged"


@pytest.mark.parametrize("option, value, limits", [("limit_s", 12, (12, 12)), ("time_scale", 0.1, (24, 12))])
def test_custom_limits_are_enforced_across_leases_results_and_restarts(tmp_path, monkeypatch, option, value, limits):
    from rtb.bench.bench import requested
    from rtb.trial import play

    body = {"name": "clocks", "trials": [{"case": "house@hall/0: go:kitchen, dock", "seeds": [0]}]}
    folder = tmp_path / "run"

    def start(setting, resume=False):
        bench = requested(body, setting if option == "limit_s" else None, setting if option == "time_scale" else None)
        return Run(bench, solver="house:idle", on=["here"], out=folder, resume=resume, say=lambda _: None)

    run = start(value)
    trial = Planned.of(run.planned[0].said())
    assert trial.task_limits_s == limits and trial.limit_s == sum(limits) + 4
    worker = Machine("unused", into=tmp_path / "worker")
    worker.plan = run.plan_for_machines()
    monkeypatch.setattr(play, "play", lambda *args, **kwargs: kwargs)
    options = worker._played(SimpleNamespace(trial=trial, folder=folder, try_=1))
    field = "limit_override_s" if option == "limit_s" else "time_scale"
    assert options[option] == options["run"][field] == value
    result = {"limit_s": sum(limits) + 4, "tasks": [{"limit_s": t} for t in limits]}
    wrong = (11, 13) if limits[0] == limits[1] else limits[::-1]
    for invalid in ({}, {**result, "limit_s": 12}, {**result, "tasks": [{"limit_s": t} for t in wrong]}):
        assert "time limit" in run._ineligible(trial, {"result": invalid})
    rep = _complete(run, result=result)
    assert rep["verdict"] == "passed" and rep["trials"][0]["task_limits_s"] == list(limits)
    assert rep[field] == value
    assert start(value, resume=True).queue.over()
    with pytest.raises(Refused, match="bench hash changed"):
        start(value + 1, resume=True)


def test_resume_keeps_matching_record_and_refuses_different_player_tree_or_clock(tmp_path, monkeypatch):
    monkeypatch.setattr("rtb.bench.run.tree_fingerprint", lambda: "first")
    run = _run(tmp_path / "run")
    report = _complete(run, record={"player": "house:idle"}, result={"clock": {"mode": "realtime"}})
    assert report["verdict"] == "passed"
    resumed = _run(run.folder, resume=True)
    assert resumed.id == run.id and resumed.queue.over()
    with pytest.raises(Refused, match="solver changed"):
        _run(run.folder, solver="house:reference", resume=True)
    monkeypatch.setattr("rtb.bench.run.tree_fingerprint", lambda: "second")
    with pytest.raises(Refused, match="tree changed"):
        _run(run.folder, resume=True)
    monkeypatch.setattr("rtb.bench.run.tree_fingerprint", lambda: "first")
    path = run.folder / run.planned[0].id / "result.json"
    record = json.loads(path.read_text())
    record["result"]["clock_mode"] = "step_locked"
    path.write_text(json.dumps(record))
    with pytest.raises(Refused, match="step_locked"):
        _run(run.folder, resume=True)
    assert path.is_file()


def test_resume_checks_solver_contents_behind_unchanged_name_and_tag(tmp_path, monkeypatch):
    image = {"custom": "sha256:first"}
    monkeypatch.setattr("rtb.bench.run.image_ids", lambda _: image.copy())
    solver = {"name": "same", "command": ["solve"], "image": "custom"}
    run = _run(tmp_path / "run", solver=solver)
    _complete(run)
    with pytest.raises(Refused, match="inputs changed"):
        _run(run.folder, solver={**solver, "command": ["other"]}, resume=True)
    image["custom"] = "sha256:second"
    with pytest.raises(Refused, match="inputs changed"):
        _run(run.folder, solver=solver, resume=True)


def test_resume_needs_the_original_mounted_solver_contents_and_run_identity(tmp_path):
    mount = tmp_path / "solver"
    mount.mkdir()
    entry = mount / "solve.py"
    entry.write_text("go()")
    solver = {"name": "dev", "command": ["python", "solve.py"], "mount": str(mount)}
    run = _run(tmp_path / "run", solver=solver)
    assert _complete(run, record={"unsealed": True})["unsealed"]
    entry.write_text("stop()")
    with pytest.raises(Refused, match="inputs changed"):
        _run(run.folder, solver=solver, resume=True)
    entry.write_text("go()")
    assert _run(run.folder, solver=solver, resume=True).queue.over()
    path = run.folder / "run.json"
    meta = json.loads(path.read_text())
    del meta["input_digest"]
    path.write_text(json.dumps(meta))
    with pytest.raises(Refused, match="missing from run.json"):
        _run(run.folder, solver=solver, resume=True)


@pytest.mark.parametrize("edited", ["case.yaml", "map.yaml"])
def test_resume_checks_case_and_external_world_bytes_without_touching_previous_trials(tmp_path, edited):
    case = tmp_path / "case.yaml"
    case.write_text(Path("cases/h1-go.yaml").read_text().replace("world: house", "world: ./map.yaml"))
    (tmp_path / "map.yaml").write_bytes(Path("worlds/house.yaml").read_bytes())
    run = _run(tmp_path / "run", case=str(case))
    _complete(run, record={"valid": False})
    before = {p: p.read_bytes() for p in run.folder.rglob("*") if p.is_file()}
    with (tmp_path / edited).open("a") as f:
        f.write("\n# changed in place\n")
    with pytest.raises(Refused, match="inputs changed"):
        _run(run.folder, case=str(case), resume=True)
    assert all(p.read_bytes() == data for p, data in before.items())


def test_remote_bundled_robot_keeps_its_station_identity(tmp_path, monkeypatch):
    bench = of({"name": "remote", "trials": [
        {"case": "suites/standard/cases/task-05-workshop-ft-kitting.yaml", "seeds": [0]}]})
    run = Run(bench, solver="house:idle", on=["here"], out=tmp_path / "run")
    worker = Machine("unused", into=tmp_path / "worker")
    messages = []
    monkeypatch.setattr(wire, "send_folder", lambda *a, **kw: pytest.fail("bundled robot was relocated"))
    run._send_plan(SimpleNamespace(send=messages.append), remote=True)
    worker.plan = messages[0]["plan"]
    assert "content" not in worker.plan
    worker._stage_external_cases()
    worker._verify_cases()
    assert worker.plan["robots"] == ["franka_panda"]
    assert not worker.external_cases


def test_named_external_robot_takes_precedence_over_suite_copy(tmp_path, monkeypatch):
    from rtb.core.categories import _imported_robot_dir

    robot = tmp_path / "franka_panda"
    robot.mkdir()
    (robot / "traits.yaml").touch()
    monkeypatch.setenv("RTB_ROBOTS", str(tmp_path))
    assert _imported_robot_dir(robot.name, external_only=True) == robot


@pytest.mark.parametrize("external_case", [False, True])
def test_remote_robot_override_travels_without_unrelated_siblings(tmp_path, external_case):
    src = tmp_path / "author"
    robot = shutil.copytree("suites/standard/robots/delivery_rover", src / "rover")
    (robot / "model.bin").write_bytes(b"\x00\xff")
    for name in ("house", "turtlebot3"):
        (src / name).mkdir()
        (src / name / "private.txt").write_text("unrelated")
    case = shutil.copyfile("cases/h1-go.yaml", src / "custom.yaml")
    bench = of({"name": "remote", "robots": ["./rover"],
                "trials": [{"case": "./custom.yaml" if external_case else "h1-go", "seeds": [0]}]},
               path=str(src / "bench.yaml"))
    run = Run(bench, solver="house:idle", on=["here"], out=tmp_path / "run")
    worker = Machine("unused", into=tmp_path / "worker")
    sender, receiver = socket.socketpair()
    try:
        worker.line = wire.Line(receiver)
        with ThreadPoolExecutor(max_workers=1) as pool:
            sent = pool.submit(run._send_plan, wire.Line(sender), remote=True)
            worker.plan = worker.line.receive(10)["plan"]
            worker._stage_external_cases()
            sent.result(timeout=10)
        shutil.rmtree(src)
        worker._verify_cases()
        [staged] = worker.plan["robots"]
        assert (Path(staged) / "model.bin").read_bytes() == b"\x00\xff"
        assert not list(worker.into.rglob("private.txt"))
        if external_case:
            assert load_case(worker._case_arg(str(case)).source).world == "house"
    finally:
        sender.close()
        receiver.close()
        if worker._content is not None:
            worker._content.cleanup()


def test_changed_inputs_are_neither_scheduled_nor_paired_as_the_same_trial(tmp_path):
    from rtb.bench.diff import diff_runs, render_diff

    source = shutil.copyfile("cases/h1-go.yaml", tmp_path / "trial.yaml")
    a = _run(tmp_path / "a", case=str(source))
    _complete(a)
    b = _run(tmp_path / "b", case=str(source), solver="house:reference")
    _complete(b)
    assert diff_runs(a.folder, b.folder)["paired_trials"] == 1
    source.write_text(source.read_text().replace("study", "kitchen"))
    worker = Machine("unused", into=tmp_path / "worker")
    worker.plan = a.plan_for_machines()
    with pytest.raises(Unfit, match="inputs changed"):
        worker._verify_cases()
    c = _run(tmp_path / "c", case=str(source))
    _complete(c, result={"success": False})
    comparison = diff_runs(a.folder, c.folder)
    assert not comparison["paired_trials"] and not comparison["regressions"]
    assert comparison["changed_trials"][0]["case"] == str(source)
    assert "Changed inputs" in render_diff(comparison)


def test_stage_chain_includes_only_local_python_references(tmp_path):
    from rtb.core.case_arg import CaseArg

    data = yaml.safe_load(Path("tests/fixtures/f02.yaml").read_text())
    (tmp_path / "outside.py").write_text("unrelated")
    base = tmp_path / "chain"
    base.mkdir()
    (base / "solve.py").write_text("# local reference\n")
    for task, module in zip(data["tasks"], ("../outside.py", "./solve.py")):
        task["reference"] = {"kind": "python", "module": module}
    path = base / "case.yaml"
    path.write_text(yaml.safe_dump(data))
    assert CaseArg.of(path).relative_deps() == [(base / "solve.py", "solve.py")]


@pytest.mark.parametrize("conflict", [
    {"case": "h1-find"}, {"robot": "lekiwi"}, {"seed": 1}, {"seed": False},
    {"score": {"value": 1.2}}, {"score": {"value": -0.01}}, {"score": {"value": True}},
])
def test_a_matching_lease_cannot_relabel_another_trial_on_ingest_or_restart(tmp_path, conflict):
    run = _run(tmp_path / "live")
    [row] = _complete(run, result=conflict)["trials"]
    assert row["outcome"] == "not judged" and row["score"] is None
    assert not _run(run.folder, resume=True).queue.over()

    original = _run(tmp_path / "resume")
    assert _complete(original)["verdict"] == "passed"
    path = original.folder / original.planned[0].id / "result.json"
    saved = json.loads(path.read_text())
    saved["result"].update(conflict)
    evidence = json.dumps(saved)
    path.write_text(evidence)
    with pytest.raises(Refused):
        _run(original.folder, resume=True)
    assert path.read_text() == evidence


def test_a_trial_no_machine_could_play_is_one_line_of_the_report(tmp_path):
    """What stopped a trial is said in a line, where the report lists every trial: the traceback behind it stays whole
    in the trial's own record, for whoever looks into it. Until 15 December 2026 the list held each traceback whole."""
    from xml.etree import ElementTree

    from rtb.bench.machine import failed

    (trial, _), = _run(tmp_path / "run").queue.each()
    said = "RuntimeError: the world stopped: TypeError: render_rgb_atlas() got an unexpected keyword argument 'depth'"
    trace = ("Traceback (most recent call last):\n  File \"play.py\", line 1, in play\n    render()\n"
             "TypeError: render_rgb_atlas() got an unexpected keyword argument 'depth'")
    record = failed(trial, "here", f"{said}\n{trace}")
    assert "Traceback" in record["problems"][0]  # the record keeps all of it
    record["problems"].append("   \n  its world image\twas missing\n")
    row = report.trial_row(trial.said(), "done", record)
    assert row["outcome"] == "not judged"
    assert row["why"] == f"here could not play it: {said}; its world image was missing"
    head = {"bench": {"name": "integrity", "hash": "abc"}, "rtb": {"tree": "t"}, "solver": "house:idle"}
    rep = report.build(head, [row], {}, 1.0)
    listed = report.markdown(rep).split("## Trials")[1].split("## Machines")[0].strip().splitlines()
    assert listed == [f"- `{row['id']}`: not judged, {row['why']}"]
    assert ElementTree.fromstring(report.junit(rep)).find(".//error").get("message") == row["why"]
