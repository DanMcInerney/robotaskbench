"""What a run is made of: the cases, robots and solver that its bench file names. It is resumed only with the same
(rtb/bench/run.py). No trial is played."""

import json
import shutil
from pathlib import Path

import pytest
import yaml
from casefiles import mounted

from rtb.bench import playing
from rtb.bench.bench import of, requested
from rtb.bench.run import Run
from rtb.core.case import load_case
from rtb.core.case_arg import CaseArg
from rtb.exits import Refused


def a_run(folder, *, case="h1-go", solver="house:idle", resume=False):
    return Run(of({"name": "inputs", "robots": ["turtlebot3"], "trials": [{"case": case, "seeds": [0]}]}), solver=solver,
               out=folder, resume=resume, say=lambda _: None)


def played(run, **record):
    """The run once this machine has given its one trial's record."""
    record = {"valid": True, "player": "pilot", "problems": [],
              "result": {"success": True, "score": {"value": 1}, "cost": {"usd": 0.25, "source": "reported"}}, **record}
    run.folder.mkdir(exist_ok=True)
    run._ended(next(iter(run._in("waiting"))), record)
    run.finish()
    return run


def given(run, monkeypatch) -> dict:
    """What the play of the run's one trial is given."""
    from rtb.trial import play

    got: dict = {}
    monkeypatch.setattr(play, "play", lambda case, seed, players, folder, **said: got.update(said, players=players) or {})
    monkeypatch.setattr(playing.Machine, "_rounds", lambda machine: None)
    run.machine = playing.Machine(lambda *_: None)
    run._give(next(iter(run._in("waiting"))))
    [trial] = run.machine.trials.values()
    run.machine._play(trial)
    return got


def test_a_rosters_own_robots_are_with_its_case_in_a_container(tmp_path):
    src = tmp_path / "author"
    for name in ("leader", "visitor"):
        shutil.copytree("tests/fixtures/robots/custom_rover", src / name)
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
    mounted(arg, tmp_path / "content")
    staged = CaseArg.of(tmp_path / "content" / arg.digest() / case.name)
    shutil.rmtree(src)
    assert staged.content_digest() == digest
    assert all(Path(r.name).is_relative_to(staged.source.parent) for r in load_case(staged.source).robots)


def test_a_chains_package_holds_the_references_it_names_and_nothing_else(tmp_path):
    data = yaml.safe_load(Path("tests/fixtures/f02.yaml").read_text())
    (tmp_path / "shared.py").write_text("# beside the folder\n")
    (tmp_path / "private.txt").write_text("unrelated")
    base = tmp_path / "chain"
    base.mkdir()
    (base / "solve.py").write_text("# local reference\n")
    for task, module in zip(data["tasks"], ("../shared.py", "./solve.py")):
        task["reference"] = {"kind": "python", "module": module}
    path = base / "case.yaml"
    path.write_text(yaml.safe_dump(data))
    assert CaseArg.of(path).package() == ("chain/case.yaml", {
        "chain/case.yaml": path, "shared.py": tmp_path / "shared.py", "chain/solve.py": base / "solve.py"})


@pytest.mark.parametrize("competing", [False, True])
def test_a_team_and_a_race_are_played_by_the_solver_on_each_robot_it_has(tmp_path, monkeypatch, competing):
    roster = [{"id": name, "robot": "lekiwi", "spawn": spot}
              for name, spot in (("robot", "hall"), ("helper", "living"), ("porter", "kitchen"))]
    if competing:
        for spec in roster:
            spec["success"] = {"inside": {"entity": spec["id"], "region": "study"}}
    roster.append({"id": "visitor", "robot": "microduck", "role": "scripted", "spawn": "study", "script": {"goal": "hall"}})
    case = tmp_path / "group.yaml"
    case.write_text(yaml.safe_dump({
        "id": "group", "engine": "mujoco", "world": "house", "roster": roster,
        "say": "Head to the study.", "category": ["go"], "limit_s": 60, "seeds": {"dev": [0]},
        **({} if competing else {"success": {"inside": {"entity": "robot", "region": "study"}}})}))
    run = a_run(tmp_path / "run", case=str(case), solver={"name": "pilot", "command": ["solve"]})
    [trial] = run.planned
    assert not trial.na and not trial.worker_limitation and trial.match == competing
    assert set(trial.kits) == {"lekiwi", "microduck"}
    assert given(run, monkeypatch)["players"] == dict.fromkeys(("robot", "helper", "porter"), run.solver)


def test_a_trial_of_two_imported_robots_with_solvers_is_not_played_and_says_why(tmp_path):
    case = tmp_path / "rovers.yaml"
    case.write_text(yaml.safe_dump({
        "id": "rovers", "engine": "mujoco", "world": "house", "category": ["go"], "limit_s": 60, "say": "Go to the study.",
        "seeds": {"dev": [0]}, "roster": [
            {"id": name, "robot": str(Path("tests/fixtures/robots/custom_rover").resolve()), "spawn": spot,
             "success": {"inside": {"entity": name, "region": "study"}}} for name, spot in (("one", "hall"), ("two", "living"))]}))
    boxed, house = ({"name": "pilot", "command": ["solve"]}, "house:idle")
    [skipped] = a_run(tmp_path / "run", case=str(case), solver=boxed)._in("skipped")
    assert "one ROS 2 network" in skipped.why
    assert a_run(tmp_path / "scripts", case=str(case), solver=house)._in("waiting"), "RTB's own scripts are in the world and use no network"


@pytest.mark.parametrize("option, value, limits", [("limit_s", 12, (12, 12)), ("time_scale", 0.1, (24, 12))])
def test_limits_of_ones_own_reach_the_world_the_report_and_a_resume(tmp_path, monkeypatch, option, value, limits):
    def start(setting, resume=False):
        bench = requested({"name": "clocks", "trials": [{"case": "house@hall/0: go:kitchen, dock", "seeds": [0]}]},
                          **{"limit_s": None, "time_scale": None, option: setting})
        return Run(bench, solver="house:idle", out=tmp_path / "run", resume=resume, say=lambda _: None)

    run = start(value)
    [trial] = run.planned
    assert trial.task_limits_s == limits and trial.limit_s == sum(limits) + 4
    options = given(run, monkeypatch)
    field = "limit_override_s" if option == "limit_s" else "time_scale"
    assert options[option] == options["run"][field] == value
    report = played(run).result
    assert report["verdict"] == "passed" and report["trials"][0]["task_limits_s"] == list(limits)
    assert report[field] == value
    assert not start(value, resume=True)._in("waiting")
    with pytest.raises(Refused, match="bench hash changed"):
        start(value + 1, resume=True)


# ------------------------------------------------------------------------------------------------------- resumed

@pytest.mark.parametrize("result", [None, "{", '{"valid": false}'])
def test_a_resume_puts_an_unfinished_trial_aside_and_plays_it_again(tmp_path, result):
    run = a_run(tmp_path / "run")
    run.folder.mkdir()
    run._write_run()
    trial = run.folder / run.planned[0].id
    trial.mkdir()
    (trial / "camera.log").write_text("last frame")
    if result is not None:
        (trial / "result.json").write_text(result)
    resumed = a_run(run.folder, resume=True)
    assert not trial.exists() and resumed.id == run.id
    [aside] = (run.folder / "voids").iterdir()
    assert (aside / "camera.log").read_text() == "last frame"
    assert result is None or (aside / "result.json").read_text() == result
    played(resumed)
    assert not a_run(run.folder, resume=True)._in("waiting")
    assert json.loads((trial / "result.json").read_text())["trial"]["id"] == trial.name


def test_a_resumed_run_has_spent_what_it_had_and_may_start_nothing(tmp_path):
    bench = of({"name": "budget", "robots": ["turtlebot3"], "budget_usd": 0.5, "trials": [{"case": "h1-go", "seeds": [0, 1, 2]}]})

    def resumed(resume=True):
        return Run(bench, solver="house:idle", out=tmp_path / "run", resume=resume, say=lambda _: None)

    played(resumed(resume=False))
    again = resumed()
    assert again.spent == 0.25 and not again.drained
    played(again)
    spent = resumed()
    spent.start()
    assert spent.over.is_set() and "its budget of $0.5 is spent" in spent.drained and spent.machine is None
    assert [t["outcome"] for t in spent.finish()["trials"]] == ["passed", "passed", "not judged"]


def test_a_resume_refuses_another_solver_or_tree_and_touches_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr("rtb.bench.run.tree_fingerprint", lambda: "first")
    run = played(a_run(tmp_path / "run"))
    with pytest.raises(Refused, match="solver changed"):
        a_run(run.folder, solver="house:reference", resume=True)
    monkeypatch.setattr("rtb.bench.run.tree_fingerprint", lambda: "second")
    with pytest.raises(Refused, match="RTB tree changed"):
        a_run(run.folder, resume=True)
    monkeypatch.setattr("rtb.bench.run.tree_fingerprint", lambda: "first")
    path = run.folder / "run.json"
    said = json.loads(path.read_text())
    del said["input_digest"]
    path.write_text(json.dumps(said))
    with pytest.raises(Refused, match="inputs missing from run.json"):
        a_run(run.folder, resume=True)
    assert (run.folder / run.planned[0].id / "result.json").is_file()


def test_a_resume_refuses_a_solver_that_changed_behind_its_name(tmp_path, monkeypatch):
    image = {"custom": "sha256:first"}
    monkeypatch.setattr("rtb.box.solver.version", lambda solver: image[solver.image])
    boxed = {"name": "same", "command": ["solve"], "image": "custom"}
    run = played(a_run(tmp_path / "boxed", solver=boxed))
    with pytest.raises(Refused, match="inputs changed"):
        a_run(run.folder, solver={**boxed, "command": ["other"]}, resume=True)
    image["custom"] = "sha256:second"
    with pytest.raises(Refused, match="inputs changed"):
        a_run(run.folder, solver=boxed, resume=True)

    code = tmp_path / "solver" / "solve.py"
    code.parent.mkdir()
    code.write_text("go()")
    mounted_ = {"name": "dev", "command": ["python", "solve.py"], "mount": str(code.parent)}
    run = played(a_run(tmp_path / "dev", solver=mounted_))
    assert run.result["unsealed"]
    code.write_text("stop()")
    with pytest.raises(Refused, match="inputs changed"):
        a_run(run.folder, solver=mounted_, resume=True)


@pytest.mark.parametrize("edited", ["case.yaml", "map.yaml"])
def test_a_resume_refuses_a_case_or_a_world_that_changed_and_touches_nothing(tmp_path, edited):
    case = tmp_path / "case.yaml"
    case.write_text(Path("cases/h1-go.yaml").read_text().replace("world: house", "world: ./map.yaml"))
    (tmp_path / "map.yaml").write_bytes(Path("worlds/house.yaml").read_bytes())
    run = played(a_run(tmp_path / "run", case=str(case)), valid=False)
    before = {p: p.read_bytes() for p in run.folder.rglob("*") if p.is_file()}
    with (tmp_path / edited).open("a") as f:
        f.write("\n# changed in place\n")
    with pytest.raises(Refused, match="inputs changed"):
        a_run(run.folder, case=str(case), resume=True)
    assert all(p.read_bytes() == data for p, data in before.items())


def test_trials_of_a_case_that_changed_are_not_compared(tmp_path):
    from rtb.bench.diff import diff_runs, render_diff

    source = shutil.copyfile("cases/h1-go.yaml", tmp_path / "trial.yaml")
    a = played(a_run(tmp_path / "a", case=str(source)))
    b = played(a_run(tmp_path / "b", case=str(source), solver="house:reference"))
    assert diff_runs(a.folder, b.folder)["paired_trials"] == 1
    source.write_text(source.read_text().replace("study", "kitchen"))
    c = played(a_run(tmp_path / "c", case=str(source)), result={"success": False})
    compared = diff_runs(a.folder, c.folder)
    assert not compared["paired_trials"] and not compared["regressions"]
    assert compared["changed_trials"][0]["case"] == str(source) and "Changed inputs" in render_diff(compared)
