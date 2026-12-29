"""A chain's text wherever a case file's path goes: a bench file, the command line, a trial's world, a world lane's
call, and a run's folder and its replay. A chain on a real stack is tests/test_testbed.py's."""

import json
from pathlib import Path

import pytest

import rtb as RTB
from rtb.__main__ import main
from rtb.core import runner
from rtb.core.case_arg import CONTENT_MOUNT, CaseArg
from rtb.core.compose import chain_id
from rtb.core.reference_time import BASELINES
from rtb.core.runner import RunVoid
from rtb.core.world import REPO
from rtb.record.video import for_video
from rtb.trial import lane as world
from rtb.trial import trial as seal

CHAIN = "house@hall/0: go:kitchen, dock"
PICKUP = "house@living_e/180: go:kitchen, pickup:red_cup"


def rtb(capsys, *argv) -> tuple[int, str, str]:
    """`rtb ARGV` in this process: its exit code, stdout and stderr."""
    try:
        code = main([str(arg) for arg in argv])
    except SystemExit as e:
        code = e.code
    said = capsys.readouterr()
    return code, said.out, said.err


def bench(case: str, *robots: str, seeds=(0,)) -> dict:
    """A bench file's body of one entry, `case` on `robots` (the chain's own, LeKiwi, where none is given)."""
    return {"name": "c", "robots": list(robots), "trials": [{"case": case, "seeds": list(seeds)}]}


def test_a_bench_file_takes_a_chains_text_and_files_its_trials_under_the_id_made_for_it(capsys, tmp_path):
    """However the text is spaced, and on its own robot or another."""
    path = tmp_path / "chain.yaml"
    path.write_text(json.dumps(bench(CHAIN)), encoding="utf-8")
    code, out, _ = rtb(capsys, "check", path)
    cid = chain_id(CHAIN)
    assert cid.startswith("h2-go-dock~")
    assert code == 0 and "c is sound: 1 lone trial (its hash " in out and f"entry 1 ({cid}), lekiwi: 1 trial" in out
    (trial,) = RTB.check(path).trials
    assert (trial.id, trial.case, trial.robot, trial.label) == (f"1-{cid}-lekiwi-seed0", CHAIN, "lekiwi", cid)
    (spaced,) = RTB.check(bench("house @ hall :go : kitchen ,dock", "holybro_x500")).trials
    assert (spaced.id, spaced.robot) == (f"1-{cid}-holybro_x500-seed0", "holybro_x500")


@pytest.mark.parametrize("command", [("check",), ("run",), ("up",), ("dev", "play"), ("dev", "gates")])
@pytest.mark.parametrize("chain, why", [("house@hall/0: fly:kitchen", "no block 'fly'"),
                                        ("house@hall/0: go:attic, dock", "no place 'attic' in world house"),
                                        ("house@hall/0: go:kitchen, find:blue_whale", "blue_whale")])
def test_a_chain_the_composer_refuses_is_refused_by_every_command_with_its_message(capsys, tmp_path, command, chain,
                                                                                    why):
    named = chain
    if command[0] != "dev":
        named = tmp_path / "chain.yaml"
        named.write_text(json.dumps(bench(chain)), encoding="utf-8")
    code, out, err = rtb(capsys, *command, named)
    assert code == 2 and out == ""
    assert why in err and repr(chain) in err and "Traceback" not in err
    assert err.startswith("rtb: ") and "usage:" not in err  # the command line's form was not at fault


def test_a_robot_that_cannot_attempt_a_chain_is_na_with_why():
    """The TurtleBot3 has no arm."""
    chain = "house@living_e/180: pickup:red_cup"
    trials = RTB.check(bench(chain, "lekiwi", "turtlebot3", seeds=(0, 1))).trials
    assert [(t.id, t.case) for t in trials if not t.na] == [
        (f"1-{chain_id(chain)}-lekiwi-seed{s}", chain) for s in (0, 1)]
    armless = [t for t in trials if t.na]
    assert len(armless) == 2 and all(t.robot == "turtlebot3" and "pickup" in t.na[0] for t in armless)


# ---------------------------------------------------------------------------------------------------- each task's clock
def test_check_shows_assignment_and_episode_clocks_without_changing_the_file(capsys, tmp_path):
    path = tmp_path / "chain.yaml"
    original = json.dumps({**bench(CHAIN, "turtlebot3", seeds=[0, 1]), "conditions": {"limit_s": 73}})
    path.write_text(original)
    # The short form normally derives a deadline from navigation time.
    assert RTB.check(bench(CHAIN, "turtlebot3")).trials[0].task_limits_s != (73, 73)
    base = RTB.check(path)
    assert [t.task_limits_s for t in base.trials] == [(73, 73)] * 2
    code, out, _ = rtb(capsys, "check", path, "--limit-s", 15.5, "--json")
    preview = json.loads(out)
    assert code == 0 and preview["hash"] != base.bench.hash
    assert preview["hash"] == RTB.check(path, limit_s=15.5).bench.hash
    for row in preview["trials"]:
        assert row["task_limits_s"] == [15.5, 15.5]
        assert row["limit_s"] == 35  # two assignments plus the four-second judging window
    assert path.read_text() == original


def test_scale_uses_each_robots_clock_and_replaces_the_bench_override(capsys, tmp_path):
    body = bench(CHAIN, "lekiwi", "turtlebot3")
    path = tmp_path / "chain.yaml"
    path.write_text(json.dumps({**body, "conditions": {"limit_s": 73}}))
    code, out, _ = rtb(capsys, "check", path, "--time-scale", 0.5, "--json")
    assert code == 0
    preview = json.loads(out)
    assert [(r["task_limits_s"], r["limit_s"]) for r in preview["trials"]] == [([120, 60], 184), ([140, 70], 214)]
    assert preview["hash"] == RTB.check(path, time_scale=0.5).bench.hash != RTB.check(path).bench.hash
    scaled = {**body, "conditions": {"time_scale": 0.5}}
    assert [t.said() for t in RTB.check(scaled).trials] == preview["trials"]
    assert RTB.check(scaled, limit_s=60).trials[0].task_limits_s == (60, 60)
    assert rtb(capsys, "check", path, "--time-scale", 2, "--limit-s", 73)[0] == 2
    with pytest.raises(RTB.Refused, match="either limit_s or time_scale"):
        RTB.check(body, limit_s=73, time_scale=2)


@pytest.mark.parametrize("seconds", [0, -2, float("inf"), float("nan"), True, 1e308])
def test_invalid_limits_are_refused_before_launch(seconds):
    with pytest.raises(RTB.Refused, match="time_scale"):
        RTB.check(bench(CHAIN), time_scale=seconds)
    with pytest.raises(RTB.Refused, match="limit_s"):
        RTB.check(bench(CHAIN), limit_s=seconds)
    with pytest.raises(RTB.Refused, match="limit_s"):
        RTB.check({**bench(CHAIN), "conditions": {"limit_s": seconds}})


@pytest.mark.parametrize("flag, value, limits", [("--limit-s", 0.35, [0.35, 0.35]),
                                                 ("--time-scale", 0.0025, [0.7, 0.35])])
def test_each_timed_out_assignment_leaves_the_next_its_full_budget(capsys, tmp_path, flag, value, limits):
    code, out, _ = rtb(capsys, "run", CHAIN, "--robot", "turtlebot3", "--solver", "still",
                       "--clock", "step_locked", flag, value, "--out", tmp_path, "--json")
    result = json.loads(out)
    assert code == 1 and not result["leaderboard_eligible"]
    assert [t["given_t"] for t in result["tasks"]] == [0, limits[0]]
    assert [t["limit_s"] for t in result["tasks"]] == pytest.approx(limits)
    assert all(not t["success"] and t["score"]["value"] == 0 for t in result["tasks"])
    meta = json.loads((tmp_path / "trial.json").read_text())
    source = tmp_path / "source.yaml"
    source.write_text(json.dumps(bench(CHAIN, "turtlebot3")))
    assert for_video(meta, source).limits() == pytest.approx(limits)


@pytest.mark.parametrize("option, value", [("--limit-s", 0.5), ("--time-scale", 0.0125)])
def test_sweep_honors_the_same_clock_across_seeds(capsys, option, value):
    code, out, _ = rtb(capsys, "sweep", REPO / "tests/fixtures/f01.yaml", "--solver", "still",
                       "--workers", 1, "--count", 2, option, value, "--json")
    assert code == 0
    rows = json.loads(out)["trials"]
    assert [(t["limit_s"], t["sim_time_s"]) for t in rows] == [(0.5, 0.5)] * 2


# --------------------------------------------------------------------------------------------------- its way to a world
# Named `body`: an item parametrised by `robot` runs in the world lane, and this one needs no running robot
@pytest.mark.parametrize("body", ["holybro_x500", "lekiwi", "turtlebot3"])
def test_a_trials_world_is_given_a_chains_text_unchanged_on_its_command_line(body, tmp_path, monkeypatch):
    """One argument, as the user typed it. A file is named by its path from the repository's root, where the image
    holds it."""
    chain = "house@hall/0:  go:kitchen ,dock"
    monkeypatch.chdir(tmp_path)  # at the repository's root a chain read as a path would come out the same
    argv = seal.Trial(chain, 0, tmp_path / "out", robot=body, limit_s=40.0).serve_argv()
    assert argv[0] == chain and argv[argv.index("--seed") + 1] == "0"
    assert argv[argv.index("--limit-s") + 1] == "40.0"
    file = seal.Trial(Path(REPO, "cases", "h1-go.yaml"), 0, tmp_path / "out", robot=body).serve_argv()
    assert file[0] == "cases/h1-go.yaml"
    assert [a for a in argv[1:] if a not in ("--limit-s", "40.0")] == file[1:]  # the rest is the trial's


def test_a_case_file_outside_the_repository_is_mounted_read_only_for_an_image(tmp_path):
    outside = tmp_path / "mine.yaml"
    outside.write_text((REPO / "cases" / "h1-go.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    arg = CaseArg.of(outside)
    assert not arg.in_repository
    assert arg.inside().startswith(f"{CONTENT_MOUNT}/") and arg.inside().endswith("/mine.yaml")
    assert arg.host_ref() == str(outside.resolve())
    assert arg.docker_mount() == ["-v", f"{outside.resolve()}:{arg.inside()}:ro"]

    trial = seal.Trial(outside, 0, tmp_path / "out", robot="holybro_x500")
    assert trial.serve_argv()[0] == arg.inside()
    assert trial._case_mounts() == arg.docker_mount()


def test_a_baseline_is_a_pinned_cases_and_a_chain_is_refused_one(capsys, monkeypatch):
    for starts in ("call", "image"):
        monkeypatch.setattr(world, starts, lambda *a, **k: pytest.fail("something ran for a chain's baseline"))
    before = sorted(BASELINES.rglob("*.json"))
    code, out, err = rtb(capsys, "dev", "baseline", CHAIN, "--robot", "holybro_x500")
    assert code == 2 and out == "" and err.startswith("rtb: ") and "usage:" not in err
    assert "a baseline is the record of a pinned case" in err and "cases/shipped.yaml" in err and repr(CHAIN) in err
    assert sorted(BASELINES.rglob("*.json")) == before


# ----------------------------------------------------------------------------------------------------------- its replay
def run_folder(root: Path) -> Path:
    """The one run folder under `root`, laid out as `runner.episode_dir` does: case, robot, run."""
    (folder,) = root.glob("*/*/*")
    return folder


def test_a_chains_play_keeps_its_expanded_case_under_its_id_and_replays(capsys, monkeypatch, tmp_path):
    """The X500 in MuJoCo, doing nothing, each task cut to a second. The replay reads the kept case and no file."""
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    chain = "house@hall/0: go:kitchen, go:front_door"
    code, out, _ = rtb(capsys, "dev", "play", chain, "--robot", "holybro_x500", "--agent", "do-nothing",
                       "--limit-s", "1")
    ran = json.loads(out)
    assert code == 1 and ran["case"] == chain_id(chain) and ran["success"] is False
    folder = run_folder(tmp_path)
    assert folder.relative_to(tmp_path).parts[:2] == (chain_id(chain), "holybro_x500")
    kept = json.loads((folder / "trial.json").read_text(encoding="utf-8"))["case"]
    assert kept["id"] == chain_id(chain)
    assert [t["say"] for t in kept["tasks"]] == ["Go to the kitchen.", "Go to the front door."]
    code, out, _ = rtb(capsys, "dev", "replay", str(folder), "--here")
    replayed = json.loads(out)
    assert (code, replayed["differences"], replayed["trace_recorded"], replayed["trace_apart_t"]) == (0, [], True, None)


def test_a_scripted_run_of_several_tasks_replays_to_its_last_tasks_hold(capsys, monkeypatch, tmp_path):
    """Each task but the last gives way to the next at its hold, and the replay stops where the run did."""
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    code, out, _ = rtb(capsys, "dev", "play", str(REPO / "tests" / "fixtures" / "f02.yaml"))
    ran = json.loads(out)
    assert code == 0 and [t["success"] for t in ran["tasks"]] == [True, True]
    code, out, _ = rtb(capsys, "dev", "replay", str(run_folder(tmp_path)), "--here")
    replayed = json.loads(out)
    assert (code, replayed["differences"], replayed["trace_apart_t"]) == (0, [], None)


# ----------------------------------------------------------------------------------- a robot that runs in a stack alone
def lane(monkeypatch, answer) -> list:
    """The world lane's containers stood in for: each call is recorded, and `answer(args)` is what its function returns
    or raises."""
    asked = []

    def call(robot, function, args, *, out=None, docker_args=()):
        asked.append({"robot": robot, "function": function.__name__, "args": args, "out": out})
        return answer(args)

    monkeypatch.setattr(world, "image", lambda robots: "world")
    monkeypatch.setattr(world, "call", call)
    return asked


def void(args) -> dict:
    raise RunVoid([{"failure": "answer_late", "why": "the machine"}])


def row(args, success: bool) -> dict:
    return {"agent": args[3], "seed": args[2], "success": success, "time_to_success_s": 60.0 if success else None,
            "safety": {}, "clock": {}}


def test_a_kits_gates_are_a_stack_for_each_episode_judged_as_here(monkeypatch, capsys, tmp_path):
    """The reference and then doing nothing, on every dev seed. A run its host voided is run again and not judged."""
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    voided = []

    def once_void(args):  # the reference's seed 1 is void the first time
        if args[2:4] == [1, "reference"] and not voided:
            voided.append(args)
            return void(args)
        return row(args, args[3] == "reference")

    asked = lane(monkeypatch, once_void)
    code, out, _ = rtb(capsys, "dev", "gates", PICKUP, "--robot", "lekiwi")
    said = json.loads(out)
    assert code == 0 and said["gates_pass"] and said["reference_passes_all"] and said["do_nothing_fails_all"]
    assert said["case"] == chain_id(PICKUP) and said["robot"] == "lekiwi"
    runs = [(a, s) for a in ("reference", "do-nothing") for s in (0, 1, 2)]
    assert [(e["agent"], e["seed"]) for e in said["episodes"]] == runs
    assert {(a["robot"], a["function"], a["args"][0]) for a in asked} == {("lekiwi", "episode", PICKUP)}
    assert sorted((a["args"][3], a["args"][2]) for a in asked) == sorted([*runs, ("reference", 1)])
    assert len({a["out"] for a in asked}) == 6  # the void one's second try has its first's folder


@pytest.mark.parametrize("answer, code, said", [
    (lambda args: row(args, args[2] != 2), 1, None),  # a reference that fails a seed
    (lambda args: row(args, True), 1, None),  # doing nothing passes
    (void, 2, "answer_late"),
    (lambda args: void(args) if args[2:4] == [1, "reference"] else row(args, args[3] == "reference"), 2,
     "that counted")])
def test_gates_fail_or_have_no_verdict_where_a_run_never_counted(monkeypatch, capsys, answer, code, said):
    lane(monkeypatch, answer)
    got, out, err = rtb(capsys, "dev", "gates", PICKUP, "--robot", "lekiwi", "--no-save")
    assert got == code
    if said is None:
        assert json.loads(out)["gates_pass"] is False
    else:
        assert out == "" and "void" in err and said in err


def test_play_of_a_kit_that_runs_only_in_the_world_image_is_one_episode_in_a_stack_with_its_options_and_limit(
        monkeypatch, capsys, tmp_path):
    """A file is named from the repository's root, wherever the command stands."""
    monkeypatch.chdir(REPO / "cases")
    asked = lane(monkeypatch, lambda args: row(args, True))
    code, out, _ = rtb(capsys, "dev", "play", "h1-go.yaml", "--robot", "lekiwi", "--seed", "2", "--agent", "do-nothing",
                       "--limit-s", "5", "--robot-opt", "camera=false", "--no-save")
    assert code == 0 and json.loads(out)["seed"] == 2
    assert asked == [{"robot": "lekiwi", "function": "episode", "out": None,
                      "args": ["cases/h1-go.yaml", "lekiwi", 2, "do-nothing", 5.0, {"camera": False}, False, None]}]


def test_the_world_lanes_episode_in_the_image_runs_the_chain_it_is_named_with_the_limit_and_options_handed_on():
    """As a container calls it."""
    chain = "house@hall/0: go:kitchen, go:front_door"
    r = world.episode(chain, "holybro_x500", 1, "do-nothing", 1.0, {"camera": False}, False)
    assert (r["case"], r["robot"], r["seed"], r["agent"]) == (chain_id(chain), "holybro_x500", 1, "do-nothing")
    assert r["success"] is False and [t["limit_s"] for t in r["tasks"]] == [1.0, 1.0]
    assert [t["given_t"] for t in r["tasks"]] == [0, 1] and r["sim_time_s"] == 2
