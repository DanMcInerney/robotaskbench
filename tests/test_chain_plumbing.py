"""A chain's text wherever a case file's path goes (rtb/core/case_arg.py): a bench file and the command line, the
command line each world is given (`python -m rtb.trial`: the trial's container, the real-time host's, a world served
to a test), a world lane's call, a run's plan and its trials' ids, and a played trial's folder and its replay. No stack
and no container: Docker and the world's process are recorders here, and the one episode in MuJoCo is a second long.
The stack's side is tests/test_chain_stack.py (a chain on LeKiwi's stack, by hand)."""

import json
from pathlib import Path

import pytest

import rtb as RTB
from rtb.__main__ import main
from rtb.core import runner
from rtb.core.case import load_case
from rtb.core.case_arg import CaseArg
from rtb.core.compose import chain_id
from rtb.core.reference_time import BASELINES
from rtb.core.world import REPO
from rtb.trial import trial as seal
from rtb.testing import served as serve
from rtb.trial import bed as testbed
from rtb.box.solver import Solver
from rtb.trial.play import play
from rtb.hosts.realtime import lane as world
from rtb.testing import baselines, processes

pytestmark = pytest.mark.contract

CHAIN = "house@hall/0: go:kitchen, dock"


def made_id(shape: str, chain: str) -> str:
    """A chain's id, which is the composer's to make (tests/test_compose.py holds its rule) and begins with the
    chain's shape: what every place downstream must name the chain by."""
    made = chain_id(chain)
    assert made.startswith(shape + "~"), made
    return made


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
    """`rtb check` of a file whose case is a chain's text says it is sound; its trials are told the text and filed
    under the chain's id, however the text is spaced, on its own robot or one swapped in."""
    path = tmp_path / "chain.yaml"
    path.write_text(json.dumps(bench(CHAIN)), encoding="utf-8")
    code, out, _ = rtb(capsys, "check", path)
    cid = made_id("h2-go-dock", "house@hall/0: go:kitchen, dock")
    assert code == 0 and "c is sound: 1 lone trial (its hash " in out and f"entry 1 ({cid}), lekiwi: 1 trial" in out
    (trial,) = RTB.check(path).trials
    assert (trial.id, trial.case, trial.robot, trial.label) == (f"1-{cid}-lekiwi-seed0", CHAIN, "lekiwi", cid)
    (spaced,) = RTB.check(bench("house @ hall :go : kitchen ,dock", "crazyflie")).trials
    assert (spaced.id, spaced.robot) == (f"1-{cid}-crazyflie-seed0", "crazyflie")


@pytest.mark.parametrize("chain, why", [("house@hall/0: fly:kitchen", "no block 'fly'"),
                                        ("house@hall/0: go:attic, dock", "no place 'attic' in world house"),
                                        ("house@hall/0: go:kitchen, find:blue_whale", "blue_whale")])
@pytest.mark.parametrize("command", [("check",), ("run",), ("up",), ("dev", "play"), ("dev", "gates")])
def test_a_chain_the_composer_refuses_is_refused_by_every_command_with_its_message(capsys, tmp_path, command, chain,
                                                                                    why):
    """A bench file's chain by `rtb check`, `run` and `up`, and the chain itself by the maintainers' `dev play` and
    `dev gates`: before anything is built."""
    named = chain
    if command[0] != "dev":
        named = tmp_path / "chain.yaml"
        named.write_text(json.dumps(bench(chain)), encoding="utf-8")
    code, out, err = rtb(capsys, *command, named)
    assert code == 2 and out == ""
    assert why in err and repr(chain) in err and "Traceback" not in err
    assert err.startswith("rtb: ") and "usage:" not in err  # the reason alone: the command line's form was not at fault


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


def test_standard_assignment_clocks_include_the_floor_and_fixed_judging_windows():
    trials = RTB.check(REPO / "suites/standard/standard.yaml").trials
    assert len(trials) == 80
    limits = [s for t in trials for s in t.task_limits_s]
    assert len(limits) == 146 and min(limits) == 180
    assert sum(t.limit_s for t in trials) == 36517
    assert (trials[-1].task_limits_s, trials[-1].limit_s) == ((280, 280), 563)
    assert (trials[4].task_limits_s, trials[4].limit_s) == ((200, 200, 200), 606)
    assert (trials[8].task_limits_s, trials[8].limit_s) == ((270, 180), 453)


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
    from rtb.record.inputs import for_video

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


def test_baseline_refuses_a_chain_and_says_to_pin_it_as_a_file_first(capsys, monkeypatch):
    """A baseline is a pinned case's: nothing runs and no file is written, by the command or by `record`."""
    for module, starts in ((processes, "call"), (world, "call"), (world, "image")):
        monkeypatch.setattr(module, starts, lambda *a, **k: pytest.fail("something ran for a chain's baseline"))
    before = sorted(BASELINES.rglob("*.json"))
    code, out, err = rtb(capsys, "dev", "baseline", CHAIN, "--robot", "crazyflie")
    assert code == 2 and out == ""
    assert "a baseline is the record of a pinned case" in err and "cases/shipped.yaml" in err and repr(CHAIN) in err
    assert err.startswith("rtb: ") and "usage:" not in err
    with pytest.raises(ValueError, match="a baseline is the record of a pinned case"):
        baselines.record(CHAIN, "crazyflie")
    assert sorted(BASELINES.rglob("*.json")) == before


# one on this host and two on the real-time host, each sealed with its camera off (the seal's default). Named `body`: an item parametrised by `robot` runs in
# the world lane (tests/conftest.py), and this one needs no running robot
@pytest.mark.parametrize("body", ["crazyflie", "lekiwi", "turtlebot3"])
def test_a_trials_world_is_given_a_chains_text_unchanged_on_its_command_line(body, tmp_path, monkeypatch):
    """The world container's `python -m rtb.trial` has the chain's text as its case, one argument, as the user typed
    it; a file is still named by its path from the repository's root, which is where the image holds it."""
    chain = "house@hall/0:  go:kitchen ,dock"  # as typed: the image expands it, so nothing here rewrites it
    monkeypatch.chdir(tmp_path)  # from anywhere: at the repository's root a chain read as a path would come out the same
    argv = seal.Trial(chain, 0, tmp_path / "out", robot=body, limit_s=40.0).serve_argv()
    assert argv[0] == chain and argv[argv.index("--seed") + 1] == "0"
    assert argv[argv.index("--limit-s") + 1] == "40.0" and "--sealed" in argv
    file = seal.Trial(Path(REPO, "cases", "h1-go.yaml"), 0, tmp_path / "out", robot=body).serve_argv()
    assert file[0] == "cases/h1-go.yaml"
    assert [a for a in argv[1:] if a not in ("--limit-s", "40.0")] == file[1:]  # the rest is the trial's, not the case's


def test_a_case_file_outside_the_repository_is_mounted_read_only_for_an_image(tmp_path):
    """External case files outside RTB's repository are no longer refused: they mount read-only at
    `/rtb-content/<digest>/<filename>` and pass that mounted path into the world container."""
    from rtb.core.case_arg import CONTENT_MOUNT

    outside = tmp_path / "mine.yaml"
    outside.write_text((REPO / "cases" / "h1-go.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    arg = CaseArg.of(outside)
    assert not arg.in_repository
    assert arg.inside().startswith(f"{CONTENT_MOUNT}/") and arg.inside().endswith("/mine.yaml")
    assert arg.host_ref() == str(outside.resolve())
    assert arg.docker_mount() == ["-v", f"{outside.resolve()}:{arg.inside()}:ro"]

    trial = seal.Trial(outside, 0, tmp_path / "out", robot="crazyflie")
    assert trial.serve_argv()[0] == arg.inside()
    assert trial._case_mounts() == arg.docker_mount()


def test_a_world_lanes_call_is_given_a_chains_text_and_the_image_loads_the_same_case(monkeypatch, tmp_path):
    """The runs of a robot that runs only in the world image: each container's call has the chain's text as its case.
    The containers are stood in for; what a function in the image makes of that name is the next test's."""
    asked = lane(monkeypatch, lambda args: {"seed": args[2], "success": True})
    monkeypatch.chdir(tmp_path)  # from anywhere: at the repository's root a chain read as a path would come out the same
    got = world.episodes(CHAIN, "turtlebot3", [("reference", 0), ("reference", 1)])
    assert [r["seed"] for r in got] == [0, 1]
    assert sorted((a["robot"], a["function"], a["args"][:4]) for a in asked) == [
        ("turtlebot3", "episode", [CHAIN, "turtlebot3", seed, "reference"]) for seed in (0, 1)]
    # a file's call is its path from the repository's root, as before, and loads its file there
    world.episodes(REPO / "cases" / "h1-go.yaml", "turtlebot3", [("reference", 0)])
    assert asked[2]["args"][:3] == ["cases/h1-go.yaml", "turtlebot3", 0]


@pytest.mark.parametrize("named, case_id", [(CHAIN, None), ("cases/h1-go.yaml", "h1-go")])
def test_the_world_lanes_function_in_the_image_runs_the_case_its_call_names(monkeypatch, tmp_path, named, case_id):
    """The lane's `reference`, as a container calls it with the name the host sent: the case its run is given is the
    chain's, expanded there, or the file's under the repository's root, wherever the process stands. The run itself is
    stood in for."""
    ran = []
    monkeypatch.setattr(runner, "reference_run",
                        lambda make, case, seed, keep, clock: ran.append((case, seed, clock)) or {"seed": seed})
    monkeypatch.chdir(tmp_path)
    assert world.reference(named, "turtlebot3", 7) == {"seed": 7}
    ((there, seed, clock),) = ran
    assert (seed, there.robot.name, clock) == (7, "turtlebot3", "fast")
    assert there.id == (case_id or chain_id(CHAIN))
    if case_id is None:
        assert [t.say for t in there.tasks] == ["Go to the kitchen.",
                                                "Go to the orange mat and stop on it; if you fly, land on it."]


def test_a_chains_text_wrapped_in_a_path_is_refused_as_the_file_it_is_not(tmp_path, monkeypatch):
    """A `Path` is a file's: a chain's text made into one names no file, and is refused where it comes in, by the seal,
    the test bed and the world lane alike, instead of reaching a world as some other name. Unwrapped, the same text is
    the chain."""
    monkeypatch.chdir(REPO)  # where a chain read as a path would come out as the same text
    def started(*a, **k):
        pytest.fail("something was built or started for a name that is no case's")

    monkeypatch.setattr(seal, "build", started)
    monkeypatch.setattr(seal.Trial, "__enter__", started)
    monkeypatch.setattr(world, "image", started)
    monkeypatch.setattr(serve.subprocess, "Popen", started)
    assert CaseArg.of(CHAIN).chain == CHAIN and CaseArg.of(CHAIN).inside() == CHAIN

    def bed():
        with testbed.testbed(Path(CHAIN), load_case(CHAIN), 0, run_dir=tmp_path / "bed"):
            pass

    for wrapped in (lambda: seal.Trial(Path(CHAIN), 0, tmp_path / "out", robot="crazyflie"), bed,
                    lambda: world.episodes(Path(CHAIN), "turtlebot3", [("reference", 0)]),
                    lambda: serve.WorldServer(Path(CHAIN), "lekiwi", 0, "mujoco", tmp_path)):
        with pytest.raises(FileNotFoundError, match="a chain's text is given as text, never as a path"):
            wrapped()


def test_rtb_up_of_a_chain_gives_a_real_time_kits_world_the_chains_text(tmp_path, monkeypatch, capsys):
    """`rtb up` of a file whose trial is a chain on the TurtleBot3, the test bed of a robot on the real-time host, with
    Docker a recorder (tests/test_testbed_ready.py's): the world's container is started with the chain's text as its
    case, one argument, as typed, and the record the test bed leaves has the chain's id."""
    from test_testbed_ready import recorded_test_bed, serve as up

    out = tmp_path / "run"
    chain = "house@hall/0:  go:kitchen ,dock"
    docker = recorded_test_bed(out, monkeypatch, result=None)
    monkeypatch.setattr(testbed, "RESULT_WAIT_S", 0.0)
    monkeypatch.chdir(tmp_path)
    code = up(out, chain, {"cameras": False})
    (world,) = [args for args in docker if args[0] == "run" and "-d" in args and any(a.startswith("rtb-world-") for a in args[:4])]
    assert world[world.index("rtb.trial") + 1] == chain and world[world.index("--robot") + 1] == "turtlebot3", world
    assert code == 2  # the stood-in world stops with no result
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["case"] == chain_id(chain)


def test_a_world_served_to_a_test_is_started_with_the_chains_text(monkeypatch, tmp_path):
    """A world's own process served to a test (rtb/testing/served.py): its command line has the chain's text, and a
    file's path made absolute, since the process starts at the repository's root. The process is stood in for."""
    started = []

    class Process:
        def __init__(self, cmd, **kw):
            started.append(cmd)

    monkeypatch.setattr(serve, "Child", Process)
    monkeypatch.chdir(REPO / "cases")
    serve.WorldServer(CHAIN, "lekiwi", 0, "mujoco", tmp_path)
    serve.WorldServer(Path("h1-go.yaml"), "lekiwi", 0, "mujoco", tmp_path)
    assert started[0][1:4] == ["-m", "rtb.trial", CHAIN]
    assert started[1][1:4] == ["-m", "rtb.trial", str(REPO / "cases" / "h1-go.yaml")]


def test_a_runs_plan_files_a_chain_by_its_id_and_says_which_robots_cannot_attempt_it():
    """A bench file's `case:` takes a chain's text: its trials are planned from the chain's case, a machine is told the
    text, each trial's id (its folder in the run's) has the chain's id, and a robot that cannot attempt it is N/A with
    why. The TurtleBot3 has no arm."""
    chain = "house@living_e/180: pickup:red_cup"
    cid = made_id("h1-pickup", chain)
    trials = RTB.check(bench(chain, "lekiwi", "turtlebot3", seeds=(0, 1))).trials
    assert [(t.id, t.case) for t in trials if not t.na] == [(f"1-{cid}-lekiwi-seed{s}", chain) for s in (0, 1)]
    armless = [t for t in trials if t.na]
    assert [t.id for t in armless] == [f"1-{cid}-turtlebot3-seed{s}" for s in (0, 1)]
    assert all("pickup" in t.na[0] for t in armless)


def test_a_trial_of_a_chain_no_robot_can_attempt_is_na_under_the_chains_id(tmp_path):
    """The trial loads the chain itself: a Pickup for a robot with no arm starts nothing, and its record has the
    chain's id."""
    chain = "house@living_e/180: pickup:red_cup"
    record = play(chain, "turtlebot3", 0, Solver(name="a"), tmp_path)
    assert record["case"] == made_id("h1-pickup", chain) and record["result"]["status"] == "n/a"


def run_folder(root: Path) -> Path:
    """The one run folder under `root`, laid out as `runner.episode_dir` does: case, robot, run."""
    (folder,) = root.glob("*/*/*")
    return folder


def test_a_chains_play_keeps_its_expanded_case_under_its_id_and_replays(capsys, monkeypatch, tmp_path):
    """`rtb dev play` of a chain in MuJoCo (the Crazyflie doing nothing, each task cut to a second): its folder is under
    the chain's id, the case beside it is the chain expanded, and `rtb dev replay` of the folder, which reads that case
    and no file, reproduces the run."""
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    chain = "house@hall/0: go:kitchen, go:front_door"
    cid = made_id("h2-go-go", chain)
    code, out, _ = rtb(capsys, "dev", "play", chain, "--robot", "crazyflie", "--agent", "do-nothing", "--limit-s", "1")
    ran = json.loads(out)
    assert code == 1 and ran["case"] == cid and ran["success"] is False
    folder = run_folder(tmp_path)
    assert folder.relative_to(tmp_path).parts[:2] == (cid, "crazyflie")
    kept = json.loads((folder / "trial.json").read_text(encoding="utf-8"))["case"]
    assert kept["id"] == cid and [t["say"] for t in kept["tasks"]] == ["Go to the kitchen.", "Go to the front door."]
    assert ran["robot"] == "crazyflie" and [m["name"] for m in kept["movers"]] == ["resident", "guest", "dog"]  # the cast
    code, out, _ = rtb(capsys, "dev", "replay", str(folder), "--here")
    replayed = json.loads(out)
    assert (code, replayed["differences"], replayed["trace_recorded"], replayed["trace_apart_t"]) == (0, [], True, None)


def test_a_scripted_run_of_several_tasks_replays_to_its_last_tasks_hold(capsys, monkeypatch, tmp_path):
    """The reference's run of a case with two tasks (the fake plant's f02) replays whole: each task but the last
    gives way to the next at its hold, and the replay stops where the run did, at the last one's."""
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    code, out, _ = rtb(capsys, "dev", "play", str(REPO / "tests" / "fixtures" / "f02.yaml"))
    ran = json.loads(out)
    assert code == 0 and [t["success"] for t in ran["tasks"]] == [True, True]
    code, out, _ = rtb(capsys, "dev", "replay", str(run_folder(tmp_path)), "--here")
    replayed = json.loads(out)
    assert (code, replayed["differences"], replayed["trace_apart_t"]) == (0, [], None)


PICKUP = "house@living_e/180: go:kitchen, pickup:red_cup"


def lane(monkeypatch, answer) -> list:
    """The world lane's containers stood in for: each `call` is recorded, and `answer(args)` is what a container's
    function returns for its arguments, or `world.Voided`."""
    asked = []

    def call(robot, function, args, out=None):
        asked.append({"robot": robot, "function": function.__name__, "args": args, "out": out})
        got = answer(args)
        return got if isinstance(got, world.Voided) else world.Returned(got)

    monkeypatch.setattr(world, "image", lambda robots: "world")
    monkeypatch.setattr(world, "call", call)
    return asked


VOID = world.Voided([{"failure": "answer_late", "why": "the machine"}])


def row(args, success: bool) -> dict:
    return {"agent": args[3], "seed": args[2], "success": success, "time_to_success_s": 60.0 if success else None,
            "safety": {}, "clock": {}}


def test_gates_of_a_kit_that_runs_only_in_the_world_image_runs_each_episode_in_a_stack_and_judges_as_here(
        monkeypatch, capsys, tmp_path):
    """`rtb dev gates <chain> --robot lekiwi`: LeKiwi runs on the real-time host, so each episode of the gates is a call in
    a stack of its own, given the chain's text, the reference on every dev seed and then doing nothing; the verdict
    is the one the gates give in this process, pass and fail. A run its host voided is run again and not judged."""
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    voided = []

    def once_void(args):  # the reference's seed 1 is void the first time
        if args[2:4] == [1, "reference"] and not voided:
            voided.append(args)
            return VOID
        return row(args, args[3] == "reference")

    asked = lane(monkeypatch, once_void)
    code, out, _ = rtb(capsys, "dev", "gates", PICKUP, "--robot", "lekiwi")
    said = json.loads(out)
    assert code == 0 and said["gates_pass"] and said["reference_passes_all"] and said["do_nothing_fails_all"]
    assert said["case"] == chain_id(PICKUP) and said["robot"] == "lekiwi"
    assert [(e["agent"], e["seed"]) for e in said["episodes"]] == [(a, s) for a in ("reference", "do-nothing") for s in (0, 1, 2)]
    runs = [[PICKUP, "lekiwi", s, a, None, {}, True] for a in ("reference", "do-nothing") for s in (0, 1, 2)]
    void = [PICKUP, "lekiwi", 1, "reference", None, {}, True]
    assert {(a["robot"], a["function"]) for a in asked} == {("lekiwi", "episode")}
    assert sorted((a["args"] for a in asked), key=str) == sorted([*runs, void], key=str)
    outs = {str(a["args"]): a["out"] for a in asked}
    assert len(set(outs.values())) == 6 and [a["out"] for a in asked if a["args"] == void] == [outs[str(void)]] * 2
    assert {p.relative_to(tmp_path).parts[:2] for p in outs.values()} == {(chain_id(PICKUP), "lekiwi")}
    # the gates fail as they do here: a reference that fails a seed, or doing nothing that passes one
    for passes in (lambda args: args[2] != 2, lambda args: True):
        lane(monkeypatch, lambda args, passes=passes: row(args, passes(args)))
        code, out, _ = rtb(capsys, "dev", "gates", PICKUP, "--robot", "lekiwi", "--no-save")
        assert code == 1 and json.loads(out)["gates_pass"] is False
    # every try void: nothing is judged, so there is no verdict
    lane(monkeypatch, lambda args: VOID)
    code, out, err = rtb(capsys, "dev", "gates", PICKUP, "--robot", "lekiwi", "--no-save")
    assert code == 2 and out == "" and "void" in err and "answer_late" in err and "that counted" not in err
    # one run's tries void and the others': nothing is judged, and what the others did is said
    lane(monkeypatch, lambda args: VOID if args[2:4] == [1, "reference"] else row(args, args[3] == "reference"))
    code, out, err = rtb(capsys, "dev", "gates", PICKUP, "--robot", "lekiwi", "--no-save")
    (said,) = [line for line in err.splitlines() if "that counted" in line]
    assert code == 2 and out == "" and [(r["agent"], r["seed"], r["success"]) for r in json.loads(
        said[said.index("["):])] == [("reference", 0, True), ("reference", 2, True),
                                     *(("do-nothing", s, False) for s in (0, 1, 2))]


def test_play_of_a_kit_that_runs_only_in_the_world_image_is_one_episode_in_a_stack_with_its_options_and_limit(
        monkeypatch, capsys, tmp_path):
    """`rtb dev play` there: one call, of the agent and the seed asked for, with `--limit-s` and `--robot-opt` handed on
    for the image to set, a file named from the repository's root as a chain is by its text; its exit is the
    episode's success."""
    monkeypatch.chdir(REPO / "cases")
    asked = lane(monkeypatch, lambda args: row(args, True))
    code, out, _ = rtb(capsys, "dev", "play", "h1-go.yaml", "--robot", "lekiwi", "--seed", "2", "--agent", "do-nothing",
                       "--limit-s", "5", "--robot-opt", "camera=false", "--no-save")
    assert code == 0 and json.loads(out)["seed"] == 2
    assert asked == [{"robot": "lekiwi", "function": "episode", "out": None,
                      "args": ["cases/h1-go.yaml", "lekiwi", 2, "do-nothing", 5.0, {"camera": False}, False]}]
    code, _, err = rtb(capsys, "dev", "play", PICKUP, "--robot", "lekiwi", "--clock", "realtime")
    assert code == 2 and "no --render or --clock" in err and len(asked) == 1


def test_the_world_lanes_episode_in_the_image_runs_the_chain_it_is_named_with_the_limit_and_options_handed_on():
    """The lane's `episode`, as a container calls it: the chain's text expanded there and run in MuJoCo (the Crazyflie,
    which this process can run, doing nothing), with the limit and the robot option the host handed on."""
    chain = "house@hall/0: go:kitchen, go:front_door"
    r = world.episode(chain, "crazyflie", 1, "do-nothing", 1.0, {"camera": False}, False)
    assert (r["case"], r["robot"], r["seed"], r["agent"]) == (chain_id(chain), "crazyflie", 1, "do-nothing")
    assert r["success"] is False and [t["limit_s"] for t in r["tasks"]] == [1.0, 1.0]
    assert [t["given_t"] for t in r["tasks"]] == [0, 1] and r["sim_time_s"] == 2
