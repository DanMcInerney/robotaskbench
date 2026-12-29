"""A trial's containers (rtb/trial/stack.py): the world's and each robot's, with Docker made up for the test and a keeper of
its own (tests/keeper_standin.py)."""

from __future__ import annotations

import json
import subprocess
import time

import pytest

from rtb.core.ending import Stopped, WorldCrashed, telling
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.hosts.realtime import BOOTED, MACHINE, ROBOT_CPU, ROOT, STACK, canary, volume_of
from rtb.hosts.realtime.asks import ask_of
from rtb.hosts.room import MachineUnready
from rtb.keeper import client
from rtb.kits.wire import realtime
from rtb.robots import KITS
from rtb.trial import stack as stacks
from rtb.trial import trial as seal
from rtb.trial.classify import classify

LEKIWI = realtime("lekiwi")


def after(args: tuple, flag: str) -> list[str]:
    return [b for a, b in zip(args, args[1:]) if a == flag]


def labels(args: tuple) -> dict:
    return dict(label.split("=", 1) for label in after(args, "--label"))


def cpus(args: tuple) -> set[int]:
    (text,) = after(args, "--cpuset-cpus")
    return {cpu for part in text.split(",") for cpu in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}


def until(true) -> None:
    for _ in range(500):
        if true():
            return
        time.sleep(0.01)
    assert true()


@pytest.fixture
def asked(monkeypatch):
    """The commands asked of Docker, which answers each with nothing."""
    commands = []
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: commands.append(args) or "")
    monkeypatch.setattr(docker_cli, "logs", lambda name: f"{name} said\n")
    monkeypatch.setattr(stacks, "_windows", lambda: False)
    return commands


def runs(asked) -> dict[str, tuple]:
    return {args[3]: args for args in asked if args[:2] == ("run", "-d")}


def stack_of(out, robots=("robot",), kit=LEKIWI, **kw) -> stacks.Stack:
    return stacks.Stack(dict.fromkeys(robots, kit), out, ["-m", "rtb"], **kw)


def test_a_trial_holds_its_room_from_before_its_boot_until_the_keeper_removed_what_it_made(
        tmp_path, monkeypatch, asked, keeper_here) -> None:
    monkeypatch.setattr(stacks, "BOOT_LOOK_S", 0.01)
    stack = stack_of(tmp_path).start()
    assert keeper_here.trials == {stack.tag: "Booting"}
    made = [args for args in asked if args[:2] in (("volume", "create"), ("run", "-d"))]
    assert all(labels(args).items() >= {"robotaskbench.keeper": "rtb-keeper-test", "robotaskbench.trial": stack.tag}.items()
               for args in made), made
    world, robot = runs(asked).values()
    room = json.loads((tmp_path / "machine" / stacks.ROOM).read_text(encoding="utf-8"))
    assert cpus(world) == cpus(robot) == set(room["rest"]) and room["worlds"]
    assert not {0, 12} & {*room["worlds"], *room["rest"]}, "a trial on a CPU that takes a GPU's interrupts"
    assert after(world, "--cpu-shares") == after(robot, "--cpu-shares") == ["4096"]  # four times any other container's
    assert f"{room['folder']}:{MACHINE}:ro" in world and f"{STACK}={stack.tag}" in world
    measured = stack.line.folder / stack.tag / ROBOT_CPU
    assert labels(robot)["robotaskbench.sample"] == f"{stack.tag}/{ROBOT_CPU}" and measured.exists()
    assert (stack.line.folder / canary.OUT).exists()

    (tmp_path / BOOTED).write_text("1.0\n", encoding="ascii")
    until(lambda: keeper_here.trials == {stack.tag: "Up"}
          and "boot_s" in json.loads((tmp_path / "machine" / stacks.ROOM).read_text()))
    measured.write_text('{"t": 1.0}\n')
    stack.stop()
    assert keeper_here.removed == [(stack.tag, None)] and keeper_here.trials == {}
    assert (tmp_path / "machine" / ROBOT_CPU).read_text() == '{"t": 1.0}\n'
    assert not any("rm" in args[:2] for args in asked), "only the keeper removes"


@pytest.mark.parametrize("robots", [("robot",), ("a", "b")], ids=["lone", "match"])
def test_each_robot_has_a_volume_of_its_own_and_cannot_write_its_cameras_pictures(tmp_path, asked, keeper_here, robots) -> None:
    stack = stack_of(tmp_path, robots).start()
    assert list(keeper_here.trials) == [stack.tag] and stack.line.ask == ask_of(LEKIWI, "lekiwi", robots=len(robots))
    world, *others = runs(asked).values()
    assert len(others) == len({*stack.volumes.values()}) == len(robots) == len({volume_of(r) for r in robots})
    mounted = []
    for name in robots:
        robot, volume, pictures = runs(asked)[stack.robot_names[name]], stack.volumes[name], stack.camera_volumes[name]
        mounted += [f"type=volume,source={volume},target={volume_of(name)}",
                    f"type=volume,source={pictures},target={volume_of(name)}/camera"]
        assert after(robot, "--mount") == [f"type=volume,source={volume},target={ROOT}",
                                           f"type=volume,source={pictures},target={ROOT}/camera,readonly"]
        samples = labels(robot)["robotaskbench.sample"]
        assert samples.endswith(f"{'' if name == 'robot' else name + '/'}{ROBOT_CPU}") and (stack.line.folder / samples).exists()
    assert after(world, "--mount") == mounted
    stack.stop()
    assert keeper_here.removed == [(stack.tag, None)] and keeper_here.trials == {}
    for name in robots:
        log = tmp_path / ("" if name == "robot" else name) / "robot" / "launcher.log"
        assert log.read_text().startswith(f"{stack.robot_names[name]} said")


@pytest.mark.host
@pytest.mark.parametrize("kit", [kit for kit in KITS if realtime(kit) is not None])
def test_only_the_burgers_world_may_take_a_real_time_priority_and_none_has_a_capability(kit, tmp_path, asked, keeper_here) -> None:
    for robots in (("robot",), ("a", "b")):
        asked.clear()
        stack_of(tmp_path / str(len(robots)), robots, realtime(kit)).start().stop()
        world, *_ = runs(asked).values()
        assert not any(a == "--privileged" or a.startswith("--cap-add") for a in world), world
        assert after(world, "--ulimit") == ([f"rtprio={realtime(kit).devices_priority}"] if kit == "turtlebot3" else []), world


def test_a_sealed_stack_is_its_trials_and_removes_only_its_own_things(tmp_path, asked, keeper_here) -> None:
    line = client.TrialLine("0c0c0c0c", ask_of(LEKIWI, "lekiwi"))
    stack = stack_of(tmp_path, line=line).start()
    assert list(keeper_here.trials) == ["0c0c0c0c"]
    stack.stop()
    (trial, only), = keeper_here.removed
    assert trial == "0c0c0c0c" and set(only) == {*runs(asked), *(a[-1] for a in asked if a[:2] == ("volume", "create"))}
    assert keeper_here.trials == {"0c0c0c0c": "Booting"}, "the trial is its seal's to end"
    line.close()


def test_a_start_that_failed_keeps_its_logs_when_it_is_stopped_again(tmp_path, monkeypatch, keeper_here) -> None:
    there = [True]

    def docker(*args, **kw):
        if args[:4] == ("run", "-d", "--name", stack.robot_name):
            raise subprocess.CalledProcessError(125, ["docker", *args], stderr="the robot's image is gone")
        return "exit 1, OOMKilled false" if args[:2] == ("inspect", "-f") else ""

    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(docker_cli, "logs", lambda name: "it said why\n" if there else "")
    monkeypatch.setattr(stacks, "_windows", lambda: False)
    stack = stack_of(tmp_path)
    with pytest.raises(RuntimeError, match="the robot's stack did not start: the robot's image is gone"):
        stack.start()
    there.clear()
    stack.stop()
    assert (tmp_path / "world" / "world.log").read_text(encoding="utf-8") == "it said why\nexit 1, OOMKilled false\n"
    assert (tmp_path / "robot" / "launcher.log").read_text(encoding="utf-8").startswith("it said why")
    assert keeper_here.removed == [(stack.tag, None)] and keeper_here.trials == {}


@pytest.mark.parametrize("admitted", [False, True])
def test_a_stack_stopped_before_it_started_keeps_no_log_and_lets_its_room_go(tmp_path, asked, keeper_here, admitted) -> None:
    stack = stack_of(tmp_path)
    if admitted:
        stack.admit()
        assert keeper_here.trials == {stack.tag: "Admitted"}
    stack.stop()
    assert [p.name for p in tmp_path.rglob("*.log") if p.name != "teardown.log"] == [] and keeper_here.trials == {}


def test_a_removal_that_failed_is_said_and_costs_neither_the_measurements_nor_the_room(tmp_path, asked, keeper_here, capsys) -> None:
    def refused(trial, only):
        raise RuntimeError("the daemon went away")

    stack = stack_of(tmp_path).admit()
    (stack.line.folder / canary.OUT).write_text('{"t": 1.0}\n')
    keeper_here._remove = keeper_here.server.remove = refused
    stack.stop()
    assert "the daemon went away" in (tmp_path / "machine" / "teardown.log").read_text(encoding="utf-8")
    assert "the daemon went away" in capsys.readouterr().err
    assert (tmp_path / "machine" / canary.OUT).exists()
    until(lambda: not keeper_here.trials)


def test_a_folder_used_again_has_none_of_the_earlier_runs_marks_and_all_its_results(tmp_path, asked, keeper_here) -> None:
    """A mark says how far a run has come: an earlier run's `cut` would take the agent's link down as it starts."""
    marks = ["booted", "agent-set", "cut", "cut-done", "cut-a", "cut-b", "cut-done-a", "cut-done-b"]
    kept = ["machine/cut.json", "world/result.json"]
    for name in (*marks, *kept):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("an earlier run's")
    stack = stack_of(tmp_path).admit()
    assert not any((tmp_path / name).exists() for name in marks) and all((tmp_path / name).exists() for name in kept)
    stack.stop()


@pytest.fixture
def playing(tmp_path, monkeypatch):
    """A trial whose world runs, and what Docker says of that world."""
    said = {}
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: said["state"] if docker_cli.STATE in args else "")
    trial = seal.Trial(REPO / "tests" / "fixtures" / "w01.yaml", 0, tmp_path, robot="holybro_x500")
    trial.up = trial.running = True
    return trial, said


def void(result: dict) -> str:
    record = {"problems": [], "notes": []}
    classify(record, result, "")
    failure = result["void"]["failure"]
    assert record["valid"] is False and record["problems"][0].startswith(f"void, {failure}: "), record
    return failure


def test_a_world_the_kernel_killed_is_void_by_dockers_word(playing, tmp_path) -> None:
    """A kill of a container's first process takes its cgroup's counts with it, and leaves no result."""
    trial, said = playing
    said["state"] = "false 137 true"
    result = trial.result(wait_s=0.0)
    assert void(result) == "memory_killed" and "ended the world's container" in result["void"]["why"]
    assert trial.ended == Stopped(137, True, None)
    said["state"] = "true 0 true"  # it still runs, with a process of it killed
    assert void(trial.result(wait_s=0.0)) == "memory_killed" and trial.ended is None
    said["state"] = "false 2 false"  # it ended some other way
    assert trial.result(wait_s=0.0) is None and trial.ended == Stopped(2, False, None)
    with pytest.raises(RuntimeError), telling(tmp_path) as world:
        world.ready({"ready": "tcp://0.0.0.0:7555"})
        raise RuntimeError("PX4's process is gone")
    assert trial.result(wait_s=0.0) is None and isinstance(trial.ended.told, WorldCrashed)
    said["state"] = "false 2 true"  # it crashed since a child of it was killed
    assert void(trial.result(wait_s=0.0)) == "memory_killed"


def test_a_world_removed_under_its_trial_is_seen_at_once_and_void(playing) -> None:
    trial, said = playing
    said["state"] = "Error: No such object: rtb-world-0\n"
    assert trial.over() and void(trial.result(wait_s=0.0)) == "world_gone"
    assert trial.ended == Stopped(None, False, None)
    before = trial.ended.start_error("")  # had it not been ready yet: a start the machine failed, tried again
    assert isinstance(before, MachineUnready) and before.failure == "world_gone"
    said["state"] = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?"
    assert docker_cli.state("rtb-world-0") is None, "no answer is no word that it stopped"
