"""The world lane (rtb/hosts/realtime/lane.py) and the suite's items in it (rtb/testing/world_lane.py), Docker stubbed:
which images a test run has built, what a container is given, what a call in one came to, and which runs are made again
and when. Nothing the lane makes for `rtb dev play` and `rtb dev gates` reaches rtb/testing.

A robot on the real-time host runs as its stack's world with its robot's own container beside it, so the lane builds that
robot's image too, after the world's, whichever of its tests comes first in the run (the step 2 gate's failure on 5
November: the Pupper's sheet contract found no `rtb-pupper` image, since only the world's was built). Its wire imports the
kit, and with it MuJoCo, so the file is a `mujoco` one; the check is a contract, with no daemon touched. A robot whose boot
failed there is tried once more with new containers, as the seal does, on a stand-in stack.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

import rtb.hosts.realtime as realtime_host
from rtb import kits
from rtb.core import stopping
from rtb.core.ending import BootFailed, WorldBootFailed, read, tell
from rtb.core.runner import VOID_TRIES, RunVoid
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.hosts.realtime import lane
from rtb.hosts.realtime.boots import boot_tries
from rtb.install import images
from rtb.kits.wire import realtime
from rtb.trial import trial as seal
from rtb.testing import world_lane

CASE = REPO / "cases" / "h1-go.yaml"


@pytest.mark.contract
def test_the_lane_builds_a_real_time_robots_own_image_after_the_worlds_and_no_image_for_any_other_robot(monkeypatch):
    built: list[tuple[str, ...]] = []
    monkeypatch.setattr(docker_cli, "docker_ready", lambda: True)
    monkeypatch.setattr(images, "ensure", lambda *names: built.append(names))
    monkeypatch.setattr(kits, "kit_module", lambda name: SimpleNamespace())  # no model to fetch

    def asked(*runs) -> list[tuple[str, ...]]:
        """What one process's runs, in order, asked `images.ensure` for."""
        built.clear()
        monkeypatch.setattr(lane, "_built", set())
        for robots in runs:
            assert lane.image(robots) == seal.IMAGES["world"]
        return list(built)

    assert realtime("pupper").image in seal.ROBOT_IMAGES and realtime("turtlebot3").image in seal.ROBOT_IMAGES
    assert realtime("crazyflie") is None
    assert asked({"crazyflie"}) == [("world",)]
    assert asked({"pupper"}) == [("world", "pupper")]  # the world's first: a robot's image may build from it
    assert asked({"turtlebot3"}) == [("world", "turtlebot3")]
    assert asked({"crazyflie"}, {"pupper"}, {"pupper"}, {"turtlebot3"}, {"crazyflie"}) == [("world",), ("pupper",),
                                                                                          ("turtlebot3",)]


def docker_runs(monkeypatch, robot: str, inside=lambda mounts: None) -> list[list[str]]:
    """Docker stood in for: each `docker run` it was asked for, whose pytest passed `_linux_item(robot)`.
    `inside(mounts)` is what else the container does, given the host's folder of each mount, by its place in there."""
    ran: list[list[str]] = []

    def docker(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            ran.append(cmd)
            mounts = {v.split(":")[1]: Path(v.split(":")[0]) for flag, v in zip(cmd, cmd[1:]) if flag == "-v"}
            row = {"nodeid": f"tests/test_x.py::test_y[{robot}]", "when": "call", "outcome": "passed"}
            (mounts["/out"] / "report.json").write_text(json.dumps({"rows": [row]}), encoding="utf-8")
            inside(mounts)
        return SimpleNamespace(returncode=0, stdout="1 passed", stderr="")

    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
    monkeypatch.setattr(lane.subprocess, "run", docker)
    return ran


@pytest.mark.contract
@pytest.mark.parametrize("sweep", [None, "1"])
def test_the_container_collects_a_sweeps_items_as_the_host_did(monkeypatch, sweep):
    """A sweep's items exist only under RTB_SWEEP (tests/test_cases.py, tests/test_cheaters.py), and the container's
    pytest collects the item again: without the setting there, a real-time robot's was "not found" (8 November)."""
    if sweep is None:
        monkeypatch.delenv("RTB_SWEEP", raising=False)
    else:
        monkeypatch.setenv("RTB_SWEEP", sweep)
    ran = docker_runs(monkeypatch, "crazyflie")
    world_lane.run_item(_linux_item("crazyflie"))
    assert ("RTB_SWEEP=1" in ran[0]) is (sweep == "1")


@pytest.mark.contract
def test_an_item_shares_the_hosts_episode_cache_and_its_counts_and_a_call_has_neither(monkeypatch, tmp_path):
    """The suite's cache is the items' own: the container has its folder and its settings, and the counts its process
    writes are the host's. A run the lane makes for a command (`call`) is given none of it: a run on the real clock is
    never cached."""
    cache, stats = tmp_path / "episodes", tmp_path / "stats"
    monkeypatch.setenv("RTB_EPISODE_CACHE", str(cache))
    monkeypatch.setenv("RTB_EPISODE_CACHE_MODE", "refresh")
    monkeypatch.setenv("RTB_EPISODE_CACHE_STATS", str(stats))
    monkeypatch.delenv("RTB_EPISODE_RUN", raising=False)
    seen = []

    def counts(mounts):
        seen.append(mounts)
        (mounts[world_lane.STATS] / "7.json").write_text('{"hits": 1}', encoding="utf-8")

    ran = docker_runs(monkeypatch, "crazyflie", counts)
    world_lane.run_item(_linux_item("crazyflie"))
    (run,) = ran
    inside = world_lane.EPISODE_DIRS["RTB_EPISODE_CACHE"]
    assert seen[0][inside] == cache and f"RTB_EPISODE_CACHE={inside}" in run
    assert "RTB_EPISODE_CACHE_MODE=refresh" in run and f"RTB_EPISODE_CACHE_STATS={world_lane.STATS}" in run
    assert [json.loads(f.read_text(encoding="utf-8")) for f in stats.glob("*.json")] == [{"hits": 1}]

    def returned(mounts):
        seen.append(mounts)
        monkeypatch.setattr(realtime_host, "WORLD_OUT", str(mounts["/out"]))
        lane.main(["call", f"{__name__}:whatever", "[3]"])

    ran = docker_runs(monkeypatch, "crazyflie", returned)
    got = lane.call("crazyflie", whatever, [3])
    (run,) = ran
    assert got == lane.Returned({"voided": 3})
    assert set(seen[1]) == {"/out", lane.TESTS} and not [a for a in run if "RTB_EPISODE" in a], run


FAILED_BOOT = "E   rtb.hosts.realtime.BootFailed: not booted after 120 s; exits {}"  # M's s1-go seed 102, 6 November


class _Stand:
    """A real-time robot's stack's stand-in (rtb/trial/stack.py's `Stack`): its world writes the item's report
    and, when its robot booted, the world's mark of the boot's end, or else tells its failed boot in its folder by its
    own writer (rtb/core/ending.py), and then ends saying `said`. `booted` None is a world that did neither."""

    def __init__(self, out, booted: bool | None, said: str):
        self.out, self.booted, self.said, self.world_argv = out, booted, said, ["-c", "pytest"]

    def __enter__(self):
        from rtb import record
        from rtb.hosts.realtime import BOOTED

        record.prepare(self.out)  # as a stack's start does, before its containers
        (self.out / BOOTED).unlink(missing_ok=True)  # as a stack's start does
        (self.out / "report.json").write_text(self.said, encoding="utf-8")
        (self.out / "world" / "scene.json").write_text("{}", encoding="utf-8")  # the scene, written before the boot
        if self.booted:
            (self.out / BOOTED).write_text("31.000\n", encoding="ascii")
        elif self.booted is False:
            tell(self.out, BootFailed("not booted after 120 s; exits {}").ending())
        return self

    def __exit__(self, *exc):  # as a stack's stop keeps its robot's launcher's log
        (self.out / "robot" / "launcher.log").write_text(f"launcher of {self.said}\n", encoding="utf-8")

    def wait_world(self, wait_s: float) -> int:
        return 0 if "passed" in self.said else 1

    def end_world(self) -> None:
        raise AssertionError("no operator stopped this run")

    def world_log(self) -> str:
        return self.said


@pytest.mark.contract
@pytest.mark.parametrize("plan, tried", [
    ([(False, FAILED_BOOT), (True, "1 passed")], 2),  # another project's load ran the boot out of time: once more
    ([(False, FAILED_BOOT), (False, FAILED_BOOT)], 2),  # twice: it fails, by the second's word, and no third
    ([(False, "1 failed"), (True, "1 passed")], 2),  # whatever the world printed, or didn't
    ([(True, f"1 failed\n{FAILED_BOOT}")], 1),  # booted, then the item failed, in those words: judged, never again
    ([(None, f"1 failed\n{FAILED_BOOT}")], 1),  # in those words, but no boot failed: an item that only says so
])
def test_a_robot_that_didnt_boot_in_the_lane_is_tried_once_more_with_new_containers(tmp_path, monkeypatch, plan, tried):
    """The world lane, by the seal's rule (rtb/hosts/realtime/boots.py): a real-time robot whose boot failed, as its
    world told it in its folder and never by what it printed, is tried once more in new containers, the first try's
    files kept in `boot-1` (F26)."""
    tries = iter(plan)
    made = []

    def stack(robots, command, scratch, args, **kw):
        made.append(_Stand(scratch, *next(tries)))
        return made[-1]

    monkeypatch.setattr(lane, "_stack", stack)
    done = lane.run(seal.IMAGES["world"], ["-m", "pytest", "tests/test_x.py::test_y"], tmp_path, robots=["pupper"])
    assert len(made) == tried, made
    assert done.stdout == plan[-1][1] and done.returncode == (0 if "passed" in plan[-1][1] else 1), done
    assert (tmp_path / "report.json").read_text(encoding="utf-8") == plan[-1][1]
    if tried > 1:  # the first try's, kept for a person reading
        assert (tmp_path / "boot-1" / "report.json").read_text(encoding="utf-8") == plan[0][1]
        assert isinstance(read(tmp_path / "boot-1"), WorldBootFailed)  # and what its world told
        assert (tmp_path / "boot-1" / "robot" / "launcher.log").exists() and not (tmp_path / "boot-2").exists()
        # the record's scene stays where it is: the next boot's is the same (rtb/record/poses.py's KEPT_ACROSS_BOOTS)
        assert (tmp_path / "world" / "scene.json").is_file()
        assert not (tmp_path / "boot-1" / "world" / "scene.json").exists()
    else:
        assert not (tmp_path / "boot-1").exists()


@pytest.mark.contract
def test_a_run_tried_again_in_its_kept_folder_keeps_each_trys_failed_boot(tmp_path):
    """A void run is made again in the same kept folder (`rtb dev gates --keep`), and each try may fail its first boot. Both
    failed boots' files are kept, the first as it was: until 30 November 2026 the second's had no folder of its own to
    go to, so it raised `FileExistsError` and ended the command."""
    said = iter(["the first try's first boot", "the second try's"])

    def boot(n: int) -> int:
        from rtb import record

        record.prepare(tmp_path)  # as a stack's start does
        if n == 1:
            (tmp_path / "world" / "world.log").write_text(next(said), encoding="utf-8")
            raise BootFailed("too slow")
        return n

    for _ in range(2):  # a try, judged void, and the next
        assert boot_tries(tmp_path, boot, lambda failed: None) == 2
    assert [(tmp_path / f"boot-{n}" / "world" / "world.log").read_text(encoding="utf-8") for n in (1, 2)] == [
        "the first try's first boot", "the second try's"]
    assert not (tmp_path / "boot-3").exists() and not (tmp_path / "world" / "world.log").exists()


def _linux_item(robot: str) -> SimpleNamespace:
    """A test item marked `linux` and parametrised by `robot`, as pytest hands one to `run_item`."""
    return SimpleNamespace(nodeid=f"tests/test_x.py::test_y[{robot}]", callspec=SimpleNamespace(params={"robot": robot}),
                           get_closest_marker=lambda name: object() if name == "linux" else None)


@pytest.mark.contract
@pytest.mark.host  # it runs `run_item` here on a stand-in Docker: no stack, no container of its own
@pytest.mark.parametrize("robot, limit", [("turtlebot3", ["--ulimit", "rtprio=10"]), ("lekiwi", [])])
def test_a_linux_item_runs_in_a_plain_container_given_its_robots_worlds_rtprio_limit_and_no_other(monkeypatch, robot,
                                                                                                  limit):
    """Where this isn't Linux, a `linux` item runs in a plain world container (`run_item`), with no stack: the Burger's is
    given the rtprio limit its world has (container.py's `realtime_args`), since its test runs a process at SCHED_FIFO
    (tests/test_realtime_tables.py), and LeKiwi's, whose world has none, nothing; no capability for either."""
    ran = docker_runs(monkeypatch, robot)
    world_lane.run_item(_linux_item(robot))
    (run,) = ran
    before_image = run[:run.index("rtb-world")]
    given = [[a, b] for a, b in zip(before_image, before_image[1:]) if a == "--ulimit"]
    assert given == ([limit] if limit else []), run
    assert not any(a == "--privileged" or a.startswith("--cap-add") for a in run), run


@pytest.mark.contract
def test_several_robots_worlds_give_one_rtprio_limit_the_highest(monkeypatch):
    """Robots of different priorities (a stand-in's 20 beside the Burger's 10) give one limit, the highest, which lets each
    take its own; robots with none give nothing."""
    from dataclasses import replace

    from rtb.kits import wire

    burger = realtime("turtlebot3")
    declared = {"turtlebot3": burger, "faster": replace(burger, devices_priority=20), "lekiwi": realtime("lekiwi")}
    monkeypatch.setattr(wire, "realtime", lambda robot: declared.get(robot))
    assert world_lane._limits({"turtlebot3", "faster", "lekiwi"}) == ["--ulimit", "rtprio=20"]
    assert world_lane._limits({"lekiwi", "turtlebot3"}) == ["--ulimit", "rtprio=10"]
    assert world_lane._limits({"lekiwi", "crazyflie"}) == [] and world_lane._limits(()) == []


# ---------------------------------------------------------------- a call, and the runs that count


def whatever(x) -> dict:
    """Called as a container calls it: a result with a key of any name, as a run's may have."""
    return {"voided": x}


def void_run(seed: int) -> dict:
    raise RunVoid([{**LATE, "seed": seed}])


def broken(seed: int) -> dict:
    raise ValueError("no such thing")


LATE = {"failure": "world_late", "t_s": 1.4, "why": "the world was 75 ms late"}


@pytest.mark.contract
@pytest.mark.parametrize("kept", [False, True])
def test_a_call_came_to_what_its_function_returned_or_to_its_runs_voids_or_fails_with_what_its_container_said(
        monkeypatch, tmp_path, kept):
    """`call`, to the container's entry and back, in this process: what comes back is a type, whatever the function's
    own result holds, and a kept folder is left the run's files and none of the call's."""
    folders = []

    def container(image_, args, scratch, *, robots, match):
        folders.append(scratch)
        monkeypatch.setattr(realtime_host, "WORLD_OUT", str(scratch))
        try:
            return subprocess.CompletedProcess(args, lane.main(args[args.index("call"):]), "", "")
        except ValueError as e:
            return subprocess.CompletedProcess(args, 1, f"Traceback: {e}", "")

    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
    monkeypatch.setattr(lane, "run", container)
    out = tmp_path / "run" / "1" if kept else None
    assert lane.call("pupper", whatever, [4], out=out) == lane.Returned({"voided": 4})
    assert lane.call("pupper", void_run, [5], out=out) == lane.Voided([{**LATE, "seed": 5}])
    with pytest.raises(RuntimeError, match=r"test_world_lane:broken\(6,\) failed in the world .*\n.*no such thing"):
        lane.call("pupper", broken, [6], out=out)
    assert len(folders) == 3 and (folders == [out] * 3 and list(out.iterdir()) == [] if kept else
                                  not any(f.exists() for f in folders)), folders
    with pytest.raises(ValueError, match="a module's own function"):  # before anything starts: none could import it
        lane.call("pupper", lambda: None, [], out=out)
    assert len(folders) == 3


def stacks(monkeypatch, call) -> Counter:
    """The lane's containers stood in for: `call(seed, n)` is what a run of `seed` comes to at its `n`th try. How many
    tries each seed had."""
    tries: Counter = Counter()

    def made(robot, function, args, out=None):
        seed = args[2]
        tries[seed] += 1
        return call(seed, tries[seed])

    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
    monkeypatch.setattr(lane, "call", made)
    return tries


def references(*seeds: int) -> list[dict]:
    """The reference's runs, through the lane's public call."""
    return lane.episodes(CASE, "pupper", [("reference", seed) for seed in seeds])


PATIENCE_S = 20.0  # how long a stand-in run waits for what must come; only a failure waits so long


@pytest.mark.contract
def test_a_void_run_is_made_again_while_another_is_under_way_and_the_results_are_in_the_callers_order(monkeypatch):
    """Two runs void while seed 0's is under way, which ends only once each has begun its next try: a void run never
    waits for the slowest. Its result is first all the same, though it is the last to end."""
    began = {1: threading.Event(), 2: threading.Event()}

    def call(seed: int, n: int) -> lane.Called:
        if seed == 0:
            assert all(b.wait(PATIENCE_S) for b in began.values()), "a void run waited for another to end"
        elif n == 1:
            return lane.Voided([{**LATE, "seed": seed}])
        else:
            began[seed].set()
        return lane.Returned({"seed": seed, "try": n})

    tries = stacks(monkeypatch, call)
    assert references(0, 1, 2) == [
        {"seed": 0, "try": 1}, {"seed": 1, "try": 2}, {"seed": 2, "try": 2}]
    assert tries == {0: 1, 1: 2, 2: 2}


@pytest.mark.contract
def test_runs_that_void_every_time_are_named_whole_and_those_beside_them_run_on_and_are_kept(monkeypatch):
    """Seeds 1 and 3 void at every try. Seed 2 voids once, and only after seed 1 has had its last try: it still runs
    again. `RunVoid` has every void of the two, in the callers' order and no other's, and what seeds 0 and 2
    returned."""
    spent = threading.Event()

    def call(seed: int, n: int) -> lane.Called:
        if seed == 1 and n == VOID_TRIES:
            spent.set()
        if seed == 2 and n == 1:
            assert spent.wait(PATIENCE_S)
        if seed in (1, 3) or (seed == 2 and n == 1):
            return lane.Voided([{**LATE, "seed": seed, "t_s": float(n)}])
        return lane.Returned({"seed": seed, "try": n})

    tries = stacks(monkeypatch, call)
    with pytest.raises(RunVoid) as raised:
        references(3, 0, 1, 2)
    assert [(v["seed"], v["t_s"]) for v in raised.value.voids] == [
        (seed, float(n)) for seed in (3, 1) for n in range(1, VOID_TRIES + 1)]
    assert raised.value.counted == [{"seed": 0, "try": 1}, {"seed": 2, "try": 2}]
    assert "2 made beside them counted" in str(raised.value)
    assert tries == {0: 1, 1: VOID_TRIES, 2: 2, 3: VOID_TRIES}


def _held(under_way: threading.Event, ended: list) -> None:
    """A stand-in run under way: it waits as a stack waits for room, a boot or its world (`stopping.sleep`), for as
    long as nothing stops it, and says what ended its wait."""
    under_way.set()
    try:
        for _ in range(int(PATIENCE_S / 0.01)):
            stopping.sleep(0.01)
    except BaseException as e:
        ended.append(type(e).__name__)
        raise
    ended.append("nothing stopped it")


@pytest.mark.contract
def test_any_other_failure_ends_the_call_at_once_and_no_other_run_begins_another_try(monkeypatch):
    """Seed 0's container fails while seed 1's run is under way: that run is stopped where it waits, at once, makes no
    other try, and what is raised is the failure. Until 30 November 2026 the runs were under no stop: seed 1's ran to
    its end, up to an hour waiting for room and then its episode, before the failure was heard."""
    under_way, ended = threading.Event(), []

    def call(seed: int, n: int) -> lane.Called:
        if seed == 0:
            assert under_way.wait(PATIENCE_S)
            raise RuntimeError("no room on this machine")
        _held(under_way, ended)
        return lane.Voided([LATE])

    tries = stacks(monkeypatch, call)
    began = time.monotonic()
    with pytest.raises(RuntimeError, match="no room on this machine") as raised:
        references(0, 1)
    assert type(raised.value) is RuntimeError and ended == ["Stopped"] and tries == {0: 1, 1: 1}
    assert time.monotonic() - began < PATIENCE_S / 2  # stopped, not waited out


@pytest.mark.contract
def test_a_ctrl_c_ends_the_runs_under_way_at_once_and_is_raised_once_they_have_ended(monkeypatch):
    """Ctrl-C comes while a run is under way: the run is stopped where it waits and makes no other try, and the call
    raises KeyboardInterrupt once it has ended. Before, the interrupt waited for the run to end by itself."""
    under_way, ended = threading.Event(), []

    def call(seed: int, n: int) -> lane.Called:
        threading.Timer(0.05, os.kill, (os.getpid(), signal.SIGINT)).start()
        _held(under_way, ended)
        return lane.Voided([LATE])

    tries = stacks(monkeypatch, call)
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        references(0)
    assert ended == ["Stopped"] and tries == {0: 1} and time.monotonic() - began < PATIENCE_S / 2


NO_TESTING = r"""
import contextlib, io, os, subprocess, sys, threading
from pathlib import Path

fixtures, tmp = Path(sys.argv[1]), Path(sys.argv[2])
os.environ["RTB_EPISODE_CACHE"] = str(tmp / "cache")  # as `rtb dev test` sets it
from rtb import __main__ as cli
from rtb.core import runner
from rtb.hosts import realtime
from rtb.hosts.realtime import lane
from rtb.install import doctor

runner.RUNS_DIR = tmp / "runs"


def rtb(*argv):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
        code = cli.main(list(argv))
    reached = sorted(m for m in sys.modules if m.split(".")[:2] == ["rtb", "testing"])
    assert code in (0, 1) and not reached, (argv, code, reached, err.getvalue())


def both():
    for case in ("f01", "v01"):  # a lone solver's, and a match
        rtb("dev", "play", str(fixtures / f"{case}.yaml"), "--limit-s", "1")
        rtb("dev", "gates", str(fixtures / f"{case}.yaml"))
    rtb("dev", "gates", str(fixtures / "v01.yaml"), "--seed", "0", "--keep")


both()
one = threading.Lock()


def container(image, args, scratch, **kw):  # in this process, as the container's entry makes the call
    with one:
        realtime.WORLD_OUT = str(scratch)
        return subprocess.CompletedProcess(args, lane.main(args[args.index("call"):]), "", "")


lane.unavailable, lane.image, lane.run = lambda robot: "on the real-time host", lambda robots: "world", container
both()
lane.call = lambda *a, **kw: lane.Returned({"plant": {"gate": {"worst": {"lag_ms": 1.0}}}})
assert doctor.robot_holds("microduck").state == "pass"
print(sorted(m for m in sys.modules if m.split(".")[:2] == ["rtb", "testing"]))
"""


@pytest.mark.contract
def test_play_gates_and_the_doctor_import_nothing_of_the_test_package(tmp_path):
    """In a fresh process, with what it imported read after each command: `rtb dev play` and `rtb dev gates`, of a lone
    solver and of a match, in that process and in the lane (its containers' calls made there, by the container's entry),
    with the episode cache on as `rtb dev test` has it; and the doctor's run of a robot on the real clock."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RTB_EPISODE")}
    ran = subprocess.run([sys.executable, "-c", NO_TESTING, str(Path(__file__).parent / "fixtures"), str(tmp_path)],
                         capture_output=True, text=True, cwd=REPO, env=env, timeout=120)
    assert ran.returncode == 0 and ran.stdout.splitlines()[-1] == "[]", (ran.stdout[-500:], ran.stderr[-3000:])
