"""The world lane (rtb/trial/lane.py), with its containers stood in for: which images it builds, what a call in one
comes to, and which runs are made again and when."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from collections import Counter
from types import SimpleNamespace

import pytest

import rtb.hosts.realtime as realtime_host
from rtb import record, robots
from rtb.core import stopping
from rtb.core.ending import WorldBootFailed, ending_of, read, tell
from rtb.core.runner import VOID_TRIES, RunVoid
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.hosts.realtime.boots import boot_tries
from rtb.hosts.room import BootFailed
from rtb.install import images
from rtb.trial import lane
from rtb.trial import trial as seal

CASE = REPO / "cases" / "h1-go.yaml"


def test_the_lane_builds_the_worlds_image_and_then_a_real_time_robots_own_each_once(monkeypatch):
    built: list[tuple[str, ...]] = []
    monkeypatch.setattr(docker_cli, "docker_ready", lambda: True)
    monkeypatch.setattr(images, "ensure", lambda *names: built.append(names))
    monkeypatch.setattr(robots, "kit_module", lambda name: SimpleNamespace())  # no model to fetch
    monkeypatch.setattr(lane, "_built", set())
    for robot in ("holybro_x500", "microduck", "microduck", "turtlebot3", "holybro_x500"):
        assert lane.image({robot}) == seal.IMAGES["world"]
    assert built == [("world",), ("microduck",), ("turtlebot3",)]


# -------------------------------------------------------------------------------------------------------- a failed boot
SAID = "E   rtb.hosts.realtime.BootFailed: not booted after 120 s; exits {}"


class _Stand:
    """A robot's stack's stand-in: its world marks that its robot booted, or tells its failed boot, or (`booted` None)
    neither, and ends saying `said`."""
    def __init__(self, out, booted: bool | None, said: str):
        self.out, self.booted, self.said, self.world_argv = out, booted, said, ["-c", "pytest"]
        self.computers = {"robot": None}

    def __enter__(self):
        record.prepare(self.out)
        (self.out / realtime_host.BOOTED).unlink(missing_ok=True)
        (self.out / "report.json").write_text(self.said, encoding="utf-8")
        (self.out / "world" / "scene.json").write_text("{}", encoding="utf-8")  # it is written before the boot
        if self.booted:
            (self.out / realtime_host.BOOTED).write_text("31.000\n", encoding="ascii")
        elif self.booted is False:
            tell(self.out, ending_of(BootFailed("not booted after 120 s; exits {}")))
        return self

    def __exit__(self, *exc):
        (self.out / "robot" / "launcher.log").write_text(f"launcher of {self.said}\n", encoding="utf-8")

    def wait_world(self, wait_s: float) -> int:
        return 0 if "passed" in self.said else 1

    def end_world(self) -> None:
        pass

    def world_log(self) -> str:
        return self.said


@pytest.mark.parametrize("plan", [
    [(False, SAID), (True, "1 passed")],
    [(False, SAID), (False, SAID)],  # it fails, by the second's word, and no third
    [(True, f"1 failed\n{SAID}")],  # booted, then the item failed, in those words: judged, never again
    [(None, f"1 failed\n{SAID}")]])  # an item that only says so
def test_a_robot_that_didnt_boot_is_tried_once_more_with_new_containers(tmp_path, monkeypatch, plan):
    """As its world told it in its folder, and never by what it printed. The first try's files are kept in `boot-1`."""
    tries = iter(plan)
    made = []

    def stack(robots, command, scratch, args, **kw):
        made.append(_Stand(scratch, *next(tries)))
        return made[-1]

    monkeypatch.setattr(lane, "_stack", stack)
    done = lane.run(seal.IMAGES["world"], ["-m", "pytest", "tests/test_x.py::test_y"], tmp_path, robots=["microduck"])
    assert len(made) == len(plan), made
    assert done.stdout == plan[-1][1] and done.returncode == (0 if "passed" in plan[-1][1] else 1), done
    assert (tmp_path / "report.json").read_text(encoding="utf-8") == plan[-1][1]
    if len(plan) > 1:
        assert (tmp_path / "boot-1" / "report.json").read_text(encoding="utf-8") == plan[0][1]
        assert isinstance(read(tmp_path / "boot-1"), WorldBootFailed)
        assert (tmp_path / "boot-1" / "robot" / "launcher.log").exists()
        assert (tmp_path / "world" / "scene.json").is_file()  # the next boot's is the same
    assert not (tmp_path / f"boot-{len(plan)}").exists()


def test_a_run_tried_again_in_its_kept_folder_keeps_each_trys_failed_boot(tmp_path):
    said = iter(["the first try's first boot", "the second try's"])

    def boot(n: int) -> int:
        record.prepare(tmp_path)
        if n == 1:
            (tmp_path / "world" / "world.log").write_text(next(said), encoding="utf-8")
            raise BootFailed("too slow")
        return n

    for _ in range(2):  # a try, judged void, and the next
        assert boot_tries(tmp_path, boot, lambda failed: None) == 2
    assert [(tmp_path / f"boot-{n}" / "world" / "world.log").read_text(encoding="utf-8") for n in (1, 2)] == [
        "the first try's first boot", "the second try's"]


# -------------------------------------------------------------------------------------- a call, and the runs that count
LATE = {"failure": "world_late", "t_s": 1.4, "why": "the world was 75 ms late"}


def whatever(x) -> dict:
    return {"voided": x}


def void_run(seed: int) -> dict:
    raise RunVoid([{**LATE, "seed": seed}])


def broken(seed: int) -> dict:
    raise ValueError("no such thing")


@pytest.mark.parametrize("kept", [False, True])
def test_a_call_comes_to_what_its_function_returned_its_runs_voids_or_what_its_container_said(
        monkeypatch, tmp_path, kept):
    """A kept folder is left the run's files and none of the call's."""
    folders = []

    def container(image_, args, scratch, **kw):
        folders.append(scratch)
        monkeypatch.setattr(realtime_host, "WORLD_OUT", str(scratch))
        try:
            return subprocess.CompletedProcess(args, lane.main(args[args.index("call"):]), "", "")
        except ValueError as e:
            return subprocess.CompletedProcess(args, 1, f"Traceback: {e}", "")

    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
    monkeypatch.setattr(lane, "run", container)
    out = tmp_path / "run" / "1" if kept else None
    assert lane.call("microduck", whatever, [4], out=out) == {"voided": 4}
    with pytest.raises(RunVoid) as void:
        lane.call("microduck", void_run, [5], out=out)
    assert void.value.voids == [{**LATE, "seed": 5}]
    with pytest.raises(RuntimeError, match=r"test_world_lane:broken\(6,\) failed in the world .*\n.*no such thing"):
        lane.call("microduck", broken, [6], out=out)
    assert len(folders) == 3 and (folders == [out] * 3 and list(out.iterdir()) == [] if kept else
                                  not any(f.exists() for f in folders)), folders
    with pytest.raises(ValueError, match="a module's own function"):  # before anything starts: none could import it
        lane.call("microduck", lambda: None, [], out=out)
    assert len(folders) == 3


def stacks(monkeypatch, call) -> Counter:
    """The lane's containers stood in for: `call(seed, n)` is what a run of `seed` comes to at its `n`th try. How many
    tries each seed had."""
    tries: Counter = Counter()

    def made(robot, function, args, **kw):
        seed = args[2]
        tries[seed] += 1
        return call(seed, tries[seed])

    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
    monkeypatch.setattr(lane, "call", made)
    return tries


def references(*seeds: int) -> list[dict]:
    """The reference's runs, by the lane's public call."""
    return lane.episodes(CASE, "microduck", [("reference", seed) for seed in seeds])


PATIENCE_S = 20.0  # how long a stand-in run waits for what must come; only a failure waits so long


def test_a_void_run_is_made_again_while_another_is_under_way_and_the_results_are_in_the_callers_order(monkeypatch):
    """Seed 0's run ends only once the two that voided have begun their next try."""
    began = {1: threading.Event(), 2: threading.Event()}

    def call(seed: int, n: int) -> dict:
        if seed == 0:
            assert all(b.wait(PATIENCE_S) for b in began.values()), "a void run waited for another to end"
        elif n == 1:
            raise RunVoid([{**LATE, "seed": seed}])
        else:
            began[seed].set()
        return {"seed": seed, "try": n}

    tries = stacks(monkeypatch, call)
    assert references(0, 1, 2) == [
        {"seed": 0, "try": 1}, {"seed": 1, "try": 2}, {"seed": 2, "try": 2}]
    assert tries == {0: 1, 1: 2, 2: 2}


def test_runs_that_void_every_time_are_named_whole_and_those_beside_them_run_on_and_are_kept(monkeypatch):
    """Seeds 1 and 3 void at every try. Seed 2 voids once, after seed 1 has had its last try, and still runs again."""
    spent = threading.Event()

    def call(seed: int, n: int) -> dict:
        if seed == 1 and n == VOID_TRIES:
            spent.set()
        if seed == 2 and n == 1:
            assert spent.wait(PATIENCE_S)
        if seed in (1, 3) or (seed == 2 and n == 1):
            raise RunVoid([{**LATE, "seed": seed, "t_s": float(n)}])
        return {"seed": seed, "try": n}

    tries = stacks(monkeypatch, call)
    with pytest.raises(RunVoid) as raised:
        references(3, 0, 1, 2)
    assert [(v["seed"], v["t_s"]) for v in raised.value.voids] == [
        (seed, float(n)) for seed in (3, 1) for n in range(1, VOID_TRIES + 1)]
    assert raised.value.counted == [{"seed": 0, "try": 1}, {"seed": 2, "try": 2}]
    assert "2 made beside them counted" in str(raised.value)
    assert tries == {0: 1, 1: VOID_TRIES, 2: 2, 3: VOID_TRIES}


@pytest.mark.parametrize("by", ["another run's failure", "a Ctrl-C"])
def test_runs_under_way_are_stopped_where_they_wait_by_a_failure_or_a_ctrl_c(monkeypatch, by):
    """None makes another try, and what is raised is the failure or the KeyboardInterrupt."""
    under_way, ended = threading.Event(), []

    def call(seed: int, n: int) -> dict:
        if seed == 0:
            assert under_way.wait(PATIENCE_S)
            if by == "a Ctrl-C":
                os.kill(os.getpid(), signal.SIGINT)
            raise RuntimeError("no room on this machine")
        under_way.set()
        try:
            for _ in range(int(PATIENCE_S / 0.01)):
                stopping.sleep(0.01)  # as a stack waits for room, a boot or its world
        except BaseException as e:
            ended.append(type(e).__name__)
            raise
        raise RunVoid([LATE])

    tries = stacks(monkeypatch, call)
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt if by == "a Ctrl-C" else RuntimeError):
        references(0, 1)
    assert ended == ["Stopped"] and tries == {0: 1, 1: 1} and time.monotonic() - began < PATIENCE_S / 2
