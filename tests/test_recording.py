"""How baselines are recorded (rtb/testing/recording.py), through the functions a user calls (`record`, `record_match`
and `record_pairs` in rtb/testing/baselines.py, `rtb dev baseline`): what runs beside what, what one pair's failure costs
the others, when a file is written, and what a signal leaves.

The runs are stood in for where each kind starts (`processes.call`, `lane.call`), but for the stops, whose processes
are real. The room is RTB's own to judge, by a keeper on a machine made up in its place: no stack, no container, and nothing in
tests/baselines. The images are made by the lane's and the images' own code, with Docker recorded in its place
(tests/test_images.py's). tests/test_core.py and tests/test_versus.py record whole baselines with real processes."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

from rtb import kits
from rtb.core import cachefile, pairs, stopping
from rtb.core.case import SIDES
from rtb.core.pairs import CASES, VERSUS_CASES
from rtb.core.runner import VOID_TRIES, RunVoid
from rtb.hosts import docker_cli
from rtb.hosts.realtime import lane
from rtb.keeper import client
from rtb.keeper.room import Use
from rtb.install import images
from rtb.testing import phases
from rtb.testing import baselines, processes
from test_child import ended as process_ended
from test_images import docker, on_tree  # noqa: F401 - `docker` is a fixture

REPO = Path(__file__).resolve().parents[1]
PATIENCE_S = 20.0  # how long a stand-in run waits for what must come; only a failure waits so long
VOID = {"failure": "world_late", "t_s": 1.4, "why": "the world was 75 ms late"}

GO, INSPECT, PICKUP = (CASES / f"{name}.yaml" for name in ("h1-go", "h1-inspect", "h1-pickup"))
RACE = VERSUS_CASES / "sv-race.yaml"  # two LeKiwis
SEEDS = 6  # of each of these
_IMAGE = lane.image


class Run(NamedTuple):
    """A stand-in run: in a `process` or a `stack`, of which pair, and whether it is a match."""

    kind: str
    case: str
    robot: str
    seed: int
    match: bool


def result(seed: int, t: float = 1.0) -> dict:
    return {"seed": seed, "success": True, "time_to_success_s": t, "safety": {key: [] for key in baselines.COUNTS}}


def match_result(seed: int) -> dict:
    return {"seed": seed, "sides": {side: result(seed) for side in SIDES}, "outcome": "draw",
            "decided_by": "limit", "decided_t": 30.0}


@pytest.fixture
def folder(tmp_path, monkeypatch, keeper_here) -> Path:
    """The folder the baselines go to, in place of tests/baselines; a tree that reads changed once a file is there; and
    a keeper in this process, of a machine with nothing on it (tests/keeper_standin.py), which has measured a lone
    robot's reference run of each kit, so that it holds several of them at once; a match's it has not."""
    out = tmp_path / "baselines"
    out.mkdir()
    monkeypatch.setattr(baselines, "path_for", lambda case, robot: out / f"{case}__{robot}.json")
    monkeypatch.setattr(baselines, "versus_baseline_path",
                        lambda case, kit, side: out / "versus" / f"{case}__{kit}__{side}.json")
    monkeypatch.setattr(baselines, "git_commit", lambda: ("abc", bool(files(out))))
    monkeypatch.setenv("RTB_TEST_WORKERS", "4")
    monkeypatch.setattr(phases, "LOOK_S", 0.01)
    for robot in ("turtlebot3", "pupper", "microduck", "lekiwi", "b601"):
        keeper_here.kinds.add(lane.ask(robot).kind, Use(world_cpus=0.4, robot_cpus=0.2, memory_gb=1.0))
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: "")
    monkeypatch.setattr(lane, "image", lambda robots: "rtb-world")
    return out


def files(folder: Path) -> list[str]:
    """Every file there, whatever its name: what is left of one part written too."""
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def lone(case: Path, robot: str) -> str:
    return f"{case.stem}__{robot}.json"


class Runs:
    """The runs, stood in for: each comes to what `play(run)` says, a good result where that is None. `began` is each in
    the order it began, and `beside` those under way as each did, itself among them."""

    def __init__(self, monkeypatch, play: Callable[[Run], lane.Called | None] = lambda run: None):
        self.began: list[Run] = []
        self.beside: list[list[Run]] = []
        self._now: list[Run] = []
        self._lock = threading.Lock()
        self._play = play
        monkeypatch.setattr(processes, "call", lambda function, args: self._made(
            Run("process", Path(args[0]).stem, *args[1:], function is baselines.reference_match_here)))
        monkeypatch.setattr(lane, "call", lambda robot, function, args, *, match=False: self._made(
            Run("stack", Path(args[0]).stem, *args[1:], match)))

    def _made(self, run: Run) -> lane.Called:
        with self._lock:
            self.began.append(run)
            self._now.append(run)
            self.beside.append(list(self._now))
        try:
            came_to = self._play(run)
        finally:
            with self._lock:
                self._now.remove(run)
        return came_to or lane.Returned(match_result(run.seed) if run.match else result(run.seed))

    def most(self, of: Callable[[Run], bool] = lambda run: True) -> int:
        """The most of them under way together."""
        return max(sum(map(of, now)) for now in self.beside)


# ---------------------------------------------------------------- the images, before anything else


@pytest.fixture
def making(docker, folder, monkeypatch):  # noqa: F811 - tests/test_images.py's fixture
    """The lane's own image code, on Docker recorded, where no image of this tree is there yet: each file in `folder`
    changes the tree, as one in tests/baselines does."""
    on_tree(monkeypatch, "a" * 20)
    monkeypatch.setattr(images, "current_tree", lambda: ("b" if files(folder) else "a") * 20)
    monkeypatch.setattr(docker_cli, "docker_ready", lambda: True)
    monkeypatch.setattr(lane, "image", _IMAGE)
    monkeypatch.setattr(lane, "_built", set())
    for robot in ("lekiwi", "microduck", "turtlebot3"):
        monkeypatch.setattr(kits.kit_module(robot), "model_dir", lambda: None, raising=False)  # no model is fetched
    return docker


def test_every_image_the_pairs_need_is_made_before_the_first_baseline_is_written(making, folder, monkeypatch):
    """`record_all` of three robots' pairs, a match among them, on a machine with none of their images. Once a file is
    written no image may be made under the tree's name (`images.Changed`, which still refuses): until 30 November 2026
    each robot's was made as its first pair's turn came, so every pair of every robot but the first failed. Here the
    stacks alone are stood in for."""
    race = next(path for path, kit in pairs.versus() if kit == "turtlebot3")
    had = []

    def stack(image_, args, scratch, *, match=False, **kw):
        case, robot, seed = json.loads(args[args.index("call") + 2])
        had.append(set(making.have))
        called = lane.Returned(match_result(seed) if match else result(seed))
        Path(scratch, lane.CALLED).write_text(lane._encoded(called), encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(lane, "run", stack)
    monkeypatch.setattr(pairs, "shipped", lambda: [(PICKUP, "lekiwi"), (INSPECT, "microduck")])
    monkeypatch.setattr(pairs, "versus", lambda: [(race, "turtlebot3")])
    assert baselines.record_all(said=lambda text: None) == []
    made = [images.ref(name) for name in ("world", "lekiwi", "microduck", "turtlebot3")]
    assert making.builds("tree.Dockerfile") == made
    assert len(had) == 3 * SEEDS and all(set(made) <= have for have in had)  # before the first run too
    assert files(folder) == sorted([lone(PICKUP, "lekiwi"), lone(INSPECT, "microduck"),
                                    *(f"versus/{race.stem}__turtlebot3__{side}.json" for side in SIDES)])
    with pytest.raises(images.Changed, match="start the command again"):
        images.ensure("pupper")


def test_a_robots_image_that_cant_be_made_fails_its_own_pairs_and_the_others_are_recorded(making, folder, monkeypatch):
    """Each of its pairs is said to fail for what stopped the image, which is asked for once, and none of their runs is
    made."""
    docker_, tried = images._docker, []

    def broken(*args, **kw):
        if args[0] == "build" and any("microduck" in arg for arg in args):
            tried.append(args)
            raise subprocess.CalledProcessError(1, ["docker", "buildx", "build"])
        return docker_(*args, **kw)

    monkeypatch.setattr(images, "_docker", broken)
    runs = Runs(monkeypatch)
    failed = baselines.record_pairs([(GO, "crazyflie"), (INSPECT, "microduck"), (PICKUP, "lekiwi"), (GO, "microduck")],
                                    lambda said: None)
    assert [line.split(":")[0] for line in failed] == ["h1-inspect with microduck", "h1-go with microduck"]
    assert all("ImageFailed" in line and "docker" in line and "Changed" not in line for line in failed), failed
    assert len(tried) == 1 and {run.robot for run in runs.began} == {"crazyflie", "lekiwi"}
    assert files(folder) == sorted([lone(GO, "crazyflie"), lone(PICKUP, "lekiwi")])


def test_a_robot_that_needs_no_image_is_recorded_without_docker(making, folder, monkeypatch):
    """Beside one that needs an image, whose pair fails for want of Docker; and alone, with Docker asked nothing."""
    monkeypatch.setattr(docker_cli, "docker_ready", lambda: False)
    Runs(monkeypatch)
    (failed,) = baselines.record_pairs([(PICKUP, "lekiwi"), (GO, "crazyflie")], lambda said: None)
    assert "h1-pickup with lekiwi: WorldUnavailable" in failed and "start Docker" in failed
    assert files(folder) == [lone(GO, "crazyflie")]
    for module, asked in ((docker_cli, "docker_ready"), (docker_cli, "docker"), (images, "_docker")):
        monkeypatch.setattr(module, asked, lambda *args, **kw: pytest.fail("Docker was asked for something"))
    assert baselines.record(INSPECT, "crazyflie").exists() and making.said == []


# ---------------------------------------------------------------- what runs beside what, and what is written


def test_lockstep_runs_of_several_pairs_are_made_at_once_as_many_as_the_suite_has_workers(folder, monkeypatch):
    """Each of twelve runs, of two pairs, waits until four are under way, the workers set here: fewer at once would never
    end, and a fifth would be counted. Nothing of it asks the machine's keeper for anything."""
    four = threading.Barrier(4)

    def play(run: Run) -> None:
        four.wait(PATIENCE_S)

    for asked in ("status", "holds"):
        monkeypatch.setattr(client, asked, lambda *a, **k: pytest.fail("the keeper was asked for a run with no stack"))
    runs, said = Runs(monkeypatch, play), []
    assert baselines.record_pairs([(GO, "crazyflie"), (INSPECT, "crazyflie")], said.append) == []
    assert len(runs.began) == 2 * SEEDS and runs.most() == 4 and {run.kind for run in runs.began} == {"process"}
    assert any(len({run.case for run in now}) == 2 for now in runs.beside)  # both pairs' at once
    assert files(folder) == sorted(lone(case, "crazyflie") for case in (GO, INSPECT))
    assert sorted(said) == [str(folder / name) for name in files(folder)]


def test_a_pair_with_a_seed_named_twice_is_recorded_once_for_it_and_none_is_left_open(folder, monkeypatch):
    """A case may name a seed in its dev list and in its test list. A pair's runs' ends are kept by seed, so with a
    seed twice it never had as many ends as seeds: it stayed open, `rtb dev baseline --all` said every pair was recorded
    and ended 0, and no file was written. Now a seed is one run, a pair with none is refused, and whatever is still
    open as a recording ends has failed, by name."""
    from rtb.core.case_arg import CaseArg
    from rtb.testing import recording

    written: list[list[dict]] = []

    def write(results: list[dict]) -> list[Path]:
        written.append(results)
        return [folder / "twice.json"]

    runs = Runs(monkeypatch)
    pair = recording.Pair(CaseArg.of(GO), "crazyflie", (0, 3, 0), baselines.reference_here, write)
    assert pair.seeds == (0, 3)
    (end,) = recording.record([pair])
    assert isinstance(end, recording.Recorded) and len(runs.began) == 2 and [len(w) for w in written] == [2]
    with pytest.raises(ValueError, match="has no seed to record"):
        recording.Pair(CaseArg.of(GO), "crazyflie", (), baselines.reference_here, write)


def test_real_time_runs_of_two_robots_go_at_once_as_the_keeper_has_room_for_them(folder, monkeypatch, keeper_here):
    """Two robots' runs, a pair's six each ready to start, on a machine that has measured both: no more of a robot's
    are under way than the keeper holds of it, and as many as that are at some time. The robot it holds fewest of goes
    first, whatever the pairs' order."""
    for robot, used in (("turtlebot3", Use(world_cpus=1.0, robot_cpus=2.0, memory_gb=2.0)),
                        ("microduck", Use(world_cpus=0.6, robot_cpus=1.2, memory_gb=1.0))):
        keeper_here.kinds.add(lane.ask(robot).kind, used)
    holds = {robot: client.holds(lane.ask(robot))["count"] for robot in ("microduck", "turtlebot3")}
    assert 1 < holds["turtlebot3"] < holds["microduck"] < SEEDS, holds
    full = threading.Barrier(holds["turtlebot3"])

    def play(run: Run) -> None:
        if run.robot == "turtlebot3":
            full.wait(PATIENCE_S)
        else:
            time.sleep(0.02)

    runs = Runs(monkeypatch, play)
    assert baselines.record_pairs([(INSPECT, "microduck"), (INSPECT, "turtlebot3")], lambda said: None) == []
    assert runs.began[0].robot == "turtlebot3"
    assert runs.most(lambda run: run.robot == "turtlebot3") == holds["turtlebot3"]
    assert runs.most(lambda run: run.robot == "microduck") <= holds["microduck"]
    assert files(folder) == sorted(lone(INSPECT, robot) for robot in holds)


def test_a_match_is_one_trial_of_two_robots_and_both_sides_files_are_written(folder, monkeypatch):
    """Where the keeper holds one match of these and nothing beside it (a kind never measured here), its six are
    made one after another."""
    ask = lane.ask("lekiwi", match=True)
    assert " x2 in " in ask.kind and client.holds(ask)["count"] == 1
    runs = Runs(monkeypatch, lambda run: time.sleep(0.02))  # long enough for another to have started
    assert baselines.record_pairs([(RACE, "lekiwi")], lambda said: None) == []
    assert len(runs.began) == SEEDS and all(run.match for run in runs.began) and runs.most() == 1
    assert files(folder) == [f"versus/{RACE.stem}__lekiwi__{side}.json" for side in SIDES]
    for name in files(folder):
        held = json.loads((folder / name).read_text(encoding="utf-8"))
        assert held["commit"] == "abc" and list(held["seeds"]) == sorted(held["seeds"], key=int)
        assert all(row["outcome"] == "draw" for row in held["seeds"].values()) and len(held["seeds"]) == SEEDS


def test_a_run_that_the_keeper_has_no_room_for_waits_and_is_made_once_it_does(folder, monkeypatch, keeper_here):
    """Another program's work fills the machine as the recording begins, and ends later: the keeper is asked again,
    and no run started beside what it had no room for."""
    keeper_here.kinds.add(lane.ask("microduck").kind, Use(world_cpus=0.6, robot_cpus=1.2, memory_gb=1.0))
    full, two = threading.Event(), threading.Barrier(2)
    full.set()
    holds = client.holds

    def judged(ask, beside=(), most=256):
        return {"count": 0, "trials": 1, "never": None, "why": "the machine is full"} if full.is_set() else holds(
            ask, beside=beside, most=most)

    def play(run: Run) -> None:
        if run.seed == runs.began[0].seed:  # the first, which starts unasked on its own
            time.sleep(0.1)
            assert len(runs.began) == 1, "a run started beside one that filled the machine"
            full.clear()
        elif run in runs.began[1:3]:
            two.wait(PATIENCE_S)

    monkeypatch.setattr(client, "holds", judged)
    runs = Runs(monkeypatch, play)
    assert baselines.record_pairs([(INSPECT, "microduck")], lambda said: None) == []
    assert len(runs.began) == SEEDS and runs.most() > 1


@pytest.mark.parametrize("first", ["crazyflie", "lekiwi"])
def test_no_stack_is_up_while_a_lockstep_run_is_under_way(folder, monkeypatch, first):
    """Whichever pair comes first, every lockstep run ends before the first stack starts. One of them goes on alone for
    a while, when a stack could start. The first two of each kind are under way together."""
    chosen = [(GO, "crazyflie"), (PICKUP, "lekiwi"), (INSPECT, "crazyflie"), (INSPECT, "microduck")]

    two = {kind: threading.Barrier(2) for kind in ("process", "stack")}

    def play(run: Run) -> None:
        if run in [began for began in list(runs.began) if began.kind == run.kind][:2]:
            two[run.kind].wait(PATIENCE_S)
        if run.kind == "process" and len(runs.began) == 2 * SEEDS:
            time.sleep(0.3)

    runs = Runs(monkeypatch, play)
    assert baselines.record_pairs(sorted(chosen, key=lambda pair: pair[1] != first), lambda said: None) == []
    kinds = [run.kind for run in runs.began]
    assert kinds == ["process"] * 2 * SEEDS + ["stack"] * 2 * SEEDS
    assert all(len({run.kind for run in now}) == 1 for now in runs.beside)
    assert runs.most(lambda run: run.kind == "process") > 1 and runs.most(lambda run: run.kind == "stack") > 1


def test_a_pair_that_fails_is_said_and_returned_in_the_pairs_order_and_the_others_are_recorded(folder, monkeypatch):
    """A run that crashes, runs void at every try, a pair that is N/A, and a case that isn't there: each fails its own
    pair, which has no file, and the other two pairs are recorded. Every run every try of which was void is named, and
    no other. Once the Crazyflie's run has crashed, none of its pair's others is made."""
    monkeypatch.setenv("RTB_TEST_WORKERS", "1")
    missing = CASES / "h1-nowhere.yaml"
    voids = (100, 2)

    def play(run: Run) -> lane.Called | None:
        if run.robot == "crazyflie" and run.case == "h1-go":
            raise RuntimeError("the drone's\n  process crashed")
        if run.robot == "lekiwi" and run.seed in voids:
            return lane.Voided([{**VOID, "seed": run.seed}])
        return None

    runs, said = Runs(monkeypatch, play), []
    failed = baselines.record_pairs([(INSPECT, "microduck"), (PICKUP, "lekiwi"), (missing, "lekiwi"),
                                     (PICKUP, "turtlebot3"), (GO, "crazyflie"), (INSPECT, "crazyflie")], said.append)
    assert [line.split(":")[0] for line in failed] == [
        "h1-pickup with lekiwi", "h1-nowhere with lekiwi", "h1-pickup with turtlebot3", "h1-go with crazyflie"]
    void, gone, not_applicable, crashed = failed
    assert "RunVoid" in void and all(void.count(f"seed {seed}: world_late") == VOID_TRIES for seed in voids), void
    assert void.count("world_late") == len(voids) * VOID_TRIES and f"{SEEDS - len(voids)} made beside them" in void
    assert "FileNotFoundError" in gone and "N/A" in not_applicable
    assert crashed == "h1-go with crazyflie: RuntimeError: the drone's process crashed"
    tries = Counter((run.case, run.robot, run.seed) for run in runs.began)
    assert sum(count for (case, robot, _), count in tries.items() if (case, robot) == ("h1-go", "crazyflie")) == 1
    assert {seed: count for (_, robot, seed), count in tries.items() if robot == "lekiwi" and count > 1} == {
        seed: VOID_TRIES for seed in voids}
    assert files(folder) == sorted([lone(INSPECT, "microduck"), lone(INSPECT, "crazyflie")])
    assert sorted(said) == sorted([*(f"FAILED {line}" for line in failed), *(str(folder / f) for f in files(folder))])


def test_a_baselines_seed_whose_run_voided_runs_again_and_the_baseline_fails_when_every_run_voids(folder, monkeypatch):
    voids = Counter({0: 1})  # tries of a seed that void before one counts

    def play(run: Run) -> lane.Called | None:
        if voids[run.seed] > 0:
            voids[run.seed] -= 1
            return lane.Voided([{**VOID, "seed": run.seed}])
        return None

    runs = Runs(monkeypatch, play)
    path = baselines.record(INSPECT, "microduck")
    assert path == folder / lone(INSPECT, "microduck") and path.exists()
    assert Counter(run.seed for run in runs.began) == {0: 2, 1: 1, 2: 1, 100: 1, 101: 1, 102: 1}  # only the void seed again
    runs.began.clear()
    voids[2] = VOID_TRIES
    with pytest.raises(RunVoid) as raised:
        baselines.record(GO, "microduck")
    assert [v["seed"] for v in raised.value.voids] == [2] * VOID_TRIES and len(raised.value.counted) == SEEDS - 1
    assert Counter(run.seed for run in runs.began)[2] == VOID_TRIES
    assert files(folder) == [lone(INSPECT, "microduck")]


@pytest.mark.parametrize("stood", [None, "the one before"])
def test_a_baseline_is_written_whole_only_once_its_last_run_counts(folder, monkeypatch, stood):
    """Its last run voids, and then counts: until then nothing is written, and what stood there stands. Every file has
    the tree as the recording began, though each written makes it read changed."""
    path = folder / lone(GO, "crazyflie")
    if stood:
        path.write_text(stood, encoding="utf-8")
    monkeypatch.setattr(baselines, "git_commit", lambda: ("abc", path.exists() and not stood))
    monkeypatch.setenv("RTB_TEST_WORKERS", "1")
    seen, voids = [], iter([lane.Voided([VOID])])

    def play(run: Run) -> lane.Called | None:
        if run.case == "h1-go":
            seen.append((run.seed, path.read_text(encoding="utf-8") if path.exists() else None))
            return next(voids, None) if len(seen) == SEEDS else None
        return None

    Runs(monkeypatch, play)
    assert baselines.record_pairs([(GO, "crazyflie"), (INSPECT, "crazyflie")], lambda said: None) == []
    assert len(seen) == SEEDS + 1 and {text for _, text in seen} == {stood} and seen[-1][0] == seen[-2][0]
    for case in (GO, INSPECT):
        held = json.loads((folder / lone(case, "crazyflie")).read_text(encoding="utf-8"))
        assert list(held) == ["case", "robot", "engine", "recorded_at", "commit", "seeds"]
        assert held["commit"] == "abc" and len(held["seeds"]) == SEEDS
    assert files(folder) == sorted(lone(case, "crazyflie") for case in (GO, INSPECT))


def test_a_file_that_cant_be_written_is_its_pairs_failure_and_the_one_before_it_stands(folder, monkeypatch):
    path = folder / lone(GO, "crazyflie")
    path.write_text("the one before", encoding="utf-8")
    replace = cachefile.replace
    monkeypatch.setattr(cachefile, "replace",
                        lambda dest, data, tries=1: dest != path and replace(dest, data, tries=tries))
    Runs(monkeypatch)
    (failed,) = baselines.record_pairs([(GO, "crazyflie"), (INSPECT, "crazyflie")], lambda said: None)
    assert "h1-go with crazyflie: OSError" in failed and "could not be written" in failed
    assert path.read_text(encoding="utf-8") == "the one before"
    with pytest.raises(OSError, match="could not be written"):  # alone, it is raised
        baselines.record(GO, "crazyflie")


# ---------------------------------------------------------------- stops


# A module whose run the recording makes in a process of its own: f01's seeds end at once, and f02's each start a
# program, say both their numbers, and wait
HELD = """
    import os, subprocess, sys
    from pathlib import Path

    def held(case, robot, seed):
        if "f01" in case:
            return {"seed": seed, "success": True, "time_to_success_s": 1.0,
                    "safety": {key: [] for key in ("contacts", "near_misses", "static_bumps", "falls")}}
        left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        said = Path(os.environ["SAID"], str(seed))
        said.with_suffix(".tmp").write_text(f"{os.getpid()} {left.pid}")
        said.with_suffix(".tmp").replace(said)
        left.wait()
"""

# `rtb dev baseline --all`, of two pairs of a robot that runs in this process's engine
BASELINE = """
    import os, sys
    from pathlib import Path

    import held
    from rtb import __main__ as cli
    from rtb.core import pairs
    from rtb.testing import baselines

    out = Path(os.environ["OUT"])
    fixtures = Path(os.environ["FIXTURES"])
    pairs.shipped = lambda: [(fixtures / "f01.yaml", "point"), (fixtures / "f02.yaml", "point")]
    pairs.versus = lambda: []
    baselines.reference_here = held.held
    baselines.git_commit = lambda: ("abc", False)
    baselines.path_for = lambda case, robot: out / f"{case}__{robot}.json"
    sys.exit(cli.main(["dev", "baseline", "--all"]))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a process that ends with its parent is Linux's")
@pytest.mark.parametrize("how", ["a terminal's Ctrl-C", "SIGTERM", "two Ctrl-Cs", "SIGKILL"])
def test_a_signal_leaves_no_process_and_no_file_of_a_pair_that_wasnt_whole(tmp_path, how):
    """`rtb dev baseline --all`, its processes real: stopped with two of a pair's four runs under way, each with a program it
    started, it ends 130 and says what wasn't recorded. The pair it had recorded stays, the other has no file, and
    every process has ended. One killed outright says nothing, and leaves no run either."""
    said, out = tmp_path / "said", tmp_path / "baselines"
    said.mkdir()
    for name, text in (("held", HELD), ("baseline", BASELINE)):
        (tmp_path / f"{name}.py").write_text(textwrap.dedent(text), encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(tmp_path / "baseline.py")], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(REPO)]), "RTB_TEST_WORKERS": "2",
             "SAID": str(said), "OUT": str(out), "FIXTURES": str(REPO / "tests" / "fixtures")})
    try:
        deadline = time.monotonic() + PATIENCE_S
        while len(under_way := [path for path in said.iterdir() if not path.suffix]) < 2:
            assert process.poll() is None and time.monotonic() < deadline, process.communicate(timeout=5)
            time.sleep(0.02)
        pids = [int(pid) for path in under_way for pid in path.read_text().split()]
        match how:
            case "a terminal's Ctrl-C":
                os.killpg(process.pid, signal.SIGINT)
            case "two Ctrl-Cs":
                for _ in range(2):
                    os.killpg(process.pid, signal.SIGINT)
            case _:
                process.send_signal(signal.Signals[how])
        stdout, stderr = process.communicate(timeout=PATIENCE_S)
    finally:
        process.kill()
        process.wait()
    runs_ended = [process_ended(pid) for pid in pids[::2]]
    assert len(under_way) == 2 and all(runs_ended), (pids, stderr)
    assert files(out) == ["f01__point.json"] and len(json.loads((out / "f01__point.json").read_text())["seeds"]) == 4
    assert len(list(said.iterdir())) == 2, "another run started after the signal"
    if how == "SIGKILL":
        assert process.returncode == -signal.SIGKILL
        for pid in pids[1::2]:  # a program a run started is the run's to end with it: none did here
            os.kill(pid, signal.SIGKILL)
        return
    assert process.returncode == 130, (stdout, stderr)
    assert "stopped: 1 of 2 pairs weren't recorded" in stdout and "rtb dev baseline: stopped" in stderr
    assert "Traceback" not in stderr and "FAILED" not in stdout, (stdout, stderr)
    assert all(process_ended(pid) for pid in pids)


class _Stack:
    """A stack's stand-in (rtb/trial/stack.py's `Stack`). The first one's world runs until it is killed,
    and any other waits for room on the machine, as a trial waits at the keeper's door."""

    def __init__(self, ask, up: list, waits: list):
        self._ask, self._up, self._waits = ask, up, waits
        self._killed = threading.Event()
        self.out = Path()

    def ask(self):
        return self._ask

    def __enter__(self):
        if self._up:
            self._waits.append(self)
            stopping.sleep(PATIENCE_S)
            pytest.fail("the stop didn't end the wait for room")
        self._up.append(self)
        return self

    def __exit__(self, *exc) -> None:
        self._up.remove(self)

    def wait_world(self, wait_s: float) -> int:
        assert self._killed.wait(PATIENCE_S), "the stop didn't kill the world"
        return 137

    def end_world(self) -> None:
        self._killed.set()

    def world_log(self) -> str:
        return ""


def test_a_ctrl_c_removes_the_stacks_that_are_up_and_starts_none_of_those_that_wait(folder, monkeypatch):
    """The lane's own code, on stacks stood in for: one's world is killed and the stack removed, the others' waits for
    room end, no run is made again, no file is written, and what is raised is KeyboardInterrupt."""
    ask, up, waits, made, said = lane.ask("microduck"), [], [], [], []

    def stack(robots, command, scratch, args, **kw):
        made.append(_Stack(ask, up, waits))
        return made[-1]

    def interrupt() -> None:
        deadline = time.monotonic() + PATIENCE_S
        while not (up and waits) and time.monotonic() < deadline:
            time.sleep(0.005)
        assert signal.getsignal(signal.SIGINT) is not signal.default_int_handler  # the recording's
        signal.raise_signal(signal.SIGINT) if os.name != "posix" else os.kill(os.getpid(), signal.SIGINT)

    monkeypatch.setattr(lane, "_stack", stack)
    sends = threading.Thread(target=interrupt)
    sends.start()
    with pytest.raises(KeyboardInterrupt):
        baselines.record_pairs([(INSPECT, "microduck"), (GO, "microduck")], said.append)
    sends.join()
    assert waits and up == [] and len(made) < 2 * SEEDS and said == ["stopped: 2 of 2 pairs weren't recorded"], said
    assert files(folder) == []


def test_a_ctrl_c_as_the_images_are_made_is_raised_there_and_nothing_runs(folder, monkeypatch):
    def image(robots) -> str:
        os.kill(os.getpid(), signal.SIGINT) if os.name == "posix" else signal.raise_signal(signal.SIGINT)
        time.sleep(PATIENCE_S)
        pytest.fail("the signal waited")

    monkeypatch.setattr(lane, "image", image)
    runs = Runs(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        baselines.record_pairs([(GO, "crazyflie"), (INSPECT, "microduck")], lambda said: None)
    assert runs.began == [] and files(folder) == []


def test_what_its_caller_is_told_can_fail_and_no_run_is_left_under_way(folder, monkeypatch):
    """`said` raises as the first pair's file is said, with runs of the second under way (the first pair's last waits for
    one): each is stopped, and has ended, before that is raised."""
    ends, under_way_too = Counter(), threading.Event()

    def play(run: Run) -> None:
        if run.case == "h1-inspect":
            under_way_too.set()
            try:
                stopping.sleep(PATIENCE_S)
            finally:
                ends[type(sys.exc_info()[1]).__name__] += 1
        elif runs.began[SEEDS - 1:SEEDS] == [run]:
            assert under_way_too.wait(PATIENCE_S)

    def said(text: str) -> None:
        if text.startswith(str(folder)):
            raise BrokenPipeError("the reader has gone")

    runs = Runs(monkeypatch, play)
    with pytest.raises(BrokenPipeError, match="the reader has gone"):
        baselines.record_pairs([(GO, "crazyflie"), (INSPECT, "crazyflie")], said)
    under_way = sum(run.case == "h1-inspect" for run in runs.began)
    assert ends == Counter({"Stopped": under_way}) and 0 < under_way < SEEDS
    assert files(folder) == [lone(GO, "crazyflie")]
