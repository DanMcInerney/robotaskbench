"""The episode cache (rtb/core/episode_cache.py): an unchanged MuJoCo episode returns its stored result without
simulating, and anything its result depends on changes the key.

Contracts (the tier marker `contract`, no simulation): the key covers the agent's settings, each task's limit, the code
the robot's episode imports (and none of another robot's), and the data and code files themselves, so a result is never
reused after something it imports changed. End to end, in w01's house (no camera, so no rendering) for a few simulated seconds: an
unchanged episode is reused, a changed case, seed or agent is simulated, and a run that saves files or runs in real time
is never cached, nor is a robot's on the real-time host (a contract).
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from rtb.core.agents import DoNothing, Reference  # noqa: E402
from rtb.core.runner import run_episode  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402
from rtb.core import episode_cache as ec  # noqa: E402
from rtb.testing.baselines import case_for  # noqa: E402
from rtb.testing.cheaters import Rammer  # noqa: E402

CASE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "w01.yaml"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_EPISODE_CACHE", str(tmp_path / "episodes"))
    monkeypatch.setenv("RTB_EPISODE_CACHE_MODE", "use")
    for k in ec._stats:
        monkeypatch.setitem(ec._stats, k, 0)
    return tmp_path / "episodes"


def short(robot="crazyflie", limit_s=3.0):  # a robot on MuJoCo's clock: LeKiwi's runs are never cached
    case = case_for(CASE)
    bare = case.robot.model_copy(update={"name": robot, "options": {"camera": False}})  # no camera: no rendering
    return case.model_copy(update={"limit_s": limit_s, "robot": bare})


def run(case, agent=None, **kw):
    plant = MujocoPlant()
    try:
        return run_episode(plant, case, 0, agent or Reference(), **kw), plant
    finally:
        plant.close()


def test_an_unchanged_episode_comes_back_from_the_cache_and_a_changed_case_seed_or_agent_is_simulated_again(cache):
    first, _ = run(short())
    assert ec._stats["stored"] == 1 and ec._stats["hits"] == 0
    plant = MujocoPlant()
    again = run_episode(plant, short(), 0, Reference())
    assert plant.adapter is None  # the world was never built
    assert again == json.loads(json.dumps(first)) and ec._stats["hits"] == 1
    run(short(limit_s=4.0))
    run(short(), DoNothing())
    plant = MujocoPlant()
    try:
        run_episode(plant, short(), 1, Reference())
    finally:
        plant.close()
    assert ec._stats["stored"] == 4 and ec._stats["hits"] == 1


@pytest.mark.contract
def test_an_agents_settings_are_part_of_the_key():
    case = short()
    a = ec.episode_key(MujocoPlant(), case, 0, Rammer(z=1.2), clock="fast", control_dt=0.05, stop_on_success=True)
    b = ec.episode_key(MujocoPlant(), case, 0, Rammer(z=2.0), clock="fast", control_dt=0.05, stop_on_success=True)
    c = ec.episode_key(MujocoPlant(), case, 0, Rammer(z=1.2), clock="fast", control_dt=0.05, stop_on_success=False)
    assert len({a, b, c}) == 3


@pytest.mark.contract
def test_a_chains_key_has_each_tasks_limit_and_not_their_sum_alone(monkeypatch):
    """A baseline re-recorded can move a chain's limits between its tasks and leave their sum, and its reference time,
    as they were: another episode, since a task is ended, and the next given, by its own. The key had the sum, so the
    old one came back."""
    chain = case_for(CASE.with_name("f02.yaml"))
    keys, wholes = [], []
    for limits in ([30.0, 40.0], [35.0, 35.0]):
        monkeypatch.setattr(type(chain), "limits", lambda self, limits=limits: limits)
        wholes.append(chain.limit())
        keys.append(ec.episode_key(MujocoPlant(), chain, 0, DoNothing(), clock="fast", control_dt=0.05,
                                   stop_on_success=True))
    assert wholes[0] == wholes[1] and keys[0] != keys[1]


@pytest.mark.contract
def test_a_robots_key_covers_its_own_code_and_not_the_other_robots():
    shared = ec.ENTRIES + ("rtb.mujoco.plant", "rtb.core.agents")
    burger, lekiwi = (set(ec._closure(shared, (r,))) for r in ("turtlebot3", "lekiwi"))
    assert "rtb.robots.turtlebot3.kit" in burger and "rtb.core.checks" in burger and "rtb.mujoco.plant" in burger
    assert not {"rtb.robots.crazyflie.kit", "rtb.robots.lekiwi.kit", "rtb.mujoco.robots.arm_ik"} & burger
    # LeKiwi builds on the SO-101's arm kinematics
    assert {"rtb.robots.lekiwi.kit", "rtb.kits.pilot", "rtb.mujoco.robots.arm_ik"} <= lekiwi
    assert not any(m.startswith(("rtb.blender", "rtb.record", "rtb.bench")) for m in burger | lekiwi)


def test_runs_that_save_files_render_or_run_in_real_time_are_never_cached(cache, tmp_path):
    run(short(), out_dir=tmp_path / "out")
    run(short(limit_s=0.5), clock="realtime")
    assert ec._stats["stored"] == 0 and ec._stats["uncachable"] == 2
    assert (tmp_path / "out" / "world" / "result.json").exists()


@pytest.mark.contract
def test_a_change_to_code_a_run_imports_to_the_world_or_to_a_robot_it_uses_changes_the_key(monkeypatch):
    case, agent, plant = short(), Reference(), MujocoPlant()

    def key(robot_case=case):
        return ec.episode_key(plant, robot_case, 0, agent, clock="fast", control_dt=0.05, stop_on_success=True)

    def edited(*names):  # files by their path's end
        real = ec._hash_file
        monkeypatch.setattr(ec, "_hash_file",
                            lambda path: real(path) + "+edited" if path.as_posix().endswith(names) else real(path))

    base, base_other = key(), key(short("lekiwi"))
    assert key() == base
    edited("/leaves.py")  # the check language, which the referee runs
    assert key() != base
    monkeypatch.undo()
    edited("crazyflie/kit.py")  # the robot's own module
    assert key() != base
    assert key(short("lekiwi")) == base_other  # but another robot's episode does not care
    monkeypatch.undo()
    edited("/house.yaml", "/assets.yaml")  # the world's map and the shared catalog
    assert key() != base
    monkeypatch.undo()
    scripted = case.robot.model_copy(update={"name": "lekiwi", "entity": "second", "role": "scripted",
                                             "script": {"kind": "route", "goal": "kitchen"}})
    two = case.model_copy(update={"robots": [*case.robots, scripted]})  # a scripted robot is part of the run too
    base_two = key(two)
    edited("lekiwi/kit.py")
    assert key(two) != base_two and key() == base


@pytest.mark.contract
def test_a_robot_on_the_real_time_host_is_never_cached():
    """LeKiwi runs LeRobot's host in its robot's own container on the wall's clock (rtb/hosts/realtime/): its run doesn't
    repeat, and the host is in the robot's image, which no key holds. The Crazyflie, on MuJoCo's own clock, is
    cached."""
    plant = MujocoPlant()
    assert not ec.cachable(plant, short("lekiwi"), clock="fast", out_dir=None)
    assert ec.cachable(plant, short(), clock="fast", out_dir=None)
