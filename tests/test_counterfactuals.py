"""Exercise the real referee with alternate histories. No GPU, solver login or network."""

from contextlib import closing
from pathlib import Path

import pytest
import yaml

from rtb import record
from rtb.bench import bench
from rtb.bench.suites import resolve_suite_bench
from rtb.core.agents import DoNothing
from rtb.core.case import ShockSpec, load_case
from rtb.core.episode import Driver, Episode, drive
from rtb.core.runner import run_episode
from rtb.core.voids import voids_of
from rtb.exits import Refused
from rtb.mujoco.plant import MujocoPlant
from rtb.record.fork import fork_trial

TIDY = Path("suites/standard/cases/task-09-house-two-item-tidy.yaml")


class _ClaimOnly(Driver):
    closes = True

    def __init__(self, side):
        self.entity = side

    def done(self, ep):
        return True


@pytest.fixture(scope="module")
def official():
    return list(bench.plan(bench.load(resolve_suite_bench("standard"))))


@pytest.mark.parametrize("shard", range(8))
def test_claiming_every_assignment_without_acting_earns_nothing(official, shard):
    # Exercise all sides, including the worlds the current boxed worker cannot dispatch.
    # Shard the plan to keep collection cheap on each worker.
    for row in official[shard::8]:
        case = load_case(row.case)
        with closing(MujocoPlant(direct_dev=True, headless_physics=True)) as plant, \
                closing(Episode(plant, case, row.seed)) as ep:
            drivers = [_ClaimOnly(side) for side in ep.sides]
            drive(ep, *drivers)
            result = ep.result(*["claim"] * len(drivers))
            assert not voids_of(result), row
            assert not result["success"] and result["score"]["value"] == 0, row
            sides = result["sides"].values() if case.is_multi_robot else [result]
            for side in sides:
                assert side["first_motion_t"] is None, row
                assert not side["success"] and side["score"]["value"] == 0, row
            assert len(result.get("tasks", [])) == len(case.tasks or []), row


class _Once(DoNothing):
    speaks = "raw"

    def __init__(self, cmd):
        self.cmd = cmd

    def act(self, obs, truth=None):
        cmd, self.cmd = self.cmd, None
        return [] if cmd is None else [cmd]


def test_identical_shove_cannot_be_credited_to_a_stop_or_expired_neutral_command():
    base = load_case(TIDY).legs()[0]
    shove = ShockSpec(t_s=2.5, accel_g=(-1.05, 0, 0), duration_s=0.65)
    case = base.model_copy(update={"limit_s": 3.5, "part": None,
                                  "realism": base.realism.model_copy(update={"shocks": [shove]})})

    def play(cmd):
        with closing(MujocoPlant(direct_dev=True, headless_physics=True)) as plant:
            result = run_episode(plant, case, 0, _Once(cmd), counted=True)
            return plant.data.qpos.tobytes(), result["first_motion_t"], result["score"]["value"]

    idle = play(None)
    assert idle[1:] == (None, 0)
    assert play({"verb": "stop"}) == idle
    assert play({"verb": "move_by_speed", "vx": 0., "ttl_s": .1}) == idle
    moved, t, score = play({"verb": "move_by_speed", "vx": -.35, "ttl_s": 2.1})
    assert moved != idle[0] and 0 < t < shove.t_s and score > 0


def test_fork_during_settling_and_after_handoff_preserves_both_task_histories(tmp_path):
    class ClaimAtLimit(_Once):
        closes = True

    config = yaml.safe_load(TIDY.read_text())
    for task, duration in zip(config["tasks"], [1., 3.], strict=True):
        task.update(limit_s=duration, hold_s=.25)
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(config))
    case = load_case(path)
    src = tmp_path / "original"
    with closing(MujocoPlant(render=False, record_dir=src, direct_dev=True)) as plant:
        drive_once = ClaimAtLimit({"verb": "move_by_speed", "vx": -.2, "ttl_s": .5})
        original = run_episode(plant, case, 0, drive_once, out_dir=src)
        plant.save(src)
        record.write_trial(src, case, 0, robots={"robot": case.robot.name}, players={"robot": "idle"})
    assert 2 < original["tasks"][1]["given_t"] < 3
    for checkpoint in (2, 3):
        fork = fork_trial(src, checkpoint, agent=ClaimAtLimit(None), out_dir=tmp_path / str(checkpoint))
        assert fork["fork_restored_s"] == pytest.approx(checkpoint)
        assert fork["tasks"] == original["tasks"]
        assert fork["sim_time_s"] == original["sim_time_s"]
        assert not fork["leaderboard_eligible"]
    with pytest.raises(Refused, match="output directory"):
        fork_trial(src, 2, out_dir=src)
    (record.world(src) / "commands.jsonl").write_text("")
    with pytest.raises(Refused, match="incomplete"):
        fork_trial(src, 2, out_dir=tmp_path / "missing")
