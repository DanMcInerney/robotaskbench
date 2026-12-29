"""What a robot earns that did nothing: not by closing every task, nor by a shove of the case's own."""

from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest
from casefiles import ROOT

from rtb.bench import bench
from rtb.bench.suites import resolve_suite_bench
from rtb.core.agents import DoNothing
from rtb.core.case import Realism, ShockSpec, load_case
from rtb.core.episode import Driver, Episode, drive
from rtb.core.runner import run_episode
from rtb.core.voids import voids_of
from rtb.core.world import WorldMap
from rtb.mujoco.plant import MujocoPlant

TIDY = load_case(ROOT / "suites/standard/cases/task-09-house-two-item-tidy.yaml").legs()[0]


class Closes(Driver):
    closes = True

    def __init__(self, side):
        self.entity = side

    def done(self, ep):
        return True


@pytest.mark.parametrize("shard", range(8))
def test_closing_every_task_of_every_mission_at_once_earns_nothing(shard):
    for trial in bench.plan(bench.load(resolve_suite_bench("standard")))[shard::8]:
        case = load_case(trial.case)
        with closing(MujocoPlant(direct_dev=True)) as plant, closing(Episode(plant, case, trial.seed)) as ep:
            drive(ep, *map(Closes, ep.sides))
            result = ep.result(*["closes"] * len(ep.sides))
        assert not voids_of(result) and len(result.get("tasks", [])) == len(case.tasks or []), trial
        sides = result["sides"].values() if case.is_multi_robot else [result]
        assert all(side["first_motion_t"] is None for side in sides), trial
        for judged in (result, *sides):
            assert not judged["success"] and judged["score"]["value"] == 0, trial


class Once(DoNothing):
    speaks = "raw"

    def __init__(self, *commands):
        self.commands = list(commands)

    def act(self, obs, truth=None):
        sent, self.commands = self.commands, []
        return sent


def shoved(limit_s: float, *shoves: ShockSpec):
    return TIDY.model_copy(update={"limit_s": limit_s, "part": None,
                                   "realism": TIDY.realism.model_copy(update={"shocks": list(shoves)})})


def test_a_shove_is_not_credited_to_a_robot_that_was_told_to_stand_still():
    shove = ShockSpec(t_s=2.5, accel_g=(-1.05, 0, 0), duration_s=0.65)

    def play(*commands):
        with closing(MujocoPlant(direct_dev=True)) as plant:
            result = run_episode(plant, shoved(3.5, shove), 0, Once(*commands), counted=True)
            return plant.data.qpos.tobytes(), result["first_motion_t"], result["score"]["value"]

    idle = play()
    assert idle[1:] == (None, 0)
    for still in ({"verb": "drive", "linear": 0., "angular": 0.}, {"verb": "joints", "translate_mobile_base": 0.}):
        state, *earned = play(still)
        assert state != idle[0] and earned == [None, 0], still  # it reached the wheels, and moved nothing
    _, t, score = play({"verb": "joints", "translate_mobile_base": -.25})
    assert 0 < t < shove.t_s and score > 0


def test_a_shove_with_a_region_waits_until_its_robot_is_there_and_then_ends():
    """What the ground of a place does to a robot, it does as the robot walks on it."""
    world = WorldMap.load(TIDY.world)
    here, away = (next(n for n, r in world.regions.items() if r.contains(world.spot(TIDY.robot.spawn)[:2]) is inside)
                  for inside in (True, False))
    shoves = [ShockSpec(t_s=0.5, region=r, accel_g=(0, 0.3, 0), duration_s=0.1, label=r) for r in (here, away)]
    with closing(MujocoPlant(direct_dev=True)) as plant:
        run_episode(plant, shoved(1.5, *shoves), 0, Once(), counted=True)
        fired = plant.report()["realism_engine"]["shocks_fired"]
        assert np.allclose(plant.data.xfrc_applied, 0)
    assert [(s["label"], round(s["t_s"], 1)) for s in fired] == [(here, 0.5)]
    nowhere = shoved(1.5, shoves[0].model_copy(update={"region": "the_moon"}))
    assert "region the_moon" in nowhere.check_names(world)


def test_a_number_of_the_cases_own_replaces_its_realism_profiles_even_when_it_is_zero():
    numbers = Realism(profile="harsh", control_delay_ms=0.0, battery_sag_pct=0.0).numbers()
    assert (numbers["control_delay_ms"], numbers["battery_sag_pct"]) == (0.0, 0.0) and numbers["pose_noise_m"] > 0
