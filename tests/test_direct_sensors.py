"""The development proxy must expose the instruments a robot actually carries."""
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.kits import lds03
from rtb.mujoco.plant import MujocoPlant
from rtb.record.capture import KEYFRAME_SPEC


def test_blind_courier_uses_mounted_sensors():
    case = load_case(next(Path("suites/standard/cases").glob("*blind-lidar*")))
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.build(case, 0)
        assert "scan" not in plant.observe()
        checkpoint = np.empty(mujoco.mj_stateSize(plant.model, KEYFRAME_SPEC))
        mujoco.mj_getState(plant.model, plant.data, checkpoint, KEYFRAME_SPEC)
        plant.step(.25)
        obs = plant.agent_obs(plant.observe())
        assert "camera" not in obs
        assert obs["imu"]["linear_acceleration"][2] == pytest.approx(9.81, abs=.5)
        scan = obs["scan"]
        assert .1 < scan["t"] <= obs["t"]
        assert scan["clockwise"] and len(scan["mm"]) == 401
        assert scan["first_deg"] == scan["step_deg"] == pytest.approx(360 / 401)
        robot = plant.adapters["robot"]
        assert isinstance(robot.lidar.cast, lds03.Returning)
        distances = robot.lidar.cast(np.radians(np.arange(1, 402) * scan["step_deg"]))
        hits = np.asarray(scan["mm"]) > 0
        assert hits.sum() > 20
        assert np.median(abs(distances[hits] - np.asarray(scan["mm"])[hits] / 1000)) < .025
        scan["mm"].clear()
        assert len(plant.observe()["scan"]["mm"]) == 401
        plant.step(.2)
        assert plant.observe()["scan"]["t"] > scan["t"]
        plant.restore_state(checkpoint)
        assert "scan" not in plant.observe()
        plant.step(.25)
        assert plant.observe()["scan"]["t"] == scan["t"]


@pytest.mark.parametrize("commands", [10, 20])
def test_biped_stops_stepping_after_speed_lease_ends(commands):
    case = load_case(next(Path("suites/standard/cases").glob("*humanoid-kitting*")))
    with closing(MujocoPlant(render=False, direct_dev=True, headless_physics=True)) as plant:
        plant.build(case, 1)
        plant.step(.9)
        start = plant.observe()["pose"]
        for _ in range(commands):
            assert plant.command(dict(verb="move_by_speed", vx=.35, vy=0., yaw_rate=0., ttl_s=.375))["ok"]
            plant.step(.3)
        plant.step(3.)
        # Test foot motion separately from postural corrections at the waist.
        feet = plant.body()._biped_feet
        soles = plant.data.xpos[list(feet)].copy()
        for _ in range(20):
            plant.step(.05)
            assert plant.observe()["pose"][2] > .7
            assert np.max(abs(plant.data.xpos[list(feet), 2] - soles[:, 2])) < .005
        stopped = plant.data.qpos.copy()
        assert np.linalg.norm(np.subtract(plant.observe()["pose"][:2], start[:2])) > .4
        for _ in range(20):
            plant.step(.05)
            assert plant.observe()["pose"][2] > .7
            assert np.max(abs(plant.data.qpos - stopped)) < .04
