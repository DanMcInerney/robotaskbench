"""The AgileX Hunter SE on the real-time host (rtb/robots/hunter_se/): AgileX's own ROS 2 driver on RTB's chassis and
body, commanded by RTB's node on the robot. Nothing here is compared with a real Hunter SE."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from drop_in import Program
from hunter_routes import Route
from robot_stack import driven, send
from test_kits import house_case

from rtb.core.angles import wrap
from rtb.core.case import load_case
from rtb.core.runner import run_episode
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.hunter_se import realtime
from rtb.robots.hunter_se.kit import REAR_M, TIGHTEST_M

LOT = "suites/standard/worlds/parking_lot.yaml"
# hunter_ros2's README, and the model an owner of this one adds: its launch file's default is the Hunter 2.0
LAUNCH = Program("agilex/launch.sh", "https://github.com/agilexrobotics/hunter_ros2/blob/"
                 "2c932a8d4517e9c91760d0b581b071b3a724838b/README.md",
                 "90bf090cf0d84d7deb8458daf8684c69a164444a774d27d365b0260ff9a16b21")
EXAMPLE = f"{realtime.AGILEX}/bin/demo_hunter_robot can0"  # ugv_sdk's: it takes command mode and prints the chassis's state


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["hunter_se"])
def test_agilexs_driver_drives_turns_reverses_and_stops_rtbs_hunter(robot, monkeypatch):
    """AgileX's driver is started by its README's command, and the SDK's own example shares its CAN bus."""
    command = f"{realtime.REALTIME.setup} && {LAUNCH.text().strip()} robot_model:=hunter_se"
    launched = replace(realtime.BASE, argv=("/bin/bash", "-c", command))
    example = replace(realtime.BASE, name="example", argv=tuple(EXAMPLE.split()))
    units = [launched if u is realtime.BASE else u for u in realtime.REALTIME.units]
    whole = replace(realtime.REALTIME, units=(*units, example))
    monkeypatch.setattr(realtime, "fitted", lambda lidar, gps: whole)
    with driven(house_case(robot, "center_aisle_w", yaw=0.0, world=LOT)) as ep:
        kit = ep.plant.adapters["robot"]

        def after(seconds, linear=None, angular=0.0, again=True):
            """The rear axle's middle and its heading through `seconds` of one command, sent as an owner's node repeats
            it."""
            path, end, said = [], ep.t + seconds, -1.0
            while ep.t < end:
                if linear is not None and ep.t >= said + 0.1 and (again or said < 0):
                    said = ep.t
                    send(ep, verb="cmd_vel", **{"linear.x": linear, "angular.z": angular})
                ep.tick()
                (x, y), yaw = ep.truth().pos["robot"][:2], ep.truth().robot("robot", "yaw")
                path.append((x - REAR_M * math.cos(yaw), y - REAR_M * math.sin(yaw), yaw))
            return np.array(path)

        def radius(path):
            """Of the circle through the second half of a turn's path."""
            p = path[len(path) // 2:, :2] - path[-1, :2]
            x, y, c = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
            return math.sqrt(c + x * x + y * y)

        def far(path):
            return float(np.hypot(*(path[-1, :2] - path[0, :2])))

        while b"start running" not in kit.host.log("hunter_base_node"):
            assert far(after(0.5)) < 0.01 and ep.t < 15, kit.host.log("hunter_base_node")[-3000:]
        assert far(after(4.0, 1.0)) == pytest.approx(3.6, abs=0.3)
        assert far(after(3.0, 0.0)) < 0.4
        # Each forward turn, then back along it. Asked for a circle under 0.55 m, AgileX's node steers 0.283 rad, and the same
        # way in reverse, so the last goes on turning right though it asks to turn left.
        for linear, angular, expected, turns in (
                (0.5, 0.4, TIGHTEST_M, 1), (-0.5, -0.4, TIGHTEST_M, -1), (0.5, -0.4, TIGHTEST_M, -1), (-0.5, 0.4, TIGHTEST_M, 1),
                (0.5, 0.25, 2.0, 1), (-0.5, -0.25, 2.0, -1), (0.5, -1.5, 2.15, -1), (-0.5, 1.5, 2.15, -1)):
            path = after(6.0, linear, angular)
            r, turned = radius(path), wrap(path[-1, 2] - path[0, 2])
            assert r == pytest.approx(expected, rel=0.06) and turned * turns > 1.0, (linear, angular, r, turned)
            after(1.0, 0.0)
        assert far(after(2.0, 1.0, again=False)) < 1.0, "it drove on past the chassis's 500 ms"
        assert far(after(2.0, 1.0)) > 1.0, "it didn't take the next command"
        said = kit.host.log("example").decode(errors="replace")
        assert "Protocol version 2" in said and "control mode: 1 " in said, said[-2000:]
        assert 26 < float(said.rpartition("battery voltage: ")[2].split()[0]) < 28, said[-2000:]


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["hunter_se"])
@pytest.mark.parametrize("mission", ["15-street-crosswalk-courier", "32-lot-dynamic-chain"])
def test_the_missions_with_the_tightest_turns_can_be_driven_on_agilexs_driver(robot, mission):
    """Mission 15 starts facing away from its goal, between tables and bollards, and mission 32 parks in both kinds of
    bay. It starts here where its first drive, straight across the lot, ends."""
    case, route = load_case(f"suites/standard/cases/task-{mission}.yaml"), Route(int(mission[:2]))
    if case.tasks:
        case = case.model_copy(update={"tasks": case.tasks[1:],
                                       "robot": case.robot.model_copy(update={"spawn": "loading_bay", "yaw": 1.34})})
        route.tasks.pop(0)
    result = run_episode(MujocoPlant(), case, case.seeds.dev[0], route, counted=True)
    assert result["success"], result
