"""The Hello Robot Stretch 3 on the real-time host (rtb/robots/stretch3/): Hello Robot's own driver on RTB's boards and
body, commanded by RTB's program on the robot. Nothing here is compared with a real Stretch."""

import numpy as np
import pytest
from robot_stack import driven, went
from test_kits import house_case


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["stretch3"])
def test_hello_robots_driver_drives_turns_and_moves_every_joint_of_rtbs_stretch(robot):
    with driven(house_case(robot, yaw=0.0)) as ep:
        kit = ep.plant.adapters["robot"]

        def at(joint):
            return float(kit.data.joint(f"robot/{joint}").qpos[0])

        def drive(seconds, **speed):  # again and again, as the driver asks
            return went(ep, seconds, every=0.2, verb="drive", **speed)

        assert np.abs(went(ep, 2.0)).max() < 0.01
        assert ep.truth().robot("robot", "controlled") is False  # so a push now would be no motion of its own
        ahead, left, turned = drive(5.0, linear=0.3)
        assert 0.8 < ahead < 1.5 and abs(left) < 0.1 and abs(turned) < 0.1
        assert ep.truth().robot("robot", "controlled") is True
        assert went(ep, 4.0)[0] < 0.6 and np.abs(went(ep, 1.0)).max() < 0.01  # the driver stopped it by itself
        assert 2.4 < drive(6.0, angular=0.5)[2] < 3.1
        went(ep, 4.0)
        went(ep, 6.0, verb="joints", joint_lift=0.8, wrist_extension=0.3, joint_head_pan=-1.0, joint_head_tilt=-0.4)
        assert at("joint_lift") == pytest.approx(0.8, abs=0.01) and at("joint_head_pan") == pytest.approx(-1.0, abs=0.05)
