"""The Unitree Go2 on the real-time host (rtb/robots/unitree_go2/): Unitree's SportClient, called by a program on the
robot, and RTB's walk behind the service it calls. Nothing here is compared with a real Go2."""

from __future__ import annotations

import math

import numpy as np
import pytest
from robot_stack import driven, send, went
from test_kits import house_case

from rtb.core.case import load_case
from rtb.robots.unitree_go2 import bus

CASES = "suites/standard/cases"
CHEST_UP, LYING = 20.0, 0.12  # degrees; metres


@pytest.mark.parametrize("bad", [(0, math.nan), (2, math.inf), (3, -1.0), (4, -1.0)])  # an angle, a torque, the two gains
def test_a_motor_command_that_would_break_the_physics_goes_no_further(bad):
    asked = np.tile([0.5, 0.0, 1.0, 40.0, 3.0], (12, 1)).astype("<f4")

    def frame():
        return bus._ASKS.pack(bus.MAGIC, 1, 1) + asked.tobytes()

    assert (bus.down(frame())[2] == asked).all()
    asked[7, bad[0]] = bad[1]
    assert bus.down(frame()) is None


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["unitree_go2"])
def test_it_stands_walks_turns_sits_lies_down_and_gets_up_after_a_fall(robot):
    with driven(house_case(robot, yaw=0.0)) as ep:
        view = ep.plant.adapters["robot"].view
        floor = float(view.pos()[2]) - 0.30

        def height():
            return float(view.pos()[2]) - floor

        def pitch():
            return math.degrees(math.asin(view.data.xmat[view.root][6]))  # its nose up is positive

        def move(seconds, every=None, **velocity):
            return went(ep, seconds, every=every, verb="Move", **velocity)

        def sport(call, seconds):
            went(ep, seconds, verb="sport", call=call)

        ahead, left, turned = went(ep, 2.0)
        assert math.hypot(ahead, left) < 0.05 and abs(turned) < 0.05 and height() > 0.27
        assert 0.3 < move(2.0, vx=0.5)[0] < 0.7  # one Move holds a second
        assert abs(went(ep, 1.5)[0]) < 0.05  # and it has stopped
        assert 2.4 < move(4.0, every=0.3, vx=0.8)[0] < 3.6
        sport("StopMove", 1.5)
        assert move(3.0, every=0.3, vy=0.3)[1] > 0.4
        assert move(3.0, every=0.3, vyaw=-1.0)[2] < -1.7
        went(ep, 1.5)
        sport("Sit", 3.0)
        assert pitch() > CHEST_UP
        sport("RiseSit", 3.0)
        assert abs(pitch()) < 5 and height() > 0.27
        sport("StandDown", 3.0)
        assert height() < LYING
        sport("StandUp", 3.0)
        assert height() > 0.27
        assert abs(move(1.0, vx=0.5)[0]) < 0.03  # its joints are locked
        sport("BalanceStand", 1.0)
        assert move(2.0, vx=0.5)[0] > 0.3
        sport("Damp", 2.0)
        assert height() < 0.2
        sport("RecoveryStand", 4.0)
        assert height() > 0.27


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["unitree_go2"])
@pytest.mark.parametrize("mission, way, climbs, upright", [
    ("task-19-yard-ramp-climb", [(2.4, 7.0), (2.2, 11.8), (9.0, 11.8)], 0.38, 0.7),  # 4.3 m of concrete, 5 degrees up
    # over the creek and under the trees, and over loose gravel
    ("task-24-trail-canopy-patrol", [(6.5, 11.5), (11.5, 14.0), (16.0, 14.0), (20.5, 14.0), (22.0, 9.5)], None, 0.7),
    ("task-23-yard-storm-patrol", [(9.0, 1.8), (9.0, 5.5), (9.0, 8.8)], None, 0.7),
    ("task-19-yard-ramp-climb", [(2.4, 7.0), (2.2, 11.8), (9.0, 11.8), (14.6, 11.8)], 0.0, 0.7),  # and down the stairs
    # over the ramp's sides, where it is 6 to 10 cm high. It leans far there, so only the 60 degrees that end a trial count
    ("task-19-yard-ramp-climb", [(2.4, 7.0), (3.9, 9.8), (3.3, 10.9), (3.2, 13.8)], None, 0.5),
], ids=["ramp", "footbridge", "gravel", "stairs", "ramp's sides"])
def test_it_walks_the_missions_ways(robot, mission, way, climbs, upright):
    """At 0.95 m/s, steered by its true position as an operator steers by what he sees: it arrives on its feet, through
    the shove that each patrol gives it on its way."""
    with driven(load_case(f"{CASES}/{mission}.yaml")) as ep:
        view = ep.plant.adapters["robot"].view
        z0, said, left = float(view.pos()[2]), -1.0, list(way)
        while left and ep.t < 80.0:
            x, y = view.pos()[:2]
            off = math.dist((x, y), left[0])
            turn = math.remainder(math.atan2(left[0][1] - y, left[0][0] - x) - view.yaw(), math.tau)
            if off < 0.35:
                left.pop(0)
            elif ep.t >= said + 0.2:
                said, ahead = ep.t, min(0.95, 1.2 * off + 0.2) * math.cos(turn) if abs(turn) < 0.85 else 0.0
                send(ep, verb="Move", vx=ahead, vyaw=max(-1.0, min(1.0, 1.8 * turn)))
            ep.tick()
            assert view.up_z() > upright, f"it fell at {ep.t:.1f} s, on its way to {left[0]}"
        assert not left and (climbs is None or float(view.pos()[2]) - z0 == pytest.approx(climbs, abs=0.08))
