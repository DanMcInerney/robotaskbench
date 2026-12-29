"""A leg that says to cross something is met by getting to the other side: graded on where robots walked."""

import math

import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.checks import State
from rtb.core.referee import Basis, Referee
from rtb.core.world import WorldMap

YARD, TRAIL = "task-23-yard-storm-patrol", "task-24-trail-canopy-patrol"
LEG = {YARD: 1, TRAIL: 0}

CROSSED = [  # the first four as a Go2 went when a language model drove it, to where it closed the leg
    (YARD, [(8.6, 1.0), (8.2, 2.4), (8.1, 4.2), (8.1, 5.2), (7.9, 6.9), (8.5, 8.2), (8.65, 8.70)]),
    (YARD, [(8.9, 1.4), (8.4, 2.6), (8.6, 4.2), (8.9, 5.8), (9.1, 7.5), (8.97, 8.57)]),
    (TRAIL, [(4.0, 4.0), (11.9, 12.4), (13.2, 14.0), (15.3, 13.5), (18.7, 13.7), (21.53, 13.94)]),
    (TRAIL, [(4.0, 4.0), (10.3, 12.1), (13.2, 14.0), (15.7, 14.2), (19.2, 14.0), (21.52, 13.78)]),
    (YARD, [(9.0, 1.8), (7.0, 5.6), (4.5, 7.4)]),  # off the berm's west side, towards the ramp
    (YARD, [(9.0, 1.8), (11.0, 5.6), (13.4, 7.6)]),  # off its east side
    (TRAIL, [(4.0, 4.0), (11.5, 14.0), (20.5, 14.0), (22.0, 11.5)]),  # over, and on towards the canopy
]
NOT_CROSSED = [
    (YARD, [(9.0, 1.8), (9.0, 5.0)], "stopped before the top"),
    (YARD, [(9.0, 1.8), (9.0, 6.5)], "stopped on the far slope"),
    (YARD, [(9.0, 1.8), (9.0, 6.5), (9.0, 2.0)], "went over the top and came back"),
    (YARD, [(9.0, 1.8), (4.0, 2.0), (4.0, 9.0), (9.0, 9.0)], "walked round the berm"),
    (TRAIL, [(4.0, 4.0), (11.5, 14.0), (13.0, 14.0)], "stopped on the near ramp"),
    (TRAIL, [(4.0, 4.0), (11.5, 14.0), (16.5, 14.0)], "stopped on the deck"),
    (TRAIL, [(4.0, 4.0), (11.5, 14.0), (17.0, 14.0), (11.0, 14.0)], "turned back from the deck"),
    (TRAIL, [(4.0, 4.0), (21.0, 4.0), (21.5, 14.0)], "went round to the far side"),
]


def _walk(name, way, speed=0.5, dt=0.05):
    """The leg's own referee, shown a robot that walks `way`, closes the leg and stands still."""
    leg = load_case(f"suites/standard/cases/{name}.yaml").legs()[LEG[name]]
    referee, t = Referee(leg, WorldMap.load(leg.world), seed=0), 0.0

    def tick(x, y):
        nonlocal t
        t += dt
        referee.update(State(t=t, pos={"robot": np.array([x, y, 0.32])}, radius={"robot": 0.2},
                             extra={"robots": {"robot": {"fallen": False, "up_z": 1.0}}}))

    for (x0, y0), (x1, y1) in zip(way, way[1:]):
        steps = math.ceil(math.hypot(x1 - x0, y1 - y0) / (speed * dt))
        for i in range(steps):
            tick(x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps)
    hold = leg.claim_window_s
    referee.end(hold, Basis.CLAIM)
    for _ in range(math.ceil(hold / dt) + 2):
        tick(*way[-1])
    return referee.result()


@pytest.mark.parametrize("name,way", CROSSED)
def test_a_robot_that_got_to_the_other_side_has_crossed(name, way):
    result = _walk(name, way)
    assert result["success"] and result["score"]["progress"] == 1.0


@pytest.mark.parametrize("name,way,why", NOT_CROSSED)
def test_a_robot_that_did_not_get_across_has_not(name, way, why):
    result = _walk(name, way)
    assert not result["success"] and result["score"]["progress"] < 0.95, why


@pytest.mark.parametrize("name,way", [(YARD, [(9.0, 1.8), (9.0, 6.5)]), (TRAIL, [(4.0, 4.0), (11.5, 14.0), (16.5, 14.0)])])
def test_getting_part_of_the_way_over_earns_part_of_the_leg(name, way):
    near, far = _walk(name, way[:-1] + [tuple(np.add(way[-2], 0.1))]), _walk(name, way)
    assert 0.0 < near["score"]["progress"] < far["score"]["progress"]
