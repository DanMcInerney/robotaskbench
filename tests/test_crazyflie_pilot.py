"""The Crazyflie's pilot over a flight's phases (rtb/robots/crazyflie/kit.py), with the truth a stub and no firmware: a
verb that comes while it takes off or lands. No shipped reference sends one, but a tools-mode solver can."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from rtb.robots.crazyflie.kit import (AIR, BIT_HL_ACTIVE, BIT_HL_FINISHED, GROUND, TAKING_OFF, Air, Ground, Landing,
                                      Pilot)

pytestmark = pytest.mark.contract

LAND = {"verb": "land"}


def _pilot(flight, z: float = 1.0) -> Pilot:
    """A pilot whose flight has reached `flight` as a flight does: a turn on the spot takes it off, and the supervisor's
    bits for a finished take-off put it in the air."""
    truth = NS(pos={"robot": np.array([0.0, 0.0, z])}, radius={"robot": 0.05}, robot=lambda name, key, default=None: default)
    pilot = Pilot(NS(name="t", privileged=True, reset=lambda *a: None, act=lambda *a: []), NS(truth=lambda: truth))
    pilot.reset(NS(safety=NS(watch=[]), movers=[], robot=NS(entity="robot", name="crazyflie", options={})), None,
                {"t": 0.0, "state": {}})
    pilot.act({"t": 0.1, "state": {}}, truth)
    if flight is not GROUND:
        pilot.accept({"verb": "rotate", "yaw": 0.0})  # the first goal that moves it: the take-off
    if flight is AIR:
        pilot.act({"t": 0.1, "state": {"supervisor.info": BIT_HL_ACTIVE | BIT_HL_FINISHED}}, truth)
    assert pilot.flight == flight, pilot.flight
    return pilot


def test_on_the_ground_a_land_has_arrived():
    pilot = _pilot(GROUND, z=0.01)
    assert pilot.accept(LAND) == [] and pilot.arrived and isinstance(pilot.flight, Ground)


def test_a_second_land_lets_the_landing_go_on():
    pilot = _pilot(AIR)
    pilot.accept(LAND)
    assert isinstance(pilot.flight, Landing) and pilot.drive()
    pilot.accept(LAND)
    assert isinstance(pilot.flight, Landing) and not pilot.arrived and pilot.drive()


def test_a_land_in_the_take_off_begins_at_its_end():
    pilot = _pilot(TAKING_OFF)
    pilot.accept(LAND)
    assert not pilot.arrived and pilot.drive() == []
    pilot.st = {"supervisor.info": BIT_HL_ACTIVE | BIT_HL_FINISHED}
    assert pilot.drive() and isinstance(pilot.flight, Landing) and not pilot.arrived


@pytest.mark.parametrize("verb", [{"verb": "move_to_point", "x": 1.0, "y": 0.0}, {"verb": "rotate", "yaw": 1.0},
                                  {"verb": "move_by_speed", "vx": 0.1}, {"verb": "stop"}])
def test_a_landing_given_up_holds_its_height_and_sends_no_take_off(verb):
    pilot = _pilot(AIR)
    pilot.accept(LAND)
    sent = pilot.accept(verb)
    assert not [c for c in sent if c["verb"] == "takeoff"], sent
    assert isinstance(pilot.flight, Air) and pilot.z_goal == 1.0
    assert pilot.drive()  # setpoints again: left with none, the firmware's watchdog would drop it
