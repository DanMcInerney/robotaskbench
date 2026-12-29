"""The robots' radio (rtb/core/radio.py): its range, its delay and what it can carry; the walls in its way; and a run's
record of it, `world/radio.jsonl`."""

from __future__ import annotations

import json

import numpy as np

from rtb.core.agents import Agent
from rtb.core.case import Case
from rtb.core.radio import RadioMedium, RadioSpec
from rtb.core.runner import run_roster
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant


def team(engine: str, robot: str, **spawns: str) -> dict:
    """A case for a robot at each of `spawns`, in the house."""
    return {"id": "radio", "engine": engine, "world": "house", "say": "Go to the dining room.", "category": ["go"],
            "seeds": {"dev": [0]}, "limit_s": 20.0,
            "roster": [{"id": name, "robot": robot, "spawn": spawn,
                        "success": {"inside": {"entity": name, "region": "dining"}}} for name, spawn in spawns.items()]}


def test_a_radio_reaches_its_range_after_its_delay():
    medium = RadioMedium(RadioSpec(range_m=5.0, through_walls=True, latency_ms=100.0, kbps=100.0), ("a", "near", "far"))
    at = {"a": np.zeros(3), "near": np.array([3.0, 0.0, 0.0]), "far": np.array([8.0, 0.0, 0.0])}
    ack = medium.send("a", {"msg": "hello"}, to="*", t=1.0, positions=at)
    assert ack["ok"] and (ack["queued"], ack["dropped"]) == (1, 1)
    medium.deliver(1.05)
    assert medium.recv("near") == []
    medium.deliver(1.15)
    (packet,) = medium.recv("near")
    assert (packet["from"], packet["to"], packet["payload"]) == ("a", "near", {"msg": "hello"})
    assert medium.recv("near") == [] and medium.recv("far") == []


def test_a_slow_radio_takes_no_more_than_it_can_carry_and_catches_up_with_time():
    slow = RadioMedium(RadioSpec(range_m=10.0, kbps=1.0), ("a", "b"))
    big, at = {"data": "x" * 3000}, {"a": np.zeros(3), "b": np.ones(3)}
    sent = [slow.send("a", big, to="b", t=t, positions=at) for t in (0.0, 0.0, 20.0)]
    assert [ack["ok"] for ack in sent] == [True, False, True] and "bandwidth" in sent[1]["reason"]
    assert slow.summary()["dropped_bandwidth"] == 1


def test_a_wall_stops_a_radio_that_does_not_go_through_walls_and_furniture_stops_none():
    plant = MujocoPlant(render=False)
    try:
        case = team("mujoco", "holybro_x500", bed="bedroom", study="study", hall="hall", living="living")
        for robot in case["roster"]:
            robot["options"] = {"camera": False}
        plant.build(Case.model_validate(case), seed=0)
        at, clear = plant.truth().pos, plant.radio_los_fn()
        assert clear("bed", "study", at["bed"], at["study"]) is False
        assert clear("living", "hall", at["living"], at["living"] + [0.8, 0.0, 0.0]) is True
        # an armchair stands between these two
        assert clear("living", "hall", np.array([7.66, 0.7, 0.3]), np.array([7.66, 2.6, 0.3])) is True
        for through, queued in ((False, 0), (True, 1)):
            medium = RadioMedium(RadioSpec(range_m=20.0, through_walls=through), ("bed", "study"), los_fn=clear)
            ack = medium.send("bed", {"ping": 1}, to="study", t=0.0, positions=at)
            assert (ack["queued"], ack["dropped"]) == (queued, 1 - queued)
            assert medium.summary()["dropped_wall_occluded"] == 1 - queued
    finally:
        plant.close()


class Scout(Agent):
    """Tells the runner once where to go."""

    name = "scout"

    def __init__(self, xy):
        self.say = [{"verb": "radio_send", "to": "runner", "payload": {"go": [float(v) for v in xy]}}]

    def act(self, obs, state=None):
        said, self.say = self.say, []
        return said


class Runner(Agent):
    """Goes where the radio says."""

    name = "runner"

    def act(self, obs, state=None):
        return [{"verb": "move_to_point", "x": x, "y": y} for x, y in (p["payload"]["go"] for p in obs.get("radio") or ())]


def test_a_robot_that_is_told_where_to_go_by_radio_gets_there_and_the_run_keeps_what_was_sent(tmp_path):
    case = Case.model_validate({**team("fake", "point", scout="hall", runner="living"),
                                "radio": {"range_m": 20.0, "through_walls": True, "latency_ms": 50.0, "kbps": 250.0}})
    agents = {"scout": Scout(WorldMap.load("house").spot("dining")[:2]), "runner": Runner()}
    record = run_roster(KinematicPlant(max_speed=1.5), case, seed=0, agents=agents, out_dir=tmp_path)
    assert record["outcome"] == "runner" and (record["radio"]["sent"], record["radio"]["delivered"]) == (1, 1)
    rows = (tmp_path / "world" / "radio.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["event"] for row in rows] == ["queued", "delivered"]
