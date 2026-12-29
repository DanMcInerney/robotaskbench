"""The agents that play a task from RTB's own knowledge of it (rtb/core/agents.py, rtb/author/skills.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from rtb.author.skills import AuthorReference, skills
from rtb.core.agents import AutoAgent
from rtb.core.case import load_case
from rtb.core.world import WorldMap


def test_an_authors_reference_does_its_steps_in_turn() -> None:
    class TinyRef(AuthorReference):
        def plan(self, case, world):
            yield skills.wait(1.0)
            yield skills.cmd({"verb": "hold"})

    ref = TinyRef()
    ref.reset(load_case("house@hall/0: go:kitchen"), WorldMap.load("house"), {"t": 0.0})
    assert [ref.act({"t": t}) for t in (0.0, 0.5, 1.0, 1.1)] == [[], [], [{"verb": "hold"}], []]


def test_with_no_reference_auto_does_what_the_goal_plainly_asks() -> None:
    world = WorldMap.load("house")
    base = load_case("house@hall/0: go:kitchen").model_copy(update={"reference": None, "tasks": []})
    truth = SimpleNamespace(pos={"cup": np.array([0.1, 0.0, 0.2])})
    obs = {"t": 0.0, "pose": [0.0, 0.0, 0.0, 0.0]}

    def does(goal) -> list:
        agent = AutoAgent()
        agent.reset(base.model_copy(update={"success": goal}), world, obs)
        return [agent.act(obs, truth) for _ in range(3)]

    x, y = map(float, world.spot("kitchen")[:2])
    go = [[{"verb": "move_to_point", "x": x, "y": y}], [], []]
    assert does({"inside": {"entity": "robot", "region": "kitchen"}}) == go
    assert does({"all": [{"not": {"inside": {"entity": "robot", "region": "study"}}},
                         {"held_for": {"check": {"inside": {"entity": "robot", "region": "kitchen"}}, "s": 1}}]}) == go
    bend = [{"verb": "set_joints", "joints": {"elbow": 0.4}}]
    assert does({"joint_state": {"entity": "robot", "joint": "elbow", "target": 0.4}}) == [bend, [], []]
    assert does({"held": {"by": "robot", "entity": "cup"}})[1][-1] == {"verb": "grip", "close": True}
