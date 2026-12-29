"""ALOHA's kit in this process (rtb/robots/aloha/kit.py), with RTB's stand-in for its PC sending what Interbotix's
driver does. test_aloha_stack.py runs Interbotix's own."""

import math

import numpy as np
import pytest

from rtb.core.agents import Agent
from rtb.core.case import load_case
from rtb.core.runner import run_episode
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.aloha import arms

CASE = "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml"
UP = 0.25  # m over the counter


class Hands(Agent):
    """A script of verbs: `script(self)` yields what to send each tick and reads `obs`, `kit` and `plant`."""

    name, privileged, speaks = "hands", True, "verbs"

    def __init__(self, plant, script):
        super().__init__()
        self.plant, self.script, self.seen = plant, script, []

    def reset(self, case, world, obs):
        self.kit, self.obs = self.plant.adapters["robot"], obs
        self.steps = self.script(self)

    def act(self, obs, truth=None):
        self.obs = obs
        return next(self.steps, [])

    def wait(self, seconds):
        end = self.obs["t"] + seconds
        while self.obs["t"] < end:
            yield []

    def to(self, **points):
        """Each arm's hand to its point, and until both are there."""
        yield [{"verb": "move_hand_to", "arm": arm, **dict(zip("xyz", map(float, p)))} for arm, p in points.items()]
        yield []
        while not self.obs["arrived"]:
            yield []

    def grip(self, arm, close):
        yield [{"verb": "grip", "arm": arm, "close": close}]
        yield from self.wait(0.8)

    def note(self):
        self.seen.append(({side: self.kit.hand(side) for side in arms.SIDES},
                          [self.kit.followers.present(side)[-1] for side in arms.SIDES], self.obs["arrived"]))


def run(plant, script, limit_s: float) -> tuple[Hands, dict]:
    case = load_case(CASE)
    agent = Hands(plant, script)
    result = run_episode(plant, case.model_copy(update={
        "limit_s": limit_s, "robot": case.robot.model_copy(update={"options": {"camera": False}})}), 0, agent)
    return agent, result


def over(agent) -> dict[str, np.ndarray]:
    """A point over the counter for each hand."""
    base = agent.kit.view.pos()
    return {"left": base + [-0.12, -0.12, UP], "right": base + [0.12, -0.12, UP]}


def reach(agent):
    points = over(agent)
    yield from agent.grip("left", False)
    yield from agent.to(**points)
    agent.note()
    yield from agent.grip("left", True)
    agent.note()
    far = points["left"] + [0.0, 3.0, 0.0]
    yield [{"verb": "move_hand_to", "arm": "left", **dict(zip("xyz", map(float, far)))}]
    yield from agent.wait(0.5)
    agent.note()


def check_reach(agent: Hands) -> None:
    assert len(agent.seen) == 3, "a hand never arrived"
    (there, opened, _), (_, shut, _), (after, _, arrived) = agent.seen
    for side, point in over(agent).items():
        assert math.dist(there[side], point) < 0.012 and math.dist(after[side], point) < 0.012, (side, there, after)
    assert opened[0] == pytest.approx(arms.GRIP_OPEN, abs=0.06) and shut[0] == pytest.approx(arms.GRIP_SHUT, abs=0.06)
    assert opened[1] == pytest.approx(arms.GRIP_SHUT, abs=0.06), "the right hand was asked nothing"
    assert not arrived, "a point out of reach is never arrived at"


@pytest.fixture
def plant():
    made = MujocoPlant(render=False, direct_dev=True)
    yield made
    made.close()


def test_the_pilot_carries_both_hands_at_once_through_alohas_action_and_refuses_what_an_arm_cannot_reach(plant):
    agent, _ = run(plant, reach, 9.0)
    check_reach(agent)
    assert not any(servo.value("HARDWARE_ERROR_STATUS") for servo in agent.kit.followers.servos.values())


def test_a_hand_picks_a_block_up_by_its_grip_and_one_arm_alone_counts_as_moving(plant):
    def pick(agent):
        block = plant.truth().pos["scrap_block"]
        yield from agent.grip("right", False)
        yield from agent.to(right=block + [0.0, 0.0, 0.14])
        yield from agent.to(right=block + [0.0, 0.0, 0.006])
        yield from agent.grip("right", True)
        yield from agent.to(right=block + [0.0, 0.0, 0.18])
        yield from agent.wait(1.0)
        agent.seen.append(plant.truth().pos["scrap_block"] - block)

    agent, result = run(plant, pick, 12.0)
    assert agent.seen and agent.seen[0][2] > 0.15, agent.seen
    assert 0.0 < result["first_motion_t"] < 3.0


def test_a_folded_arm_without_torque_lies_still_where_alohas_owner_left_it():
    """The pose a run starts from: settled, so that nothing falls as the buses are powered."""
    joints, finger = arms.limp()
    assert np.allclose(joints, arms.SLEEP, atol=0.05) and finger == pytest.approx(arms.FINGER_SHUT, abs=0.002)
