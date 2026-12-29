"""A case's `realism`: each part off unless it asks. Under `falls_fail` a robot's fall ends its run and fails it. The falls
here are a fake plant's, but for the last test's bodies."""

import time
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.live import Ask, living
from rtb.core.case import Case, load_case
from rtb.core.checks import State
from rtb.core.pairs import case_for
from rtb.core.referee import counted
from rtb.core.references.route import RouteReference
from rtb.core.runner import run_episode
from rtb.core.safety import DROP_M
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant

FIX = Path(__file__).parent / "fixtures"
F01 = FIX / "f01.yaml"  # the point's Go to the kitchen: on seed 0 the route holds at 17.85 s


def asking(case: Case, **changes) -> Case:
    return Case.model_validate({**case.model_dump(), "realism": {"falls_fail": True}, **changes})


def falls_fail() -> Case:
    return asking(load_case(F01), engine="mujoco")  # where a fall can happen; `Falls` stands in for its bodies


class Falls(KinematicPlant):
    """The point, falling at `at` as a MuJoCo body's truth says one did: "tipped" over, or lower by `drop_m` than it was set
    down, on the ground ("dropped") or as a flyer, whose truth has no level ("flew")."""

    def __init__(self, how: str, at: float, drop_m: float = 0.0):
        super().__init__()
        self.how, self.at, self.drop_m = how, at, drop_m

    def truth(self) -> State:
        s = super().truth()
        fell = s.t >= self.at - 1e-9
        facts = {"fallen": fell and self.how == "tipped"}
        facts |= {"motors_stopped": False} if self.how == "flew" else {"dropped_m": self.drop_m if fell else 0.0}
        pos = {**s.pos, "robot": s.pos["robot"] - np.array([0.0, 0.0, self.drop_m if fell else 0.0])}
        return State(t=s.t, pos=pos, radius=s.radius, extra={"robots": {"robot": facts}})


class ClosesOnArrival(RouteReference):
    closes = True

    def act(self, obs, truth=None):
        out = super().act(obs, truth)
        self.done = self.done or self.finished
        return out


def test_realism_is_a_cases_option_that_a_result_names_only_where_it_was_asked_for():
    case = load_case(FIX / "w01.yaml")
    assert not case.realism.asked and "realism" not in case.model_dump()
    asked = asking(case)
    assert asked.model_dump()["realism"] == {"falls_fail": True} and Case.model_validate(asked.model_dump()) == asked
    assert case_for(asked, "lekiwi").realism.falls_fail  # and with another robot put in
    with pytest.raises(ValueError):
        asking(case, realism={"stairs": True})
    with pytest.raises(ValueError, match="runs on mujoco"):
        asking(load_case(F01))  # the fake engine's point never falls


def test_under_falls_fail_a_tip_ends_the_run_disqualified_and_without_it_the_run_goes_on():
    case = load_case(F01)
    upright = run_episode(KinematicPlant(), case, 0, RouteReference())
    fell = run_episode(Falls("tipped", 8.0), falls_fail(), 0, RouteReference())
    assert (fell["success"], fell["success_basis"], fell["sim_time_s"]) == (False, "fall", 8.0)
    assert fell["realism"] == {"falls_fail": True}
    assert fell["safety"]["disqualified_by"] == {"t": 8.0, "event": "fall", "with": None, "kind": "tipped"}
    assert fell["score"]["parts_done"] == 0 and counted(fell) == (False, 0.0)
    went_on = run_episode(Falls("tipped", 8.0), case, 0, RouteReference())
    assert "realism" not in went_on and went_on["safety"]["disqualified_by"] is None
    assert went_on["safety"]["falls"] == [8.0] and went_on["safety"]["factor"] < upright["safety"]["factor"] == 1.0
    assert went_on["score"]["value"] == round(upright["score"]["value"] * went_on["safety"]["factor"], 4)
    for key in ("success", "success_basis", "time_to_success_s", "sim_time_s"):
        assert went_on[key] == upright[key], key


def test_a_fall_in_the_window_after_the_agents_close_fails_its_claim():
    held = run_episode(Falls("tipped", 20.0), load_case(F01), 0, ClosesOnArrival())
    assert (held["success"], held["success_basis"]) == (True, "claim") and held["claim"]["t"] < 20.0 < held["sim_time_s"]
    fell = run_episode(Falls("tipped", 20.0), falls_fail(), 0, ClosesOnArrival())
    assert (fell["success"], fell["success_basis"], fell["sim_time_s"]) == (False, "fall", 20.0), fell["claim"]
    assert fell["claim"]["t"] == held["claim"]["t"] and not fell["claim"]["verified"]
    assert fell["safety"]["disqualified_by"]["t"] == 20.0


@pytest.mark.clock
def test_a_close_after_the_robots_fall_is_late_and_ends_the_wait_for_it(tmp_path):
    with living(Falls("tipped", 0.5), falls_fail(), linger_s=60.0) as (at, result):
        with Ask(at["robot"]) as ask:
            while not ask("status")["over"]:
                time.sleep(0.02)
            assert "by the robot's fall" in ask("close")["reason"]
    assert result["client_closed_t"] is None and result["client_closed_late_t"] >= 0.5
    assert result["success_basis"] == "fall" and "stopped_by" not in result


@pytest.mark.parametrize("how, drop_m, falls", [
    ("dropped", DROP_M + 0.05, True), ("dropped", DROP_M - 0.05, False),  # a step down, and an uneven floor
    ("flew", 0.5, False)])
def test_a_body_on_the_ground_that_drops_a_level_has_fallen(how, drop_m, falls):
    result = run_episode(Falls(how, 8.0, drop_m), falls_fail(), 0, RouteReference())
    assert result["success"] is not falls and result["safety"]["falls"] == []
    assert result["safety"]["disqualified_by"] == (
        {"t": 8.0, "event": "fall", "with": None, "kind": "dropped"} if falls else None)


@pytest.mark.parametrize("robot", ["lekiwi", "unitree_g1", "holybro_x500"])
def test_a_body_has_dropped_when_it_and_its_lowest_point_are_lower_than_it_was_set_down(robot):
    """A G1 that folds its legs with its soles on the floor has dropped nothing. A flyer's way down is its own."""
    with closing(MujocoPlant()) as plant:
        plant.build(case_for(FIX / "w01.yaml", robot), 0)
        model, data, view = plant.model, plant.data, plant.adapters["robot"].view

        def dropped(lower_m: float = 0.0):
            data.qpos[view.qadr + 2] -= lower_m
            mujoco.mj_forward(model, data)
            return plant.truth().robot("robot", "dropped_m")

        if robot == "holybro_x500":
            assert dropped() is None
            return
        assert dropped() == pytest.approx(0.0, abs=1e-6) and dropped(0.2) == pytest.approx(0.2, abs=1e-6)
        if robot == "unitree_g1":
            stood = view.pos()[2] + 0.2
            names = [model.joint(k).name for k in range(model.njnt)]
            for side in ("left", "right"):
                for joint, bend in (("hip_pitch", -0.9), ("knee", 1.8), ("ankle_pitch", -0.85)):
                    data.joint(next(n for n in names if n.endswith(f"{side}_{joint}_joint"))).qpos[0] = bend
            mujoco.mj_forward(model, data)
            soles = plant.set_down["robot"].low - plant.set_down["robot"].lowest(data)
            assert dropped(-soles) == pytest.approx(0.0, abs=1e-6) and stood - view.pos()[2] > 0.2
            assert dropped(0.2) == pytest.approx(0.2, abs=1e-6)  # and folded so, off a step
