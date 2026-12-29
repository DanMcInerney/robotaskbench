"""A case's `perturbations`: drawn from the seed, told in the result, and done to one trial's own model."""

import math
from contextlib import closing

import numpy as np
import pytest

from rtb.core.agents import Reference
from rtb.core.case import load_case
from rtb.core.perturbations import Perturbations
from rtb.core.runner import run_episode
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant


def test_a_seed_draws_the_same_each_time_and_within_what_the_case_asks():
    asked = Perturbations(mass_scale=(0.8, 1.2), friction_scale=(0.5, 1.5), wind_mps=(1.0, 3.0))
    drawn = [asked.picked(seed) for seed in range(20)]
    assert asked.picked(0) == drawn[0] != drawn[1]
    for of in drawn:
        assert 0.8 <= of.mass_scale <= 1.2 and 0.5 <= of.friction_scale <= 1.5
        assert 1.0 - 1e-6 <= math.hypot(*of.wind_mps[:2]) <= 3.0 + 1e-6 and of.wind_mps[2] == 0.0
    with pytest.raises(ValueError, match="min > max"):
        Perturbations(mass_scale=(1.5, 0.5))


def test_a_result_says_what_was_drawn_and_how_the_robot_moved(tmp_path):
    case = load_case("tests/fixtures/f01.yaml")
    assert "perturbations" not in case.model_dump()  # unsaid where there are none
    case = case.model_copy(update={"perturbations": Perturbations(mass_scale=1.15, wind_mps=(0.5, -0.25, 0.0))})
    with closing(KinematicPlant()) as plant:
        result = run_episode(plant, case, 0, Reference(), out_dir=tmp_path)
    assert result["success"] is True
    assert result["perturbations"]["mass_scale"] == pytest.approx(1.15, abs=1e-4)
    assert result["perturbations"]["wind_mps"] == [0.5, -0.25, 0.0]
    moved = result["metrics"]
    assert moved["path_length_m"] > 1.0 and 0.0 < moved["mean_speed_mps"] <= moved["max_speed_mps"]


def test_a_perturbed_trials_model_is_its_own_and_the_next_trials_is_as_it_was():
    plain = load_case("cases/h1-go.yaml").with_robot("holybro_x500")
    changed = plain.model_copy(update={
        "perturbations": Perturbations(mass_scale=1.5, friction_scale=0.5, wind_mps=(2.0, -1.0, 0.0))})
    built = []
    for case in (plain, changed, plain):
        with closing(MujocoPlant()) as plant:
            plant.build(case, 0)
            m = plant.model
            built.append((m.body_mass[1:].copy(), m.geom_friction[:, 0].copy(), m.opt.wind.copy()))
    (mass, friction, wind), perturbed, again = built
    for found, expected in zip(perturbed, (mass * 1.5, friction * 0.5, [2.0, -1.0, 0.0])):
        assert np.allclose(found, expected)
    assert all(np.array_equal(found, expected) for found, expected in zip(again, (mass, friction, wind)))
