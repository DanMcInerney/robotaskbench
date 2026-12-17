"""Tests for orthogonal `perturbations:` (deterministic per-seed sampling + isolated MuJoCo `MjModel` mutation)
and secondary controller `metrics:` (`MetricsTracker` in `Referee`)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rtb.bench import bench as B
from rtb.core.agents import Reference
from rtb.core.case import load_case
from rtb.core.metrics import METRIC_NAMES, MetricsTracker, validate_metric_names
from rtb.core.perturbations import Perturbations
from rtb.core.runner import run_episode
from rtb.fake.plant import KinematicPlant

REPO = Path(__file__).resolve().parents[1]


def test_perturbations_deterministic_sampling_and_validation():
    p = Perturbations(
        mass_scale=(0.8, 1.2),
        friction_scale=(0.5, 1.5),
        wind_mps=(1.0, 3.0),
        light_scale=(0.7, 1.3),
        latency_ms=(10.0, 40.0),
        sensor_dropout=0.1,
    )
    assert p.active is True
    r0_a = p.sample(0)
    r0_b = p.sample(0)
    r1 = p.sample(1)
    assert r0_a == r0_b
    assert r0_a != r1
    assert 0.8 <= r0_a.mass_scale <= 1.2
    assert 0.5 <= r0_a.friction_scale <= 1.5
    wind_mag = math.hypot(r0_a.wind_mps[0], r0_a.wind_mps[1])
    assert 1.0 - 1e-6 <= wind_mag <= 3.0 + 1e-6
    assert r0_a.wind_mps[2] == 0.0

    # Neutral defaults are inactive
    assert Perturbations().active is False

    # Invalid ranges refused
    with pytest.raises(ValueError, match="min > max"):
        Perturbations(mass_scale=(1.5, 0.5))


def test_secondary_metrics_computed_cleanly_on_fake_episode(tmp_path):
    case = load_case(REPO / "tests" / "fixtures" / "f01.yaml")
    # Default case has no `perturbations` or `metrics` keys in model_dump
    assert "perturbations" not in case.model_dump()
    assert "metrics" not in case.model_dump()

    # Episode with explicit metrics subset + active perturbations
    p_case = case.model_copy(update={
        "metrics": ["path_length_m", "mean_speed_mps", "jerk_rms", "energy_proxy", "stl_final"],
        "perturbations": Perturbations(mass_scale=1.15, wind_mps=(0.5, -0.25, 0.0)),
    })
    plant = KinematicPlant()
    try:
        res = run_episode(plant, p_case, 0, Reference(), out_dir=tmp_path)
    finally:
        plant.close()

    assert res["success"] is True
    assert set(res["metrics"]) == {"path_length_m", "mean_speed_mps", "jerk_rms", "energy_proxy", "stl_final"}
    assert res["metrics"]["path_length_m"] > 1.0
    assert res["metrics"]["mean_speed_mps"] > 0.0
    assert res["metrics"]["energy_proxy"] > 0.0
    assert res["metrics"]["stl_final"] >= 0.0
    assert res["perturbations"]["mass_scale"] == pytest.approx(1.15, abs=1e-4)
    assert res["perturbations"]["wind_mps"] == [0.5, -0.25, 0.0]

    # Validate "all" shorthand & unknown metric refusal
    assert tuple(validate_metric_names(["all"])) == METRIC_NAMES
    with pytest.raises(ValueError, match="unknown metric"):
        validate_metric_names(["nonexistent_metric"])

    # Bench accepts perturbations + metrics cleanly
    b = B.of({
        "name": "perturbed-eval",
        "robots": ["turtlebot3"],
        "perturbations": {"mass_scale": [0.9, 1.1], "friction_scale": [0.8, 1.2]},
        "metrics": ["path_length_m", "jerk_rms"],
        "trials": [{"case": "h1-go", "seeds": [0]}],
    })
    assert b.perturbations is not None and b.perturbations.active
    assert b.metrics == ["path_length_m", "jerk_rms"]


@pytest.mark.mujoco
def test_mujoco_perturbations_apply_without_polluting_model_cache():
    """Applying mass/friction/wind perturbations mutates only the episode's isolated `MjModel` copy, leaving cached
    unperturbed builds bit-identical."""
    from rtb.mujoco.plant import MujocoPlant

    base_case = load_case(REPO / "cases" / "h1-go.yaml").with_robot("crazyflie")
    pert_case = base_case.model_copy(update={
        "perturbations": Perturbations(mass_scale=1.5, friction_scale=0.5, wind_mps=(2.0, -1.0, 0.0)),
    })

    p1 = MujocoPlant()
    p2 = MujocoPlant()
    p3 = MujocoPlant()
    try:
        p1.build(base_case, 0)
        base_mass = p1.model.body_mass[1:].copy()
        base_fric = p1.model.geom_friction[:, 0].copy()
        base_wind = p1.model.opt.wind[:3].copy()

        p2.build(pert_case, 0)
        # World bodies scale by the full 1.5x, while micro-quadrotor Crazyflie stays capped at 1.18x for flight stability
        cf_mask = np.array([(p2.model.body(b).name or "").startswith("robot/") for b in range(1, p2.model.nbody)])
        expected_scales = np.where(cf_mask, 1.18, 1.5)
        assert np.allclose(p2.model.body_mass[1:], base_mass * expected_scales)
        assert np.allclose(p2.model.geom_friction[:, 0], base_fric * 0.5)
        assert np.allclose(p2.model.opt.wind[:3], [2.0, -1.0, 0.0])
        assert p2.realized_perturbations["mass_scale"] == pytest.approx(1.5, abs=1e-4)

        # Building unperturbed again from model_cache must match original bit-for-bit!
        p3.build(base_case, 0)
        assert np.array_equal(p3.model.body_mass[1:], base_mass)
        assert np.array_equal(p3.model.geom_friction[:, 0], base_fric)
        assert np.array_equal(p3.model.opt.wind[:3], base_wind)
    finally:
        p1.close()
        p2.close()
        p3.close()
