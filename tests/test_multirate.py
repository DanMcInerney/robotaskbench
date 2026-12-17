"""Tests for Phase 3.2: heterogeneous GCD multi-rate MuJoCo stepping, deterministic `<option>`
reconciliation, multi-station compilation, and per-entity hands."""

from __future__ import annotations

import contextlib
import math

import mujoco
import numpy as np
import pytest

from rtb.core.case import Case
from rtb.mujoco import model_cache
from rtb.mujoco.multirate import compute_multirate, reconcile_options, snapshot_option
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.robots import adapter_for


def test_compute_multirate_gcd_and_dividers():
    # Crazyflie (1ms) + LeKiwi (5ms) + SO-101 (5ms)
    s1 = compute_multirate({"cf1": 0.001, "cf2": 0.001, "lk": 0.005, "so": 0.005})
    assert math.isclose(s1.dt_base_s, 0.001, abs_tol=1e-12)
    assert s1.dividers == {"cf1": 1, "cf2": 1, "lk": 5, "so": 5}
    assert s1.is_multirate is True

    # TurtleBot3 (2ms) + LeKiwi (5ms) -> 1ms GCD
    s2 = compute_multirate({"tb": 0.002, "lk": 0.005})
    assert math.isclose(s2.dt_base_s, 0.001, abs_tol=1e-12)
    assert s2.dividers == {"tb": 2, "lk": 5}
    assert s2.is_multirate is True

    # Pupper (0.5ms) + Crazyflie (1ms) + LeKiwi (5ms) -> 0.5ms GCD
    s3 = compute_multirate({"pup": 0.0005, "cf": 0.001, "lk": 0.005})
    assert math.isclose(s3.dt_base_s, 0.0005, abs_tol=1e-12)
    assert s3.dividers == {"pup": 1, "cf": 2, "lk": 10}
    assert s3.is_multirate is True

    # Homogeneous same-rate -> single-rate fast path
    s4 = compute_multirate({"a": 0.005, "b": 0.005})
    assert math.isclose(s4.dt_base_s, 0.005, abs_tol=1e-12)
    assert s4.dividers == {"a": 1, "b": 1}
    assert s4.is_multirate is False


def test_reconcile_options_takes_strictest_across_kits():
    snaps = []
    for name in ("crazyflie", "lekiwi"):
        probe = mujoco.MjSpec()
        adapter_for(name).build(probe, f"{name}/", (0, 0, 0), 0.0)
        snaps.append(snapshot_option(probe))

    merged = mujoco.MjSpec()
    reconcile_options(merged, snaps, 0.001)
    assert math.isclose(merged.option.timestep, 0.001, abs_tol=1e-12)
    assert int(merged.option.integrator) == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    assert int(merged.option.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    assert merged.option.iterations == 100
    assert merged.option.noslip_iterations == 3
    assert merged.option.impratio == pytest.approx(10.0)


def test_live_mujoco_heterogeneous_4robot_multirate_and_cache():
    """Live MuJoCo proof: 2 Crazyflies + 1 LeKiwi + 1 bolted SO-101 in ONE MjSpec in `house`,
    stepping at GCD 1ms (dividers 1/1/5/5) with real firmware + in-process servos, zero NaNs,
    per-entity hands, and model_cache reuse."""
    case = Case.model_validate({
        "id": "p3-hetero-4bot-mj",
        "engine": "mujoco",
        "world": "house",
        "say": "2 Crazyflies + LeKiwi + SO-101 in one MuJoCo world.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 20.0,
        "topology": "per_team",
        "roster": [
            {
                "id": "scout_1",
                "robot": "crazyflie",
                "team": "blue",
                "spawn": "hall",
                "options": {"camera": False},
                "success": {"inside": {"entity": "scout_1", "region": "kitchen"}},
            },
            {
                "id": "scout_2",
                "robot": "crazyflie",
                "team": "blue",
                "spawn": "living",
                "options": {"camera": False},
                "success": {"inside": {"entity": "scout_2", "region": "study"}},
            },
            {
                "id": "carrier",
                "robot": "lekiwi",
                "team": "blue",
                "spawn": "dining",
                "options": {"camera": False},
                "success": {"inside": {"entity": "carrier", "region": "kitchen"}},
            },
            {
                "id": "sorter",
                "robot": "so101",
                "team": "blue",
                "spawn": "dining_arm",
                "options": {"camera": False},
                "success": {"inside": {"entity": "sorter", "region": "dining"}},
            },
        ],
    })

    plant = MujocoPlant(render=False, direct_dev=True)
    try:
        obs0 = plant.reset(case, seed=0)
        assert "t" in obs0

        # Verify exact GCD schedule & dividers
        assert plant.schedule is not None
        assert plant.schedule.is_multirate is True
        assert math.isclose(plant.schedule.dt_base_s, 0.001, abs_tol=1e-12)
        assert plant.schedule.dividers == {
            "scout_1": 1,
            "scout_2": 1,
            "carrier": 5,
            "sorter": 5,
        }
        assert plant.adapters["scout_1"].control_dt == pytest.approx(0.001)
        assert plant.adapters["carrier"].control_dt == pytest.approx(0.005)
        assert plant.adapters["sorter"].control_dt == pytest.approx(0.005)

        # Station dining_arm compiled alongside floor robots!
        assert len(plant.station_bodies) >= 1

        # Step 0.5 s (500 base physics steps = 500 Crazyflie ticks, 100 LeKiwi/SO-101 ticks)
        for _ in range(10):
            plant.step(0.05)

        assert plant._step_idx >= 499
        assert not np.isnan(plant.data.qpos).any()
        assert not np.isnan(plant.data.qvel).any()

        state = plant.truth()
        for ent in ("scout_1", "scout_2", "carrier", "sorter"):
            assert ent in state.pos
            assert ent in state.extra["robots"]
        # Per-entity arm hands reported cleanly!
        assert "carrier/hand" in state.pos
        assert "sorter/hand" in state.pos
        assert "hand" not in state.pos
    finally:
        plant.close()

    # Verify model_cache HIT preserves exact MultiRateSchedule & dividers on rebuild
    hits_before = model_cache.stats()["memory_hits"]
    plant2 = MujocoPlant(render=False, direct_dev=True)
    try:
        plant2.build(case, seed=0)
        assert model_cache.stats()["memory_hits"] == hits_before + 1
        assert plant2.schedule is not None
        assert plant2.schedule.dividers == {
            "scout_1": 1,
            "scout_2": 1,
            "carrier": 5,
            "sorter": 5,
        }
    finally:
        plant2.close()
