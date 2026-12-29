"""Robots with different steps and solver options in one world (rtb/mujoco/multirate.py)."""

from __future__ import annotations

from contextlib import closing

import mujoco
import numpy as np
import pytest
from compiles import Compiles

from rtb.core.case import Case
from rtb.mujoco.multirate import common_step, options_of, reconcile
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.robots import adapter_for


def test_robots_with_different_steps_share_the_greatest_common_divisor():
    assert common_step([0.001, 0.001, 0.005, 0.005]) == (0.001, [1, 1, 5, 5])
    assert common_step([0.002, 0.005]) == (0.001, [2, 5])
    assert common_step([0.0005, 0.001, 0.005]) == (0.0005, [1, 2, 10])
    assert common_step([1 / 240, 1 / 240]) == (1 / 240, [1, 1])  # their own, to the bit


def test_robots_with_different_solver_options_share_the_strictest():
    kits = []
    for name in ("holybro_x500", "lekiwi"):
        kits.append(mujoco.MjSpec())
        adapter_for(name).build(kits[-1], f"{name}/", (0, 0, 0), 0.0)
    merged = mujoco.MjSpec()
    reconcile(merged, [options_of(kit) for kit in kits])
    option = merged.option
    assert (option.integrator, option.cone) == (mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC)
    assert (option.iterations, option.noslip_iterations, option.impratio) == (100, 3, pytest.approx(10.0))


def test_two_drones_a_rover_and_a_bolted_arm_run_in_one_world_each_at_its_own_step(monkeypatch):
    """And again from the model that was kept."""
    def robot(name: str, kit: str, spawn: str, region: str) -> dict:
        return {"id": name, "robot": kit, "team": "blue", "spawn": spawn, "options": {"camera": False},
                "success": {"inside": {"entity": name, "region": region}}}

    case = Case.model_validate({
        "id": "four", "engine": "mujoco", "world": "house", "say": "Four robots.", "category": ["go"],
        "seeds": {"dev": [0]}, "limit_s": 20.0, "roster": [
            robot("scout_1", "holybro_x500", "hall", "kitchen"), robot("scout_2", "holybro_x500", "living", "study"),
            robot("carrier", "lekiwi", "dining", "kitchen"), robot("sorter", "so101", "dining_arm", "dining")]})
    compiles, every = Compiles(monkeypatch), {"scout_1": 2, "scout_2": 2, "carrier": 5, "sorter": 5}
    for kept in (False, True):
        with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
            before = compiles.count
            plant.reset(case, seed=0)
            assert not kept or compiles.count == before
            assert plant.model.opt.timestep == 0.001
            assert {name: robot.step_divider for name, robot in plant.adapters.items()} == every
            assert {name: round(robot.control_dt * 1000) for name, robot in plant.adapters.items()} == every
            plant.step(0.5)
            state = plant.truth()
            assert plant.data.time == pytest.approx(0.5) and np.isfinite([*plant.data.qpos, *plant.data.qvel]).all()
            assert set(every) <= set(state.pos) and set(every) == set(state.extra["robots"])
            assert {"carrier/hand", "sorter/hand"} <= set(state.pos) and "hand" not in state.pos
