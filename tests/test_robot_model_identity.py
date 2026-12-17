"""Changing an external robot's model must invalidate compiled physics on disk and in memory."""

from pathlib import Path
import shutil

import pytest

from rtb.core.case import load_case
from rtb.mujoco import model_cache
from rtb.mujoco.plant import MujocoPlant


def test_changed_robot_mass_is_used_on_both_cache_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    suite = Path("suites/standard")
    package = shutil.copytree(suite / "robots/delivery_rover", tmp_path / "custom")
    case = load_case(suite / "cases/task-14-lot-ackermann-parking.yaml").with_robot(str(package))

    def chassis_mass():
        plant = MujocoPlant(render=False, headless_physics=True, direct_dev=True)
        try:
            plant.reset(case, 0)
            return float(plant.model.body_mass[plant.body("robot").view.root])
        finally:
            plant.close()

    model_cache.clear()
    original = chassis_mass()
    model = package / "model.xml"
    model.write_text(model.read_text().replace('mass="14.0"', 'mass="42.0"'))
    assert chassis_mass() == pytest.approx(original + 28)
    assert chassis_mass() == pytest.approx(original + 28)
    assert model_cache.stats()["memory_hits"] == 1
    model_cache.clear()
    assert chassis_mass() == pytest.approx(original + 28)
    assert model_cache.stats()["disk_hits"] == 1
    model.write_text(model.read_text().replace('mass="42.0"', 'mass="24.0"'))
    model_cache.clear()
    assert chassis_mass() == pytest.approx(original + 10)
    assert model_cache.stats()["misses"] == 1
