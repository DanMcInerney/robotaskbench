"""Tests for `rtb/mujoco/model_cache.py`: bit-exact model reuse, mutation isolation, disk persistence, and speedup."""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

from rtb.core.case import load_case
from rtb.core.pairs import case_for
from rtb.core.world import WorldMap
from rtb.mujoco import model_cache
from rtb.mujoco.plant import MujocoPlant


def test_place_recompiles_after_fetching_or_replacing_a_texture(tmp_path, monkeypatch):
    from PIL import Image

    from rtb.author.copilot import compile_intent

    cache = tmp_path / "cache"
    monkeypatch.setenv("RTB_CACHE", str(cache))
    built = compile_intent("Use a B601 DM to set the placemat with silverware", tmp_path, render_preview=False)
    case = load_case(built["case_yaml"])
    world = WorldMap.load(case.world)

    def texture_bytes():
        model, _, _ = model_cache.compiled(case, world, 0, direct_dev=True)
        return model.tex_data.tobytes()

    plain = texture_bytes()
    directory = cache / "assets/polyhaven/textures/oak_veneer_01"
    directory.mkdir(parents=True)
    image = directory / "oak_veneer_01_diff_1k.png"
    Image.new("RGB", (16, 16), "tan").save(image)
    wood = texture_bytes()
    assert len(wood) > len(plain)
    model_cache.clear(disk=False)
    Image.new("RGB", (16, 16), "brown").save(image)
    assert texture_bytes() != wood
    image.unlink()
    assert texture_bytes() == plain


def test_model_cache_reuses_memory_and_disk_with_isolated_copies_and_identical_state(tmp_path, monkeypatch):
    """Compiling the same `(case, world, seed)` hits memory cache (`mj_copyModel`) and disk cache (`.mjb`),
    isolates per-episode `MjModel` mutations (such as `dof_frictionloss`), and produces bit-identical `MjData`."""
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    model_cache.clear(disk=True)

    case = case_for(load_case("cases/h1-go.yaml"), "turtlebot3")
    world = WorldMap.load(case.world).for_seed(0)

    # 1. Cold miss -> compiles and writes disk .mjb
    t0 = time.perf_counter()
    m1, _, _ = model_cache.compiled(case, world, 0)
    cold_s = time.perf_counter() - t0
    assert model_cache.stats() == {"memory_hits": 0, "disk_hits": 0, "misses": 1}
    assert list((tmp_path / "cache" / "models").glob("*.mjb"))

    # Mutate m1 to prove cached copy is completely isolated
    orig_fric = float(m1.dof_frictionloss[0])
    m1.dof_frictionloss[0] = orig_fric + 42.0

    # 2. Warm in-memory hit -> fast isolated copy
    t1 = time.perf_counter()
    m2, _, _ = model_cache.compiled(case, world, 0)
    mem_s = time.perf_counter() - t1
    assert model_cache.stats() == {"memory_hits": 1, "disk_hits": 0, "misses": 1}
    assert float(m2.dof_frictionloss[0]) == orig_fric

    # 3. Cold process simulation (clear memory only) -> hits disk .mjb
    model_cache.clear(disk=False)
    m3, _, _ = model_cache.compiled(case, world, 0)
    assert model_cache.stats() == {"memory_hits": 0, "disk_hits": 1, "misses": 0}
    assert float(m3.dof_frictionloss[0]) == orig_fric

    # Verify bit-identical MujocoPlant build & forward kinematics across cold vs warm
    d2, d3 = mujoco.MjData(m2), mujoco.MjData(m3)
    mujoco.mj_forward(m2, d2)
    mujoco.mj_forward(m3, d3)
    assert np.array_equal(d2.qpos, d3.qpos)
    assert np.array_equal(d2.xpos, d3.xpos)
    assert mem_s < cold_s, (mem_s, cold_s)


def test_model_cache_works_with_read_only_cache_dir_and_distinguishes_cases(tmp_path, monkeypatch):
    """Read-only cache directories (world containers with `/cache:ro`) fall back gracefully to in-memory cache, and
    different robots or station spawns get distinct cache keys."""
    ro = tmp_path / "ro_cache"
    ro.mkdir()
    ro.chmod(0o555)
    monkeypatch.setenv("RTB_CACHE", str(ro))
    model_cache.clear(disk=False)
    try:
        go_tb3 = case_for(load_case("cases/h1-go.yaml"), "turtlebot3")
        go_cf = case_for(load_case("cases/h1-go.yaml"), "crazyflie")
        plant = MujocoPlant(render=False)
        plant.build(go_tb3, 0)
        plant.build(go_cf, 0)
        plant.build(go_tb3, 0)
        s = model_cache.stats()
        assert s["misses"] == 2 and s["memory_hits"] == 1, s
        plant.close()
    finally:
        ro.chmod(0o755)
