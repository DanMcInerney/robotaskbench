"""One compiled model serves every trial that it fits, and no other (rtb/mujoco/model_cache.py)."""

import shutil
from contextlib import closing

import mujoco
import numpy as np
from casefiles import desk_task
from compiles import Compiles
from PIL import Image

from rtb.core.case import ObjectSpec, load_case
from rtb.core.pairs import case_for
from rtb.core.world import WorldMap
from rtb.mujoco import model_cache
from rtb.mujoco.picture import world_picture
from rtb.mujoco.plant import MujocoPlant


def compiled(case, seed: int = 0):
    return model_cache.compiled(case, WorldMap.load(case.world).for_seed(seed), seed)


def test_a_worlds_picture_is_made_again_after_a_texture_is_fetched_replaced_or_gone(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("rtb.places.compiler.fetch_missing", lambda names: None)
    world = WorldMap.load(load_case(desk_task(tmp_path / "desk")).world)

    def textures() -> bytes:
        return mujoco.MjModel.from_binary_path(str(world_picture(world, 0))).tex_data.tobytes()

    plain = textures()
    image = tmp_path / "cache/assets/polyhaven/textures/kitchen_wood/kitchen_wood_diff_1k.png"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), "tan").save(image)
    wood = textures()
    assert len(wood) > len(plain)
    Image.new("RGB", (16, 16), "brown").save(image)
    assert textures() != wood
    image.unlink()
    assert textures() == plain


def test_a_model_comes_from_memory_or_the_disk_as_it_was_compiled_whatever_a_trial_did_to_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    compiles, case = Compiles(monkeypatch), case_for(load_case("cases/h1-go.yaml"), "turtlebot3")
    first = compiled(case)[0]
    as_compiled = first.dof_frictionloss.copy()
    first.dof_frictionloss[:] += 42.0
    kept, = (tmp_path / "cache" / "models").iterdir()
    aside = kept.rename(tmp_path / "aside")
    from_memory = compiled(case)[0]
    aside.rename(kept)
    compiles.new_process()
    from_disk = compiled(case)[0]
    assert compiles.count == 1
    placed = []
    for model in (from_memory, from_disk):
        assert np.array_equal(model.dof_frictionloss, as_compiled)
        placed.append(mujoco.MjData(model))
        mujoco.mj_forward(model, placed[-1])
    assert np.array_equal(placed[0].qpos, placed[1].qpos) and np.array_equal(placed[0].xpos, placed[1].xpos)


def test_a_cache_that_cant_be_written_keeps_its_models_in_memory_each_robots_its_own(tmp_path, monkeypatch):
    tmp_path.chmod(0o555)
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    compiles = Compiles(monkeypatch)
    try:
        with closing(MujocoPlant(render=False)) as plant:
            for robot in ("turtlebot3", "holybro_x500", "turtlebot3"):
                plant.build(case_for(load_case("cases/h1-go.yaml"), robot), 0)
        assert compiles.count == 2
    finally:
        tmp_path.chmod(0o755)


def test_a_process_that_cant_tell_its_code_shares_no_model_on_disk(tmp_path, monkeypatch):
    """A trial's world has no git to say which code it runs."""
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.setattr(model_cache, "current_tree", lambda: None)
    model_cache._code.cache_clear()
    compiles, case = Compiles(monkeypatch), load_case("house@hall/0: go:kitchen")
    try:
        for _ in range(2):
            compiled(case)
        assert not (tmp_path / "models").exists() and compiles.count == 1
    finally:
        model_cache._code.cache_clear()
        compiles.new_process()


def test_seeds_that_differ_only_in_where_things_start_share_one_model_without_textures(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    compiles, starts = Compiles(monkeypatch), set()
    case = load_case("suites/standard/cases/task-05-workshop-ft-kitting.yaml")
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        for seed in range(4):
            plant.build(case, seed)
            starts.add(tuple(plant.data.xpos[next(iter(plant.object_bodies.values()))].round(4)))
        assert plant.model.nmesh > 0 and plant.model.ntexdata == 0  # what a lidar's rays meet, and nothing of the pictures
    assert compiles.count == 1 and len(starts) == 4


def test_a_seeds_friction_is_the_same_whichever_seed_was_compiled_first(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    case, pairs, compiles = case_for("cases/h2-find-place.yaml", "b601"), {}, Compiles(monkeypatch)
    for seed in (0, 1, 102):
        compiles.new_process()
        shutil.rmtree(tmp_path / "models", ignore_errors=True)
        model, movers, _ = compiled(case, seed)
        key = model_cache.model_key(case, WorldMap.load(case.world).for_seed(seed), seed, movers)
        pairs.setdefault(key, []).append((model.pair_geom1.tolist(), model.pair_geom2.tolist()))
    assert compiles.count == 3
    for of_one_key in pairs.values():
        assert len(of_one_key) > 1 and all(same == of_one_key[0] for same in of_one_key)


def test_a_things_friction_is_its_own_cases_whichever_case_was_compiled_first(tmp_path, monkeypatch):
    """Two cases that differ only in where their thing starts: on the table it is paired with the furniture there."""
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    go, compiles, pairs = load_case("cases/h1-go.yaml"), Compiles(monkeypatch), []
    for spots in (["hall", "dining_arm"], ["dining_arm"]):
        compiles.new_process()
        shutil.rmtree(tmp_path / "models", ignore_errors=True)
        for spot in spots:
            thing = ObjectSpec(name="tin", at=spot, shape="cylinder", size=(0.07, 0.1))
            model = compiled(case_for(go.model_copy(update={"objects": [thing]}), "turtlebot3"))[0]
        pairs.append((model.npair, model.pair_geom1.tolist(), model.pair_geom2.tolist()))
    assert pairs[0] == pairs[1]
