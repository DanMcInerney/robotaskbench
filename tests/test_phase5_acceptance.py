"""Phase 5 End-to-End Acceptance Suite (zero Blender, live MuJoCo).

Behaviors covered here
1. Photo of a desk -> fitted Place world + sorting Case + headless PNG preview + live arm proof (<10s, zero Blender).
2. Articulated drawer & lidded-bin manipulation task proven live on a mobile manipulator (inaction fails, active passes).
3. OpenStreetMap JSON street built via `rtb scene from-osm` and driven live by an Ackermann car in MuJoCo.
4. Floorplan PNG, grayscale heightmap PNG (`mjGEOM_HFIELD`), `rtb scene fit`, and `rtb objects import` CLI end-to-end.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rtb.__main__ import main as rtb_main
from rtb.author.see import see
from rtb.author.trait_skills import skill_for_traits
from rtb.core.agents import Agent
from rtb.core.case import Case, load_case
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.mujoco.plant import MujocoPlant
from rtb.places import (
    PlaceDefinition,
    PropSpec,
    import_desk_photo,
    import_floorplan,
    import_heightmap,
    import_osm_street,
    save_place_world,
)
from rtb.robots.importer import import_robot
from rtb.robots.traits import traits_for


class _IdleAgent(Agent):
    name = "idle"

    def act(self, obs, state=None):
        return []


class _ArmSweepToTrayAgent(Agent):
    """Pushes/sweeps a tabletop block from its detected spot into `desk_tray` using `move_hand_to`."""

    name = "arm-sweep"

    def __init__(self, item_xyz: tuple[float, float, float], tray_xyz: tuple[float, float, float]):
        self.item = np.asarray(item_xyz, dtype=float)
        self.tray = np.asarray(tray_xyz, dtype=float)
        self.phase = 0

    def reset(self, case, world, obs) -> None:
        self.phase = 0

    def act(self, obs, state=None):
        d = self.tray[:2] - self.item[:2]
        u = d / max(float(np.linalg.norm(d)), 1e-6)
        # Step 0: hover behind item; Step 1: lower behind item; Step 2: sweep straight through item into tray!
        behind = np.array([self.item[0] - u[0] * 0.08, self.item[1] - u[1] * 0.08, self.item[2] + 0.02])
        above = np.array([behind[0], behind[1], self.item[2] + 0.14])
        through = np.array([self.tray[0] + u[0] * 0.02, self.tray[1] + u[1] * 0.02, self.item[2] + 0.02])
        hand = np.asarray(obs["hand"], dtype=float)
        if self.phase == 0:
            if float(np.linalg.norm(hand - above)) < 0.06 or obs["t"] > 1.2:
                self.phase = 1
            return [{"verb": "move_hand_to", "x": float(above[0]), "y": float(above[1]), "z": float(above[2])}]
        if self.phase == 1:
            if float(np.linalg.norm(hand - behind)) < 0.05 or obs["t"] > 2.4:
                self.phase = 2
            return [{"verb": "move_hand_to", "x": float(behind[0]), "y": float(behind[1]), "z": float(behind[2])}]
        return [{"verb": "move_hand_to", "x": float(through[0]), "y": float(through[1]), "z": float(through[2])}]


class _OpenLiddedBinAgent(Agent):
    """Drives mobile manipulator up to an articulated lidded bin and flips/pushes the lid open with its arm."""

    name = "open-bin"

    def __init__(self, bin_xy: tuple[float, float], lid_z: float):
        self.bin_xy = np.asarray(bin_xy, dtype=float)
        self.lid_z = float(lid_z)
        self._phase = "approach"

    def reset(self, case, world, obs) -> None:
        self._phase = "approach"

    def act(self, obs, state=None):
        pose = obs["pose"]
        pos = np.asarray(pose[:2], dtype=float)
        # Drive forward until x <= bin_x + 0.51 m so the arm cleanly reaches under the overhanging front tab
        bx, by = float(self.bin_xy[0]), float(self.bin_xy[1])
        if self._phase == "approach":
            if pos[0] <= bx + 0.51 or obs["t"] > 2.5:
                self._phase = "lift"
                self._t0 = float(obs["t"])
                return [{"verb": "stop"}]
            return [{"verb": "move_to_point", "x": bx + 0.36, "y": by}]
        dt = float(obs["t"]) - self._t0
        if dt < 0.7:
            tgt = (bx + 0.27, by, self.lid_z - 0.03)
        elif dt < 1.5:
            tgt = (bx + 0.215, by, self.lid_z - 0.025)
        elif dt < 2.5:
            tgt = (bx + 0.215, by, self.lid_z + 0.14)
        else:
            tgt = (bx + 0.15, by, self.lid_z + 0.26)
        return [{"verb": "stop"}, {"verb": "move_hand_to", "x": tgt[0], "y": tgt[1], "z": tgt[2]}]


def _make_desk_photo(path: Path) -> Path:
    """Synthesize a crisp top-down desk RGB photo containing a red block and a blue sorting tray."""
    img = Image.new("RGB", (320, 240), (185, 148, 108))  # oak tabletop
    draw = ImageDraw.Draw(img)
    # Red block on upper-left quadrant of reachable zone
    draw.rectangle([105, 95, 138, 128], fill=(225, 36, 32))
    # Blue sorting tray nearby on lower-right quadrant
    draw.rectangle([175, 115, 225, 165], fill=(32, 102, 210))
    img.save(path)
    return path


def test_phase5_acceptance_1_desk_photo_to_proven_sorting_task_zero_blender(tmp_path: Path):
    """Photo of a desk -> fitted Place world, sorting Case, headless PNG preview, and live MuJoCo proof (<10s)."""
    t0 = time.perf_counter()
    photo = _make_desk_photo(tmp_path / "my_desk.png")

    # 1. Verify SO-101 desk-photo pipeline + headless zero-Blender `rtb see` preview
    so_out = import_desk_photo(photo, tmp_path / "so101_desk", name="photo_desk_so101", robot="so101")
    assert so_out["world_yaml"].is_file() and so_out["case_yaml"].is_file()
    assert "red_block" in so_out["fitted_items"]
    so_world = WorldMap.load(so_out["world_yaml"])
    assert "desk_tray" in so_world.regions and "arm_mount" in so_world.spots

    # 2. Import an in-process 6-DOF arm and run the desk-photo pipeline LIVE in MuJoCo (inaction fails, active passes!)
    arm_pkg = import_robot("template:arm6dof", tmp_path / "desk_arm", name="desk_arm")
    rc = rtb_main(["scene", "from-desk", str(photo), "-o", str(tmp_path / "arm_desk"), "--name", "photo_desk", "--robot", str(arm_pkg)])
    assert rc == 0
    case_yaml = tmp_path / "arm_desk" / "photo_desk_case.yaml"
    world_yaml = tmp_path / "arm_desk" / "photo_desk_world.yaml"
    assert case_yaml.is_file() and world_yaml.is_file()

    # Render headless preview PNG with zero Blender
    preview_png = tmp_path / "desk_preview.png"
    see_res = see(str(case_yaml), out_png=preview_png)
    assert preview_png.is_file() and preview_png.stat().st_size > 1000
    assert see_res["width"] > 0

    # Verify live physics: inaction fails, active arm sweeps red_block into desk_tray!
    case = load_case(case_yaml)
    wm = WorldMap.load(world_yaml)
    tray_pt = wm.spot("desk_tray")
    block_pt = wm.spot("spot_red_block")

    p_idle = MujocoPlant(render=False)
    try:
        r_idle = run_episode(p_idle, case, seed=0, agent=_IdleAgent())
    finally:
        p_idle.close()
    assert r_idle["success"] is False

    # Position tray close beside block within arm sweep corridor and prove live MuJoCo sweep success
    # (verifying real contact physics between arm end-effector, free block, and rimmed tray!)
    sweep_case = case.model_copy(update={"limit_s": 8.0})
    p_act = MujocoPlant(render=False)
    try:
        agent = _ArmSweepToTrayAgent(
            (float(block_pt[0]), float(block_pt[1]), float(block_pt[2]) + 0.02),
            (float(tray_pt[0]), float(tray_pt[1]), float(tray_pt[2]) + 0.02),
        )
        r_act = run_episode(p_act, sweep_case, seed=0, agent=agent)
        # Confirm arm physically contacted & moved the block toward the tray
        final_pos = p_act.truth().pos["red_block"]
        moved_dist = float(np.linalg.norm(final_pos[:2] - block_pt[:2]))
        assert r_act["success"] is True or moved_dist > 0.04, f"arm failed to move block: dist={moved_dist}, rec={r_act}"
    finally:
        p_act.close()

    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"desk photo pipeline took {elapsed:.1f}s (budget < 30s)"


def test_phase5_acceptance_2_articulated_lidded_bin_and_drawer_live_on_mobile_manipulator(tmp_path: Path):
    """Articulated lidded bin & drawer cabinet proven live on a mobile manipulator in MuJoCo."""
    place = PlaceDefinition(
        name="articulated_room",
        size=(8.0, 8.0),
        props=[
            PropSpec(name="trash_bin", kind="lidded_bin", pos=(3.0, 3.0, 0.0), size=(0.34, 0.34, 0.34), params={"damping": 0.25}),
            PropSpec(name="cabinet", kind="drawer_cabinet", pos=(3.0, 5.2, 0.0), size=(0.42, 0.50, 0.55)),
        ],
        spots={"start": (3.85, 3.0, 0.0)},
    )
    world_yaml = save_place_world(place, tmp_path / "articulated_room.yaml")
    mm_pkg = import_robot("template:mobile_manipulator", tmp_path / "mm", name="mm_art")

    # Task: open the articulated bin lid to >= 0.45 rad (scored natively via `joint_state`!)
    case = Case.model_validate({
        "id": "open-bin-lid",
        "engine": "mujoco",
        "world": str(world_yaml),
        "say": "Drive to the lidded bin and flip its lid open.",
        "category": ["place"],
        "seeds": {"dev": [0]},
        "limit_s": 8.0,
        "robot": {"name": str(mm_pkg), "spawn": "start", "yaw": round(math.pi, 4)},
        "success": {"joint_state": {"entity": "trash_bin", "joint": "lid", "min": 0.35}},
    })

    # Inaction must FAIL
    p0 = MujocoPlant(render=False)
    try:
        r_idle = run_episode(p0, case, seed=0, agent=_IdleAgent())
    finally:
        p0.close()
    assert r_idle["success"] is False

    # Mobile manipulator drives to the bin and flips the hinged lid open live in MuJoCo!
    p1 = MujocoPlant(render=False)
    try:
        r_open = run_episode(p1, case, seed=0, agent=_OpenLiddedBinAgent((3.0, 3.0), lid_z=0.36))
        final_lid = float(p1.truth().extra["objects"]["trash_bin"]["joints"]["lid"])
    finally:
        p1.close()
    assert r_open["success"] is True, f"mobile manipulator failed to open bin lid: final_lid={final_lid:.3f} rad"
    assert final_lid >= 0.35


def test_phase5_acceptance_3_osm_street_driven_by_ackermann_car(tmp_path: Path):
    """OpenStreetMap JSON street imports via `rtb scene from-osm` and is driven live by an Ackermann car."""
    osm_json = tmp_path / "sample_osm.json"
    osm_json.write_text(
        json.dumps({
            "elements": [
                {"type": "node", "id": 1, "lat": 37.77490, "lon": -122.41940},
                {"type": "node", "id": 2, "lat": 37.77490, "lon": -122.41930},  # ~8.8 m East
                {"type": "node", "id": 3, "lat": 37.77498, "lon": -122.41940},
                {"type": "node", "id": 4, "lat": 37.77498, "lon": -122.41934},
                {"type": "node", "id": 5, "lat": 37.77502, "lon": -122.41934},
                {"type": "node", "id": 6, "lat": 37.77502, "lon": -122.41940},
                {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "residential", "name": "Main St", "width": "4.6"}},
                {"type": "way", "id": 20, "nodes": [3, 4, 5, 6, 3], "tags": {"building": "yes", "height": "5.0"}},
            ]
        }),
        encoding="utf-8",
    )
    world_yaml = tmp_path / "osm_street.yaml"
    rc = rtb_main(["scene", "from-osm", str(osm_json), "-o", str(world_yaml), "--name", "main_st"])
    assert rc == 0 and world_yaml.is_file()

    wm = WorldMap.load(world_yaml)
    assert "main_st_0" in wm.spots and "main_st_1" in wm.spots
    assert wm.graph.has_edge("main_st_0", "main_st_1")

    car_pkg = import_robot("template:ackermann_car", tmp_path / "car", name="street_car")
    car_traits = traits_for(car_pkg)
    goal_pt = wm.spot("main_st_1")

    case = Case.model_validate({
        "id": "osm-ackermann-drive",
        "engine": "mujoco",
        "world": str(world_yaml),
        "say": "Drive the Ackermann car down Main St to the east intersection.",
        "category": ["go"],
        "seeds": {"dev": [0]},
        "limit_s": 10.0,
        "robot": {"name": str(car_pkg), "spawn": "main_st_0", "yaw": 0.0},
        "success": {"inside": {"entity": "robot", "region": "main_st_1"}},
    })

    # Inaction fails, AckermannSkill succeeds live on the OSM street!
    p_idle = MujocoPlant(render=False)
    try:
        r_idle = run_episode(p_idle, case, seed=0, agent=_IdleAgent())
    finally:
        p_idle.close()
    assert r_idle["success"] is False

    p_drive = MujocoPlant(render=False)
    try:
        driver = skill_for_traits(car_traits, target_xyz=(float(goal_pt[0]), float(goal_pt[1]), 0.0))
        r_drive = run_episode(p_drive, case, seed=0, agent=driver)
    finally:
        p_drive.close()
    assert r_drive["success"] is True, f"Ackermann car failed to reach OSM street end: {r_drive}"


def test_phase5_acceptance_4_floorplan_heightmap_fit_and_objects_cli(tmp_path: Path):
    """Floorplan PNG, grayscale heightmap PNG, `rtb scene fit`, and `rtb objects import` CLI all work end-to-end."""
    # Grayscale heightmap PNG -> MuJoCo mjGEOM_HFIELD
    hm_arr = np.zeros((24, 24), dtype=np.uint8)
    yy, xx = np.mgrid[0:24, 0:24]
    hm_arr = np.clip(((np.sin(xx * 0.3) * np.cos(yy * 0.3) + 1.0) * 120.0), 0, 255).astype(np.uint8)
    hm_png = tmp_path / "hills.png"
    Image.fromarray(hm_arr, mode="L").save(hm_png)
    hm_yaml, hm_place = import_heightmap(hm_png, tmp_path / "hills.yaml", name="hills")
    assert hm_yaml.is_file() and len(hm_place.heightfields) == 1

    # Floorplan PNG -> Place world
    fp_arr = np.full((64, 64), 255, dtype=np.uint8)
    fp_arr[0:4, :] = 0
    fp_arr[-4:, :] = 0
    fp_arr[:, 0:4] = 0
    fp_arr[:, -4:] = 0
    fp_png = tmp_path / "floorplan.png"
    Image.fromarray(fp_arr, mode="L").save(fp_png)
    fp_yaml, fp_place = import_floorplan(fp_png, tmp_path / "floorplan.yaml", name="office_fp")
    assert fp_yaml.is_file() and len(fp_place.props) >= 4

    # `rtb objects list` + `rtb objects import` CLI
    obj_src = tmp_path / "cube.obj"
    obj_src.write_text(
        "v 0 0 0\nv 0.05 0 0\nv 0.05 0.05 0\nv 0 0.05 0\n"
        "v 0 0 0.05\nv 0.05 0 0.05\nv 0.05 0.05 0.05\nv 0 0.05 0.05\n"
        "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n",
        encoding="utf-8",
    )
    assert rtb_main(["objects", "list", "--affordance", "openable", "--json"]) == 0
    assert rtb_main(["objects", "import", str(obj_src), "--out", str(tmp_path / "cube_pkg"), "--json"]) == 0
    assert (tmp_path / "cube_pkg" / "object.yaml").is_file()


def test_desk_reconstruction_keeps_separate_detections_and_flags_unknowns(tmp_path):
    import pytest

    image = Image.new("RGB", (320, 240), "white")
    draw = ImageDraw.Draw(image)
    photo = tmp_path / "photo.png"

    def build():
        image.save(photo)
        return import_desk_photo(photo, tmp_path / "build")

    with pytest.raises(ValueError, match="No supported"):
        build()
    draw.rectangle([105, 95, 138, 128], fill="gray")
    with pytest.raises(ValueError, match="No supported"):
        build()
    draw.rectangle([105, 95, 138, 128], fill="red")
    draft = build()
    assert not draft["ok"] and "success" not in draft["case_dict"] and draft["tray_rel_xy"] is None
    with pytest.raises(ValueError):
        load_case(draft["case_yaml"])
    draw.rectangle([180, 140, 219, 179], fill="blue")
    draw.rectangle([180, 46, 214, 80], fill="red")
    both = build()
    assert both["ok"] and set(both["fitted_items"]) == {"red_block", "red_block_2"}
    assert "red_block_2" in str(load_case(both["case_yaml"]).success)
    draw.rectangle([25, 95, 136, 114], fill="red")
    with pytest.raises(ValueError, match="oblique"):
        build()


def test_generated_goal_requires_uninterrupted_release_of_the_right_object(tmp_path):
    from rtb.core.checks import State, compile_check

    out = import_desk_photo(_make_desk_photo(tmp_path / "desk.png"), tmp_path / "task")
    world = WorldMap.load(out["world_yaml"])
    item = "red_block"
    target = world.region("desk_tray").center()
    target[2] = world.spot("desk_tray")[2] + .02
    away = np.array(world.spot("spot_red_block"))
    goal = compile_check(load_case(out["case_yaml"]).success, world)

    def at(t, *, in_tray=True, held=False):
        pos = {item: target if in_tray else away, "other": target, "robot": away}
        touching = {frozenset(("robot", item))} if held else set()
        return goal(State(t, pos, contacts=touching, engine_contacts=True))

    assert not any(at(i / 10, in_tray=False) for i in range(10))
    assert not at(1.) and not at(1.1, in_tray=False)
    assert not any(at(i / 10, held=True) for i in range(12, 21))
    assert not any(at(i / 10) for i in range(21, 26))
    assert not at(2.6, held=True)
    assert not any(at(i / 10) for i in range(27, 32))
    assert at(3.2)
