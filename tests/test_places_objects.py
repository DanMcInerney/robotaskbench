"""A world's `place:` block: what its physics touches, what its picture shows, and the map its shapes give."""

from __future__ import annotations

import base64
import json
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml
from casefiles import desk_task
from pydantic import ValidationError

from rtb.core.case import SHAPES, SHAPES_DIR, Case, load_case
from rtb.core.checks import compile_check
from rtb.core.ground import Ground
from rtb.core.materials import MATERIALS
from rtb.core.world import WorldMap
from rtb.mujoco.picture import world_picture
from rtb.mujoco.plant import MujocoPlant
from rtb.places import PlaceDefinition, catalog, compiler, save_place_world
from rtb.places.models import load_model


def _world(place: PlaceDefinition, folder: Path) -> WorldMap:
    return WorldMap.load(save_place_world(place, folder / f"{place.name}.yaml"))


def _room(name: str, x0: float, x1: float, colour) -> dict:
    return {"name": name, "vertices": [(x0, 0), (x1, 0), (x1, 4), (x0, 4)], "wall_material": "paint",
            "wall_color": colour, "wall_thickness_m": 0.12, "outer_wall_m": 0.3}


def _two_rooms(**kw) -> PlaceDefinition:
    left, right = _room("left", 0, 3, (1.0, 0.0, 0.0, 1.0)), _room("right", 3, 6, (0.0, 0.0, 1.0, 1.0))
    return PlaceDefinition(**{"name": "two", "size": (6.0, 4.0), "ceiling": False,
                              "rooms": [{**left, "floor_material": "oak_wood"}, right], **kw})


def test_a_wall_two_rooms_share_is_one_wall_with_a_side_of_each_and_an_opening_goes_through_both(tmp_path: Path):
    world = _world(_two_rooms(openings=[{"name": "way", "at": (3, 2), "width_m": 1.0, "height_m": 2.0},
                                        {"at": (0, 2), "width_m": 1.0, "height_m": 2.0, "sill_m": 0.8}]), tmp_path)
    m = compiler.build(world, 0).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def reach(x, y, z, dx):
        geom = np.zeros(1, np.int32)
        far = mujoco.mj_ray(m, d, np.array([x, y, z], float), np.array([dx, 0.0, 0.0]), None, 1, -1, geom, None)
        return far, m.geom(geom[0]).name

    assert reach(1.5, 1.0, 1.0, 1) == (pytest.approx(1.44), "place/left/wall_1_0")  # half its thickness on each side
    assert reach(4.5, 1.0, 1.0, -1) == (pytest.approx(1.44), "place/right/wall_3_1")
    assert reach(1.5, 2.0, 1.0, 1)[0] == pytest.approx(4.35)  # through the doorway, to the outer wall's face
    assert reach(1.5, 2.0, 2.2, 1)[1].startswith("place/left/lintel")
    assert reach(1.5, 2.0, 1.0, -1)[1].startswith("place/left/pane")
    assert reach(1.5, 2.0, 0.5, -1)[1].startswith("place/left/sill")
    assert list(world.regions)[:2] == ["left", "right"]  # first: where a point is, is the first region that holds it
    assert world.graph.has_edge("left", "way") and world.graph.has_edge("way", "right")
    with pytest.raises(ValueError, match="is on no wall"):
        compiler.build(_world(_two_rooms(name="lost", openings=[{"name": "lost", "at": (1.5, 2)}]), tmp_path), 0)


def test_the_ground_is_what_lies_on_top():
    place = _two_rooms(floor_material="concrete_worn", props=[
        {"name": "rug", "pos": (1.5, 2, 0), "size": (1, 1, 0.01), "material": "fabric_dark", "visual_only": True},
        {"name": "block", "pos": (4.5, 2, 0), "size": (1, 1, 0.5), "material": "oak_wood"}])
    ground = Ground(place.model_dump())
    names = [ground.coverings[k].name for k in ground.at(np.array([1.5, 0.5, 4.5, 9.0]), np.array([2.0, 2.0, 2.0, 2.0]))]
    assert names == ["rug", "left", "two", "two"]


def test_a_gltf_is_read_z_up_with_its_bottom_centre_at_the_origin(tmp_path: Path):
    points = np.array([[0, 0, 0], [0.06, 0, 0], [0, 0.06, 0], [0, 0, 0.08]], np.float32).tobytes()
    faces = np.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3], np.uint16).tobytes()
    data = base64.b64encode(points + faces).decode()
    (tmp_path / "tetra.gltf").write_text(json.dumps({
        "asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                      {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(points)},
                        {"buffer": 0, "byteOffset": len(points), "byteLength": len(faces)}],
        "buffers": [{"byteLength": len(points + faces), "uri": f"data:application/octet-stream;base64,{data}"}]}))
    model = load_model(tmp_path / "tetra.gltf")
    assert model.size == pytest.approx((0.06, 0.08, 0.06), abs=1e-6)  # its y is up
    v = model.parts[0].points
    assert np.allclose(v.min(0), [-0.03, -0.04, 0.0], atol=1e-6) and np.allclose(v.max(0), [0.03, 0.04, 0.06], atol=1e-6)


def test_a_place_has_its_ramp_stairs_mound_and_wind_and_a_drawer_opens_as_a_check_says(tmp_path: Path):
    world = _world(PlaceDefinition(
        name="hex_lab", size=(14.0, 12.0),
        rooms=[{"name": "atrium", "vertices": [(1.0, 1.0), (6.0, 1.0), (7.5, 4.0), (5.5, 7.0), (1.0, 6.0)]}],
        openings=[{"name": "east_gate", "at": (6.75, 2.5), "width_m": 1.4}],
        ramps=[{"name": "loader_ramp", "start": (8.0, 2.0), "end": (11.0, 2.0), "z0": 0.0, "z1": 0.35}],
        stairs=[{"name": "side_stairs", "start": (8.0, 5.0), "end": (10.5, 5.0), "z0": 0.0, "z1": 0.45, "steps": 4},
                {"name": "stairs_down", "start": (10.5, 6.5), "end": (8.0, 6.5), "z0": 0.45, "z1": 0.0, "steps": 4}],
        heightfields=[{"name": "mound", "pos": (11.0, 9.0, 0.0), "size_xy": (3.0, 3.0), "max_z": 0.3,
                       "heights": [[0.0, 0.2, 0.0], [0.2, 1.0, 0.2], [0.0, 0.2, 0.0]]}],
        surfaces=[{"name": "bench", "pos": (3.0, 3.5, 0.78), "size": (1.1, 0.65, 0.04)}],
        props=[{"name": "cabinet", "kind": "drawer_cabinet", "pos": (2.0, 4.5, 0.0), "size": (0.45, 0.55, 0.65)},
               {"name": "bin", "kind": "lidded_bin", "pos": (4.5, 4.8, 0.0), "size": (0.35, 0.35, 0.42)},
               {"name": "alarm", "kind": "push_button", "pos": (3.0, 3.5, 0.78), "size": (0.12, 0.12, 0.08)}],
        wind={"velocity_mps": (2.5, -0.5, 0.0)}, randomize={"prop_xy_m": 0.08, "wind_jitter_mps": 0.4}), tmp_path)
    assert {"atrium", "east_gate", "loader_ramp_start", "loader_ramp_end", "cabinet_front"} <= set(world.spots)
    assert tuple(world.spots["stairs_down_top"]) == (10.5, 6.5, 0.45)
    assert "bench" in world.regions
    assert world.graph.has_edge("atrium", "east_gate") and world.graph.has_edge("loader_ramp_start", "loader_ramp_end")

    case = Case.model_validate({
        "id": "hex-test", "engine": "mujoco", "world": str(tmp_path / "hex_lab.yaml"), "say": "Open the drawer.",
        "category": ["go"], "seeds": {"dev": [0, 1]}, "limit_s": 5.0,
        "robot": {"name": "holybro_x500", "spawn": "atrium"},
        "success": {"joint_state": {"entity": "cabinet", "joint": "drawer", "min": 0.12}}})
    opened = compile_check(case.success, world)
    with closing(MujocoPlant(render=False)) as plant:
        plant.reset(case, 1)
        winds = [plant.model.opt.wind.copy()]
        plant.reset(case, 0)
        winds.append(plant.model.opt.wind.copy())
        assert not np.allclose(*winds) and np.allclose(winds, (2.5, -0.5, 0.0), atol=1.5), winds
        before = plant.truth()

        def height(x: float, y: float) -> float:
            down, geom = np.array([0.0, 0.0, -1.0]), np.zeros(1, np.int32)
            return 2.5 - mujoco.mj_ray(plant.model, plant.data, np.array([x, y, 2.5]), down, None, 1, -1, geom, None)

        assert (height(9.5, 2.0), height(11.0, 9.0)) == (pytest.approx(0.175, abs=0.03), pytest.approx(0.3, abs=0.01))
        for y in (5.0, 6.5):  # written from the foot up, and from the top down
            assert [height(x, y) for x in (8.3, 8.9, 9.6, 10.2)] == pytest.approx([0.1125, 0.225, 0.3375, 0.45], abs=0.01)
        joints = {name: set(thing.get("joints", ())) for name, thing in before.extra["objects"].items()}
        assert (joints["cabinet"], joints["bin"], joints["alarm"]) == ({"drawer"}, {"lid"}, {"press"})
        plant.data.qpos[plant.articulated.joints["cabinet"]["drawer"]] = 0.18
        mujoco.mj_forward(plant.model, plant.data)
        after = plant.truth()
    assert (opened(before), opened(after)) == (False, True)
    assert opened.margin(before) < 0 and opened.margin(after) == pytest.approx(0.06, abs=0.005)


def test_a_rooms_region_is_its_outline(tmp_path: Path):
    """Or a robot against the wall of the right room would fail its mission. No place or map may say otherwise."""
    clinic = {"name": "clinic", "size": (6.0, 5.0), "rooms": [_room("ward", 1, 5, (1.0, 1.0, 1.0, 1.0))]}
    ward = _world(PlaceDefinition(**clinic), tmp_path).region("ward")
    assert ward.contains([4.9, 3.9]) and not ward.contains([5.1, 3.9])

    inset = {"ward": {"min": [1.2, 0.2], "max": [4.8, 3.8]}}
    with pytest.raises(ValueError, match="ward.*outline"):
        PlaceDefinition(**clinic, regions=inset)
    path = tmp_path / "clinic.yaml"
    saved = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump({**saved, "regions": {**saved["regions"], **inset}}))
    with pytest.raises(ValueError, match="ward.*outline"):
        WorldMap.load(path)


@pytest.mark.parametrize("mission", ["task-10", "task-14", "task-19", "task-21"])  # the ward, the lot, the yard, the trail
def test_a_robot_can_run_into_whatever_it_sees_standing_in_its_way(mission):
    case = load_case(next(Path("suites/standard/cases").glob(f"{mission}-*.yaml")))
    world = WorldMap.load(case.world)

    def boxes(model):
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        turn = data.geom_xmat.reshape(-1, 3, 3)
        middle = data.geom_xpos + np.einsum("gij,gj->gi", turn, model.geom_aabb[:, :3])
        reach = np.einsum("gij,gj->gi", np.abs(turn), model.geom_aabb[:, 3:])
        return middle - reach, middle + reach

    model, seen = compiler.build(world, 0).compile(), compiler.picture(world, 0).compile()
    (lo, hi), (seen_lo, seen_hi) = boxes(model), boxes(seen)
    standing = ~np.isin(model.geom_type, [mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD])
    solid = standing & ((model.geom_contype | model.geom_conaffinity) != 0)
    ghosts = []
    for prop in compiler.PlaceDefinition.model_validate(world.extra["place"]).props:
        if not prop.visual_only:
            continue
        mine = [g for g in range(seen.ngeom) if seen.geom(g).name.split("/")[:2] == ["prop", prop.name]]
        assert mine, prop.name
        low, high = seen_lo[mine].min(axis=0), seen_hi[mine].max(axis=0)
        if high[2] - low[2] < 0.04 or low[2] > 1.2:
            continue  # a mark on the floor, or out of reach
        point = np.array([*(low + high)[:2] / 2, min(low[2] + 0.15, (low[2] + high[2]) / 2)])
        if not (solid & (lo <= point + 0.03).all(axis=1) & (hi >= point - 0.03).all(axis=1)).any():
            ghosts.append(prop.name)
    assert not ghosts


def _images(world: WorldMap) -> dict[str, np.ndarray]:
    """The image across each prop of a world's picture."""
    m = compiler.picture(world, 0).compile()
    out = {}
    for g in range(m.ngeom):
        texture = m.mat_texid[m.geom_matid[g], mujoco.mjtTextureRole.mjTEXROLE_RGB] if m.geom_matid[g] >= 0 else -1
        if texture >= 0 and m.geom(g).name.startswith("prop/"):
            size = m.tex_height[texture], m.tex_width[texture], m.tex_nchannel[texture]
            name = m.geom(g).name.split("/")[1].removesuffix("__vis")
            out[name] = m.tex_data[m.tex_adr[texture]:][:np.prod(size)].reshape(size)
    return out


def test_each_sign_shows_its_own_text_and_a_picture_is_the_right_way_round(tmp_path: Path):
    from PIL import Image

    half = np.zeros((32, 64, 3), np.uint8)
    half[:, 32:] = 255
    Image.fromarray(half).save(tmp_path / "half.png")
    signs = [{"name": text, "pos": (1 + k, 2, 1), "size": (0.6, 0.02, 0.2), "text": text, "visual_only": True}
             for k, text in enumerate(("LIFTS", "C", "EXIT"))]
    own = {"name": "half", "pos": (5, 2, 1), "size": (0.6, 0.02, 0.2), "texture_file": "half.png"}
    seen = _images(_world(PlaceDefinition(name="hall", size=(6.0, 4.0), props=[*signs, own]), tmp_path))
    dark = {name: (seen[name][..., 0] < 60).mean() for name in ("LIFTS", "C", "EXIT")}
    assert len({round(v, 4) for v in dark.values()}) == 3 and dark["C"] < dark["LIFTS"]
    assert seen["half"][:, 0].max() == 0 and seen["half"][:, -1].min() == 255


def test_a_3d_model_of_ones_own_is_a_thing_to_pick_up_and_a_thing_in_the_room(tmp_path: Path):
    """Named by its file: of its own size unless given another, on its bottom, solid, and as heavy as the case says."""
    corners = "".join(f"v {x} {y} {z}\n" for z in (0, 0.10) for x, y in ((0, 0), (0.08, 0), (0.08, 0.06), (0, 0.06)))
    faces = "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
    (tmp_path / "block.obj").write_text(corners + faces, encoding="utf-8")
    statue = {"name": "statue", "asset": "./block.obj", "pos": (2.0, 2.0, 0.0), "height_m": 1.0}
    save_place_world(PlaceDefinition(name="room", size=(4.0, 4.0), props=[statue],
                                     spots={"start": (1.0, 1.0), "shelf": (3.0, 3.0)}), tmp_path / "room.yaml")
    (tmp_path / "case.yaml").write_text(yaml.safe_dump({
        "id": "own-model", "engine": "mujoco", "world": "./room.yaml", "say": "Fetch the block.",
        "category": ["pickup"], "limit_s": 5.0, "seeds": {"dev": [0]},
        "robot": {"name": "turtlebot3", "spawn": "start"},
        "objects": [{"name": "block", "asset": "./block.obj", "at": "shelf", "mass": 0.3}],
        "success": {"near": {"a": "robot", "b": "block", "d": 0.5}}}))
    case = load_case(tmp_path / "case.yaml")
    assert case.objects[0].size == pytest.approx((0.08, 0.06, 0.10))
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(case, 0)
        plant.step(0.5)
        body = plant.model.body("object/block")
        assert body.mass[0] == pytest.approx(0.3) and plant.truth().pos["block"][2] == pytest.approx(0.05, abs=0.003)
        hit = mujoco.mj_ray(plant.model, plant.data, np.array([0.5, 2.0, 0.9]), np.array([1.0, 0, 0]), None, 1, -1,
                            np.zeros(1, np.int32), None)
        assert hit == pytest.approx(1.5 - 0.4, abs=0.01)  # ten times its size: 0.8 m long
    with pytest.raises(FileNotFoundError, match="no 3D model"):
        Case.model_validate({**case.model_dump(), "objects": [{"name": "block", "asset": "./gone.glb", "at": "shelf"}]})


def test_only_what_a_picture_shows_is_downloaded_and_only_for_a_picture(tmp_path: Path, monkeypatch):
    fetched = []
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(catalog, "fetch_one", lambda kind, name, res: fetched.append(name))
    wooden = MATERIALS["kitchen_wood"].texture
    hut = _world(PlaceDefinition(name="hut", size=(4.0, 4.0), props=[{"name": "bench", "material": "kitchen_wood"}]), tmp_path)
    compiler.build(hut, 0)
    assert fetched == []
    world_picture(hut, 0)
    assert wooden in fetched and len(fetched) < 10
    with pytest.raises(ValueError, match="no hdri 'nowhere'"):
        world_picture(_world(PlaceDefinition(name="yard", size=(4.0, 4.0), outdoor=True, hdri="nowhere"), tmp_path), 0)


def test_a_heading_in_degrees_is_refused():
    with pytest.raises(ValidationError, match="yaw"):
        PlaceDefinition(name="yard", size=(4.0, 4.0), props=[{"name": "bench", "yaw": 90.0}])


def test_a_light_of_the_wrong_side_of_the_door_is_refused(tmp_path: Path):
    for outdoor, preset, why in ((True, "dining_warm", "in doors"), (False, "outdoor_sun", "out"), (False, "moonlight", "moonlight")):
        yard = PlaceDefinition(name="yard", size=(4.0, 4.0), outdoor=outdoor, lighting_preset=preset)
        with pytest.raises(ValueError, match=why):
            compiler.picture(_world(yard, tmp_path), 0)


@pytest.mark.parametrize("mission", ["task-19-yard-ramp-climb", "task-06-kitchen-bimanual-cleanup", "task-05-workshop-ft-kitting"])
def test_what_a_robot_stands_or_is_mounted_on_is_no_collision(mission):
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case(f"suites/standard/cases/{mission}.yaml"), 0)
        plant.step(0.6)
        robot = plant.truth().extra["robots"]["robot"]
        assert robot["touching_static"] is False and robot["fallen"] is False


def test_every_shape_of_rtbs_own_has_a_model_of_its_size_that_holds_what_touches():
    for name, row in SHAPES.items():
        model = load_model(SHAPES_DIR / f"{name}.glb")
        size = np.array(row["size"] if len(row["size"]) == 3 else (row["size"][0], *row["size"]))
        assert np.allclose(model.size, size, rtol=0.2), name
        assert sum(part.get("mass", 1.0) for part in row["touch"]) == pytest.approx(1.0), name
        for part in row["touch"]:
            reach = np.abs(part.get("at", (0, 0, 0))) + (part["box"] if "box" in part else part["cylinder"])
            assert np.all(reach <= 0.501), (name, part)


def test_the_referee_knows_how_a_loose_thing_is_turned(tmp_path):
    """What `aligned` and `upright` judge."""
    case = load_case(desk_task(tmp_path))
    with closing(MujocoPlant(direct_dev=True)) as plant:
        plant.build(case, 0)
        things = plant.truth().extra["objects"]
        for thing in case.objects:
            assert things[thing.name]["up_z"] > 0.99 and np.isfinite(things[thing.name]["yaw"]), thing.name
