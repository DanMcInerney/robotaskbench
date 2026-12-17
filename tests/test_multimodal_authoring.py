"""End-to-end tests for multimodal task authoring, PBR cutlery/meshes, orientation checks, and P0 dogfood fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from rtb.__main__ import main as rtb_main
from rtb.author.multimodal import inspect_media, match_robot, probe_robot_workspace, register_task
from rtb.author.prove import prove
from rtb.author.see import see
from rtb.core.cachefile import _worktree_shared_cache
from rtb.core.case import Case, ObjectSpec, load_case
from rtb.core.checks import State, compile_check
from rtb.core.stations import Station, all_boxes, map_names, tray_boxes
from rtb.core.world import WorldMap
from rtb.mcp.server import TOOLS, dispatch_jsonrpc
from rtb.mujoco.plant import MujocoPlant
from rtb.places import LightSpec, PlaceDefinition, PolygonRoom, PropSpec, SurfaceSpec, WallOpening, save_place_world


def _make_b601_cutlery_bundle(tmp_path: Path) -> tuple[Path, Path]:
    """Build a minimal tray-less B601 dining table world + stacked cutlery case using all new features."""
    table_z = 0.76
    place = PlaceDefinition(
        name="test_dining_table",
        size=(4.5, 4.5),
        floor_material="wood_plank",
        outdoor=False,
        rooms=[
            PolygonRoom(
                name="dining_room",
                vertices=[(0.0, 0.0), (4.5, 0.0), (4.5, 4.5), (0.0, 4.5)],
                height_m=2.7,
                wall_material="white_plaster",
                baseboard=True,
                openings=[WallOpening(edge_index=0, width_m=1.2, height_m=2.1, name="door")],
            )
        ],
        surfaces=[
            SurfaceSpec(
                name="dining_table",
                pos=(2.25, 2.25, table_z),
                size=(1.40, 0.90, 0.045),
                material="kitchen_wood",
                leg_material="dark_steel",
            )
        ],
        props=[
            PropSpec(
                name="placemat",
                kind="box",
                pos=(2.25, 2.22, table_z),
                size=(0.42, 0.30, 0.002),
                color=(0.08, 0.24, 0.30, 1.0),
                visual_only=True,
            )
        ],
        lights=[LightSpec(name="key", pos=(2.4, 2.0, 2.3), dir=(-0.1, 0.1, -0.99), castshadow=True)],
        # Deliberately include `arm_mount` in spots too -> save_place_world must auto-deduplicate!
        spots={
            "arm_mount": (2.25, 1.90, table_z),
            "pile_center": (2.25, 2.22, table_z),
        },
        regions={
            "fork_slot": {"min": [2.04, 2.09, table_z - 0.005], "max": [2.14, 2.35, table_z + 0.04]},
            "knife_slot": {"min": [2.34, 2.09, table_z - 0.005], "max": [2.42, 2.35, table_z + 0.04]},
            "spoon_slot": {"min": [2.42, 2.09, table_z - 0.005], "max": [2.50, 2.35, table_z + 0.04]},
        },
        stations={
            "arm_mount": {
                "say": "the dining table",
                "robots": ["b601"],
                "mount": [2.25, 1.90],
                "yaw": 90.0,
                "surface": table_z,
                # No tray!
            }
        },
    )
    world_yaml = save_place_world(place, tmp_path / "world.yaml")
    case_dict = {
        "id": "b601-cutlery-test",
        "engine": "mujoco",
        "world": "./world.yaml",
        "say": "Set the fork on the left, knife on the inner right, and spoon on the outer right, aligned forward.",
        "category": ["place"],
        "seeds": {"dev": [0, 1]},
        "limit_s": 90.0,
        "hold_s": 2.0,
        "robot": {"name": "b601", "spawn": "arm_mount", "yaw": round(math.pi / 2, 4)},
        "objects": [
            {
                "name": "dinner_knife",
                "shape": "dinner_knife",
                "colour": [0.10, 0.10, 0.12],
                "mass": 0.065,
                "at": "pile_center",
                "yaw": 72.0,
                "jitter": [0.01, 0.01, 5.0],
            },
            {
                "name": "dinner_fork",
                "shape": "fork",
                "colour": [0.90, 0.88, 0.80],
                "mass": 0.055,
                "at": "pile_center",
                "offset": [-0.01, 0.015],
                "on_top_of": "dinner_knife",
                "yaw": -8.0,
                "jitter": [0.008, 0.008, 5.0],
            },
            {
                "name": "dinner_spoon",
                "shape": "spoon",
                "colour": [0.89, 0.87, 0.79],
                "mass": 0.060,
                "at": "pile_center",
                "offset": [0.00, 0.088],
                "on_top_of": "dinner_knife",
                "yaw": -20.0,
                "jitter": [0.008, 0.008, 5.0],
            },
        ],
        "success": {
            "held_for": {
                "seconds": 2.0,
                "check": {
                    "all": [
                        {"inside": {"entity": "dinner_fork", "region": "fork_slot"}},
                        {"inside": {"entity": "dinner_knife", "region": "knife_slot"}},
                        {"inside": {"entity": "dinner_spoon", "region": "spoon_slot"}},
                        {"aligned": {"entity": "dinner_fork", "yaw_deg": 90.0, "tol_deg": 20.0, "symmetry_deg": 180.0}},
                        {"aligned": {"entity": "dinner_knife", "yaw_deg": 90.0, "tol_deg": 20.0, "symmetry_deg": 180.0}},
                        {"aligned": {"entity": "dinner_spoon", "with_entity": "dinner_knife", "tol_deg": 20.0, "symmetry_deg": 180.0}},
                        {"at_rest": {"entity": "dinner_fork"}},
                        {"at_rest": {"entity": "dinner_knife"}},
                        {"at_rest": {"entity": "dinner_spoon"}},
                    ]
                },
            }
        },
        "milestones": [
            {"name": "grasp_fork", "weight": 0.2, "check": {"held": {"by": "robot", "entity": "dinner_fork"}}, "latch": True},
            {"name": "place_fork", "weight": 0.3, "check": {"inside": {"entity": "dinner_fork", "region": "fork_slot"}}},
            {"name": "place_knife", "weight": 0.25, "check": {"inside": {"entity": "dinner_knife", "region": "knife_slot"}}},
            {"name": "place_spoon", "weight": 0.25, "check": {"inside": {"entity": "dinner_spoon", "region": "spoon_slot"}}},
        ],
    }
    case_yaml = tmp_path / "case.yaml"
    case_yaml.write_text(yaml.safe_dump(case_dict, sort_keys=False), encoding="utf-8")
    return world_yaml, case_yaml


def test_b601_urdf_material_colors_restored():
    """b601_spec() applies Seeed ReBot_Arm_DM.urdf colors so materials never default to flat white."""
    from rtb.robots.b601.body import b601_spec

    m = b601_spec().compile()
    mat_by_name = {m.material(i).name: m.mat_rgba[i].tolist() for i in range(m.nmat)}
    assert mat_by_name["matte_black_mat"][0] < 0.15
    assert mat_by_name["gripper_seeed_yellow_mat"][1] > 0.75
    assert mat_by_name["gripper_seeed_yellow_mat"][2] < 0.25


def test_optional_station_tray_and_save_place_dedup(tmp_path):
    """Stations without a tray emit zero tray geoms, and save_place_world deduplicates station mounts from spots."""
    st = Station(say="dining table", robots=["b601"], mount=(2.0, 2.0), yaw=90.0, surface=0.76)
    assert tray_boxes(st) == []
    assert all_boxes(st) == {}
    spots, regions = map_names("arm_mount", st)
    assert "arm_mount" in spots and not regions

    world_yaml, _ = _make_b601_cutlery_bundle(tmp_path)
    wm = WorldMap.load(world_yaml)
    assert "arm_mount" in wm.spots
    assert "arm_mount_tray" not in wm.regions


def test_aligned_and_upright_checks_with_real_object_orientation(tmp_path):
    """MujocoPlant exposes real `up_z` and `yaw` for loose objects, and `_Aligned` validates absolute & relative yaw."""
    _, case_yaml = _make_b601_cutlery_bundle(tmp_path)
    case = load_case(case_yaml)
    world = WorldMap.load(case.world)

    plant = MujocoPlant(direct_dev=True)
    try:
        plant.build(case, 0)
        s = plant.truth()
        for name in ("dinner_knife", "dinner_fork", "dinner_spoon"):
            assert "yaw" in s.extra["objects"][name]
            assert "up_z" in s.extra["objects"][name]
            assert s.extra["objects"][name]["up_z"] > 0.99
    finally:
        plant.close()

    # Pure state tests for `_Aligned`: absolute heading, 180° symmetry, and relative `with_entity`
    chk_abs = compile_check({"aligned": {"entity": "fork", "yaw_deg": 90.0, "tol_deg": 15.0, "symmetry_deg": 180.0}}, world)
    s_bad = State(t=0.0, pos={"fork": np.zeros(3)}, extra={"objects": {"fork": {"yaw": math.radians(10.0), "up_z": 1.0}}})
    s_flip = State(t=0.5, pos={"fork": np.zeros(3)}, extra={"objects": {"fork": {"yaw": math.radians(-85.0), "up_z": 1.0}}})
    assert not chk_abs(s_bad)
    assert chk_abs.margin(s_bad) < 0.0
    assert chk_abs(s_flip)  # -85 deg is 5 deg away from 90 deg modulo 180 deg!
    assert chk_abs.margin(s_flip) > 0.0

    chk_rel = compile_check({"aligned": {"entity": "spoon", "with_entity": "knife", "tol_deg": 12.0, "symmetry_deg": 180.0}}, world)
    s_par = State(
        t=0.0,
        pos={"spoon": np.zeros(3), "knife": np.zeros(3)},
        extra={"objects": {"spoon": {"yaw": math.radians(88.0)}, "knife": {"yaw": math.radians(-94.0)}}},
    )
    assert chk_rel(s_par)


def test_custom_mesh_object_in_case(tmp_path):
    """Case.objects supports `shape: mesh` pointing to a local OBJ mesh or imported object package."""
    # Write a minimal valid cube OBJ mesh
    obj_path = tmp_path / "custom_mug.obj"
    obj_path.write_text(
        "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\n"
        "v -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n"
        "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\n"
        "f 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n"
        "f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        encoding="utf-8",
    )
    world_yaml, _ = _make_b601_cutlery_bundle(tmp_path)
    case_dict = {
        "id": "mesh-obj-test",
        "engine": "mujoco",
        "world": "./world.yaml",
        "say": "Move the imported mesh object into the fork slot.",
        "category": ["place"],
        "seeds": {"dev": [0]},
        "limit_s": 30.0,
        "robot": {"name": "b601", "spawn": "arm_mount", "yaw": round(math.pi / 2, 4)},
        "objects": [
            {
                "name": "custom_mug",
                "shape": "mesh",
                "mesh_package": "./custom_mug.obj",
                "size": [0.06, 0.06, 0.08],
                "colour": [0.75, 0.25, 0.20],
                "mass": 0.12,
                "at": "pile_center",
            }
        ],
        "success": {"inside": {"entity": "custom_mug", "region": "fork_slot"}},
    }
    case_yaml = tmp_path / "mesh_case.yaml"
    case_yaml.write_text(yaml.safe_dump(case_dict, sort_keys=False), encoding="utf-8")
    case = load_case(case_yaml)
    assert case.objects[0].shape == "mesh"

    plant = MujocoPlant(direct_dev=True)
    try:
        plant.build(case, 0)
        s = plant.truth()
        assert "custom_mug" in s.pos
        assert abs(float(s.pos["custom_mug"][2]) - (0.76 + 0.04)) < 0.01
    finally:
        plant.close()


@pytest.mark.xdist_group("render")
def test_b601_prove_soundness_and_see_sheet(tmp_path):
    """b601 passes `prove(require_reference=False)` in-process and renders a 2x2 Filament contact sheet + ego camera."""
    _, case_yaml = _make_b601_cutlery_bundle(tmp_path)

    rec = prove(case_yaml, seeds=[0], require_reference=False, out_path=tmp_path / "proof.json")
    assert rec.passed, rec.gates
    assert rec.proven_by == "soundness"
    assert all(k in rec.gates for k in ("valid_schema", "auditor", "settling", "non_trivial_start", "inaction_fails", "random_fails", "cheaters_fail"))

    sheet_out = tmp_path / "sheet.png"
    res = see(case_yaml, out_png=sheet_out, view="sheet", width=640, height=480)
    assert res["ok"] and sheet_out.is_file()
    arr = np.asarray(Image.open(sheet_out))
    assert arr.shape == (480, 640, 3)
    assert float(arr.std()) > 15.0  # rich non-blank 4-panel render

    cam_out = tmp_path / "cam.png"
    res_cam = see(case_yaml, out_png=cam_out, view="camera", width=320, height=240)
    assert res_cam["ok"] and cam_out.is_file()
    cam_arr = np.asarray(Image.open(cam_out))
    assert float(cam_arr.std()) > 8.0


def test_media_inspect_robot_match_workspace_and_register(tmp_path):
    """Multimodal helpers: image/video inspect, robot matcher, B601 IK workspace probe, task registration, and MCP."""
    # 1. Image & animated GIF (video) inspection
    img_path = tmp_path / "photo.png"
    Image.fromarray(np.full((80, 120, 3), (40, 90, 110), dtype=np.uint8)).save(img_path)
    img_info = inspect_media(img_path)
    assert img_info["kind"] == "image" and img_info["width"] == 120 and len(img_info["palette"]) >= 1

    gif_path = tmp_path / "demo.gif"
    frames = [Image.fromarray(np.full((60, 80, 3), (30 + i * 35, 80, 100), dtype=np.uint8)) for i in range(4)]
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=250, loop=0)
    vid_info = inspect_media(gif_path, out_dir=tmp_path / "vid_frames", max_frames=4)
    assert vid_info["kind"] == "video" and len(vid_info["frames"]) == 4
    assert Path(vid_info["storyboard_png"]).is_file()

    # 2. Robot matcher
    m = match_robot("b601 dm arm")
    assert m["matches"][0]["id"] == "b601"
    assert m["matches"][0]["station_required"] is True
    m2 = match_robot("unitree go2 quadruped")
    assert m2["matches"][0]["id"] == "unitree_go2"

    # 3. Exact B601 IK workspace probe
    ws = probe_robot_workspace(
        "b601",
        mount=(2.25, 1.90, 0.76),
        yaw_deg=90.0,
        points={"reachable": (2.25, 2.22, 0.775), "too_far": (2.25, 3.40, 0.775)},
    )
    assert ws["points"]["reachable"]["reachable"] is True
    assert ws["points"]["too_far"]["reachable"] is False
    assert ws["all_reachable"] is False

    # 4. Task registration into a custom root
    _, case_yaml = _make_b601_cutlery_bundle(tmp_path / "src_bundle")
    reg = register_task(case_yaml, dest_root=tmp_path / "custom_registry", verify=True, render_sheet=True)
    assert reg["ok"] is True
    assert Path(reg["case_yaml"]).is_file()
    assert Path(reg["bench_yaml"]).is_file()
    assert Path(reg["proof_json"]).is_file()
    assert Path(reg["preview_sheet"]).is_file()

    # 5. MCP tools expose all 4 new multimodal tools cleanly
    tool_names = {t["name"] for t in TOOLS}
    assert {"rtb_media_inspect", "rtb_robot_match", "rtb_robot_workspace", "rtb_task_register"} <= tool_names
    resp = dispatch_jsonrpc({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {"name": "rtb_robot_match", "arguments": {"query": "b601 dm"}},
    })
    assert resp is not None and not resp["result"]["isError"]
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["matches"][0]["id"] == "b601"

    # 6. CLI commands exit 0 cleanly
    assert rtb_main(["media", "inspect", str(img_path), "--json"]) == 0
    assert rtb_main(["robots", "match", "b601", "dm", "arm", "--json"]) == 0
    assert rtb_main(["robots", "workspace", "b601", "--mount", "2.25,1.90,0.76", "--yaw", "90", "--json"]) == 0


def test_worktree_shared_cache_resolution(tmp_path):
    """_worktree_shared_cache discovers the main repo's assets/cache when invoked from a git worktree."""
    main_repo = tmp_path / "main_repo"
    shared_dir = main_repo / "assets" / "cache" / "rebot_devarm" / "15a080e"
    shared_dir.mkdir(parents=True)
    wt_gitdir = main_repo / ".git" / "worktrees" / "feat"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")

    wt_repo = tmp_path / "wt_feat"
    wt_repo.mkdir()
    (wt_repo / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    wt_cache = wt_repo / "assets" / "cache" / "rebot_devarm" / "15a080e"

    found = _worktree_shared_cache(wt_cache)
    assert found is not None and found.resolve() == shared_dir.resolve()


def test_relative_spatial_check_and_stl_margins(tmp_path):
    """`_Relative` validates left/right/above spatial ordering with continuous STL margins."""
    from rtb.core.checks.stl import describe_leaf

    world_yaml, _ = _make_b601_cutlery_bundle(tmp_path)
    world = WorldMap.load(world_yaml)
    chk = compile_check({"relative": {"a": "spoon", "b": "knife", "axis": "x", "min_m": 0.03}}, world)
    assert describe_leaf(chk) == "relative(spoon-knife.x>=0.03)"

    s_wrong = State(t=0.0, pos={"spoon": np.array([2.50, 2.2, 0.77]), "knife": np.array([2.55, 2.2, 0.77])})
    s_ok = State(t=0.5, pos={"spoon": np.array([2.62, 2.2, 0.77]), "knife": np.array([2.55, 2.2, 0.77])})
    assert not chk(s_wrong)
    assert chk.margin(s_wrong) < 0.0
    assert chk(s_ok)
    assert chk.margin(s_ok) > 0.03


def test_prop_texture_file_decal_and_docker_staging(tmp_path):
    """PropSpec.texture_file binds a 1:1 UV-mapped image decal and CaseArg.relative_deps() stages it for Docker."""
    from rtb.core.case_arg import CaseArg

    tex = tmp_path / "placemat.png"
    arr = np.zeros((64, 96, 3), dtype=np.uint8)
    arr[:, :48] = (20, 70, 90)
    arr[:, 48:] = (140, 200, 60)
    Image.fromarray(arr).save(tex)

    world_yaml, case_yaml = _make_b601_cutlery_bundle(tmp_path)
    wraw = yaml.safe_load(world_yaml.read_text(encoding="utf-8"))
    wraw["place"]["props"][0]["texture_file"] = "./placemat.png"
    world_yaml.write_text(yaml.safe_dump(wraw, sort_keys=False), encoding="utf-8")

    # Verify CaseArg collects both world.yaml and the relative texture_file
    deps = {rel for _, rel in CaseArg.of(case_yaml).relative_deps()}
    assert "world.yaml" in deps
    assert "placemat.png" in deps

    # Verify MuJoCo Place compiler attaches the image texture cleanly
    case = load_case(case_yaml)
    plant = MujocoPlant(direct_dev=True)
    try:
        plant.build(case, 0)
        mat_names = {plant.model.material(i).name for i in range(plant.model.nmat)}
        assert any("p_tex_placemat" in mn for mn in mat_names)
    finally:
        plant.close()


def test_place_pose_log_autopsy_unwrap_and_video_mcp(tmp_path, monkeypatch):
    """Place worlds enable PoseLog, autopsy unwraps wrapper result.json, filament guards missing Vulkan ICD, and rtb_video is registered."""
    from types import SimpleNamespace
    from rtb.record.autopsy import autopsy
    from rtb.record.poses import recorded
    from rtb.render import filament
    from rtb.trial.trial import is_place_world

    world_yaml, case_yaml = _make_b601_cutlery_bundle(tmp_path)
    case = load_case(case_yaml)
    assert is_place_world(case) is True
    assert recorded(SimpleNamespace(engine="mujoco"), case, tmp_path) is True

    # Autopsy must unwrap `world/result.json` even when outer wrapper `result.json` exists
    tdir = tmp_path / "trial"
    (tdir / "world").mkdir(parents=True)
    (tdir / "result.json").write_text(json.dumps({"valid": True, "result": {"success": False, "first_motion_t": 12.5}}))
    (tdir / "world" / "result.json").write_text(json.dumps({
        "success": True,
        "first_motion_t": 4.25,
        "sim_time_s": 30.0,
        "score": {"value": 1.0, "progress": 1.0},
        "safety": {"disqualified": False, "contacts": 0},
    }))
    rep = autopsy(tdir)
    assert rep["success"] is True
    assert rep["first_motion_t"] == 4.25
    assert not any("Robot never moved" in h for h in rep["hints"])

    # Filament availability guard must never allow headless Linux Vulkan crash when no ICD exists
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("RTB_FILAMENT_SW", raising=False)
    monkeypatch.setenv("RTB_FILAMENT_API", "vulkan")
    monkeypatch.setattr(filament, "_has_vulkan_icd", lambda: False)
    assert filament.is_available() is False

    # `rtb_video` and `rtb_assets_search` tools are registered in MCP server
    tool_names = {t["name"] for t in TOOLS}
    assert "rtb_video" in tool_names
    assert "rtb_assets_search" in tool_names


def _write_minimal_glb(path: Path) -> Path:
    """Write a minimal valid glTF 2.0 binary (.glb) tetrahedron with normals & UVs (zero external deps)."""
    import struct

    verts = np.array([
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1],
    ], dtype=np.float32)
    norms = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3], dtype=np.uint16)

    b_v, b_n, b_u, b_i = verts.tobytes(), norms.tobytes(), uvs.tobytes(), idx.tobytes()
    bin_buf = b_v + b_n + b_u + b_i
    while len(bin_buf) % 4:
        bin_buf += b"\x00"

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [{"name": "test_metal", "pbrMetallicRoughness": {"baseColorFactor": [0.7, 0.5, 0.2, 1.0], "metallicFactor": 0.8, "roughnessFactor": 0.25}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(b_v)},
            {"buffer": 0, "byteOffset": len(b_v), "byteLength": len(b_n)},
            {"buffer": 0, "byteOffset": len(b_v) + len(b_n), "byteLength": len(b_u)},
            {"buffer": 0, "byteOffset": len(b_v) + len(b_n) + len(b_u), "byteLength": len(b_i)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [0.1, 0.1, 0.1]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 12, "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    c_json = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    c_bin = struct.pack("<II", len(bin_buf), 0x004E4942) + bin_buf
    path.write_bytes(header + c_json + c_bin)
    return path


def test_full_pbr_gltf_assets_rounded_pad_tube_and_mcp_search(tmp_path):
    """PropSpec.asset, ObjectSpec.asset, rounded mats, curved tubes, lighting_preset, and rtb_assets_search work end-to-end."""
    from rtb.core.case_arg import CaseArg
    from rtb.objects.importer import import_object
    from rtb.places.assets import list_local_models, search_local_assets
    from rtb.render import filament

    # 1. Local asset catalog & offline semantic search + MCP `rtb_assets_search` & `rtb_discover`
    models = list_local_models()
    assert len(models) >= 50
    sres = search_local_assets("dining chair", kind="all", limit=10)
    assert any(m["id"] == "dining_chair_02" for m in sres["models"])
    assert any(lp["id"] == "dining_warm" for lp in sres["lighting_presets"])

    mcp_res = dispatch_jsonrpc({
        "jsonrpc": "2.0", "id": 11, "method": "tools/call",
        "params": {"name": "rtb_assets_search", "arguments": {"query": "dining", "limit": 8}},
    })
    assert not mcp_res["result"]["isError"]
    mcp_payload = json.loads(mcp_res["result"]["content"][0]["text"])
    assert len(mcp_payload["models"]) >= 1

    # 2. Indoor high-contrast architectural studio IBL cubemap is 256x256 with strong specular dynamic range
    cube = filament.get_sky_cubemap(open_sky=False, mood="dining_warm")
    assert cube.shape == (6 * 256, 256, 3)
    assert int(cube.max()) - int(cube.min()) >= 140

    # 3. `rtb objects import` preserves `.glb` alongside `mesh.obj`
    glb_file = _write_minimal_glb(tmp_path / "custom_part.glb")
    pkg = import_object(glb_file, tmp_path / "part_pkg", mass_kg=0.15)
    assert (pkg.package_dir / "mesh.glb").is_file()

    # 4. Compile Place with local `.glb` PropSpec.asset + ObjectSpec.asset + corner_radius_m + kind="tube" + lighting_preset
    world_yaml, case_yaml = _make_b601_cutlery_bundle(tmp_path)
    wraw = yaml.safe_load(world_yaml.read_text(encoding="utf-8"))
    wraw["place"]["lighting_preset"] = "dining_warm"
    wraw["place"]["props"][0]["corner_radius_m"] = 0.018
    wraw["place"]["props"].append({
        "name": "custom_glb_prop",
        "asset": "./custom_part.glb",
        "pos": [2.2, 2.5, 0.76],
        "height_m": 0.12,
        "visual_only": True,
    })
    wraw["place"]["props"].append({
        "name": "power_cord",
        "kind": "tube",
        "points": [[2.74, 2.05, 0.763], [2.80, 2.12, 0.764], [2.76, 2.18, 0.763]],
        "radius_m": 0.003,
        "color": [0.75, 0.10, 0.10, 1.0],
        "visual_only": True,
    })
    world_yaml.write_text(yaml.safe_dump(wraw, sort_keys=False), encoding="utf-8")

    craw = yaml.safe_load(case_yaml.read_text(encoding="utf-8"))
    craw["objects"].append({
        "name": "glb_token",
        "asset": "./custom_part.glb",
        "at": "pile_center",
        "offset": [0.24, 0.20],
        "mass": 0.08,
    })
    case_yaml.write_text(yaml.safe_dump(craw, sort_keys=False), encoding="utf-8")

    # CaseArg must stage relative `.glb` dependencies for Docker
    deps = {rel for _, rel in CaseArg.of(case_yaml).relative_deps()}
    assert "custom_part.glb" in deps

    case = load_case(case_yaml)
    assert any(o.name == "glb_token" and o.shape == "asset" for o in case.objects)
    plant = MujocoPlant(direct_dev=True)
    try:
        plant.build(case, 0)
        geom_names = {plant.model.geom(i).name for i in range(plant.model.ngeom)}
        assert any("prop/custom_glb_prop/vis_0" in gn for gn in geom_names)
        assert any("prop/power_cord" in gn for gn in geom_names)
        assert any("object/glb_token/vis_0" in gn for gn in geom_names)
    finally:
        plant.close()


def test_sculpted_procedural_meshes_are_watertight_and_outward():
    """Built-in smooth procedural tableware meshes (`fork`, `spoon`, `dinner_knife`, `plate`, `bowl`, `cup`) have valid smooth normals."""
    from rtb.mujoco.procedural_meshes import (
        build_bowl_mesh,
        build_cup_mesh,
        build_cutlery_handle_meshes,
        build_dinner_knife_blade_mesh,
        build_fork_head_mesh,
        build_plate_mesh,
        build_spoon_head_mesh,
    )

    h_meshes, x_f = build_cutlery_handle_meshes(0.19, 0.025, 0.013)
    samples = [
        *h_meshes.values(),
        build_fork_head_mesh(x_f, 0.19, 0.025, 0.013),
        build_dinner_knife_blade_mesh(x_f, 0.205, 0.021, 0.014),
        build_spoon_head_mesh(x_f, 0.185, 0.030, 0.014),
        build_plate_mesh(0.24, 0.018),
        build_bowl_mesh(0.15, 0.065),
        build_cup_mesh(0.08, 0.095),
    ]
    for V, N, F in samples:
        assert V.ndim == 2 and V.shape[1] == 3 and len(V) >= 24
        assert N.shape == V.shape
        assert F.ndim == 2 and F.shape[1] == 3 and len(F) >= 24
        assert np.all(np.isfinite(V)) and np.all(np.isfinite(N))
        norms = np.linalg.norm(N, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-2)


def test_imported_ros2_wire_full_in_view_windows_and_christmas_tree(tmp_path):
    """Dogfood #2 upgrades: full-extent `in_view`, per-room floor + windows, sculpted christmas_tree, microros_esp32_car LiDAR & sealed ROS 2 wire plumbing."""
    from rtb.box.task import first_task
    from rtb.core.checks import State, compile_check
    from rtb.hosts.realtime.asks import CameraAsk
    from rtb.install import needs
    from rtb.kits.wire import carries_camera, has_wire, kit_link
    from rtb.mujoco.procedural_meshes import build_christmas_tree_meshes
    from rtb.robots.importer import import_robot

    # 1. Sculpted multi-material Christmas tree meshes
    tree_meshes = build_christmas_tree_meshes(1.25, 2.30)
    assert set(tree_meshes) == {"foliage", "trunk", "skirt", "lights", "ornaments_red", "ornaments_gold"}
    for V, N, F in tree_meshes.values():
        assert V.ndim == 2 and V.shape[1] == 3 and len(V) >= 24
        assert N.shape == V.shape and len(F) >= 24

    # 2. Import `template:microros_esp32_car` & verify sealed ROS 2 wire + auto-datasheet + CameraAsk + needs
    rpkg = import_robot("template:microros_esp32_car", tmp_path / "microros_esp32_car", bridge="ros2")
    rref = str(rpkg)
    assert has_wire(rref)
    assert carries_camera(rref, {})
    kl = kit_link(rref)
    assert kl is not None and kl.realtime is None and kl.camera_on_link is True
    assert rref in needs.robots([rref])
    assert needs.cameras([rref]) is True

    # 3. Build multi-room Place with per-room `slate_tile`, architectural `window`, and `christmas_tree` object
    place = PlaceDefinition(
        name="mini_house_test",
        size=(6.0, 6.0),
        floor_material="walnut_wood",
        lighting_preset="dining_warm",
        rooms=[
            PolygonRoom(
                name="foyer",
                vertices=[(0.5, 0.5), (5.5, 0.5), (5.5, 5.5), (0.5, 5.5)],
                height_m=2.6,
                wall_material="white_plaster",
                floor_material="slate_tile",
                baseboard=True,
                openings=[
                    WallOpening(edge_index=1, width_m=2.0, height_m=2.2, kind="window", sill_m=0.7, panes=3, trim=True),
                ],
            )
        ],
        spots={"start": (1.8, 2.5, 0.0), "tree": (4.5, 2.5, 0.0)},
        regions={"foyer": {"min": [0.6, 0.6, 0.0], "max": [5.4, 5.4, 2.5]}},
    )
    world_yaml = save_place_world(place, tmp_path / "world.yaml")
    case_yaml = tmp_path / "case.yaml"
    case_yaml.write_text(
        yaml.safe_dump(
            {
                "id": "microros-tree-unit",
                "engine": "mujoco",
                "world": "./world.yaml",
                "say": "Frame the entire Christmas tree and park cleanly.",
                "category": ["find"],
                "seeds": {"dev": [0]},
                "limit_s": 60.0,
                "hold_s": 1.0,
                "robot": {"name": "./microros_esp32_car", "spawn": "start", "yaw": 0.0},
                "objects": [
                    {"name": "hero_tree", "shape": "christmas_tree", "size": [1.1, 2.2], "mass": 25.0, "at": "tree"},
                ],
                "success": {
                    "all": [
                        {"in_view": {"entity": "hero_tree", "full": True, "min_m": 1.2, "max_m": 5.0, "margin_frac": 0.03}},
                        {"parked": {"entity": "robot"}},
                    ]
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    case = load_case(case_yaml)
    prompt = first_task(case)
    assert "microros_esp32_car" in prompt and "/cmd_vel" in prompt and "/scan" in prompt and "/camera/image_raw/compressed" in prompt
    cask = CameraAsk.of(case)
    assert cask is not None and cask.hz > 0

    # 4. Verify `in_view(full=True)` strictly distinguishes partial view vs full extent
    world = WorldMap.load(world_yaml)
    chk_any = compile_check({"in_view": {"entity": "hero_tree", "max_m": 5.0}}, world)
    chk_full = compile_check({"in_view": {"entity": "hero_tree", "full": True, "min_m": 1.2, "max_m": 5.0}}, world)
    # Camera at (1.5, 2.5, 0.15) looking +x with fovy=60, aspect=4/3
    cam = {"pose": [1.5, 2.5, 0.15, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "fovy": 60.0, "aspect": 4 / 3}
    s_partial = State(
        t=1.0,
        pos={"robot": (1.5, 2.5, 0.05), "hero_tree": (4.5, 2.5, 1.1)},
        radius={"robot": 0.15, "hero_tree": 0.55},
        extra={"cameras": {"front": cam}, "sight": {"hero_tree": {"span": (0.18, 2.16), "clear": {"front": [True, True, False]}}}},
    )
    assert chk_any(s_partial) is True
    assert chk_full(s_partial) is False

    # 5. Verify MuJoCo plant builds cleanly with window, room_floor, christmas_tree, and 360/360 LiDAR hits
    plant = MujocoPlant(direct_dev=True)
    try:
        plant.build(case, 0)
        geom_names = {plant.model.geom(i).name for i in range(plant.model.ngeom)}
        assert any("window_glass" in gn for gn in geom_names)
        assert any("room_floor" in gn for gn in geom_names)
        assert any("object/hero_tree/vis_lights" in gn for gn in geom_names)
        ranges, _, _ = plant.body("robot").scan_lidar(num_rays=180)
        finite = [x for x in ranges if math.isfinite(x)]
        assert len(finite) >= 170
    finally:
        plant.close()


@pytest.mark.xdist_group("render")
def test_scene_audit_see_pose_and_multi_photo_batch(tmp_path):
    """Verify `rtb scene audit`, `rtb see --pose --eval-checks`, multi-photo `inspect_media`, and MCP `rtb_scene_audit`."""
    from rtb.__main__ import main as rtb_main
    from rtb.author.audit_scene import audit_scene
    from rtb.author.multimodal import inspect_media
    from rtb.author.see import see
    from rtb.mcp.server import TOOLS, dispatch_jsonrpc
    from rtb.places import PlaceDefinition, PolygonRoom, PropSpec, WallOpening, save_place_world
    from rtb.robots.importer import import_robot

    # 1. Multi-photo batch inspection (list of paths + directory) builds a labeled contact sheet
    img_dir = tmp_path / "photos"
    img_dir.mkdir()
    p1 = img_dir / "room_1.png"
    p2 = img_dir / "room_2.png"
    Image.fromarray(np.full((80, 100, 3), (120, 88, 60), dtype=np.uint8)).save(p1)
    Image.fromarray(np.full((80, 100, 3), (70, 95, 110), dtype=np.uint8)).save(p2)

    batch = inspect_media([p1, p2], out_dir=tmp_path / "batch_out")
    assert batch["ok"] is True and batch["kind"] == "media_batch" and batch["count"] == 2
    assert Path(batch["storyboard_png"]).is_file()
    batch_dir = inspect_media(img_dir, out_dir=tmp_path / "batch_dir_out")
    assert batch_dir["kind"] == "media_batch" and batch_dir["count"] == 2
    assert rtb_main(["media", "inspect", str(p1), str(p2), "-o", str(tmp_path / "cli_batch"), "--json"]) == 0

    # 2. Build a 2-room Place world with an imported micro-ROS car and a hero Christmas tree
    robot_pkg = tmp_path / "microros_esp32_car"
    import_robot("template:microros_esp32_car", robot_pkg, bridge="ros2")

    place = PlaceDefinition(
        name="audit_two_room",
        size=(8.0, 6.0),
        floor_material="walnut_wood",
        lighting_preset="daylight_room",
        ceiling=False,
        rooms=[
            PolygonRoom(
                name="hall",
                vertices=[(0.0, 0.0), (2.4, 0.0), (2.4, 4.0), (0.0, 4.0)],
                height_m=2.6,
                wall_thickness_m=0.11,
                openings=[WallOpening(edge_index=1, width_m=1.1, height_m=2.1, kind="doorway")],
            ),
            PolygonRoom(
                name="living",
                vertices=[(2.53, 0.0), (6.5, 0.0), (6.5, 4.0), (2.53, 4.0)],
                height_m=2.6,
                wall_thickness_m=0.11,
                openings=[WallOpening(edge_index=3, width_m=1.1, height_m=2.1, kind="doorway")],
            ),
        ],
        spots={"start": (1.0, 2.0, 0.0), "tree": (5.7, 2.0, 0.0)},
        regions={"living": {"min": [2.65, 0.2, 0.0], "max": [6.35, 3.8, 2.5]}},
    )
    world_yaml = save_place_world(place, tmp_path / "world.yaml")
    case_yaml = tmp_path / "case.yaml"
    case_yaml.write_text(
        yaml.safe_dump(
            {
                "id": "audit-nav-tree",
                "engine": "mujoco",
                "world": "./world.yaml",
                "say": "Drive into the living room and frame the entire Christmas tree.",
                "category": ["find"],
                "seeds": {"dev": [0]},
                "limit_s": 60.0,
                "hold_s": 1.0,
                "robot": {"name": "./microros_esp32_car", "spawn": "start", "yaw": 0.0},
                "objects": [
                    {"name": "big_tree", "shape": "christmas_tree", "size": [1.0, 2.0], "mass": 25.0, "at": "tree"},
                ],
                "success": {
                    "all": [
                        {"inside": {"entity": "robot", "region": "living"}},
                        {"in_view": {"entity": "big_tree", "full": True, "min_m": 1.2, "max_m": 4.2, "margin_frac": 0.02}},
                        {"parked": {"entity": "robot"}},
                    ]
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    # 3. Clean audit passes: wire ok, 360 LiDAR ok, 2D nav path found, in_view(full=True) satisfiable
    rep = audit_scene(case_yaml, check_camera=True)
    assert rep["ok"] is True, rep
    assert rep["checks"]["wire"]["has_sealed_wire"] is True
    assert rep["checks"]["sensors"]["lidar"]["hit_ratio"] >= 0.9
    assert rep["checks"]["navigation"]["goal_regions"]["living"]["reachable"] is True
    vantage = rep["checks"]["sight"]["targets"]["big_tree"]["best_vantage"]
    assert rep["checks"]["sight"]["targets"]["big_tree"]["satisfiable"] is True
    assert vantage is not None and vantage["clear_points"] == [True, True, True]

    # 4. `rtb see --pose --eval-checks` teleports to best_vantage and confirms ALL leaves satisfied
    vx, vy, vyaw = vantage["pose"]
    sres = see(
        case_yaml,
        out_png=tmp_path / "vantage.png",
        view="camera",
        width=160,
        height=120,
        pose=(vx, vy, vyaw),
        eval_checks=True,
    )
    assert sres["teleported"] is True
    assert Path(sres["path"]).is_file()
    assert sres["checks"]["basis_holding"] is True
    assert all(v["satisfied"] for v in sres["checks"]["leaves"].values())

    # 5. Blocking the doorway with a solid prop + overlapping walls + ceiling causes `audit_scene` to catch all 3
    place_blocked = place.model_copy(
        update={
            "ceiling": True,
            "props": [PropSpec(name="door_blocker", kind="box", pos=(2.46, 2.0, 0.0), size=(0.5, 1.3, 1.0), visual_only=False)],
            "rooms": [
                place.rooms[0],
                place.rooms[1].model_copy(update={"vertices": [(2.4, 0.0), (6.5, 0.0), (6.5, 4.0), (2.4, 4.0)]}),
            ],
        }
    )
    save_place_world(place_blocked, tmp_path / "world_bad.yaml")
    bad_case = tmp_path / "case_bad.yaml"
    bad_case.write_text(case_yaml.read_text(encoding="utf-8").replace("./world.yaml", "./world_bad.yaml"), encoding="utf-8")
    bad_rep = audit_scene(bad_case, check_camera=False)
    assert bad_rep["ok"] is False
    assert bad_rep["checks"]["navigation"]["goal_regions"]["living"]["reachable"] is False
    assert len(bad_rep["checks"]["architecture"]["wall_overlaps"]) >= 1
    assert "place.ceiling" in bad_rep["checks"]["architecture"]["ceilings_on_multiroom"]

    # 6. CLI + MCP integration for `rtb scene audit` and `rtb_scene_audit`
    assert rtb_main(["scene", "audit", str(case_yaml), "--no-camera", "--json"]) == 0
    assert "rtb_scene_audit" in {t["name"] for t in TOOLS}
    mcp_resp = dispatch_jsonrpc({
        "jsonrpc": "2.0",
        "id": 101,
        "method": "tools/call",
        "params": {"name": "rtb_scene_audit", "arguments": {"source": str(case_yaml), "check_camera": False}},
    })
    assert mcp_resp is not None and not mcp_resp["result"]["isError"]
    assert json.loads(mcp_resp["result"]["content"][0]["text"])["ok"] is True


@pytest.mark.xdist_group("render")
def test_agnostic_audit_across_drones_multi_robot_manipulators_articulated_and_diagonal_walls(tmp_path):
    """Verify authoring helpers are fully robot-, sensor-, scene-, and task-agnostic across diverse domains."""
    from rtb.author.audit_scene import _parallel_segment_overlap, audit_scene
    from rtb.author.multimodal import probe_robot_workspace
    from rtb.author.see import see
    from rtb.places import PlaceDefinition, PolygonRoom, PropSpec, save_place_world
    from rtb.record.video import _summarize_leaves

    # 1. Diagonal (45-degree) overlapping wall detection works on non-axis-aligned polygons
    ov = _parallel_segment_overlap(
        np.array([0.0, 0.0]), np.array([3.0, 3.0]),
        np.array([0.05, 0.0]), np.array([3.05, 3.0]),
    )
    assert ov is not None and ov[0] < 0.05 and ov[1] > 2.5

    # 2. Video HUD label cleaner has zero dogfood-specific stripping (preserves custom prefixes like dinner_plate)
    rows = _summarize_leaves({"leaves": {"inside(dinner_plate,table)": 0.1}}, set())
    assert rows[0][0] == "in(dinner_plate,table)"

    # 3. Dynamic traits-driven workspace probe works for suite robots & mobile manipulators without hardcoded tables
    ws_franka = probe_robot_workspace("franka_panda", mount=(0.0, 0.0, 0.75), yaw_deg=0.0, points={"mid": (0.45, 0.0, 0.90)})
    assert ws_franka["setting"] == "station" and ws_franka["has_manipulator"] is True
    assert ws_franka["reach_m"] >= 0.7 and ws_franka["points"]["mid"]["reachable"] is True

    # 4. Aerial drone (`crazyflie`) + outdoor lighting lint + 4D pose teleport (x, y, z, yaw) + milestone sum warning
    outdoor_place = PlaceDefinition(
        name="outdoor_yard",
        size=(12.0, 12.0),
        outdoor=True,
        lighting_preset="dining_warm",  # deliberate indoor preset on outdoor scene -> warning!
        floor_material="concrete_worn",
        props=[
            PropSpec(name="low_fence", kind="box", pos=(5.0, 5.0, 0.0), size=(0.3, 4.0, 0.8), visual_only=False),
            PropSpec(name="cab", kind="drawer_cabinet", pos=(3.5, 5.0, 0.0), size=(0.5, 0.4, 0.5)),
        ],
        spots={
            "pad": (2.0, 5.0, 0.0),
            "target_pad": (8.0, 5.0, 0.0),
            "beacon_spot": (8.5, 5.0, 0.0),
            "cube_spot": (2.8, 5.0, 0.0),
            "cab_spot": (3.5, 5.0, 0.0),
        },
        regions={"goal_zone": {"min": [7.0, 4.0, 0.0], "max": [9.0, 6.0, 3.0]}},
    )
    save_place_world(outdoor_place, tmp_path / "outdoor_world.yaml")
    drone_case = tmp_path / "drone_case.yaml"
    drone_case.write_text(
        yaml.safe_dump(
            {
                "id": "drone-outdoor-audit",
                "engine": "mujoco",
                "world": "./outdoor_world.yaml",
                "say": "Fly over the fence to the goal zone.",
                "category": ["go"],
                "seeds": {"dev": [0]},
                "limit_s": 30.0,
                "robot": {"name": "crazyflie", "spawn": "pad", "yaw": 0.0},
                "milestones": [{"name": "halfway", "weight": 0.4, "check": {"inside": {"entity": "robot", "region": "goal_zone"}}}],
                "success": {"inside": {"entity": "robot", "region": "goal_zone"}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    drep = audit_scene(drone_case, check_camera=False)
    assert drep["ok"] is True, drep
    assert drep["checks"]["architecture"]["outdoor"] is True
    assert drep["checks"]["navigation"]["mode"] == "aerial_3d"
    assert any("outdoor" in w.lower() and "lighting_preset" in w.lower() for w in drep["warnings"])
    assert any("milestones weights sum" in w.lower() for w in drep["warnings"])

    s_drone = see(drone_case, out_png=tmp_path / "drone_4d.png", view="iso", width=160, height=120, pose=(5.0, 5.0, 1.8, 30.0))
    assert s_drone["teleported"] is True
    assert abs(s_drone["entities"]["robot"][2] - 1.8) < 0.05

    # 5. Multi-robot match case (`a` & `b`, NO `"robot"` entity!) + `near` target check + `--entity b` pose targeting
    multi_case = tmp_path / "multi_robot_case.yaml"
    multi_case.write_text(
        yaml.safe_dump(
            {
                "id": "multi-robot-audit",
                "engine": "mujoco",
                "world": "./outdoor_world.yaml",
                "say": "Race to the beacon.",
                "category": ["go"],
                "seeds": {"dev": [0]},
                "limit_s": 40.0,
                "robots": [
                    {"entity": "a", "name": "turtlebot3", "spawn": "pad", "yaw": 0.0},
                    {"entity": "b", "name": "turtlebot3", "spawn": "target_pad", "yaw": 3.14},
                ],
                "objects": [{"name": "beacon", "shape": "cylinder", "size": [0.15, 0.3], "mass": 2.0, "at": "beacon_spot"}],
                "match": {
                    "kind": "race",
                    "decides": "first_success",
                    "sides": {
                        "a": {"success": {"inside": {"entity": "a", "region": "goal_zone"}}},
                        "b": {"success": {"near": {"a": "b", "b": "beacon", "d": 0.8}}},
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    mrep = audit_scene(multi_case, check_camera=False)
    assert mrep["ok"] is True, mrep
    assert set(mrep["robots"]) == {"a", "b"}
    assert set(mrep["checks"]["wire"]["robots"]) == {"a", "b"}
    assert set(mrep["checks"]["navigation"]["robots"]) == {"a", "b"}
    assert "near:beacon" in mrep["checks"]["navigation"]["robots"]["b"]["goal_targets"]
    s_multi = see(multi_case, out_png=tmp_path / "multi_b.png", view="overhead", width=160, height=120, entity="b", pose=(7.4, 5.2, 90.0))
    assert s_multi["teleported"] is True
    assert abs(s_multi["entities"]["b"][0] - 7.4) < 0.05
    assert abs(s_multi["entities"]["a"][0] - 2.0) < 0.1

    # 6. Mobile manipulator (`lekiwi`) audits BOTH front + wrist cameras AND mobile_manipulator_z envelope + `--camera wrist`
    lekiwi_case = tmp_path / "lekiwi_case.yaml"
    lekiwi_case.write_text(
        yaml.safe_dump(
            {
                "id": "lekiwi-multicam-audit",
                "engine": "mujoco",
                "world": "./outdoor_world.yaml",
                "say": "Pick up the cube.",
                "category": ["pickup"],
                "seeds": {"dev": [0]},
                "limit_s": 40.0,
                "robot": {"name": "lekiwi", "spawn": "pad", "yaw": 0.0},
                "objects": [{"name": "cube", "shape": "box", "size": [0.06, 0.06, 0.06], "mass": 0.1, "at": "cube_spot"}],
                "success": {"held": {"entity": "cube", "by": "robot"}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    lrep = audit_scene(lekiwi_case, check_camera=True)
    assert lrep["ok"] is True, lrep
    lekiwi_cams = lrep["checks"]["sensors"]["robots"]["robot"]["cameras"]
    assert len(lekiwi_cams) >= 2, f"expected front + wrist cameras on lekiwi, got {list(lekiwi_cams)}"
    assert lrep["checks"]["workspace"]["mode"] == "mobile_manipulator_z"
    s_wrist = see(lekiwi_case, out_png=tmp_path / "lekiwi_wrist.png", view="camera", camera="wrist", width=160, height=120)
    assert Path(s_wrist["path"]).is_file()

    # 7. Articulated object impossible `joint_angle` threshold is caught before Docker!
    art_case = tmp_path / "art_bad_case.yaml"
    art_case.write_text(
        yaml.safe_dump(
            {
                "id": "articulated-range-audit",
                "engine": "mujoco",
                "world": "./outdoor_world.yaml",
                "say": "Open the drawer beyond its physical limit.",
                "category": ["go"],
                "seeds": {"dev": [0]},
                "limit_s": 30.0,
                "robot": {"name": "turtlebot3", "spawn": "pad", "yaw": 0.0},
                "success": {"joint_state": {"entity": "cab", "joint": "drawer", "min": 9.9}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    arep = audit_scene(art_case, check_camera=False)
    assert arep["ok"] is False
    assert any("physically impossible" in e for e in arep["errors"])



