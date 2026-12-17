"""Tests for Phase 5.1–5.3: unified MjSpec Place compiler, articulated objects, catalog & local mesh importer."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mujoco
import numpy as np

from rtb.core.case import Case
from rtb.core.checks import compile_check as build_check
from rtb.core.world import WorldMap
from rtb.mujoco.plant import MujocoPlant
from rtb.objects import default_catalog, import_object
from rtb.places import (
    HeightfieldSpec,
    PlaceDefinition,
    PolygonRoom,
    PropSpec,
    RampSpec,
    RandomizeSpec,
    RoadSegment,
    StairsSpec,
    SurfaceSpec,
    WallOpening,
    WindSpec,
    arm_reach_envelope,
    save_place_world,
)


def _write_unit_cube_obj(path: Path) -> Path:
    path.write_text(
        "v 0 0 0\nv 0.08 0 0\nv 0.08 0.06 0\nv 0 0.06 0\n"
        "v 0 0 0.10\nv 0.08 0 0.10\nv 0.08 0.06 0.10\nv 0 0.06 0.10\n"
        "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n",
        encoding="utf-8",
    )
    return path


def _write_tetra_glb(path: Path) -> Path:
    verts = np.array([[0, 0, 0], [0.06, 0, 0], [0, 0.06, 0], [0, 0, 0.08]], dtype=np.float32)
    indices = np.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3], dtype=np.uint16)
    vbytes = verts.tobytes()
    ibytes = indices.tobytes()
    bin_blob = vbytes + ibytes
    while len(bin_blob) % 4:
        bin_blob += b"\x00"
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(vbytes)},
            {"buffer": 0, "byteOffset": len(vbytes), "byteLength": len(ibytes)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    jbytes = json.dumps(gltf).encode("utf-8")
    while len(jbytes) % 4:
        jbytes += b" "
    total = 12 + 8 + len(jbytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total)
    jchunk = struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes
    bchunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.write_bytes(header + jchunk + bchunk)
    return path


def test_unified_place_polygon_ramp_stairs_hfield_wind_randomization(tmp_path: Path):
    """Unified Place compiles non-orthogonal polygon rooms, ramps, stairs, heightfields, wind & per-seed jitter."""
    place = PlaceDefinition(
        name="hex_lab",
        size=(14.0, 12.0),
        rooms=[
            PolygonRoom(
                name="atrium",
                vertices=[(1.0, 1.0), (6.0, 1.0), (7.5, 4.0), (5.5, 7.0), (1.0, 6.0)],
                openings=[WallOpening(edge_index=1, width_m=1.4, name="east_gate")],
            ),
        ],
        ramps=[RampSpec(name="loader_ramp", start=(8.0, 2.0), end=(11.0, 2.0), z0=0.0, z1=0.35)],
        stairs=[StairsSpec(name="side_stairs", start=(8.0, 5.0), end=(10.5, 5.0), z0=0.0, z1=0.45, steps=4)],
        heightfields=[
            HeightfieldSpec(
                name="mound",
                pos=(11.0, 9.0, 0.0),
                size_xy=(3.0, 3.0),
                max_z=0.3,
                heights=[[0.0, 0.2, 0.0], [0.2, 1.0, 0.2], [0.0, 0.2, 0.0]],
            )
        ],
        roads=[RoadSegment(name="drive", points=[(1.0, 9.5), (8.0, 9.5)], width_m=2.5, curb_height_m=0.1)],
        surfaces=[SurfaceSpec(name="bench", pos=(3.0, 3.5, 0.78), size=(1.1, 0.65, 0.04), tray_pos=(0.3, 0.0))],
        props=[
            PropSpec(name="crate", kind="box", pos=(4.2, 2.5, 0.0), size=(0.3, 0.3, 0.3), movable=True),
            PropSpec(name="cabinet", kind="drawer_cabinet", pos=(2.0, 4.5, 0.0), size=(0.45, 0.55, 0.65)),
            PropSpec(name="trash_bin", kind="lidded_bin", pos=(4.5, 4.8, 0.0), size=(0.35, 0.35, 0.42)),
            PropSpec(name="alarm_btn", kind="push_button", pos=(3.0, 3.5, 0.78), size=(0.12, 0.12, 0.08)),
        ],
        wind=WindSpec(velocity_mps=(2.5, -0.5, 0.0)),
        randomize=RandomizeSpec(prop_xy_m=0.08, wind_jitter_mps=0.4),
    )
    world_yaml = save_place_world(place, tmp_path / "hex_lab.yaml")
    wm = WorldMap.load(world_yaml)
    assert "atrium" in wm.spots and "east_gate" in wm.spots
    assert "loader_ramp_start" in wm.spots and "loader_ramp_end" in wm.spots
    assert "bench_tray" in wm.regions and "cabinet_front" in wm.spots
    assert wm.graph.has_edge("atrium", "east_gate")
    assert wm.graph.has_edge("loader_ramp_start", "loader_ramp_end")

    # Arm reachability helper
    reach = arm_reach_envelope((3.0, 3.5, 0.78), points={"near": (3.25, 3.5, 0.78), "far": (5.0, 5.0, 0.78)})
    assert reach == {"near": True, "far": False}

    # Build live in MujocoPlant with two seeds -> verify per-seed wind/prop randomization & articulated joints
    case = Case.model_validate({
        "id": "hex-test",
        "engine": "mujoco",
        "world": str(world_yaml),
        "say": "Verify unified place.",
        "category": ["go"],
        "seeds": {"dev": [0, 1]},
        "limit_s": 5.0,
        "robot": {"name": "crazyflie", "spawn": "atrium"},
        "success": {"joint_state": {"entity": "cabinet", "joint": "drawer", "min": 0.12}},
    })
    p0 = MujocoPlant(render=False)
    p1 = MujocoPlant(render=False)
    try:
        p0.reset(case, seed=0)
        p1.reset(case, seed=1)
        assert p0.model.nhfield == 1
        assert abs(float(p0.model.opt.wind[0]) - float(p1.model.opt.wind[0])) > 1e-4
        truth0 = p0.truth()
        assert "cabinet" in truth0.extra["objects"]
        assert "drawer" in truth0.extra["objects"]["cabinet"]["joints"]
        assert "lid" in truth0.extra["objects"]["trash_bin"]["joints"]
        assert "press" in truth0.extra["objects"]["alarm_btn"]["joints"]
        assert "cabinet/handle" in truth0.pos

        # Check STL margin evaluation directly on live articulated drawer joint!
        chk = build_check(case.success, wm)
        assert chk(truth0) is False
        assert chk.margin(truth0) < 0.0

        # Physically slide the drawer open via MuJoCo qpos/step and confirm check flips to True with positive margin
        qadr = p0.articulated_joints["cabinet"]["drawer"]
        p0.data.qpos[qadr] = 0.18
        mujoco.mj_forward(p0.model, p0.data)
        truth_open = p0.truth()
        assert chk(truth_open) is True
        assert chk.margin(truth_open) > 0.04
    finally:
        p0.close()
        p1.close()


def test_local_mesh_importer_obj_glb_and_catalog(tmp_path: Path):
    """Local OBJ & GLB meshes import cleanly with zero Blender into compilable MuJoCo object packages."""
    obj_src = _write_unit_cube_obj(tmp_path / "mug.obj")
    imported_obj = import_object(obj_src, tmp_path / "pkg_obj", mass_kg=0.18, target_height_m=0.09)
    assert abs(imported_obj.size_xyz[2] - 0.09) < 1e-4
    assert imported_obj.grasp_candidates and "graspable" in imported_obj.affordances
    m_obj = mujoco.MjModel.from_xml_path(str(imported_obj.package_dir / "model.xml"))
    assert m_obj.nmesh == 1

    glb_src = _write_tetra_glb(tmp_path / "prism.glb")
    imported_glb = import_object(glb_src, tmp_path / "pkg_glb", mass_kg=0.12)
    assert imported_glb.face_count == 4
    m_glb = mujoco.MjModel.from_xml_path(str(imported_glb.package_dir / "model.xml"))
    assert m_glb.nmesh == 1

    # Catalog affordances + local content-addressed staging
    cat = default_catalog(tmp_path / "cache")
    openables = {e.id for e in cat.list(affordance="openable")}
    assert {"drawer_cabinet", "lidded_bin", "hinged_door", "lever_switch"}.issubset(openables)
    staged = cat.stage_file("gso_ceramic_mug", glb_src)
    assert cat.resolve_cached("gso_ceramic_mug") == staged
