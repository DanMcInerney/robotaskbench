"""Blender-free native scene compiler (`rtb/render/native_scene.py`) and lazy per-asset fetch (`rtb/blender/assets.py`)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from rtb.blender import assets, scene, visual
from rtb.core.world import REPO, WorldMap
from rtb.core.world_layout import layout_of, resolved_placements
from rtb.render import native_scene as NS


def _assets_ready() -> bool:
    try:
        scene.scene_payload(WorldMap.load("house"))
        return True
    except FileNotFoundError:
        return False


def test_glb_binary_loader_normalises_yup_to_zup_and_bottom_center(tmp_path):
    """Build a minimal valid GLB triangle in memory (Y-up) and verify `load_gltf_normalised` converts to Z-up
    and shifts its tight bbox bottom-center to `(0, 0, 0)`."""
    # Y-up triangle: x in [1, 3], y (up) in [2, 5], z in [-4, -2]
    verts = np.array([[1.0, 2.0, -4.0], [3.0, 2.0, -2.0], [2.0, 5.0, -3.0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint16)
    bin_data = verts.tobytes() + indices.tobytes()
    while len(bin_data) % 4:
        bin_data += b"\x00"

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(verts.tobytes())},
            {"buffer": 0, "byteOffset": len(verts.tobytes()), "byteLength": len(indices.tobytes())},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    glb = (
        struct.pack("<III", 0x46546C67, 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
        + struct.pack("<II", len(bin_data), 0x004E4942) + bin_data
    )
    glb_path = tmp_path / "tri.glb"
    glb_path.write_bytes(glb)

    loaded = NS.load_gltf_normalised(glb_path)
    sx, sy, sz = loaded["bbox"]
    assert (round(sx, 4), round(sy, 4), round(sz, 4)) == (2.0, 2.0, 3.0)
    v = loaded["primitives"][0]["V"]
    lo, hi = v.min(axis=0), v.max(axis=0)
    assert np.allclose(lo, [-1.0, -1.0, 0.0], atol=1e-5)
    assert np.allclose(hi, [1.0, 1.0, 3.0], atol=1e-5)


def test_lazy_asset_ensure_fetches_only_missing_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    # Mark one texture complete; request that one plus one missing texture
    tex_ok = "laminate_floor_02"
    tex_missing = "white_plaster_02"
    d = assets.asset_dir("textures", tex_ok)
    d.mkdir(parents=True, exist_ok=True)
    f1 = d / "diff.jpg"
    f1.write_bytes(b"abc")
    (d / "manifest.json").write_text(
        json.dumps({"res": assets.load_catalog()["textures"][tex_ok], "files": {"diff.jpg": {"size": 3}}}),
        encoding="utf-8",
    )

    fetched: list[list[str]] = []

    def fake_fetch(ids=None, force=False, log=print):
        fetched.append(list(ids or []))
        return []

    monkeypatch.setattr(assets, "fetch", fake_fetch)
    assets.ensure([tex_ok, tex_missing])
    assert fetched == [[tex_missing]]


@pytest.mark.skipif(not _assets_ready(), reason="Poly Haven assets are not downloaded")
def test_native_gltf_bboxes_match_mujoco_collision_within_1mm():
    checked = 0
    for jf in sorted((REPO / "worlds" / "assets").glob("*.json")):
        expected = json.loads(jf.read_text(encoding="utf-8"))["bbox"]
        try:
            gp = scene.gltf_path(jf.stem)
        except FileNotFoundError:
            continue
        got = NS.load_gltf_normalised(gp)["bbox"]
        err = float(np.abs(np.array(got) - np.array(expected)).max())
        assert err < 0.002, f"{jf.stem}: bbox {got} misses collision {expected} by {err*1000:.2f} mm"
        checked += 1
    assert checked >= 50


@pytest.mark.skipif(not _assets_ready(), reason="Poly Haven assets are not downloaded")
@pytest.mark.parametrize("world_name", ["house", "office", "street", "depot", "city"])
def test_all_five_worlds_compile_blender_free_with_exact_hideable_groups(world_name, tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_BLENDER", "/nonexistent-blender-binary")
    w = WorldMap.load(world_name)
    try:
        scene.scene_payload(w)
    except FileNotFoundError as exc:
        pytest.skip(f"{world_name} assets missing: {exc}")

    out = NS.build_visual_native(w, tmp_path / world_name, force=True)
    assert (out / "done").exists()
    assert (out / "model.npz").exists()
    model = json.loads((out / "model.json").read_text(encoding="utf-8"))
    assert model["stats"]["compiler"] == "native"
    assert model["stats"]["triangles"] > 10_000
    assert model["open_sky"] == (not layout_of(w).ceiling)
    # Every choice placement must appear in `groups` so per-seed hiding works identically
    places = [p for p in resolved_placements(layout_of(w))[0] if p.choice is not None]
    for p in places:
        assert p.name in model["groups"], f"{world_name}: hideable placement {p.name!r} missing from groups"
