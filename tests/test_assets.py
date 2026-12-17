"""The asset catalog (worlds/assets.yaml) and the collision files made from it (worlds/assets/<id>.json): one test each
for the catalog with its json, the hulls (small, inside the bounding box, compiled as MuJoCo meshes) and the space under
the furniture they must keep.

These read the committed json files, so they need neither Blender nor the network. The textures and the sky are only
checked when `python -m rtb dev assets` has put them in the cache.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pytest

from rtb.blender import assets

pytestmark = pytest.mark.contract

CATALOG = assets.load_catalog()
MODELS = sorted(CATALOG["models"])
HULL_MODELS = [i for i in MODELS if CATALOG["models"][i]["collision"] == "hulls"]


def load(asset_id: str) -> dict:
    path = assets.OUT_DIR / f"{asset_id}.json"
    assert path.exists(), f"{path.name} is missing: run `python -m rtb dev assets`"
    return json.loads(path.read_text(encoding="utf-8"))


def hull_model(doc: dict):
    """The hulls as mesh geoms of one body, the way a world builder would add them: vertices only, MuJoCo takes the
    convex hull."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="asset")
    for k, hull in enumerate(doc["collision"]["hulls"]):
        spec.add_mesh(name=f"h{k}", uservert=np.array(hull, float).ravel())
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"h{k}")
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def test_the_catalog_is_valid_and_every_models_json_matches_it():
    assert MODELS and CATALOG["textures"] and CATALOG["hdris"]
    ids = [i for kind in assets.KINDS for i in CATALOG[kind]]
    assert len(ids) == len(set(ids))
    assert HULL_MODELS
    stray = sorted(p.stem for p in assets.OUT_DIR.glob("*.json") if p.stem not in CATALOG["models"])
    assert not stray, f"worlds/assets/ has json for ids that are not in the catalog: {stray}"
    for asset_id, spec in CATALOG["models"].items():
        assert spec["collision"] in assets.MODES and spec["res"] in ("1k", "2k"), asset_id
        doc = load(asset_id)
        assert doc["id"] == asset_id and doc["source"] == "polyhaven" and doc["license"] == "CC0", asset_id
        assert doc["res"] == spec["res"] and doc["collision"]["mode"] == spec["collision"], asset_id
        assert doc["triangles"] > 0 and len(doc["bbox"]) == 3 and all(x > 0 for x in doc["bbox"]), asset_id
        assert ("hulls" in doc["collision"]) == (spec["collision"] == "hulls"), asset_id


def test_hulls_are_small_inside_the_bbox_and_compile_as_mujoco_meshes():
    for asset_id in HULL_MODELS:
        doc = load(asset_id)
        hulls = [np.array(h, float) for h in doc["collision"]["hulls"]]
        half = np.array(doc["bbox"]) / 2
        lo, hi = np.array([-half[0], -half[1], 0.0]) - 0.01, np.array([half[0], half[1], 2 * half[2]]) + 0.01
        assert 1 <= len(hulls) <= assets.MAX_HULLS, asset_id
        for v in hulls:
            assert v.shape[1] == 3 and assets.MIN_HULL_SIZE <= (v.max(0) - v.min(0)).max(), asset_id
            assert 4 <= len(v) <= assets.MAX_VERTS, asset_id
            assert (v >= lo).all() and (v <= hi).all(), f"{asset_id}: a hull vertex lies outside the bounding box"
        # Together the hulls span the model, so the frame is the normalised one and not shifted.
        allv = np.concatenate(hulls)
        assert np.allclose(allv.min(0), [-half[0], -half[1], 0.0], atol=0.03), asset_id
        assert np.allclose(allv.max(0), [half[0], half[1], 2 * half[2]], atol=0.03), asset_id
        model, data = hull_model(doc)
        assert model.ngeom == len(hulls), asset_id
        # Every geom's centre lies inside the bounding box: the vertices were not reordered or moved by the compile.
        assert (np.abs(data.geom_xpos[:, :2]) <= half[:2] + 0.01).all(), asset_id
        assert (data.geom_xpos[:, 2] >= -0.01).all() and (data.geom_xpos[:, 2] <= 2 * half[2] + 0.01).all(), asset_id


# The space under and between the legs, which the hulls must keep: {id: [(axis, height in m)]}. A robot 8 cm wide must
# get through along the axis at that height. Each gap was checked with rays against the model's own triangles, and the
# heights sit 2-4 cm under what the mesh offers (the hulls lose 2 cm at most, 8 cm under a table's top).
# GothicBed_01 and side_table_01 are not listed: their feet are 4 cm high and a 4 cm plinth.
UNDER_GAPS = {
    "Sofa_01": [("x", 0.08), ("y", 0.08)],
    "ArmChair_01": [("x", 0.14), ("y", 0.14)],
    "modern_coffee_table_01": [("x", 0.20)],
    "dining_table": [("x", 0.50), ("y", 0.50)],
    "dining_chair_02": [("y", 0.20)],
    "bar_chair_round_01": [("x", 0.10), ("y", 0.10)],
    "metal_office_desk": [("x", 0.10), ("y", 0.10)],
    "SchoolChair_01": [("y", 0.30)],
    "painted_wooden_bench": [("x", 0.10), ("y", 0.10)],
    "ClassicConsole_01": [("x", 0.40), ("y", 0.40)],
    "painted_wooden_stool": [("x", 0.08), ("y", 0.08)],
}


def has_corridor(model, data, bbox, axis: str, z: float, width: float = 0.08, pitch: float = 0.01) -> bool:
    """Is there a free line along `axis` through the bounding box at height z, with `width` of free lines beside it?"""
    a = "xy".index(axis)
    half = np.array(bbox) / 2
    free = []
    for lateral in np.arange(-half[1 - a], half[1 - a] + 1e-9, pitch):
        start, direction = np.zeros(3), np.zeros(3)
        start[a], start[1 - a], start[2], direction[a] = -half[a] - 0.2, lateral, z, 1.0
        free.append(mujoco.mj_ray(model, data, start, direction, None, 1, -1, np.zeros(1, np.int32)) < 0)
    n = round(width / pitch) + 1
    return any(all(free[i:i + n]) for i in range(len(free) - n + 1))


def test_hulls_keep_the_space_under_the_furniture():
    for asset_id in (i for i in sorted(UNDER_GAPS) if i in HULL_MODELS):
        doc = load(asset_id)
        model, data = hull_model(doc)
        for axis, z in UNDER_GAPS[asset_id]:
            assert has_corridor(model, data, doc["bbox"], axis, z), (
                f"{asset_id}: the hulls close the gap along {axis} at z={z} m")


def test_textures_and_sky_in_the_cache_are_complete():
    for kind in ("textures", "hdris"):
        present, missing = [], []
        for asset_id, res in CATALOG[kind].items():
            d = assets.asset_dir(kind, asset_id)
            (present if (d / "manifest.json").exists() else missing).append((asset_id, res))
        if not present:
            continue  # nothing downloaded yet: `python -m rtb dev assets` fetches them
        assert not missing, f"{kind} not downloaded: {[i for i, _ in missing]}"
        for asset_id, res in present:
            d = assets.asset_dir(kind, asset_id)
            assert assets._complete(d, res), f"{asset_id}: the download is incomplete or at another resolution"
            names = [p.name for p in d.iterdir() if p.suffix != ".json"]
            if kind == "hdris":
                assert any(n.endswith(".hdr") for n in names)
            else:
                for part in ("_nor_gl_", "_rough_"):
                    assert any(part in n for n in names), f"{asset_id}: no {part.strip('_')} map"
                assert any("_diff_" in n or "_col_" in n for n in names), f"{asset_id}: no colour map"
