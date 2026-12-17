"""Inside Blender: import each model with bl_common.import_normalised, save its merged triangle mesh as .npz.

Payload: {"models": [{"id", "gltf", "out", "res"}]}. Each .npz holds `vertices` (float32, n x 3) and `triangles`
(int32, m x 3) in the normalised frame (bbox bottom centre at the origin, z up), `bbox` (the size, float64), `materials`
(count of distinct materials) and `res`. One Blender process handles every model; a model that fails is reported
under "errors" and does not stop the others.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # bl_common sits next to this script

import bl_common  # noqa: E402


def prepare_one(spec: dict) -> dict:
    import bpy
    import numpy as np

    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.data.collections.new("asset")
    bpy.context.scene.collection.children.link(collection)
    _group, meshes, _box = bl_common.import_normalised(Path(spec["gltf"]), collection)
    if not meshes:
        raise RuntimeError("the glTF has no mesh objects")
    verts, tris = bl_common.world_mesh(meshes)
    vlo, vhi = verts.min(axis=0).astype(float), verts.max(axis=0).astype(float)
    bbox = vhi - vlo
    # The convention says: x and y centred on 0, the bottom at z = 0. Report any drift from it.
    drift = float(max(abs(vlo[0] + bbox[0] / 2), abs(vlo[1] + bbox[1] / 2), abs(vlo[2])))
    materials = len({s.material.name for o in meshes for s in o.material_slots if s.material})
    np.savez_compressed(spec["out"], vertices=verts, triangles=tris, bbox=bbox, materials=materials, res=spec["res"])
    return {"bbox": [float(x) for x in bbox], "triangles": int(len(tris)), "materials": materials,
            "meshes": len(meshes), "drift_m": drift}


def main() -> None:
    models = bl_common.payload()["models"]
    t0 = time.perf_counter()
    done, errors = {}, {}
    for spec in models:
        t = time.perf_counter()
        try:
            done[spec["id"]] = prepare_one(spec)
            done[spec["id"]]["seconds"] = round(time.perf_counter() - t, 2)
        except Exception:
            errors[spec["id"]] = traceback.format_exc(limit=6)
    bl_common.emit({"models": done, "errors": errors, "seconds": round(time.perf_counter() - t0, 2)})


main()
