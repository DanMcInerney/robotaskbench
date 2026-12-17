"""Shared by the bl_*.py scripts, inside Blender's Python: read the payload, print the result, import Poly Haven glTF.

The import convention is the contract between the render scene and MuJoCo's collision (rtb/blender/assets.py):
an asset is imported from its glTF, every part keeps its imported transform, and the whole is shifted so that the
bounding box of its vertices has its bottom centre at the origin. Poly Haven models face -y. A placement
(x, y, z, yaw) then moves that normalised asset; MuJoCo places the asset's collision shapes, stored in the same
normalised frame, the same way.
"""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

RESULT_MARK = "RTB_RESULT "
LONG_PATH = 240  # characters: a Windows path this long is shortened, as Blender cannot open paths past 260


def payload() -> dict:
    path = Path(sys.argv[sys.argv.index("--") + 1])
    return json.loads(path.read_text(encoding="utf-8"))


def emit(result: dict) -> None:
    print(RESULT_MARK + json.dumps(result), flush=True)


def short(p) -> str:
    """The 8.3 short form of an existing path on Windows, only when it is long (Blender cannot open paths past 260
    characters). A short path stays as it is: a scene that records its textures by 8.3 names opens nowhere else (a Linux
    machine sharing the cache)."""
    if sys.platform != "win32" or len(str(Path(p).resolve())) < LONG_PATH:
        return str(p)
    buf = ctypes.create_unicode_buffer(1024)
    n = ctypes.windll.kernel32.GetShortPathNameW("\\\\?\\" + str(Path(p).resolve()), buf, 1024)
    return buf.value.removeprefix("\\\\?\\") if n else str(p)


def world_mesh(meshes):
    """The mesh objects as one triangle mesh in world coordinates: (vertices float32 n x 3, triangles int32 m x 3)."""
    import bpy
    import numpy as np

    depsgraph = bpy.context.evaluated_depsgraph_get()
    verts, tris, base = [], [], 0
    for o in meshes:
        ev = o.evaluated_get(depsgraph)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        v = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", v)
        t = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", t)
        ev.to_mesh_clear()
        m = np.array(o.matrix_world)
        verts.append(v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        tris.append(t.reshape(-1, 3) + base)
        base += len(v) // 3
    return np.concatenate(verts).astype(np.float32), np.concatenate(tris).astype(np.int32)


def import_normalised(gltf: Path, collection):
    """Import a glTF into `collection` under a new empty; children sit with their bbox bottom centre at the empty's
    origin. Returns (empty, mesh objects, (lo, hi) of the bbox before the shift)."""
    import bpy
    from mathutils import Matrix, Vector

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=short(gltf))
    new = [o for o in bpy.data.objects if o not in before]
    group = bpy.data.objects.new(f"A_{gltf.parent.name}", None)
    collection.objects.link(group)
    for o in new:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        collection.objects.link(o)
    bpy.context.view_layer.update()
    meshes = [o for o in new if o.type == "MESH"]
    # The tight box of the world-space vertices. (Transforming each object's bound_box corners gives a loose box for
    # a rotated part, and then MuJoCo's collision, built from the vertices, would sit off the render by centimetres.)
    verts = world_mesh(meshes)[0]
    lo, hi = Vector(verts.min(axis=0).tolist()), Vector(verts.max(axis=0).tolist())
    shift = Matrix.Translation(Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)))
    for o in new:
        if o.parent is None:
            o.matrix_world = shift @ o.matrix_world
            o.parent = group
            o.matrix_parent_inverse = Matrix.Identity(4)
    bpy.context.view_layer.update()
    return group, meshes, (tuple(lo), tuple(hi))
