"""Export a Blender file's look for MuJoCo's renderer (rtb/blender/visual.py builds the visual model from it). Runs
inside Blender:

    blender -b --factory-startup scene.blend --python bl_export.py -- payload.json

Payload: {"out": folder, "link_meshes": optional, true for a library of mesh datablocks with no objects (the baked
people, rtb/blender/people.py), which then get one object each}.

Writes to `out`:
- `geometry.npz`: every rendered mesh, text and curve object, evaluated (modifiers applied) and triangulated, in world
  coordinates, cut into chunks of one root object (a placed model, a wall piece, a pose) and one material. Arrays: V
  (vertices), N (corner normals), UV (corner UVs; zeros where a mesh has none), F, FN (per triangle: indices into V and
  N/UV, each local to its chunk), and C, the chunks' table: (root, material, v0, nv, c0, nc, f0, nf).
- `scene.json`: the roots' and materials' names (C's indices into them), each material's base colour (a constant, in
  Blender's linear RGB, or an image file), roughness, metallic, emission and alpha, and the scene's lights.
Prints the counts after RTB_RESULT.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bl_common import emit, payload  # noqa: E402


def root_of(o) -> str:
    while o.parent is not None:
        o = o.parent
    return o.name


def upstream_image(socket, depth=0):
    """The first image texture feeding a socket, following each node's linked inputs (a glTF's colour may pass a
    multiply or mix node first)."""
    if depth > 8 or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node
    for inp in node.inputs:
        if inp.is_linked and inp.type in ("RGBA", "VECTOR", "VALUE"):
            hit = upstream_image(inp, depth + 1)
            if hit is not None:
                return hit
    return None


def constant(socket, default):
    """A socket's own value when nothing feeds it, else `default`."""
    if socket is None or socket.is_linked:
        return default
    v = socket.default_value
    try:
        return [float(x) for x in v]
    except TypeError:
        return float(v)


def material_info(mat) -> dict:
    """What MuJoCo's renderer can use of a Blender material: base colour or its image, roughness, metallic, emission,
    alpha. Window glass (transparent mixed with gloss, no Principled BSDF) is marked as such."""
    info = {"name": mat.name if mat else "none", "rgba": [0.7, 0.7, 0.7, 1.0], "image": None, "roughness": 0.6,
            "metallic": 0.0, "emission": 0.0, "alpha": 1.0, "kind": "plain"}
    if mat is None or mat.node_tree is None:
        return info
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        if any(n.type == "BSDF_TRANSPARENT" for n in nt.nodes):
            info.update(kind="glass", roughness=0.05)
        return info
    base = bsdf.inputs["Base Color"]
    info["rgba"] = constant(base, [0.7, 0.7, 0.7, 1.0])
    img = upstream_image(base)
    if img is not None and img.image.source == "FILE":
        info.update(kind="textured", image=bpy.path.abspath(img.image.filepath_raw), rgba=[1.0, 1.0, 1.0, 1.0])
    info["roughness"] = constant(bsdf.inputs.get("Roughness"), 0.6)
    info["metallic"] = constant(bsdf.inputs.get("Metallic"), 0.0)
    es = bsdf.inputs.get("Emission Strength")
    info["emission"] = float(es.default_value) if es is not None else 0.0
    info["alpha"] = constant(bsdf.inputs.get("Alpha"), 1.0)
    return info


def link_meshes() -> None:
    """One object for each mesh datablock no object uses (a library of poses), so the depsgraph evaluates it."""
    used = {o.data for o in bpy.context.scene.objects if o.type == "MESH"}
    for me in list(bpy.data.meshes):
        if me not in used:
            bpy.context.scene.collection.objects.link(bpy.data.objects.new(me.name, me))
    bpy.context.view_layer.update()


def mesh_arrays(ob, orig):
    """An evaluated object's triangles in its own frame: (vertices, triangle vertices, triangle corners, triangle
    materials, corner normals, corner UVs, material slots), or None for an empty mesh."""
    me = ob.to_mesh()
    try:
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt == 0:
            return None
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        tv = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", tv)
        tl = np.empty(nt * 3, np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        tm = np.empty(nt, np.int32)
        me.loop_triangles.foreach_get("material_index", tm)
        cn = np.empty(len(me.loops) * 3, np.float32)
        me.corner_normals.foreach_get("vector", cn)
        uv = np.zeros(len(me.loops) * 2, np.float32)
        if me.uv_layers.active is not None:
            me.uv_layers.active.data.foreach_get("uv", uv)
        slots = [s.material for s in orig.material_slots] or [None]
        return co.reshape(-1, 3), tv.reshape(-1, 3), tl.reshape(-1, 3), tm, cn.reshape(-1, 3), uv.reshape(-1, 2), slots
    finally:
        ob.to_mesh_clear()


def export(P: dict) -> dict:
    t0 = time.perf_counter()
    out = Path(P["out"])
    out.mkdir(parents=True, exist_ok=True)
    if P.get("link_meshes"):
        link_meshes()
    deps = bpy.context.evaluated_depsgraph_get()
    roots, root_ix, mats, mat_ix = [], {}, [], {}
    cache = {}  # an evaluated mesh's arrays, by its data (repeated placements share it)
    V, N, UV, F, FN, C = [], [], [], [], [], []
    nv = nc = nf = 0
    for inst in deps.object_instances:
        ob = inst.object
        if ob.type not in ("MESH", "FONT", "CURVE"):
            continue
        orig = ob.original
        if orig.hide_render:
            continue
        key = orig.data.name if orig.type == "MESH" else orig.name
        if key not in cache:
            cache[key] = mesh_arrays(ob, orig)
        if cache[key] is None:
            continue
        co, tv, tl, tm, cn, uv, slots = cache[key]
        mw = np.array(inst.matrix_world, dtype=np.float64)
        rot, pos = mw[:3, :3], mw[:3, 3]
        vw = (co.astype(np.float64) @ rot.T + pos).astype(np.float32)
        nw = cn.astype(np.float64) @ np.linalg.inv(rot)
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
        flip = np.linalg.det(rot) < 0  # a mirrored placement: the triangles' winding turns over
        root = root_of(orig)
        if root not in root_ix:
            root_ix[root] = len(roots)
            roots.append(root)
        for k in np.unique(tm):
            sel = tm == k
            mat = slots[min(int(k), len(slots) - 1)]
            mname = mat.name if mat is not None else "none"
            if mname not in mat_ix:
                mat_ix[mname] = len(mats)
                mats.append(material_info(mat))
            fv, fl = tv[sel], tl[sel]
            if flip:
                fv, fl = fv[:, ::-1], fl[:, ::-1]
            used_v, inv_v = np.unique(fv, return_inverse=True)
            used_c, inv_c = np.unique(fl, return_inverse=True)
            V.append(vw[used_v])
            N.append(nw[used_c].astype(np.float32))
            UV.append(uv[used_c])
            F.append(inv_v.reshape(-1, 3).astype(np.int32))
            FN.append(inv_c.reshape(-1, 3).astype(np.int32))
            C.append((root_ix[root], mat_ix[mname], nv, len(used_v), nc, len(used_c), nf, int(sel.sum())))
            nv, nc, nf = nv + len(used_v), nc + len(used_c), nf + int(sel.sum())
    np.savez(out / "geometry.npz", V=np.concatenate(V), N=np.concatenate(N), UV=np.concatenate(UV),
             F=np.concatenate(F), FN=np.concatenate(FN), C=np.array(C, np.int64))
    lights = [{"name": o.name, "type": o.data.type, "at": list(o.matrix_world.translation),
               "energy": float(o.data.energy), "color": list(o.data.color),
               "size": [float(o.data.size), float(getattr(o.data, "size_y", o.data.size))]}
              for o in bpy.context.scene.objects if o.type == "LIGHT" and not o.hide_render]
    stats = {"chunks": len(C), "vertices": nv, "corners": nc, "triangles": nf, "roots": len(roots),
             "materials": len(mats), "export_s": round(time.perf_counter() - t0, 2)}
    (out / "scene.json").write_text(json.dumps({"roots": roots, "materials": mats, "lights": lights, "stats": stats}),
                                    encoding="utf-8")
    return stats


if __name__ == "__main__":
    emit(export(payload()))
