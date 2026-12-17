"""The bodies' visible geoms and poses, for the renderer that draws them.

The cameras (rtb/render/camera.py) draw the robots' links and the loose objects, which are not part of the world's
visual model: a robot's camera its own when it can see itself (an arm's gripper) and the others, and the
spectators' cameras all. `export_geometry` gives the geoms and their meshes once, for the camera's part in its
renderer to copy (rtb/render/part.py), and a run's record keeps them (`write_npz`); `body_poses` gives the poses to
place them each frame, in the same body order. `static_plan` is the world itself drawn lightly, a box for each static
geom, for a run's record (rtb/record/poses.py).
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import mujoco
import numpy as np


def export_geometry(m: mujoco.MjModel, bodies: list[int], leave_out=frozenset()) -> tuple[dict, dict[str, np.ndarray]]:
    """The bodies' visible geoms (groups 0-2, not transparent) but `leave_out`'s for a camera: ({"bodies", "geoms":
    [{body, type, size, pos, quat, rgba, emission?, mesh?}]}, bodies in the given order, `emission` only for a geom
    whose material glows (the Crazyflie's marker); and their meshes' arrays, `v<k>` and `f<k>` for mesh `k`)."""
    index = {b: i for i, b in enumerate(bodies)}
    geoms, arrays = [], {}
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in index or m.geom_group[g] > 2 or g in leave_out:
            continue
        mat = int(m.geom_matid[g])
        rgba = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()
        if rgba[3] <= 0.0:
            continue
        row = {"gid": g, "body": index[b], "type": int(m.geom_type[g]), "size": m.geom_size[g].tolist(),
               "pos": m.geom_pos[g].tolist(), "quat": m.geom_quat[g].tolist(), "rgba": rgba}
        if mat >= 0:
            if float(m.mat_emission[mat]) > 0.0:
                row["emission"] = float(m.mat_emission[mat])
            if hasattr(m, "mat_roughness") and float(m.mat_roughness[mat]) >= 0.0:
                row["roughness"] = float(m.mat_roughness[mat])
            if hasattr(m, "mat_metallic") and float(m.mat_metallic[mat]) >= 0.0:
                row["metallic"] = float(m.mat_metallic[mat])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = int(m.geom_dataid[g])
            row["mesh"] = k
            if f"v{k}" not in arrays:
                va, vn = m.mesh_vertadr[k], m.mesh_vertnum[k]
                fa, fn = m.mesh_faceadr[k], m.mesh_facenum[k]
                arrays[f"v{k}"] = m.mesh_vert[va:va + vn].astype(np.float32)
                arrays[f"f{k}"] = m.mesh_face[fa:fa + fn].astype(np.int32)
        geoms.append(row)
    return {"bodies": len(bodies), "geoms": geoms}, arrays


def npz_bytes(arrays: dict[str, np.ndarray]) -> bytes:
    """Meshes' arrays as an `.npz` file's bytes: what a camera sends its renderer."""
    out = io.BytesIO()
    np.savez(out, **arrays)
    return out.getvalue()


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Meshes' arrays written to `path`, whole under its name: a reader may be reading another boot's."""
    partial = path.with_name(f"{path.stem}.partial.npz")
    np.savez(partial, **arrays)
    os.replace(partial, path)


_G = mujoco.mjtGeom
_HALF = {_G.mjGEOM_BOX: lambda s: s, _G.mjGEOM_ELLIPSOID: lambda s: s, _G.mjGEOM_SPHERE: lambda s: [s[0]] * 3,
         _G.mjGEOM_CYLINDER: lambda s: [s[0], s[0], s[1]], _G.mjGEOM_CAPSULE: lambda s: [s[0], s[0], s[1] + s[0]]}
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)

PLAN_GROUPS = 3  # the static geoms a plan keeps: groups 0 to 3, the world's visible and collision geoms (5: the ceiling)


def static_plan(m: mujoco.MjModel, d: mujoco.MjData) -> dict:
    """The world's static geoms drawn lightly, each as the box that bounds it in its own frame (a mesh's too), for a
    view from outside (rtb/record/watch.py): `boxes`, each [cx, cy, hx, hy, yaw, z0, z1, colour], its footprint's
    centre, half sides and turn about z, its bottom and top, and its colour's index in `colours` ("#rrggbb" with its
    alpha as "#rrggbbaa" where it is not opaque). Planes (the floor) and the invisible ceiling are left out. `d` is
    after a forward pass, which places the geoms."""
    static = (m.body_weldid[m.geom_bodyid] == 0) & (m.geom_group <= PLAN_GROUPS) & (m.geom_type != _G.mjGEOM_PLANE)
    static &= m.geom_type != _G.mjGEOM_HFIELD
    ids = np.flatnonzero(static)
    mat = m.geom_matid[ids]
    rgba = np.where((mat >= 0)[:, None], m.mat_rgba[np.maximum(mat, 0)], m.geom_rgba[ids])
    keep = rgba[:, 3] > 0.0
    ids, rgba = ids[keep], rgba[keep]
    rot = d.geom_xmat[ids].reshape(-1, 3, 3)
    centre = d.geom_xpos[ids] + np.einsum("nij,nj->ni", rot, m.geom_aabb[ids, :3])
    half = m.geom_aabb[ids, 3:]
    # the box's height and its footprint: the extent of its corners up, and its sides turned as its x axis is
    z_half = np.einsum("nj,nj->n", np.abs(rot[:, 2, :]), half)
    yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    colours: dict[str, int] = {}
    boxes = []
    for i in range(len(ids)):
        r, g, b, a = (int(round(255 * float(v))) for v in rgba[i])
        key = f"#{r:02x}{g:02x}{b:02x}" + ("" if a >= 255 else f"{a:02x}")
        boxes.append([round(float(centre[i, 0]), 2), round(float(centre[i, 1]), 2), round(float(half[i, 0]), 2),
                      round(float(half[i, 1]), 2), round(float(yaw[i]), 3), round(float(centre[i, 2] - z_half[i]), 2),
                      round(float(centre[i, 2] + z_half[i]), 2), colours.setdefault(key, len(colours))])
    return {"boxes": boxes, "colours": list(colours)}


def geom_within(m: mujoco.MjModel, d: mujoco.MjData, g: int, point, r: float) -> bool:
    """Whether all of geom `g` lies within `r` of the world point: its bounding box's corners or its mesh's
    vertices."""
    t = int(m.geom_type[g])
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = int(m.geom_dataid[g])
        pts = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    elif t in _HALF:
        pts = _CORNERS * np.asarray(_HALF[t](m.geom_size[g]), float)
    else:  # a plane or a height field
        return False
    world = d.geom_xpos[g] + pts @ d.geom_xmat[g].reshape(3, 3).T
    return bool(np.all(np.linalg.norm(world - np.asarray(point, float), axis=1) <= r))


def body_poses(data: mujoco.MjData, bodies: list[int]) -> list[list[float]]:
    """[x, y, z, r00..r22] (row-major) of each body."""
    return [[*data.xpos[b].tolist(), *data.xmat[b].tolist()] for b in bodies]
