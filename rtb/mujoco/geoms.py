"""What the bodies' geoms look like and where they reach, for a run's record, its pages and a camera's own housing."""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

GLASS_ALPHA = 1.0  # a geom more transparent than this is a pane: it stops no sight and no radio


def colours(m: mujoco.MjModel) -> np.ndarray:
    """Each geom's colour (r, g, b, a): its material's, or its own where it has none."""
    if not m.nmat:
        return m.geom_rgba.copy()
    return np.where(m.geom_matid[:, None] >= 0, m.mat_rgba[np.maximum(m.geom_matid, 0)], m.geom_rgba)


def lowest(m: mujoco.MjModel, d: mujoco.MjData, geoms) -> float:
    """The height of the lowest point of these geoms, each as the box that bounds it in its own frame."""
    up, box = d.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, :], m.geom_aabb[geoms]
    return float(np.min(d.geom_xpos[geoms, 2] + np.einsum("ni,ni->n", up, box[:, :3]) - np.einsum("ni,ni->n", np.abs(up), box[:, 3:])))


class SetDown:
    """Where a robot was set down, within 5 mm of where it settles unpowered: the heights of its body's origin and of its
    lowest point."""

    def __init__(self, m: mujoco.MjModel, d: mujoco.MjData, root: int, bodies: set[int]):
        self.model, self.root = m, root
        self.solid = np.flatnonzero(np.isin(m.geom_bodyid, list(bodies)) & ((m.geom_contype | m.geom_conaffinity) != 0))
        self.origin, self.low = float(d.xpos[root][2]), self.lowest(d)

    def lowest(self, d: mujoco.MjData) -> float:
        return lowest(self.model, d, self.solid) if len(self.solid) else float(d.xpos[self.root][2])

    def dropped(self, d: mujoco.MjData) -> float:
        """How far below that level it is, by the less of the two: a walker that crouches lowers only its origin, and an
        arm that reaches over an edge only its lowest point."""
        down = self.origin - float(d.xpos[self.root][2])
        return down if down <= 0.0 else min(down, self.low - self.lowest(d))


def walkable(m: mujoco.MjModel, d: mujoco.MjData, mounts: list[float]) -> list[int]:
    """A place's geoms that a robot goes on or is bolted to, so that their touch is no bump: its ground's shapes, a low
    platform or deck, and a work surface at the height of a mounted arm's base (`mounts`)."""
    found = []
    for g in range(m.ngeom):
        name, top = m.geom(g).name, float(d.geom_xpos[g][2] + m.geom_size[g][2])
        if (name.startswith(("place/ramp/", "place/stairs/", "place/hfield/", "place/road/")) or name.endswith("/raised_floor")
                or (name.startswith("place/") and name.endswith("/top")
                    and (top <= 0.55 or any(abs(z - top) <= 0.18 for z in mounts)))):
            found.append(g)
    return found


def export_geometry(m: mujoco.MjModel, bodies: list[int]) -> tuple[dict, dict[str, np.ndarray]]:
    """The bodies' visible geoms (groups 0-2, not transparent), `{"bodies", "geoms": [{body, type, size, pos, quat,
    rgba, emission?, mesh?}]}`, and their meshes' arrays, `v<k>` and `f<k>` for mesh `k`."""
    index = {b: i for i, b in enumerate(bodies)}
    geoms, arrays, colour = [], {}, colours(m)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in index or m.geom_group[g] > 2:
            continue
        mat = int(m.geom_matid[g])
        rgba = colour[g].tolist()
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


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Written whole under its name: a reader may be reading another boot's."""
    partial = path.with_name(f"{path.stem}.partial.npz")
    np.savez(partial, **arrays)
    os.replace(partial, path)


_G = mujoco.mjtGeom
_HALF = {_G.mjGEOM_BOX: lambda s: s, _G.mjGEOM_ELLIPSOID: lambda s: s, _G.mjGEOM_SPHERE: lambda s: [s[0]] * 3,
         _G.mjGEOM_CYLINDER: lambda s: [s[0], s[0], s[1]], _G.mjGEOM_CAPSULE: lambda s: [s[0], s[0], s[1] + s[0]]}
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)

PLAN_GROUPS = 3  # the static geoms a plan keeps: groups 0 to 3, the world's visible and collision geoms (5: the ceiling)


def static_plan(m: mujoco.MjModel, d: mujoco.MjData) -> dict:
    """The world's static geoms as the boxes that bound them, but planes and the ceiling: `boxes`, each [cx, cy, hx, hy,
    yaw, z0, z1, colour], the last its index in `colours` ("#rrggbb" or "#rrggbbaa"). `d` is after a forward pass."""
    static = (m.body_weldid[m.geom_bodyid] == 0) & (m.geom_group <= PLAN_GROUPS) & (m.geom_type != _G.mjGEOM_PLANE)
    static &= m.geom_type != _G.mjGEOM_HFIELD
    ids = np.flatnonzero(static)
    rgba = colours(m)[ids]
    keep = rgba[:, 3] > 0.0
    ids, rgba = ids[keep], rgba[keep]
    rot = d.geom_xmat[ids].reshape(-1, 3, 3)
    centre = d.geom_xpos[ids] + np.einsum("nij,nj->ni", rot, m.geom_aabb[ids, :3])
    half = m.geom_aabb[ids, 3:]
    # the extent of its corners up, and its sides turned as its x axis is
    z_half = np.einsum("nj,nj->n", np.abs(rot[:, 2, :]), half)
    yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    palette: dict[str, int] = {}
    boxes = []
    for i in range(len(ids)):
        r, g, b, a = (int(round(255 * float(v))) for v in rgba[i])
        key = f"#{r:02x}{g:02x}{b:02x}" + ("" if a >= 255 else f"{a:02x}")
        boxes.append([round(float(centre[i, 0]), 2), round(float(centre[i, 1]), 2), round(float(half[i, 0]), 2),
                      round(float(half[i, 1]), 2), round(float(yaw[i]), 3), round(float(centre[i, 2] - z_half[i]), 2),
                      round(float(centre[i, 2] + z_half[i]), 2), palette.setdefault(key, len(palette))])
    return {"boxes": boxes, "colours": list(palette)}


def geom_within(m: mujoco.MjModel, d: mujoco.MjData, g: int, point, r: float) -> bool:
    """Whether all of geom `g`, its box's corners or its mesh's vertices, lies within `r` of the world point."""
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
