"""Worlds made for the renderer's tests, drawn on the CPU (Mesa's llvmpipe), which every machine has: visual models in
the render cache's form (rtb/blender/visual.py's files: model.npz, model.json and `done`), robots' drawn geometry as
rtb/mujoco/geoms.py exports it, and poses. No Blender, no downloaded assets.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

WINDOW = [{"width": 160, "height": 120, "fovy": 60.0}]  # a camera's one view


def software_or_skip() -> None:
    """Skip where EGL shows no software device here (no Mesa), or no EGL at all."""
    from rtb.render import gl

    try:
        devices = gl.egl_devices()
    except Exception as e:  # noqa: BLE001 (no EGL here: a host whose OpenGL is GLFW's)
        pytest.skip(f"no EGL here: {e}")
    if not any(d["software"] for d in devices):
        pytest.skip("EGL shows no software device here: Mesa's llvmpipe is not installed")


def box_mesh(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """A closed box: its 8 corners and 12 triangles."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    F = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], np.int32)
    return V, F


def floor_mesh(half: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """A flat floor `2 half` metres square, of `step`-metre squares."""
    xs = np.arange(-half, half + step / 2, step)
    k = len(xs)
    V = np.array([[x, y, 0.0] for x in xs for y in xs], np.float32)
    F = []
    for i in range(k - 1):
        for j in range(k - 1):
            a, b, c, d = i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1
            F += [(a, b, c), (a, c, d)]
    return V, np.array(F, np.int32)


def sphere(radius: float, splits: int) -> tuple[np.ndarray, np.ndarray]:
    """A sphere of 20 x 4**splits triangles: an icosahedron split `splits` times, pushed out to the radius."""
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1),
         (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(splits):
        mid, out = {}, []

        def half(a, b):
            if (a, b) not in mid:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                mid[(a, b)] = mid[(b, a)] = len(V) - 1
            return mid[(a, b)]

        for a, b, c in F:
            ab, bc, ca = half(a, b), half(b, c), half(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = out
    return (np.array(V) * radius).astype(np.float32), np.array(F, np.int32)


def write(folder: Path, meshes, *, sky: bool, groups: list[str] | None = None) -> Path:
    """A visual model of `meshes`, [(V, F, N)], in `folder`: N a normal for each face corner, or None for each face's
    own; the first mesh grey, the rest red; each mesh an object of its own (`groups` their names, or all `world`); a
    ceiling lamp, or the sun under an open sky. Built, as the render cache has it (`done`)."""
    folder.mkdir(parents=True, exist_ok=True)
    Vs, Ns, UVs, Fs, FCs, rows = [], [], [], [], [], []
    v0 = c0 = f0 = 0
    for m, (V, F, N) in enumerate(meshes):
        FC = np.arange(3 * len(F), dtype=np.int32).reshape(-1, 3)
        if N is None:
            e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
            n = np.cross(e1, e2)
            N = np.repeat(n / np.linalg.norm(n, axis=1, keepdims=True), 3, 0)
        Vs.append(V), Ns.append(N), UVs.append(np.zeros((3 * len(F), 2), np.float32))
        Fs.append(F), FCs.append(FC)
        rows.append((m if groups else 0, min(m, 1), v0, len(V), c0, 3 * len(F), f0, len(F)))
        v0, c0, f0 = v0 + len(V), c0 + 3 * len(F), f0 + len(F)
    np.savez(folder / "model.npz", V=np.concatenate(Vs), N=np.concatenate(Ns).astype(np.float32),
             UV=np.concatenate(UVs), F=np.concatenate(Fs), FC=np.concatenate(FCs), M=np.array(rows, np.int64))
    material = {"kind": "solid", "roughness": 0.6, "metallic": 0.0, "emission": 0.0}
    info = {"groups": groups or ["world"], "open_sky": sky,
            "materials": [{**material, "rgba": [0.7, 0.7, 0.7, 1.0]}, {**material, "rgba": [0.8, 0.3, 0.2, 1.0]}],
            "lights": [] if sky else [{"name": "lamp", "at": [2.5, 0.0, 3.0], "energy": 1260.0,
                                       "color": [1.0, 1.0, 1.0]}]}
    (folder / "model.json").write_text(json.dumps(info))
    (folder / "done").write_text("")
    return folder


def floor_and_box(folder: Path, *, sky: bool) -> Path:
    """A floor 20 m square of 0.5 m squares (3,200 triangles, cut into 2 m pieces) and a box out of a camera's view
    at `looking((0, 0, 1.2), 35)`, standing between it and a lamp behind it (or the sun) so its shadow falls in front
    of the camera."""
    meshes = [floor_mesh(10.0, 0.5), box_mesh((1.2, -0.5, 1.6), (1.6, 0.5, 2.2)) if not sky
              else box_mesh((2.0, -1.5, 0.0), (4.0, 1.5, 20.0))]
    return write(folder, [(V, F, None) for V, F in meshes], sky=sky)


def drawn(parts) -> tuple[dict, bytes]:
    """A robot's drawn geometry as rtb/mujoco/geoms.py's `export_geometry` gives it, and its meshes as `.npz` bytes:
    each of `parts` a body with one geom, a mesh (a tuple (V, F)) or a box (a list of its half sides)."""
    import mujoco

    arrays, geoms = {}, []
    for body, part in enumerate(parts):
        row = {"body": body, "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0], "rgba": [0.9, 0.75, 0.1, 1.0]}
        if isinstance(part, tuple):
            arrays[f"v{body}"], arrays[f"f{body}"] = part
            row.update(type=int(mujoco.mjtGeom.mjGEOM_MESH), size=[0.0, 0.0, 0.0], mesh=body)
        else:
            row.update(type=int(mujoco.mjtGeom.mjGEOM_BOX), size=list(part))
        geoms.append(row)
    out = io.BytesIO()
    np.savez(out, **arrays)
    return {"bodies": len(parts), "geoms": geoms}, out.getvalue()


def at(x: float, y: float, z: float, yaw_deg: float = 0.0) -> list[float]:
    """A drawn body's pose, turned `yaw_deg` about the vertical: [x, y, z, r00..r22]."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return [x, y, z, c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]


def looking(where, pitch_deg: float) -> list[float]:
    """A camera at `where` looking along -x, `pitch_deg` below level: [x, y, z, r00..r22], columns right, up, back."""
    p = np.radians(pitch_deg)
    ahead = np.array([-np.cos(p), 0.0, -np.sin(p)])
    right = np.array([0.0, 1.0, 0.0])
    up = np.cross(right, ahead)
    return [*where, *np.column_stack([right, up, -ahead]).ravel()]


def scene(root: Path, visual: Path, samples: int = 4) -> dict:
    """The scene a part of `visual` joins (rtb/render/renderer.py's `join`), under the render cache `root`."""
    return {"visual": str(Path(visual).relative_to(root)), "people": None, "samples": samples}


def part(views=WINDOW, **given) -> dict:
    """A camera's part (rtb/render/renderer.py's `join`) of `views`, with `given`'s keys."""
    return {"views": list(views), "hidden": [], "movers": [], "drawn": None, "people": False, "ortho": False,
            "shots": False, **given}
