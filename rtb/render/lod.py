"""Fewer triangles for the meshes a camera draws of the robots.

The robots' meshes are their makers' CAD exports, at the detail a machine shop wants: LeKiwi's SO-101 arm is 401,340
triangles drawn (one wrist part 54,000, each of its five servos 19,080), the Microduck 417,954. A camera at 640 x 480
shows none of the fillets and screw holes those triangles are spent on, and MuJoCo's OpenGL renderer pays for every
one, twice a view where a lamp casts shadows (the shadow map's pass and the picture's). On the CPU (Mesa's llvmpipe,
whose vertex work is one thread whatever its rasteriser's count) LeKiwi's two views took 352 ms a pair with its arm
drawn as exported and 147 ms without it.

So a camera's part (part.py) draws each such mesh clustered (`cluster`, Lindstrom's quadric-placed vertex clustering):
each vertex goes to the `CELL_M` cube it is in, a cube's vertices become one, placed where the planes of the triangles
that touch them meet best (their area-weighted squared distances, least, held near the cube's vertices' mean and inside
the cube), and a triangle two of whose corners share a cube goes, as does a triangle drawn twice. A cube of 0.5 mm
leaves LeKiwi's meshes 89,238 of their 325,020 triangles and the Microduck's 148,758 of 417,954, in 0.23 s and 0.30 s,
once in a renderer's process (part.py's `clustered`). LeKiwi's pair then took 163 ms (p95 263 ms) where it took 248 ms
(p95 338 ms) with the robot's geoms already culled by view (cull.py), as fast as at 1 or 2 mm: what was left to pay for
was the world's. Against its pictures drawn from the meshes as exported, at 12 poses on w01: the front camera's were the same to the bit (it sees nothing of the
arm), and the wrist camera's, which sees the gripper's jaws a few centimetres away, 54.4 dB at the worst, 0.11% of their
pixels off by more than 8 levels (1 mm: 48.5 dB; 2 mm: 39.1 dB). The world's meshes are not touched: they are textured,
and their own decimation is the export's (the plan's B0).
"""

from __future__ import annotations

import numpy as np

CELL_M = 0.0005  # the cube a robot's mesh is clustered to (the module's text)


def cluster(V: np.ndarray, F: np.ndarray, cell: float = CELL_M) -> tuple[np.ndarray, np.ndarray]:
    """The mesh (vertices `V`, n x 3; triangles `F`, m x 3) clustered to `cell`-metre cubes (the module's text): its
    vertices (float32) and triangles (int32). A mesh too small to lose anything comes back as it was."""
    V = np.asarray(V, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if len(F) < 4 or cell <= 0:
        return V.astype(np.float32), F.astype(np.int32)
    cells, inv = np.unique(np.floor(V / cell).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    k = len(cells)
    p = V[F]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area2 = np.linalg.norm(n, axis=1)
    unit = np.divide(n, area2[:, None], out=np.zeros_like(n), where=area2[:, None] > 1e-18)
    d = -np.einsum("ij,ij->i", unit, p[:, 0])
    w = 0.5 * area2
    planes = unit[:, :, None] * unit[:, None, :] * w[:, None, None]  # each triangle's plane as a quadric's A
    offsets = unit * (d * w)[:, None]  # and its b
    A, b = np.zeros((k, 3, 3)), np.zeros((k, 3))
    for c in range(3):
        np.add.at(A, inv[F[:, c]], planes)
        np.add.at(b, inv[F[:, c]], offsets)
    mean = np.zeros((k, 3))
    np.add.at(mean, inv, V)
    mean /= np.bincount(inv, minlength=k)[:, None]
    # the planes' least squares, held toward the mean by a weight small beside the planes' own
    hold = 1e-3 * np.maximum(np.trace(A, axis1=1, axis2=2), 1e-30)
    x = np.linalg.solve(A + hold[:, None, None] * np.eye(3), (hold[:, None] * mean - b)[..., None])[..., 0]
    inside = ((x >= cells * cell - 1e-12) & (x <= (cells + 1) * cell + 1e-12)).all(1)
    x = np.where(inside[:, None], x, mean)
    G = inv[F]
    G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])]
    _, first = np.unique(np.sort(G, axis=1), axis=0, return_index=True)
    used, G = np.unique(G[np.sort(first)], return_inverse=True)
    if len(used) < 4:  # MuJoCo's mesh needs four vertices: a mesh that small stays as it was
        return V.astype(np.float32), F.astype(np.int32)
    return x[used].astype(np.float32), G.reshape(-1, 3).astype(np.int32)
