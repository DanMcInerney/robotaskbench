"""What a view leaves out of its drawing.

MuJoCo's OpenGL renderer leaves nothing out itself: every geom of the scene goes through the pipeline whatever the
camera sees. The world's visual model is a few large meshes, one a material over the whole building, so the house's
camera paid for its 1.22 million triangles a picture, most of them outside its view. With what is out of view left
out, its picture at 640 x 480 as production draws it took 91 ms on the CPU (Mesa's llvmpipe) where it took 193 ms, and
was the same to the bit.

So the world's meshes are cut into pieces as its scene is built (`pieces`: by the floor square of `PIECE_M` each
triangle's centre is over; a mesh of `WHOLE` triangles or fewer stays whole), each with its box, and before each view
is drawn (rtb/render/part.py's `Part._cull`, from the view's `hulls`) every piece is shown or hidden by its geom group:

- **Outside the view:** a piece whose box is wholly outside the view's pyramid (its apex the camera, reaching as far
  as the world does ahead of it) is hidden: nothing of it would have been drawn.
- **Its shadow:** a lamp that casts shadows (the panel nearest the camera, or the sun) draws the scene's geoms into
  its shadow map, so a piece outside the view can still darken what is in it: leaving out by the view alone cost the
  28 November probe 50 dB of PSNR. With such a lamp a piece is kept when its
  box meets the convex hull of the view's pyramid and the lamp (for the sun, the pyramid swept toward the sun past
  the world's end): every point between the lamp and a point the camera sees is inside it. MuJoCo fits a lamp's
  shadow map to the model's extent, not to the geoms drawn, so the picture is the same to the bit as with nothing
  left out: on the CPU, and on the GPU without multisampling; with it
  the GPU does not repeat its own pictures to the bit, and the cull's differ from everything's no more than two of
  everything's do.

A box is left out when some direction parts it from the hull: the box's and the hull's spans along it do not meet
(`_parted`). The directions tried are the planes through any three of the hull's points (its faces among them), the
world's three axes (the box's faces) and each line through two of the hull's points crossed with each axis (the hull's
edges with the box's): every direction that can part a convex hull from a box, so a box is left out exactly when it is
wholly outside, but for `SLACK_M`. At most 10 points (the sun's: the pyramid's five and five swept toward it), so a few
hundred directions a view, in numpy (`inside`). A plan view (orthographic) is drawn whole.

**What moves is left out the same way**: the robots' and
the objects' geoms and the movers', each by the box its geom's own box makes as the moment poses it (`_posed`), against
the same hulls. A mover's poses not shown are parked under the floor (rtb/render/part.py's `Walker`) and drawn by
nothing, so they go; so do the robot's own links a view's hulls do not reach (LeKiwi's arm, behind its front camera
and out of the lamp's way). Until then every geom of them was drawn in both passes of every view: LeKiwi's two views
on w01 on the CPU took 489 ms a pair, 352 ms with the parked poses left out and 248 ms with its arm's links culled as
well, the front camera's pictures the same to the bit.

**What the pyramid's reach assumes:** that a robot the world can shade, and every geom that moves, is inside the
world's box, as far ahead as the pyramid reaches. Each world's ground reaches 40 m (indoors) to 150 m (under an open
sky) out. Above the box's top (the street's 8 m, the house's 2.6 m) a robot is lit by the sun alone, which is above it
with nothing of the world between: the worlds under an open sky have no lamps, and the others' lamps hang under their
ceilings, aimed down. A world with a lamp that lights upward, or a sun below the horizon, would need the reach to
include the robots. What moves is never further ahead than the world's farthest corner but a mover's parked poses,
under the floor, which nothing draws.

Cutting a mesh does not change the picture but for a few pixels on edges, where MuJoCo rounds a piece's vertices in a
frame of its own,
as long as each face corner keeps its own normal (rtb/render/model.py's `mesh_geom`).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

HIDDEN = 5  # a geom group no picture draws (a scene draws groups 0 to 2)
PIECE_M = 2.0  # the probe's 1, 2 and 4 m pieces all drew the house in about 32 ms; 2 m holds fewer geoms than 1 m
WHOLE = 64  # a mesh of this many triangles or fewer is not cut: its pieces would cost more geoms than they save
SMALL = 16  # a piece of fewer triangles goes with the mesh's other small ones, as one
SLACK_M = 1e-3  # a box this close to the outside of a plane counts as touching it
_EPS = 1e-9


def pieces(mesh: dict, size: float = PIECE_M) -> list[dict]:
    """The mesh (rtb/render/model.py's `meshes`: `V`, `N`, `UV`, `F`, `FC`) cut by the `size`-metre square of the floor
    each triangle's centre is over, its vertices and corners renumbered in each piece; the mesh whole when it is
    small, or when a piece would have fewer than the four vertices MuJoCo's mesh needs."""
    V, N, UV, F, FC = (mesh[k] for k in ("V", "N", "UV", "F", "FC"))
    if len(F) <= WHOLE:
        return [mesh]
    cell = np.floor(V[F].mean(1)[:, :2] / size).astype(np.int64)
    key = cell[:, 0] * 1_000_003 + cell[:, 1]
    order = np.argsort(key, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(key[order])) + 1)
    small = [g for g in groups if len(g) < SMALL]
    groups = [g for g in groups if len(g) >= SMALL] + ([np.sort(np.concatenate(small))] if small else [])
    if len(groups) == 1:
        return [mesh]
    out = []
    for g in groups:
        used_v, inv_v = np.unique(F[g], return_inverse=True)
        used_c, inv_c = np.unique(FC[g], return_inverse=True)
        if len(used_v) < 4:
            return [mesh]
        out.append({"V": V[used_v], "N": N[used_c], "UV": UV[used_c], "F": inv_v.reshape(-1, 3).astype(F.dtype),
                    "FC": inv_c.reshape(-1, 3).astype(FC.dtype)})
    return out


def box(mesh: dict) -> tuple[np.ndarray, np.ndarray]:
    """The mesh's box in the world's frame (a world piece's geom sits at the world's origin, unturned)."""
    V = mesh["V"]
    return V.min(0).astype(float), V.max(0).astype(float)


def _directions(points: np.ndarray) -> np.ndarray:
    """The directions that can part the convex hull of `points` (k x 3) from a box with the world's axes (the
    module's text), as unit vectors; those of no length dropped."""
    k = len(points)
    i, j, l = np.array(_triples(k)).T
    faces = np.cross(points[j] - points[i], points[l] - points[i])
    a, b = np.array([(x, y) for x in range(k) for y in range(x + 1, k)]).T
    lines = points[b] - points[a]
    edges = np.cross(lines[:, None, :], np.eye(3)[None, :, :]).reshape(-1, 3)
    d = np.concatenate([faces, np.eye(3), edges])
    size = np.linalg.norm(d, axis=1)
    keep = size > _EPS * max(1.0, float(np.abs(points).max()))
    return d[keep] / size[keep, None]


_TRIPLES: dict[int, list] = {}


def _triples(k: int) -> list:
    if k not in _TRIPLES:
        _TRIPLES[k] = [(a, b, d) for a in range(k) for b in range(a + 1, k) for d in range(b + 1, k)]
    return _TRIPLES[k]


def _parted(lo: np.ndarray, hi: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which boxes (`lo`, `hi`: n x 3) some direction parts from the convex hull of `points`: their spans along it are
    apart by more than `SLACK_M`."""
    d = _directions(points)
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    at, reach = centre @ d.T, half @ np.abs(d).T  # each box's span along each direction: at +- reach
    hull = points @ d.T
    return ((at + reach < hull.min(0) - SLACK_M) | (at - reach > hull.max(0) + SLACK_M)).any(1)


def hulls(at, xmat, fovy: float, width: int, height: int, world_lo: np.ndarray, world_hi: np.ndarray,
          lamps: mujoco.MjModel, lit: mujoco.MjData) -> list[np.ndarray]:
    """The points whose convex hulls hold all that can change a view (the module's text): of a camera at `at` with the
    frame `xmat` (MuJoCo's camera frame, its columns right, up and backward), its vertical field `fovy` degrees and
    its picture `width` x `height`, in a world whose box is `world_lo` to `world_hi`, lit by the lamps of `lamps` as
    `lit` places them: the view's pyramid, or for each lamp that casts a shadow the pyramid with the lamp (the sun's:
    swept toward it). Empty when the whole world is behind the camera."""
    at = np.asarray(at, float).copy()
    frame = np.asarray(xmat, float).reshape(3, 3)
    right, up, ahead = frame[:, 0], frame[:, 1], -frame[:, 2]
    tv = math.tan(math.radians(fovy) / 2)
    th = tv * width / height
    lo, hi = world_lo, world_hi
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    far = float(((corners - at) @ ahead).max())
    if far <= 0:
        return []
    far += 1.0
    apex_far = np.array([at + far * (ahead + sx * th * right + sy * tv * up) for sx in (-1, 1) for sy in (-1, 1)])
    pyramid = np.vstack([at, apex_far])
    out = []
    reach = 2.0 * float(np.linalg.norm(world_hi - world_lo)) + far
    for light in np.flatnonzero(lamps.light_active & lamps.light_castshadow):
        if lamps.light_type[light] == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL:
            toward = -lit.light_xdir[light] / max(np.linalg.norm(lit.light_xdir[light]), _EPS)
            out.append(np.vstack([pyramid, pyramid + reach * toward]))
        else:
            out.append(np.vstack([pyramid, lit.light_xpos[light]]))
    return out or [pyramid]


def inside(lo: np.ndarray, hi: np.ndarray, hulls: list[np.ndarray]) -> np.ndarray:
    """Which boxes meet one of the hulls."""
    keep = np.zeros(len(lo), bool)
    for points in hulls:
        keep |= ~_parted(lo, hi, points)
    return keep
