"""A fisheye, drawn: a robot's `camera: {lens: fisheye}`, or a lens of its own in the same model (`DoubleSphere`).

MuJoCo's renderer draws pinholes, and none sees past 180 degrees. So the lens is drawn as the faces of a cube about its
centre (`FACES`), which are remapped into its picture, black outside the image circle (`Fisheye`). A lens's frame is x
right, y down, z ahead, and pixel (u, v)'s centre is at u, v from the top left, as OpenCV's calibrations have it. Not
modelled: vignetting, chromatic aberration and readout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DoubleSphere:
    """The double-sphere model (Usenko, Demmel and Cremers, 3DV 2018), seeing `field_deg` across its circle."""

    fx: float
    fy: float
    cx: float
    cy: float
    xi: float
    alpha: float
    field_deg: float
    width: int
    height: int

    def rays(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        """Each pixel's ray (unit vectors, n x 3), and whether it is within the model's reach and the lens's field."""
        mx, my = (np.asarray(u, float) - self.cx) / self.fx, (np.asarray(v, float) - self.cy) / self.fy
        r2 = mx * mx + my * my
        a = self.alpha
        under = 1.0 - (2.0 * a - 1.0) * r2
        ok = under >= 0.0
        mz = (1.0 - a * a * r2) / (a * np.sqrt(np.where(ok, under, 0.0)) + 1.0 - a)
        k = (mz * self.xi + np.sqrt(mz * mz + (1.0 - self.xi * self.xi) * r2)) / (mz * mz + r2)
        d = np.stack([k * mx, k * my, k * mz - self.xi], axis=-1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        ok &= d[..., 2] >= math.cos(math.radians(self.field_deg / 2.0))
        return d, ok

    def camera_info(self) -> dict:
        """As a ROS camera_info states it: D is the model's xi and alpha."""
        k = [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]
        p = [self.fx, 0.0, self.cx, 0.0, 0.0, self.fy, self.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return {"distortion_model": "double_sphere", "d": [self.xi, self.alpha], "k": k, "p": p,
                "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}


# each face's axes in the lens's frame, in columns: its x, y and z. A field under 270 degrees never reaches the back.
FACES = {
    "front": np.eye(3),
    "right": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
    "left": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    "up": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    "down": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
}
MARGIN = 1  # pixels past each side of a face's 90 degrees, so a sample's four nearest are all on one face
_FLIP = np.diag([1.0, -1.0, -1.0])  # a lens's frame to MuJoCo's camera frame (right, up, backward)


@dataclass(frozen=True)
class Pinhole:
    """A picture as MuJoCo draws it, `fovy` degrees high."""

    width: int
    height: int
    fovy: float
    lens = None

    @property
    def views(self) -> list[dict]:
        return [{"name": "main", "width": self.width, "height": self.height, "fovy": self.fovy}]

    def poses(self, pose) -> list:
        return [pose]

    def depth(self, planes: list[np.ndarray]) -> np.ndarray:
        (depth,) = planes
        return depth

    def picture(self, read) -> np.ndarray:
        return read(0)


class Fisheye:
    """A picture through a lens: `views` draws the faces its field reaches, and each of its pixels mixes the four
    nearest of a face's, whose places and weights are worked out once."""

    def __init__(self, lens: DoubleSphere, *, depth: bool = False):
        self.lens, self.shape = lens, (lens.height, lens.width)
        v, u = np.mgrid[0:lens.height, 0:lens.width]
        d, ok = lens.rays(u, v)
        axes = list(FACES.values())
        face = np.argmax(np.stack([d @ a[:, 2] for a in axes]), axis=0)  # each pixel's, by its index in FACES
        at = np.empty((*self.shape, 2))  # and its (x / z, y / z) there
        for k, a in enumerate(axes):
            local = d[face == k] @ a
            at[face == k] = local[:, :2] / local[:, 2:3]
        sizes = _sizes(ok, face, at)
        self.axes = [a for a, n in zip(axes, sizes) if n]
        side = sizes + 2 * MARGIN
        self.views = [{"name": f"lens-{name}", "width": int(m), "height": int(m),
                       "fovy": math.degrees(2.0 * math.atan(m / n))} for name, n, m in zip(FACES, sizes, side) if n]
        first = np.cumsum([0, *np.where(sizes, side ** 2, 0)])[:-1]  # a face's first pixel among all the faces'
        self.pixels = np.flatnonzero(ok.ravel())  # those that see
        k, xy = face.ravel()[self.pixels], at.reshape(-1, 2)[self.pixels]
        s = side[k]
        # where on the face's picture, top row first
        fi, fj = (xy[:, axis] * (sizes[k] / 2.0) + s / 2.0 - 0.5 for axis in (0, 1))
        i0, j0 = (np.clip(np.floor(f), 0, s - 2).astype(np.int64) for f in (fi, fj))
        wx, wy = (fi - i0).astype(np.float32)[:, None], (fj - j0).astype(np.float32)[:, None]
        top = first[k] + j0 * s + i0
        self.taps = (top, top + 1, top + s, top + s + 1)
        self.weights = ((1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy)
        if depth:
            # one surface at an edge, never a mix. A face reports depth along z, the lens's picture range along the ray.
            self.nearest = top + (wx[:, 0] >= 0.5) + s * (wy[:, 0] >= 0.5)
            self.ray_scale = np.sqrt(1.0 + np.sum(xy * xy, axis=1)).astype(np.float32)

    def poses(self, pose) -> list[list[float]]:
        """The faces' for the lens at `pose`, in MuJoCo's camera frame: [x, y, z, r00..r22]."""
        rot = np.asarray(pose[3:12], float).reshape(3, 3)
        return [[*map(float, pose[:3]), *(rot @ _FLIP @ a @ _FLIP).ravel().tolist()] for a in self.axes]

    def depth(self, planes: list[np.ndarray]) -> np.ndarray:
        flat = np.concatenate([plane.ravel() for plane in planes])
        out = np.zeros(self.shape, np.float32)
        out.flat[self.pixels] = flat[self.nearest] * self.ray_scale
        return out

    def picture(self, read) -> np.ndarray:
        """RGB, top row first, from each face's (`read(i)`)."""
        flat = np.concatenate([read(i).reshape(-1, 3) for i in range(len(self.views))])
        got = sum(flat[t] * w for t, w in zip(self.taps, self.weights))
        out = np.zeros((self.shape[0] * self.shape[1], 3), np.uint8)
        out[self.pixels] = np.clip(got + 0.5, 0, 255).astype(np.uint8)
        return out.reshape(*self.shape, 3)


def _sizes(ok: np.ndarray, face: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The pixels a side of each of FACES: even, never coarser than the picture, and 0 where the field doesn't reach."""
    # the area of each picture pixel on its face, from its right and lower neighbours where all three see that face
    du, dv = at[:-1, 1:] - at[:-1, :-1], at[1:, :-1] - at[:-1, :-1]
    area = np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
    here = face[:-1, :-1]
    trio = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & (face[:-1, 1:] == here) & (face[1:, :-1] == here)
    finest = [area[trio & (here == k)].min(initial=math.inf) for k in range(len(FACES))]
    sizes = np.array([2 * math.ceil(1.0 / math.sqrt(a)) if a < math.inf else 0 for a in finest])  # a face is 2 across
    grazed = [(ok & (face == k)).any() for k in range(len(FACES))]
    return np.where(sizes == 0, np.where(grazed, sizes.max(), 0), sizes)  # one only grazed: as fine as the finest


def first_picture(width: int, height: int, fovy: float, lens: dict | None, *, depth: bool = False) -> Pinhole | Fisheye:
    """How a camera's first picture is drawn: through `lens` (a `DoubleSphere`'s fields), or as a pinhole."""
    if lens is None:
        return Pinhole(width, height, fovy)
    model = DoubleSphere(**lens)
    if (model.width, model.height) != (width, height):
        raise ValueError(f"a lens calibrated at {model.width} x {model.height} for a picture {width} x {height}")
    return Fisheye(model, depth=depth)
