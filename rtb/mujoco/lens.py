"""A product's own lens, drawn: what a case's `look: calibrated` gives a camera whose kit has its maker's calibration
(rtb/core/case.py's `Look`).

**The lens RTB has a calibration for** is the Pupper's (`DoubleSphere`): an IMX296 behind a 222 degree M12 fisheye,
calibrated by its maker in the double-sphere model (V. Usenko, N. Demmel and D. Cremers, "The Double Sphere Camera
Model", 3DV 2018): fx = fy = 228.81, cx 680.0, cy 479.0, xi -0.00092, alpha 0.62007, read in the maker's
hailo/camera_params.yaml, at 1400 x 1050. Pixels are numbered as the calibration's
are (OpenCV's): pixel (u, v)'s centre is at u, v, from the top left. The lens's own frame is the calibration's: x
right, y down, z ahead.

**Drawn as the faces of a cube.** MuJoCo's renderer draws pinholes, and no pinhole sees past 180 degrees. So the lens
is drawn as the faces of a cube about its centre (`FACES`), each a square pinhole of 90 degrees and one pixel's margin
on each side, so every sample of the picture lies within one face, its four nearest pixels all drawn. Only the faces
some ray of the lens's field reaches are drawn: a field under 270 degrees never reaches the back (the Pupper's needs
five). Each face is as fine as the picture is where it takes from that face (`face_sizes`): no part of the picture
is drawn from fewer of a face's pixels than its own over the same area, the faces being finer than the picture where
the lens squeezes the world (radially, toward its edge) and coarser where it stretches it (along its edge). The
Pupper's: the front 460 pixels a side and the other four 580, 1.57 million pixels in all against basic's pinhole's 1.47.

**Lit as one picture.** MuJoCo's headlight shines from each camera along its own axis, so each face would be lit
from its own way and its edges would show in the picture: every face takes the front face's headlight instead
(`face_view`'s `lit_by`), the light the lens's own axis gives, as a pinhole's is its own.

**Then remapped** (`Remap`, worked out once for a lens): each pixel of the picture whose ray is within the lens's
field (`field_deg`) is the bilinear mix of the four face pixels nearest where its ray meets its face; every other
pixel is black, as the real picture is outside the lens's image circle (the Pupper's whole circle, 442 pixels across
its radius, lies within the picture). The faces are posed from the lens's pose (`face_poses`).

What a lens does past its geometry, its vignetting, its blur and its chromatic aberration, is not modelled, nor the
sensor's noise, exposure and readout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DoubleSphere:
    """A lens in the double-sphere model (the module's text), for a picture `width` x `height`, seeing `field_deg`
    across its circle."""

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
        """Each pixel's ray, in the lens's frame (unit vectors, n x 3), and whether it is one: within the model's
        reach and the lens's field."""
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

    def project(self, d) -> np.ndarray:
        """Where rays (n x 3, in the lens's frame) land in the picture, as (u, v) (n x 2)."""
        d = np.asarray(d, float)
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        d1 = np.sqrt(x * x + y * y + z * z)
        zx = self.xi * d1 + z
        d2 = np.sqrt(x * x + y * y + zx * zx)
        den = self.alpha * d2 + (1.0 - self.alpha) * zx
        return np.stack([self.fx * x / den + self.cx, self.fy * y / den + self.cy], axis=-1)

    def camera_info(self) -> dict:
        """The lens as a ROS camera_info states it, beside the picture's size: the double-sphere model, its D the
        model's xi and alpha (rtb/kits/ros_camera_feed.py)."""
        k = [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]
        p = [self.fx, 0.0, self.cx, 0.0, 0.0, self.fy, self.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return {"distortion_model": "double_sphere", "d": [self.xi, self.alpha], "k": k, "p": p,
                "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]}


# The cube's faces, each by its own axes in the lens's frame: the columns of each matrix are the face's x (right), y
# (down) and z (ahead). The back is never needed for a field under 270 degrees, and is not offered.
FACES = {
    "front": np.eye(3),
    "right": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
    "left": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
    "up": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    "down": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
}
MARGIN = 1  # pixels drawn past each side of a face's 90 degrees (the module's text)
# a lens's frame (x right, y down, z ahead) against MuJoCo's camera frame (right, up, backward): the one diagonal
_FLIP = np.diag([1.0, -1.0, -1.0])


def _grid(lens: DoubleSphere) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pixel's ray's verdict (`DoubleSphere.rays`), the face it meets (its index in FACES: the one it is most
    ahead of) and where on that face, as the face's own (x / z, y / z), each in -1..1."""
    v, u = np.mgrid[0:lens.height, 0:lens.width]
    d, ok = lens.rays(u, v)
    axes = list(FACES.values())
    ahead = np.stack([d @ a[:, 2] for a in axes])
    face = np.argmax(ahead, axis=0).astype(np.int8)
    at = np.empty((lens.height, lens.width, 2))
    for k, a in enumerate(axes):
        on = face == k
        local = d[on] @ a
        at[on] = local[:, :2] / local[:, 2:3]
    return ok, face, at


def face_sizes(lens: DoubleSphere) -> dict[str, int]:
    """Each face the lens's field reaches, by name, with its pixels a side within its 90 degrees (the module's text):
    even, and enough that no area of the picture taken from the face has more pixels than the face has over it."""
    ok, face, at = _grid(lens)
    # a pixel's step to its right and lower neighbours, in its face's coordinates, where all three see that face:
    # the area of the picture's pixel there, in the face's square units
    du, dv = at[:-1, 1:] - at[:-1, :-1], at[1:, :-1] - at[:-1, :-1]
    area = np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
    trio = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & (face[:-1, 1:] == face[:-1, :-1]) & (face[1:, :-1] == face[:-1, :-1])
    sizes = {}
    for k, name in enumerate(FACES):
        here = trio & (face[:-1, :-1] == k)
        if here.any():  # the face's pixels a unit of its coordinates, its 2 units its 90 degrees
            sizes[name] = 2 * math.ceil(1.0 / math.sqrt(float(area[here].min())))
    for k, name in enumerate(FACES):  # a face the field grazes, with no three pixels on it: as fine as the finest
        if name not in sizes and (ok & (face == k)).any():
            sizes[name] = max(sizes.values())
    return {name: sizes[name] for name in FACES if name in sizes}


def face_view(name: str, n: int) -> dict:
    """The pinhole that draws face `name` with `n` pixels a side in its 90 degrees, and MARGIN more each side, lit by
    the headlight of the first view drawn, the front face's, as every face is (rtb/render/part.py's `lit_by`)."""
    m = n + 2 * MARGIN
    return {"name": f"lens-{name}", "width": m, "height": m, "fovy": math.degrees(2.0 * math.atan(m / n)), "lit_by": 0}


def face_poses(pose, faces) -> list[list[float]]:
    """The faces' poses for the lens at `pose`, [x, y, z, r00..r22] with the rotation's columns right, up, backward
    (MuJoCo's camera frame), in the order of `faces`' names."""
    rot = np.asarray(pose[3:12], float).reshape(3, 3)
    return [[*map(float, pose[:3]), *(rot @ _FLIP @ FACES[name] @ _FLIP).ravel().tolist()] for name in faces]


class Remap:
    """The picture from its faces' pictures (the module's text), worked out once: for each pixel within the field,
    where among the faces' pixels it takes its four and with what weights."""

    def __init__(self, lens: DoubleSphere, sizes: dict[str, int], *, depth: bool = False):
        self.lens, self.faces = lens, list(sizes)
        ok, face, at = _grid(lens)
        names = list(FACES)
        if not {names[k] for k in np.unique(face[ok])} <= set(sizes):
            raise ValueError(f"the lens's field reaches faces beyond {self.faces}")
        # by face index: its pixels a unit of its coordinates, its side as drawn, and its first pixel among all faces'
        half = np.array([sizes.get(n, 0) / 2.0 for n in names])
        side = np.array([sizes.get(n, 0) + 2 * MARGIN for n in names])
        first = np.zeros(len(names), np.int64)
        start = 0
        for n in self.faces:
            first[names.index(n)] = start
            start += int(side[names.index(n)]) ** 2
        self.pixels = np.flatnonzero(ok.ravel())  # the picture's pixels that see, row by row
        k = face.ravel()[self.pixels].astype(np.int64)
        xy = at.reshape(-1, 2)[self.pixels]
        h, s = half[k], side[k]
        # the face pixel's place: its centre's column and row, as a pinhole of that face draws it, top row first
        fi, fj = xy[:, 0] * h + s / 2.0 - 0.5, xy[:, 1] * h + s / 2.0 - 0.5
        i0 = np.clip(np.floor(fi), 0, s - 2).astype(np.int64)
        j0 = np.clip(np.floor(fj), 0, s - 2).astype(np.int64)
        wx, wy = (fi - i0).astype(np.float32)[:, None], (fj - j0).astype(np.float32)[:, None]
        top = first[k] + j0 * s + i0
        self.taps = (top, top + 1, top + s, top + s + 1)
        self.weights = ((1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy)
        if depth:
            # Pick one surface at an edge. A face reports axial Z, the wide lens reports range along its ray.
            self.nearest = top + (wx[:, 0] >= 0.5) + s * (wy[:, 0] >= 0.5)
            self.ray_scale = np.sqrt(1.0 + np.sum(xy * xy, axis=1)).astype(np.float32)

    def depth(self, planes: list[np.ndarray]) -> np.ndarray:
        flat = np.concatenate([plane.ravel() for plane in planes])
        out = np.zeros((self.lens.height, self.lens.width), np.float32)
        out.flat[self.pixels] = flat[self.nearest] * self.ray_scale
        return out

    def __call__(self, pictures: list[np.ndarray]) -> np.ndarray:
        """The picture (height x width x 3, RGB, top row first) from the faces' pictures, in `faces`' order."""
        flat = np.concatenate([p.reshape(-1, 3) for p in pictures])
        got = sum(flat[t] * w for t, w in zip(self.taps, self.weights))
        out = np.zeros((self.lens.height * self.lens.width, 3), np.uint8)
        out[self.pixels] = np.clip(got + 0.5, 0, 255).astype(np.uint8)
        return out.reshape(self.lens.height, self.lens.width, 3)


@dataclass(frozen=True)
class Pinhole:
    """A camera's first picture drawn as MuJoCo draws it, one pinhole `fovy` degrees high (every camera under look basic,
    and under calibrated those whose product's lens RTB has no calibration of)."""

    width: int
    height: int
    fovy: float

    @property
    def views(self) -> list[dict]:
        """What the renderer draws for it: its one view."""
        return [{"name": "main", "width": self.width, "height": self.height, "fovy": self.fovy}]

    def poses(self, pose) -> list:
        return [pose]

    def depth(self, planes: list[np.ndarray]) -> np.ndarray:
        (depth,) = planes
        return depth

    def picture(self, read) -> np.ndarray:
        """The picture, from the renderer's `read(i)` of its views."""
        return read(0)


class Faces:
    """A camera's first picture drawn through its product's lens (the module's text): the faces the lens's field
    reaches, then remapped into the lens's picture."""

    def __init__(self, lens: DoubleSphere, *, depth: bool = False):
        self.lens = lens
        sizes = face_sizes(lens)
        self.names = list(sizes)
        self.views = [face_view(name, n) for name, n in sizes.items()]
        self.remap = Remap(lens, sizes, depth=depth)

    def depth(self, planes: list[np.ndarray]) -> np.ndarray:
        return self.remap.depth(planes)

    def poses(self, pose) -> list:
        return face_poses(pose, self.names)

    def picture(self, read) -> np.ndarray:
        return self.remap([read(i) for i in range(len(self.names))])


def first_picture(width: int, height: int, fovy: float, lens: dict | None, *, depth: bool = False):
    """How a camera's first picture is drawn: through `lens` (a `DoubleSphere`'s fields, as a kit's camera
    configuration carries them under look calibrated) or as a pinhole."""
    if lens is None:
        return Pinhole(width, height, fovy)
    model = DoubleSphere(**lens)
    if (model.width, model.height) != (width, height):
        raise ValueError(f"a lens calibrated at {model.width} x {model.height} for a picture {width} x {height}")
    return Faces(model, depth=depth)
