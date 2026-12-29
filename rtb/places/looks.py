"""How a world's things look: materials (rtb/core/materials.yaml) on boxes whose tiles keep their size, and signs."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from ..core.materials import TEXTURES, Material, made_of, material
from ..core.paths import cache_root
from ..render.pixels import load_rgb

PX = 512
_ROLE = mujoco.mjtTextureRole
_BOX, _MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH
_MAPS = {"colour": ("_diff_", "_col_"), "normal": ("_nor_gl_",), "rough": ("_rough_",), "shade": ("_ao_",)}


def texture_maps(texture: str) -> dict[str, Path]:
    """The image of each of a texture's maps, as far as it is downloaded."""
    folder = cache_root() / "assets" / "polyhaven" / "textures" / texture
    files = sorted(folder.glob("*.[jp][pn]g"))
    return {kind: hits[0] for kind, marks in _MAPS.items() if (hits := [f for f in files if any(m in f.name.lower() for m in marks)])}


def look(name: str | None, colour: Sequence[float], *, plain: Material = Material("plastic_matte", tinted=True, roughness=0.42, metallic=0.08),
         **own) -> Material:
    """The material a world names, or `plain`, with the thing's `colour` where it takes one and its `own` other
    values."""
    found = material(name) if name else plain
    own = {k: v for k, v in own.items() if v is not None}
    return replace(found, **own, **({"colour": tuple(colour)} if found.tinted else {}))


class Looks:
    """One model's materials and textures, each once. `plain`: shapes and colours alone, for physics. `tag` keeps two of
    one model apart."""

    def __init__(self, spec: mujoco.MjSpec, *, plain: bool = False, tag: str = ""):
        self.spec, self.plain, self.tag = spec, plain, tag
        self._made: dict[tuple, str] = {}

    def _once(self, kind: str, key: tuple, make) -> str:
        if (kind, *key) not in self._made:
            self._made[kind, *key] = f"{self.tag}{kind}_{len(self._made)}"
            make(self._made[kind, *key])
        return self._made[kind, *key]

    def _texture(self, key: tuple, pixels: np.ndarray, *, srgb: bool = False) -> str:
        def make(name: str) -> None:
            t = self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=pixels.shape[1], height=pixels.shape[0], nchannel=3)
            t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
            t.data = np.ascontiguousarray(pixels, np.uint8).tobytes()

        return self._once("texture", key, make)

    def material(self, of: Material, *, px: int = PX, laid: bool = False, picture: np.ndarray | None = None) -> str:
        """Its name. `laid`: for a mesh whose texture coordinates count tiles. `picture`: an image in place of its
        texture."""
        shown = None if picture is None else hashlib.sha1(np.ascontiguousarray(picture)).digest()

        def make(name: str) -> None:
            m = self.spec.add_material(name=name, roughness=of.roughness, metallic=of.metallic, emission=of.emission)
            m.rgba = _opaque(of.colour)
            if picture is not None and not self.plain:
                m.textures[_ROLE.mjTEXROLE_RGB] = self._texture((shown,), picture, srgb=True)
                m.rgba = [1.0] * 4
            maps = texture_maps(of.texture) if of.texture and not self.plain else {}
            if "colour" not in maps:
                if of.texture in TEXTURES:
                    m.rgba = _opaque([mean * tint for mean, tint in zip(TEXTURES[of.texture], of.colour)])
                return
            m.textures[_ROLE.mjTEXROLE_RGB] = self._texture((of.texture, "colour", px), load_rgb(maps["colour"], px), srgb=True)
            if "normal" in maps:
                m.textures[_ROLE.mjTEXROLE_NORMAL] = self._texture((of.texture, "normal", px), load_rgb(maps["normal"], px))
            if "rough" in maps:
                m.textures[_ROLE.mjTEXROLE_ORM] = self._texture((of.texture, of.roughness, of.metallic, px), _surface(maps, of, px))
                m.roughness = m.metallic = 1.0
            m.texuniform, m.texrepeat = not laid, [1.0 if laid else 1 / of.tile_m] * 2

        return self._once("material", (of, px, laid, shown), make)

    def box(self, body, name: str, half: Sequence[float], pos: Sequence[float], of: Material, *, px: int = PX, touched: bool = True,
            picture: np.ndarray | None = None, round_m: float = 0.0, **at) -> None:
        """Drawn with its tiles at their size and its edges broken, or with `picture` across it. What touches it is the
        plain box."""
        half = np.asarray(half, float)
        at |= {"pos": list(pos)}
        through = {} if touched else {"contype": 0, "conaffinity": 0}
        bevel = 0.2 * half.min() if 0.022 <= half.min() and half.max() <= min(3.0, 36 * half.min()) and picture is None else 0.0
        if self.plain or not (of.texture or bevel or round_m or picture is not None):
            made_of(body.add_geom(name=name, type=_BOX, size=half, material=self.material(of, px=px), **through, **at), of.touch)
            return
        if touched:
            made_of(body.add_geom(name=name, type=_BOX, size=half, rgba=[0.0] * 4, group=3, **at), of.touch)
        tile = 2 * half if picture is not None else np.full(3, of.tile_m)
        if picture is not None:
            tile[half.argmin()] *= 50  # its edges carry on the picture's own edge
        faces = _padded(half, min(round_m, 0.45 * min(half[:2]))) if round_m else _bevelled(half, min(bevel, 0.012))
        mesh = f"{self.tag}box_{len(self.spec.meshes)}"
        _add_mesh(self.spec, mesh, faces, half, tile)
        body.add_geom(name=f"{name}__vis" if touched else name, type=_MESH, meshname=mesh, mass=0.0, contype=0, conaffinity=0,
                      material=self.material(of, px=px, laid=True, picture=picture), **at)


def _opaque(colour: Sequence[float]) -> list[float]:
    return [*map(float, colour), 1.0][:4]


def _surface(maps: dict[str, Path], of: Material, px: int) -> np.ndarray:
    """Shade, roughness and metal in one image: as rough on average as the material says."""
    rough = load_rgb(maps["rough"], px)[..., 0].astype(float)
    shade = load_rgb(maps["shade"], px)[..., 0] if "shade" in maps else np.full(rough.shape, 255)
    rough = np.clip(rough * 255 * of.roughness / max(rough.mean(), 1.0), 12, 250)
    return np.stack([shade, rough, np.full(rough.shape, 255 * of.metallic)], axis=-1).astype(np.uint8)


def _bevelled(half: np.ndarray, bevel: float):
    """Each the way it faces and its corners: six, and twelve more along cut edges and eight at the corners."""
    for way in itertools.product((-1, 0, 1), repeat=3):
        axes = [a for a in range(3) if way[a]]
        if axes and (bevel or len(axes) == 1):
            corners = [(half - bevel) * side + bevel * np.eye(3)[a] * way[a] for side in itertools.product((-1, 1), repeat=3)
                       if all(side[a] == way[a] for a in axes) for a in axes]
            yield np.array(way) / math.sqrt(len(axes)), np.array(corners)


def _padded(half: np.ndarray, radius: float):
    turn = np.linspace(0, math.pi / 2, 9)
    ring = np.array([(sx * (half[0] - radius) + radius * math.cos(a + q), sy * (half[1] - radius) + radius * math.sin(a + q))
                     for q, (sx, sy) in zip(np.arange(4) * math.pi / 2, ((1, 1), (-1, 1), (-1, -1), (1, -1))) for a in turn])
    top, bottom = (np.column_stack([ring, np.full(len(ring), z)]) for z in (half[2], -half[2]))
    yield np.array([0.0, 0.0, 1.0]), top
    yield np.array([0.0, 0.0, -1.0]), bottom
    for i in range(len(ring)):
        along = top[i] - top[i - 1]
        yield np.array([along[1], -along[0], 0.0]) / max(math.hypot(*along[:2]), 1e-12), np.array([top[i], top[i - 1], bottom[i - 1], bottom[i]])


def _add_mesh(spec: mujoco.MjSpec, name: str, faces, half: np.ndarray, tile: np.ndarray) -> None:
    """The faces with a texture on each, upright and unmirrored from outside, one of it to each `tile` metres."""
    points, normals, uvs, triangles = [], [], [], []
    for way, corners in faces:
        spokes = corners - corners.mean(0)
        turned = np.cross(way, spokes[0])
        corners = corners[np.argsort(np.arctan2(spokes @ turned, spokes @ np.cross(turned, way)))]  # seen from outside
        axis = max((2, 0, 1), key=lambda a: abs(way[a]))
        s = math.copysign(1.0, way[axis])
        across = np.array({2: ((1, 0, 0), (0, -s, 0)), 0: ((0, s, 0), (0, 0, -1)), 1: ((-s, 0, 0), (0, 0, -1))}[axis])  # right, and down
        triangles += [(len(points), len(points) + i, len(points) + i + 1) for i in range(1, len(corners) - 1)]
        points += list(corners)
        normals += [way] * len(corners)
        uvs += list((corners @ across.T + np.abs(across) @ half) / (np.abs(across) @ tile))
    mesh = spec.add_mesh(name=name)
    mesh.uservert, mesh.usernormal, mesh.usertexcoord = (np.float32(a).ravel() for a in (points, normals, uvs))
    mesh.userface = np.int32(triangles).ravel()
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL


def sign(text: str, board: Sequence[float], ink: Sequence[float], aspect: float) -> np.ndarray:
    """`text` as large as it goes, in `ink` on a board `aspect` times as wide as it is high."""
    from PIL import Image, ImageDraw, ImageFont

    board, ink = (tuple(round(255 * c) for c in colour[:3]) for colour in (board, ink))
    high, wide = 128, max(64, min(1024, round(128 * aspect)))
    picture = Image.new("RGB", (wide, high), board)
    draw = ImageDraw.Draw(picture)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=ImageFont.load_default(100))
    size = 100 * min(0.88 * wide / (right - left), 0.7 * high / (bottom - top))
    draw.text((wide / 2, high / 2), text, fill=ink, font=ImageFont.load_default(size), anchor="mm", stroke_width=size / 40)
    return np.asarray(picture)
