"""A 3D model's file (.glb, .gltf, .obj or .stl) as arrays: z up, the bottom centre of its bounding box at the origin.
The collision shapes in worlds/assets/ are in the same frame."""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

from ..core.cachefile import write
from ..core.paths import cache_root
from ..render.pixels import linear_to_srgb

_NUMBERS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_UPRIGHT = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])  # glTF's up is y


class Paint(NamedTuple):
    """How a part looks: its colour (sRGB, with its opacity) or `image`, and its other maps' files."""

    name: str
    rgba: tuple[float, ...] = (0.72, 0.68, 0.62, 1.0)
    image: str | None = None
    normal: str | None = None
    orm: str | None = None  # shade, roughness and metal in one
    shade: str | None = None
    roughness: float = 0.6
    metallic: float = 0.0
    emission: float = 0.0


class Part(NamedTuple):
    """One material's triangles: `faces` of `points`, and each one's corners among `normals` and `uvs`, `corners`."""

    points: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    corners: np.ndarray
    paint: Paint


class Model(NamedTuple):
    parts: tuple[Part, ...]
    size: np.ndarray


@lru_cache(maxsize=None)  # a world has fifty of one chair
def load_model(path: Path) -> Model:
    reader = {".glb": _gltf, ".gltf": _gltf, ".obj": _obj, ".stl": _stl}.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"{path}: not a .glb, .gltf, .obj or .stl file")
    if not (parts := reader(path)):
        raise ValueError(f"{path}: no triangles in it")
    low, high = (edge(np.array([edge(p.points, 0) for p in parts]), 0) for edge in (np.min, np.max))
    middle = np.array([*(low + high)[:2] / 2, low[2]])
    return Model(tuple(p._replace(points=(p.points - middle).astype(np.float32)) for p in parts), high - low)


def _bare(path: Path, points: np.ndarray, faces: np.ndarray) -> list[Part]:
    """A file with no look of its own takes the colour of what it is used for (`:paint`)."""
    return [Part(points, faces, *_flat(points, faces), Paint(f"{path.stem}:paint"))] if len(faces) else []


def _flat(points: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = points[faces]
    way = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-12)
    return np.repeat(way, 3, axis=0), np.zeros((3 * len(faces), 2)), np.arange(3 * len(faces)).reshape(-1, 3)


def _obj(path: Path) -> list[Part]:
    lines = [line.split() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()]
    points = np.array([line[1:4] for line in lines if line[:1] == ["v"]], float).reshape(-1, 3)
    around = [[int(corner.split("/")[0]) for corner in line[1:]] for line in lines if line[:1] == ["f"]]
    faces = [(a[0], a[i], a[i + 1]) for a in around for i in range(1, len(a) - 1)]
    faces = np.array(faces, np.int64).reshape(-1, 3)
    return _bare(path, points, np.where(faces > 0, faces - 1, faces + len(points)))


def _stl(path: Path) -> list[Part]:
    data = path.read_bytes()
    if len(data) >= 84 and len(data) == 84 + 50 * struct.unpack_from("<I", data, 80)[0]:
        points = np.frombuffer(data, np.dtype([("way", "<f4", 3), ("corners", "<f4", (3, 3)), ("_", "<u2")]), offset=84)["corners"].reshape(-1, 3).astype(float)
    else:
        points = np.array([line.split()[1:4] for line in data.decode(errors="ignore").splitlines() if line.split()[:1] == ["vertex"]], float).reshape(-1, 3)
    return _bare(path, points, np.arange(len(points)).reshape(-1, 3))


class _File:
    def __init__(self, path: Path):
        self.path, raw = path, path.read_bytes()
        within = b""
        if raw[:4] == b"glTF":
            at, chunks = 12, {}
            while at < len(raw):
                size, kind = struct.unpack_from("<II", raw, at)
                chunks[kind] = raw[at + 8:at + 8 + size]
                at += 8 + size
            raw, within = chunks[0x4E4F534A], chunks.get(0x004E4942, b"")
        self.doc = json.loads(raw)
        self.buffers = [self._bytes(b["uri"]) if "uri" in b else within for b in self.doc.get("buffers", ())]

    def _bytes(self, uri: str) -> bytes:
        return base64.b64decode(uri.split(",", 1)[1]) if uri.startswith("data:") else (self.path.parent / uri).read_bytes()

    def view(self, i: int) -> bytes:
        v = self.doc["bufferViews"][i]
        start = v.get("byteOffset", 0)
        return self.buffers[v["buffer"]][start:start + v["byteLength"]]

    def numbers(self, i: int) -> np.ndarray:
        a = self.doc["accessors"][i]
        kind, wide, many = np.dtype(_NUMBERS[a["componentType"]]), _WIDTHS[a["type"]], a["count"]
        apart = self.doc["bufferViews"][a["bufferView"]].get("byteStride") or wide * kind.itemsize
        found = np.ndarray((many, wide), kind, self.view(a["bufferView"]), a.get("byteOffset", 0), (apart, kind.itemsize))
        return np.maximum(found / np.iinfo(kind).max, -1.0) if a.get("normalized") else found

    def image(self, texture: dict | None) -> str | None:
        """The file of an image: its own, or one made of what is in the model."""
        if texture is None:
            return None
        image = self.doc["images"][self.doc["textures"][texture["index"]]["source"]]
        uri = image.get("uri", "")
        if uri and not uri.startswith("data:"):
            return str(found) if (found := (self.path.parent / uri).resolve()).exists() else None
        data = self._bytes(uri) if uri else self.view(image["bufferView"])
        name = f"{hashlib.sha1(data).hexdigest()[:12]}{'.png' if data[:4] == b'\x89PNG' else '.jpg'}"
        for folder in (cache_root() / "assets" / "within", Path(tempfile.gettempdir()) / "rtb-assets-within"):
            try:
                if not (folder / name).exists():
                    folder.mkdir(parents=True, exist_ok=True)
                    write(folder / name, data)
                return str(folder / name)
            except OSError:  # a world's container has the cache read-only
                continue
        return None

    def paint(self, i: int | None) -> Paint:
        if i is None:
            return Paint(f"{self.path.stem}:paint")
        m = self.doc["materials"][i]
        pbr, more = m.get("pbrMetallicRoughness", {}), m.get("extensions", {})
        *colour, opacity = pbr.get("baseColorFactor", (1, 1, 1, 1))
        image, orm = self.image(pbr.get("baseColorTexture")), self.image(pbr.get("metallicRoughnessTexture"))
        found = Paint(f"{self.path.stem}:{m.get('name', i)}", (*((1.0, 1.0, 1.0) if image else map(linear_to_srgb, colour)), opacity), image,
                      self.image(m.get("normalTexture")), orm, self.image(m.get("occlusionTexture")), pbr.get("roughnessFactor", 0.6), pbr.get("metallicFactor", 0.0),
                      max(m.get("emissiveFactor", (0,))) * more.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
        if more.get("KHR_materials_transmission", {}).get("transmissionFactor", 0) > 0.5 and not image:
            return found._replace(rgba=(*found.rgba[:3], min(opacity, 0.2)), normal=None, orm=None, shade=None, roughness=0.05, metallic=0.08)
        return found


def _gltf(path: Path) -> list[Part]:
    file, parts = _File(path), []
    nodes = file.doc.get("nodes", [])
    scene = file.doc["scenes"][file.doc.get("scene", 0)]["nodes"] if file.doc.get("scenes") else set(range(len(nodes))) - {c for n in nodes for c in n.get("children", ())}
    paints = lru_cache(maxsize=None)(file.paint)

    def visit(node: dict, above: np.ndarray) -> None:
        here = above @ _placed(node)
        turn = here[:3, :3]
        for prim in file.doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            has = prim["attributes"]
            if prim.get("mode", 4) != 4 or "POSITION" not in has:
                continue
            points = file.numbers(has["POSITION"]) @ turn.T + here[:3, 3]
            faces = (file.numbers(prim["indices"]).astype(np.int64) if "indices" in prim else np.arange(len(points))).reshape(-1, 3)
            if np.linalg.det(turn) < 0:  # mirrored
                faces = faces[:, ::-1]
            normals, uvs, corners = _flat(points, faces)
            if "TEXCOORD_0" in has:
                uvs = file.numbers(has["TEXCOORD_0"])
                uvs = uvs if "NORMAL" in has else uvs[faces.ravel()]
            elif "NORMAL" in has:
                uvs = np.zeros((len(points), 2))
            if "NORMAL" in has:
                normals, corners = file.numbers(has["NORMAL"]) @ np.linalg.inv(turn), faces
                normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            if len(faces):
                parts.append(Part(points, faces, normals, uvs, corners, paints(prim.get("material"))))
        for child in node.get("children", ()):
            visit(nodes[child], here)

    for root in scene:
        visit(nodes[root], _UPRIGHT)
    return parts


def _placed(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], float).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    turn, out = np.empty(9), np.eye(4)
    mujoco.mju_quat2Mat(turn, np.array([w, x, y, z], float))
    out[:3, :3] = turn.reshape(3, 3) * node.get("scale", (1, 1, 1))
    out[:3, 3] = node.get("translation", (0, 0, 0))
    return out
