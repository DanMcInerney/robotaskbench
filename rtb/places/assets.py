"""3D models as a world's props and a task's objects: one of Poly Haven's (`asset: dining_chair_02`), or a file beside
the world or the case (`asset: ./mug.glb`). One in worlds/assets/ has collision shapes made beforehand (catalog.py); any
other touches as its convex hull."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..core.paths import cache_root
from ..core.root import REPO
from ..render.pixels import load_rgb
from .models import Paint, load_model

SHAPES = REPO / "worlds" / "assets"
_ROLE, _GEOM = mujoco.mjtTextureRole, mujoco.mjtGeom


@dataclass(frozen=True)
class Asset:
    name: str
    path: Path | None  # None: it isn't downloaded, so it can be met and not seen
    known: dict | None  # its size and collision shapes, where they were made beforehand

    @property
    def size(self) -> np.ndarray:
        return np.maximum(self.known["bbox"] if self.known else load_model(self.path).size, 1e-5)


def models_root() -> Path:
    return cache_root() / "assets" / "polyhaven" / "models"


def resolve_asset(name: str, *, beside: Path | None = None) -> Asset:
    for folder in filter(None, (beside, Path.cwd(), REPO)):
        if (path := (folder / name).resolve()).is_file():
            if path.suffix.lower() == ".gltf":
                raise ValueError(f"{name}: a .gltf keeps its shapes and textures in other files, which would be left "
                                 "behind when the world is used elsewhere: save it as one .glb")
            return Asset(name, path, None)
    path = next(iter(sorted((models_root() / name).glob("*.gl*"))), None)
    if (known := _known(name)) or path:
        return Asset(name, path, known)
    raise FileNotFoundError(f"no 3D model {name!r}: neither a .glb, .obj or .stl file nor one of Poly Haven's that is here (`rtb assets search`, "
                            f"or `rtb assets fetch {name}`)")


@lru_cache(maxsize=None)
def _known(name: str) -> dict | None:
    path = SHAPES / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _once(kind: str, *key: Any) -> str:
    """The name of what is made from `key`, so that a model has each asset's meshes and textures once."""
    return f"asset_{kind}_{hashlib.sha1(repr(key).encode()).hexdigest()[:12]}"


def _texture(spec: mujoco.MjSpec, key: tuple, pixels: np.ndarray, *, srgb: bool = False) -> str:
    name = _once("texture", key)
    if spec.texture(name) is None:
        t = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, width=pixels.shape[1], height=pixels.shape[0], nchannel=3)
        t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
        t.data = np.ascontiguousarray(pixels, np.uint8).tobytes()
    return name


def _surface(paint: Paint, px: int) -> np.ndarray | None:
    if not paint.orm and not paint.shade:
        return None
    if not paint.orm:
        shade = load_rgb(Path(paint.shade), px)[..., 0]
        return np.stack([shade, np.full_like(shade, 255 * paint.roughness), np.full_like(shade, 255 * paint.metallic)], axis=-1)
    out = load_rgb(Path(paint.orm), px).copy()
    shade = load_rgb(Path(paint.shade), px)[..., 0] if paint.shade and paint.shade != paint.orm else None
    if shade is not None and shade.shape == out.shape[:2]:
        out[..., 0] = shade
    elif not paint.shade:  # a model with none leaves that part of the image black
        out[..., 0] = 255
    return out


def _material(spec: mujoco.MjSpec, paint: Paint, px: int) -> str:
    name = _once("material", paint, px)
    if spec.material(name) is None:
        surface = _surface(paint, px // 2)
        m = spec.add_material(name=name, rgba=paint.rgba, emission=min(1.0, 0.45 * paint.emission),
                              roughness=1.0 if surface is not None else max(0.04, paint.roughness), metallic=1.0 if surface is not None else paint.metallic)
        if paint.image:
            m.textures[_ROLE.mjTEXROLE_RGB] = _texture(spec, (paint.image, px), load_rgb(Path(paint.image), px), srgb=True)
        if paint.normal:
            m.textures[_ROLE.mjTEXROLE_NORMAL] = _texture(spec, (paint.normal, px), load_rgb(Path(paint.normal), px // 2))
        if surface is not None:
            m.textures[_ROLE.mjTEXROLE_ORM] = _texture(spec, (paint.orm, paint.shade, px), surface)
    return name


def _drawn(spec: mujoco.MjSpec, asset: Asset, scale: np.ndarray, lift: float, px: int, colour: Sequence[float] | None) -> list[tuple[str, str]]:
    """As (mesh, material) of `spec`."""
    if asset.path is None:
        raise FileNotFoundError("the worlds' 3D models aren't downloaded: run `rtb setup`")
    parts = []
    for i, part in enumerate(load_model(asset.path).parts):
        name = _once("mesh", str(asset.path), i, scale.round(5).tolist(), lift)
        if spec.mesh(name) is None:
            pairs, faces = np.unique(part.faces.ravel() * len(part.normals) + part.corners.ravel(), return_inverse=True)  # MuJoCo has one normal to a point
            point, corner = np.divmod(pairs, len(part.normals))
            normals = part.normals[corner] / scale
            mesh = spec.add_mesh(name=name)
            mesh.uservert = (part.points[point] * scale + (0.0, 0.0, lift)).astype(np.float32).ravel()
            mesh.usernormal = (normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)).astype(np.float32).ravel()
            mesh.usertexcoord = part.uvs[corner].astype(np.float32).ravel()
            mesh.userface = faces.astype(np.int32)
            mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        paint = part.paint
        if colour is not None and paint.name.endswith(":paint"):  # the part in the colour of what it is used for
            paint = paint._replace(rgba=(*colour[:3], 1.0))
        parts.append((name, _material(spec, paint, px)))
    return parts


def add_asset(spec: mujoco.MjSpec, body, asset: Asset, name: str, *, size: Sequence[float] | None = None, height: float | None = None,
              scale: float | Sequence[float] | None = None, centred: bool = False, touched: bool = True, mass: float = 0.0,
              each: Callable[[Any], None] = lambda geom: None, drawn: bool = True, shaped: bool = True, colour: Sequence[float] | None = None,
              px: int = 1024, **at) -> None:
    """`drawn`: what a camera draws of it. `shaped`: what touches it and what a laser meets. `touched`: False leaves its
    shapes to the lasers. `centred`: about its middle, not on its bottom. `each` is called with each of its shapes."""
    if scale is None:
        scale = height / asset.size[2] if height is not None else np.array(size) / asset.size if size is not None else 1.0
    scale = np.broadcast_to(np.array(scale, float), 3)
    full = asset.size * scale
    lift = -full[2] / 2 if centred else 0.0
    if drawn:
        for i, (mesh, material) in enumerate(_drawn(spec, asset, scale, lift, px, colour)):
            body.add_geom(name=f"{name}/vis_{i}", type=_GEOM.mjGEOM_MESH, meshname=mesh, material=material, contype=0, conaffinity=0, mass=0.0, **at)
    mode = asset.known["collision"]["mode"] if asset.known else "whole" if touched else "none"
    if not shaped or mode == "none":
        return
    how = {"rgba": [0.0] * 4, "group": 3} if drawn else {"rgba": [0.6, 0.55, 0.5, 1.0]}  # with no colour no laser meets it twice
    if not touched:
        how |= {"contype": 0, "conaffinity": 0}
    if mode == "box":
        x, y, z = at.pop("pos", (0.0, 0.0, 0.0))
        shapes, shares = [body.add_geom(name=f"{name}/col", type=_GEOM.mjGEOM_BOX, size=full / 2, pos=[x, y, z + lift + full[2] / 2], **how, **at)], [1.0]
    else:
        hulls = asset.known["collision"]["hulls"] if mode == "hulls" else [np.concatenate([p.points for p in load_model(asset.path).parts])]
        shapes, shares = [], []
        for i, hull in enumerate(hulls):
            points = np.array(hull, float) * scale + (0.0, 0.0, lift)
            mesh = _once("hull", asset.name, i, scale.round(5).tolist(), lift)
            if spec.mesh(mesh) is None:
                spec.add_mesh(name=mesh, uservert=points.astype(np.float32).ravel())
            shapes.append(body.add_geom(name=f"{name}/col_{i}", type=_GEOM.mjGEOM_MESH, meshname=mesh, **how, **at))
            shares.append(np.prod(np.maximum(np.ptp(points, axis=0), 1e-4)))
    for geom, share in zip(shapes, shares):
        if mass > 0:
            geom.mass = max(1e-4, mass * share / sum(shares))
        each(geom)


def search(words: str = "", *, online: bool = False) -> dict[str, dict]:
    """What a world can name whose name has every word. `online`: Poly Haven's models, for `rtb assets fetch`."""
    from ..core.materials import MATERIALS
    from .catalog import API, _get_json
    from .lighting import PRESETS

    def wanted(text: str) -> bool:
        return all(word in text.lower().replace("_", " ") for word in words.lower().replace("_", " ").split())

    if online:
        found = _get_json(f"{API}/assets?t=models")
        return {"online": {i: a["name"] for i, a in found.items() if wanted(" ".join((i, a["name"], *a["tags"], *a["categories"])))}}
    names = {p.stem for p in SHAPES.glob("*.json")} | {p.parent.name for p in models_root().glob("*/*.gl*")}
    return {"models": {i: " x ".join(f"{v:.2f}" for v in resolve_asset(i).size) + " m" for i in sorted(names) if wanted(i)},
            "materials": {i: m.touch for i, m in MATERIALS.items() if wanted(i)},
            "lights": {i: "indoors" if "fill" in p else "outdoors" for i, p in PRESETS.items() if wanted(i)}}
