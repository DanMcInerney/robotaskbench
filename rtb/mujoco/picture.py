"""What a trial's cameras draw, in two kinds of model:
- the world's (`world_picture`): all that is fixed to it, the same for every trial, so it is compiled once, kept in the
  render cache and put on the GPU once;
- the trial's (`TrialPicture`): what can move or is the trial's own, each a mocap body that `poses` places from any
  `MjData`, the running trial's or a record's.

Colours in RTB's models are as a screen shows them (sRGB). A picture's are linear, as light adds up."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from ..core.cachefile import publish, temp_for
from ..core.paths import cache_dir, cache_root
from ..core.world import WorldMap
from ..hosts.machine import file_lock
from ..render.filament import PARK_Z, model_bytes
from ..render.pixels import load_rgb, srgb_to_linear
from . import people
from .geoms import colours

PIECE_FACES = 60_000  # of a trial's models, sent to the GPU one after another: a robot whole held others up 200 ms
KEPT_S = 7 * 86400.0  # a world's picture nobody has used for this long goes
PLAIN = 0.38, 0.08  # the roughness and metallic of what says none
_ROLES = mujoco.mjtTextureRole
_MESH = mujoco.mjtGeom.mjGEOM_MESH


def linear(rgba) -> list[float]:
    return [*(srgb_to_linear(c) for c in rgba[:3]), float(rgba[3]) if len(rgba) > 3 else 1.0]


def world_picture(world: WorldMap, seed: int) -> Path:
    from ..places import compiler

    compiler.fetch(world)
    place = world.extra["place"]
    made_of = place, compiler.inputs(world), seed if place.get("randomize") else None
    key = hashlib.sha256(json.dumps([mujoco.__version__, _drawn_by(), made_of], sort_keys=True).encode()).hexdigest()[:16]
    path = cache_root() / "pictures" / f"{world.name}-{key}.mjb"
    if _used(path):
        return path
    # Trials that start together share one, in whichever processes: making the house's takes 2.4 GB
    with file_lock(cache_dir("locks") / "pictures.lock"):
        if _used(path):
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        for old in path.parent.glob("*.mjb"):  # each change of the code or a world leaves one behind, up to 150 MB
            with contextlib.suppress(FileNotFoundError):  # another process took it
                if time.time() - old.stat().st_mtime > KEPT_S:
                    old.unlink()
        spec = compiler.picture(world, seed)
        for material in spec.materials:
            if not material.textures[_ROLES.mjTEXROLE_RGB]:
                material.rgba = linear(material.rgba)
        partial = temp_for(path)
        mujoco.mj_saveModel(spec.compile(), str(partial), None)
        publish(partial, path)
        return path


def _used(path: Path) -> bool:
    """Whether the picture is there, and if so it was used now."""
    if there := path.is_file():
        with contextlib.suppress(OSError):  # a world's container has the cache read-only
            os.utime(path)
    return there


def _drawn_by() -> str:
    here = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for source in (Path(__file__), *(here / "core").glob("materials.*"), *sorted((here / "places").glob("*.py")), *sorted((here / "render").glob("*.py")),
                   *sorted((here / "places/lights").iterdir())):
        digest.update(source.read_bytes())
    return digest.hexdigest()


class _Piece:
    def __init__(self) -> None:
        self.spec, self.faces = mujoco.MjSpec(), 0
        self.named: dict = {}  # what its geoms share, by what it was made from
        self.bodies: dict = {}

    def body(self, key):
        if key not in self.bodies:
            self.bodies[key] = self.spec.worldbody.add_body(mocap=True, pos=[0, 0, PARK_Z])
        return self.bodies[key]

    def once(self, key, make) -> str:
        if key not in self.named:
            self.named[key] = make(f"{len(self.named)}")
        return self.named[key]

    def texture(self, pixels: np.ndarray, *, srgb: bool, name: str) -> str:
        t = self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, height=pixels.shape[0],
                                  width=pixels.shape[1], nchannel=pixels.shape[2])
        t.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
        t.data = pixels.tobytes()
        return name

    def mesh(self, name: str, V, F, N=(), UV=()) -> str:
        """As the bytes of MuJoCo's own mesh file: number by number, it holds Python's lock 40 ms for a robot's part."""
        m = self.spec.add_mesh(name=name, file=f"{name}.msh")
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        counts = np.array([len(V), len(N), len(UV), len(F)], np.int32)
        self.spec.assets[m.file] = b"".join(np.ascontiguousarray(a, kind).tobytes() for a, kind in (
            (counts, np.int32), (V, np.float32), (N, np.float32), (UV, np.float32), (F, np.int32)))
        self.faces += len(F)
        return name


class TrialPicture:
    """What `model` has besides the world, but its geoms `hidden` (a camera's own housing), in `models` of a few faces
    each."""

    def __init__(self, model: mujoco.MjModel, hidden=frozenset()):
        self.model = model
        self._pieces = [_Piece()]
        cast, colour = people.cast(model), colours(model)
        seen = (model.geom_group <= 2) & (model.geom_bodyid > 0) & ~np.isin(model.geom_bodyid, list(cast))
        for g in np.flatnonzero(seen).tolist():
            if g not in hidden and colour[g, 3] > 0:
                self._geom(g, int(model.geom_matid[g]), colour[g])
        for body, character in cast.items():
            self._person(body, character)
        self.models = [model_bytes(p.spec.compile()) for p in self._pieces]
        keys = [key for p in self._pieces for key in p.bodies]
        self._bodies = np.array([body for body, _ in keys], int)
        self._people = [(np.flatnonzero(self._bodies == body), np.array([pose for b, pose in keys if b == body]),
                         people.Walker(people.library_info()["characters"][who])) for body, who in cast.items()]
        del self._pieces

    def _room(self, faces: int) -> _Piece:
        if self._pieces[-1].faces and self._pieces[-1].faces + faces > PIECE_FACES:
            self._pieces.append(_Piece())
        return self._pieces[-1]

    def _geom(self, g: int, mat: int, rgba) -> None:
        m, kind = self.model, int(self.model.geom_type[g])
        k = int(m.geom_dataid[g]) if kind == _MESH else -1
        piece = self._pieces[-1] if ("mesh", k) in self._pieces[-1].named else self._room(int(m.mesh_facenum[k]) if k >= 0 else 0)
        textures = {role: int(m.mat_texid[mat, role]) for role in (_ROLES.mjTEXROLE_RGB, _ROLES.mjTEXROLE_NORMAL, _ROLES.mjTEXROLE_ORM)
                    if mat >= 0 and m.mat_texid[mat, role] >= 0 and m.tex_type[m.mat_texid[mat, role]] == mujoco.mjtTexture.mjTEXTURE_2D}

        def texture(name: str, t: int) -> str:
            h, w, n = int(m.tex_height[t]), int(m.tex_width[t]), int(m.tex_nchannel[t])
            pixels = m.tex_data[m.tex_adr[t]:m.tex_adr[t] + h * w * n].reshape(h, w, n)
            return piece.texture(pixels, srgb=m.tex_colorspace[t] == mujoco.mjtColorSpace.mjCOLORSPACE_SRGB, name=name)

        def material(name: str) -> str:
            made = piece.spec.add_material(name=name)
            made.rgba = list(rgba) if _ROLES.mjTEXROLE_RGB in textures else linear(rgba)
            made.roughness, made.metallic = PLAIN
            if mat >= 0:
                if m.mat_roughness[mat] >= 0:
                    made.roughness, made.metallic = float(m.mat_roughness[mat]), max(0.0, float(m.mat_metallic[mat]))
                made.emission = min(1.0, float(m.mat_emission[mat]))
                made.texrepeat, made.texuniform = m.mat_texrepeat[mat], bool(m.mat_texuniform[mat])
            for role, t in textures.items():
                made.textures[role] = piece.once(("texture", t), lambda n, t=t: texture(f"t{n}", t))
            return name

        def mesh(name: str) -> str:
            V = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]]
            at = slice(m.mesh_faceadr[k], m.mesh_faceadr[k] + m.mesh_facenum[k])
            F = m.mesh_face[at]
            if not textures or m.mesh_texcoordnum[k] <= 0:
                return piece.mesh(name, V, F)
            corners, faces = np.unique(np.stack([F, m.mesh_facenormal[at], m.mesh_facetexcoord[at]], -1).reshape(-1, 3),
                                       axis=0, return_inverse=True)
            return piece.mesh(name, V[corners[:, 0]], faces.reshape(-1, 3), m.mesh_normal[m.mesh_normaladr[k]:][corners[:, 1]],
                              m.mesh_texcoord[m.mesh_texcoordadr[k]:][corners[:, 2]])

        look = ("material", mat) if mat >= 0 else ("rgba", *np.round(rgba, 3).tolist())
        shape = {"size": m.geom_size[g]} if k < 0 else {"meshname": piece.once(("mesh", k), lambda n: mesh(f"m{n}"))}
        piece.body((int(m.geom_bodyid[g]), None)).add_geom(
            type=mujoco.mjtGeom(kind), pos=m.geom_pos[g], quat=m.geom_quat[g], contype=0, conaffinity=0, mass=0.001,
            material=piece.once(look, lambda n: material(f"a{n}")), **shape)

    def _person(self, body: int, character: str) -> None:
        for pose, parts in enumerate(people.meshes(character)):
            for look, mesh in parts:
                piece = self._room(len(mesh["F"]))

                def material(name: str, look=look, piece=piece) -> str:
                    made = piece.spec.add_material(name=name)
                    made.rgba, made.roughness, made.metallic = linear(look["rgba"]), look.get("roughness", 0.65), look.get("metallic", 0.0)
                    if look.get("image"):
                        made.rgba = [1.0] * 4
                        made.textures[_ROLES.mjTEXROLE_RGB] = piece.once(
                            look["image"], lambda n: piece.texture(load_rgb(Path(look["image"]), 512), srgb=True, name=f"t{n}"))
                    return name

                name = piece.once((character, pose, len(piece.named)), lambda n: piece.mesh(f"m{n}", **mesh))
                piece.body((body, pose)).add_geom(
                    type=_MESH, meshname=name, contype=0, conaffinity=0, mass=0.001,
                    material=piece.once((character, look.get("image"), *look["rgba"]), lambda n: material(f"a{n}")))

    def poses(self, data: mujoco.MjData) -> np.ndarray:
        """Where every body of `models` is in `data`: x, y, z and a quaternion each."""
        out = np.concatenate([data.xpos[self._bodies], data.xquat[self._bodies]], axis=1)
        for rows, pose, walker in self._people:
            x, y = out[rows[0], :2]
            half = np.arctan2(out[rows[0], 6], out[rows[0], 3]) + np.pi / 4  # they face -y in the library
            shown = pose == walker.update(x, y, float(data.time))
            out[rows, 2] = np.where(shown, 0.0, PARK_Z)
            out[rows, 3:] = np.cos(half), 0.0, 0.0, np.sin(half)
        return out
