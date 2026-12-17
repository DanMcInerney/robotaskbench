"""A world's look as MuJoCo's renderer draws it: the visual model, built offline from the world's render scene with
Blender. The cameras draw it (rtb/mujoco/visual.py); nothing at run time needs Blender.

    python -m rtb world house      # the render scene, then its visual model

- `build_visual(world)`: Blender exports the render scene (`bl_export.py`): every rendered triangle in world
  coordinates, with its normals, UVs and material. `assemble` then needs no Blender: each object's triangles are
  decimated within TOL_M, then merged by material into one mesh each, but for the objects a run may leave out (`hideable`: the
  places of per-seed things, and the ceiling, its lamps and roofs, which the plan view hides), which keep meshes of
  their own. Base-colour images become JPEGs of at most TEX_PX (a JPEG source that size or less copied as it is); a
  constant colour is turned from Blender's linear RGB into the sRGB that MuJoCo's colours are. The lights come along.
- `build_people_visual()`: the baked people and pet (people.py) the same way, a mesh group per pose.

Each is cached under `cache_dir("visuals")`, keyed by what it is built from: a world's by its render scene's key (the
layout and its assets, scene.py) and this module's, the exporter's and the decimator's code; the people's by the
library's. A sealed
world's container reads them from the render cache, mounted read-only, so the host builds them first
(rtb/trial/trial.py's `prepare_camera`). Files:
- `model.npz`: V, N, UV (float32; UV's v already runs down the image, as MuJoCo's textures do), F, FC (int32 triangles:
  indices into V, and into N and UV) of every mesh, back to back, and M, the meshes' table: (group, material, v0, nv,
  c0, nc, f0, nf). Group 0 is always drawn; another is an object's or a pose's name (`groups`).
- `model.json`: `groups`, `materials` (rgba, image, roughness, metallic, emission, kind), `lights` (Blender's: at,
  energy, colour, size), `open_sky` and the build's stats; `tex/*.jpg`; `done` once complete.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from ..core.world import WorldMap
from . import HERE, cache_dir, decimate, run_script

TEX_PX = 1024  # base-colour images are downscaled to at most this
JPEG_QUALITY = 95  # a downscaled image's, saved as JPEG
TOL_M = 0.001  # the decimation's tolerance (decimate.py): how far a corner may move from its triangle's plane
NEAR_LAMP_M = 0.5  # within this of a lamp the tolerance falls with the distance (`_decimated`: its shadow)
STALE_S = 7 * 24 * 3600  # a superseded visual model is deleted once it is this old: the machine's other checkouts may
# still read it until they move past this tree's code, which a day did not cover


def _code_key() -> bytes:
    return (HERE / "bl_export.py").read_bytes() + Path(__file__).read_bytes() + (HERE / "decimate.py").read_bytes()


def visual_dir(world: WorldMap) -> Path:
    from .scene import scene_file

    key = hashlib.sha256(scene_file(world).parent.name.encode() + _code_key())
    if "layout" in world.extra:
        key.update((HERE.parent / "render" / "native_scene.py").read_bytes())
    h = key.hexdigest()[:16]
    return cache_dir().joinpath("visuals", f"{world.name}-{h}")  # made by its build: a container's cache is read-only


def people_visual_dir() -> Path:
    from .people import library_path

    h = hashlib.sha256(library_path().stem.encode() + _code_key()).hexdigest()[:10]
    return cache_dir().joinpath("visuals", f"people-{h}")


def hideable(world: WorldMap) -> set[str]:
    """The render objects a run may leave out: every place of a per-seed thing (rtb/mujoco/camera.py's
    `hidden_models`), and what a view from above hides (`overhead_names`)."""
    from ..core.layout import fixture_boxes, overhead_names
    from ..core.world_layout import layout_of, resolved_placements

    layout = layout_of(world)
    return ({p.name for p in resolved_placements(layout)[0] + fixture_boxes(layout) if p.choice is not None}
            | set(overhead_names(layout)))


def build_visual(world: WorldMap | str, force: bool = False, *, use_blender: bool = False,
                 auto_fetch: bool = False) -> Path:
    """The world's visual model, compiled natively without Blender by default (or via Blender when `use_blender=True`
    or when tests replace `run_script`)."""
    from ..core.world_layout import layout_of
    from .scene import build_scene

    if isinstance(world, str):
        world = WorldMap.load(world)
    out = visual_dir(world)
    if (out / "done").exists() and not force:
        return out
    use_native = (not use_blender
                  and isinstance(world, WorldMap)
                  and "layout" in getattr(world, "extra", {})
                  and getattr(run_script, "__module__", "") == "rtb.blender")
    if use_native:
        from ..render.native_scene import build_visual_native

        build_visual_native(world, out, force=force, auto_fetch=auto_fetch)
    else:
        keep = hideable(world)
        _build(out, lambda: build_scene(world), lambda root: root if root in keep else "",
               {"open_sky": not layout_of(world).ceiling}, force)
    for old in out.parent.glob(f"{world.name}-*"):  # superseded models of this world, as scene.py drops scenes
        if old != out and time.time() - old.stat().st_mtime > STALE_S:
            shutil.rmtree(old, ignore_errors=True)
    return out


def build_visuals(case, seed: int) -> None:
    """What a case's cameras read from the render cache, each built when missing: its world's visual model and, where
    it has movers, the people's. The host builds them before whatever draws starts: a world's container has no Blender,
    and its cache is read-only."""
    world = WorldMap.load(case.world).for_seed(seed)
    if "layout" not in world.extra:
        raise ValueError(f"world {world.name} has no render scene (no layout); its robots cannot have cameras")
    build_visual(world)
    if case.movers:
        build_people_visual()


def build_people_visual(force: bool = False) -> Path:
    """The people and pet's visual model, a group per pose, built (with the library) when missing."""
    from .people import build_library

    out = people_visual_dir()
    if (out / "done").exists() and not force:
        return out
    _build(out, build_library, lambda root: root, {}, force, link_meshes=True)
    return out


def _build(out: Path, blend_of, group_of, extra: dict, force: bool, link_meshes: bool = False) -> None:
    from .scene import _build_lock

    out.mkdir(parents=True, exist_ok=True)
    with _build_lock(out / "build.lock"):  # another process's build of the same model: wait for it, then use it
        if (out / "done").exists() and not force:
            return
        (out / "done").unlink(missing_ok=True)
        blend = blend_of()
        t0 = time.perf_counter()
        raw = out / "raw"
        stats = run_script("bl_export.py", {"out": str(raw), "link_meshes": link_meshes}, blend=blend,
                           log=out / "export.log")
        assemble(out, raw, group_of, extra, stats, t0)
        shutil.rmtree(raw, ignore_errors=True)
        (out / "done").write_text(json.dumps(stats), encoding="utf-8")


def assemble(out: Path, raw: Path, group_of, extra: dict, stats: dict, t0: float | None = None) -> None:
    """The visual model's files in `out` from Blender's export in `raw` (needs no Blender): the export decimated
    (`_decimated`), merged by material (`_merge`), its textures as JPEG (`_materials`)."""
    t0 = time.perf_counter() if t0 is None else t0
    info = json.loads((raw / "scene.json").read_text(encoding="utf-8"))
    with np.load(raw / "geometry.npz") as exported:
        stats["exported_triangles"] = int(len(exported["F"]))
        lamps = np.array([li["at"] for li in info["lights"]], np.float64).reshape(-1, 3)
        arrays, groups, table = _merge(_decimated(exported, TOL_M, lamps), info["roots"], group_of)
    materials = _materials(info["materials"], out / "tex")
    np.savez(out / "model.npz", M=np.array(table, np.int64), **arrays)
    stats.update({"triangles": int(len(arrays["F"])), "tol_mm": TOL_M * 1000, "meshes": len(table),
                  "groups": len(groups) - 1, "build_s": round(time.perf_counter() - t0, 1),
                  "model_mb": round((out / "model.npz").stat().st_size / 2**20, 1),
                  "textures": len(list((out / "tex").glob("*.jpg"))),
                  "texture_mb": round(sum(f.stat().st_size for f in (out / "tex").glob("*.jpg")) / 2**20, 1)})
    (out / "model.json").write_text(json.dumps({"groups": groups, "materials": materials,
                                                "lights": info["lights"], **extra, "stats": stats}),
                                    encoding="utf-8")


def _decimated(g, tol: float, lamps: np.ndarray) -> dict:
    """The export with fewer triangles, in its own form (V, N, UV, F, FN and the chunks' table C), each chunk (one
    object's triangles of one material) decimated within `tol` metres (decimate.py), its texture seams, borders and
    creases kept. An object's vertices are welded by position first (Blender's glTF keeps them apart at seams and
    sharp edges), and a chunk's border with another is a border to the decimator, so no crack opens between two
    materials or objects. A flat-shaded triangle that changes shape takes its new face's normal.

    Near a lamp (`lamps`, the ceiling panels' places) the tolerance falls with the distance, to nothing at the lamp
    (`NEAR_LAMP_M`): the lamp nearest the camera casts the picture's shadow, and an edge moved a millimetre a few
    centimetres from it moves its shadow tens of centimetres on a floor metres away (seen on 29 November in the
    depot). So no shadow on a surface R metres from its lamp moves more than `tol` times R / NEAR_LAMP_M."""
    V, N, UV, F, FN = (np.asarray(g[k]) for k in ("V", "N", "UV", "F", "FN"))
    C = np.asarray(g["C"], np.int64)
    if not len(F):
        return {"V": V, "N": N, "UV": UV, "F": F, "FN": FN, "C": C}
    of_v, of_c, of_f = (np.repeat(np.arange(len(C)), C[:, k]) for k in (3, 5, 7))
    rec = np.zeros(len(V), np.dtype([("root", np.int64), ("at", np.float32, 3)]))
    rec["root"], rec["at"] = C[of_v, 0], V + 0.0  # + 0.0: a negative zero is the same place
    _, first, weld = np.unique(rec.view(np.dtype((np.void, 20))).ravel(), return_index=True, return_inverse=True)
    pos = V[first]
    rec = np.zeros(len(N), np.dtype([("chunk", np.int64), ("n", np.float32, 3), ("uv", np.float32, 2)]))
    rec["chunk"], rec["n"], rec["uv"] = of_c, np.round(N * 4096) / 4096 + 0.0, UV + 0.0
    _, first, corner = np.unique(rec.view(np.dtype((np.void, 28))).ravel(), return_index=True, return_inverse=True)
    nrm, uv = N[first], UV[first]
    rec2 = np.zeros(len(first), np.dtype([("chunk", np.int64), ("uv", np.float32, 2)]))
    rec2["chunk"], rec2["uv"] = rec["chunk"][first], rec["uv"][first]
    _, uv_of = np.unique(rec2.view(np.dtype((np.void, 16))).ravel(), return_inverse=True)
    del rec, rec2
    tri = weld.ravel()[F + C[of_f, 2][:, None]].astype(np.int32)
    att = corner.ravel()[FN + C[of_f, 4][:, None]].astype(np.int32)
    near = np.full(len(pos), NEAR_LAMP_M)
    for lamp in lamps:  # a few dozen panels: one pass over the vertices each
        near = np.minimum(near, np.linalg.norm(pos - lamp, axis=1))
    [stage] = decimate.simplify(pos, tri, att, uv_of.ravel()[att], nrm, of_f, tol * near / NEAR_LAMP_M)
    keep, tr, at = stage["keep"], stage["tri"], stage["att"]
    p0 = pos[tri[keep]].astype(np.float64)
    face0 = np.cross(p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0])
    face0 /= np.maximum(np.linalg.norm(face0, axis=1), 1e-30)[:, None]
    flat = (np.einsum("tcj,tj->tc", nrm[att[keep]].astype(np.float64), face0) > 0.999).all(1)  # drawn faceted
    corners_n = nrm[at].astype(np.float32)  # (kept, 3 corners, 3)
    moved = flat & (tr != tri[keep]).any(1)
    if moved.any():
        q = pos[tr[moved]].astype(np.float64)
        way = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-30)[:, None]
        corners_n[moved] = way[:, None, :].astype(np.float32)
    out = {k: [] for k in ("V", "N", "UV", "F", "FN")}
    rows = []
    chunk_of = of_f[keep]
    order = np.argsort(chunk_of, kind="stable")
    starts = np.searchsorted(chunk_of[order], np.arange(len(C) + 1))
    nv = nc = nf = 0
    for c in range(len(C)):
        idx = order[starts[c]:starts[c + 1]]
        used, f = np.unique(tr[idx], return_inverse=True)
        n, t, fn = _dedupe(corners_n[idx].reshape(-1, 3), uv[at[idx]].reshape(-1, 2),
                           np.arange(3 * len(idx), dtype=np.int32).reshape(-1, 3))
        for k, a in (("V", pos[used]), ("N", n), ("UV", t), ("F", f.reshape(-1, 3)), ("FN", fn)):
            out[k].append(a)
        rows.append((int(C[c, 0]), int(C[c, 1]), nv, len(used), nc, len(n), nf, len(idx)))
        nv, nc, nf = nv + len(used), nc + len(n), nf + len(idx)
    arrays = {k: np.concatenate(v).astype(np.int32 if k in ("F", "FN") else np.float32) for k, v in out.items()}
    return {**arrays, "C": np.array(rows, np.int64).reshape(-1, 8)}


def _merge(g, roots: list[str], group_of) -> tuple[dict, list[str], list[tuple]]:
    """The export's chunks merged into one mesh per (group, material), each corner's (normal, UV) pair kept once."""
    V, N, UV, F, FN, C = (g[k] for k in ("V", "N", "UV", "F", "FN", "C"))
    groups = [""]
    by: dict[tuple[int, int], list] = {}
    for r, m, v0, nv, c0, nc, f0, nf in C:
        name = group_of(roots[r])
        if name not in groups:
            groups.append(name)
        by.setdefault((groups.index(name), int(m)), []).append((v0, nv, c0, nc, f0, nf))
    out = {k: [] for k in ("V", "N", "UV", "F", "FC")}
    table, nv_all, nc_all, nf_all = [], 0, 0, 0
    for (grp, m), chunks in sorted(by.items()):
        vs, fs, cs, ns, uvs, ov, oc = [], [], [], [], [], 0, 0
        for v0, nv, c0, nc, f0, nf in chunks:
            vs.append(V[v0:v0 + nv])
            ns.append(N[c0:c0 + nc])
            uvs.append(UV[c0:c0 + nc])
            fs.append(F[f0:f0 + nf] + ov)
            cs.append(FN[f0:f0 + nf] + oc)
            ov, oc = ov + nv, oc + nc
        n, uv, fc = _dedupe(np.concatenate(ns), np.concatenate(uvs), np.concatenate(cs))
        uv = uv.copy()
        uv[:, 1] = 1.0 - uv[:, 1]  # Blender's v runs up the image; MuJoCo's texture rows run down
        v, f = np.concatenate(vs), np.concatenate(fs)
        for k, a in (("V", v), ("N", n), ("UV", uv), ("F", f), ("FC", fc)):
            out[k].append(a)
        table.append((grp, m, nv_all, len(v), nc_all, len(n), nf_all, len(f)))
        nv_all, nc_all, nf_all = nv_all + len(v), nc_all + len(n), nf_all + len(f)
    arrays = {k: np.concatenate(v).astype(np.int32 if k in ("F", "FC") else np.float32) for k, v in out.items()}
    return arrays, groups, table


def _dedupe(N: np.ndarray, UV: np.ndarray, FC: np.ndarray):
    """One copy of each (normal, UV) pair a mesh's corners use; the triangles' corner indices remapped to them."""
    key = np.empty((len(N), 5), np.float32)
    key[:, :3] = np.round(N * 4096) / 4096
    key[:, 3:] = UV
    _, first, inv = np.unique(key.view(np.dtype((np.void, 20))).ravel(), return_index=True, return_inverse=True)
    return N[first], UV[first], inv.ravel()[FC].astype(np.int32)


def srgb(c: float) -> float:
    """A linear RGB channel (Blender's colours) as sRGB (MuJoCo's, which its renderer draws as they are)."""
    c = min(max(c, 0.0), 1.0)
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _materials(materials: list[dict], tex: Path) -> list[dict]:
    """The materials as the visual model keeps them: a constant colour in sRGB, an image as a JPEG under `tex` (the
    camera's loader reads it with Pillow: rtb/mujoco/visual.py). A JPEG source of at most TEX_PX a side is copied as
    it is, its bytes and so its pixels unchanged; any other is downscaled to TEX_PX or converted and saved at
    JPEG_QUALITY. Stops, naming them, when the scene's texture files are missing (they would draw untextured and the
    run go on)."""
    from PIL import Image

    tex.mkdir(exist_ok=True)
    missing = sorted({m["image"] for m in materials if m["image"] and not Path(m["image"]).exists()})
    if missing:
        raise FileNotFoundError(f"{len(missing)} of the scene's texture files are missing, e.g. {missing[:3]}")
    out = []
    for m in materials:
        row = {k: m[k] for k in ("name", "kind", "roughness", "metallic", "emission")}
        row["rgba"] = [*(srgb(c) for c in m["rgba"][:3]), float(m["alpha"])]
        if m["image"]:
            jpg = hashlib.sha1(m["image"].encode()).hexdigest()[:12] + ".jpg"
            if not (tex / jpg).exists():
                with Image.open(m["image"]) as im:
                    if im.format == "JPEG" and im.mode == "RGB" and max(im.size) <= TEX_PX:
                        shutil.copyfile(m["image"], tex / jpg)
                    else:
                        im = im.convert("RGB")
                        if max(im.size) > TEX_PX:
                            s = TEX_PX / max(im.size)
                            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))),
                                           Image.LANCZOS)
                        im.save(tex / jpg, quality=JPEG_QUALITY)
            row["image"] = jpg
        out.append(row)
    return out
