"""Universal Full-PBR 3D Asset Catalog, Search, & `MjSpec` Compiler (`rtb/places/assets.py`).

Wires RTB's 110+ cached Poly Haven CC0 glTF models (with precomputed CoACD convex-hull collisions)
AND any external `.glb` / `.gltf` 3D mesh (CAD exports, Sketchfab, Objaverse, or AI image-to-3D)
directly into BOTH:
  - `Place` scene props (`PropSpec.asset` / `kind: "asset"` / `kind: "mesh"`)
  - Graspable free-body task objects (`ObjectSpec.asset` / `shape: "asset"` / `shape: "mesh"`)

Preserves 100% of multi-material PBR textures (sRGB Albedo + linear Normal + linear packed ORM),
smooth vertex normals, UVs, and real-world metric scale — with ZERO Blender invocations and full
read-only `/cache` Docker parity.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ..core.root import REPO

# Semantic domain keywords for instant offline asset search & categorization
_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("seating", ("chair", "sofa", "bench", "stool", "armchair", "seat")),
    ("table", ("table", "desk", "console", "nightstand", "cart")),
    ("lighting", ("lamp", "chandelier", "light", "fluorescent", "lantern")),
    ("kitchen", ("plate", "bowl", "pan", "kettle", "tea", "jug", "apple", "stove", "cutting_board", "wine", "coffee")),
    ("decor", ("plant", "vase", "frame", "mirror", "clock", "pillow", "tree", "planter", "duck")),
    ("storage", ("cabinet", "shelf", "shelves", "bookshelf", "rack", "drawer", "chest", "toolbox")),
    ("container", ("crate", "box", "barrel", "basket", "bin", "trash", "bucket", "bag", "tank", "bottle", "container")),
    ("office", ("laptop", "notebook", "clipboard", "book", "projector", "chalkboard", "television")),
    ("industrial", ("drill", "generator", "compressor", "hand_truck", "ladder", "extinguisher", "sign", "power_box", "utility_box", "camera")),
    ("outdoor", ("car", "hydrant", "street", "outdoor", "tree", "planter")),
    ("bedroom", ("bed", "nightstand", "pillow")),
)

_SEARCH_SYNONYMS: dict[str, tuple[str, ...]] = {
    "dining": ("dining", "table", "chair", "chandelier", "console", "wine", "plate", "bowl", "vase", "frame", "plant"),
    "living": ("sofa", "armchair", "coffee_table", "television", "plant", "lamp", "frame", "bookshelf", "pillow", "clock"),
    "kitchen": ("stove", "pan", "kettle", "cutting_board", "plate", "bowl", "tea", "apple", "jug", "cabinet", "wine"),
    "office": ("desk", "chair", "laptop", "lamp", "notebook", "clipboard", "bookshelf", "clock", "trash", "projector"),
    "workshop": ("drill", "tool", "chest", "drawer", "rack", "shelf", "crate", "barrel", "ladder", "generator", "compressor", "lamp"),
    "warehouse": ("crate", "box", "rack", "shelf", "barrel", "hand_truck", "cart", "ladder", "extinguisher", "sign", "lamp"),
    "hospital": ("cart", "chair", "bed", "cabinet", "clock", "sign", "bottle", "trash", "light", "fluorescent"),
    "street": ("car", "hydrant", "street_lamp", "bench", "planter", "trash", "utility_box", "power_box", "tree", "sign"),
    "bedroom": ("bed", "nightstand", "lamp", "clock", "frame", "mirror", "pillow", "plant", "armchair"),
    "furniture": ("table", "chair", "sofa", "bed", "cabinet", "shelf", "bookshelf", "desk", "console", "bench", "stool"),
    "dish": ("plate", "bowl", "tea", "jug", "pan"),
    "dishware": ("plate", "bowl", "tea", "jug", "pan"),
    "fruit": ("apple",),
    "food": ("apple", "tea", "wine", "plate", "bowl"),
    "light": ("lamp", "chandelier", "fluorescent"),
    "art": ("frame", "mirror", "vase", "clock"),
    "painting": ("frame",),
    "picture": ("frame",),
    "greenery": ("plant", "tree", "planter"),
    "flower": ("plant", "vase", "planter"),
    "vehicle": ("car", "hand_truck", "cart"),
    "bottle": ("wine", "bleach", "cleaner", "jug"),
    "storage": ("cabinet", "shelf", "shelves", "rack", "crate", "box", "drawer", "chest", "basket"),
}


@dataclass(frozen=True)
class ResolvedAsset:
    """Resolved 3D asset reference (Poly Haven model ID, local `.glb`/`.gltf`, or imported object package)."""

    ref: str
    kind: str  # "gltf" | "obj" | "stl" | "package_xml"
    path: Path
    collision_json: Path | None = None
    asset_id: str | None = None


def _cache_root() -> Path:
    return Path(os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb"))


def polyhaven_models_root() -> Path:
    return _cache_root() / "assets" / "polyhaven" / "models"


def polyhaven_textures_root() -> Path:
    return _cache_root() / "assets" / "polyhaven" / "textures"


def polyhaven_hdris_root() -> Path:
    return _cache_root() / "assets" / "polyhaven" / "hdris"


def _writable_embedded_dir() -> Path:
    d = _cache_root() / "assets" / "native_tex" / "embedded"
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".w_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return d
    except OSError:
        fb = Path(tempfile.gettempdir()) / "rtb_native_tex" / "embedded"
        fb.mkdir(parents=True, exist_ok=True)
        return fb


def _infer_category(asset_id: str) -> str:
    low = asset_id.lower()
    for cat, kws in _CATEGORY_KEYWORDS:
        if any(k in low for k in kws):
            return cat
    return "prop"


def _find_gltf_in_dir(d: Path) -> Path | None:
    if not d.is_dir():
        return None
    for pat in ("*.glb", "*.gltf"):
        hits = sorted(d.glob(pat))
        if hits:
            return hits[0]
    return None


def list_local_models() -> list[dict[str, Any]]:
    """Return metadata for every Poly Haven 3D model present in `worlds/assets/` or `$RTB_CACHE`."""
    meta_dir = REPO / "worlds" / "assets"
    cache_models = polyhaven_models_root()

    by_id: dict[str, dict[str, Any]] = {}

    if meta_dir.is_dir():
        for jf in sorted(meta_dir.glob("*.json")):
            try:
                doc = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            aid = str(doc.get("id") or jf.stem)
            by_id[aid] = {
                "id": aid,
                "name": aid.replace("_", " ").strip(),
                "category": _infer_category(aid),
                "bbox": list(doc.get("bbox") or [0.0, 0.0, 0.0]),
                "triangles": int(doc.get("triangles") or 0),
                "collision": str((doc.get("collision") or {}).get("mode") or "box"),
                "cached": False,
                "gltf_path": None,
                "license": str(doc.get("license") or "CC0"),
            }

    if cache_models.is_dir():
        for d in sorted(p for p in cache_models.iterdir() if p.is_dir()):
            gltf = _find_gltf_in_dir(d)
            if gltf is None:
                continue
            aid = d.name
            manifest = d / "manifest.json"
            display_name = aid.replace("_", " ").strip()
            if manifest.is_file():
                try:
                    m = json.loads(manifest.read_text(encoding="utf-8"))
                    if m.get("name"):
                        display_name = str(m["name"])
                except Exception:
                    pass
            entry = by_id.get(aid)
            if entry is None:
                entry = {
                    "id": aid,
                    "name": display_name,
                    "category": _infer_category(aid),
                    "bbox": None,
                    "triangles": None,
                    "collision": "box",
                    "cached": True,
                    "gltf_path": str(gltf),
                    "license": "CC0",
                }
                by_id[aid] = entry
            else:
                entry["name"] = display_name
                entry["cached"] = True
                entry["gltf_path"] = str(gltf)

    return [by_id[k] for k in sorted(by_id, key=str.lower)]


def list_local_hdris() -> list[dict[str, Any]]:
    """Return all locally cached `.hdr` files plus built-in architectural lighting presets."""
    out: list[dict[str, Any]] = []
    hroot = polyhaven_hdris_root()
    if hroot.is_dir():
        for d in sorted(p for p in hroot.iterdir() if p.is_dir()):
            hits = sorted(d.glob("*.hdr"))
            if not hits:
                continue
            name = d.name.replace("_", " ")
            mf = d / "manifest.json"
            if mf.is_file():
                try:
                    m = json.loads(mf.read_text(encoding="utf-8"))
                    if m.get("name"):
                        name = str(m["name"])
                except Exception:
                    pass
            out.append({"id": d.name, "name": name, "path": str(hits[0]), "kind": "hdri", "cached": True})
    return out


def search_local_assets(query: str, *, kind: str = "all", limit: int = 20) -> dict[str, Any]:
    """Fast offline semantic + keyword search across RTB's 110+ 3D models, PBR materials, HDRIs, and lighting presets."""
    from .pbr_materials import LIGHTING_PRESETS, list_material_presets

    q = (query or "").strip().lower()
    tokens = [t for t in q.replace("-", " ").replace("_", " ").split() if t]
    expanded: set[str] = set(tokens)
    for t in tokens:
        for syn in _SEARCH_SYNONYMS.get(t, ()):
            expanded.add(syn)
        if t.endswith("s") and len(t) > 3:
            expanded.add(t[:-1])
            for syn in _SEARCH_SYNONYMS.get(t[:-1], ()):
                expanded.add(syn)

    def _score(haystack: str, exact_id: str) -> int:
        if not tokens:
            return 1
        h = haystack.lower()
        eid = exact_id.lower()
        sc = 0
        if q == eid:
            sc += 100
        elif q in eid:
            sc += 50
        for t in tokens:
            if t in eid:
                sc += 20
            elif t in h:
                sc += 10
        for syn in expanded:
            if syn in eid:
                sc += 6
            elif syn in h:
                sc += 3
        return sc

    result: dict[str, Any] = {"query": query, "kind": kind}

    if kind in ("all", "models"):
        models = list_local_models()
        scored = []
        for m in models:
            hay = f"{m['id']} {m['name']} {m['category']}"
            sc = _score(hay, m["id"])
            if sc > 0:
                scored.append((sc + (5 if m["cached"] else 0), m))
        scored.sort(key=lambda item: (-item[0], item[1]["id"].lower()))
        result["models"] = [
            {k: v for k, v in m.items() if k != "gltf_path"} for _, m in scored[:limit]
        ]

    if kind in ("all", "materials", "textures"):
        presets = list_material_presets()
        scored_m = []
        for pid, info in presets.items():
            hay = f"{pid} {info['category']} {info.get('polyhaven_id') or ''}"
            sc = _score(hay, pid)
            if sc > 0:
                scored_m.append((sc, {"id": pid, **info}))
        scored_m.sort(key=lambda item: (-item[0], item[1]["id"]))
        result["materials"] = [m for _, m in scored_m[:limit]]

    if kind in ("all", "hdris", "lighting"):
        hdris = list_local_hdris()
        scored_h = []
        for h in hdris:
            sc = _score(f"{h['id']} {h['name']} hdri sky", h["id"])
            if sc > 0 or not tokens:
                scored_h.append((sc, {k: v for k, v in h.items() if k != "path"}))
        scored_h.sort(key=lambda item: (-item[0], item[1]["id"]))
        result["hdris"] = [h for _, h in scored_h[:limit]]
        result["lighting_presets"] = [
            {"id": k, "outdoor": v["outdoor"], "description": v["description"]}
            for k, v in LIGHTING_PRESETS.items()
            if not tokens or _score(f"{k} {v['description']}", k) > 0
        ]

    return result


def search_online_polyhaven(query: str, *, kind: str = "models", limit: int = 15) -> list[dict[str, Any]]:
    """Query Poly Haven's public CC0 asset catalog (`api.polyhaven.com/assets`). Explicit opt-in only."""
    from ..blender.assets import API, _get_json

    t_param = {"models": "models", "textures": "textures", "materials": "textures", "hdris": "hdris"}.get(kind, "models")
    raw = _get_json(f"{API}/assets?t={t_param}")
    tokens = [t for t in (query or "").lower().replace("-", " ").replace("_", " ").split() if t]
    scored: list[tuple[int, dict[str, Any]]] = []
    for aid, info in raw.items():
        if not isinstance(info, dict):
            continue
        name = str(info.get("name") or aid)
        tags = " ".join(str(x) for x in (info.get("tags") or []))
        cats = " ".join(str(x) for x in (info.get("categories") or []))
        hay = f"{aid} {name} {tags} {cats}".lower()
        sc = 0
        if not tokens:
            sc = int(info.get("download_count") or 0) // 10000 + 1
        else:
            for t in tokens:
                if t in aid.lower():
                    sc += 25
                elif t in name.lower():
                    sc += 18
                elif t in hay:
                    sc += 8
        if sc > 0:
            scored.append((
                sc,
                {
                    "id": aid,
                    "name": name,
                    "kind": t_param,
                    "categories": list(info.get("categories") or []),
                    "tags": list(info.get("tags") or [])[:8],
                    "downloads": int(info.get("download_count") or 0),
                    "license": "CC0",
                    "url": f"https://polyhaven.com/a/{aid}",
                },
            ))
    scored.sort(key=lambda item: (-item[0], -item[1]["downloads"], item[1]["id"]))
    return [row for _, row in scored[:limit]]


def fetch_polyhaven_asset(asset_id: str, *, kind: str = "models", res: str = "1k") -> dict[str, Any]:
    """Download a single Poly Haven CC0 asset (`models`, `textures`, or `hdris`) into `$RTB_CACHE` (zero Blender)."""
    from ..blender.assets import _fetch_one

    norm_kind = {"model": "models", "models": "models", "texture": "textures", "textures": "textures",
                 "material": "textures", "hdri": "hdris", "hdris": "hdris"}.get(kind.lower(), kind.lower())
    if norm_kind not in ("models", "textures", "hdris"):
        raise ValueError(f"unsupported Poly Haven asset kind {kind!r}; expected models, textures, or hdris")
    return _fetch_one(norm_kind, asset_id, res, force=False)


def resolve_asset(ref: str, *, source_dir: Path | None = None) -> ResolvedAsset:
    """Resolve a Poly Haven model ID, local `.glb`/`.gltf`/`.obj`/`.stl` file, or RTB object package directory."""
    raw = (ref or "").strip()
    if not raw:
        raise ValueError("empty asset reference")

    # 1. Local path (relative to source_dir, cwd, or REPO)
    candidates: list[Path] = []
    p = Path(raw)
    if p.is_absolute():
        candidates.append(p)
    else:
        if source_dir is not None:
            candidates.append((source_dir / p).resolve())
        candidates.append(p.resolve())
        candidates.append((REPO / p).resolve())

    for cand in candidates:
        if cand.is_dir():
            gltf = _find_gltf_in_dir(cand)
            if gltf is not None:
                return ResolvedAsset(ref=raw, kind="gltf", path=gltf)
            if (cand / "mesh.obj").is_file():
                return ResolvedAsset(ref=raw, kind="obj", path=cand / "mesh.obj")
            if (cand / "model.xml").is_file():
                return ResolvedAsset(ref=raw, kind="package_xml", path=cand / "model.xml")
        elif cand.is_file():
            ext = cand.suffix.lower()
            if ext in (".glb", ".gltf"):
                return ResolvedAsset(ref=raw, kind="gltf", path=cand)
            if ext == ".obj":
                return ResolvedAsset(ref=raw, kind="obj", path=cand)
            if ext == ".stl":
                return ResolvedAsset(ref=raw, kind="stl", path=cand)

    # 2. Cached Poly Haven model ID (exact or case-insensitive match)
    mroot = polyhaven_models_root()
    if mroot.is_dir():
        matched_dir: Path | None = None
        direct = mroot / raw
        if direct.is_dir():
            matched_dir = direct
        else:
            low = raw.lower()
            for child in mroot.iterdir():
                if child.is_dir() and child.name.lower() == low:
                    matched_dir = child
                    break
        if matched_dir is not None:
            gltf = _find_gltf_in_dir(matched_dir)
            if gltf is not None:
                cjson = REPO / "worlds" / "assets" / f"{matched_dir.name}.json"
                return ResolvedAsset(
                    ref=raw,
                    kind="gltf",
                    path=gltf,
                    collision_json=cjson if cjson.is_file() else None,
                    asset_id=matched_dir.name,
                )

    raise FileNotFoundError(
        f"3D asset {raw!r} not found as a local .glb/.gltf/.obj/.stl file or cached Poly Haven model "
        f"(run `rtb assets list` or `rtb assets search` to inspect cached models)"
    )


def asset_bbox(ref: str, *, source_dir: Path | None = None) -> tuple[float, float, float] | None:
    """Return the native `(wx, wy, wz)` bounding box of a 3D asset in meters, or None if unavailable."""
    try:
        res = resolve_asset(ref, source_dir=source_dir)
    except Exception:
        return None
    if res.collision_json is not None and res.collision_json.is_file():
        try:
            doc = json.loads(res.collision_json.read_text(encoding="utf-8"))
            bb = doc.get("bbox")
            if isinstance(bb, list) and len(bb) == 3:
                return (float(bb[0]), float(bb[1]), float(bb[2]))
        except Exception:
            pass
    if res.kind == "gltf":
        from ..render.native_scene import load_gltf_normalised

        data = load_gltf_normalised(res.path, embedded_dir=_writable_embedded_dir())
        bb = data.get("bbox")
        if bb and len(bb) == 3:
            return (float(bb[0]), float(bb[1]), float(bb[2]))
    return None


def _srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _load_rgb(path: Path, max_px: int) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_px:
            s = max_px / max(im.size)
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def _load_packed_gltf_orm(orm_path: str | None, ao_path: str | None, max_px: int) -> np.ndarray | None:
    from PIL import Image

    if not orm_path and not ao_path:
        return None
    if orm_path and Path(orm_path).is_file():
        arr = _load_rgb(Path(orm_path), max_px).copy()
        if ao_path and Path(ao_path).is_file():
            with Image.open(ao_path) as im:
                ao = im.convert("L").resize((arr.shape[1], arr.shape[0]), Image.Resampling.LANCZOS)
                arr[..., 0] = np.asarray(ao, dtype=np.uint8)
        elif int(arr[..., 0].max()) == 0:
            # Third-party glTFs without an AO channel often zero-fill R; set AO=255 so Filament stays lit!
            arr[..., 0] = 255
        return arr
    if ao_path and Path(ao_path).is_file():
        with Image.open(ao_path) as im:
            im = im.convert("L")
            if max(im.size) > max_px:
                s = max_px / max(im.size)
                im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.Resampling.LANCZOS)
            ao = np.asarray(im, dtype=np.uint8)
        return np.stack([ao, np.full_like(ao, 153), np.zeros_like(ao)], axis=-1)
    return None


_SPEC_CACHE_LOCK = threading.Lock()
_SPEC_CACHES: dict[int, tuple[dict[Any, str], dict[Any, str], dict[Any, list[tuple[str, str]]]]] = {}


def _ensure_spec_caches(spec: Any) -> tuple[dict[Any, str], dict[Any, str], dict[Any, list[tuple[str, str]]]]:
    """Return per-MjSpec deduplication caches so repeated assets share GPU meshes & PBR textures.

    Validates cached names against `spec`'s live tables so C++ `MjSpec` memory address reuse can never return
    a destroyed spec's stale cache.
    """
    import weakref

    sid = id(spec)
    with _SPEC_CACHE_LOCK:
        entry = _SPEC_CACHES.get(sid)
        stale = False
        if entry is not None:
            tex_c, mat_c, mesh_c = entry
            if len(spec.textures) == 0 and len(spec.materials) == 0 and len(spec.meshes) == 0:
                stale = True
            elif tex_c:
                live_tex = {t.name for t in spec.textures}
                if next(iter(tex_c.values())) not in live_tex:
                    stale = True
            elif mat_c:
                live_mat = {m.name for m in spec.materials}
                if next(iter(mat_c.values())) not in live_mat:
                    stale = True
            elif mesh_c:
                live_mesh = {m.name for m in spec.meshes}
                first_pair = next(iter(mesh_c.values()), ())
                if first_pair and first_pair[0][0] not in live_mesh:
                    stale = True
        if entry is None or stale:
            entry = ({}, {}, {})
            _SPEC_CACHES[sid] = entry
            try:
                weakref.finalize(spec, _SPEC_CACHES.pop, sid, None)
            except TypeError:
                pass
        return entry


def _upload_tex_once(spec: Any, tex_cache: dict[Any, str], key: Any, arr: np.ndarray, *, srgb: bool) -> str:
    import mujoco

    if key in tex_cache:
        return tex_cache[key]
    h = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:10]
    tname = f"ga_t_{h}_{len(tex_cache)}"
    tex = spec.add_texture(
        name=tname,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        nchannel=3,
    )
    tex.colorspace = (
        mujoco.mjtColorSpace.mjCOLORSPACE_SRGB if srgb else mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
    )
    tex.data = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    tex_cache[key] = tex.name
    return tex.name


def _get_or_create_gltf_material(
    spec: Any,
    tex_cache: dict[Any, str],
    mat_cache: dict[Any, str],
    mat_info: dict[str, Any],
    *,
    max_albedo_px: int = 1024,
    max_aux_px: int = 512,
) -> str:
    import mujoco
    from ..render import filament

    mkey = (
        mat_info.get("name"),
        mat_info.get("image"),
        mat_info.get("normal"),
        mat_info.get("orm"),
        mat_info.get("ao"),
        tuple(round(float(x), 4) for x in (mat_info.get("rgba") or [0.7, 0.7, 0.7, 1.0])),
        round(float(mat_info.get("roughness", 0.6)), 3),
        round(float(mat_info.get("metallic", 0.0)), 3),
        round(float(mat_info.get("alpha", 1.0)), 3),
        mat_info.get("kind"),
        max_albedo_px,
    )
    if mkey in mat_cache:
        return mat_cache[mkey]

    h = hashlib.sha1(repr(mkey).encode("utf-8")).hexdigest()[:10]
    mname = f"ga_m_{h}_{len(mat_cache)}"
    mat = spec.add_material(name=mname)

    kind = mat_info.get("kind")
    img_path = mat_info.get("image")
    nor_path = mat_info.get("normal")
    orm_path = mat_info.get("orm")
    ao_path = mat_info.get("ao")

    has_img = bool(img_path) and Path(img_path).is_file()
    has_nor = bool(nor_path) and Path(nor_path).is_file()
    orm_arr = _load_packed_gltf_orm(orm_path, ao_path, max_aux_px)
    has_orm = orm_arr is not None

    if kind == "glass":
        rgba = list(mat_info.get("rgba") or [0.72, 0.82, 0.90, 1.0])
        # glTF baseColorFactor is already in linear RGB; do not double-linearize.
        mat.rgba = [
            float(rgba[0]),
            float(rgba[1]),
            float(rgba[2]),
            min(float(mat_info.get("alpha", 0.24)), 0.30),
        ]
        mat.roughness = 0.05
        mat.metallic = 0.08
    else:
        rgba = list(mat_info.get("rgba") or [0.75, 0.75, 0.75, 1.0])
        alpha = float(mat_info.get("alpha", rgba[3] if len(rgba) >= 4 else 1.0))
        if has_img:
            mat.rgba = [1.0, 1.0, 1.0, alpha]
        else:
            # glTF baseColorFactor is linear RGB already!
            mat.rgba = [float(rgba[0]), float(rgba[1]), float(rgba[2]), alpha]

        if has_orm:
            mat.roughness = 1.0
            mat.metallic = 1.0
        else:
            mat.roughness = float(np.clip(mat_info.get("roughness", 0.55), 0.04, 1.0))
            mat.metallic = float(np.clip(mat_info.get("metallic", 0.0), 0.0, 1.0))

        if has_img or has_nor or has_orm:
            raw_rgb = _load_rgb(Path(img_path), max_albedo_px) if has_img else None
            raw_nor = _load_rgb(Path(nor_path), max_aux_px) if has_nor else None
            mhint = f"{mat_info.get('name', '')} {Path(img_path).name if has_img else ''}"
            f_rgb, f_nor, f_orm = filament.prefilter_pbr_maps(raw_rgb, raw_nor, orm_arr, mat_hint=mhint)
            if f_rgb is not None:
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = _upload_tex_once(
                    spec, tex_cache, ("rgb", img_path, max_albedo_px), f_rgb, srgb=True
                )
            if f_nor is not None:
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_NORMAL] = _upload_tex_once(
                    spec, tex_cache, ("nor", nor_path, max_aux_px), f_nor, srgb=False
                )
            if f_orm is not None:
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_ORM] = _upload_tex_once(
                    spec, tex_cache, ("orm", orm_path, ao_path, max_aux_px), f_orm, srgb=False
                )

    em = float(mat_info.get("emission", 0.0))
    if em > 0.0:
        mat.emission = min(1.0, 0.45 * em)
    mat.texuniform = False
    mat.texrepeat = [1.0, 1.0]
    mat_cache[mkey] = mat.name
    return mat.name


def attach_gltf_to_body(
    spec: Any,
    body: Any,
    resolved: ResolvedAsset,
    *,
    name_prefix: str,
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    quat: Sequence[float] | None = None,
    target_size: Sequence[float] | None = None,
    height_m: float | None = None,
    scale: float | Sequence[float] | None = None,
    center_origin: bool = False,
    visual_only: bool = True,
    mass: float = 0.0,
    friction_cb: Callable[[Any], None] | None = None,
    max_albedo_px: int = 1024,
    max_aux_px: int = 512,
    include_visuals: bool = True,
) -> tuple[float, float, float]:
    """Compile a full-PBR multi-material `.gltf`/`.glb` directly onto `body` (visual submeshes + optional collision).

    Returns the final scaled bounding box `(wx, wy, wz)` in meters.
    """
    if not include_visuals and visual_only:
        return (0.0, 0.0, 0.0)

    import mujoco
    from ..render.native_scene import load_gltf_normalised

    gltf_data = load_gltf_normalised(resolved.path, embedded_dir=_writable_embedded_dir())
    prims = gltf_data.get("primitives") or []
    bx, by, bz = [max(float(v), 1e-5) for v in (gltf_data.get("bbox") or (0.1, 0.1, 0.1))]
    if not prims:
        raise ValueError(f"glTF asset {resolved.path} contains no triangle meshes")

    # Resolve metric scale factors (default: exact 1:1 real-world meters!)
    if scale is not None:
        if isinstance(scale, (int, float)):
            svec = np.array([float(scale)] * 3, dtype=np.float64)
        else:
            svec = np.array([float(scale[0]), float(scale[1]), float(scale[2])], dtype=np.float64)
    elif height_m is not None:
        u = float(height_m) / bz
        svec = np.array([u, u, u], dtype=np.float64)
    elif target_size is not None:
        svec = np.array([float(target_size[0]) / bx, float(target_size[1]) / by, float(target_size[2]) / bz], dtype=np.float64)
    else:
        svec = np.array([1.0, 1.0, 1.0], dtype=np.float64)

    final_size = (float(bx * svec[0]), float(by * svec[1]), float(bz * svec[2]))
    # Bucket large visual-only uniformly scaled landscape props (e.g. 18 trees at 3.5..6.8 m) into coarse scale steps
    # so identical assets share a handful of compiled meshes instead of duplicating 100k-tri meshes per prop!
    if (
        include_visuals
        and visual_only
        and max(final_size) >= 1.5
        and abs(svec[0] - svec[1]) < 1e-4
        and abs(svec[1] - svec[2]) < 1e-4
    ):
        u_q = max(0.25, round(float(svec[0]) * 4.0) / 4.0)
        svec = np.array([u_q, u_q, u_q], dtype=np.float64)
        final_size = (float(bx * u_q), float(by * u_q), float(bz * u_q))

    z_shift = -0.5 * final_size[2] if center_origin else 0.0

    base_kw: dict[str, Any] = {"pos": [float(v) for v in pos]}
    if quat is not None:
        base_kw["quat"] = [float(v) for v in quat]

    if include_visuals:
        tex_cache, mat_cache, mesh_cache = _ensure_spec_caches(spec)
        mesh_key = (
            str(resolved.path),
            tuple(round(float(x), 5) for x in svec),
            bool(center_origin),
            max_albedo_px,
        )
        compiled_parts = mesh_cache.get(mesh_key)
        if compiled_parts is None:
            compiled_parts = []
            inv_s = 1.0 / np.maximum(svec, 1e-6)
            non_uniform = not (abs(svec[0] - svec[1]) < 1e-5 and abs(svec[1] - svec[2]) < 1e-5)
            h = hashlib.sha1(repr(mesh_key).encode("utf-8")).hexdigest()[:10]
            for idx, prim in enumerate(prims):
                V = prim["V"].astype(np.float64) * svec[None, :]
                if z_shift != 0.0:
                    V[:, 2] += z_shift
                N = prim["N"].astype(np.float64)
                if non_uniform:
                    N = N * inv_s[None, :]
                    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
                UV = prim["UV"].astype(np.float32).copy()
                # `load_gltf_normalised` flips V for Blender's bottom-left UV origin; MuJoCo/Filament `mjTEXTURE_2D`
                # uses top-left image origin (glTF native), so restore V = 1 - V for pixel-accurate texture mapping!
                UV[:, 1] = 1.0 - UV[:, 1]
                F = prim["F"].astype(np.int64)
                FN = prim["FN"].astype(np.int64)

                # Pack unique (vertex, corner) pairs so MuJoCo 3.16 keeps exact smooth normals & UV seams!
                pairs, faces = np.unique(F.ravel() * len(N) + FN.ravel(), return_inverse=True)
                v_ix, c_ix = np.divmod(pairs, len(N))

                me_name = f"ga_mesh_{h}_{idx}"
                me = spec.add_mesh(name=me_name)
                me.uservert = V[v_ix].astype(np.float32).ravel()
                me.usernormal = N[c_ix].astype(np.float32).ravel()
                me.usertexcoord = UV[c_ix].astype(np.float32).ravel()
                me.userface = faces.astype(np.int32)
                me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL

                mat_name = _get_or_create_gltf_material(
                    spec, tex_cache, mat_cache, prim["mat"], max_albedo_px=max_albedo_px, max_aux_px=max_aux_px
                )
                compiled_parts.append((me_name, mat_name))
            mesh_cache[mesh_key] = compiled_parts

        for idx, (me_name, mat_name) in enumerate(compiled_parts):
            body.add_geom(
                name=f"{name_prefix}/vis_{idx}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=me_name,
                material=mat_name,
                contype=0,
                conaffinity=0,
                group=0,
                mass=0.0,
                **base_kw,
            )

    # Collision geometry (when not visual_only): use precomputed CoACD convex hulls if available, else clean box!
    if not visual_only:
        added_hulls = False
        if resolved.collision_json is not None and resolved.collision_json.is_file():
            try:
                cdoc = json.loads(resolved.collision_json.read_text(encoding="utf-8"))
                col = cdoc.get("collision") or {}
                if col.get("mode") == "none":
                    added_hulls = True
                elif col.get("mode") == "hulls" and col.get("hulls"):
                    hulls = col["hulls"]
                    scaled_hulls = []
                    hull_vols = []
                    for hpts in hulls:
                        pts = np.asarray(hpts, dtype=np.float64) * svec[None, :]
                        if z_shift != 0.0:
                            pts[:, 2] += z_shift
                        scaled_hulls.append(pts)
                        span = np.maximum(np.ptp(pts, axis=0), 1e-4)
                        hull_vols.append(float(span[0] * span[1] * span[2]))
                    tot_vol = sum(hull_vols) or 1.0
                    h_tag = hashlib.sha1(f"{resolved.collision_json}:{svec.tolist()}:{center_origin}".encode()).hexdigest()[:10]
                    for hi, (pts, hvol) in enumerate(zip(scaled_hulls, hull_vols)):
                        hm_name = f"ga_col_{h_tag}_{hi}"
                        if not any(m.name == hm_name for m in spec.meshes):
                            hm = spec.add_mesh(name=hm_name)
                            hm.uservert = pts.astype(np.float32).ravel()
                        g_kw = dict(base_kw)
                        if mass > 0:
                            g_kw["mass"] = max(1e-4, float(mass) * (hvol / tot_vol))
                        g = body.add_geom(
                            name=f"{name_prefix}/col_{hi}",
                            type=mujoco.mjtGeom.mjGEOM_MESH,
                            meshname=hm_name,
                            rgba=[0.0, 0.0, 0.0, 0.0],
                            group=3,
                            **g_kw,
                        )
                        if friction_cb is not None:
                            friction_cb(g)
                    added_hulls = True
            except Exception:
                added_hulls = False

        if not added_hulls:
            cpos = [float(pos[0]), float(pos[1]), float(pos[2]) + (0.0 if center_origin else final_size[2] * 0.5)]
            g_kw = {"pos": cpos}
            if quat is not None:
                g_kw["quat"] = [float(v) for v in quat]
            if mass > 0:
                g_kw["mass"] = float(mass)
            g = body.add_geom(
                name=f"{name_prefix}/col",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[final_size[0] * 0.5, final_size[1] * 0.5, final_size[2] * 0.5],
                rgba=[0.0, 0.0, 0.0, 0.0],
                group=3,
                **g_kw,
            )
            if friction_cb is not None:
                friction_cb(g)

    return final_size
