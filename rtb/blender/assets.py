"""Prebuilt assets for the worlds: download from Poly Haven, normalise in Blender, make MuJoCo collision shapes.

    python -m rtb dev assets [--only ID,ID] [--force] [--skip-fetch]

`worlds/assets.yaml` lists the assets (all CC0). Three steps, each skipping work that is already done:
- `fetch`: copies them from api.polyhaven.com into `cache_dir("assets", "polyhaven", <kind>, <id>)`, with a
  manifest.json per asset (urls, bytes, md5, authors);
- `prepare`: one background Blender imports every model with `bl_common.import_normalised` and saves its merged
  triangle mesh to `cache_dir("assets", "prepared")/<id>.npz`;
- `collide`: writes `worlds/assets/<id>.json`: the bounding box and the collision shapes MuJoCo uses. `box` is the
  bounding box, `hulls` are CoACD convex parts, `none` is nothing.

Everything is in the normalised frame: x and y centred on 0, z up from 0 at the bottom of the bounding box. Hulls are
only recomputed when the mesh is newer than the json or `--force` is given, so pass `--force` after changing HULL below.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from ..core import cachefile, yamlfile
from . import cache_dir, run_script

from ..core.root import REPO as ROOT  # noqa: E402
CATALOG = ROOT / "worlds" / "assets.yaml"
OUT_DIR = ROOT / "worlds" / "assets"
API = "https://api.polyhaven.com"
UA = {"User-Agent": "rtb-assets (RoboTaskBench; github.com/DanMcInerney/robotaskbench)"}
KINDS = ("models", "textures", "hdris")
MODES = ("box", "hulls", "none")
WORKERS = 4  # parallel downloads; polite to the CDN
HULL_WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2))  # CoACD processes at once
MAX_PATH = 240  # Blender cannot open paths past Windows' 260 characters

# CoACD settings (see collide_hulls). threshold 0.03 (default 0.05) splits legs from rails, so the space under a sofa
# and between table legs stays open: checked with rays against the meshes, the hulls lose at most 2 cm of gap height
# (UNDER_GAPS in tests/test_assets.py). 60 search iterations at resolution 1000 gave the same gaps as 150 at 2000 in
# about half the time. decimate and max_ch_vertex cap each hull's vertices; max_convex_hull (MAX_HULLS) merges the
# cheapest pairs of parts.
HULL = {"threshold": 0.03, "resolution": 1000, "mcts_nodes": 20, "mcts_iterations": 60, "mcts_max_depth": 3,
        "preprocess_mode": "auto", "preprocess_resolution": 50, "merge": True, "decimate": True,
        "max_ch_vertex": 64, "seed": 0}
MAX_HULLS = 32
MAX_VERTS = 64
MIN_HULL_SIZE = 0.01  # drop hulls whose longest side is below this (m)


def catalog_files(path: Path = CATALOG) -> list[Path]:
    """worlds/assets.yaml, then each world's own list, worlds/assets.d/<world>.yaml (merged in name order)."""
    return [path] + sorted((path.parent / "assets.d").glob("*.yaml"))


def load_catalog(path: Path = CATALOG) -> dict:
    """The catalog as {"models": {id: {"res", "collision"}}, "textures": {id: res}, "hdris": {id: res}}, merged from
    worlds/assets.yaml and worlds/assets.d/*.yaml. An id may appear in several files only with the same entry."""
    cat = {"models": {}, "textures": {}, "hdris": {}}
    for f in catalog_files(path):
        raw = yamlfile.load(f) or {}
        for i, v in (raw.get("models") or {}).items():
            if v["collision"] not in MODES:
                raise ValueError(f"{f.name}: {i}: collision must be one of {MODES}, not {v['collision']!r}")
            entry = {"res": str(v["res"]), "collision": v["collision"]}
            if cat["models"].get(i, entry) != entry:
                raise ValueError(f"{f.name}: {i} differs from its entry in another catalog file")
            cat["models"][i] = entry
        for kind in ("textures", "hdris"):
            for i, r in (raw.get(kind) or {}).items():
                if cat[kind].get(i, str(r)) != str(r):
                    raise ValueError(f"{f.name}: {kind} {i} differs from its entry in another catalog file")
                cat[kind][i] = str(r)
    seen = [i for kind in KINDS for i in cat[kind]]
    dup = sorted({i for i in seen if seen.count(i) > 1})
    if dup:
        raise ValueError(f"ids used for two kinds of asset: {dup}")
    return cat


def _select(cat: dict, ids, kinds=KINDS) -> list[tuple[str, str, str]]:
    """(kind, id, res) for the catalog entries in `ids` (None means all) of the given kinds, in catalog order."""
    every = {i for k in KINDS for i in cat[k]}
    missing = sorted(set(ids or ()) - every)
    if missing:
        raise ValueError(f"not in worlds/assets.yaml: {missing}")
    out = []
    for kind in kinds:
        for i, v in cat[kind].items():
            if ids is None or i in ids:
                out.append((kind, i, v["res"] if kind == "models" else v))
    return out


def asset_dir(kind: str, asset_id: str) -> Path:
    return cache_dir("assets", "polyhaven", kind, asset_id)


def gltf_path(asset_id: str, res: str) -> Path:
    return asset_dir("models", asset_id) / f"{asset_id}_{res}.gltf"


def prepared_path(asset_id: str) -> Path:
    return cache_dir("assets", "prepared") / f"{asset_id}.npz"


# ---------------------------------------------------------------- fetch

def _get_json(url: str, tries: int = 4):
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            if n == tries - 1:
                raise
            time.sleep(2 ** n)


def _download(url: str, dest: Path, size: int, md5: str, tries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                data = r.read()
            if len(data) != size or hashlib.md5(data).hexdigest() != md5:
                raise OSError(f"{url}: got {len(data)} bytes (md5 {hashlib.md5(data).hexdigest()}), "
                              f"expected {size} (md5 {md5})")
            cachefile.write(dest, data)
            return
        except Exception:
            if n == tries - 1:
                raise
            time.sleep(2 ** n)


def _plan(kind: str, asset_id: str, res: str) -> dict[str, dict]:
    """The files to download, {relative path: {url, size, md5}}, from the Poly Haven file listing."""
    f = _get_json(f"{API}/files/{asset_id}")
    if kind == "models":
        gltf = f.get("gltf", {})
        if res not in gltf:
            raise LookupError(f"{asset_id}: no glTF at {res} (Poly Haven has {sorted(gltf) or 'none'})")
        g = gltf[res]["gltf"]
        files = {Path(g["url"]).name: g}
        files.update(g["include"])  # the .bin and the textures, at the paths the glTF names
    elif kind == "textures":
        # The maps a PBR material needs: colour (some name it col_N), OpenGL normal, roughness, and AO when it exists.
        def has(m):
            return m in f and res in f[m] and "jpg" in f[m][res]

        def number(k):  # col_1, col_02, ...
            return int("".join(c for c in k if c.isdigit()) or 0), k

        cols = sorted((k for k in f if k.startswith("col_")), key=number)
        colour = "Diffuse" if "Diffuse" in f else (cols[0] if cols else "Diffuse")
        absent = [m for m in (colour, "nor_gl", "Rough") if not has(m)]
        if absent:
            raise LookupError(f"{asset_id}: no {absent} map at {res} (has {sorted(k for k in f if has(k))})")
        maps = [colour, "nor_gl", "Rough"] + (["AO"] if has("AO") else [])
        files = {Path(f[m][res]["jpg"]["url"]).name: f[m][res]["jpg"] for m in maps}
    else:
        if res not in f.get("hdri", {}) or "hdr" not in f["hdri"][res]:
            raise LookupError(f"{asset_id}: no .hdr at {res} (Poly Haven has {sorted(f.get('hdri', {}))})")
        e = f["hdri"][res]["hdr"]
        files = {Path(e["url"]).name: e}
    return {rel: {"url": e["url"], "size": e["size"], "md5": e["md5"]} for rel, e in files.items()}


def _complete(d: Path, res: str) -> bool:
    mf = d / "manifest.json"
    if not mf.exists():
        return False
    m = json.loads(mf.read_text(encoding="utf-8"))
    return m.get("res") == res and all((d / rel).exists() and (d / rel).stat().st_size == e["size"]
                                       for rel, e in m["files"].items())


def _fetch_one(kind: str, asset_id: str, res: str, force: bool) -> dict:
    d = asset_dir(kind, asset_id)
    if not force and _complete(d, res):
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        return {"kind": kind, "id": asset_id, "res": res, "bytes": m["bytes"], "downloaded": False}
    files = _plan(kind, asset_id, res)
    for rel in files:
        if len(str(d / rel)) > MAX_PATH:
            raise OSError(f"path too long for Blender ({len(str(d / rel))} > {MAX_PATH}): {d / rel}; "
                          "set RTB_CACHE to a shorter directory")
    mf = d / "manifest.json"
    mf.unlink(missing_ok=True)  # an interrupted download leaves no manifest, so it counts as incomplete
    keep = {d / rel for rel in files}
    for stale in [q for q in d.rglob("*") if q.is_file() and q not in keep]:
        stale.unlink()  # left from another resolution or colourway
    for rel, e in files.items():
        p = d / rel
        if force or not (p.exists() and p.stat().st_size == e["size"]):
            _download(e["url"], p, e["size"], e["md5"])
    info = _get_json(f"{API}/info/{asset_id}")
    total = sum(e["size"] for e in files.values())
    manifest = {"id": asset_id, "kind": kind, "res": res, "name": info.get("name"),
                "authors": sorted(info.get("authors", {})), "page": f"https://polyhaven.com/a/{asset_id}",
                "license": "CC0", "bytes": total, "files": files}
    mf.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return {"kind": kind, "id": asset_id, "res": res, "bytes": total, "downloaded": True}


def fetch(ids=None, force: bool = False, log=print) -> list[dict]:
    """Download the catalog's assets (or just `ids`) into the cache; assets that are complete are skipped."""
    todo = _select(load_catalog(), ids)
    t0 = time.perf_counter()
    rows, errors = [], {}

    def one(item):
        kind, asset_id, res = item
        try:
            r = _fetch_one(kind, asset_id, res, force)
            log(f"  {'fetched' if r['downloaded'] else 'cached '} {kind}/{asset_id} {res} {r['bytes'] / 1e6:.1f} MB")
            return r
        except Exception as e:  # keep going, report every failure together
            errors[asset_id] = f"{type(e).__name__}: {e}"
            log(f"  FAILED  {kind}/{asset_id} {res}: {e}")

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = [r for r in pool.map(one, todo) if r]
    if errors:
        raise RuntimeError("fetch failed for " + ", ".join(f"{k} ({v})" for k, v in errors.items()))
    new = sum(r["bytes"] for r in rows if r["downloaded"])
    log(f"fetch: {len(rows)} assets, {new / 1e6:.0f} MB downloaded, {time.perf_counter() - t0:.0f} s")
    return rows


def ensure(ids, log=lambda *_a, **_k: None) -> list[dict]:
    """Lazily fetch only the missing catalog assets in `ids` (avoiding eager 0.9 GB full-catalog downloads)."""
    cat = load_catalog()
    missing = [asset_id for kind, asset_id, res in _select(cat, ids) if not _complete(asset_dir(kind, asset_id), res)]
    if not missing:
        return []
    return fetch(ids=missing, force=False, log=log)


# ---------------------------------------------------------------- prepare

def _prepared_ok(npz: Path, gltf: Path, res: str) -> bool:
    if not npz.exists() or npz.stat().st_mtime < gltf.stat().st_mtime:
        return False
    with np.load(npz) as z:
        return str(z["res"]) == res


def prepare(ids=None, force: bool = False, log=print) -> dict[str, dict]:
    """Import each model in Blender and save its merged triangle mesh. Returns {id: {bbox, triangles, materials}}."""
    todo = _select(load_catalog(), ids, kinds=("models",))
    work = []
    for _, i, res in todo:
        gltf = gltf_path(i, res)
        if not gltf.exists():
            raise FileNotFoundError(f"{gltf} is missing: run fetch first (python -m rtb dev assets without --skip-fetch)")
        if force or not _prepared_ok(prepared_path(i), gltf, res):
            work.append({"id": i, "gltf": str(gltf), "out": str(prepared_path(i)), "res": res})
    if work:
        log(f"prepare: Blender imports {len(work)} models")
        out = run_script("bl_prepare.py", {"models": work}, log=cache_dir("assets", "logs") / "prepare.log")
        if out["errors"]:
            raise RuntimeError("Blender could not import: " + "; ".join(f"{k}: {v.strip().splitlines()[-1]}"
                                                                          for k, v in out["errors"].items()))
        for i, r in out["models"].items():
            if r["drift_m"] > 1e-3:
                log(f"  WARNING {i}: the mesh is {r['drift_m']:.4f} m off the normalised frame")
        log(f"prepare: {len(work)} models in {out['seconds']:.0f} s")
    return {i: load_mesh(i)[2] for _, i, _ in todo}


def load_mesh(asset_id: str):
    """(vertices float32 n x 3, triangles int32 m x 3, {bbox, triangles, materials, res}) in the normalised frame."""
    with np.load(prepared_path(asset_id)) as z:
        info = {"bbox": [float(x) for x in z["bbox"]], "triangles": int(len(z["triangles"])),
                "materials": int(z["materials"]), "res": str(z["res"])}
        return z["vertices"], z["triangles"], info


# ---------------------------------------------------------------- collision

def _clean(parts) -> list[np.ndarray]:
    """CoACD's parts as hull vertex arrays: rounded to 1 mm, tiny or flat ones dropped, in a fixed order."""
    out = []
    for v in parts:
        v = np.unique(np.round(np.asarray(v, float), 3), axis=0) + 0.0  # + 0.0 turns -0.0 into 0.0
        ext = v.max(axis=0) - v.min(axis=0)
        if len(v) >= 4 and ext.max() >= MIN_HULL_SIZE and ext.min() >= 0.001:
            out.append(v)
    out.sort(key=lambda v: tuple(np.round(v.mean(axis=0), 2)) + (len(v),))
    return out


def _cap_vertices(v: np.ndarray) -> np.ndarray:
    """At most MAX_VERTS vertices, by farthest-point sampling (keeps the extremes). CoACD's own decimation normally
    does this already, so this is a safety net."""
    if len(v) <= MAX_VERTS:
        return v
    keep = [int(np.argmax(np.linalg.norm(v - v.mean(axis=0), axis=1)))]
    dist = np.linalg.norm(v - v[keep[0]], axis=1)
    while len(keep) < MAX_VERTS:
        keep.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(v - v[keep[-1]], axis=1))
    return v[sorted(keep)]


def weld(vertices: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices at the same place (a glTF splits them at UV seams) and drop degenerate triangles, so CoACD sees
    a closed surface where there is one."""
    key = np.round(vertices.astype(np.float64) / 1e-5).astype(np.int64)  # 0.01 mm
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    t = inv.ravel()[triangles]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    return vertices[first].astype(np.float64), t.astype(np.int64)


def collide_hulls(vertices: np.ndarray, triangles: np.ndarray) -> list[np.ndarray]:
    """Convex parts of the mesh by CoACD (approximate convex decomposition). With the fixed seed the result is the
    same on every run."""
    import coacd

    coacd.set_log_level("error")
    mesh = coacd.Mesh(*weld(vertices, triangles))
    parts = coacd.run_coacd(mesh, max_convex_hull=MAX_HULLS, **HULL)
    # CoACD's hulls can poke out of the mesh's bounding box by about a centimetre (below the floor, say): clamp them.
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    return [_cap_vertices(v) for v in _clean([np.clip(p[0], lo, hi) for p in parts])]


def _dumps(doc: dict) -> str:
    """JSON with one hull per line, so a changed hull shows as one changed line."""
    c = doc["collision"]
    head = [f'  "{k}": {json.dumps(v)},' for k, v in doc.items() if k != "collision"]
    if "hulls" in c:
        hulls = ",\n".join("    " + json.dumps(h.tolist(), separators=(",", ":")) for h in c["hulls"])
        tail = [f'  "collision": {{"mode": "{c["mode"]}", "hulls": [', hulls, "  ]}"]
    else:
        tail = [f'  "collision": {json.dumps(c)}']
    return "{\n" + "\n".join(head + tail) + "\n}\n"


def _hulls_job(asset_id: str) -> tuple[str, list[np.ndarray], float]:
    """CoACD for one model, in a worker process."""
    t0 = time.perf_counter()
    verts, tris, _ = load_mesh(asset_id)
    return asset_id, collide_hulls(verts, tris), time.perf_counter() - t0


def _write_json(asset_id: str, res: str, mode: str, info: dict, hulls=None, seconds: float = 0.0) -> dict:
    """Write worlds/assets/<id>.json; returns the summary row for the table."""
    out = OUT_DIR / f"{asset_id}.json"
    doc = {"id": asset_id, "source": "polyhaven", "license": "CC0", "res": res,
           "bbox": [round(x, 3) for x in info["bbox"]], "triangles": info["triangles"], "collision": {"mode": mode}}
    if mode == "hulls":
        doc["collision"]["hulls"] = hulls
    text = _dumps(doc)
    if not out.exists() or out.read_text(encoding="utf-8") != text:
        out.write_text(text, encoding="utf-8", newline="\n")
    else:
        out.touch()  # unchanged, but now newer than the mesh
    return {"id": asset_id, "bbox": doc["bbox"], "triangles": info["triangles"], "mode": mode,
            "hulls": len(hulls or ()), "max_vertices": max((len(h) for h in hulls or ()), default=0),
            "bytes": out.stat().st_size, "seconds": round(seconds, 1)}


def collide(ids=None, force: bool = False, log=print) -> list[dict]:
    """Write worlds/assets/<id>.json for each model. Box and none files are written first, then each hulls file as
    soon as CoACD finishes it. Hulls are only recomputed when the mesh is newer than the json (or with `force`)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat = load_catalog()
    rows, todo = {}, []
    for _, i, res in _select(cat, ids, kinds=("models",)):
        npz, out, mode = prepared_path(i), OUT_DIR / f"{i}.json", cat["models"][i]["collision"]
        if not npz.exists():
            raise FileNotFoundError(f"{npz} is missing: run prepare first")
        info = load_mesh(i)[2]
        if mode != "hulls":
            rows[i] = _write_json(i, res, mode, info)
            continue
        prev = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        kept = prev.get("collision", {}).get("mode") == "hulls" and out.stat().st_mtime >= npz.stat().st_mtime
        if kept and not force:
            rows[i] = _write_json(i, res, mode, info, [np.array(h) for h in prev["collision"]["hulls"]])
        else:
            todo.append((info["triangles"], i, res, info))
    if todo:
        todo.sort(key=lambda t: -t[0])  # the biggest meshes first, so the workers finish together
        log(f"collide: CoACD for {len(todo)} models, {min(HULL_WORKERS, len(todo))} at a time")
        with ProcessPoolExecutor(min(HULL_WORKERS, len(todo))) as pool:
            jobs = {pool.submit(_hulls_job, i): (i, res, info) for _, i, res, info in todo}
            for done in as_completed(jobs):
                i, res, info = jobs[done]
                _, hulls, secs = done.result()
                if not hulls:
                    raise RuntimeError(f"{i}: CoACD gave no usable hulls")
                rows[i] = _write_json(i, res, "hulls", info, hulls, secs)
                log(f"  {i}: {len(hulls)} hulls, {secs:.0f} s")
    return [rows[i] for _, i, _ in _select(cat, ids, kinds=("models",))]


def build(ids=None, force: bool = False, skip_fetch: bool = False, log=print) -> list[dict]:
    """fetch, prepare and collide; returns one row per model (see `table`)."""
    marks = {}
    t = time.perf_counter()
    if not skip_fetch:
        fetch(ids, force, log)
    marks["fetch"], t = time.perf_counter() - t, time.perf_counter()
    prepare(ids, force, log)
    marks["prepare"], t = time.perf_counter() - t, time.perf_counter()
    rows = collide(ids, force, log)
    marks["collide"] = time.perf_counter() - t
    log("seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in marks.items()))
    return rows


def table(rows: list[dict]) -> str:
    w = max([len(r["id"]) for r in rows] + [2])
    lines = [f"{'id':<{w}}  {'bbox (m)':<20} {'triangles':>9}  {'mode':<5} {'hulls':>5} {'max v':>5} {'json kB':>7} "
             f"{'s':>5}"]
    for r in rows:
        box = " ".join(f"{x:5.2f}" for x in r["bbox"])
        lines.append(f"{r['id']:<{w}}  {box:<20} {r['triangles']:>9}  {r['mode']:<5} "
                     f"{r['hulls'] or '-':>5} {r['max_vertices'] or '-':>5} {r['bytes'] / 1000:>7.1f} "
                     f"{r['seconds'] or '-':>5}")
    return "\n".join(lines)
