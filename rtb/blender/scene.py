"""A world's render scene: the layout turned into a Blender file, which its cameras' visual model is exported from.

`build_scene(world)` resolves everything in the project venv (wall pieces, fixtures, placements, lights, the asset
files in the cache) and hands Blender plain JSON (`bl_build.py`), so Blender's Python needs nothing from this project.
The result is cached by a fingerprint of the layout, the assets' measured shapes and the code that turns them into
the scene (this module, `bl_build.py`, `bl_common.py` and the layout code, which makes the walls and fixtures):
`cache_dir("scenes", "<world>-<hash>")/scene.blend`. A build takes about a minute, mostly glTF imports.
The scene records its textures by paths relative to itself, inside the cache, so the scene opens wherever the cache is
mounted.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from ..core.layout import fixture_boxes, room_lights, wall_boxes
from ..core.world import WorldMap
from ..core.world_layout import layout_hash, layout_of, resolved_placements
from . import HERE, cache_dir, run_script
from .assets import _complete, load_catalog

TEXTURE_MAPS = {"diff": ("_diff_", "_col_1_", "_col_"), "rough": ("_rough_",), "nor": ("_nor_gl_",)}
SHUTTER_TEXTURE = "painted_metal_shutter"  # a roller shutter door's leaf (bl_build.py: BOX_MATERIAL)
STALE_S = 24 * 3600  # a superseded scene build is deleted once it is this old
BUILD_WAIT_S = 1200.0  # how long to wait for another process's build of the same scene


def polyhaven_dir(kind: str, asset: str, *, auto_fetch: bool = False) -> Path:
    """The asset's folder, fetched whole by `rtb assets`: its manifest written, every file of it there at its size and the
    catalog's resolution, as the fetch itself judges it. A fetch cut short leaves files and no manifest, and is not fetched.
    When `auto_fetch=True`, lazily downloads just this single missing asset from Poly Haven on demand."""
    d = cache_dir("assets", "polyhaven", kind, asset)
    entry = load_catalog()[kind].get(asset)
    res = entry["res"] if kind == "models" and entry else entry
    if res is not None and not _complete(d, res) and auto_fetch:
        from . import assets

        assets.ensure([asset])
    if res is None or not _complete(d, res):
        raise FileNotFoundError(f"asset {asset!r} ({kind}) is not downloaded: run `python -m rtb assets`")
    return d


def gltf_path(asset: str, *, auto_fetch: bool = False) -> str:
    d = polyhaven_dir("models", asset, auto_fetch=auto_fetch)
    found = sorted(d.rglob("*.gltf"))
    if not found:
        raise FileNotFoundError(f"no .gltf for {asset} in {d}")
    return str(found[0])


def texture_paths(tex: str, *, auto_fetch: bool = False) -> dict:
    d = polyhaven_dir("textures", tex, auto_fetch=auto_fetch)
    files = sorted(p for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".png", ".exr"))
    out = {}
    for key, marks in TEXTURE_MAPS.items():
        hit = next((p for m in marks for p in files if m in p.name.lower()), None)
        if hit is None:
            raise FileNotFoundError(f"texture {tex}: no {key} map among {[p.name for p in files]}")
        out[key] = str(hit)
    return out


def hdri_path(hdri: str, *, auto_fetch: bool = False) -> str:
    d = polyhaven_dir("hdris", hdri, auto_fetch=auto_fetch)
    found = sorted(d.rglob("*.hdr")) + sorted(d.rglob("*.exr"))
    if not found:
        raise FileNotFoundError(f"no HDRI file for {hdri} in {d}")
    return str(found[0])


def scene_payload(world: WorldMap, *, auto_fetch: bool = False) -> dict:
    layout = layout_of(world)
    places, bbox = resolved_placements(layout)
    boxes = [asdict(b) for b in wall_boxes(layout) + fixture_boxes(layout) if b.visible]
    catalog = load_catalog()["textures"]
    textures = sorted({f[4] for f in layout.floors if not f[4].startswith("rgb:")}
                      | {r[5] for r in layout.rugs.values() if isinstance(r[5], str)}  # a rug may be [r, g, b]
                      | {v for v in layout.paint.values() if isinstance(v, str)}
                      | {"white_plaster_02", "oak_veneer_01", "kitchen_wood", "marble_01"}
                      | ({SHUTTER_TEXTURE} if any(b["material"] == "shutter" for b in boxes) else set())
                      | {b["material"] for b in boxes if b["material"] in catalog}  # wall styles, fixtures
                      | {m for sign in layout.signs for m in sign[7:9] if m in catalog}
                      | ({layout.ground["texture"]} if layout.ground else set()))
    if auto_fetch:
        from . import assets

        needed = sorted(set(bbox) | set(textures) | {layout.sky})
        assets.ensure(needed)
    return {
        "world": world.name,
        "height": layout.height,
        "ceiling": layout.ceiling,
        "ground": layout.ground,
        "sky_yaw": layout.sky_yaw,
        "size": layout.size(),
        "boxes": boxes,
        "floors": layout.floors,
        "signs": layout.signs,
        "rugs": {k: list(v) for k, v in layout.rugs.items()},
        "rooms": layout.rooms,
        "paint": layout.paint,
        "lights": room_lights(layout),
        "placements": [asdict(p) for p in places],
        "gltf": {a: gltf_path(a, auto_fetch=auto_fetch) for a in sorted(bbox)},
        "textures": {t: texture_paths(t, auto_fetch=auto_fetch) for t in textures},
        "hdri": hdri_path(layout.sky, auto_fetch=auto_fetch),
    }


def scene_file(world: WorldMap) -> Path:
    core = Path(__file__).parents[1] / "core"
    h = layout_hash(world, (HERE / "bl_build.py").read_bytes(), (HERE / "bl_common.py").read_bytes(),
                    Path(__file__).read_bytes(), (core / "layout.py").read_bytes(),
                    (core / "world_layout.py").read_bytes())
    return cache_dir("scenes", f"{world.name}-{h}") / "scene.blend"


@contextlib.contextmanager
def _build_lock(path: Path, timeout_s: float = BUILD_WAIT_S):
    """Hold an exclusive lock file (shared by every process on the machine) for one scene's build."""
    from ..hosts.machine import Lock

    end = time.monotonic() + timeout_s
    while (lock := Lock.take(path)) is None:
        if time.monotonic() > end:
            raise RuntimeError(f"another process held {path} for {timeout_s:g} s")
        time.sleep(0.5)
    with lock:
        yield


def build_scene(world: WorldMap | str, force: bool = False) -> Path:
    """The world's render scene, built if it is missing (or with force)."""
    if isinstance(world, str):
        world = WorldMap.load(world)
    out = scene_file(world)
    if out.exists() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    # Two episodes starting together (a batch at parallel 2, or other worktrees) would both build and save the same
    # file, and Blender refuses the second save: one builds while the others wait, then use its file.
    with _build_lock(out.parent / "build.lock"):
        if out.exists() and not force:
            return out
        payload = scene_payload(world)
        payload["out"] = str(out.with_suffix(f".{os.getpid()}.tmp.blend"))
        t0 = time.perf_counter()
        stats = run_script("bl_build.py", payload, log=out.parent / "build.log")
        Path(payload["out"]).replace(out)
        stats["build_s"] = round(time.perf_counter() - t0, 1)
        (out.parent / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    # Superseded builds of this world (about 200 MB each) go once a day old: worktrees share the cache, and one whose
    # build scripts differ must not delete a scene another is using.
    for old in out.parent.parent.glob(f"{world.name}-*"):
        if old != out.parent and time.time() - old.stat().st_mtime > STALE_S:
            shutil.rmtree(old, ignore_errors=True)
    return out
