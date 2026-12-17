"""Compiled `MjModel` binary & in-memory cache (`mj_saveModel` / `MjModel.from_binary_path`).

Compiling a layout world's `MjSpec` takes ~250–400 ms per episode even when the topology (world layout, per-seed
choices, station, loose objects, mover bodies, and robot kits) is identical. Caching the compiled `MjModel`:

- In-process (`_MEMORY` LRU, `copy.copy(model)` via C `mj_copyModel`): ~5–10 ms per build, completely isolated from
  any per-episode `MjModel` field mutation (such as TurtleBot3's `dof_frictionloss` adjustment or future perturbations).
- On-disk (`$RTB_CACHE/models/<key>.mjb`): ~20–30 ms across fresh processes/containers, written atomically when the
  cache directory is writable and safely read-only inside world containers that mount `/cache:ro`.

This module stays strictly inside `rtb/mujoco/` and never imports `rtb.blender`.
"""

from __future__ import annotations

import copy
import ctypes
import functools
import hashlib
import json
import os
import shutil
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

import mujoco

from ..actors.movers import MoverSet
from ..core.case import Case, RobotSpec
from ..core.case_arg import path_digest
from ..core.categories import _imported_robot_dir
from ..core.placement import object_starts, objects_present
from ..core.provenance import tree_fingerprint
from ..core.stations import stations_of
from ..core.world import WorldMap
from .multirate import schedule_for_robots
from .robots import adapter_for
from .robots.base import Robot
from .scene import assemble, robot_specs

MAX_MEMORY_MODELS = 16
MAX_MEMORY_BYTES = 512 * 1024 * 1024  # 512 MiB cap across cached in-memory MjModels
MAX_DISK_MODELS = 64
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # never fill a small disk with cached .mjb files

_LOCK = threading.Lock()
_MEMORY: OrderedDict[str, mujoco.MjModel] = OrderedDict()
_STATS = {"memory_hits": 0, "disk_hits": 0, "misses": 0}
_LIBC = None


def _malloc_trim() -> None:
    """Return freed MuJoCo C heap arenas to the OS on glibc Linux after LRU eviction."""
    global _LIBC
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL("libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:
        pass


@functools.lru_cache(maxsize=1)
def _code_tag() -> str:
    """Process-cached code & MuJoCo version tag so on-disk `.mjb` entries never outlive code edits."""
    try:
        fp = tree_fingerprint()
    except Exception:
        fp = "unknown"
    return f"mj{mujoco.__version__}-{fp[:16]}"


def cache_root() -> Path:
    base = Path(os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb"))
    return base / "models"


def stats() -> dict[str, int]:
    with _LOCK:
        return dict(_STATS)


def clear(*, disk: bool = False) -> None:
    with _LOCK:
        had_any = bool(_MEMORY)
        _MEMORY.clear()
        for k in _STATS:
            _STATS[k] = 0
    if had_any:
        _malloc_trim()
    if disk:
        root = cache_root()
        if root.is_dir():
            for p in root.glob("*.mjb"):
                try:
                    p.unlink()
                except OSError:
                    pass


def _jsonable(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def model_key(
    case: Case,
    world: WorldMap,
    seed: int,
    movers: MoverSet,
    *,
    headless_physics: bool = False,
) -> str:
    """Exact structural hash of everything `scene.assemble` + `spec.compile` bake into `MjModel`.

    Freejoint loose-object spawn coordinates are applied at runtime into `MjData.qpos` / `MjModel.qpos0`
    in `MujocoPlant.build()` so every seed with identical topology reuses the same compiled `MjModel`
    (only `knife` embeds a static stand geom in `worldbody` and keeps its spawn in the structural key).
    """
    from .worlds import builder_for

    builder = builder_for(case, world)
    layout_choices = None
    if "layout" in world.extra:
        from ..core.layout import chosen
        from ..core.world_layout import layout_of

        layout_choices = chosen(layout_of(world), seed)

    starts = object_starts(case, world, seed)
    objs = [
        {
            "name": o.name,
            "shape": o.shape,
            "size": list(o.size),
            "mass": o.mass,
            "friction": o.friction,
            **({"material": o.material} if o.material is not None else {}),
            **({"asset": o.asset} if getattr(o, "asset", None) is not None else {}),
            **({"mesh_package": o.mesh_package} if getattr(o, "mesh_package", None) is not None else {}),
            "colour": list(o.colour),
            **({"start": [round(float(x), 6) for x in starts[o.name]]} if o.shape == "knife" else {}),
        }
        for o in objects_present(case, seed)
    ]
    mover_specs = [
        {"name": m.name, "kind": m.kind, "radius": round(float(m.radius), 6),
         "colour": list(m.spec.colour) if m.spec.colour is not None else None}
        for m in movers
    ]
    solvers = [
        {
            "entity": robot.entity,
            "name": robot.name,
            **({"package": path_digest(pkg)} if (pkg := _imported_robot_dir(robot.name)) else {}),
            "start": [round(float(x), 6) for x in robot.start(world)],
            "yaw": round(float(robot.yaw), 6),
            "options": _jsonable(robot.options),
        }
        for robot in robot_specs(case)
    ]
    found_stations = [name for name, _ in stations_of(case, world)]
    station_sig = found_stations[0] if len(found_stations) == 1 else (found_stations or None)

    payload = {
        "tag": _code_tag(),
        "builder": f"{type(builder).__module__}.{type(builder).__qualname__}",
        "world": world.name,
        "spots": {k: [round(float(x), 6) for x in v] for k, v in sorted(world.spots.items())},
        "regions": {k: _jsonable(v) for k, v in sorted(world.regions.items())},
        "extra": _jsonable(world.extra),
        "place_seed": seed if (isinstance(world.extra.get("place"), dict) and world.extra["place"].get("randomize")) else None,
        "layout_choices": _jsonable(layout_choices),
        "station": station_sig,
        "objects": objs,
        "movers": mover_specs,
        "solvers": solvers,
        "case_options": _jsonable(case.options),
        "physics": case.physics,
        "look": case.look,
        **({"headless_physics": True} if headless_physics else {}),
    }
    if not headless_physics and (place := world.extra.get("place")):
        from ..places.pbr_materials import texture_inputs

        payload["textures"] = texture_inputs(place, Path(world.extra.get("_source_dir") or "."))
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _make_adapter(robot: RobotSpec, world: WorldMap, physics: str, look: str, *, direct_dev: bool = False) -> Robot:
    adapter = adapter_for(robot.name, robot.options, direct_dev=direct_dev)
    adapter.physics = physics
    adapter.look = look
    if hasattr(adapter, "world_name"):
        adapter.world_name = world.name
    return adapter


def _model_nbytes(model: mujoco.MjModel) -> int:
    return int(getattr(model, "nbuffer", 0) or 0)


def _remember(key: str, model: mujoco.MjModel) -> None:
    evicted = False
    with _LOCK:
        _MEMORY[key] = model
        _MEMORY.move_to_end(key)
        total_bytes = sum(_model_nbytes(m) for m in _MEMORY.values())
        while len(_MEMORY) > MAX_MEMORY_MODELS or (len(_MEMORY) > 1 and total_bytes > MAX_MEMORY_BYTES):
            _, old = _MEMORY.popitem(last=False)
            total_bytes -= _model_nbytes(old)
            evicted = True
    if evicted:
        _malloc_trim()


def _save_disk(key: str, model: mujoco.MjModel) -> None:
    root = cache_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(root).free < MIN_FREE_BYTES:
            return
        target = root / f"{key}.mjb"
        if target.is_file():
            return
        tmp = root / f".{key}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            mujoco.mj_saveModel(model, str(tmp), None)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        _prune_disk(root)
    except OSError:
        return  # read-only mount (e.g. world container `/cache:ro`) or transient FS error


def _prune_disk(root: Path) -> None:
    try:
        files = sorted(root.glob("*.mjb"), key=lambda p: p.stat().st_mtime, reverse=True)
    except OSError:
        return
    for stale in files[MAX_DISK_MODELS:]:
        try:
            stale.unlink()
        except OSError:
            pass


def _make_adapters(
    robots: list[RobotSpec],
    world: WorldMap,
    physics: str,
    look: str,
    *,
    direct_dev: bool = False,
) -> dict[str, Robot]:
    adapters = {r.entity: _make_adapter(r, world, physics, look, direct_dev=direct_dev) for r in robots}
    if len(robots) > 1 and len({r.name for r in robots}) > 1:
        schedule = schedule_for_robots([(r.entity, r.name, physics, r.options) for r in robots])
        for entity, adapter in adapters.items():
            adapter.step_divider = schedule.dividers[entity]
    return adapters


def compiled(
    case: Case,
    world: WorldMap,
    seed: int,
    *,
    direct_dev: bool = False,
    headless_physics: bool = False,
) -> tuple[mujoco.MjModel, MoverSet, dict[str, Robot]]:
    """Return an isolated compiled `MjModel`, fresh `MoverSet`, and unbound `Robot` adapters for `(case, world, seed)`.

    Checks the in-process LRU cache first (`mj_copyModel`), then the on-disk `.mjb` cache, falling back to full
    `scene.assemble` + `spec.compile` on a miss.
    """
    movers = MoverSet(case.movers, world, seed, case.physics)
    key = model_key(case, world, seed, movers, headless_physics=headless_physics)
    robots = robot_specs(case)

    with _LOCK:
        cached = _MEMORY.get(key)
        if cached is not None:
            _MEMORY.move_to_end(key)
            _STATS["memory_hits"] += 1
    if cached is not None:
        adapters = _make_adapters(robots, world, case.physics, case.look, direct_dev=direct_dev)
        return copy.copy(cached), movers, adapters

    disk_path = cache_root() / f"{key}.mjb"
    if disk_path.is_file():
        try:
            loaded = mujoco.MjModel.from_binary_path(str(disk_path))
            _remember(key, loaded)
            with _LOCK:
                _STATS["disk_hits"] += 1
            adapters = _make_adapters(robots, world, case.physics, case.look, direct_dev=direct_dev)
            return copy.copy(loaded), movers, adapters
        except Exception:
            try:
                disk_path.unlink()
            except OSError:
                pass

    scene = assemble(case, world, seed, direct_dev=direct_dev, headless_physics=headless_physics)
    model = scene.spec.compile()
    _remember(key, copy.copy(model))
    with _LOCK:
        _STATS["misses"] += 1
    _save_disk(key, model)
    return model, scene.movers, scene.adapters
