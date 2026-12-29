"""Compiled `MjModel`s, kept so that episodes with the same world, objects, movers and robots compile once: in memory,
each use a copy of its own, and on disk as `$RTB_CACHE/models/<key>.mjb`.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import shutil
import threading
from collections import OrderedDict
from contextlib import suppress

import mujoco
import numpy as np

from ..actors.movers import MoverSet
from ..core.cachefile import path_digest, publish, temp_for
from ..core.case import Case
from ..core.paths import cache_dir, cache_root
from ..core.placement import may_start, object_starts, objects_present
from ..core.provenance import current_tree
from ..core.stations import stations_of
from ..core.world import WorldMap, stand_of
from ..robots import imported_robot_dir
from .robots import adapter_for
from .robots.base import Robot
from .scene import assemble, robot_specs, step_divider_of

MAX_MEMORY_BYTES = 512 * 1024 * 1024
MAX_DISK_MODELS = 64
MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024  # never fill a small disk with cached .mjb files

_LOCK = threading.Lock()
_MEMORY: OrderedDict[str, mujoco.MjModel] = OrderedDict()


@functools.lru_cache(maxsize=1)
def _code() -> str | None:
    """The code this process runs, so that no model on disk outlives an edit. None where it can't tell, as in a
    container with no git, and nothing is then kept on disk."""
    return current_tree()


def _plain(value):
    return value.tolist() if isinstance(value, (np.ndarray, np.generic)) else value.model_dump(mode="json")


def model_key(case: Case, world: WorldMap, seed: int, movers: MoverSet) -> str:
    """A hash of all that goes into the compiled model: not where a loose object starts, which the plant sets afterwards,
    but for a `knife`, whose stand is part of the world, and where it may, which its friction pairs follow from."""
    from ..places.compiler import inputs

    place, starts, objects = world.extra["place"], object_starts(case, world, seed), objects_present(case, seed)
    body = {"name", "shape", "size", "mass", "friction", "material", "asset", "colour"}
    made_from = {
        "code": [mujoco.__version__, _code()],
        "world": [world.name, world.spots, world.regions, world.extra, inputs(world, objects)],
        "place": [seed if place.get("randomize") else None,
                  {name: stand_of(name, choice, seed) for name, choice in (place.get("choices") or {}).items()}],
        "stations": [name for name, _ in stations_of(case, world)],
        "objects": [o.model_dump(mode="json", include=body) for o in objects],
        "may_start": may_start(case, world),
        "knives": [starts[o.name] for o in objects if o.shape == "knife"],
        "movers": [[m.name, m.kind, m.radius, m.spec.colour] for m in movers],
        "robots": [[r.entity, r.name, r.start(world), r.yaw, r.options,
                    path_digest(folder) if (folder := imported_robot_dir(r.name)) else None] for r in robot_specs(case)],
    }
    return hashlib.sha256(json.dumps(made_from, sort_keys=True, default=_plain).encode()).hexdigest()[:24]


def _remember(key: str, model: mujoco.MjModel) -> None:
    with _LOCK:
        _MEMORY[key] = model
        while len(_MEMORY) > 1 and sum(m.nbuffer for m in _MEMORY.values()) > MAX_MEMORY_BYTES:
            _MEMORY.popitem(last=False)


def _recall(key: str) -> mujoco.MjModel | None:
    with _LOCK:
        if key in _MEMORY:
            _MEMORY.move_to_end(key)
            return _MEMORY[key]
    path = cache_root() / "models" / f"{key}.mjb"
    if _code() is not None and path.is_file():
        with suppress(ValueError):  # damaged, or another process has just dropped it
            model = mujoco.MjModel.from_binary_path(str(path))
            _remember(key, model)
            return model
    return None


def _save(key: str, model: mujoco.MjModel) -> None:
    with suppress(OSError):  # a cache it can't write, as a trial's world has
        folder = cache_dir("models")
        if shutil.disk_usage(folder).free < MIN_FREE_BYTES:
            return
        path = folder / f"{key}.mjb"
        beside = temp_for(path)
        mujoco.mj_saveModel(model, str(beside), None)
        publish(beside, path)
        for stale in sorted(folder.glob("*.mjb"), key=lambda p: p.stat().st_mtime)[:-MAX_DISK_MODELS]:
            stale.unlink()


def compiled(case: Case, world: WorldMap, seed: int, *,
             direct_dev: bool = False) -> tuple[mujoco.MjModel, MoverSet, dict[str, Robot]]:
    """The case's model on this seed, the caller's own, with its movers and its robots by entity, not yet bound."""
    movers = MoverSet(case.movers, world, seed)
    robots = {r.entity: adapter_for(r.name, r.options, direct_dev=direct_dev) for r in robot_specs(case)}
    key = model_key(case, world, seed, movers)
    if (model := _recall(key)) is None:
        model = assemble(case, world, seed, movers, robots).compile()
        _remember(key, model)
        if _code() is not None:
            _save(key, model)
    for entity, robot in robots.items():
        robot.step_divider = int(model.numeric(step_divider_of(entity)).data[0])
    return copy.copy(model), movers, robots
