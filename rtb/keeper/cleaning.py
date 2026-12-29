"""Removes what trials made in Docker, by the labels it carries (wire.py) and never by a name, so a keeper touches only
what was started through it. A trial's containers go first, then its volumes and networks, which the engine refuses to
remove while it still lets go of a container that used them."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .engine import Engine, EngineError
from .wire import KEEPER, TRIAL

CPUS_A_TURN = 10  # the machine's CPUs for each trial removed at once: a guard (measured: eight took 1.9 CPUs)
TRIES, AGAIN_S = 3, 1.0  # of a removal the engine refused


@dataclass
class Cleaning:
    """The removals of the keeper `ident`, on a machine of `cpus` CPUs."""

    engine: Engine
    ident: str
    cpus: int

    def __post_init__(self) -> None:
        self.turns = threading.BoundedSemaphore(max(1, self.cpus // CPUS_A_TURN))

    def remove(self, trial: str, only: list[str] | None = None) -> tuple[list[str], list[str]]:
        """Remove everything of `trial`'s, or `only` the things of these names (a boot that failed, before it is tried
        again). Returns the names removed, and those that could not be."""
        with self.turns:
            return self._remove({KEEPER: self.ident, TRIAL: trial}, None if only is None else set(only))

    def _remove(self, labels: dict[str, str | None], only: set[str] | None = None) -> tuple[list[str], list[str]]:
        removed, left = [], {}
        for attempt in range(TRIES):
            left = {}
            for kind, found, name_of, drop in (
                    ("container", self.engine.containers, lambda c: c["Names"][0].lstrip("/"), self.engine.remove_container),
                    ("volume", self.engine.volumes, lambda v: v["Name"], self.engine.remove_volume),
                    ("network", self.engine.networks, lambda n: n["Name"], self.engine.remove_network)):
                try:
                    things = found(labels)
                except (OSError, EngineError) as why:
                    left[f"every {kind}"] = str(why)
                    continue
                for thing in things:
                    name = name_of(thing)
                    if only is not None and name not in only:
                        continue
                    try:
                        drop(thing.get("Id") or name)
                        removed.append(name)
                    except (OSError, EngineError) as why:
                        left[name] = str(why)
            if not left:
                break
            if attempt + 1 < TRIES:
                time.sleep(AGAIN_S)
        return removed, [f"{name}: {why}" for name, why in left.items()]

    def sweep(self, held: Callable[[], set[str]]) -> tuple[list[str], list[str]]:
        """Remove what trials the keeper doesn't hold left, as `remove` does. `held()` is asked only once the things are
        listed: a trial makes nothing before it has room, so those of a new one can't be taken for strays."""
        strays: set[str] = set()
        for found in (self.engine.containers, self.engine.volumes, self.engine.networks):
            try:
                strays |= {(thing.get("Labels") or {}).get(TRIAL) for thing in found({KEEPER: self.ident})}
            except (OSError, EngineError):
                continue
        keep = held()
        removed, left = [], []
        for trial in sorted(t for t in strays if t and t not in keep):
            done, not_done = self.remove(trial)
            removed += done
            left += not_done
        return removed, left
