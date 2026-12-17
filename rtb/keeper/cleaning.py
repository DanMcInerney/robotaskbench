"""Removing what trials made: the keeper's background work.

Everything a trial makes in Docker carries the keeper's label and the trial's (wire.py's `KEEPER`, `TRIAL`), and
is removed by those labels, never by a name's pattern: so a keeper touches only what was started through it, and
another tree's keeper's trials, another project's containers and an older RTB's are not its to see.

- **A trial's things** (`remove`): its containers, by force, then its volumes, then its networks, each tried
  `TRIES` times, since a volume or a network is refused while the engine still lets go of a container that used it.
  What could not be removed is said, by name, and is tried again by the sweep.
- **A few trials at a time** (`AT_ONCE` for every `CPUS_A_TURN` of the machine's CPUs): removals wait their turn
  here, in the one process that removes, where until the keeper they waited on lock files in the cache. As eight
  trials ended together on a DGX Spark the engine's busiest two seconds were 1.9 CPUs whether its removals took
  turns or not: the turns are a bound for more.
- **What dead owners left** (`sweep`): everything with the keeper's label whose trial the keeper does not hold. A
  trial's owner that went without removing it, and a keeper before this one that died with trials on it, leave
  such things.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .engine import Engine, EngineError
from .wire import KEEPER, TRIAL

CPUS_A_TURN = 10  # the machine's CPUs for each trial removed at once
TRIES, AGAIN_S = 3, 1.0  # a removal the engine refused, tried again after a moment


@dataclass
class Cleaning:
    """The keeper `ident`'s removals (the module's text), on a machine of `cpus` CPUs."""

    engine: Engine
    ident: str
    cpus: int

    def __post_init__(self) -> None:
        self.turns = threading.BoundedSemaphore(max(1, self.cpus // CPUS_A_TURN))

    def remove(self, trial: str, only: list[str] | None = None) -> tuple[list[str], list[str]]:
        """Remove everything of `trial`'s (the module's text), or `only` those of its things with these names (a boot
        that failed, whose trial goes on to boot again): the names removed, and those that could not be."""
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
        """Remove what trials the keeper does not hold left, as `remove` does. `held()` is asked for the trials it
        does hold only once the things are listed: a trial makes nothing before it has room, so one whose things
        were listed is among them, unless it has gone since."""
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
