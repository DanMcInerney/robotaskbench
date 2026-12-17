"""A look at Docker's disk for one trial: what each of its containers
wrote of its own, and what is free.

A trial's owner holds each solver to what it may write and Docker's disk to what it must keep (rtb/trial/trial.py's
`Watch`). Until the keeper each look started `docker` clients, and since 29 November 2026 one process on the machine
looked for all the others through lock files in the cache. Now the keeper looks, when a trial's owner asks
(wire.py's `disk`), with two calls to the engine on its socket and one read of its own root, and starts no process.

- **What a container wrote** is the engine's count (`SizeRw`), which walks the container's files: a solver's
  millions of empty ones take it past `COUNT_S`, and such a container is `uncounted`, for its owner to hold to its
  files. Unless the trial's world, which no solver writes to, takes as long: then the engine or the disk is why, and
  the look raises, as one the engine would not answer does.
- **What is free** is the keeper's own root's, since the keeper is a container and its root is on Docker's disk.
- Only the trial's own containers are looked at: those that carry the keeper's label and the trial's.
"""

from __future__ import annotations

import os
import time

from ..hosts.realtime import cgsample
from .engine import Engine, EngineError
from .wire import KEEPER, PART, TRIAL, WORLD

COUNT_S = 30.0  # the engine's count of one container's writes, at the most
CGROUP_EXACT_SHARE = 0.5  # run exact SizeRw walk once cgroup write bound reaches half of the container's cap
SLAB_EXACT_BYTES = 128 * 1024 * 1024  # run exact SizeRw walk if kernel dentry/inode slab grows (many-empty-files bomb)


def free_bytes() -> int | None:
    try:
        stat = os.statvfs("/")
    except OSError:
        return None
    return stat.f_bavail * stat.f_frsize


def cgroup_write_bound(cid: str) -> tuple[int, int] | None:
    """Fast O(1) kernel cgroup v2 upper bound on a container's writes without walking overlayfs (`SizeRw`).

    Returns `(wrote_bound_bytes, slab_reclaimable_bytes)` where `wrote_bound = io.stat wbytes + memory.stat
    (file_dirty + file_writeback)`, or `None` if cgroup v2 `io` accounting is unavailable for `cid` (so callers
    fall back to exact `engine.wrote()`).
    """
    cg = cgsample.find(cid)
    if cg is None:
        return None
    try:
        parent_ctrl = os.path.join(os.path.dirname(cg), "cgroup.subtree_control")
        with open(parent_ctrl, encoding="ascii") as f:
            if "io" not in f.read().split():
                return None
        wbytes = 0
        with open(os.path.join(cg, "io.stat"), encoding="ascii") as f:
            for line in f:
                for token in line.split()[1:]:
                    if token.startswith("wbytes="):
                        wbytes += int(token[7:])
        dirty = writeback = slab = 0
        with open(os.path.join(cg, "memory.stat"), encoding="ascii") as f:
            for line in f:
                parts = line.split()
                if len(parts) != 2:
                    continue
                if parts[0] == "file_dirty":
                    dirty = int(parts[1])
                elif parts[0] == "file_writeback":
                    writeback = int(parts[1])
                elif parts[0] == "slab_reclaimable":
                    slab = int(parts[1])
        return wbytes + dirty + writeback, slab
    except (OSError, ValueError):
        return None


def look(engine: Engine, keeper: str, trial: str, names: list[str], count_s: float = COUNT_S, *,
         caps: dict[str, int] | None = None, exact: bool = False) -> dict:
    """One look (the module's text): `{"began": the machine's monotonic clock, "took": s, "sizes": {name: bytes},
    "uncounted": [names], "free": bytes or None}`. A name with no container has no size: it has gone.

    When `caps` is given and `exact` is False, each container whose cgroup v2 write bound (`io.stat wbytes +
    file_dirty + file_writeback`) is well under its cap and whose inode/dentry slab is small skips the expensive
    `SizeRw` overlayfs tree walk completely.
    """
    began = time.monotonic()
    listed = engine.containers({KEEPER: keeper, TRIAL: trial})
    by_name = {row["Names"][0].lstrip("/"): row for row in listed if row.get("Names")}
    sizes: dict[str, int] = {}
    uncounted: list[str] = []
    fast_skipped = 0
    for name in names:
        if name not in by_name:
            continue
        cid = by_name[name]["Id"]
        cap = (caps or {}).get(name)
        if not exact and cap is not None and (bound := cgroup_write_bound(cid)) is not None:
            wrote_bound, slab = bound
            if wrote_bound < int(cap * CGROUP_EXACT_SHARE) and slab < SLAB_EXACT_BYTES:
                sizes[name] = wrote_bound
                fast_skipped += 1
                continue
        try:
            wrote = engine.wrote(cid, count_s)
        except TimeoutError:
            uncounted.append(name)
            continue
        if wrote is not None:
            sizes[name] = wrote
    if uncounted:  # the engine's fault or the container's? The world's is one no solver writes to
        world = next((row["Id"] for row in listed if (row.get("Labels") or {}).get(PART) == WORLD), None)
        try:
            if world is not None:
                engine.wrote(world, count_s)
        except TimeoutError:
            raise EngineError(504, f"it counted no container's writes in {count_s:g} s, the world's among them",
                              "a look at the trial's disk") from None
    return {"began": began, "took": round(time.monotonic() - began, 3), "sizes": sizes, "uncounted": uncounted,
            "free": free_bytes(), "fast_skipped": fast_skipped}
