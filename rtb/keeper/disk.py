"""A look at Docker's disk for one trial, whose owner stops a solver that writes past its cap: what each of its
containers wrote, and what is free. The keeper is a container, so its own root is on Docker's disk.

Counting a container's writes walks its files, and a solver's millions of empty ones can take that past `COUNT_S`: it is
then `uncounted`. If the world's take as long, which no solver writes to, the engine or the disk is why, and the look
fails."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..hosts.realtime import cgsample
from .engine import Engine, EngineError
from .wire import KEEPER, PART, TRIAL, WORLD

COUNT_S = 30.0  # for the engine's count of one container
CGROUP_EXACT_SHARE = 0.5  # of a container's cap: the kernel's cheap upper bound is enough below it
SLAB_EXACT_BYTES = 128 * 1024 * 1024  # of the kernel's inodes: more means many empty files, which that bound misses


def free_bytes() -> int | None:
    try:
        stat = os.statvfs("/")
    except OSError:
        return None
    return stat.f_bavail * stat.f_frsize


def cgroup_write_bound(cid: str) -> tuple[int, int] | None:
    """The kernel's upper bound on what a container wrote, in bytes, and the memory its inodes take, without a walk of
    its files. None where cgroup v2 doesn't count its I/O."""
    cg = cgsample.find(cid)
    if cg is None:
        return None
    try:
        if "io" not in Path(cg).parent.joinpath("cgroup.subtree_control").read_text(encoding="ascii").split():
            return None
        written = re.findall(r"\bwbytes=(\d+)", Path(cg, "io.stat").read_text(encoding="ascii"))
        memory = dict(line.split() for line in Path(cg, "memory.stat").read_text(encoding="ascii").splitlines())
    except (OSError, ValueError):
        return None
    held = int(memory.get("file_dirty", 0)) + int(memory.get("file_writeback", 0))
    return sum(map(int, written)) + held, int(memory.get("slab_reclaimable", 0))


def look(engine: Engine, keeper: str, trial: str, caps: dict[str, int], exact: bool) -> dict:
    """What each container of `caps` wrote, in bytes (none for one that has gone), those uncounted, and the bytes free.
    One far under its cap by the kernel's bound isn't walked, unless `exact`."""
    listed = engine.containers({KEEPER: keeper, TRIAL: trial})
    ids = {row["Names"][0].lstrip("/"): row["Id"] for row in listed if row.get("Names")}
    sizes: dict[str, int] = {}
    uncounted: list[str] = []
    for name, cap in caps.items():
        if name not in ids:
            continue
        if not exact and (bound := cgroup_write_bound(ids[name])) is not None:
            wrote, slab = bound
            if wrote < cap * CGROUP_EXACT_SHARE and slab < SLAB_EXACT_BYTES:
                sizes[name] = wrote
                continue
        try:
            wrote = engine.wrote(ids[name], COUNT_S)
        except TimeoutError:
            uncounted.append(name)
            continue
        if wrote is not None:
            sizes[name] = wrote
    if uncounted:
        world = next((row["Id"] for row in listed if (row.get("Labels") or {}).get(PART) == WORLD), None)
        try:
            if world is not None:
                engine.wrote(world, COUNT_S)
        except TimeoutError:
            raise EngineError(504, f"it counted no container's writes in {COUNT_S:g} s, the world's among them",
                              "a look at the trial's disk") from None
    return {"sizes": sizes, "uncounted": uncounted, "free": free_bytes()}
