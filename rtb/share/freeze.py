"""Deterministic lockfile generation and verification (`rtb freeze bench.yaml`).

Writes a `bench.lock` YAML pinning the bench hash, RTB tree, every trial's case/world hashes and proof levels,
and solver digest/reference so any teammate or CI runner can verify exact reproducibility.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..core import compose, yamlfile
from ..core.case import load_case
from ..core.case_arg import CaseArg
from ..core.provenance import tree_fingerprint
from ..core.world import WORLDS_DIR
from ..exits import Refused
from ..packages.catalog import proof_level_of
from ..packages.loader import hash_package


def _world_hash(world_name: str) -> str:
    cand = WORLDS_DIR / f"{world_name}.yaml"
    if cand.is_file():
        return hash_package(cand)
    p = Path(world_name)
    if p.is_file():
        return hash_package(p)
    return hash_package({"world": world_name})


def _compute_lock_body(bench_path: str | Path) -> dict[str, Any]:
    from ..bench import bench as B

    src = Path(bench_path).resolve()
    loaded = B.load(src)
    planned = B.plan(loaded)

    seen_cases: dict[str, dict[str, Any]] = {}
    worlds: dict[str, str] = {}
    base = src.parent
    for t in planned:
        if t.case in seen_cases:
            continue
        arg = CaseArg.from_root(t.case, base=base)
        case = load_case(arg.source)
        if compose.is_chain(arg.source):
            chash = hash_package({"chain": str(arg.source), "id": case.id})
        else:
            chash = hash_package(Path(arg.source))
        worlds[case.world] = _world_hash(case.world)
        seen_cases[t.case] = {
            "id": case.id,
            "world": case.world,
            "content_hash": chash,
            "proof_level": proof_level_of(arg.source, t.robot),
        }

    return {
        "bench": {
            "name": loaded.name,
            "file": src.name,
            "hash": loaded.hash,
            "min_proof_level": loaded.min_proof_level,
        },
        "rtb": {
            "tree": tree_fingerprint(),
        },
        "solver": loaded.solver,
        "worlds": dict(sorted(worlds.items())),
        "cases": dict(sorted(seen_cases.items())),
        "trials_count": len(planned),
        "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def freeze_bench(bench_path: str | Path, *, out_path: str | Path | None = None) -> dict[str, Any]:
    """Freeze `bench_path` to a lockfile (`<bench>.lock` by default) and return the lock metadata."""
    src = Path(bench_path).resolve()
    body = _compute_lock_body(src)
    dest = Path(out_path) if out_path is not None else src.with_suffix(".lock")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return {"ok": True, "lockfile": str(dest), **body}


def verify_lock(bench_path: str | Path, lock_path: str | Path) -> dict[str, Any]:
    """Verify `bench_path` against an existing lockfile, reporting any hash drift."""
    lpath = Path(lock_path)
    if not lpath.is_file():
        raise Refused(f"no lockfile at {lpath}")
    pinned = yamlfile.load(lpath)
    if not isinstance(pinned, dict):
        raise Refused(f"malformed lockfile {lpath}")
    current = _compute_lock_body(bench_path)

    diffs: list[str] = []
    if pinned.get("bench", {}).get("hash") != current["bench"]["hash"]:
        diffs.append(f"bench.hash: pinned {pinned.get('bench', {}).get('hash')!r} != current {current['bench']['hash']!r}")
    for w, wh in (pinned.get("worlds") or {}).items():
        cur_wh = current["worlds"].get(w)
        if cur_wh != wh:
            diffs.append(f"world {w}: pinned {wh!r} != current {cur_wh!r}")
    for c, info in (pinned.get("cases") or {}).items():
        cur = current["cases"].get(c)
        if cur is None:
            diffs.append(f"case {c!r}: missing from current bench")
        elif cur.get("content_hash") != info.get("content_hash"):
            diffs.append(f"case {c!r}: pinned {info.get('content_hash')!r} != current {cur.get('content_hash')!r}")

    return {"ok": not diffs, "lockfile": str(lpath), "diffs": diffs}
