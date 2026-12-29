"""A case's or a robot's `proof.json`: what was checked of it, good only for the content it was written of."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import compose, pairs
from .case import Case, load_case
from .case_arg import CaseArg

_IGNORE_NAMES = frozenset({"proof.json", ".DS_Store"})
_IGNORE_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache"})

ProofLevel = Literal["unproven", "soundness", "solver", "demonstration", "reference"]
PROOF_RANK: dict[str, int] = {
    "unproven": 0,
    "soundness": 1,
    "solver": 2,
    "demonstration": 3,
    "reference": 4,
}


def meets_proof_level(actual: str, minimum: str) -> bool:
    if actual not in PROOF_RANK:
        raise ValueError(f"unknown proof level {actual!r}; valid: {list(PROOF_RANK)}")
    if minimum not in PROOF_RANK:
        raise ValueError(f"unknown minimum proof level {minimum!r}; valid: {list(PROOF_RANK)}")
    return PROOF_RANK[actual] >= PROOF_RANK[minimum]


class GateResult(BaseModel):
    """How one check of the case went."""

    model_config = ConfigDict(extra="forbid")
    passed: bool
    detail: str = ""
    duration_s: float | None = None


class ProofBand(BaseModel):
    """The reference's times over the proven seeds."""

    model_config = ConfigDict(extra="forbid")
    median_s: float = Field(ge=0)
    max_s: float = Field(ge=0)
    min_s: float | None = Field(default=None, ge=0)
    seeds: list[int] = Field(default_factory=list)


class ProofRecord(BaseModel):
    """`proof.json`."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["robot", "task", "match"]
    target_id: str
    robot: str | None = None  # by name alone, as the world: files can move, and `content_hash` is theirs
    world: str | None = None
    content_hash: str
    proven_by: ProofLevel = "unproven"
    passed: bool = False
    gates: dict[str, GateResult] = Field(default_factory=dict)
    band: ProofBand | None = None
    stl: dict[str, Any] | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    rtb_tree: str = ""

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ProofRecord":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)


def hash_package(target: str | Path | dict[str, Any]) -> str:
    """A hash of a folder, a file or a mapping. It leaves out `proof.json`, so writing one doesn't undo it."""
    h = hashlib.sha256()
    if isinstance(target, dict):
        cleaned = {k: v for k, v in target.items() if k != "content_hash"}
        h.update(json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()[:16]

    p = Path(target)
    if p.is_file():
        h.update(p.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        return h.hexdigest()[:16]

    if not p.is_dir():
        raise FileNotFoundError(f"package path does not exist: {p}")

    files = sorted(
        f for f in p.rglob("*")
        if f.is_file() and f.name not in _IGNORE_NAMES and not (set(f.relative_to(p).parts) & _IGNORE_DIRS)
    )
    for f in files:
        rel = f.relative_to(p).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(f.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def proof_level_of(source: str | Path | Case, robot: str | None = None) -> ProofLevel:
    """How far a case is proven for `robot`: by a `proof.json` beside it that matches its content, as a shipped or
    versus case unchanged, or, for a chain, by every block in it being proven."""
    case = source if isinstance(source, Case) else load_case(source)
    team = case.is_multi_robot and case.match is None
    target_robot = robot or ("+".join(v.robot.name for v in case.sides()) if team else case.kit)
    named = "+".join(Path(name).name for name in target_robot.split("+"))
    if not isinstance(source, Case) and not compose.is_chain(source):
        arg = CaseArg.of(source)
        p = arg.source
        for cand in (p.with_suffix(".proof.json"), p.parent / "proof.json"):
            if not cand.is_file():
                continue
            try:
                rec = ProofRecord.load(cand)
            except (OSError, ValueError):
                continue
            if (not rec.passed or rec.target_id != case.id or rec.robot != named
                    or rec.kind != ("match" if case.match is not None else "task")
                    or any(not gate.passed for gate in rec.gates.values())):
                continue
            if rec.content_hash == arg.content_digest(robot=target_robot):
                return rec.proven_by

    # an author can keep a shipped id and change the task
    for path, kit in pairs.versus() if case.match is not None else pairs.shipped():
        if (path.stem, kit) == (case.id, target_robot) and case == load_case(path):
            return "reference"

    if compose.is_chain(source):
        from .abilities import ability
        from .world import WorldMap

        world = WorldMap.load(case.world)
        if all(ability(case.world, world, target_robot, cat, sealed=True).verdict == "proven" for cat in case.category):
            return "reference"

    return "unproven"
