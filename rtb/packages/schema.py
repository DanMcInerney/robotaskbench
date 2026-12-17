"""Pydantic schemas for RTB's 7 portable package kinds and `proof.json`."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PackageKind = Literal["robot", "part", "object", "place", "task", "arena", "mover"]
PACKAGE_KINDS: tuple[PackageKind, ...] = ("robot", "part", "object", "place", "task", "arena", "mover")

ProofLevel = Literal["unproven", "soundness", "solver", "demonstration", "reference"]
PROOF_RANK: dict[str, int] = {
    "unproven": 0,
    "soundness": 1,
    "solver": 2,
    "demonstration": 3,
    "reference": 4,
}


def meets_proof_level(actual: str, minimum: str) -> bool:
    """Return True if `actual` proof level satisfies `minimum` (unproven < solver < demonstration < reference)."""
    if actual not in PROOF_RANK:
        raise ValueError(f"unknown proof level {actual!r}; valid: {list(PROOF_RANK)}")
    if minimum not in PROOF_RANK:
        raise ValueError(f"unknown minimum proof level {minimum!r}; valid: {list(PROOF_RANK)}")
    return PROOF_RANK[actual] >= PROOF_RANK[minimum]


class GateResult(BaseModel):
    """Outcome of one automated soundness or validity gate in `proof.json`."""

    model_config = ConfigDict(extra="forbid")
    passed: bool
    detail: str = ""
    duration_s: float | None = None


class ProofBand(BaseModel):
    """Reference timing band recorded across proven seeds."""

    model_config = ConfigDict(extra="forbid")
    median_s: float = Field(ge=0)
    max_s: float = Field(ge=0)
    min_s: float | None = Field(default=None, ge=0)
    seeds: list[int] = Field(default_factory=list)


class ProofRecord(BaseModel):
    """Machine-readable evidence record (`proof.json`) for a content package or case."""

    model_config = ConfigDict(extra="forbid")
    kind: PackageKind
    target_id: str
    robot: str | None = None
    world: str | None = None
    content_hash: str
    proven_by: ProofLevel = "unproven"
    passed: bool = False
    gates: dict[str, GateResult] = Field(default_factory=dict)
    band: ProofBand | None = None
    stl: dict[str, Any] | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    rtb_tree: str = ""

    def satisfies(self, min_level: ProofLevel) -> bool:
        """Whether this proof record passes and meets `min_level`."""
        effective = self.proven_by if self.passed else "unproven"
        return meets_proof_level(effective, min_level)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "ProofRecord":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)


class PackageManifest(BaseModel):
    """Universal manifest for any of RTB's 7 portable package kinds (`package.yaml` or `<kind>.yaml`)."""

    model_config = ConfigDict(extra="forbid")
    kind: PackageKind
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    summary: str = ""
    tags: list[str] = Field(default_factory=list)
    depends: list[str] = Field(default_factory=list)
    assets: list[str] = Field(default_factory=list)
    entry: str | None = None
    reference: dict[str, Any] | str | None = None
    spec: dict[str, Any] = Field(default_factory=dict)
    proven_by: ProofLevel = "unproven"
    content_hash: str = ""


class PartSpec(BaseModel):
    """Manifest schema for a `part` package (servo, motor, IMU, lidar, camera, bus)."""

    model_config = ConfigDict(extra="allow")
    kind: Literal["part"] = "part"
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    category: Literal["servo", "motor", "imu", "range", "lidar", "camera", "bus", "other"] = "other"
    protocol: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


class PlaceSpec(BaseModel):
    """Manifest schema for a `place` package (unified room/surface/arena world)."""

    model_config = ConfigDict(extra="allow")
    kind: Literal["place"] = "place"
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    world: str | None = None
    mounts: dict[str, Any] = Field(default_factory=dict)
    regions: dict[str, Any] = Field(default_factory=dict)
    spots: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    """Manifest schema for a `task` package (goal/mission, capabilities, reference, limits)."""

    model_config = ConfigDict(extra="allow")
    kind: Literal["task"] = "task"
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    world: str | None = None
    say: str = ""
    needs: list[str] = Field(default_factory=list)
    mission: dict[str, Any] | None = None
    success: dict[str, Any] | None = None
    reference: dict[str, Any] | str | None = None
    limit_s: float = Field(default=180.0, gt=0)


class ArenaSpec(BaseModel):
    """Manifest schema for an `arena` (multi-robot game) package."""

    model_config = ConfigDict(extra="allow")
    kind: Literal["arena"] = "arena"
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    world: str | None = None
    template: str | None = None
    roster: list[dict[str, Any]] = Field(default_factory=list)
    rules: dict[str, Any] = Field(default_factory=dict)
    limit_s: float = Field(default=240.0, gt=0)
