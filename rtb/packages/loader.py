"""Content-addressable hashing, loading, and validation for RTB packages."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..core import yamlfile
from .schema import PACKAGE_KINDS, PackageManifest, ProofLevel, ProofRecord

_IGNORE_NAMES = frozenset({"proof.json", ".DS_Store"})
_IGNORE_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache"})


@dataclass(frozen=True)
class LoadedPackage:
    """A resolved package from disk, paired with its computed content hash and optional `proof.json`."""

    manifest: PackageManifest
    root: Path
    manifest_path: Path
    content_hash: str
    proof: ProofRecord | None = None
    proof_fresh: bool = False

    @property
    def effective_proof_level(self) -> ProofLevel:
        if self.proof is not None and self.proof_fresh and self.proof.passed:
            return self.proof.proven_by
        return "unproven"


def hash_package(target: str | Path | dict[str, Any], *, full: bool = False) -> str:
    """Compute a deterministic content hash for a package directory, YAML file, or manifest dict.

    Ignores `proof.json` and Python bytecode caches so writing `proof.json` beside a package never invalidates its hash.
    """
    h = hashlib.sha256()
    if isinstance(target, dict):
        cleaned = {k: v for k, v in target.items() if k != "content_hash"}
        h.update(json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest = h.hexdigest()
        return digest if full else digest[:16]

    p = Path(target)
    if p.is_file():
        h.update(p.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        digest = h.hexdigest()
        return digest if full else digest[:16]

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
    digest = h.hexdigest()
    return digest if full else digest[:16]


def _find_manifest(path: Path) -> tuple[Path, Path]:
    if path.is_file():
        return path.parent, path
    if not path.is_dir():
        raise FileNotFoundError(f"no package at {path}")
    candidates = [path / "package.yaml", *(path / f"{k}.yaml" for k in PACKAGE_KINDS)]
    for cand in candidates:
        if cand.is_file():
            return path, cand
    raise FileNotFoundError(f"package directory {path} has no package.yaml or <kind>.yaml manifest")


def _normalize_manifest_data(raw: dict[str, Any], manifest_path: Path) -> dict[str, Any]:
    data = dict(raw)
    if "kind" not in data:
        stem = manifest_path.stem.lower()
        if stem in PACKAGE_KINDS:
            data["kind"] = stem
    if "id" not in data and "name" in data:
        data["id"] = data.pop("name")
    # Fold any kind-specific extra keys into `spec` when loading a shorthand `<kind>.yaml`
    known = set(PackageManifest.model_fields)
    extras = {k: v for k, v in data.items() if k not in known}
    if extras:
        merged_spec = {**extras, **(data.get("spec") if isinstance(data.get("spec"), dict) else {})}
        data = {k: v for k, v in data.items() if k in known}
        data["spec"] = merged_spec
    return data


def load_package(path: str | Path) -> LoadedPackage:
    """Load and validate a package directory or manifest YAML file, plus any sibling `proof.json`."""
    p = Path(path)
    root, manifest_path = _find_manifest(p)
    raw = yamlfile.load(manifest_path)
    if not isinstance(raw, dict):
        raise ValueError(f"package manifest {manifest_path} must be a YAML mapping")
    normalized = _normalize_manifest_data(raw, manifest_path)
    content_hash = hash_package(p if p.is_file() else root)
    normalized["content_hash"] = content_hash
    manifest = PackageManifest.model_validate(normalized)

    proof_path = (manifest_path.with_suffix(".proof.json") if p.is_file() else root / "proof.json")
    if not proof_path.is_file() and p.is_file():
        alt = root / "proof.json"
        if alt.is_file():
            proof_path = alt

    proof: ProofRecord | None = None
    proof_fresh = False
    if proof_path.is_file():
        proof = ProofRecord.load(proof_path)
        proof_fresh = proof.content_hash == content_hash
        if proof_fresh and proof.passed:
            manifest = manifest.model_copy(update={"proven_by": proof.proven_by})

    return LoadedPackage(
        manifest=manifest,
        root=root,
        manifest_path=manifest_path,
        content_hash=content_hash,
        proof=proof,
        proof_fresh=proof_fresh,
    )


def validate_package(path: str | Path) -> dict[str, Any]:
    """Validate a package on disk and return a structured JSON-ready report."""
    try:
        loaded = load_package(path)
    except (OSError, ValueError, ValidationError) as e:
        return {"ok": False, "path": str(path), "errors": [str(e)]}

    errors: list[str] = []
    for rel in loaded.manifest.assets:
        target = (loaded.root / rel).resolve()
        if not target.exists():
            errors.append(f"missing asset {rel!r}")
    if loaded.manifest.entry:
        entry_path = (loaded.root / loaded.manifest.entry).resolve()
        if not entry_path.exists():
            errors.append(f"missing entry file {loaded.manifest.entry!r}")

    return {
        "ok": not errors,
        "kind": loaded.manifest.kind,
        "id": loaded.manifest.id,
        "content_hash": loaded.content_hash,
        "proven_by": loaded.effective_proof_level,
        "proof_fresh": loaded.proof_fresh,
        "errors": errors,
    }
