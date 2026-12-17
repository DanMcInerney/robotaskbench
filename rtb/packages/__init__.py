"""Portable 7-package format and proof records for RoboTaskBench.

Every content kind (`robot`, `part`, `object`, `place`, `task`, `arena`, `mover`) is a self-contained directory (or
single YAML file) with a deterministic content hash, JSON Schema (`rtb schema <kind>`), and optional machine-readable
`proof.json` recording soundness/validity gates and `proven_by` trust level (`unproven` < `solver` < `demonstration` <
`reference`).
"""

from .catalog import builtin_packages, builtin_proofs, proof_level_of
from .loader import LoadedPackage, hash_package, load_package, validate_package
from .schema import (
    PACKAGE_KINDS,
    PROOF_RANK,
    GateResult,
    PackageKind,
    PackageManifest,
    ProofBand,
    ProofLevel,
    ProofRecord,
    meets_proof_level,
)

__all__ = [
    "GateResult",
    "LoadedPackage",
    "PACKAGE_KINDS",
    "PROOF_RANK",
    "PackageKind",
    "PackageManifest",
    "ProofBand",
    "ProofLevel",
    "ProofRecord",
    "builtin_packages",
    "builtin_proofs",
    "hash_package",
    "load_package",
    "meets_proof_level",
    "proof_level_of",
    "validate_package",
]
