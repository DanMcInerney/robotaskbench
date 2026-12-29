"""`rtb schema [KIND]`: JSON Schemas of what an author writes, for coding agents and editors."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from pydantic import TypeAdapter

from ..exits import Refused

# each kind's type, by its module: only the one asked for is loaded
KINDS = {
    "bench": ("rtb.bench.bench", "Bench"),
    "case": ("rtb.core.case", "Case"),
    "mover": ("rtb.core.case", "MoverSpec"),
    "object": ("rtb.core.case", "ObjectSpec"),
    "place": ("rtb.places", "PlaceDefinition"),
    "proof": ("rtb.core.proofs", "ProofRecord"),
    "robot": ("rtb.robots.manifest", "Robot"),
    "solver": ("rtb.box.solver", "Solver"),
    "station": ("rtb.core.stations", "Station"),
}


def kinds() -> tuple[str, ...]:
    return tuple(KINDS)


def schema_of(kind: str) -> dict[str, Any]:
    if kind not in KINDS:
        raise Refused(f"no schema {kind!r}; available kinds: {', '.join(KINDS)}", code="unknown_schema",
                      choices=list(KINDS))
    module, name = KINDS[kind]
    return TypeAdapter(getattr(import_module(module), name)).json_schema()
