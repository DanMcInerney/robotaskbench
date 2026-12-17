"""JSON Schemas for RTB's manifest and configuration kinds (`rtb schema [KIND]`).

Gives coding agents and editors exact machine-readable schemas for writing valid cases, bench files, stations,
solvers, robot manifests, objects, and movers without guessing keys or reading prose.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import TypeAdapter

from ..exits import Refused


def _case_schema() -> dict[str, Any]:
    from .case import Case

    return Case.model_json_schema()


def _bench_schema() -> dict[str, Any]:
    from ..bench.bench import Bench

    return Bench.model_json_schema()


def _station_schema() -> dict[str, Any]:
    from .stations import Station

    return Station.model_json_schema()


def _object_schema() -> dict[str, Any]:
    from .case import ObjectSpec

    return ObjectSpec.model_json_schema()


def _mover_schema() -> dict[str, Any]:
    from .case import MoverSpec

    return MoverSpec.model_json_schema()


def _solver_schema() -> dict[str, Any]:
    from ..box.solver import Solver

    return TypeAdapter(Solver).json_schema()


def _robot_schema() -> dict[str, Any]:
    from .. import robots

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "RobotManifest",
        "description": "Manifest for a robot package (`rtb/robots/<name>/robot.yaml`).",
        "type": "object",
        "additionalProperties": False,
        "required": ["name", "link"],
        "properties": {
            "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
            "link": {
                "type": "object",
                "additionalProperties": False,
                "required": ["level"],
                "properties": {"level": {"type": "string", "enum": list(robots.LEVELS)}},
            },
            "computer": {
                "type": "object",
                "additionalProperties": False,
                "required": ["image", "base"],
                "properties": {
                    "image": {"type": "string", "pattern": "^[a-z][a-z0-9_-]*$"},
                    "base": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["build"],
                        "properties": {
                            "inputs": {"type": "array", "items": {"type": "string"}},
                            "from_world": {"type": "boolean"},
                            "build": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["minutes", "gb"],
                                "properties": {
                                    "minutes": {"type": "integer", "minimum": 1},
                                    "gb": {"type": "number", "exclusiveMinimum": 0},
                                },
                            },
                        },
                    },
                    "files": {"type": "object", "additionalProperties": {"type": "string"}},
                },
            },
            "model": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "pinned": {"type": "string"},
                    "menagerie": {"type": "array", "items": {"type": "string"}},
                },
            },
            "firmware": {"type": "string"},
            "sdks": {"type": "array", "items": {"type": "string"}},
            "drive": {
                "type": "object",
                "additionalProperties": False,
                "required": ["topic", "message", "max"],
                "properties": {
                    "topic": {"type": "string"},
                    "message": {"type": "string", "enum": list(robots.MESSAGES)},
                    "max": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    "activate": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    }


def _package_schema() -> dict[str, Any]:
    from ..packages.schema import PackageManifest

    return PackageManifest.model_json_schema()


def _proof_schema() -> dict[str, Any]:
    from ..packages.schema import ProofRecord

    return ProofRecord.model_json_schema()


def _part_schema() -> dict[str, Any]:
    from ..packages.schema import PartSpec

    return PartSpec.model_json_schema()


def _place_schema() -> dict[str, Any]:
    from ..packages.schema import PlaceSpec

    return PlaceSpec.model_json_schema()


def _task_schema() -> dict[str, Any]:
    from ..packages.schema import TaskSpec

    return TaskSpec.model_json_schema()


def _arena_schema() -> dict[str, Any]:
    from ..packages.schema import ArenaSpec

    return ArenaSpec.model_json_schema()


BUILDERS: dict[str, Callable[[], dict[str, Any]]] = {
    "arena": _arena_schema,
    "bench": _bench_schema,
    "case": _case_schema,
    "mover": _mover_schema,
    "object": _object_schema,
    "package": _package_schema,
    "part": _part_schema,
    "place": _place_schema,
    "proof": _proof_schema,
    "robot": _robot_schema,
    "solver": _solver_schema,
    "station": _station_schema,
    "task": _task_schema,
}


def kinds() -> tuple[str, ...]:
    """Sorted manifest/schema kind names accepted by `rtb schema KIND`."""
    return tuple(sorted(BUILDERS))


def schema_of(kind: str) -> dict[str, Any]:
    """Return the JSON Schema dictionary for `kind`, or raise `Refused` with choices."""
    key = kind.strip().lower()
    if key not in BUILDERS:
        avail = list(kinds())
        raise Refused(f"no schema {kind!r}; available kinds: {', '.join(avail)}",
                      code="unknown_schema", choices=avail)
    return BUILDERS[key]()
