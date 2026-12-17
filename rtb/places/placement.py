"""Grading for generated placement tasks. The hold covers the entire setting."""

from __future__ import annotations

from collections.abc import Iterable


def placement(targets: Iterable[tuple[str, str]], *, seconds: float = 0.5, extra: Iterable[dict] = ()) -> dict:
    checks = []
    for item, region in targets:
        checks.extend([
            {"inside": {"entity": item, "region": region}},
            {"at_rest": {"entity": item}},
            {"not": {"contact": {"a": "robot", "b": item}}},
        ])
    if not checks:
        raise ValueError("placement requires at least one item and destination")
    return {"held_for": {"seconds": seconds, "check": {"all": checks + list(extra)}}}
