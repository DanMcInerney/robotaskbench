"""Declarative goal extractor for `AutoAgent` (`rtb/core/auto_agent.py`)."""

from __future__ import annotations

from typing import Any

_GOAL_LEAVES = ("inside", "near", "joint_state", "held", "upright")
_LIST_COMBINATORS = ("then", "all", "any", "fallback")
_WRAP_COMBINATORS = ("held_for", "ever")


def extract_goal(check: Any) -> tuple[str, dict[str, Any]] | None:
    """Walk a declarative RTB check tree and return the first actionable goal leaf `(kind, params)`."""
    if not isinstance(check, dict):
        return None
    for leaf in _GOAL_LEAVES:
        if leaf in check and isinstance(check[leaf], dict):
            return leaf, check[leaf]
    for wrap in _WRAP_COMBINATORS:
        if wrap in check:
            inner = check[wrap]
            if wrap == "held_for" and isinstance(inner, dict):
                inner = inner.get("check")
            found = extract_goal(inner)
            if found is not None:
                return found
    for comb in _LIST_COMBINATORS:
        items = check.get(comb)
        if isinstance(items, list):
            for it in items:
                found = extract_goal(it)
                if found is not None:
                    return found
    if "if" in check and isinstance(check["if"], dict):
        for branch in ("then", "else"):
            found = extract_goal(check["if"].get(branch))
            if found is not None:
                return found
    if "on" in check and isinstance(check["on"], dict):
        return extract_goal(check["on"].get("do"))
    return None
