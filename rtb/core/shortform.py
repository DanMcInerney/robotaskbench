"""How a case's short form is read, for the composers of the floor (compose.py) and of a station (station_blocks.py)."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from ..exits import labelled
from .blocks import BY_WAY

# What a case need not give. Its limit form is that of a block that goes a way; a task of another block carries its own.
DERIVED = {"engine": "mujoco", "seeds": {"dev": [0, 1, 2], "test": [100, 101, 102]}, "limit_from_reference": BY_WAY}
OVERRIDES = ("say", "directions", "text", "limit_s", "hold_s", "at", "reference")  # what a case may change of a block

NAME = r"[A-Za-z0-9_]+"
_TASK = re.compile(rf"([A-Za-z_]+)(?:\s*:\s*({NAME})(?:\s*>\s*({NAME}))?)?")


def read_task(text: str) -> tuple[str, tuple[str, ...]] | None:
    """A task's text as its block and its names; None when it is no such text."""
    match = _TASK.fullmatch(text.strip())
    return None if match is None else (match[1], tuple(n for n in match.groups()[1:] if n))


def task_text(block: str, names) -> str:
    return block + (":" + ">".join(names) if names else "")


def is_block(task) -> bool:
    return isinstance(task, str) or (isinstance(task, dict) and "category" not in task)


def is_short(data) -> bool:
    return isinstance(data, dict) and isinstance(data.get("tasks"), list) and any(map(is_block, data["tasks"]))


def solver(data: dict) -> dict | None:
    robots = [data["robot"]] if "robot" in data else data.get("robots") or []
    return next((r for r in robots if isinstance(r, dict) and r.get("role", "solver") == "solver"), None)


def given_spots(data: dict) -> tuple[dict[str, list[str]], set[str]]:
    """The spots that the case itself gives each object and each mover of kind object, and which of them are movers."""
    def spots(value) -> list[str]:
        return [value] if isinstance(value, str) else list(value or [])

    objects = {o["name"]: spots(o.get("at")) for o in data.get("objects") or [] if isinstance(o, dict) and "name" in o}
    movers = {m["name"]: spots(m.get("start")) for m in data.get("movers") or []
              if isinstance(m, dict) and "name" in m and m.get("kind") == "object"}
    return {**objects, **movers}, set(movers)


@dataclass(frozen=True)
class Asked:
    """A task that the case names by its block. `said` names it, `task 2 (dock)`, and `label` its case too."""

    said: str
    label: str
    block: str
    names: tuple[str, ...]
    at: object
    changes: dict

    @classmethod
    def of(cls, case: str, i: int, task, setting: str, here: str) -> Asked:
        """Task `i`, which may name only `setting`'s blocks. `here` says what is so of this case, for a refusal."""
        from .abilities import SAID, SETTINGS  # it imports both settings' blocks

        with labelled(f"{case}: task {i}"):
            block, names, changes = _read(task)
        said = f"task {i} ({task_text(block, names)})"
        if block not in SETTINGS[setting]:
            other = next((SAID[s] for s, blocks in SETTINGS.items() if block in blocks), None)
            elsewhere = f" (it is done {other}, and {here})" if other else ""
            raise ValueError(f"{case}: {said}: no block {block!r}{elsewhere}; the blocks are "
                             f"{', '.join(SETTINGS[setting])}")
        return cls(said, f"{case}: {said}", block, names, changes.pop("at", None), changes)


def _read(task: str | dict) -> tuple[str, tuple[str, ...], dict]:
    changes = {}
    if isinstance(task, dict):  # {find: red_box, at: [mb, mc]}, or {dock: null, say: ...}
        blocks = [k for k in task if k not in OVERRIDES]
        if len(blocks) != 1:
            raise ValueError(f"a task names one block, with any of {', '.join(OVERRIDES)}; this one has the keys "
                             f"{', '.join(map(str, task))}")
        changes = {k: v for k, v in task.items() if k in OVERRIDES}
        names = task[blocks[0]]
        task = f"{blocks[0]}" if names is None else f"{blocks[0]}:{names}"
    found = read_task(task)
    if found is None:
        raise ValueError(f"{task!r} is not `block`, `block:name` or `block:name>name`")
    return *found, changes


def changed(task: dict, changes: dict) -> dict:
    out = {**task, **{k: changes[k] for k in ("say", "limit_s", "hold_s") if k in changes}}
    brief = {k: changes[k] for k in ("directions", "text") if k in changes}
    if brief:
        out["brief"] = {**task.get("brief", {}), **brief}
    if "reference" in changes:
        if not isinstance(changes["reference"], dict):
            raise ValueError(f"`reference` gives keys to lay over the block's; got {changes['reference']!r}")
        out["reference"] = {**task["reference"], **changes["reference"]}
    return out


def derived(data: dict, **here) -> dict:
    return {**copy.deepcopy({**DERIVED, **here}), **{k: v for k, v in data.items() if k != "tasks"}}


def assembled(out: dict, tasks: list[dict], forms: list[dict | None], first: str) -> dict:
    """The mapping `Case.model_validate` takes. Each task has its block's limit form (`forms`) where that is not the
    case's. A list of one task becomes a case of one task, its fields at the top; `first` names it in a refusal."""
    if len(tasks) > 1:
        return {**out, "tasks": [task if form in (None, out["limit_from_reference"])
                                 else {**task, "limit_from_reference": form} for task, form in zip(tasks, forms)]}
    (task,), (form,) = tasks, forms
    if form is not None:
        out = {**out, "limit_from_reference": form}
    twice = sorted(set(task) & set(out))
    if twice:
        raise ValueError(f"{first}: the case gives {', '.join(twice)} at the top and on its one task")
    return {**out, **task, "category": [task["category"]]}
