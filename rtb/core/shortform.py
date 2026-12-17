"""What a short form of a case is, for both its composers (rtb/core/compose.py's on the floor, rtb/core/station_blocks.py's
at a station): a task as text or as a mapping of one block (`Asked`), what a case may change of a block (`OVERRIDES`,
`changed`), the solver it gives, and the mapping both make of their tasks (`assembled`). Each refuses by a ValueError.
compose.py says what a short form may hold.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass

from .blocks import BY_WAY

# What a short form leaves out of the case itself. Its limit from the reference's time is each block's own
# (`Block.limit_from`): the case has the form of a block that goes a way, and a task of another block its own.
DERIVED = {"engine": "mujoco", "seeds": {"dev": [0, 1, 2], "test": [100, 101, 102]}, "limit_from_reference": BY_WAY}
OVERRIDES = ("say", "directions", "text", "limit_s", "hold_s", "at", "reference")  # what a case may change of a block

NAME = r"[A-Za-z0-9_]+"
_TASK = re.compile(rf"([A-Za-z_]+)(?:\s*:\s*({NAME})(?:\s*>\s*({NAME}))?)?")


def read_task(text: str) -> tuple[str, tuple[str, ...]] | None:
    """A task's text as its block and its names; None for text that is none."""
    match = _TASK.fullmatch(text.strip())
    return None if match is None else (match[1], tuple(n for n in match.groups()[1:] if n))


def task_text(block: str, names) -> str:
    """A task of a chain's text: `block`, `block:name` or `block:name>name`."""
    return block + (":" + ">".join(names) if names else "")


def is_block(task) -> bool:
    """Whether a short form's task is named by its block, and not written out."""
    return isinstance(task, str) or (isinstance(task, dict) and "category" not in task)


def is_short(data) -> bool:
    """Whether a case's mapping is a short form: one of its tasks is a block and not a `Task` written out."""
    return isinstance(data, dict) and isinstance(data.get("tasks"), list) and any(map(is_block, data["tasks"]))


def solver(data: dict) -> dict | None:
    """The solver's robot as the short form gives it, by `robot` or among its `robots`."""
    robots = [data["robot"]] if "robot" in data else data.get("robots") or []
    return next((r for r in robots if isinstance(r, dict) and r.get("role", "solver") == "solver"), None)


def given_spots(data: dict) -> tuple[dict[str, list[str]], set[str]]:
    """The spots of each loose object and each mover of kind object the case gives itself, by name, and which of them
    are movers."""
    def spots(value) -> list[str]:
        return [value] if isinstance(value, str) else list(value or [])

    objects = {o["name"]: spots(o.get("at")) for o in data.get("objects") or [] if isinstance(o, dict) and "name" in o}
    movers = {m["name"]: spots(m.get("start")) for m in data.get("movers") or []
              if isinstance(m, dict) and "name" in m and m.get("kind") == "object"}
    return {**objects, **movers}, set(movers)


@dataclass(frozen=True)
class Asked:
    """A task a short form asks for by its block: the block, its names, the places it gives the block's thing (`at`),
    and the rest of what it changes. `said` names the task (`task 2 (dock)`), and `label` its case too."""

    said: str
    label: str
    block: str
    names: tuple[str, ...]
    at: object
    changes: dict

    @classmethod
    def of(cls, case: str, i: int, task, setting: str, here: str) -> Asked:
        """Task `i` of the case a refusal calls `case`, which may name the blocks of `setting` alone
        (rtb/core/abilities.py). `here` is what is so of this case, for a block of the other setting's."""
        from .abilities import SAID, SETTINGS  # inside: it imports both settings' blocks

        try:
            block, names, changes = _read(task)
        except ValueError as e:
            raise ValueError(f"{case}: task {i}: {e}") from None
        said = f"task {i} ({task_text(block, names)})"
        if block not in SETTINGS[setting]:
            other = next((SAID[s] for s, blocks in SETTINGS.items() if block in blocks), None)
            elsewhere = f" (it is done {other}, and {here})" if other else ""
            raise ValueError(f"{case}: {said}: no block {block!r}{elsewhere}; the blocks are "
                             f"{', '.join(SETTINGS[setting])}")
        return cls(said, f"{case}: {said}", block, names, changes.pop("at", None), changes)


def _read(task) -> tuple[str, tuple[str, ...], dict]:
    """A block task of a short form as its block, its names and what the case changes of it."""
    if isinstance(task, str):
        found = read_task(task)
        if found is None:
            raise ValueError(f"{task!r} is not `block`, `block:name` or `block:name>name`")
        return *found, {}
    blocks = [k for k in task if k not in OVERRIDES]
    if len(blocks) != 1:
        raise ValueError(f"a task names one block, with any of {', '.join(OVERRIDES)}; this one has the keys "
                         f"{', '.join(map(str, task))}")
    names = task[blocks[0]]
    if names is not None and not (isinstance(names, str) and re.fullmatch(rf"\s*{NAME}(\s*>\s*{NAME})?\s*", names)):
        raise ValueError(f"{blocks[0]}: its names are `name` or `name>name`, or null for a block with none; got "
                         f"{names!r}")
    return (str(blocks[0]), tuple(n.strip() for n in names.split(">")) if names else (),
            {k: v for k, v in task.items() if k in OVERRIDES})


def changed(task: dict, changes: dict) -> dict:
    """A block's task with the case's changes laid over it."""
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
    """The short form but for its tasks, with what it leaves out (`DERIVED`, and `here` in place of it)."""
    return {**copy.deepcopy({**DERIVED, **here}), **{k: v for k, v in data.items() if k != "tasks"}}


def assembled(out: dict, tasks: list[dict], forms: list[dict | None], first: str) -> dict:
    """The mapping `Case.model_validate` takes: `out`, the case but for its tasks, with the tasks in it. Each has its
    block's limit form where that is not the case's (`forms`: None where the case gives one for them all, or the task
    is written out). A list of one task is a case of one task, its fields at the top; `first` names it in a refusal."""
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
