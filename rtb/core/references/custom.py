"""Task-owned custom Python reference (`reference: {kind: python, module: ./ref.py, ...}`).

Allows any custom task or package to bring its own privileged reference (~10 lines over `rtb.author.skills` or `Agent`)
without modifying RTB's core `KINDS` table.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

from ..agents import Agent


def _load_module(module_path: Path):
    spec = importlib.util.spec_from_file_location(f"rtb_custom_ref_{abs(hash(str(module_path)))}", module_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load Python reference module from {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_agent(ref_block: dict, case, world) -> Agent:
    mod_path = Path(ref_block["module"])
    if not mod_path.is_file():
        raise ValueError(f"python reference module not found: {mod_path}")
    mod = _load_module(mod_path)
    params = ref_block.get("params") or {}
    cls_name = ref_block.get("class")
    if cls_name:
        obj = getattr(mod, cls_name, None)
        if obj is None:
            raise ValueError(f"python reference module {mod_path} has no attribute {cls_name!r}")
        if inspect.isclass(obj) and issubclass(obj, Agent):
            return obj(**params) if params else obj()
        if callable(obj):
            return obj(case, world, params)
        raise ValueError(f"{mod_path}:{cls_name} must be an Agent subclass or callable")

    factory = getattr(mod, "make_reference", None)
    if callable(factory):
        return factory(case, world, params)

    # Auto-discover the first concrete Agent subclass defined in this module
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if issubclass(obj, Agent) and obj is not Agent and obj.__module__ == mod.__name__:
            return obj(**params) if params else obj()
    raise ValueError(f"python reference module {mod_path} defines neither `make_reference` nor an `Agent` subclass")


def unknown_python_names(case, world) -> list[str]:
    ref = case.reference
    if not isinstance(ref, dict) or not isinstance(ref.get("module"), str) or not ref["module"].strip():
        return ["python reference `module` (path to .py file)"]
    p = Path(ref["module"])
    if not p.is_file():
        return [f"python reference module {ref['module']!r}"]
    return []


class PythonReference(Agent):
    """Wrapper `Agent` delegating to a task-owned Python reference module."""

    name = "reference"
    privileged = True

    def __init__(self, entity: str = "robot"):
        self.entity = entity
        self._inner: Agent | None = None

    def reset(self, case, world, obs):
        self._inner = _resolve_agent(case.reference, case, world)
        self._inner.reset(case, world, obs)

    def next_task(self, case, world, obs):
        if case.reference.get("kind") == "python":
            self._inner = _resolve_agent(case.reference, case, world)
            self._inner.reset(case, world, obs)
        elif self._inner is not None:
            self._inner.next_task(case, world, obs)

    def act(self, obs, truth=None):
        return [] if self._inner is None else self._inner.act(obs, truth)
