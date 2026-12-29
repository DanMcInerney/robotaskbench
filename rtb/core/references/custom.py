"""A case's own reference (`reference: {kind: python, module: ./solve.py}`): the one `Agent` class of that file."""

from __future__ import annotations

import inspect
import runpy
from pathlib import Path

from ..agents import Agent


def unknown_python_names(case, world) -> list[str]:
    module = case.reference.get("module")
    return [] if module and Path(module).is_file() else [f"python reference module {module!r}"]


class PythonReference(Agent):
    name = "reference"
    privileged = True

    def __init__(self, entity: str = "robot"):
        pass

    def reset(self, case, world, obs):
        module = case.reference["module"]
        own = [thing for thing in runpy.run_path(module, run_name="reference").values()
               if inspect.isclass(thing) and issubclass(thing, Agent) and thing.__module__ == "reference"]
        if len(own) != 1:
            raise ValueError(f"{module} must hold one class that is an Agent, not {len(own)}")
        self._inner = own[0]()
        self._inner.reset(case, world, obs)

    def act(self, obs, truth=None):
        return self._inner.act(obs, truth)
