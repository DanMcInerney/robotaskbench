"""Which plant runs a case. Engines import lazily, so that naming them loads none."""

from __future__ import annotations

from importlib import import_module

from .core.case import Case
from .core.plant import Plant

ENGINES = {
    "fake": "rtb.fake.plant:KinematicPlant",
    "mujoco": "rtb.mujoco.plant:MujocoPlant",
}


def plant_factory(case: Case, **kwargs):
    module, cls = ENGINES[case.engine].split(":")
    plant_cls = getattr(import_module(module), cls)

    def make(**setup) -> Plant:
        """`setup` is what only this caller gives the plant, as `streams_exchanged`."""
        return plant_cls(**kwargs, **setup)

    return make
