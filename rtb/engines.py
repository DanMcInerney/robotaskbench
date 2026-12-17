"""Which plant runs a case. Engines import lazily, so that listing the engines never loads one."""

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
        """A plant, with `setup`: what a caller gives it before its reset (a plant's own, as `streams_exchanged`)."""
        return plant_cls(**kwargs, **setup)

    return make
