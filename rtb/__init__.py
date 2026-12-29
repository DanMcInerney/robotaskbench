"""RoboTaskBench: robot tasks in moving 3D worlds, each robot driven by its product's own interface.

    run = rtb.run("house-errands.yaml", solver="my-solver")    # as `rtb run`
    run.passed, run.code, run.trials, run.report()             # passed: True, False, or None for no verdict

    with rtb.up("house-errands.yaml", trial=0) as bed:         # as `rtb up`
        bed.robot_host, bed.tasks                              # drive it with the product's own client

    rtb.check("house-errands.yaml").trials                     # as `rtb check`

A bench file is a path, or its body as a dict. What RTB won't do as asked raises `rtb.Refused` before anything runs.
Each name's module is imported when it is first asked for.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .exits import Exit, Refused
    from .bench.check import check
    from .bench.run import run
    from .bench.up import up
    from .share import export_bundle

_FROM = {
    "Exit": ".exits",
    "Refused": ".exits",
    "check": ".bench.check",
    "export_bundle": ".share",
    "run": ".bench.run",
    "up": ".bench.up",
}
__all__ = sorted(_FROM)


def __getattr__(name: str):
    if name in _FROM:
        return getattr(import_module(_FROM[name], __name__), name)
    raise AttributeError(f"module 'rtb' has no attribute {name!r}")
