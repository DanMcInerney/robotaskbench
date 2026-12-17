"""RoboTaskBench: robot tasks in moving 3D worlds, with swappable robots, each driven by its product's own interface.

    import rtb

    run = rtb.run("house-errands.yaml", solver="my-solver")    # as `rtb run`: every trial of a bench file
    run.passed          # True, False, or None (no verdict)
    run.code            # `rtb run`'s exit code (`rtb.Exit`): 0 passed, 1 failed, 2 no verdict, 130 interrupted
    run.trials          # each trial's outcome, why, and its folder
    run.report()        # report.json's body

    with rtb.up("house-errands.yaml", trial=0) as bed:         # as `rtb up`: one trial as a test bed
        bed.robot_host, bed.tasks                              # then drive it with the product's own client

    rtb.check("house-errands.yaml").trials                     # as `rtb check`: what a file comes to, N/A said

A bench file is a path, or its body as a dict. What RTB will not do as asked raises `rtb.Refused`, a ValueError, before
anything runs. Each name is imported from its own module (`_FROM`) when first asked for, so `import rtb` alone loads
nothing else.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .api import Arena, Bench, Mission, Robot, Scene, Task
    from .exits import Exit, Refused
    from .bench.check import check
    from .bench.run import run
    from .bench.up import up
    from .share.bundle import export_bundle
    from .share.freeze import freeze_bench

_FROM = {
    "Arena": ".api",
    "Bench": ".api",
    "Exit": ".exits",
    "Mission": ".api",
    "Refused": ".exits",
    "Robot": ".api",
    "Scene": ".api",
    "Task": ".api",
    "check": ".bench.check",
    "export_bundle": ".share.bundle",
    "freeze_bench": ".share.freeze",
    "run": ".bench.run",
    "up": ".bench.up",
}
__all__ = sorted(_FROM)


def __getattr__(name: str):
    if name in _FROM:
        return getattr(import_module(_FROM[name], __name__), name)
    raise AttributeError(f"module 'rtb' has no attribute {name!r}")
