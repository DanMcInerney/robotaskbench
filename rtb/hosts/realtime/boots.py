"""A real-time robot's boot, tried again (kit.py's `BootFailed`): the one rule the seal (rtb/trial/trial.py's
`_enter_realtime`) and the world lane (lane.py's `_in_stacks`) both follow. A boot that fails, before
any solver has seen the robot and before anything was judged on it, is tried once more with new containers, BOOT_TRIES
in all: a boot under another project's load can run out of time, and nothing about the robot is known yet. What the
failed boot wrote in the run's folder is kept there, in `boot-<n>` (rtb/record/poses.py's `keep_failed_boot`), out of
the next boot's way: what it told of its ending too (rtb/core/ending.py), which each boot starts without."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from ...core.ending import clear
from . import BootFailed

BOOT_TRIES = 2  # a real-time robot's boots, each with new containers, before the run isn't started

T = TypeVar("T")


def boot_tries(folder: Path, boot: Callable[[int], T], tear_down: Callable[[BootFailed], None]) -> T:
    """`boot(n)`'s result for the first boot `n` that doesn't raise `BootFailed`. After a failed one but the last,
    `tear_down(failed)` removes its containers and its files go to `boot-<n>` in `folder`; the last one's `BootFailed`
    is raised."""
    from ...record.poses import boot_files, keep_failed_boot

    clear(folder)  # another run's, before `before` is read: what is there then is kept through every boot
    before = boot_files(folder)
    for n in range(1, BOOT_TRIES):
        try:
            return boot(n)
        except BootFailed as failed:
            tear_down(failed)
            before.add(keep_failed_boot(folder, before))
            clear(folder)  # moved already, but what a host wouldn't let go of mustn't be the next boot's
    return boot(BOOT_TRIES)
