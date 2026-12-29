"""A real-time robot's boot, tried again with new containers. A boot that fails before any solver has seen the robot
says nothing of it: another program's load may have made it run out of time."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from ...core.ending import clear
from . import BootFailed

BOOT_TRIES = 2  # a real-time robot's boots, each with new containers, before the run isn't started

T = TypeVar("T")


def boot_tries(folder: Path, boot: Callable[[int], T], tear_down: Callable[[BootFailed], None]) -> T:
    """`boot(n)`'s result for the first boot that doesn't raise `BootFailed`. After a failed one but the last,
    `tear_down` removes its containers, and what it wrote goes to `boot-<n>` in `folder`, out of the next one's way."""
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
