"""A call in a process of its own on this machine: how `rtb dev baseline` runs a lockstep robot's reference
(rtb/testing/recording.py), as the world lane makes a call in a container of its own (rtb/hosts/realtime/lane.py). What
it came to is written and read as a container's is (the lane's `calling` and `take_called`), so a void run crosses
back with its voids, and a process that crashes fails its own run alone.

It is RTB's `Child` (rtb/hosts/child.py): a terminal's Ctrl-C doesn't reach it, and an operator's stop of the thread's
run (rtb/core/stopping.py) kills it and is raised. On Linux it ends with RTB's process, however that ends, and the
firmware it started ends with it (rtb/hosts/firmware.py)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from ..core import stopping
from ..core.world import REPO
from ..hosts import machine
from ..hosts.child import Child
from ..hosts.realtime.lane import TAIL_CHARS, Called, calling, take_called


def call(function: Callable, args: list) -> Called:
    """`function` (a module's own) called once with `args` (JSON) in a process of its own: what it came to. One that
    came to nothing (it raised, or was killed) raises, with the end of what its process said."""
    stop = stopping.current()
    with tempfile.TemporaryDirectory(prefix="rtb-call-") as scratch:
        out, log = Path(scratch), Path(scratch, "said.log")
        command = calling(function, args, out)
        stop.check()
        with open(log, "wb") as said:
            child = Child([sys.executable, *command], cwd=REPO, stdin=subprocess.DEVNULL, stdout=said,
                          stderr=subprocess.STDOUT, env={**os.environ, **machine.environment()})
        try:
            with stop.ending(child.end):
                code = child.wait()
        finally:
            child.end()
        stop.check()  # it was killed: what it left says nothing of its run
        if (called := take_called(out)) is None:
            raise RuntimeError(f"{command[3]}{tuple(args)} failed in its process (exit {code}):\n"
                               f"{log.read_text(encoding='utf-8', errors='replace')[-TAIL_CHARS:]}")
        return called
