"""A robot on its own real-time stack, not sealed: RTB's program on it sends what an owner's does, and the test ticks
the world. Not a test file. A test that uses it is parametrized by its `robot`, so that its stack is given it
(tests/world_lane.py)."""

import math
from contextlib import contextmanager

import numpy as np

from rtb.core.episode import Episode
from rtb.core.runner import refuse_void
from rtb.kits.wire import relayed
from rtb.mujoco.plant import MujocoPlant


@contextmanager
def driven(case):
    """An episode of `case`. A run that its host voided is refused, whatever the test made of it."""
    ep = Episode(MujocoPlant(), relayed(case), 0)
    try:
        yield ep
    finally:
        try:
            refuse_void({"plant": ep.plant.report(), "robot": case.robot.name, "seed": 0})
        finally:
            ep.plant.close()


def send(ep, **command) -> None:
    assert "refused" not in str(ep.solver.command(command)), command


def went(ep, seconds: float, *, every: float | None = None, tick=lambda: None, **command) -> tuple[float, float, float]:
    """How far ahead, to the left and round (rad) the robot went in `seconds` of `command`, sent once or `every` so
    often."""
    truth = ep.truth()
    (x0, y0), yaw0, turned, end, due = truth.pos["robot"][:2], truth.robot("robot", "yaw"), 0.0, ep.t + seconds, ep.t
    last = yaw0
    while ep.t < end:
        if command and ep.t >= due:
            send(ep, **command)
            due = ep.t + every if every else math.inf
        ep.tick()
        tick()
        yaw = ep.truth().robot("robot", "yaw")
        turned, last = turned + math.remainder(yaw - last, math.tau), yaw
    dx, dy = np.asarray(ep.truth().pos["robot"][:2]) - (x0, y0)
    c, s = math.cos(yaw0), math.sin(yaw0)
    moved = float(c * dx + s * dy), float(c * dy - s * dx), turned
    print(f"{ep.t:.1f} s {command}: ahead, left, turned = {np.round(moved, 3)}", flush=True)
    return moved
