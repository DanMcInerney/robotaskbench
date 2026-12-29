"""The device layer in a robot's container (rtb/hosts/realtime/rtdev.c), by a program that counts its calls of a bus in a
stand-in robot of its own (tests/fixtures/realtime_counter.py)."""

from __future__ import annotations

import importlib.util
import json
import sys

import pytest

from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.trial import trial as seal

EIO = 5


def _counter():
    spec = importlib.util.spec_from_file_location("realtime_counter", REPO / "tests" / "fixtures" / "realtime_counter.py")
    module = sys.modules["realtime_counter"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


counter = _counter()


@pytest.fixture
def registered():
    from rtb import robots

    dark = robots.DARK
    counter.register()
    yield
    robots.DARK = dark
    for name in (f"rtb.robots.{counter.NAME}.kit", f"rtb.robots.{counter.NAME}.wire"):
        sys.modules.pop(name, None)


def echo_episode(seed: int) -> dict:
    """In the world lane's container: the program's exit and what it printed, once its robot has booted."""
    from rtb.core.episode import Episode
    from rtb.hosts.realtime import client
    from rtb.mujoco.plant import MujocoPlant
    from rtb.testing.baselines import case_for

    counter.register()
    client.SILENT_NS = 6_000_000_000  # the stall is not to be taken for a devices process that stopped answering
    episode = Episode(MujocoPlant(), case_for(REPO / "cases" / "h1-go.yaml", counter.NAME), seed)
    try:
        host = episode.plant.adapter.host
        return {"exits": host.exits, "log": host.log("echo").decode("utf-8", "replace")}
    finally:
        episode.plant.close()


@pytest.mark.manual
@pytest.mark.stack  # the stand-in is no robot of the suite's
def test_every_answer_to_a_bus_call_is_its_own_after_the_world_stalled_past_the_calls_wait(registered) -> None:
    """The world stalls for 2.1 s in the boot, past the 2 s that a call waits. The call that waited fails, and its answer,
    which comes later, must not be taken for the next call's."""
    from rtb.trial import lane

    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world")
    seal.build("lekiwi")
    run = lane.call(counter.NAME, echo_episode, [0])
    assert run["exits"] == {"echo": 0}, run
    verdict = json.loads(run["log"].strip().splitlines()[-1])
    assert verdict["errors"] and all(errno == EIO for _, errno in verdict["errors"]), verdict
    assert verdict["wrong"] == [] and verdict["sent"] >= counter.ECHOES + len(verdict["errors"]), verdict
