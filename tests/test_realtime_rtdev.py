"""The device layer's answers (rtb/hosts/realtime/rtdev.c), in a real robot's container beside a real world, on a counter-echo stand-in (tests/fixtures/realtime_counter.py).

- Every answer to a bus call is its own after the world was away for longer than the call waits: the robot's program sends a
  counter in each transaction and the chip echoes it, and the world stalls for 2.1 s during the boot, past the 2 s a call waits.
  The call that waited gives up and fails; the answer that comes later must not be taken for the next call's. Before the layer
  counted the answers it was owed, every answer after the stall was the one before it.

What production does with such a stall (the devices process held 2.1 s, which the chip's `time.sleep` makes): in the boot, no
row is judged, so the run goes on; after the ready line the same stall is a row whose longest between two looks at its fds
is 2,100 ms, past the robot's `lag_ms`, and the run is void as `devices_late` (rtb/hosts/realtime/gate.py); past
`client.SILENT_NS` of nothing from the process, the run is void as `devices_failed`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import pytest

from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.trial import trial as seal


def _counter():
    spec = importlib.util.spec_from_file_location("realtime_counter", REPO / "tests" / "fixtures" / "realtime_counter.py")
    module = sys.modules["realtime_counter"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


counter = _counter()
CASE = REPO / "cases" / "h1-go.yaml"  # any case the stand-in can attempt: a "go", for its `base`
EIO = 5
# The client's silence before it takes the devices process for stopped, longer than production's 3 s: the 2.1 s hold can come
# just after a row (a second more of nothing, 3.1 s), and this stand-in's boot is a harness for the device layer's answers,
# not for `devices_failed` (tests/test_realtime_container.py has that)
SILENT_NS = 6_000_000_000


@pytest.fixture
def registered():
    """The stand-in as a dark kit for one test, and gone after it, so no other test in this worker sees it."""
    import rtb.kits as kits

    dark = kits.DARK
    counter.register()
    yield
    kits.DARK = dark
    for name in (f"rtb.robots.{counter.NAME}.kit", f"rtb.robots.{counter.NAME}.wire"):
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", once=run_id)
    seal.build("pupper", once=run_id)


def echo_episode(seed: int) -> dict:
    """In the world lane's container (rtb/hosts/realtime/lane.py's `call`): the stack boots with the echo program
    running against the stalling chip, and the program's exit and its verdict come back."""
    from rtb.core.episode import Episode
    from rtb.mujoco.plant import MujocoPlant
    from rtb.testing.baselines import case_for

    from rtb.hosts.realtime import client

    counter.register()
    silent = client.SILENT_NS
    client.SILENT_NS = SILENT_NS  # the chip holds the devices process 2.1 s on purpose, in the boot (the module's text)
    try:
        ep = Episode(MujocoPlant(), case_for(CASE, counter.NAME), seed)
        try:
            host = ep.plant.adapter.host
            return {"exits": host.exits, "log": host.log("echo").decode("utf-8", "replace")}
        finally:
            ep.plant.close()
    finally:
        client.SILENT_NS = silent


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="stack", robots=())  # the stand-in kit is no robot's
def test_every_answer_to_a_bus_call_is_its_own_after_the_world_stalled_past_the_calls_wait(images, registered) -> None:
    from rtb.hosts.realtime import lane

    run = lane.as_counted(lane.call(counter.NAME, echo_episode, [0]))
    assert run["exits"] == {"echo": 0}, run
    verdict = json.loads(run["log"].strip().splitlines()[-1])
    # the stall made a call fail
    assert verdict["errors"] and all(errno == EIO for _, errno in verdict["errors"]), verdict
    assert verdict["wrong"] == [], verdict  # and no answer after it was another call's
    assert verdict["sent"] >= counter.ECHOES + len(verdict["errors"]), verdict
