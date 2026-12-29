"""How the tests are picked, and what they share. A test says what it needs with a marker (MARKERS), and one with none
needs only this machine's CPUs and GPU. `rtb dev test` (rtb/testing/suite.py) runs them in parts by those markers; plain
pytest runs them all.

A test parametrised by a robot whose own programs run only in containers runs in one (tests/world_lane.py), so it is a
`stack` test, unless it says it needs no running robot (`host`) or holds LeKiwi's body still (`held_lekiwi`)."""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path

import pytest
import world_lane

MARKERS = {
    "stack": "boots containers of a robot's: `rtb dev test --full`",
    "clock": "keeps step with the real clock: runs with little beside it",
    "manual": "a slow stack test: `rtb dev test --manual` alone runs it",
    "live": "paid: skipped unless RTB_PAID=1",
    "host": "parametrised by a robot of the real-time host, but needs no running robot: runs in this process",
    "linux": "needs Linux and no running robot: elsewhere it runs in a plain world container",
}
REPORT = os.environ.get("RTB_TEST_REPORT")  # in a world container: where the item's outcome goes (tests/world_lane.py)
SECONDS = Path(__file__).resolve().parents[1] / "runs" / "test" / "seconds.json"  # what each test took here last
_rows: list[dict] = []


def pytest_configure(config):
    for name, doc in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {doc}")


def _seconds() -> dict[str, float]:
    try:
        return json.loads(SECONDS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@pytest.hookimpl(tryfirst=True)  # before `-m` picks by the markers
def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("linux"):
            item.add_marker("clock")
        elif world_lane.needed(item):
            item.add_marker("stack")
        if item.get_closest_marker("live") and os.environ.get("RTB_PAID") != "1":
            item.add_marker(pytest.mark.skip(reason="paid: set RTB_PAID=1 to run"))
    took = _seconds()
    # The longest first, and any that never ran before them, so that none is left running alone
    items.sort(key=lambda item: -took.get(item.nodeid, math.inf))


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if world_lane.needed(pyfuncitem):
        world_lane.run_item(pyfuncitem)
        return True
    return None


@pytest.fixture(autouse=True)
def _only_a_stack_test_asks_the_machines_keeper(request):
    """Any other is answered by a keeper of its own, so it takes no room from the trials on this machine."""
    if request.node.get_closest_marker("stack") is None:
        request.getfixturevalue("keeper_here")


@pytest.fixture(autouse=True)
def _a_tests_clients_hold_little_of_the_machine(request):
    """They use a twentieth of a CPU. Counted at a solver's whole guarantee, they would hold half the machine idle."""
    if request.node.get_closest_marker("stack") is None:
        yield
        return
    from rtb.box.share import Share

    whole = Share.counted
    Share.counted = lambda share, login_gb=0.0: replace(whole(share, login_gb), cpus=share.cpus / 4)
    yield
    Share.counted = whole


@pytest.fixture
def keeper_here(tmp_path_factory, monkeypatch):
    """A keeper in this process in the machine's keeper's place, of a machine made up for the test
    (tests/keeper_standin.py). It stands in for the tree's renderers too, so nothing asks a GPU about them."""
    from keeper_standin import KeeperHere

    from rtb.keeper import client, wire
    from rtb.render import start

    # The stand-in has its own CPU and memory budget. Only the test can
    # impose an operator's limits on this fictional machine.
    monkeypatch.delenv(client.MOST, raising=False)
    monkeypatch.delenv(client.LEAVE, raising=False)
    folder = tmp_path_factory.mktemp("keeper")
    here = KeeperHere.active = KeeperHere(folder)
    was = client.ensure, client.ident, start.ensure
    client.ensure, client.ident = (lambda: folder / wire.SOCKET), (lambda: "rtb-keeper-test")
    start.ensure = lambda device: here.render(device, was[2])
    yield here
    client.ensure, client.ident, start.ensure = was
    KeeperHere.active = None
    here.server.close()


@pytest.fixture
def held_if_lekiwi(request):
    """`held_lekiwi` for an item whose `robot` is LeKiwi, any other robot as it is: for a per-case check in which the
    robot does nothing (doing nothing in the physics, declaring done at once), which has LeKiwi's pair among those it
    names and needs no LeRobot host behind the body: the servos hold and the base stands, as a host that is sent
    nothing keeps them."""
    if getattr(request.node, "callspec", None) is not None and request.node.callspec.params.get("robot") == "lekiwi":
        request.getfixturevalue("held_lekiwi")


@pytest.fixture
def held_lekiwi(monkeypatch):
    """LeKiwi's body held still with no robot behind it, in this process: the stand-in for a test about the world, the
    referee or a camera's lines of sight, in which the robot does nothing. LeKiwi itself runs LeRobot's host on the real-time host, a stack an episode
    (tests/world_lane.py). Here no host is met: the servos hold where power-up left them, the base stands, and the
    plant draws the cameras as each is due, as for any robot. A command the robot's host would take is refused (no relay).
    An item parametrised by `robot` stays in this process too, since the fixture is set up before the item runs.

    The servos' torque is on, as LeRobot's host has it once it has connected: at power-up it is off, and the arm sinks,
    which the referee would read as the robot's first move."""
    from rtb.robots.lekiwi import kit as lekiwi
    from rtb.kits.sts3215 import TORQUE

    real = lekiwi.Kit

    class Held(real):
        on_wall_clock = False
        unavailable = staticmethod(lambda: None)

        def ring_pictures(self, crossing):
            return None  # the plant's own camera, with no copy for a robot's container

        def start(self, case, seed):
            self.sense_body()
            for s in self.servos.values():
                s.hold()
                s.mem[TORQUE] = 1

        def control(self, t):
            self.sense_body()
            self.step_body(None)

    monkeypatch.setattr(lekiwi, "Kit", Held)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A test that failed by a run its host voided says so in its report: the world lane runs it again."""
    outcome = yield
    if call.excinfo is not None:
        from rtb.core.runner import RunVoid

        if call.excinfo.errisinstance(RunVoid):
            outcome.get_result().user_properties.append(("run_void", call.excinfo.value.voids))


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":  # a set-up's skip or error counts too
        _rows.append({"nodeid": report.nodeid, "outcome": report.outcome, "xfail": hasattr(report, "wasxfail"),
                      "seconds": round(report.duration, 2), "void": dict(report.user_properties).get("run_void")})


def pytest_sessionfinish(session):
    if hasattr(session.config, "workerinput"):
        return
    if REPORT:
        Path(REPORT).write_text(json.dumps(_rows), encoding="utf-8")
    elif _rows:
        SECONDS.parent.mkdir(parents=True, exist_ok=True)
        took = _seconds() | {row["nodeid"].split("@")[0]: row["seconds"] for row in _rows}
        SECONDS.write_text(json.dumps(took, indent=0), encoding="utf-8")
