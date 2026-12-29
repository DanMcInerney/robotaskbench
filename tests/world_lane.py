"""A test item about a robot whose own programs run only in containers runs in one: a fresh world container beside the
robot's, with the host's tests/ over the image's. pytest runs that item alone there, and its outcome is the item's here.

An item is such a robot's by its parameters (`robot`, `kit`, or `match` for a match of two), unless it is marked `host`
(it needs no running robot). One marked `linux` needs Linux and not the robot, so elsewhere it takes a plain
container."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

import pytest

from rtb.core.runner import VOID_TRIES, RunVoid, until_counted
from rtb.hosts import machine
from rtb.kits import wire
from rtb.trial import lane
from rtb.trial.stack import realtime_args

HELD = {"held_lekiwi", "held_if_lekiwi"}  # tests/conftest.py's fixtures: LeKiwi's body held still in this process


def item_robots(item) -> set[str]:
    """The robots a test item is parametrised by (`robot`, `kit`, `match`)."""
    params = item.callspec.params if hasattr(item, "callspec") else {}
    return {str(params[k]) for k in ("robot", "kit", "match") if k in params}


def item_match(item) -> bool:
    """Whether a test item is about a match of two of its kit (parametrised by `match`): its stack holds both."""
    return "match" in (item.callspec.params if hasattr(item, "callspec") else {})


def needed(item) -> bool:
    """Whether a test item must run in the world lane here: it is parametrised by a robot that can't run here, and
    needs it running."""
    if item.get_closest_marker("host") is not None:
        return False
    if item.get_closest_marker("linux") is not None and machine.host().linux:
        return False
    robots = item_robots(item)
    if HELD & set(getattr(item, "fixturenames", ())):
        robots.discard("lekiwi")
    return any(lane.unavailable(r) for r in robots)


def run_item(item) -> None:
    """Run a test item in the world lane, to end here as it ended there. One that failed there by a run its host voided
    (`RunVoid`, its report row's `void`) runs again, VOID_TRIES in all."""
    robots = item_robots(item)
    try:
        image = lane.image(robots)
    except lane.WorldUnavailable as e:
        pytest.fail(str(e), pytrace=False)
    where = f"in the world container ({image})"
    # with no robot's stack beside it, no room is asked of the keeper
    linux = item.get_closest_marker("linux") is not None
    stack_robots = set() if linux else robots
    limits = _limits(robots) if linux else []

    def once():
        proc, mine = _item_once(image, item, stack_robots, match=item_match(item), docker_args=limits)
        if void := [v for r in mine for v in r.get("void") or ()]:
            raise RunVoid(void)
        return proc, mine

    attempts: list[dict] = []
    try:
        proc, mine = until_counted(once, attempts)
    except RunVoid as e:
        pytest.fail(f"every one of its {VOID_TRIES} runs {where} was void, so none was judged: {json.dumps(e.voids)}",
                    pytrace=False)
    finally:
        if attempts:
            item.user_properties.append(("world_voids", attempts))
    output = (proc.stdout + proc.stderr).strip()
    if any(r["outcome"] == "failed" for r in mine) or not mine:
        why = "" if mine else f"pytest exited {proc.returncode} with no report of the item: "
        pytest.fail(f"{why}{where}:\n{output[-lane.TAIL_CHARS:]}", pytrace=False)
    if any(r["outcome"] == "skipped" for r in mine):
        said = [ln for ln in output.splitlines() if ln.startswith(("SKIPPED", "XFAIL"))]
        reason = f"{where}: {said[0] if said else output[-500:]}"
        if any(r.get("xfail") for r in mine):
            pytest.xfail(reason)
        pytest.skip(reason)


def _limits(robots) -> list[str]:
    """The rtprio limit that a plain container needs for a test of `robots`' devices processes at SCHED_FIFO: the
    highest robot's, if any has one."""
    declared = [d for d in map(wire.realtime, sorted(robots)) if d is not None]
    return realtime_args(max(declared, key=lambda d: d.devices_priority)) if declared else []


def _item_once(image: str, item, robots, match: bool = False,
               docker_args: Iterable[str] = ()) -> tuple[subprocess.CompletedProcess, list[dict]]:
    """One run of the item in a fresh container: its output, and the rows of its report (tests/conftest.py)."""
    # no plugin from entry points: ROS's on the image's PYTHONPATH import what the project's venv lacks
    env = {"RTB_TEST_REPORT": "/out/report.json", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    if os.environ.get("RTB_SWEEP"):  # a sweep's items exist only under it
        env["RTB_SWEEP"] = os.environ["RTB_SWEEP"]
    with tempfile.TemporaryDirectory(prefix="rtb-world-lane-") as tmp:
        scratch = Path(tmp)
        proc = lane.run(image, ["-m", "pytest", item.nodeid, "-p", "no:cacheprovider", "-q", "--tb=short", "-rsx",
                                "--no-header"], scratch, env=env, robots=robots, match=match, docker_args=docker_args)
        report = scratch / "report.json"
        rows = json.loads(report.read_text(encoding="utf-8")) if report.exists() else []
    return proc, rows
