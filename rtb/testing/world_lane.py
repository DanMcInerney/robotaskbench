"""The suite's items that run in the world lane (rtb/hosts/realtime/lane.py): a test item about a robot that runs only
in the world image runs there, in a fresh container, and its outcome is the item's here.

It is an item parametrised by such a robot (`robot`, `kit`, or `match` for a match of two of it; tests/conftest.py's
`pytest_pyfunc_call`): pytest runs that item alone there, with the host's tests/ over the image's, and its outcome is
the item's here (its failure's text, its skip's reason). The episode cache's settings carry over, its folders mounted,
so a world episode is cached as a host one is; the counts the container's process writes are copied into the host's.
Without Docker the item fails: a test of a shipped robot that cannot run is a broken install, not a skip. In the image
every kit can run, so nothing is sent on from there. One item, one episode of such a kit (the pins); a second one fails
by name. An item that failed there by a run its host voided (`rtb.core.runner.RunVoid`) runs again in a fresh
container, VOID_TRIES in all, and fails here naming each void only when every one voids. A test's own calls in a
stack (the lane's `call` and `counted`) are the lane's, as `rtb dev play`'s are.

Every test item about the Burger runs in the lane, not only those that
run an episode, so which items need the world is decided by their parameters alone; the alternative, a mark on each test
that runs an episode, leaves a test that forgets it failing on the host. Since the suite's 10 minutes (7 November), an
item that needs no running robot says so (`pytest.mark.host`) and stays on the host: every stack boots in turn through
the keeper's turns for boots, about 20 s each, and the kits' contracts alone took 16 boots. A test that forgets the mark
only costs a boot, never fails.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterable
from pathlib import Path

from ..hosts import machine
from ..hosts.realtime import lane
from . import durations

EPISODE_DIRS = {"RTB_EPISODE_CACHE": "/rtb-episodes", "RTB_EPISODE_RUN": "/rtb-episode-run"}  # mounted as they are
STATS = "/rtb-stats"  # the container's process writes its cache counts here; they are copied to the host's folder
HELD = {"held_lekiwi", "held_if_lekiwi"}  # tests/conftest.py's fixtures: LeKiwi's body held still in this process


def item_robots(item) -> set[str]:
    """The robots a test item is parametrised by (`robot`, `kit`, `match`)."""
    params = item.callspec.params if hasattr(item, "callspec") else {}
    return {str(params[k]) for k in ("robot", "kit", "match") if k in params}


def item_match(item) -> bool:
    """Whether a test item is about a match of two of its kit (parametrised by `match`): its stack holds both."""
    return "match" in (item.callspec.params if hasattr(item, "callspec") else {})


def needed(item) -> bool:
    """Whether a test item must run in the world lane here: one parametrised by a robot that can't run here, unless it
    is marked `host` (it needs no running robot: it builds the kit's model, reads its sheet or its options; a stack's
    boot for it would cost the suite's one boot slot about 20 s, tests/conftest.py). LeKiwi is not asked of an item that
    holds its body still here (HELD)."""
    if item.get_closest_marker("host") is not None:
        return False
    if item.get_closest_marker("linux") is not None and machine.host().linux:
        return False  # it needs Linux, not the robot: here (on a Linux host, or in the plain container run_item gives it)
    robots = item_robots(item)
    if HELD & set(getattr(item, "fixturenames", ())):
        robots.discard("lekiwi")
    return any(lane.unavailable(r) for r in robots)


def run_item(item) -> None:
    """Run a test item in the world lane; return if it passed there, else fail, skip or xfail it here as it did there
    (pytest's own outcome exceptions). An item that failed there by a run its host voided (`RunVoid`, its report row's
    `void`) runs again in a fresh container, VOID_TRIES in all, and fails here naming each void when every one voids:
    a void run is never judged as if it counted."""
    import pytest

    from ..core.runner import VOID_TRIES, RunVoid, until_counted

    robots = item_robots(item)
    try:
        image = lane.image(robots)
    except lane.WorldUnavailable as e:
        pytest.fail(str(e), pytrace=False)
    where = f"in the world container ({image})"
    # An item marked `linux` needs Linux, not a running robot (a camera's ring in /dev/shm): a plain world container,
    # with no robot's stack beside it, so no room is asked of the keeper and no boot's turn (tests/conftest.py). The container is given its
    # robot's world's rtprio limit (`_limits`), so a test of a process at SCHED_FIFO, as the Burger's devices process
    # runs, can take it there (tests/test_realtime_tables.py)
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
    """The `docker run` arguments of `robots`' worlds on the real-time host that a plain container takes too: one rtprio
    limit (container.py's `realtime_args`), the highest robot's, which lets every one take its own priority; none where
    every robot runs in the fair class or is not on that host."""
    from ..trial.stack import realtime_args
    from ..kits import wire

    declared = [d for d in map(wire.realtime, sorted(robots)) if d is not None]
    return realtime_args(max(declared, key=lambda d: d.devices_priority)) if declared else []


def _item_once(image: str, item, robots, match: bool = False,
               docker_args: Iterable[str] = ()) -> tuple[subprocess.CompletedProcess, list[dict]]:
    """One run of the item in a fresh container: its output, and the item's rows of the report there. The item's id
    goes in without the "@group" xdist's loadgroup gives a grouped item (a lane: tests/conftest.py), which the
    container's own pytest, collecting without xdist, would not find."""
    nodeid = durations.bare(item.nodeid)
    # no plugin from entry points: one item needs none of the project's (xdist), and ROS's on the image's
    # PYTHONPATH (launch_testing's, ament's linters') import what the project's venv lacks (launch's lark)
    env = {"RTB_TEST_REPORT": "/out/report.json", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    if os.environ.get("RTB_SWEEP"):  # the container's pytest collects the item again, and a sweep's exist only under it
        env["RTB_SWEEP"] = os.environ["RTB_SWEEP"]
    with tempfile.TemporaryDirectory(prefix="rtb-world-lane-") as tmp:
        scratch = Path(tmp)
        mounts, cache_env = _mounts(scratch)
        try:
            proc = lane.run(image, ["-m", "pytest", nodeid, "-p", "no:cacheprovider", "-q", "--tb=short", "-rsx",
                                    "--no-header"], scratch,
                            env={**env, **cache_env}, robots=robots, match=match, docker_args=[*docker_args, *mounts])
        finally:
            _keep_stats(scratch)
        report = scratch / "report.json"
        rows = json.loads(report.read_text(encoding="utf-8"))["rows"] if report.exists() else []
    return proc, [r for r in rows if durations.bare(r["nodeid"]) == nodeid]


def _mounts(scratch: Path) -> tuple[list[str], dict[str, str]]:
    """`docker run` arguments and environment for the episode cache's folders, as this process has them."""
    args, env = [], {}
    for var, inside in EPISODE_DIRS.items():
        if os.environ.get(var):
            Path(os.environ[var]).mkdir(parents=True, exist_ok=True)
            args += ["-v", f"{os.environ[var]}:{inside}"]
            env[var] = inside
    if os.environ.get("RTB_EPISODE_CACHE"):
        env["RTB_EPISODE_CACHE_MODE"] = os.environ.get("RTB_EPISODE_CACHE_MODE", "use")
    if os.environ.get("RTB_EPISODE_CACHE_STATS"):
        (scratch / "stats").mkdir()
        args += ["-v", f"{scratch / 'stats'}:{STATS}"]
        env["RTB_EPISODE_CACHE_STATS"] = STATS
    return args, env


def _keep_stats(scratch: Path) -> None:
    """The container's cache counts, into the host's folder under a name of their own (every container's process has
    the same pid)."""
    out = os.environ.get("RTB_EPISODE_CACHE_STATS")
    if not out or not (scratch / "stats").exists():
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    for f in (scratch / "stats").glob("*.json"):
        shutil.copyfile(f, Path(out) / f"world-{uuid.uuid4().hex[:12]}.json")
