"""What each test took: the order tests start in, and the lanes they are dealt to. It decides no test's verdict, nor
which tests run.

There is one committed record, tests/durations.json (COMMITTED), and tests/conftest.py deals the lanes by it alone
(`committed`), so every worktree deals the same ones. `rtb dev test` also merges every run's per-test durations into
runs/test/durations.json (`merge`), so a quick run after a `--full` one does not forget the stack tests' times.
`previous()`, which orders the tests, reads that file, or the last pytest report when it has not been written yet, over
the committed record: this checkout's own time for a test when it has one, the committed record's when not, nothing for
a test neither has (a new one), and every caller falls back cleanly then. git ignores runs/, so before the committed
record every new worktree's first run started its tests in collection order. On 28 November 2026 a fresh worktree's
quick part took 170.9 s that way on a DGX Spark, and 136.0 s ordered by the record (with the answer cheaters on a body
held still: tests/test_cheaters.py).

To refresh the record, after a passing `rtb dev test --full` and again after a passing `rtb dev test --manual` (each writes its
own rows to runs/test/pytest_report.json, over the other's, and neither run drops the other's times from the record):

    uv run python -m rtb.testing.durations runs/test/pytest_report.json
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from ..core.world import REPO

SELECT = "not live"  # pytest's `-m` for every test but the paid ones, for the suite's parts (suite.py) and `collect`

DURATIONS = REPO / "runs" / "test" / "durations.json"
REPORT = REPO / "runs" / "test" / "pytest_report.json"
# Every test's seconds in its last measured run, committed so that a checkout which has not timed a test itself goes by
# them (`commit` refreshes the file from a passing run's report)
COMMITTED = REPO / "tests" / "durations.json"


def bare(nodeid: str) -> str:
    """A node id without the `@group` xdist adds to a grouped test's (tests/conftest.py's lanes renumber it)."""
    return re.sub(r"@[^@\[\]/]*$", "", nodeid)


def _calls(rows: list[dict]) -> dict[str, float]:
    """Use actual execution times. Timing a cache hit as a full simulation
    would put the longest firmware runs at the end of the next full suite."""
    return {bare(r["nodeid"]): float(r["duration"]) for r in rows
            if r.get("when") == "call" and r.get("outcome") == "passed" and not r.get("episode_cache_hit")}


def _own() -> dict[str, float]:
    """This checkout's own record: its merged durations, or its last report's until they are written; {} when there is
    neither (or it is damaged)."""
    for path in (DURATIONS, REPORT):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if path == DURATIONS:
                return {bare(k): float(v) for k, v in data.items()}
            return {bare(r["nodeid"]): float(r["duration"]) for r in data["rows"] if r.get("when") == "call" and not r.get("episode_cache_hit")}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return {}


def committed() -> dict[str, float]:
    """The committed record (COMMITTED), the same in every checkout of this commit, whatever it has run: the lanes are
    dealt by it (tests/conftest.py). {} when it is missing or damaged."""
    try:
        return {bare(k): float(v) for k, v in json.loads(COMMITTED.read_text(encoding="utf-8")).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


@lru_cache(maxsize=1)
def previous() -> dict[str, float]:
    """node id -> seconds the test's call took: this checkout's own last time, else the committed record's; a test
    neither has is missing."""
    return {**committed(), **_own()}


def merge(rows: list[dict]) -> None:
    """Fold a finished run's report rows into this checkout's stored durations (tests that did not run keep their old
    time). The committed record is not copied in: it stays what the checkout goes by for a test it has not run."""
    seen = _own()
    seen.update(_calls(rows))
    DURATIONS.parent.mkdir(parents=True, exist_ok=True)
    DURATIONS.write_text(json.dumps(seen, indent=0, sort_keys=True), encoding="utf-8")
    previous.cache_clear()


def commit(report: Path, collected: set[str]) -> int:
    """Fold a run's report (rows as runs/test/pytest_report.json keeps them) into the committed record: each passed
    test's seconds, to a tenth, in place of its old ones. Every other test keeps its time, as `--full` and `--manual`
    each run what the other doesn't; only one that is no longer among the `collected` drops out. Returns how many the
    report gave."""
    seen = {k: round(v, 1) for k, v in _calls(json.loads(Path(report).read_text(encoding="utf-8"))["rows"]).items()}
    record = {k: v for k, v in sorted({**committed(), **seen}.items()) if k in collected}
    COMMITTED.write_text(json.dumps(record, indent=0) + "\n", encoding="utf-8")
    previous.cache_clear()
    return len(seen)


def collect() -> set[str]:
    """Every free test there is, as pytest collects them now; a collection that fails is an error, never fewer tests."""
    env = {k: v for k, v in os.environ.items() if k not in ("RTB_TEST_SELECT", "RTB_TEST_REPORT", "RTB_SWEEP")}
    got = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                          "-p", "no:xdist", "-m", SELECT, "tests"], cwd=REPO, env=env, capture_output=True, text=True)
    if got.returncode != 0:
        raise RuntimeError(f"pytest could not collect the tests:\n{got.stdout[-2000:]}{got.stderr[-2000:]}")
    return {bare(line) for line in got.stdout.splitlines() if "::" in line}


def longest_first(items, group_of) -> list:
    """Collected pytest items, the longest first: each xdist work unit (a test, or a whole xdist_group) weighs what
    its tests took last time; an unknown test weighs most, so a new one starts at once. Stable: with no record the
    order is the collection order."""
    prev = previous()
    own = {id(it): prev.get(it.nodeid, float("inf")) for it in items}
    group_weight: dict[str, float] = {}
    for it in items:
        g = group_of(it)
        if g is not None:
            group_weight[g] = group_weight.get(g, 0.0) + own[id(it)]
    return sorted(items, key=lambda it: -(own[id(it)] if group_of(it) is None else group_weight[group_of(it)]))


if __name__ == "__main__":
    print(f"{commit(Path(sys.argv[1]), collect())} tests' seconds in {COMMITTED.relative_to(REPO)}")
