"""`rtb dev test`: the free suite that proves the benchmark itself is correct, at three automatic levels and one by hand, so
that development is fast and the whole suite runs only before a release:

- `rtb dev test`, the quick level, for every change: every test that boots no stack. The contracts, every in-process
  episode (the Crazyflie's references, the cheaters, scoring, inaction), the bridge on the real clock, the live path,
  the replays, the episode cache, the camera lane and the seal's logic on fakes.
- `rtb dev test --merge`, before a merge: the quick level, then the stack tests the change can reach, judged by its files
  against main (rtb/testing/reach.py): none for notes, a robot's own for its files, all of them for shared code. A
  robot or a file it reaches may have no automatic stack test (the TurtleBot3's are all manual): its part then passes
  with a note that says so. Any other part that holds no test fails, but where `-k` left it none.
- `rtb dev test --full`, before a release or a paid run: every test but the manual ones, every episode simulated. It
  alone writes runs/test/full.json, its own record, which no quicker level writes.
- `rtb dev test --manual`, by hand: the `manual` tests alone (tests/conftest.py's marker), slow real-time stack tests that
  no other level and no `--merge` reach runs;
  Its one part, `manual`, runs in the
  stack lanes, each stack asking the machine's keeper for room, every episode simulated, and writes runs/test/manual.json, never last.json or
  full.json. Plain pytest, or a test named by its node id, runs a manual test too.

Sweeps over every seed or every pair are not tests: they are benchmark maintenance (`rtb dev baseline` runs every seed of a
pair when it records it, `rtb dev chance`, RTB_SWEEP=1), never part of this suite.

Each level runs pytest in the project venv (pytest-xdist, `--dist loadgroup`) once for each of its parts, one after the
other: `quick`, the tests that boot no stack, then `stacks`, the stack tests, with nothing else beside them (`--manual`
runs `manual` alone). Run
together, the quick tests' CPU kept Windows past the busy line stacks then waited under, so stacks waited, and some went void and ran
again (10 November: the TurtleBot3's sealed test took 70 s alone and 404 s in the suite). In each part the tests start
longest first by the previous run's durations, or the committed record's for a test this checkout has not timed
(rtb/testing/durations.py), and the lanes (tests/conftest.py) keep what shares a machine limit in
step with it: the real-time stacks (the keeper's to hold), the seal's, the bridge's real-time tests and the camera's renderers.
The first failure stops the run (the workers finish the test in hand, and no later part starts); `--keep-going` runs
everything and shows every failure. Paid `live` tests are excluded.

It prints one line per part (its wall clock), then the contracts' and each engine marker's test time, each skipped test
under its marker's line with its reason (`by_kind` says which skips fail a part, and which are a test's own), and writes
runs/test/last.json (`--manual`: runs/test/manual.json): level, commit, dirty, fingerprint (rtb/core/provenance.py's, taken when the run starts), passed, keyword,
reach (`--merge`'s), cache, episodes, parts, started_at, finished_at, wall_s and machine (the machine it ran on:
rtb/hosts/machine's block, which every record carries). A `--full` run writes the same record
to runs/test/full.json too, so no quicker run can take the full level's record away; a run narrowed with `-k` is never
`passed`. It also keeps runs/test/pytest_report.json (the run's rows) and runs/test/durations.json (every test's last
time, merged across runs: rtb/testing/durations.py).

**The episode cache** (rtb/core/episode_cache.py): at the quick and merge levels a MuJoCo episode whose inputs have
not changed since it was last simulated returns its stored result, so a run after a small change simulates only what
the change can affect. `--full` (cache "refresh") simulates every episode and stores the results afresh; each episode
is still simulated only once in the run, a second test that needs it reusing this run's result. `episodes` counts what
came from the cache, what was reused within the run and what was simulated.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from enum import StrEnum
from pathlib import Path

from ..core.world import REPO
from ..hosts import docker_cli
from ..hosts import machine
from . import durations, reach
from .baselines import git_commit
from .durations import SELECT

OUT = REPO / "runs" / "test"
EPISODE_CACHE = REPO / "runs" / "cache" / "episodes"
PYCACHE = REPO / "runs" / "cache" / "pycache"  # the workers' bytecode (`_pytest`)
VENV_PYTHON = machine.host().venv_python(REPO / ".venv")
TAIL_LINES = 40
# A test past this has every thread's stack written to its part's log (pytest's faulthandler); the longest on record
# took 159 s (tests/durations.json, 2 December 2026)
HUNG_S = 900.0
STACK_PARTS = ("stacks", "manual")  # the parts that boot stacks, in the stack lanes


class Level(StrEnum):
    """`rtb dev test`'s levels (the module's text), each with its pytest runs (`parts_for`), its episode cache and the
    records it writes."""

    QUICK = "quick"
    MERGE = "merge"
    FULL = "full"
    MANUAL = "manual"

    @property
    def cache(self) -> str:
        """The episode cache's mode (rtb/core/episode_cache.py): `--full` and `--manual` simulate every episode."""
        return "refresh" if self in (Level.FULL, Level.MANUAL) else "use"

    @property
    def records(self) -> list[Path]:
        """Where its run's record goes: `--manual`'s alone, and `--full`'s where no quicker level writes too."""
        match self:
            case Level.MANUAL:
                return [OUT / "manual.json"]
            case Level.FULL:
                return [OUT / "last.json", OUT / "full.json"]
        return [OUT / "last.json"]

    @property
    def flag(self) -> str:
        """`rtb dev test`'s flag for it, as its summary names it."""
        return "" if self is Level.QUICK else f" --{self}"


def _fingerprint() -> str | None:
    try:
        from ..core.provenance import tree_fingerprint
    except ImportError:
        return None
    return tree_fingerprint()


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ------------------------------------------------------------------------------------------------- pytest


# At most this many workers by default on Windows: about one for each of the quick part's lanes and the rest.
# A worker holds its memory to the run's end, and the keeper wants memory free for each stack (rtb/keeper/room.py).
# On 8 November, on 24 logical CPUs, 22 workers left Windows 14-18 GB of
# commit free through the run, so the stacks mostly ran one at a time and the suite took 704 and 711 s; 14 left 24-29 GB
# and it took 514 s, every test passing in both. On Linux there is no Docker VM growing into Windows' commit, and the
# logical CPUs minus two (and the memory) alone decide: on 22 November 2026, on 20 logical CPUs, the quick part of a
# `--full` took 178.2 s wall on 14 workers and 121.6 s on 18 (1808 and 1791 s of test time).
WINDOWS_WORKERS_MAX = 14
ON_WINDOWS = machine.host().windows
WORKERS_MIN = 2
# A stack part's workers, at most. The manual level has four unsealed lanes, one seal,
# three sealhost and one Burger. Large automatic runs use the Burger slot for sealhost.
STACK_LANES = 9
# Fewer when memory is short. A stack that finds no room holds the ones that asked after it (the keeper's order), and idle
# workers give back only the heap they've freed (tests/conftest.py, on Linux), so a run that starts with too many may
# never start its next stack. By day on 8 November, with other programs open, 14 workers left 13.1 GB of commit free and no stack ran for 25 minutes; 6 left 24.4 GB and
# the suite passed. So a part with stacks counts its workers to leave room for the largest stack, with every worker up
# and Docker's VM grown; the quick part, which boots none, only to fit its workers.
WORKER_GB = 1.3  # a test worker's share of Windows' commit: 14 took 18.3 GB on 8 November
# The most one of the suite's stacks asked to find free when the figures above were measured: its world and robot
# (1.6 GB), a camera's renderer in its world (3.6), a sealed agent's container at the default cap (8), and 8 over. Kept
# as measured: since 1 December 2026 a camera's scene is its tree's renderer's (2.0 GB, rtb/keeper/kinds.py), which
# has not been checked on Windows, where this counts
LARGEST_STACK_GB = 21.2
VM_PEAK_GB = 16.4  # Docker's VM's commit once the suite's stacks have run there (8 November); it gives it back over hours


def vm_growth_gb(vm_gb: float | None) -> float:
    """What Docker's VM, holding `vm_gb` of Windows' commit now (None: unread), will still take as the stacks run."""
    return VM_PEAK_GB if vm_gb is None else max(0.0, VM_PEAK_GB - vm_gb)


def most_workers(cpus: int, windows: bool = ON_WINDOWS) -> int:
    """The logical CPUs minus two, leaving room for the user's own work and a camera; on Windows at most
    WINDOWS_WORKERS_MAX."""
    return min(WINDOWS_WORKERS_MAX, cpus - 2) if windows else cpus - 2


def workers_for(free: float, vm_grows_gb: float, cpus: int, stacks: bool = True, windows: bool = ON_WINDOWS) -> int:
    """The workers for a machine with `free` GB free now, whose Docker VM will take `vm_grows_gb` more: `most_workers`,
    and no more than fit in memory,
    leaving the keeper room for the largest stack where the run has `stacks`. At least WORKERS_MIN, so a run on a full
    machine still goes when room appears."""
    room = vm_grows_gb + LARGEST_STACK_GB if stacks else 0.0
    by_memory = int((free - room) // WORKER_GB)
    return max(WORKERS_MIN, min(most_workers(cpus, windows), by_memory))


def usable_cpus() -> int:
    """The CPUs this process may use, as the machine's adapter counts them (rtb/hosts/machine's `Usable.count`: its
    scheduler's mask, its cgroup's CPUs and its cgroup's quota), at least 1. Until 30 November 2026 the suite, a
    recording of baselines and a chance sweep counted the machine's (`os.cpu_count()`): under `taskset`, a job
    scheduler's allotment or a container given 4 CPUs of 64, they started workers for 64."""
    from ..hosts import machine

    try:
        return max(1, int(machine.host().usable().count))
    except OSError:  # what the adapter reads can't be read here: the machine's own
        return os.cpu_count() or 4


def qualification_loads() -> list[int]:
    """Concurrent worlds to prove on one worker, doubling up to the requested load."""
    target = int(os.environ.get("RTB_QUALIFY_WORLDS", "2"))
    if target < 2:
        raise ValueError("RTB_QUALIFY_WORLDS must be at least 2 to check overlap")
    counts = [2]
    while counts[-1] < target:
        counts.append(min(2 * counts[-1], target))
    return counts


def default_workers(stacks: bool = True, most: int | None = None) -> int:
    """`workers_for` this machine now, for a run with `stacks` or without, at most `most` (the stacks part's lanes), and
    it says when memory held them down; RTB_TEST_WORKERS overrides it. With no reading of the free memory (a platform
    the machine's adapter doesn't read), the CPUs alone decide."""
    if "RTB_TEST_WORKERS" in os.environ:
        n = int(os.environ["RTB_TEST_WORKERS"])
        return n if most is None else min(n, most)
    cpus = usable_cpus()
    usual = max(WORKERS_MIN, most_workers(cpus) if most is None else min(most, cpus - 2))
    try:
        free = machine.host().free_gb()
    except OSError:
        return usual
    grows = 0.0  # on Linux the containers are the machine's own, and give their memory back as they end
    if ON_WINDOWS and stacks:
        grows = vm_growth_gb(machine.host().vm_commit_gb())
    chosen = workers_for(free, grows, cpus, stacks)
    chosen = chosen if most is None else min(chosen, most)
    if chosen < usual:
        room = "to leave room for the largest stack" if stacks else "to fit in memory"
        print(f"rtb dev test: {chosen} workers, not {usual}, {room} ({free:.1f} GB free"
              f"{f', {grows:.1f} GB of it for Docker’s VM to grow into' if grows else ''})", flush=True)
    return chosen


def _phase(name: str, select: str, workers: int, keyword: str | None, env: dict, keep_going: bool) -> tuple[dict, list]:
    """One pytest run, RTB_TEST_SELECT `select` (rtb/testing/reach.py's `keeps`), the workers in parallel: its part for
    the summary and its report rows."""
    # Eight concurrent trials on a 20-core Linux host voided both walking
    # references. Six trials let them finish on their first attempt. This
    # caps only automatic stack tests, never qualification or a user's run.
    if name == "stacks" and machine.host().linux and workers > 6 and usable_cpus() <= 20:
        from ..keeper.client import MOST

        env = {MOST: "6", **env}
    report = OUT / f"report_{name}.json"
    report.unlink(missing_ok=True)
    python = VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)
    # the collected order, longest first, kept: xdist would start the group with the most tests first. The log's own
    # summary names the skips and why, before the failures and errors, which a failed part's tail must end with. A
    # mark the suite does not know fails the part (it was a warning, and a test marked `manul` ran in quick), and a
    # test that runs past HUNG_S leaves every thread's stack in the log (a hang said nothing). Both are on the command
    # line, not in pyproject.toml, which the world's base is named by.
    cmd = [str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", SELECT, "-n", str(workers),
           "--dist", "loadgroup", "--no-loadscope-reorder", "-r", "sfE", "--strict-markers",
           "-o", f"faulthandler_timeout={HUNG_S:g}"]
    if not keep_going:
        cmd.append("-x")  # fast failing: the workers stop at the first failure
    if keyword:
        cmd += ["-k", keyword]
    log = OUT / f"pytest_{name}.log"
    print(f"rtb dev test: {name}, {workers} workers; its progress, as it goes, is in {log.relative_to(REPO)}", flush=True)
    t0 = time.perf_counter()
    with open(log, "wb") as written:
        proc = subprocess.run(cmd, cwd=REPO, env={**env, "RTB_TEST_REPORT": str(report), "RTB_TEST_SELECT": select},
                              stdout=written, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    rows = json.loads(report.read_text(encoding="utf-8"))["rows"] if report.exists() else []
    counts = _counts(rows)
    # pytest exits 5 when no test is left in this part: no failure where -k narrowed it, or where it is `--merge`'s and
    # a reach short of every stack test leaves it none (the run as a whole still needs a passing test)
    part_is = reach.select(select)
    nothing_reached = proc.returncode == 5 and isinstance(part_is, reach.Reached) and not part_is.reached["all"]
    # a stack test skips where Docker doesn't answer (its fixture's own word), so a stack part could pass with none of
    # its tests run: `--merge` did so with Docker stopped, until 2 December 2026. One all of whose tests skipped with
    # Docker not answering now fails, and says why; one whose tests ran is judged by them, whatever Docker does after.
    no_docker = (name in STACK_PARTS and bool(rows) and all(r["outcome"] == "skipped" for r in rows)
                 and not docker_cli.docker_ready())
    ok = (proc.returncode == 0 or nothing_reached or (proc.returncode == 5 and keyword is not None)) \
        and not (counts["failed"] or counts["error"] or no_docker)
    part = {"name": name, "passed": ok, "counts": counts, "seconds": round(wall, 1), "clock": "wall",
            "workers": workers, "returncode": proc.returncode, "log": str(log.relative_to(REPO))}
    # A passing assertion can still have needed a new world after a timing
    # fault. Preserve the attempts separately from the final test outcome.
    if voids := [{"nodeid": row["nodeid"], "voids": row["world_voids"]} for row in rows if row.get("world_voids")]:
        part["world_voids"] = voids
        part["note"] = f"{sum(len(v['voids']) for v in voids)} void world runs, details in {report.name}"
    if nothing_reached and keyword is None:
        part["note"] = "no automatic stack test is in what the change reaches: none ran"
    if no_docker:
        part["note"] = "Docker is not running: the stack tests need it, and none of them ran"
    if not ok:
        part["tail"] = log.read_text(encoding="utf-8", errors="replace").splitlines()[-TAIL_LINES:]
    return part, rows


def _pytest(selects: list[tuple[str, str]], workers: str, keyword: str | None, cache: str,
            keep_going: bool) -> list[dict]:
    """The level's parts, each one pytest run (`selects`: its name and RTB_TEST_SELECT), one after the other: each
    part (wall clock), then the contracts' and each engine marker's (test time) over all of them (`by_kind`)."""
    fixed = None if workers in (None, "", "default") else int(workers)
    stats = OUT / "cache_stats"
    for f in stats.glob("*.json") if stats.exists() else []:
        f.unlink()
    store = OUT / "episodes_this_run"
    shutil.rmtree(store, ignore_errors=True)  # nothing from an earlier run may be reused
    this_run = store / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    # the workers' records name this machine as this process measured it, once (rtb/hosts/machine's `RTB_MACHINE`):
    # no worker asks Docker for it again
    env = {**os.environ, "RTB_EPISODE_CACHE": str(EPISODE_CACHE), "RTB_EPISODE_CACHE_MODE": cache,
           "RTB_EPISODE_CACHE_STATS": str(stats), "RTB_EPISODE_RUN": str(this_run), **machine.environment()}
    # Every worker imports the whole suite to collect it, and compiles each module (and each test file's rewritten
    # asserts) unless the bytecode is kept. A shell that sets PYTHONDONTWRITEBYTECODE, as Claude Code's do, kept none,
    # so on every run 18 workers collecting at once took 15.2 s where with it kept they take 8.0 s (28 November 2026).
    # It is kept under runs/, which git and Docker ignore, so the tree itself gets no __pycache__ from it.
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.setdefault("PYTHONPYCACHEPREFIX", str(PYCACHE))
    # Parallelism here is across workers. Don't let each worker start a whole
    # machine's worth of threads for small sensor and pose matrices.
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(key, "1")
    parts, rows = [], []
    try:
        for name, select in selects:
            stacks = name in STACK_PARTS
            most = STACK_LANES if stacks else None
            n = default_workers(stacks, most) if fixed is None else fixed if most is None else min(fixed, most)
            part, mine = _phase(name, select, n, keyword, env, keep_going)
            parts.append(part)
            rows += mine
            if not part["passed"] and not keep_going:
                break
    finally:
        shutil.rmtree(store, ignore_errors=True)
    (OUT / "pytest_report.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    durations.merge(rows)
    if not any(r["when"] == "call" and r["outcome"] == "passed" for r in rows):
        parts[0]["passed"] = False  # nothing ran
    return parts + by_kind(rows, every_blender=cache == "refresh")


def by_kind(rows: list[dict], every_blender: bool) -> list[dict]:
    """The summary's parts by what the tests are, over every pytest run of the level (test time): the contracts', then
    each engine marker's, `fast`, `mujoco` and `blender`, where the rows hold any.

    **What a skip costs.** Every skipped test is listed under its marker's part with its reason (`skipped`), whether
    the part passes or not. Two kinds of skip fail a part, because they say the install is broken and not what the
    test is about:
    - a module skipped as it was collected (its `importorskip`), in a part whose tests an install must run (`mujoco`
      at every level, as MuJoCo is a project dependency; `blender` too where `every_blender`, as the full level is
      every test): a dependency isn't there, and none of its tests ran;
    - a test skipped for the firmware's 32-bit programs, which this machine can't run without QEMU (the row's
      `not_here`: tests/conftest.py), which `rtb setup` builds, in any part: `fast` runs the OpenCR's firmware too.
      Until 2 December 2026 only a `mujoco` or `blender` part failed for it, against conftest's
      word.
    A part whose tests an install must run fails too when none of its tests passed. Any other skip is the test's own
    word on where it can run (not Linux, no EGL, no GPU's OpenGL, no `posix_fallocate`, Docker not running), and it
    fails nothing: until 30 November 2026 every skip in such a part failed it, with no test named and no reason, so
    `rtb dev test` failed on Windows, on a Linux machine with no Mesa and, at `--full`, on one with no GPU (by the
    conditions of those tests' skips, not run there). A stack part all of whose tests skipped with Docker not running
    fails in `_phase`."""
    parts = []
    contracts = [r for r in rows if r.get("contract")]
    if contracts:
        counts = _counts(contracts)
        parts.append({"name": "contracts", "passed": not (counts["failed"] or counts["error"]), "counts": counts,
                      "seconds": round(sum(r["duration"] for r in contracts), 1), "clock": "test time"})
    for marker in ("fast", "mujoco", "blender"):
        mine = [r for r in rows if r["marker"] == marker]
        if not mine:
            continue
        counts = _counts(mine)
        must_run = marker == "mujoco" or (marker == "blender" and every_blender)
        skipped = [{"nodeid": r["nodeid"], "reason": r.get("skip") or "no reason given",
                    "fails": bool(r.get("not_here")) or (must_run and r["when"] == "collect")}
                   for r in mine if _skipped(r)]
        passed = not (counts["failed"] or counts["error"] or any(s["fails"] for s in skipped)
                      or (must_run and not counts["passed"]))
        parts.append({"name": marker, "passed": passed, "counts": counts,
                      "seconds": round(sum(r["duration"] for r in mine), 1), "clock": "test time",
                      **({"skipped": skipped} if skipped else {})})
    return parts


def _skipped(row: dict) -> bool:
    """Whether a row is a skip the summary counts: a known gap (an xfail) is counted apart."""
    return row["outcome"] == "skipped" and not row.get("xfail")


def _counts(rows: list[dict]) -> dict:
    out = {"passed": 0, "failed": 0, "skipped": 0, "xfailed": 0, "error": 0}
    for r in rows:
        if r["outcome"] == "passed" and r["when"] == "call":
            out["passed"] += 1
        elif r.get("xfail"):  # a known gap, kept as a strict xfail until it is fixed
            out["xfailed"] += 1
        elif r["outcome"] == "skipped":
            out["skipped"] += 1
        elif r["outcome"] == "failed":
            out["failed" if r["when"] == "call" else "error"] += 1
    return out


def skip_lines(part: dict) -> list[str]:
    """A part's skipped tests for the summary, one line each with its reason, those that fail the part first."""
    return [f"skipped{', which fails this part' if s['fails'] else ''}: {s['nodeid']}: {s['reason']}"
            for s in sorted(part.get("skipped", []), key=lambda s: not s["fails"])]


# ------------------------------------------------------------------------------------------------- the run


def _line(p: dict) -> str:
    c = p["counts"]
    what = ", ".join(f"{n} {k}" for k, n in c.items() if n) or "no tests"
    verdict = "pass" if p["passed"] else "FAIL"
    if p["passed"] and not c["passed"] and c["skipped"]:
        verdict = "skip"
    return f"  {p['name']:<11} {verdict:<5} {what:<40} {p['seconds']:>7.1f} s {p['clock']}"


def episode_counts() -> dict:
    """What the pytest workers' episode caches did, summed: from the cache, reused from this run, simulated and
    stored, not cachable."""
    out = {"from_cache": 0, "reused_this_run": 0, "simulated": 0, "not_cachable": 0}
    for f in (OUT / "cache_stats").glob("*.json") if (OUT / "cache_stats").exists() else []:
        s = json.loads(f.read_text(encoding="utf-8"))
        out["from_cache"] += s.get("hits", 0)
        out["reused_this_run"] += s.get("reused", 0)
        out["simulated"] += s.get("stored", 0)
        out["not_cachable"] += s.get("uncachable", 0)
    return out


def parts_for(level: Level) -> tuple[list[tuple[str, str]], dict | None]:
    """A level's pytest runs (name, RTB_TEST_SELECT: rtb/testing/reach.py's `Select`'s text), and for `merge` what its
    change reaches (rtb/testing/reach.py)."""
    quick = ("quick", reach.Quick().text)
    match level:
        case Level.QUICK:
            return [quick], None
        case Level.FULL:
            return [quick, ("stacks", reach.Stacks().text)], None
        case Level.MANUAL:
            return [("manual", reach.Manual().text)], None
    reached = reach.reach(*reach.changed())
    if reach.none(reached):
        return [quick], reached
    return [quick, ("stacks", reach.Reached(reached).text)], reached


def run(level: str = "quick", workers: str = "default", keyword: str | None = None, keep_going: bool = False) -> int:
    """Run the free suite at `level` (quick, merge, full or manual); print a summary; write its records (`Level.records`).
    Returns 0 only if every part ran and passed. `keep_going` runs every test and shows every failure instead of stopping
    at the first."""
    if level not in tuple(Level):
        raise ValueError(f"rtb dev test's level is one of {', '.join(Level)}, not {level!r}")
    level = Level(level)
    t0, started = time.perf_counter(), _stamp()
    OUT.mkdir(parents=True, exist_ok=True)
    fingerprint = _fingerprint()
    commit, dirty = git_commit()
    selects, reached = parts_for(level)
    if reached is not None:
        print(f"rtb dev test --merge: {reached['why']}", flush=True)
    cache = level.cache
    parts = _pytest(selects, workers, keyword, cache, keep_going)
    ok = all(p["passed"] for p in parts)
    wall = round(time.perf_counter() - t0, 1)
    episodes = episode_counts()
    record = {"level": level, "commit": commit, "dirty": dirty, "fingerprint": fingerprint,
              "passed": ok and keyword is None, "keep_going": keep_going, "keyword": keyword, "reach": reached,
              "cache": cache, "episodes": episodes, "parts": parts, "started_at": started, "finished_at": _stamp(),
              "wall_s": wall, "machine": machine.block()}
    written = level.records
    for path in written:
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"rtb dev test{level.flag} at {commit[:10]}{' (uncommitted changes)' if dirty else ''}")
    for p in parts:
        print(_line(p))
        for line in ([p["note"]] if "note" in p else []) + skip_lines(p) + p.get("tail", []):
            out = f"      {line}"  # a test's own output may hold what the console's code page cannot print
            print(out.encode(sys.stdout.encoding or "utf-8", "replace").decode(sys.stdout.encoding or "utf-8"))
    if reached is not None:
        print(f"  reach       {reached['why']}")
    print(f"  episodes    {episodes['simulated']} simulated, {episodes['from_cache']} from the cache, "
          f"{episodes['reused_this_run']} reused within this run"
          f"{f' (--{level}: none from an earlier run)' if cache == 'refresh' else ''}, {episodes['not_cachable']} not cachable")
    verdict = "PASSED" if ok else "FAILED"
    note = f" (narrowed with -k {keyword!r}: not a passing record)" if ok and keyword else ""
    print(f"{verdict} in {wall:.1f} s{note}; record in {' and '.join(str(p.relative_to(REPO)) for p in written)}")
    return 0 if ok else 1
