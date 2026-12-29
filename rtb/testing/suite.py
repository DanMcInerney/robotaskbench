"""`rtb dev test`: the suite, in parts that never run beside each other. A test's marker puts it in one
(tests/conftest.py):
- `quick`: what needs only this machine's CPUs and GPU.
- `clock`: what keeps step with the real clock, on a third of the CPUs with nothing else running.
- `stacks` (`--full`): what boots a robot's containers.
- `manual` (`--manual`, alone): slow stack tests that no other level runs.

A test of the last two waits for a robot on the real clock far more than it computes. Each is a pytest of its own, the
longest first, on whichever machine has a place free, and the machine's keeper makes room for its trials as for a run's.
One that fails there runs again alone, and that counts.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..core.provenance import tree_fingerprint
from ..core.world import REPO
from ..exits import Refused
from ..hosts import docker_cli, machine
from .hosts import FORWARDED, HERE, SSH_OPTIONS, Host

PARTS = {"quick": "not (clock or stack or manual or live)", "clock": "clock and not (stack or manual or live)",
         "stacks": "stack and not (manual or live)", "manual": "manual and not live"}
LEVELS = {"quick": ("quick", "clock"), "full": ("quick", "clock", "stacks"), "manual": ("manual",)}
IN_CONTAINERS = ("stacks", "manual")
SECONDS = REPO / "runs" / "test" / "seconds.json"  # what each test took last, on any machine
WORKER_GB = 1.3  # what a worker holds by the end of its part
HUNG_S = 900  # a test past this has every thread's stack printed
NO_TESTS = 5  # pytest's exit code when none was left


def usable_cpus() -> int:
    """The CPUs this process may use, which a job scheduler or a container may hold under the machine's."""
    return max(1, int(machine.host().usable().count))


def default_workers() -> int:
    return max(2, min(usable_cpus() - 2, int(machine.host().free_gb() // WORKER_GB)))


def _env() -> dict[str, str]:
    env = {**os.environ, **machine.environment(), "PYTHONPYCACHEPREFIX": str(REPO / "runs" / "cache" / "pycache")}
    env.pop("PYTHONDONTWRITEBYTECODE", None)  # with it every worker would compile the suite again
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(key, "1")  # the workers are the parallelism
    return env


def _pytest(*args: str) -> list[str]:
    return [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-r", "sfE", "--strict-markers",
            "--disable-warnings", "-o", f"faulthandler_timeout={HUNG_S}", *args]


def run(level: str = "quick", workers: int | None = None, keyword: str | None = None, keep_going: bool = False,
        on: Sequence[str] | None = None) -> int:
    if level != "quick" and not docker_cli.docker_ready():
        raise Refused(f"rtb dev test --{level} boots containers, and Docker is not running")
    default = {"quick": default_workers(), "clock": max(2, usable_cpus() // 3)}
    picked = ["-k", keyword] if keyword else []
    began, failed, ran = time.perf_counter(), [], False
    for part in LEVELS[level]:
        if part in IN_CONTAINERS:
            code = _in_containers(part, [Host.parse(text) for text in on or [HERE]], workers, picked, keep_going)
        else:
            n = workers or default[part]
            print(f"rtb dev test: {part}, {n} workers", flush=True)
            code = subprocess.run(_pytest("-m", PARTS[part], "-n", str(n), "--dist", "worksteal",
                                          *([] if keep_going else ["-x"]), *picked), cwd=REPO, env=_env()).returncode
        ran = ran or code != NO_TESTS
        if code not in (0, NO_TESTS):
            failed.append(part)
            if not keep_going:
                break
    verdict = f"FAILED in {', '.join(failed)}" if failed else "PASSED" if ran else "FAILED: no test ran"
    print(f"rtb dev test --{level}: {verdict}, {time.perf_counter() - began:.0f} s")
    return 0 if ran and not failed else 1


def _in_containers(part: str, hosts: Sequence[Host], places: int | None, picked: Sequence[str], keep_going: bool) -> int:
    said = subprocess.run(_pytest("--collect-only", "-m", PARTS[part], *picked), cwd=REPO, env=_env(),
                          capture_output=True, text=True)
    tests = [line for line in said.stdout.splitlines() if line.startswith("tests/")]  # tests/conftest.py's order
    if not tests:
        print(said.stdout + said.stderr if said.returncode != NO_TESTS else f"rtb dev test: {part}, no test")
        return said.returncode or NO_TESTS
    print(f"rtb dev test: {part}, {len(tests)} tests on {', '.join(h.name for h in hosts)}", flush=True)
    took: dict[str, float] = {}
    lost: set[int] = set()  # the machines that went with tests in hand

    def deal(tests: Sequence[str], places: Sequence[int], stop: bool) -> list[str]:
        """Hands each machine as many of `tests` at once as it has `places`, and returns those that failed. With `stop`
        the first that does is the last handed out."""
        left, fallen, lock, out = tests[::-1], [], threading.Lock(), [0] * len(hosts)

        def hand(i: int) -> None:
            with lock:
                if left and not (stop and fallen):
                    print(left.pop(), file=stations[i].stdin, flush=True)
                    out[i] += 1

        def serve(i: int) -> None:
            while out[i] and (line := stations[i].stdout.readline()):
                done = json.loads(line)
                with lock:
                    out[i] -= 1
                    took[done["test"]] = done["seconds"]
                    print(f"{done['how']} {done['seconds']:4.0f} s  {hosts[i].name}  {done['test']}  {done['why']}", flush=True)
                    if done["how"] == "FAILED":
                        fallen.append(done["test"])
                hand(i)

        for turn in range(max(places)):  # dealt round, so that each has as many long ones
            for i in range(len(hosts)):
                if turn < places[i]:
                    hand(i)
        with ThreadPoolExecutor(len(hosts)) as pool:
            list(pool.map(serve, range(len(hosts))))
        lost.update(i for i in range(len(hosts)) if out[i])
        return fallen

    stations = [_at(host) for host in hosts]
    hellos = [json.loads(station.stdout.readline() or "{}") for station in stations]
    for host, hello in zip(hosts, hellos, strict=True):
        if hello.get("tree") != tree_fingerprint():
            raise Refused(f"host {host.name} doesn't hold this code: check out the same tree there, every file as it is "
                          "here")
    fallen = deal(tests, [places or hello["places"] for hello in hellos], stop=False)
    if fallen:  # a full machine makes a client late too, so the verdict is the one it gets alone
        print(f"{len(fallen)} failed beside others, so each runs again, alone on its machine", flush=True)
        fallen = deal(fallen, [int(i not in lost) for i in range(len(hosts))], stop=not keep_going)
    for station in stations:
        station.stdin.close()
        station.wait()
    SECONDS.parent.mkdir(parents=True, exist_ok=True)
    was = json.loads(SECONDS.read_text(encoding="utf-8")) if SECONDS.is_file() else {}
    SECONDS.write_text(json.dumps(was | took, indent=0), encoding="utf-8")
    print(f"{len(took)} of {len(tests)} ran, {len(fallen)} failed", *fallen, sep="\n  ", flush=True)
    return 1 if fallen or len(took) < len(tests) else 0  # some never ran where a machine was lost


def _at(host: Host) -> subprocess.Popen:
    """A machine's `_station`."""
    command = [".venv/bin/python", "-m", "rtb.testing.suite"]
    if host.here:
        command[0] = sys.executable
    else:
        given = [f"{name}={os.environ[name]}" for name in FORWARDED if os.environ.get(name)]
        line = f"cd {shlex.quote(host.checkout)} && {shlex.join(['env', *given, *command])}"
        command = ["ssh", *SSH_OPTIONS, host.name, f"bash -lc {shlex.quote(line)}"]
    return subprocess.Popen(command, cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def _station() -> None:
    """A machine that `_in_containers` hands tests, one a line: says its tree and how many it takes at once, then how each
    went. Once nobody hands it any more, those it began still end and clean up."""
    scratch, lock = Path(f"/tmp/rtb-test-{secrets.token_hex(4)}"), threading.Lock()
    scratch.mkdir()

    def say(**row) -> None:
        with lock:
            print(json.dumps(row), flush=True)

    def play(n: int, test: str) -> None:
        began, folder = time.perf_counter(), scratch / str(n)
        done = subprocess.run(_pytest(test, f"--basetemp={folder}"), cwd=REPO,
                              env={**_env(), "RTB_TEST_REPORT": os.devnull}, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True)
        how, why = "passed", ""
        if done.returncode:
            how, why = "FAILED", f"\n{done.stdout}{done.stderr}\nits files: {folder}\n"
        elif skipped := [line for line in done.stdout.splitlines() if line.startswith("SKIPPED")]:
            how, why = "skipped", skipped[0]
        if not done.returncode:
            shutil.rmtree(folder, ignore_errors=True)
        say(test=test, how=how, why=why, seconds=round(time.perf_counter() - began, 1))

    # The keeper holds back what a machine has no room for, but each test starts a Python of its own besides: with more at
    # once every robot boots later (measured on 20 CPUs: a quarter longer a test with 14 than with 10)
    say(tree=tree_fingerprint(), places=max(2, usable_cpus() // 2))
    with ThreadPoolExecutor(1000) as pool:
        for n, test in enumerate(sys.stdin):
            pool.submit(play, n, test.strip())
    with contextlib.suppress(OSError):  # one that failed left its files
        scratch.rmdir()


if __name__ == "__main__":
    _station()
