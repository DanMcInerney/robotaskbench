"""Signals and an episode's teardown (rtb/hosts/teardown.py), in processes of their own, with a stand-in for `docker`: a
teardown runs to its end, and each signal that came meanwhile is then raised, once, in order."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="process groups, a shell script and SIGTERM's default")

DOCKER = """#!/bin/sh
echo "began $*" >> "$SHIM_LOG"
sleep "${SLOW:-0}"
echo "ended $*" >> "$SHIM_LOG"
"""

GROUP = r"""
import os, signal, sys, threading
from pathlib import Path
from rtb.hosts import docker_cli, teardown
assert os.getpgrp() == os.getpid()  # its own group: the signal below reaches it and its children alone
try:
    with teardown.owner():
        with teardown.shielded():
            threading.Timer(0.3, lambda: os.killpg(0, signal.SIGINT)).start()
            docker_cli.docker("stop", "-t", "10", "rtb-world-0f0f0f0f", check=False, timeout=30)
            docker_cli.docker("logs", "rtb-world-0f0f0f0f", check=False, timeout=30)
            print("every step returned", flush=True)
except KeyboardInterrupt:
    print("KeyboardInterrupt after the teardown", flush=True)
"""


def test_a_sigint_to_the_process_group_kills_no_docker_command_of_a_teardown(tmp_path):
    """A terminal's Ctrl-C, or `timeout -s INT`."""
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "docker").write_text(DOCKER)
    (shim / "docker").chmod(0o755)
    said = tmp_path / "docker.log"
    env = {**os.environ, "PATH": f"{shim}:{os.environ['PATH']}", "SHIM_LOG": str(said), "SLOW": "1"}
    run = subprocess.run([sys.executable, "-c", GROUP], cwd=REPO, env=env, capture_output=True, text=True,
                         timeout=60, start_new_session=True)
    assert run.stdout.splitlines() == ["every step returned", "KeyboardInterrupt after the teardown"], run
    stop, logs = "stop -t 10 rtb-world-0f0f0f0f", "logs rtb-world-0f0f0f0f"
    assert said.read_text().splitlines() == [f"began {stop}", f"ended {stop}", f"began {logs}", f"ended {logs}"]


# Each of an owner's kinds, and none, as signals come during a teardown
HELD = r"""
import os, signal, sys, threading
from rtb.hosts import teardown
mode = sys.argv[1]
seen = []
if mode == "owner":  # two signals under an owner: a KeyboardInterrupt for each, after the teardown
    try:
        with teardown.owner():
            with teardown.shielded():
                os.kill(os.getpid(), signal.SIGINT)
                os.kill(os.getpid(), signal.SIGTERM)
                print("held", flush=True)
    except KeyboardInterrupt as e:
        print("interrupts", 1 + isinstance(e.__context__, KeyboardInterrupt), flush=True)
elif mode == "none":  # with no owner: each to the handler before, once, in order
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda n, f: seen.append(signal.Signals(n).name))
    with teardown.shielded():
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGTERM):
            os.kill(os.getpid(), number)
        print("held", seen, flush=True)
    print("after", seen, flush=True)
elif mode == "run":  # a run's SIGTERM: at once, but for a teardown under way
    with teardown.owner(teardown.TERM_ENDS):
        with teardown.shielded():
            os.kill(os.getpid(), signal.SIGTERM)
            print("held", flush=True)
        print("not reached: SIGTERM ends it once the teardown has", flush=True)
elif mode == "act":  # a run's Ctrl-C: its own call, at once; an owner inside it that takes no SIGINT leaves it that
    with teardown.owner(teardown.TERM_ENDS, act=lambda: print("acted", flush=True)):
        with teardown.owner((signal.SIGTERM,)), teardown.shielded():
            os.kill(os.getpid(), signal.SIGINT)
            print("held", flush=True)
        os.kill(os.getpid(), signal.SIGINT)
    print("after", flush=True)
elif mode == "run-idle":
    with teardown.owner(teardown.TERM_ENDS):
        os.kill(os.getpid(), signal.SIGTERM)
        print("not reached: SIGTERM ends it at once", flush=True)
elif mode == "left":  # the main thread leaves its owner while a worker's teardown runs
    began, go = threading.Event(), threading.Event()
    def worker():
        with teardown.shielded():
            began.set()
            go.wait(10)
            print("the worker's teardown ended", flush=True)
    with teardown.owner():
        thread = threading.Thread(target=worker)
        thread.start()
        began.wait(10)
    os.kill(os.getpid(), signal.SIGTERM)
    print("held", flush=True)
    go.set()
    thread.join()
    import time; time.sleep(1)
    print("not reached: the SIGTERM that waited ends it", flush=True)
"""


@pytest.mark.parametrize("mode, out, code", [
    ("owner", ["held", "interrupts 2"], 0),
    ("none", ["held []", "after ['SIGTERM', 'SIGINT']"], 0),
    ("run", ["held"], -signal.SIGTERM),
    ("act", ["acted", "held", "acted", "after"], 0),
    ("run-idle", [], -signal.SIGTERM),
    ("left", ["held", "the worker's teardown ended"], -signal.SIGTERM),
])
def test_signals_wait_for_a_teardown_and_are_raised_again_each_once(mode, out, code):
    run = subprocess.run([sys.executable, "-c", HELD, mode], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert (run.stdout.splitlines(), run.returncode) == (out, code), run
