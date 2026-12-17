"""One world process on this machine (`python -m rtb.trial`, rtb/trial/world.py), for the suite's tests of a world's
serving: start it, wait until it is ready, collect its result, stop it. No trial runs its world this way: a trial's
world is in its own container (rtb/trial/trial.py).

Its clock starts at its first request. The server lingers, answering "over", until whoever started it has the result
and stops it.

How it is and how it ended is read from its trial's folder's `world/` (rtb/core/ending.py): `ready.json`, and, once
its process has ended, its ending. What it prints goes to `world/world.log`, for people, as a trial's world's does.

**It is a trial of the machine's keeper** (rtb/keeper/), like any other: a real-time kit's stack asks for its room in
the world's own process (its trial), told whose it is here; a world that runs on the host with no container
(a robot with no computer of its own) has its room asked for here, before its process starts, and held until it has
stopped. The keeper can measure nothing of such a world, so it stays counted at what its ask says it may use.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path

from ..core import stopping
from ..core.bridge import free_endpoint
from ..core.case_arg import CaseArg
from ..core.ending import READY, Stopped, clear
from ..core.world import REPO
from ..hosts.child import Child
from ..record import RESULT, world

# mujoco: a camera may first build its visual model, and wait a minute for a GPU that is busy (rtb/render/health.py)
READY_TIMEOUT_S = {"fake": 30, "mujoco": 720}
FIRST_REQUEST_TIMEOUT_S = 120.0  # the agent's harness must reach the robot within this, or the episode ends unconnected
LINGER_S = 900.0  # the server keeps answering "over" until the agent exits; the runner then stops it
# After its result a world, sealed or not, lingers, answering "over" to an agent still at work, until its host ends that
# (SIGTERM) once the agent has exited. It then closes its plant: the camera's thread (up to 10 s), which records the last
# frames. A world not gone this long after the signal is killed.
CLOSE_TIMEOUT_S = 30.0
LOOK_S = 0.05  # between looks for its ready line or its result, and at whether it still runs


class WorldServer:
    """One episode's world process. `ended` is how it ended, once `result` has found that it stopped by itself with no
    result."""

    def __init__(self, case_path: CaseArg | str | Path, robot: str, seed: int, engine: str, out_dir: Path,
                 limit_s: float | None = None):
        self.engine, self.out_dir, self.world = engine, out_dir, world(out_dir)
        self.endpoint = free_endpoint()
        self.ended: Stopped | None = None
        # the case as this machine's command line takes it: a file's path made absolute, a chain's text unchanged
        cmd = [sys.executable, "-m", "rtb.trial", str(CaseArg.of(case_path)), "--robot", robot, "--seed", str(seed),
               "--endpoint", self.endpoint, "--run-dir", str(out_dir),
               "--first-request-timeout", str(FIRST_REQUEST_TIMEOUT_S), "--linger", str(LINGER_S)]
        if limit_s is not None:
            cmd += ["--limit-s", str(limit_s)]
        from ..core.case import load_case
        from ..hosts.realtime.asks import ask_for
        from ..keeper.client import ASKING_FOR, TrialLine, asking
        from ..kits.wire import realtime

        word = asking()  # a real-time kit's stack is asked for in that process: its ask says whose it is too
        clear(out_dir)  # another world's words
        self.line = None  # a world's with no container: its trial's line (the module's text)
        if realtime(robot) is None and engine != "fake":  # a fake plant's world is a few arithmetic steps: no load
            self.line = TrialLine(f"world-{uuid.uuid4().hex[:8]}",
                                  ask_for(load_case(CaseArg.of(case_path).source), robot, sealed=False))
        self.world.mkdir(parents=True, exist_ok=True)
        self.log = self.world / "world.log"
        try:
            with open(self.log, "wb") as log:
                self.proc = Child(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, **({ASKING_FOR: word} if word else {})})
        except BaseException:
            self._release_line()
            raise

    def _release_line(self) -> None:
        line, self.line = self.line, None
        if line is not None:  # its room, let go: nothing of it is in Docker, and nothing was measured
            from ..keeper.target import What

            with suppress(RuntimeError, OSError):
                line.ended(What.OTHER)
                line.remove()
            with suppress(RuntimeError, OSError):
                line.close()

    def __enter__(self) -> WorldServer:
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    def wait_ready(self) -> None:
        """Until the world is ready. One that ends first raises why at once (`Stopped.start_error`), and one that has
        done neither in its engine's READY_TIMEOUT_S raises TimeoutError."""
        timeout_s = READY_TIMEOUT_S[self.engine]
        deadline = time.monotonic() + timeout_s
        while (stopped := self._stopped()) is None:
            if (self.world / READY).exists():
                return
            if time.monotonic() > deadline:
                raise TimeoutError(f"the world was not ready in {timeout_s:g} s")
            stopping.sleep(LOOK_S)
        raise stopped.start_error(self.log.read_text(encoding="utf-8", errors="replace"))

    def result(self, wait_s: float) -> dict | None:
        """The result once written, or None when the world ends without one (`ended`) or `wait_s` passes; then the
        world is stopped. An operator's stop ends the wait (`stopping.sleep`)."""
        path, deadline = self.world / RESULT, time.monotonic() + wait_s
        while not path.exists() and time.monotonic() < deadline:
            if (stopped := self._stopped()) is not None:
                if not path.exists():  # it may have been written between the two looks
                    self.ended = stopped
                break
            stopping.sleep(LOOK_S)
        self.stop()
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def stop(self) -> None:
        """The world gone, as a trial's goes (rtb/trial/trial.py's `_let_world_close`): one with its result written is
        told to end (SIGTERM) and let close, for CLOSE_TIMEOUT_S at the most; one without is killed: its host wants no
        result of it, and the signal would stop its episode and leave one that says so (`stopped_by`,
        rtb/core/bridge.py), up to its hold window later. However it ended, whatever it started and left running is
        killed with it (rtb/hosts/child.py)."""
        if self.proc.poll() is None and (self.world / RESULT).exists():
            self.proc.terminate()
            with suppress(subprocess.TimeoutExpired):  # killed below
                self.proc.wait(CLOSE_TIMEOUT_S)
        self.proc.end()
        self._release_line()

    def _stopped(self) -> Stopped | None:
        """How the world ended, read once its process has ended; None while it runs."""
        code = self.proc.poll()
        return None if code is None else Stopped.of(self.out_dir, code)
