"""`rtb dev record`: every packet between a robot's SDK and the robot, both ways, with times, into a recording
(rtb/conform/recording.py), by the robot's recorder in rtb/conform: a relay on the robot's own ports where its link is
IP (`relay`: LeKiwi), or a log at the SDK's link layer in its own process (`run`: the Crazyflie).

With a command, the recorder runs it (the robot's interface script, rtb/conform/scripts) and stops when it exits; the
command finds a relay at ROBOT_HOST, as a sealed agent finds the robot. Without one, a relay records until Ctrl-C, for
an SDK started by hand. Nothing here goes into the agent's image: it runs beside the SDK, on the computer that records.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from .protocol import protocol
from .recording import Meta, Start, Writer

DRAIN_S = 0.5  # after the command exits, how long the relay still forwards and logs what the robot sends


def revision() -> str:
    """RTB's revision, as `git describe --always --dirty` gives it; "" outside a checkout."""
    from ..core.world import REPO

    try:
        done = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=REPO, capture_output=True, text=True,
                              timeout=10, check=False)
    except OSError:
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def record(robot: str, path, start: Start, command: list[str] | None, *, robot_host: str | None = None,
           listen: str = "127.0.0.3", sdk: str | None = None, firmware: str | None = None,
           notes: str = "") -> tuple[int, int]:
    """Record the robot's link into `path`; (the command's exit code, the packets recorded). The start state is
    checked first, so a case that does not load fails before the robot is touched, not at `rtb dev conform`."""
    from ..core.case_arg import CaseArg
    from .replay import start_case

    module = protocol(robot)
    relayed = hasattr(module, "relay")
    if relayed and not robot_host:
        raise ValueError(f"recording the {robot} relays to the robot: give its address (--robot-host)")
    if not relayed and not command:
        raise ValueError(f"the {robot} is recorded in the SDK's own process: give the command to run")
    case = CaseArg.of(start.case)  # as `rtb dev conform` reads it: from the repository; a file outside it by its whole path
    start = Start(case.inside() if case.in_repository else str(case), start.seed, start.options)
    start_case(start, robot)
    meta = Meta(robot=robot, link=module.RECORDED_AT, start=start, sdk=sdk, firmware=firmware, command=command,
                recorded=datetime.now(UTC).isoformat(timespec="seconds"), notes=notes, rtb=revision(),
                relay={"robot_host": robot_host, "listen": listen} if relayed else None)
    out = Writer(path, meta)
    try:
        if not relayed:
            return module.run(command, out), out.count
        stop, ready, failed = threading.Event(), threading.Event(), []

        def run_relay() -> None:
            try:
                module.relay(robot_host, listen, out, stop, ready)
            except Exception as e:  # raised again where the recording waits for the relay
                failed.append(e)
                ready.set()

        thread = threading.Thread(target=run_relay, daemon=True)
        thread.start()
        ready.wait()
        if failed:
            raise failed[0]
        code = 0
        try:
            if command:
                code = subprocess.run(command, env={**os.environ, "ROBOT_HOST": listen}, check=False).returncode
                time.sleep(DRAIN_S)
            else:
                print(f"relaying {listen} to {robot_host}: point the SDK at {listen}; Ctrl-C ends it", flush=True)
                while thread.is_alive():
                    thread.join(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            thread.join(timeout=5)
        if failed:
            raise failed[0]
        return code, out.count
    finally:
        out.close()
