"""Samples a qualification host each second until its coordinator closes stdin."""

import json
import socket
import select
import subprocess
import sys
import time

from ..keeper import client as keeper
from ..keeper.measuring import Probe
from ..keeper.wire import TRIAL
from ..render.health import gpu_now


def resources():
    """Every trial's Docker objects. Read only: they may be another trial's or checkout's."""
    ids = []
    for command in (["ps", "-a"], ["network", "ls"], ["volume", "ls"]):
        ids.extend(subprocess.check_output(
            ["docker", *command, "-q", "--filter", f"label={TRIAL}"], text=True, timeout=10).splitlines())
    return ids


def admission():
    """The keeper's side of this second, or None before a run has started one."""
    said = keeper.peek()
    if said is None:
        return None
    states = [trial["state"] for trial in said["trials"]]
    return dict(states={state: states.count(state) for state in sorted(set(states))}, share=said["target"],
                frame_share=max(said["frame_share"].values(), default=0.0), held_back=said["held_back"],
                cores={part: len(cpus) for part, cpus in (said["layout"] or {}).items()})


def observe():
    probe = Probe()
    print(json.dumps({"before": resources(), "name": socket.gethostname()}), flush=True)
    busy, total = probe.cpu_times()
    while not select.select([sys.stdin], [], [], 1)[0]:
        a, b = probe.cpu_times()
        memory, free = probe.memory_gb()
        print(json.dumps(dict(at=time.time(), cpu_pct=round(100 * (a - busy) / (b - total), 2),
                              memory_gb=round(memory - free, 2), gpu=gpu_now(), keeper=admission())), flush=True)
        busy, total = a, b
    print(json.dumps({"after": resources()}), flush=True)


if __name__ == "__main__":
    observe()
