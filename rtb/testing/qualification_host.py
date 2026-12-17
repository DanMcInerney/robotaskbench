"""Sample a dedicated qualification host until its coordinator closes stdin."""

import json
import socket
import select
import subprocess
import sys
import time

from ..keeper.measuring import Probe
from ..keeper.wire import SLOT, TRIAL
from ..render.health import gpu_state


def resources():
    """Read-only. Never remove something owned by another trial or checkout."""
    ids = []
    for command in (["ps", "-a"], ["network", "ls"], ["volume", "ls"]):
        for label in (TRIAL, SLOT):
            ids.extend(subprocess.check_output(
                ["docker", *command, "-q", "--filter", f"label={label}"], text=True, timeout=10).splitlines())
    return ids


def observe():
    probe = Probe()
    print(json.dumps({"before": resources(), "name": socket.gethostname()}), flush=True)
    busy, total = probe.cpu_times()
    while not select.select([sys.stdin], [], [], 1)[0]:
        a, b = probe.cpu_times()
        memory, free = probe.memory_gb()
        print(json.dumps(dict(at=time.time(), cpu_pct=round(100 * (a - busy) / (b - total), 2),
                              memory_gb=round(memory - free, 2), gpu=gpu_state())), flush=True)
        busy, total = a, b
    print(json.dumps({"after": resources()}), flush=True)


if __name__ == "__main__":
    observe()
