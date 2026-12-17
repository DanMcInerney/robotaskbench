"""A bench of the OpenCR's firmware alone: the Board of
rtb/robots/turtlebot3/firmware.py, the program on its Burger bus (two XL430s in rtb/kits/xseries.py), with readings at
rest, no physics and no robot computer. It reports the wall µs a simulated tick and the WAITs a simulated second, for
the boot (begin(), until `--boot` seconds) and for loop() apart, each the median of the repeats, with the platform and
the load as /proc/loadavg gives it where the bench runs (`load_of` says whose: in a container, Docker Desktop's VM's,
which counts every container's work and none of the host's). Figures on a shared machine vary by about 2x with its other
work.

    python3 -m rtb.robots.turtlebot3.bench [--seconds 10] [--boot 9] [--repeats 3] --program P

From Windows, run it in the build stage's image: `turtlebot3.build.linux(["rtb.robots.turtlebot3.bench", ...])`.
A tick's µs holds everything a world tick costs here: the exchange's turns, the firmware's run, `DynamixelBus.feed`
for each WAIT and the TickLog's records; `exchange_us` is the part spent in `Firmware.tick` (the firmware and the
turns, the feeds inside the WAITs included).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from rtb.hosts import machine

from .firmware import Board, Readings


def _load() -> str | None:
    try:
        return Path("/proc/loadavg").read_text().strip()
    except OSError:
        return None


def once(program: Path | None, boot_s: float, seconds: float) -> dict:
    board = Board(program)
    r = Readings()
    try:
        phases = {}
        for name, n in (("boot", round(boot_s * 1000)), ("loop", round(seconds * 1000))):
            waits0, fw0, t0 = board.fw.waits, board.fw.wall_ns, time.perf_counter_ns()
            for _ in range(n):
                board.tick(r)
            wall = time.perf_counter_ns() - t0
            phases[name] = {"ticks": n, "wall_s": wall / 1e9, "us_per_tick": wall / n / 1000,
                            "exchange_us": (board.fw.wall_ns - fw0) / n / 1000,
                            "waits_per_s": (board.fw.waits - waits0) / (n / 1000)}
        board.stop()
        return phases
    finally:
        board.close()


def bench(program: Path | None = None, seconds: float = 10.0, boot_s: float = 9.0, repeats: int = 3) -> dict:
    runs = [once(program, boot_s, seconds) for _ in range(repeats)]
    here = machine.host()
    out = {"platform": here.describe(release=True), "cpus": os.cpu_count(), "load_before": _load(),
           "load_of": "the container's kernel (Docker Desktop's VM on Windows)" if here.in_container()
           else "this machine", "seconds": seconds, "boot_s": boot_s, "repeats": repeats}
    for phase in ("boot", "loop"):
        out[phase] = {k: round(statistics.median(r[phase][k] for r in runs), 2)
                      for k in ("us_per_tick", "exchange_us", "waits_per_s", "wall_s")}
    out["load_after"] = _load()
    out["realtime_x"] = round(1e6 / 1000 / out["loop"]["us_per_tick"], 1)  # simulated seconds a wall second
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--boot", type=float, default=9.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--program", type=Path)
    a = ap.parse_args(argv)
    print(json.dumps(bench(a.program, a.seconds, a.boot, a.repeats), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
