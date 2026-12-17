"""A bench of `DynamixelBus.feed` (rtb/kits/dynamixel.py), the world's half of each WAIT the OpenCR's firmware makes: the Burger's two XL430s, fed the packets Dynamixel2Arduino 0.6.2
builds, in the firmware's traced cadence (§3.3). Per 20 ms of simulated time: 16 button-test SYNC READs of Present
Position, then the control step's three SYNC READs (position, velocity, current), two READs of Torque Enable and a
SYNC WRITE of Goal Velocity: 22 feeds, about 1,100 a simulated second. The physics' `sense` of both servos, which the
kit runs once a 1 ms step, is timed apart.

    uv run python -m rtb.kits.dynamixel_bench [--seconds 20] [--repeats 5]

It prints the µs a feed of each kind, the mix's ms of feeding per simulated second, and `sense`'s µs, each the median
of the repeats, with the platform. Nothing else runs: no firmware, exchange or tick log (§10 counts those apart).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

from ..hosts import machine
from .dynamixel import BROADCAST, READ, SYNC_READ, SYNC_WRITE, packet
from ..robots.turtlebot3.firmware import burger  # the board owns its bus's configuration

PERIOD_NS = 20_000_000  # INTERVAL_MS_TO_UPDATE_CONTROL_ITEM and _CONTROL_MOTOR (turtlebot3.h:40-41)
BUTTON_READS = 16  # a pass of run() a little under 1 ms when it is not the control step's (§3.3)


def _sync_read(addr: int, n: int) -> bytes:
    return packet(BROADCAST, SYNC_READ, addr.to_bytes(2, "little") + n.to_bytes(2, "little") + bytes([1, 2]))


def _goals(left: int, right: int) -> bytes:
    body = bytes([104, 0, 4, 0, 1]) + left.to_bytes(4, "little", signed=True) + bytes([2])
    return packet(BROADCAST, SYNC_WRITE, body + right.to_bytes(4, "little", signed=True))


KINDS = {
    "sync read 132/4": _sync_read(132, 4),
    "sync read 128/4": _sync_read(128, 4),
    "sync read 126/2": _sync_read(126, 2),
    "read 64/1": packet(1, READ, bytes([64, 0, 1, 0])),
    "sync write 104/4": _goals(100, -100),
}


def period() -> list[bytes]:
    """One 20 ms period's feeds, in order."""
    control = [KINDS["sync read 132/4"], KINDS["sync read 128/4"], KINDS["sync read 126/2"], KINDS["read 64/1"],
               packet(2, READ, bytes([64, 0, 1, 0])), KINDS["sync write 104/4"]]
    return [KINDS["sync read 132/4"]] * BUTTON_READS + control


def _time(fn, n: int) -> float:
    """µs a call, over n calls."""
    start = time.perf_counter_ns()
    for i in range(n):
        fn(i)
    return (time.perf_counter_ns() - start) / n / 1000


def bench(seconds: float = 20.0, repeats: int = 5) -> dict:
    bus = burger()
    left, right = bus.devices
    n = int(seconds * 1000)  # feeds of one kind: about a simulated second's worth of each, `seconds` times over
    out: dict = {"platform": machine.host().describe(),
                 "seconds": seconds, "repeats": repeats, "feed_us": {}}
    for kind, data in KINDS.items():
        out["feed_us"][kind] = statistics.median(
            _time(lambda i, data=data: bus.feed(i * 1_000_000, data), n) for _ in range(repeats))
    feeds = period()
    periods = int(seconds * 1e9 // PERIOD_NS)

    def mix(_):
        for p in range(periods):
            t = p * PERIOD_NS
            for k, data in enumerate(feeds):
                bus.feed(t + k * 900_000, data)

    per_s = statistics.median(_time(mix, 1) for _ in range(repeats)) / seconds  # µs of feeding a simulated second
    out["mix"] = {"feeds_per_s": len(feeds) * 1e9 / PERIOD_NS, "ms_per_simulated_s": per_s / 1000,
                  "us_per_feed": per_s / (len(feeds) * 1e9 / PERIOD_NS)}
    out["sense_us"] = statistics.median(
        _time(lambda i: (left.sense(i, 120, 30, 120, 35), right.sense(i, 120, 30, 120, 35)), n)
        for _ in range(repeats)) / 2
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args(argv)
    print(json.dumps(bench(args.seconds, args.repeats), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
