"""The OpenCR's firmware with no physics and no robot computer, for tests/test_turtlebot3_firmware.py. It prints JSON,
and runs where the program does (`turtlebot3.build.BUILD.linux`):

    python3 -m tests.opencr_alone run --seconds S --log PATH --program P    # on the Burger's bus
    python3 -m tests.opencr_alone replay --log PATH --program P    # on what the log says it was sent, with no bus
    python3 -m tests.opencr_alone alone --ticks N --program P    # with no world: every WAIT answered with nothing
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

from rtb.hosts.firmware import TickLog
from rtb.hosts.x86 import command
from rtb.robots.turtlebot3.firmware import _READINGS, DXL_BAUD, GO_TICK, Board, Readings, end_line


def segments(text: str) -> list[tuple[int, bytes]]:
    """`fw.log`'s transfers, `at_ns:hex` each."""
    parts = [] if text == "-" else [s.split(":") for s in text.split(",")]
    return [(int(at), bytes.fromhex(data)) for at, data in parts]


def run(program: Path, seconds: float, log: Path) -> dict:
    board = Board(program)
    try:
        for _ in range(round(seconds * 1000)):
            board.tick(Readings())
        board.stop()
        board.log.save(log)
        return board.report()
    finally:
        board.close()


def replay(program: Path, log: Path) -> dict:
    turns = [fields for _, fields in TickLog.read(log)]
    statuses = iter([segments(turn["gr"]) for turn in turns if turn["gk"] != str(GO_TICK)])
    board = Board(program, bus=SimpleNamespace(baud=DXL_BAUD, feed=lambda at_ns, data: next(statuses)))
    try:
        for turn in turns:
            if turn["gk"] == str(GO_TICK):
                sent = _READINGS.unpack(bytes.fromhex(turn["gi"]))
                board.tick(Readings(sent[0:3], sent[3:6], sent[6]))
        board.stop()
        return board.report()
    finally:
        board.close()


def alone(program: Path, ticks: int) -> dict:
    r = subprocess.run([*command(program), "--ticks", str(ticks)], capture_output=True, text=True, timeout=600)
    return {"exit": r.returncode, "stdout": r.stdout, "stderr": r.stderr[-4000:],
            "end": end_line(r.stdout) if r.returncode == 0 else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("run", "replay", "alone"))
    parser.add_argument("--program", type=Path, required=True)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--ticks", type=int)
    args = {k: v for k, v in vars(parser.parse_args()).items() if v is not None}
    print(json.dumps({"run": run, "replay": replay, "alone": alone}[args.pop("what")](**args), indent=1))
