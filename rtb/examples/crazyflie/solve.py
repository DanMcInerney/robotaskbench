"""A solver for the Crazyflie 2.1 to start from: Bitcraze's cflib as published, over CRTP to the drone at ROBOT_HOST
(UDP port 19850, the Crazyradio's place), with its high-level commander (lifted from tests/test_seal.py's cflib
client).

It takes off to 0.8 m, flies `--metres` straight ahead, lands, waits until its IMU says it is at rest, and closes the
episode on its task channel, the Unix socket at RTB_TASKS, `{"op": "close"}`. Each move waits on what the drone logs
(supervisor.info's bits), never on the wall's clock: on a loaded machine the world runs behind the wall, and a
commander that times its moves by sleeping lands short. 3.8 m is w01's (tests/fixtures/w01.yaml): from the hall into
the living room. Its last line is a JSON report of what it did.

    docker build -t my-solver rtb/examples/crazyflie            # this folder's Dockerfile: FROM rtb-solver-base
    rtb run rtb/examples/crazyflie/bench.yaml --solver my-solver
"""

import argparse
import json
import os
import socket
import sys
import threading
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

FLYING, HL_FINISHED = 0x10, 0x200  # supervisor.info's bits, as the firmware gives them
WAIT_S = 120.0
lock, seen = threading.Lock(), {}  # the drone's latest log samples, with its own clock's time (ms) of the last



def tell(request: dict) -> dict:
    """One request on the task channel (the Unix socket at RTB_TASKS: one JSON object a line each way), and its answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(30.0)
        channel.connect(os.environ["RTB_TASKS"])
        channel.sendall(json.dumps(request).encode("utf-8") + b"\n")
        return json.loads(channel.makefile("r", encoding="utf-8").readline())

def logged(t_ms, data, block) -> None:
    with lock:
        seen.update(data, t_ms=t_ms)


def until(done, what: str) -> dict:
    deadline = time.monotonic() + WAIT_S
    while True:
        with lock:
            now = dict(seen)
        if now and done(now):
            return now
        if time.monotonic() > deadline:
            raise SystemExit(f"never {what}: {now}")
        time.sleep(0.02)


def flown(command, what: str) -> dict:
    # a high-level command has flown once supervisor.info's "finished" bit has cleared as its trajectory begins and set
    # again as it ends
    command()
    until(lambda s: not s["supervisor.info"] & HL_FINISHED, f"began {what}")
    return until(lambda s: s["supervisor.info"] & HL_FINISHED, f"ended {what}")


def at_rest_for(seconds: float):
    since: list[int] = []  # the IMU still (no turn, one g) for `seconds` of the drone's own clock, unbroken

    def done(s: dict) -> bool:
        g = (s["acc.x"] ** 2 + s["acc.y"] ** 2 + s["acc.z"] ** 2) ** 0.5
        if max(abs(s["gyro.x"]), abs(s["gyro.y"]), abs(s["gyro.z"])) > 5.0 or abs(g - 1.0) > 0.05:
            since.clear()
            return False
        since[:] = since or [s["t_ms"]]
        return s["t_ms"] - since[0] >= 1000 * seconds
    return done


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--metres", type=float, default=3.8, help="how far to fly straight ahead (default 3.8)")
    metres = a.parse_args().metres
    task = sys.stdin.read()  # the prompt: the case's sentence, its limit, and how to reach the robot and the task channel
    print(json.dumps({"task": task.strip().splitlines()[0][:200] if task.strip() else ""}), flush=True)
    cflib.crtp.init_drivers()
    with SyncCrazyflie(f"udp://{os.environ['ROBOT_HOST']}:19850", cf=Crazyflie(rw_cache="/tmp/cf")) as scf:
        body, pose = LogConfig("body", 100), LogConfig("pose", 100)
        for name in ("acc.x", "acc.y", "acc.z", "gyro.x", "gyro.y", "gyro.z", "supervisor.info"):
            body.add_variable(name)
        pose.add_variable("stateEstimate.x")
        for block in (body, pose):
            block.data_received_cb.add_callback(logged)
            scf.cf.log.add_config(block)
            block.start()
        start = until(lambda s: "supervisor.info" in s and "stateEstimate.x" in s, "logged")
        until(lambda s: s["t_ms"] >= start["t_ms"] + 1000, "logged a second")  # the planner takes its position
        hl = scf.cf.high_level_commander
        flown(lambda: hl.takeoff(0.8, 1.6), "its take-off")
        there = flown(lambda: hl.go_to(metres, 0.0, 0.0, 0.0, 2 * metres, relative=True), "its flight")
        flown(lambda: hl.land(0.0, 1.6), "its landing")
        hl.stop()  # as cflib's PositionHlCommander ends a landing
        until(lambda s: not s["supervisor.info"] & FLYING, "landed")
        until(at_rest_for(1.0), "at rest")
        closed = tell({"op": "close"})
    print(json.dumps({"flown_m": round(there["stateEstimate.x"] - start["stateEstimate.x"], 2), "closed": closed}),
          flush=True)


if __name__ == "__main__":
    main()
