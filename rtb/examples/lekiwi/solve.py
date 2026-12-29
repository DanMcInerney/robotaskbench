"""A solver for LeKiwi to start from: LeRobot's own client (`LeKiwiClient`, lerobot[lekiwi] 0.6.1) to the robot's host
at ROBOT_HOST, as LeRobot's examples drive it.

It drives straight ahead at `--speed` for `--seconds`, stops, holds the arm where it found it, and closes the episode on
its task channel. It goes by the world's clock (the channel's `status`), since LeKiwi reports only its wheels' speeds.
The defaults take it from the hall into the living room. Its last line is a JSON report.

    docker build -t my-solver rtb/examples/lekiwi               # this folder's Dockerfile: FROM rtb-solver-base
    rtb run rtb/examples/lekiwi/bench.yaml --solver my-solver
"""

import argparse
import json
import os
import socket
import sys
import time

from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

HZ = 30.0



def tell(request: dict) -> dict:
    """One request on the task channel (the Unix socket at RTB_TASKS: one JSON object a line each way), and its
    answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(30.0)
        channel.connect(os.environ["RTB_TASKS"])
        channel.sendall(json.dumps(request).encode("utf-8") + b"\n")
        return json.loads(channel.makefile("r", encoding="utf-8").readline())

def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--seconds", type=float, default=13.0, help="how long to drive, of the world's clock (default 13)")
    a.add_argument("--speed", type=float, default=0.25, help="straight ahead, m/s (default 0.25)")
    a.add_argument("--rest-s", type=float, default=1.0, help="stopped this long before the close (default 1)")
    args = a.parse_args()
    task = sys.stdin.read()  # the prompt: the case's sentence, its limit, how to reach the robot
    print(json.dumps({"task": task.strip().splitlines()[0][:200] if task.strip() else ""}), flush=True)

    def ask(op: str) -> dict:
        return tell({"op": op})

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()  # it returns once the host's first observation is in
    arm = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}  # LeRobot 0.6.1 drops an action without
    still = {**arm, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}

    def loop(seconds: float, action: dict) -> float:
        end, seen = ask("status")["t"] + seconds, 0.0
        while ask("status")["t"] < end:
            step = time.time()
            seen = robot.get_observation().get("x.vel", seen)
            robot.send_action(action)
            time.sleep(max(0.0, 1 / HZ - (time.time() - step)))
        return seen

    fastest = loop(args.seconds, {**still, "x.vel": args.speed})
    loop(args.rest_s, still)
    robot.disconnect()
    closed = ask("close")
    print(json.dumps({"x_vel_seen": round(fastest, 3), "closed": closed}), flush=True)


if __name__ == "__main__":
    main()
