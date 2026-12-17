"""A solver for the TurtleBot3 Burger to start from: a ROS 2 node (rclpy) on the robot's own topics, as on the robot's
remote computer, on ROS_DOMAIN_ID 30 as ROBOTIS's setup sets it (lifted from tests/test_seal.py's rclpy client).

It switches the motors on (/motor_power), drives straight ahead by its odometry (/odom) with geometry_msgs/TwistStamped
on /cmd_vel, stops, waits until its odometry is at rest, and closes the episode on its task
channel, the Unix socket at RTB_TASKS, `{"op": "close"}`. `--metres`: how far (3.5 is w01's, tests/fixtures/w01.yaml: from the hall into
the living room). Everything it waits on is what the robot reports, never the wall's clock; a deadline only ends a run
that would never get there. Its last line is a JSON report of what it did.

    docker build -t my-solver rtb/examples/turtlebot3           # this folder's Dockerfile: FROM rtb-solver-base
    rtb run rtb/examples/turtlebot3/bench.yaml --solver my-solver
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time

os.environ.setdefault("ROS_DOMAIN_ID", "30")  # before rclpy starts

import rclpy  # noqa: E402
from geometry_msgs.msg import TwistStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402

SPEED = 0.2  # m/s: the Burger's top is 0.22
REST_S = 1.0  # at rest by its odometry this long, of its own clock, before the close
WAIT_S = 120.0



def tell(request: dict) -> dict:
    """One request on the task channel (the Unix socket at RTB_TASKS: one JSON object a line each way), and its answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(30.0)
        channel.connect(os.environ["RTB_TASKS"])
        channel.sendall(json.dumps(request).encode("utf-8") + b"\n")
        return json.loads(channel.makefile("r", encoding="utf-8").readline())

def motors_on() -> str:
    """/motor_power, by the `ros2` command line as an operator calls it. A new client's first call can go unanswered (the
    robot's Fast DDS drops a response to an asker it hasn't found yet, as on a real Burger), so it is asked again."""
    deadline = time.monotonic() + WAIT_S
    while True:
        try:
            said = subprocess.run(["bash", "-lc", "ros2 service call /motor_power std_srvs/srv/SetBool '{data: true}'"],
                                  capture_output=True, text=True, timeout=20)
            if "success=True" in said.stdout or time.monotonic() > deadline:
                return said.stdout + said.stderr
        except subprocess.TimeoutExpired:
            if time.monotonic() > deadline:
                raise SystemExit("/motor_power never answered")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--metres", type=float, default=3.5, help="how far to drive straight ahead (default 3.5)")
    metres = a.parse_args().metres
    task = sys.stdin.read()  # the prompt: the case's sentence, its limit, and how to reach the robot and the task channel
    print(json.dumps({"task": task.strip().splitlines()[0][:200] if task.strip() else ""}), flush=True)
    power = motors_on()
    rclpy.init()
    node = Node("solver")
    odom: list[Odometry] = []
    node.create_subscription(Odometry, "odom", odom.append, qos_profile_sensor_data)  # the sensors publish best effort
    cmd_vel = node.create_publisher(TwistStamped, "cmd_vel", 10)

    def stamp(m: Odometry) -> float:
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def drive_until(v: float, done, what: str) -> Odometry:
        # at each odometry message (20 a second of the robot's clock) the command again, as a teleop sends it
        seen, deadline = len(odom), time.monotonic() + WAIT_S
        while True:
            rclpy.spin_once(node, timeout_sec=0.05)
            if len(odom) > seen:
                seen = len(odom)
                msg = TwistStamped()
                msg.header.stamp = node.get_clock().now().to_msg()
                msg.twist.linear.x = v
                cmd_vel.publish(msg)
                if done(odom[-1]):
                    return odom[-1]
            if time.monotonic() > deadline:
                raise SystemExit(f"never {what}: {len(odom)} odometry messages")

    def x(m: Odometry) -> float:
        return m.pose.pose.position.x

    start = x(drive_until(0.0, lambda m: True, "heard its odometry"))
    drive_until(SPEED, lambda m: x(m) - start >= metres, f"drove {metres:g} m by its odometry")
    still: list[float] = []

    def at_rest(m: Odometry) -> bool:
        if abs(m.twist.twist.linear.x) > 0.005 or abs(m.twist.twist.angular.z) > 0.01:
            still.clear()
            return False
        still[:] = still or [stamp(m)]
        return stamp(m) - still[0] >= REST_S

    end = x(drive_until(0.0, at_rest, "came to rest"))
    closed = tell({"op": "close"})
    print(json.dumps({"motor_power": "success=True" in power, "driven_m": round(end - start, 3), "closed": closed}),
          flush=True)


if __name__ == "__main__":
    main()
