"""A solver for the TurtleBot3 Burger that uses its senses: it finds a thing by its colour and stops next to it.

It reads the task it is given in words ("Find the red ball and stop next to it."), takes the colour named there, and
then goes by what the robot reports and nothing else, as its owner's program would: pictures from its camera
(/camera/image_raw/compressed), ranges from its lidar (/scan) and its odometry (/odom), with
geometry_msgs/TwistStamped on /cmd_vel. It is told no map and keeps none.

It is always doing one of five things (`Looking`, `Turning`, `Driving`, `Approaching`, `Resting`; `step` moves between
them):

- **Looking:** it turns once on the spot, watching the camera for a ball of the colour: a vivid patch about as wide
  as high (`patch`).
- **Turning, then Driving:** with nothing seen, it picks the heading its lidar shows the most room in, away from where
  it has looked already, turns to it and drives until something is near ahead, or far enough, and looks again.
- **Approaching:** once it sees the ball it steers at it, slower as it nears, and stops when the ball fills enough of
  the picture to be within half a metre. If something hides it for a moment it turns back to where it was.
- **Resting:** stopped, facing it. After RESTED_S at rest by its odometry it closes the episode on its task
  channel, the Unix socket at RTB_TASKS, `{"op": "close"}`.

Its last line is a JSON report of what it did. It is a first solver to read and change, not a good one: it knows a
ball of a colour and nothing else, and it wanders where a better one would explore.

**What it passes** (`h1-find` with the TurtleBot3 Burger). On seed 101 the ball lies in
the living room, in view from the start, and it stops next to it in ~25 s (RTB's own
reference takes 26 s). On the other five seeds the ball is in another room, behind a wall: it
finds it only occasionally by random wandering and runs out of time on the rest. Making it
explore is the first thing to change.

    docker build -t my-solver rtb/examples/turtlebot3-find      # this folder's Dockerfile: FROM rtb-solver-base
    rtb run rtb/examples/turtlebot3-find/bench.yaml --solver my-solver
"""

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass

os.environ.setdefault("ROS_DOMAIN_ID", "30")  # before rclpy starts

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import TwistStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CompressedImage, LaserScan  # noqa: E402

# A colour's hues, as OpenCV counts them (0 to 179); red is at both ends
HUES = {"red": ((0, 8), (172, 179)), "orange": ((9, 22),), "yellow": ((23, 34),), "green": ((40, 85),),
        "blue": ((95, 130),), "purple": ((131, 155),), "pink": ((156, 171),)}
# The least saturation and brightness that count as the colour, of 255, and the shape of a ball's patch: about as wide
# as high, and filling its box as a disc does (0.78). h1-find's ball reads hue 0, saturation 240, brightness 170, a
# disc at every distance. A looser rule (120 and 50, any shape) took the living room's red rug (saturation 126 to 165,
# ten times wider than high) and a dark red-brown sideboard (brightness 59) for it, and stopped at them on 5 seeds of 6.
VIVID = (200, 80)
ROUND, DISC = (0.6, 1.7), 0.55
PATCH_PX = 60  # the smallest patch of it that counts as seen: a 22 cm ball about 10 m off
SPEED, TURN = 0.18, 1.5  # m/s (the Burger's top is 0.22) and rad/s
# Stop once the ball fills this share of the picture: a 22 cm ball about 0.37 m from the camera, so 0.45 m from the
# robot's middle, inside the half metre the task asks. The lidar can't say it: with a chair's leg nearer than the ball
# it stopped 0.28 m from the leg, the ball in view and too far, and closed a run it had all but done.
FILLS = 0.26
BUMP_M = 0.16  # it never drives at anything this near ahead, the ball or not
BLOCKED_M = 0.40  # while driving, look again with anything this near ahead
GRAZE_M = 0.20  # or this near to either side of ahead: a door's frame
LEG_M = 4.0  # and after this far
LOST_S = 3.0  # how long it turns back to where the ball was, once it loses sight of it, before it looks all round
RESTED_S = 2.5  # at rest this long, of the robot's clock, before the close: the task wants it held for 2 s
WAIT_S = 120.0  # for the robot's first messages


@dataclass(frozen=True)
class Looking:
    """Turning on the spot: `turned` radians of a whole turn so far, from the heading `was`."""

    turned: float
    was: float


@dataclass(frozen=True)
class Turning:
    """Turning to the heading `to`, to drive `metres` that way."""

    to: float
    metres: float


@dataclass(frozen=True)
class Driving:
    """Driving ahead from `x`, `y` for `metres`."""

    x: float
    y: float
    metres: float


@dataclass(frozen=True)
class Approaching:
    """Steering at the ball, last seen at the robot's time `seen_t`, `right` of the picture's middle (-1 to 1)."""

    seen_t: float
    right: float


@dataclass(frozen=True)
class Resting:
    """Stopped next to it since the robot's time `since`."""

    since: float



def tell(request: dict) -> dict:
    """One request on the task channel (the Unix socket at RTB_TASKS: one JSON object a line each way), and its answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(30.0)
        channel.connect(os.environ["RTB_TASKS"])
        channel.sendall(json.dumps(request).encode("utf-8") + b"\n")
        return json.loads(channel.makefile("r", encoding="utf-8").readline())

def patch(jpeg: bytes, hues) -> tuple[float, float] | None:
    """Where the largest ball of the colour is in a picture: how far right of the middle (-1 to 1) and the share of
    the picture it fills; None with none big enough."""
    hsv = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in hues:
        mask |= cv2.inRange(hsv, (low, *VIVID), (high, 255, 255))
    count, _, stats, middles = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    for k in sorted(range(1, count), key=lambda k: -stats[k, cv2.CC_STAT_AREA]):  # the largest ball-shaped one
        _, _, wide, high, area = (int(v) for v in stats[k])
        if area < PATCH_PX:
            return None
        if ROUND[0] <= wide / high <= ROUND[1] and area / (wide * high) >= DISC:
            return 2.0 * middles[k][0] / mask.shape[1] - 1.0, area / mask.size
    return None


def nearest(scan: LaserScan, heading: float, half: float) -> float:
    """The nearest thing the lidar sees within `half` radians of `heading` (0 is ahead, left is positive), m; its
    longest range with nothing there."""
    found = scan.range_max
    for i, r in enumerate(scan.ranges):
        off = math.remainder(scan.angle_min + i * scan.angle_increment - heading, math.tau)
        if abs(off) <= half and scan.range_min < r < found:
            found = r
    return found


def yaw_of(m: Odometry) -> float:
    q = m.pose.pose.orientation
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def stamp(m) -> float:
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def motors_on() -> None:
    """/motor_power, by the `ros2` command line as an operator calls it. A new client's first call can go unanswered (the
    robot's Fast DDS drops a response to an asker it hasn't found yet, as on a real Burger), so it is asked again."""
    deadline = time.monotonic() + WAIT_S
    while True:
        try:
            said = subprocess.run(["bash", "-lc", "ros2 service call /motor_power std_srvs/srv/SetBool '{data: true}'"],
                                  capture_output=True, text=True, timeout=20)
            if "success=True" in said.stdout:
                return
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() > deadline:
            raise SystemExit("/motor_power never answered")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--colour", choices=sorted(HUES), help="the colour to find (default: the first one the task names)")
    colour = a.parse_args().colour
    prompt = sys.stdin.read()  # the case's sentence after "Task:", its limit, and how to reach the robot and the task channel
    task = (prompt.partition("Task:")[2].strip().splitlines() or [""])[0]
    colour = colour or next((w for w in (word.strip(".,;:!?").lower() for word in task.split()) if w in HUES), None)
    print(json.dumps({"task": task[:200], "colour": colour}), flush=True)
    if colour is None:
        raise SystemExit(f"the task names no colour this solver knows ({', '.join(sorted(HUES))})")
    motors_on()
    rclpy.init()
    node = Node("solver")
    odom: list[Odometry] = []
    scans: list[LaserScan] = []
    pictures: list[CompressedImage] = []
    node.create_subscription(Odometry, "odom", odom.append, qos_profile_sensor_data)  # the sensors publish best effort
    node.create_subscription(LaserScan, "scan", scans.append, qos_profile_sensor_data)
    node.create_subscription(CompressedImage, "camera/image_raw/compressed", pictures.append, qos_profile_sensor_data)
    cmd_vel = node.create_publisher(TwistStamped, "cmd_vel", 10)

    def send(v: float, w: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.twist.linear.x, msg.twist.angular.z = v, w
        cmd_vel.publish(msg)

    deadline = time.monotonic() + WAIT_S
    while not (odom and scans and pictures):  # the camera's first picture is the last to come
        rclpy.spin_once(node, timeout_sec=0.05)
        if time.monotonic() > deadline:
            raise SystemExit(f"the robot's first messages never came: {len(odom)} odometry, {len(scans)} scans, "
                             f"{len(pictures)} pictures")

    looked: list[tuple[float, float]] = []  # where it has turned a whole turn and seen nothing
    seen: tuple[float, float] | None = None  # the newest picture's patch
    judged = 0  # pictures looked at
    trail: list[str] = []  # what it did, for the report

    def to(state):
        trail.append(type(state).__name__)
        return state

    def next_leg(m: Odometry, scan: LaserScan) -> Turning:
        """The heading with the most room that leads away from where it has looked, and how far to drive on it."""
        x, y, yaw = m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m)
        best = (-math.inf, yaw, 0.5)
        for k in range(24):
            heading = k * math.tau / 24
            room = nearest(scan, heading, 0.2)
            metres = max(0.3, min(room - BLOCKED_M - 0.1, LEG_M))
            ex, ey = x + metres * math.cos(yaw + heading), y + metres * math.sin(yaw + heading)
            been = sum(math.hypot(ex - lx, ey - ly) < 1.2 for lx, ly in looked)
            best = max(best, (min(room, 5.0) - 2.5 * been - 0.3 * abs(math.remainder(heading, math.tau)), yaw + heading,
                              metres))
        return Turning(best[1], best[2])

    def step(state, m: Odometry, scan: LaserScan):
        """What to do now, as (the state from here on, forward speed, turning speed)."""
        t, yaw = stamp(m), yaw_of(m)
        ahead, beside = nearest(scan, 0.0, 0.2), nearest(scan, 0.0, 0.7)
        if seen is not None and not isinstance(state, (Approaching, Resting)):
            state = to(Approaching(t, seen[0]))
        if isinstance(state, Looking):
            turned = state.turned + abs(math.remainder(yaw - state.was, math.tau))
            if turned < math.tau:
                return Looking(turned, yaw), 0.0, TURN
            looked.append((m.pose.pose.position.x, m.pose.pose.position.y))
            return to(next_leg(m, scan)), 0.0, 0.0
        if isinstance(state, Turning):
            off = math.remainder(state.to - yaw, math.tau)
            if abs(off) > 0.1:
                return state, 0.0, math.copysign(TURN, off)
            return to(Driving(m.pose.pose.position.x, m.pose.pose.position.y, state.metres)), 0.0, 0.0
        if isinstance(state, Driving):
            gone = math.hypot(m.pose.pose.position.x - state.x, m.pose.pose.position.y - state.y)
            if ahead < BLOCKED_M or beside < GRAZE_M or gone >= state.metres:
                return to(Looking(0.0, yaw)), 0.0, 0.0
            return state, SPEED, 0.0
        if isinstance(state, Approaching):
            if seen is None:  # hidden for a moment (a chair's leg, a person passing): turn back to where it was
                if t - state.seen_t > LOST_S:
                    return to(Looking(0.0, yaw)), 0.0, 0.0
                return state, 0.0, -0.6 * math.copysign(1.0, state.right)
            right, fills = seen
            if fills >= FILLS and abs(right) < 0.3:
                return to(Resting(t)), 0.0, 0.0
            slow = min(1.0, max(0.25, 1.0 - fills / FILLS))  # slower as it fills the picture
            stay = fills >= FILLS or abs(right) >= 0.5 or ahead <= BUMP_M
            return Approaching(t, right), (0.0 if stay else SPEED * slow), -1.2 * right
        moving = abs(m.twist.twist.linear.x) > 0.005 or abs(m.twist.twist.angular.z) > 0.01
        return (Resting(t) if moving else state), 0.0, 0.0

    state = to(Looking(0.0, yaw_of(odom[-1])))
    heard = len(odom)
    while not (isinstance(state, Resting) and stamp(odom[-1]) - state.since >= RESTED_S):
        rclpy.spin_once(node, timeout_sec=0.05)
        if len(pictures) > judged:
            judged, seen = len(pictures), patch(bytes(pictures[-1].data), HUES[colour])
        if len(odom) > heard:  # at each odometry message (20 a second of the robot's clock) the command again
            heard = len(odom)
            state, v, w = step(state, odom[-1], scans[-1])
            send(v, w)
            del odom[:-1], scans[:-1], pictures[:-1]
            heard, judged = len(odom), min(judged, len(pictures))
    closed = tell({"op": "close"})
    print(json.dumps({"did": trail[-12:], "looks": len(looked), "fills": round(seen[1], 2) if seen else None,
                      "ahead_m": round(nearest(scans[-1], 0.0, 0.2), 2), "closed": closed}), flush=True)


if __name__ == "__main__":
    main()
