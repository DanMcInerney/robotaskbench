"""The relay by which RTB itself drives a robot that takes velocities on a ROS 2 topic (its manifest's `drive`), where a
run starts it (`relay: true`). It publishes each "vx vy wz" line of its socket as the topic's Twist or TwistStamped.

It holds the socket before its slow imports, so a first line finds it, and waits for the driver's reader before it
publishes, so no first command is lost. It sends nothing back: an agent that drives by it learns nothing the sheet
doesn't give. It ends once the kit closes the link.
"""

from __future__ import annotations

from rtb.hosts.realtime import Unit
from rtb.robots.manifest import Drive

RELAY = r"""
import socket, sys, time
listener = socket.socket(socket.AF_UNIX)
listener.bind(sys.argv[1])
listener.listen(1)
topic, kind = sys.argv[2], sys.argv[3]
import rclpy
from geometry_msgs.msg import Twist, TwistStamped

rclpy.init()
node = rclpy.create_node("rtb_relay")
publisher = node.create_publisher(TwistStamped if kind == "TwistStamped" else Twist, topic, 10)
ready = False
for line in listener.accept()[0].makefile():
    vx, vy, wz = map(float, line.split())
    if not ready:
        while not publisher.get_subscription_count():  # the driver's reader found: no first command lost
            time.sleep(0.005)
        ready = True
    if kind == "TwistStamped":
        message = TwistStamped()
        message.header.stamp = node.get_clock().now().to_msg()
        twist = message.twist
    else:
        message = twist = Twist()
    twist.linear.x, twist.linear.y, twist.angular.z = vx, vy, wz
    publisher.publish(message)
print("the pilot closed its link", flush=True)
"""


def unit(drive: Drive, socket: str, user: str, cwd: str) -> Unit:
    return Unit("relay", ("python3", "-c", RELAY, socket, drive.topic, drive.message), user, cwd=cwd, ends=True)


def line(vx: float, vy: float, wz: float) -> bytes:
    return f"{float(vx)!r} {float(vy)!r} {float(wz)!r}\n".encode()
