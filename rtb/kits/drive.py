"""The house's drive of a robot that takes velocities on a ROS 2 topic, from its manifest's `drive` (rtb/robots/; the
design's §8.4): one relay on the robot's computer for every such robot, and what its kit sends it.

**The relay** (`RELAY`, as the robot's unit: `unit`) is RTB's own ROS 2 node on the robot's computer, which RTB starts
where it drives the robot itself (a `reference_units` unit, `relay: true`, which `kits.wire.relayed` sets: an unsealed
run's, or the house's side of a sealed one). It takes velocities, "vx vy wz" lines (`line`), from the reference link's
socket and publishes each as one message on the drive's topic, as a solver's node does: geometry_msgs' Twist, or
TwistStamped stamped by the robot's clock. On the first it switches on the drive's controllers, as an owner's joystick
does (the Pupper's walking policy), and it publishes nothing before the robot's driver has found its writer (DDS's
discovery, which the boot's end can come before), so no first command is lost; the kit's lines wait in the socket
meanwhile. It holds the socket before its slow imports, so a first line finds it. It sends nothing back and subscribes
to nothing, so an agent driving it learns nothing the sheet doesn't give. It ends, 0, once the kit closes its link at
the run's end. Its source is here, so a robot's image holds no file of it.
"""

from __future__ import annotations

from rtb.hosts.realtime import Unit
from rtb.robots import Drive

RELAY = r"""
import socket, sys, time
listener = socket.socket(socket.AF_UNIX)
listener.bind(sys.argv[1])
listener.listen(1)
topic, kind, activate = sys.argv[2], sys.argv[3], [c for c in sys.argv[4].split(",") if c]
import rclpy
from geometry_msgs.msg import Twist, TwistStamped

rclpy.init()
node = rclpy.create_node("rtb_relay")
publisher = node.create_publisher(TwistStamped if kind == "TwistStamped" else Twist, topic, 10)
ready = False
for line in listener.accept()[0].makefile():
    vx, vy, wz = map(float, line.split())
    if not ready:
        if activate:
            from controller_manager_msgs.srv import SwitchController
            switch = node.create_client(SwitchController, "/controller_manager/switch_controller")
            if not switch.wait_for_service(timeout_sec=30.0):
                sys.exit("no /controller_manager/switch_controller in 30 s")
            request = SwitchController.Request()
            request.activate_controllers = activate
            request.strictness = SwitchController.Request.STRICT
            answer = switch.call_async(request)
            rclpy.spin_until_future_complete(node, answer, timeout_sec=30.0)
            if not answer.done() or not answer.result().ok:
                sys.exit(f"the drive's controllers didn't switch on: {answer.result()}")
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
    """The relay as the robot's unit, taking lines on `socket` (the reference link's, in the robot's volume)."""
    return Unit("relay", ("python3", "-c", RELAY, socket, drive.topic, drive.message, ",".join(drive.activate)), user,
                cwd=cwd, ends=True)


def line(vx: float, vy: float, wz: float) -> bytes:
    """One velocity, as the relay reads it."""
    return f"{float(vx)!r} {float(vy)!r} {float(wz)!r}\n".encode()
