"""The Pupper v3's own link: a login as `pi` on the robot's computer, at the address in `ROBOT_HOST`, and the Foxglove bridge's
websocket at its port 8765, as an owner on the same Wi-Fi has them. Both carry the
camera: its topics are the robot's own ROS 2 graph's, which a login reads and the Foxglove bridge serves
(rtb/robots/pupper/realtime.py's text).

The robot's container joins the episode's network with its own address, and the radio's delay is on that network: the wire is only the
address. What answers is the maker's code on the real clock (rtb/hosts/realtime/), as the kit declares it, `REALTIME`. This module
imports nothing of ROS or Linux, so `has_wire` and `about` work on any host.
"""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink

from .realtime import CAMERA_FOVY_DEG, CAMERA_HEIGHT, CAMERA_HZ, CAMERA_LENS, CAMERA_NAMESPACE, CAMERA_WIDTH, realtime

SSH_PORT = 22
FOXGLOVE_PORT = 8765
REALTIME = realtime()
# One picture, from the solver's own computer: the next JPEG the camera publishes, on its standard output. `ABOUT` gives it,
# and tests/test_pupper_login.py's camera episode runs it as given.
CAMERA_SNAPSHOT = f"""ssh pi@$ROBOT_HOST 'source ~/.bashrc.d/ros2.sh; python3 -c "
import rclpy, sys
from sensor_msgs.msg import CompressedImage
rclpy.init()
node, got = rclpy.create_node(\\"look\\"), []
node.create_subscription(CompressedImage, \\"{CAMERA_NAMESPACE}/image_raw/compressed\\", got.append, 1)
while not got:
    rclpy.spin_once(node, timeout_sec=1.0)
sys.stdout.buffer.write(bytes(got[0].data))"' > frame.jpg"""

_LINK = ("The robot is on your network at the address in the environment variable ROBOT_HOST: a Pupper v3 running its maker's "
         "own ROS 2 Jazzy stack. Log in with `ssh pi@$ROBOT_HOST`, a shell on the robot's computer: your ssh already has this "
         "episode's key and the robot's host key. `pi` has `sudo` and the spi, i2c and gpio groups, as on the robot. The maker's "
         "environment is in ~/.bashrc, which a one-off command doesn't read: "
         "`ssh pi@$ROBOT_HOST 'source ~/.bashrc.d/ros2.sh; ros2 topic list --no-daemon --spin-time 3'`. DDS stays on the robot "
         "(ROS_LOCALHOST_ONLY=1), so ROS 2 calls are made from the login. The Foxglove bridge's websocket (subprotocol "
         "foxglove.sdk.v1) is at ROBOT_HOST:8765. The robot boots with its controllers loaded and the walking policy inactive: "
         "activate it with `ros2 service call /controller_manager/switch_controller "
         "controller_manager_msgs/srv/SwitchController '{activate_controllers: [neural_controller], strictness: 2}'`, then steer "
         "with geometry_msgs/Twist on /cmd_vel. The robot keeps the last command until the next, so a zero is what stops it. A new "
         "`ros2 topic pub` takes seconds to be heard, the command-line tool's start and its discovery: hold a command, rather than "
         "sending one message. /joy's button 12 is the e-stop, which takes such a hold too. There is no gamepad and no systemd "
         "here.")
_TOPICS = ("\n"
         f"The camera looks forward from the front of the body and publishes {CAMERA_HZ:g} pictures a second, {CAMERA_WIDTH} x "
         f"{CAMERA_HEIGHT}: {CAMERA_NAMESPACE}/image_raw (sensor_msgs/Image, bgr8, 4.4 MB each), "
         f"{CAMERA_NAMESPACE}/image_raw/compressed (sensor_msgs/CompressedImage, a JPEG of the same picture, published only "
         f"while someone subscribes) and {CAMERA_NAMESPACE}/camera_info. Each header's stamp is the robot's clock when the "
         "picture was taken, the clock its other topics are stamped with. ")
# what the camera's lens is, by the case's look (rtb/core/case.py's `Look`): basic's pinhole, or calibrated's fisheye itself
_LENS = {"basic": "The robot's camera is a 222 degree "
         f"fisheye; here its lens has no distortion and sees {CAMERA_FOVY_DEG:.0f} degrees from top to bottom and 144 from side "
         "to side, as camera_info says, so things near the picture's edges are drawn stretched, and the robot does not see its "
         "own legs. ",
         "calibrated": "The robot's camera is a 222 degree fisheye, and the picture is drawn through it, as its maker calibrated it: "
         f"camera_info's distortion_model is double_sphere (V. Usenko et al., 2018), K the model's fx = fy = {CAMERA_LENS.fx:g}, "
         f"cx {CAMERA_LENS.cx:g} and cy {CAMERA_LENS.cy:g}, and D its xi and alpha, [{CAMERA_LENS.xi:g}, {CAMERA_LENS.alpha:g}]. "
         "The lens's whole circle is in the picture, black outside it; the robot's own body is not drawn in it. "}
_SNAPSHOT = ("One picture, from your own computer:\n"
         f"{CAMERA_SNAPSHOT}\n"
         "A subscriber takes a second or two to be found, and the first JPEG comes with the next picture after that. Over "
         f"Foxglove, subscribe to {CAMERA_NAMESPACE}/image_raw/compressed: each message is a CDR-encoded "
         "sensor_msgs/msg/CompressedImage.")


_NO_CAMERA = (" The camera is switched off in this run: its node is up and its topics are listed, and nothing is "
              "published on them, so a subscriber to them waits for good.")
ABOUT = _LINK + _TOPICS + _LENS["basic"] + _SNAPSHOT  # with the camera, as every case has it unless it switches it off


def about(options: dict, look: str = "basic") -> str:
    """What a sealed agent is told (`kits.wire.about`): `ABOUT`, or with the camera switched off (`camera: false`) the
    link's text and that the camera gives nothing, in place of the way to read it; under the case's look calibrated, the lens
    the pictures are drawn through is the fisheye's (`_LENS`)."""
    return _LINK + _NO_CAMERA if options.get("camera") is False else _LINK + _TOPICS + _LENS[look] + _SNAPSHOT


class Wire(RealtimeWire):
    """The robot's address (the module's text): H2's wire, which cuts at the network."""

    def address(self) -> dict:
        return {"ssh": f"{self.host}:{SSH_PORT}", "Foxglove": f"{self.host}:{FOXGLOVE_PORT}"}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=WIFI, camera_on_link=True,
                   camera_stream=None, tolerance=WIFI_TOLERANCE, task_bands_s={}, port_of=None)
