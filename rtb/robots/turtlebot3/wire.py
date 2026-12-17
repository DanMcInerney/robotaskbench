"""The TurtleBot3 Burger's own link: ROS 2 Jazzy over Fast DDS on domain 30, at the address in `ROBOT_HOST`, as on the robot's
Wi-Fi with the owner's PC beside it.

The robot's container joins the episode's network with its own address, and the radio's delay is on that network: the wire is
only the address. What answers is ROBOTIS's code on the real clock (rtb/hosts/realtime/), as the kit declares it, `REALTIME`
(rtb/robots/turtlebot3/realtime.py): turtlebot3_node, coin_d4_driver and robot_state_publisher on the robot's computer,
the OpenCR's firmware below them in the world. At the episode's end the host's cutter takes the agent's container off
the robot's network (`RealtimeWire.cut`), and the robot's programs run on alone through the hold window, their own
network up, as on a robot whose operator's laptop has left it.

**The camera is on the link**: the robot publishes what
camera_ros's node publishes for ROBOTIS's camera.launch.py, `/camera/image_raw`, `/camera/image_raw/compressed` and
`/camera/camera_info`, and a sealed agent's node subscribes to them as to any topic. Both image topics are there, as
on the robot, and which one a reader takes is its own choice, as its owner's is: nothing is filtered or left out.
The compressed topic is the one for this link, as ROBOTIS's setup guide says of a slow network, and `ABOUT` says so.
Measured on the booted stack (27 November 2026, a DGX Spark, w01, 5 pictures a second, four runs, the last with the
shared node's final state, 4f580994; the note's §7): with the compressed topic and camera_info read, 5.1 of each
arrive a second, each JPEG some tens of kilobytes, stamped about 20 ms before it arrives. With the raw topic read as
well, 0.9 MB a picture in about 690 RTPS fragments of 1,400 bytes at most, 1.4 to 2.4 raw pictures a second arrive of
the 5 drawn, and the compressed topic falls to 1.9 to 2.4 with it and arrives about 0.22 s old; /odom keeps its 20 a
second. That hold is the real node's, not a limit of RTB's: camera_ros's node publishes a frame's raw message, then
its JPEG, then its camera_info, one after another (its `src/CameraNode.cpp` at ac71910, lines 784 to 789), each
reliable with a depth of 1 (lines 343 to 346), and the stand-in keeps that order and that QoS. So a real Burger whose
owner reads the raw topic over its Wi-Fi slows its camera's other topics too. Each fragment is a whole datagram, so no IP fragment crosses the
episode's network and the kernel's pool every episode shares is not touched (docker/turtlebot3/fastdds.xml): a
reader of the raw topic slows its own camera and nobody else's. At the real camera's 30 frames a second the raw
topic would be 221 Mbit/s, which the real robot's Wi-Fi doesn't carry either.

This module imports nothing of ROS or Linux, so `has_wire` and `about` work on any host.
"""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink

from .realtime import DOMAIN_ID, realtime

REALTIME = realtime()

_LINK = ("The robot is on your network at the address in the environment variable ROBOT_HOST: a ROBOTIS TurtleBot3 "
         "Burger running ROBOTIS's own ROS 2 Jazzy bringup (turtlebot3_node, the LDS-03's driver and "
         "robot_state_publisher) over Fast DDS, on ROS_DOMAIN_ID 30, as ROBOTIS's quick start sets it on the robot "
         "and on your PC. Set it before any ROS 2 call: `export ROS_DOMAIN_ID=30` (in Python, "
         "`os.environ['ROS_DOMAIN_ID'] = '30'` before `rclpy.init()`); on the default domain, 0, you find nothing. "
         "Your computer's discovery profile already names ROBOT_HOST, since this network drops multicast. rclpy, "
         "the `ros2` command line and turtlebot3_msgs are installed. The robot takes geometry_msgs/TwistStamped on "
         "/cmd_vel and publishes /odom (nav_msgs/Odometry), /scan (sensor_msgs/LaserScan, best effort), /imu, "
         "/joint_states, /battery_state, /sensor_state, /magnetic_field and /tf; its services include /motor_power "
         "and /reset. ")
_CAMERA = ("Its camera, a Raspberry Pi Camera Module v2 on the front, publishes each picture, 640 x 480, on "
         "/camera/image_raw/compressed (sensor_msgs/CompressedImage, a JPEG) and on /camera/image_raw "
         "(sensor_msgs/Image, bgr8), with /camera/camera_info, each stamped with the time it was taken. Take the "
         "compressed topic, as ROBOTIS's setup guide says to on a slow network: a raw picture is 0.9 MB, and over "
         "this Wi-Fi link fewer than half of them arrive, and the compressed ones slow down with them. ")
_NO_CAMERA = ("Its camera is switched off in this run: the camera's node is up and its topics are listed, and nothing is "
              "published on them. ")
_DISCOVERY = "Discovery can take a few seconds: `ros2 topic list --no-daemon --spin-time 10`."
ABOUT = _LINK + _CAMERA + _DISCOVERY  # with the camera, as every case has it unless it switches it off


def about(options: dict, look: str = "basic") -> str:
    """What a sealed agent is told (`kits.wire.about`): `ABOUT`, or with the camera switched off (`camera: false`) the
    same less the camera's topics, and that they carry nothing. The same under either look: its lens is a pinhole in
    both, and its rate is the datasheet's to state."""
    return _LINK + _NO_CAMERA + _DISCOVERY if options.get("camera") is False else ABOUT


class Wire(RealtimeWire):
    """The robot's address (the module's text)."""

    def address(self) -> dict:
        return {f"ROS 2 (Fast DDS, domain {DOMAIN_ID})": self.host}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=WIFI, camera_on_link=True,
                   camera_stream=None, tolerance=WIFI_TOLERANCE, task_bands_s={}, port_of=None)
