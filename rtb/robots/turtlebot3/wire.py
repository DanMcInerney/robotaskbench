"""The TurtleBot3 Burger's link: ROS 2 Jazzy over Fast DDS on domain 30, at the address in `ROBOT_HOST`.

`ABOUT` recommends the compressed picture: with the raw topic read as well, about 2 a second of each arrive, 0.22 s old
(measured), as the real node would do. camera_ros publishes a frame's raw message, JPEG and camera_info one after
another, each reliable with a depth of 1 (src/CameraNode.cpp at ac71910, lines 784-789 and 343-346)."""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, KitLink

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
ABOUT = _LINK + _CAMERA + _DISCOVERY


def about(options: dict) -> str:
    return _LINK + _NO_CAMERA + _DISCOVERY if options.get("camera") is False else ABOUT


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {f"ROS 2 (Fast DDS, domain {DOMAIN_ID})": self.host}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=WIFI)
