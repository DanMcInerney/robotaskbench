"""The Hunter SE's own link: ROS 2 Jazzy over Fast DDS on domain 0, at the address in `ROBOT_HOST`, with the solver's
computer on the robot's Ethernet as an owner's laptop is."""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import KitLink, Link

from .realtime import CAMERA_FOVY_DEG, CAMERA_HEIGHT, CAMERA_HZ, CAMERA_WIDTH, REALTIME

ETHERNET = Link(delay_ms=0.2, rate_mbit=1000.0)

_LINK = (
    "The robot is an AgileX Hunter SE, a four-wheeled base that steers its front wheels as a car does, at the address in the environment "
    "variable ROBOT_HOST. Your computer is on its Ethernet. It runs AgileX's own ROS 2 Jazzy driver, hunter_base_node (hunter_ros2, "
    "robot_model hunter_se), on ROS_DOMAIN_ID 0, over Fast DDS. Your discovery profile already names ROBOT_HOST, since this network drops "
    "multicast. rclpy, the `ros2` command line and AgileX's hunter_msgs, for /hunter_status, are installed.\n"
    "It takes geometry_msgs/Twist on /cmd_vel: linear.x in m/s, to 1.5 either way, and angular.z in rad/s. Repeat it: 500 ms after the "
    "last one the chassis stops itself, and it goes on at the next. It can't turn on the spot. Its tightest turn is a radius of 1.62 m "
    "at the middle of its rear axle, to the left or the right, forward or back. The driver takes a radius, |linear.x / angular.z|, and steers "
    "for it, and holds the steering at its stop for a radius of 0.55 to 1.62 m. Under 0.55 m, and for a turn with no speed, it steers to 16 "
    "degrees only, a radius of 2.15 m. For a turn in reverse give both signs, as the motion itself has them: a negative linear.x with "
    "a positive angular.z turns its nose to the left.\n"
    "It publishes /odom (nav_msgs/Odometry, 50 Hz), with the same as /tf, odom to base_link: where the middle of its rear axle is, "
    "from its wheels' and its steering's encoders. It drifts, and AgileX's driver integrates the pose with a wheelbase of 0.65 m where the robot's is "
    "0.55 m, so its heading turns about 15 % less than the robot does. twist.angular.z has the right wheelbase. "
    "/hunter_status has the chassis's mode, faults, battery and motors. "
    "The base has no bumper and no ultrasonic sensor.\n"
)
_LIDAR = (
    "A Slamtec RPLIDAR A3 on top, 0.13 m ahead of base_link and 0.48 m above the ground, under ROS's rplidar_ros: /scan (sensor_msgs/LaserScan, "
    "360 ranges, 10 Hz, 0.2 to 16 m), in the frame laser, whose x points ahead.\n")
_NO_LIDAR = "Its lidar is switched off in this run.\n"
_GPS = (
    "A u-blox ZED-F9P with its antenna 0.24 m behind base_link, under ROS's ublox_gps: /fix (sensor_msgs/NavSatFix) and /fix_velocity "
    "(TwistWithCovarianceStamped, east, north and up), 5 Hz. {sky}\n")
_SKIES = {"rtk": "It has a base station's corrections: centimetres.",
          "field": "It has no corrections: expect a metre or so, wandering slowly.",
          "urban_canyon": "It has no corrections, and tall buildings hide part of the sky: expect a few metres, wandering, and gaps under cover."}
_NO_GPS = "Its GPS receiver is switched off in this run.\n"
_CAMERA = (
    "A RealSense D455 at the front, 0.38 m ahead of base_link and 0.4 m above the ground, looking 5 degrees down, by Intel's names: /camera/camera/color/image_raw "
    f"(sensor_msgs/Image, rgb8, {CAMERA_WIDTH} x {CAMERA_HEIGHT}, {CAMERA_FOVY_DEG:g} degrees high, {CAMERA_HZ:g} Hz) and /camera/camera/color/camera_info")
_DEPTH = (", with /camera/camera/aligned_depth_to_color/image_raw (16UC1, millimetres, 0 where it has none) and its camera_info, each pair with one stamp")
_NO_CAMERA = "Its camera is switched off in this run."


def about(options: dict) -> str:
    camera, gps = options.get("camera"), options.get("gps", "field")
    return (_LINK + (_LIDAR if options.get("lidar", True) else _NO_LIDAR) + (_GPS.format(sky=_SKIES[gps]) if gps else _NO_GPS)
            + (_NO_CAMERA if camera is False else _CAMERA + (_DEPTH if isinstance(camera, dict) and camera.get("depth") else "") + "."))


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {"ROS 2 (Fast DDS, domain 0)": self.host}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=ETHERNET)
