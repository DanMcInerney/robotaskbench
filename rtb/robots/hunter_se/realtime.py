"""The Hunter SE's computer on the real-time host (docker/hunter_se.Dockerfile). AgileX's `hunter_base_node` and ROS's
`rplidar` and `gnss` are unmodified. RTB's are the `camera` node, in the place of Intel's, and `chassis`
(docker/hunter_se/chassis.cpp), the controller AgileX publishes no source of. canbus.so gives AgileX's node its CAN bus,
which a container can't have without the host's kernel module."""

from __future__ import annotations

from dataclasses import replace

from rtb.hosts.realtime import PICTURES, RELAY_SOCKET, Limits, Mailbox, Realtime, Serial, Unit, login_env
from rtb.kits import drive, realsense_feed, rplidar
from rtb.robots import robot

from . import bus
from .devices import GNSS_PORT, LIDAR_PORT

ROS, AGILEX, RTB = "/opt/ros/jazzy", "/opt/agilex", "/opt/rtb/hunter"  # each built into the base
PLACED = "/opt/rtb/ros"  # robot.yaml's files
USER = "ubuntu"
HOME = f"/home/{USER}"
# a RealSense D455's colour at one of its own rates and sizes, 65 degrees high
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_HZ, CAMERA_FOVY_DEG = 640, 480, 15.0, 65.0


def node(name: str, program: str, parameters: dict, env: dict | None = None) -> Unit:
    """A ROS 2 driver, started flat with the parameters its launch file gives it."""
    given = [word for key, value in parameters.items() for word in ("-p", f"{key}:={value}")]
    return Unit(name, (program, "--ros-args", *given), USER, env=env or {}, cwd=HOME)


CHASSIS = Unit("chassis", (f"{RTB}/chassis", bus.PATH), USER)
BASE = node("hunter_base_node", f"{AGILEX}/lib/hunter_base/hunter_base_node", {
    "use_sim_time": "false", "port_name": "can0", "odom_frame": "odom", "base_frame": "base_link", "odom_topic_name": "odom",
    "simulated_robot": "false", "control_rate": 50, "robot_model": "hunter_se"}, {"LD_PRELOAD": f"{RTB}/canbus.so"})
LIDAR = node("rplidar", f"{ROS}/lib/rplidar_ros/rplidar_composition", {
    "serial_port": LIDAR_PORT, "serial_baudrate": rplidar.BAUD, "frame_id": "laser", "inverted": "false",
    "angle_compensate": "true", "scan_mode": "Standard"})
GNSS = node("gnss", f"{ROS}/lib/ublox_gps/ublox_gps_node", {"device": GNSS_PORT, "frame_id": "gps", "config_on_startup": "false"})
CAMERA = Unit("camera", realsense_feed.argv(PICTURES, PLACED, "/camera/camera", CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FOVY_DEG), USER,
              cwd=HOME)

REALTIME = Realtime(
    "hunter_se", cpus=4, memory="4g", units=(CHASSIS, BASE, LIDAR, GNSS, CAMERA), setup=f". {ROS}/setup.sh && . {AGILEX}/setup.sh",
    nodes=(Mailbox(bus.PATH, bus.GROUP, bus.FRAME, 110_000, bus.SPI_HZ),
           Serial(LIDAR_PORT, "dialout", answers=False), Serial(GNSS_PORT, "dialout", answers=False)),
    env={**login_env(USER),
         "FASTRTPS_DEFAULT_PROFILES_FILE": f"{PLACED}/fastdds.xml"},
    reference_units=(drive.unit(robot("hunter_se").drive, RELAY_SOCKET, USER, HOME),),
    # a solver reaches these over the robot's network with no login, so one's crash on a healthy host is the solver's
    scored_deaths=("hunter_base_node", "rplidar", "gnss"),
    limits=Limits(loop=bus.PATH, loop_hz=75, loop_unit="chassis"), time_band_rel=0.1)


def fitted(lidar: bool, gps: bool) -> Realtime:
    """The robot without the driver of an instrument a case has off."""
    off = {unit.name for unit, on in ((LIDAR, lidar), (GNSS, gps)) if not on}
    return replace(REALTIME, units=tuple(u for u in REALTIME.units if u.name not in off),
                   scored_deaths=tuple(name for name in REALTIME.scored_deaths if name not in off))
