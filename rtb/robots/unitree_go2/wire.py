"""The Go2's own link: its wired network, with the solver's computer on it as an owner's laptop is. Unitree's DDS
(CycloneDDS, domain 0) finds its peers by multicast, so the solver's box is given that network itself."""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import Cable, KitLink

from .realtime import REALTIME

ROBOT, OWNER = "192.168.123.161", "192.168.123.222"
CABLE = Cable(network="192.168.123.0/24", robot=(ROBOT,), solver=OWNER)
# The G1's too. Fast DDS refuses a state message longer than its ROS 2 definition, as Unitree's sport state is
ROS_2 = ("For ROS 2, set RMW_IMPLEMENTATION=rmw_cyclonedds_cpp and name ROBOT_INTERFACE in CYCLONEDDS_URI, as Unitree's setup.sh does: "
         "Fast DDS, the default here, drops some of Unitree's messages. All of this is on CycloneDDS 0.10, as the robot is. A newer one's "
         "messages about its types can crash the robot's programs.")

_LINK = (
    f"The robot is a Unitree Go2 EDU. Your computer is on the robot's own wired network, as {OWNER} on the interface in the "
    f"environment variable ROBOT_INTERFACE, with the robot at {ROBOT} (ROBOT_HOST). Unitree's DDS services and topics are there, domain 0, for "
    "unitree_sdk2, unitree_sdk2_python and ROS 2 alike. All three are on your computer, the two SDKs' examples in /opt/unitree. ROS 2 names drop the `rt`: rt/sportmodestate is /sportmodestate, and a service's request "
    "topic is /api/sport/request. unitree_ros2's message packages, unitree_go and unitree_api, are installed. " + ROS_2 + "\n"
    "It stands already, balancing. The \"sport\" service (SportClient) moves it: Move(vx, vy, vyaw) in m/s and rad/s holds for a second, "
    "so send it again within that; StopMove, BalanceStand, StandUp, StandDown, RecoveryStand, Sit, RiseSit, Euler and Damp are there too. This one walks "
    "up to 1.2 m/s ahead, 0.85 back, 0.6 to a side and 2 rad/s round, and over a step or an edge of about 10 cm, where it slows down by itself and now and then falls. After StandUp its joints are locked until BalanceStand. The flips, the dances, "
    "the other gaits, Pose and SpeedLevel return 3203, and a call it can't do from the state it is in returns 4205.\n"
    "State is rt/sportmodestate (mode; position since power-on, from the legs and the IMU: it drifts, its height by a metre or more over a long "
    "walk, where body_height stays the body's height over its feet; velocity along the body) and rt/lowstate (joints, "
    "IMU, foot force). For the motors themselves, release the sport mode with "
    "the \"motion_switcher\" service (MotionSwitcherClient) and send rt/lowcmd, as Unitree's go2_stand_example does. Obstacle avoidance, the maps, the "
    "voice and the robot_state service are Unitree's closed programs and are not here."
)
_LIDAR = ("\nThe lidar under its head is rt/utlidar/cloud (sensor_msgs PointCloud2, frame utlidar_lidar, at x 0.289, z -0.047 m in the body, "
          "pitched 2.878 rad), about 15 clouds a second. rt/utlidar/switch turns it \"OFF\" and \"ON\".")
_CAMERA = ("\nThe front camera is the \"videohub\" service (VideoClient): GetImageSample returns its newest picture, a JPEG of 1280 x 720, about 90 "
           "degrees across and 59 high, looking straight ahead from x 0.33, z 0.04 m in the body.")


def about(options: dict) -> str:
    return _LINK + ("\nIts lidar gives nothing in this run." if options.get("lidar") is False else _LIDAR) + (
        "\nThe front camera is switched off in this run." if options.get("camera") is False else _CAMERA)


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {"Unitree DDS, domain 0": ROBOT}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=CABLE.link, cable=CABLE)
