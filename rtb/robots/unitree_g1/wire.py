"""The G1's own link: its wired network, with the solver's computer on it as an owner's laptop is. Unitree's DDS
(CycloneDDS, domain 0) finds its peers by multicast, so the solver's box is given that network itself."""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import Cable, KitLink

from ..unitree_go2.wire import ROS_2
from .realtime import REALTIME

ROBOT, OWNER, COMPANION = "192.168.123.161", "192.168.123.222", "192.168.123.164"
CABLE = Cable(network="192.168.123.0/24", robot=(ROBOT, COMPANION), solver=OWNER)

_LINK = (
    f"The robot is a Unitree G1 EDU (29 joints, mode_machine 5) with Dex3-1 hands. Your computer is on the robot's own wired network, as {OWNER} "
    f"on the interface in the environment variable ROBOT_INTERFACE, with the robot at {ROBOT} (ROBOT_HOST). Unitree's DDS topics are there, domain 0, "
    "for unitree_sdk2, unitree_sdk2_python and ROS 2 alike (ROS 2 names drop the `rt`: rt/lowstate is /lowstate). All three are on your computer, the "
    "two SDKs' examples in /opt/unitree, and unitree_ros2's message packages, unitree_hg, unitree_go and unitree_api. " + ROS_2 + "\n"
    "It stands already, in Unitree's published whole-body controller (unifolm-decoupled-wbt, FSM mode 506). Command it on rt/whole_body_sdk "
    "(ROS 2: /whole_body_sdk, std_msgs/String) with JSON {\"base_cmd\": [vx, vy, wz, yaw, pitch, roll, height], \"arm_q\": [14 angles]}: "
    "m/s and rad/s within 1.0, the torso's yaw within 2.2 rad, its pitch 0 to 1.3 (forward: it doesn't lean back) and its roll within 0.4, the pelvis's height 0.3 to 0.74 m; the arms left then right, each "
    "shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw. A message without both keys is ignored. Repeat it at 10 Hz or more: a second after the last "
    "one the robot stands still and takes its arms back, and it takes them over in 2 s, not at once. "
    "Small commands move its body and not its feet: below about 0.15 m/s it leans, and comes back when they end. To turn on the spot, command 0.9 rad/s "
    "or more: below that, clockwise above all, it may twist 10 to 17 degrees and stay there for as long as you command it. "
    "A turn comes out short by its first half second, so turn by its yaw and not by the clock. "
    "The hands are rt/dex3/{left,right}/cmd and /state (unitree_hg HandCmd_ and HandState_), as in Unitree's g1_dex3_example. "
    "State is rt/lowstate (joints, pelvis IMU), rt/secondary_imu (torso) and rt/odommodestate (position and heading since power-on, from the legs: it "
    "drifts; velocity along the same axes as the position, not the body's). The LocoClient's service answers SetFsmId 1 (damping: it goes limp), 4 (stand) and 506, the getters and SetVelocity. The other modes, "
    "rt/arm_sdk, the arm gestures and the motion switcher are Unitree's closed programs and are not here."
)
_CAMERA = (
    "\nThe head's RealSense D435i looks 47.6 degrees down and publishes on ROS 2, by Intel's names: "
    "/camera/camera/color/image_raw (sensor_msgs/Image, rgb8, 640 x 480) and /camera/camera/color/camera_info"
)
_DEPTH = (", with /camera/camera/aligned_depth_to_color/image_raw (16UC1, millimetres, 0 where it has none) and its camera_info, each pair with one stamp")


def about(options: dict) -> str:
    camera = options.get("camera")
    if camera is False:
        return _LINK + "\nThe head's camera is switched off in this run."
    return _LINK + _CAMERA + (_DEPTH if isinstance(camera, dict) and camera.get("depth") else "") + "."


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {"Unitree DDS, domain 0": ROBOT}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=CABLE.link, cable=CABLE)
