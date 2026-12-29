"""The Stretch 3's Ethernet port, with the solver's computer at the end of the cable, like an owner's laptop on its
base. ROS 2 finds its peers there by multicast on domain 0, so the solver's box is given that network itself."""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import Cable, KitLink

from .camera import GRIPPER, HEAD, LENSES
from .realtime import REALTIME

ROBOT, OWNER = "192.168.77.10", "192.168.77.20"
CABLE = Cable(network="192.168.77.0/24", robot=(ROBOT,), solver=OWNER)

_LINK = (
    "The robot is a Hello Robot Stretch 3 with the Dex Wrist 3 and its gripper, running Hello Robot's own ROS 2 driver (stretch_core's "
    "stretch_driver over stretch_body). Your computer is plugged into its Ethernet port, on the interface in the environment variable "
    "ROBOT_INTERFACE, and ROS 2 finds the robot there as it is, on domain 0. rclpy, the `ros2` command line, Hello "
    "Robot's hello_helpers and control_msgs, whose FollowJointTrajectory the arm's action takes, are installed.\n"
    "- It is homed, stowed and in position mode. Switch with the std_srvs/Trigger services /switch_to_navigation_mode, "
    "/switch_to_position_mode and /switch_to_trajectory_mode. /stop_the_robot stops it, /stow_the_robot folds the arm in, "
    "/home_the_robot homes it again (about half a minute), and /runstop (std_srvs/SetBool) sets and clears its runstop. Of these only "
    "/stop_the_robot acts during a goal of the arm's action: the rest wait for the goal to end, which can take ten seconds.\n"
    "- Driving: geometry_msgs/Twist on /stretch/cmd_vel, linear.x and angular.z, in navigation mode only. A wheel goes 0.3 m/s at the "
    "most and gains or loses 0.12 m/s each second, and the driver stops the base half a second after the last message.\n"
    "- The arm, head, wrist, gripper and exact base moves: control_msgs/action/FollowJointTrajectory on "
    "/stretch_controller/follow_joint_trajectory, with joints joint_lift (0 to 1.1 m), wrist_extension (0 to 0.52 m), joint_wrist_yaw, "
    "joint_wrist_pitch, joint_wrist_roll, joint_head_pan, joint_head_tilt, gripper_aperture (m) or joint_gripper_finger_left (rad), and in "
    "position mode one of translate_mobile_base (m) or rotate_mobile_base (rad), each from where it is. Position mode goes to a goal's "
    "points one after another and ignores their times. Trajectory mode keeps to the times, and needs two points or more, the first where "
    "the joints are. A joint that meets something harder than its limit stops there, and its goal is aborted.\n"
    "- The arm reaches out of the robot's right side: turn the robot's right side to what it is to pick up.\n"
    "- State: /stretch/joint_states, /odom, /battery, /mode, /is_homed, /is_runstopped, /imu_mobile_base, /imu_wrist, /joint_limits, /tf, "
    "and the lidar's /scan (its zero is the robot's back) and /scan_filtered."
)
_CAMERAS = (
    f"\nIts cameras publish by the RealSense node's names: the head's D435i on /camera/color/image_raw (rgb8, {LENSES[HEAD][0]} x {LENSES[HEAD][1]}){{depth}} and "
    f"the gripper's D405 on /gripper_camera/color/image_raw (rgb8, {LENSES[GRIPPER][0]} x {LENSES[GRIPPER][1]}), each with its camera_info and a frame in /tf. The "
    "head's camera is mounted on its side, as on the real robot: the top of the scene is at its picture's left. Point it with "
    "joint_head_pan and joint_head_tilt; at 0, 0 it looks ahead."
)
_DEPTH = ", its depth on /camera/aligned_depth_to_color/image_raw (16UC1, millimetres, 0 where it has none),"


def about(options: dict) -> str:
    camera = options.get("camera")
    if camera is False:
        return _LINK + "\nIts cameras are switched off in this run."
    return _LINK + _CAMERAS.format(depth=_DEPTH if isinstance(camera, dict) and camera.get("depth") else "")


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {"ROS 2, domain 0": ROBOT}


KIT_LINK = KitLink(wire=Wire, about=about, realtime=REALTIME, radio=CABLE.link, cable=CABLE)
