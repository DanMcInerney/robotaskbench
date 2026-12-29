"""ALOHA's own link: a login to the PC its arms and cameras are plugged into, at the address in `ROBOT_HOST`."""

from __future__ import annotations

from rtb.kits import lerobot_pc
from rtb.kits.wire import WIFI, KitLink

from . import camera
from .realtime import BUSES, REALTIME, USER

SNAPSHOT = f"""ssh {USER}@$ROBOT_HOST 'python3 -c "
import sys, cv2, rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
rclpy.init()
node = rclpy.create_node(\\"snapshot\\")
def show(picture):
    sys.stdout.buffer.write(cv2.imencode(\\".jpg\\", CvBridge().imgmsg_to_cv2(picture, \\"bgr8\\"))[1].tobytes())
    raise SystemExit
node.create_subscription(Image, \\"/cam_high/camera/color/image_rect_raw\\", show, 1)
rclpy.spin(node)"' > frame.jpg"""
_LINK = (
    f"ALOHA is on your network at the address in the environment variable ROBOT_HOST: the PC its arms and cameras are plugged "
    f"into. Log in with `ssh {USER}@$ROBOT_HOST`, a shell on that PC: your ssh already has this episode's key and the PC's host "
    f"key. `{USER}` has `sudo`. ROS 2 Jazzy, Interbotix's workspace (~/interbotix_ws, with its xs_sdk driver, its Python API "
    "`interbotix_xs_modules` and the `aloha` package) are installed, and every shell there has them set up. "
    "`ros2 launch aloha aloha_bringup.launch.py` is running already, as Interbotix's guide starts it: a driver for each arm, "
    "`follower_left`, `follower_right`, `leader_left` and `leader_right`, and the cameras. ROS 2 runs on that PC: run your "
    "programs there.\n"
    "The followers, ViperX 300 S arms, are the two arms at the table. Their torque is on and they hold the folded pose they "
    "lay in. In Python on the PC, as ALOHA's own scripts do: "
    "`from interbotix_common_modules.common_robot.robot import create_interbotix_global_node, robot_startup, robot_shutdown`; "
    "`from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS`; "
    "`from aloha.robot_utils import setup_follower_bot, move_arms, move_grippers`; `node = create_interbotix_global_node('aloha')`; "
    "`bot = InterbotixManipulatorXS(robot_model='vx300s', robot_name='follower_left', node=node, iterative_update_fk=False)`; "
    "`robot_startup(node)`; `setup_follower_bot(bot)`, which puts the gripper in the mode ALOHA uses. Then "
    "`bot.arm.set_joint_positions([waist, shoulder, elbow, forearm_roll, wrist_angle, wrist_rotate], blocking=False)` in "
    "radians, and the gripper by a `JointSingleCommand(name='gripper', cmd=...)` on `bot.gripper.core.pub_single`, 0.6197 "
    "shut and 1.6214 open (aloha.constants). An arm goes to a new target at once, at full speed: send a path in small steps, as "
    "`move_arms` does at 50 a second. Joint angles, speeds and efforts come 100 times a second on /<arm>/joint_states. A servo "
    "that is overloaded for too long turns its torque off until it is rebooted (/<arm>/reboot_motors), and nothing logs it: its "
    "Hardware_Error_Status, which /<arm>/get_motor_registers reads, is then not 0.\n"
    "Each arm stands on a plate 2 cm thick, so its shoulder is 0.147 m over the table where the URDF alone gives 0.127, and its "
    "fingers end about 0.21 m from the wrist's axis, past the URDF's ee_gripper_link.\n"
    "The leaders, the arms a person moves to steer the followers, stand by and never move here: nobody is at them. "
    f"The servos' buses are {', '.join(BUSES.values())}. ")


def _cameras(hz: float) -> str:
    return (
        f"The four cameras, {', '.join(camera.NAMES)}, are RealSense D405s: colour, {camera.WIDTH} x {camera.HEIGHT}, "
        f"{hz:g} pictures a second, on /<camera>/camera/color/image_rect_raw with its camera_info beside it. They have no "
        "depth here, as in ALOHA's own settings. Their nodes stand in for Intel's: the pictures and camera_info are all they give. "
        "A program that keeps its node open gets the next picture at once; a new node takes 2 to 4 s to find its topic. "
        f"One picture, from your own computer:\n{SNAPSHOT}\n")


_NO_CAMERAS = "The cameras are switched off in this run: their topics are there and carry nothing. "


def about(options: dict) -> str:
    from rtb.robots import sheet_for
    from rtb.render.optics import served_hz

    hz = served_hz(options.get("camera"), sheet_for("aloha").cameras[0])
    return _LINK + (_NO_CAMERAS if hz is None else _cameras(hz))


KIT_LINK = KitLink(wire=lerobot_pc.Wire, about=about, realtime=REALTIME, radio=WIFI)
