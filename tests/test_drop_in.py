"""Programs the robots' makers published run on RTB's robots unedited but for their connection settings (drop_in.py).
Each test's text says what isn't as the maker's own page has it, and why."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import replace
from pathlib import Path

import drop_in
import lerobot_stack as stack
import numpy as np
import pytest
from drop_in import Built, Program
from so101_follower import OBSERVED

from rtb.core.case import load_case
from rtb.core.root import REPO
from rtb.hosts import docker_cli, gpus
from rtb.install import images as built
from rtb.robots.b601 import realtime as b601_pc
from rtb.robots.b601.arm import Arm
from rtb.robots.b601.body import JOINTS
from rtb.robots.so101 import realtime as so101_pc
from rtb.robots.unitree_g1 import realtime as g1
from rtb.trial import trial as seal

DOCS = "https://github.com/huggingface/lerobot/blob/v0.6.1/docs/source"
MIDDLE, STOP = r"middle of its range of motion and press ENTER", r"Press ENTER to stop"
FIND_PORT = Program(
    "lerobot/cheat-sheet-find-port.sh", f"{DOCS}/cheat-sheet.mdx",
    "710be134c32832c6b774f76e4ca93c3f499cc804a489e9843b4582aad2d5f081",
    answers=((r"press Enter when done", "\n"),))
CALIBRATE_ANEW = Program(
    "lerobot/cheat-sheet-calibrate.sh", f"{DOCS}/cheat-sheet.mdx",
    "92fabf981ab368137dd1b376366c959107ecbd2c473b1afb1ad152001c9337f7",
    settings={"port": so101_pc.BUS_PORT, "id": so101_pc.ROBOT_ID},
    answers=((r"Press ENTER to use provided calibration file", "c\n"), (MIDDLE, "\n"), (STOP, "\n")))
CALIBRATE_FROM_FILE = Program(
    "lerobot/so101-calibrate.py", f"{DOCS}/so101.mdx",
    "998b2b94d2522a7078959cdd35c145a57c4e1bd8532bfea3dea5acafd804aa64",
    settings={"port": so101_pc.BUS_PORT, "id": so101_pc.ROBOT_ID},
    answers=((r"Press ENTER to use provided calibration file", "\n"),))
LEROBOT = [FIND_PORT, CALIBRATE_ANEW, CALIBRATE_FROM_FILE]

# Between the maker's programs, LeRobot's own classes say what the servos hold and how the follower refuses.
CONFIG = f'port="{so101_pc.BUS_PORT}", id="{so101_pc.ROBOT_ID}"'
LOOK = f"""
import json
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
arm = SO101Follower(SO101FollowerConfig({CONFIG}))
arm.bus.connect()
print("CALIBRATED", arm.is_calibrated, flush=True)
arm.bus.disconnect()
"""
FOLLOW = f"""
import json
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
arm = SO101Follower(SO101FollowerConfig({CONFIG}, max_relative_target=5.0))
arm.connect()
first = arm.get_observation()
print("FIRST", json.dumps(first), flush=True)
sent = arm.send_action({{**first, "elbow_flex.pos": first["elbow_flex.pos"] - 60.0}})
print("SENT", json.dumps(float(sent["elbow_flex.pos"])), flush=True)
arm.disconnect()
seven = {{**arm.bus.motors, "seventh": Motor(7, "sts3215", MotorNormMode.DEGREES)}}
FeetechMotorsBus(port="{so101_pc.BUS_PORT}", motors=seven).connect()
"""

B601_DOCS = "https://github.com/huggingface/lerobot/blob/v0.7.0/docs/source"
B601_FIND_PORT = replace(FIND_PORT, source=f"{B601_DOCS}/rebot_b601.mdx", answers=())  # the same line
B601_CALIBRATE = Program(
    "lerobot/rebot-b601-calibrate.sh", f"{B601_DOCS}/rebot_b601.mdx",
    "3454a05409e5c17a233ab163093f82d80cc001bba8fed91241da57a1cb22759f",
    settings={"port": b601_pc.BUS_PORT, "id": b601_pc.ROBOT_ID},
    answers=((r"Press ENTER to use provided calibration file", "\n"),))
B601_CALIBRATE_ANEW = replace(B601_CALIBRATE, step="calibrate_anew", answers=(
    (r"Press ENTER to use provided calibration file", "c\n"), (r"Press ENTER when ready", "\n")))
REALSENSE = Program(
    "lerobot/cameras-realsense.py", f"{B601_DOCS}/cameras.mdx",
    "50822bbbeac2698d3b0f7aa104a465f08acb2acbab6f3a1d7e9e530beac45a68",
    settings={"serial_number_or_name": b601_pc.CAMERA_SERIAL})
FIND_CAMERAS = Built("find_cameras", "cd /tmp && lerobot-find-cameras realsense")

B601_ARM = f"""
import json, subprocess, sys, time
from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
from lerobot.robots.rebot_b601_follower import RebotB601Follower, RebotB601FollowerRobotConfig
def d405(**asked):
    return RealSenseCameraConfig(**{{"serial_number_or_name": "{b601_pc.CAMERA_SERIAL}", "width": 640, "height": 480,
                                    "fps": 30, "use_depth": True, **asked}})
def follower(**cameras):
    return RebotB601Follower(RebotB601FollowerRobotConfig(port="{b601_pc.BUS_PORT}", id="{b601_pc.ROBOT_ID}", cameras=cameras))
"""
B601_LOOK = B601_ARM + """
arm = follower()
print("FILE", json.dumps(json.load(open(arm.calibration_fpath))), flush=True)
arm.connect()
print("JOINTS", json.dumps(arm.get_observation()), flush=True)
arm.disconnect()
"""
# The arm over the red block, then one observation of it: a point of depth each 16 pixels, and the block's, by its colour
B601_SEE = B601_ARM + """
import numpy as np, pyrealsense2 as rs
if len(sys.argv) > 1:  # the second program
    camera = RealSenseCamera(d405())
    camera.connect()
    print("held", flush=True)
    time.sleep(60)
arm = follower(wrist=d405())
arm.connect()
first = {k: v for k, v in arm.get_observation().items() if k.endswith(".pos")}
goal = {**first, "shoulder_lift.pos": -61.0, "elbow_flex.pos": -47.0, "wrist_flex.pos": 22.0, "gripper.pos": -200.0}
def go(start, end):
    begun = time.monotonic()
    while (t := time.monotonic() - begun) < 4.5:
        arm.send_action({k: v + min(1.0, t / 2.5) * (end[k] - v) for k, v in start.items()})
        arm.get_observation()
        time.sleep(1 / 30)
go(first, goal)
seen = arm.get_observation()
rgb, depth = seen.pop("wrist"), seen.pop("wrist_depth")
streams = arm.cameras["wrist"].rs_profile
lens = streams.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
r, g, b = np.moveaxis(rgb.astype(int), -1, 0)
v, u = np.nonzero((r > 40) & (r > 3 * g) & (r > 3 * b))
print("SEEN", json.dumps({
    "joints": seen, "colour": [rgb.shape, str(rgb.dtype)], "shape": [depth.shape, str(depth.dtype)],
    "lens": [lens.fx, lens.fy, lens.ppx, lens.ppy], "unit": streams.get_device().first_depth_sensor().get_depth_scale(),
    "depth": depth[::16, ::16, 0].tolist(), "red": np.stack([u, v, depth[v, u, 0]], 1)[::20].tolist()}), flush=True)
go(goal, first)  # a motor that is enabled again goes to its last goal: where it lies
arm.disconnect()

def refused(name, **asked):
    try:
        RealSenseCamera(d405(**asked)).connect()
        print("REFUSED", name, "no", flush=True)
    except ConnectionError as e:
        print("REFUSED", name, repr(e.__cause__), flush=True)
def reads(name):
    with RealSenseCamera(d405()) as camera:
        print("READS", name, camera.read().shape, camera.read_depth().shape, flush=True)
refused("size", width=848)
refused("rate", fps=90)
refused("serial", serial_number_or_name="233522074606")
reads("again")
holder = subprocess.Popen([sys.executable, sys.argv[0], "hold"], stdout=subprocess.PIPE)
holder.stdout.readline()
refused("second")
holder.kill()
holder.wait()
reads("killed")
"""

# Every one of these prints "udpin://0.0.0.0:14540" as the address of PX4's simulator. A drone that is reached at an
# address of its own is "udpout://<remote_ip>:<port>", as their own help says.
DRONE = "udpout://$ROBOT_HOST:14550"
EXAMPLES = "https://github.com/mavlink/MAVSDK/blob/v4.5.0/py/mavsdk/examples"


def example(name, sha256, args="", **kw):
    settings = {} if args else {"url": DRONE}
    return Program(f"mavsdk/{name}.py", f"{EXAMPLES}/{name}.py", sha256, settings=settings,
                   args=f"{DRONE} {args}".rstrip() if args else "", **kw)


def params(step, args, **kw):
    return example("params", "bc3965ab2d53a2d6c95ad9c257cd44e000220274b1a59594d062c873a269b0e4", args, step=step, **kw)


# Offboard, by MAVSDK's own classes: refused with no setpoint sent, then a program that dies with the drone in the air.
OFFBOARD = """
import os, sys, time
from mavsdk import Mavsdk, Configuration, ComponentType
from mavsdk.plugins.action import Action
from mavsdk.plugins.offboard import Offboard, VelocityNedYaw
from mavsdk.plugins.telemetry import FlightMode, Telemetry
def connect():
    sdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    sdk.add_any_connection("udpout://" + os.environ["ROBOT_HOST"] + ":14550")
    drone = sdk.first_autopilot(10)
    return sdk, Action(drone), Offboard(drone), Telemetry(drone)
if len(sys.argv) > 1:
    sdk, action, offboard, telemetry = connect()
    try:
        offboard.start()
    except Exception as e:
        print("WITHOUT-SETPOINT", e, flush=True)
    offboard.set_velocity_ned(VelocityNedYaw(0., 0., 0., 0.))
    time.sleep(1.5)
    offboard.start()
    action.arm()
    offboard.set_velocity_ned(VelocityNedYaw(0., 0., -1., 0.))
    time.sleep(6)
    offboard.set_velocity_ned(VelocityNedYaw(1., 0., 0., 0.))
    time.sleep(2)
    print("DIES-IN", FlightMode(telemetry.flight_mode()).name, telemetry.in_air(), flush=True)
    os._exit(0)
os.system(sys.executable + " " + sys.argv[0] + " fly")
sdk, action, offboard, telemetry = connect()
time.sleep(2)
print("LEFT-IN", FlightMode(telemetry.flight_mode()).name, flush=True)
end = time.monotonic() + 30
while telemetry.armed() and time.monotonic() < end:
    time.sleep(.5)
print("DOWN", telemetry.armed(), telemetry.in_air(), flush=True)
"""
SET_RETURN = params("set", "set RTL_RETURN_ALT 15.5")
PARAMETERS = [params("get_default", "get RTL_RETURN_ALT"), params("set_simulators", "set SIM_BAT_DRAIN 1"),
              params("get_all", "get_all"), SET_RETURN, params("get_after", "get RTL_RETURN_ALT")]
FLIGHTS = [example("takeoff_and_land", "726e2cb272ddb56842e50e6d3872b96ac28f6c6faca80617568133c4cbd22fc4"),
           example("telemetry", "d6d31e418d4390691b6c6d126692bbd768d15606270621b5e928cc84f3611121")]
MISSION = Program("mavsdk/mission.py", f"{EXAMPLES}/mission.py",
                  "bbbc01b006ebc0381d007a705a0190dc93164cb9b0592e1871c60124f6bc4af2", args=DRONE, limit_s=200.0)
MAVSDK = [*PARAMETERS, *FLIGHTS, MISSION]


TUTORIALS = ("https://github.com/hello-robot/stretch_tutorials/blob/2b5656f41031c5b9d518b90c1cd9dcb0689fbca3/"
             "stretch_ros_tutorials")
TRIGGER = "ros2 service call /{} std_srvs/srv/Trigger"
STRETCH_JOINTS = "ros2 topic echo --once /stretch/joint_states"
# The tutorials are older than the wrist's pitch. As the robot is stowed its gripper points down, and at the lift's 0.2 m that
# stow_command.py asks for it would press on the base
STRETCH_WRIST = ("ros2 action send_goal /stretch_controller/follow_joint_trajectory control_msgs/action/FollowJointTrajectory "
                 "'{trajectory: {joint_names: [joint_wrist_pitch], points: [{positions: [-0.4]}]}}'")
HELLO_ROBOT = [Program(f"hello_robot/{name}.py", f"{TUTORIALS}/{name}.py", sha256, stop_s=stop_s) for name, sha256, stop_s in (
    ("multipoint_command", "ba4c3700a0bc4b10ae12fac78d4ca1bd30f50b1ba1d62c8bb947f8e084928e80", 24.0),
    ("stow_command", "4f065863a5ad8cb2b3a8770b41a051625c96461ee90f7a37f39e0768295a75c6", 8.0),
    ("move", "01dc97fb221c61857201d4e8ee0e8270a2e46999ca5933eb9a89c1a94293cea0", 7.0))]
STRETCH_RULES = """
import json, math, os, time
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Twist
from hello_helpers.hello_misc import HelloNode
from nav_msgs.msg import Odometry
from std_srvs.srv import SetBool
from trajectory_msgs.msg import JointTrajectoryPoint
node = HelloNode.quick_create("rules")
odom = []
node.create_subscription(Odometry, "/odom", lambda msg: odom.append(msg.pose.pose.position), 10)
velocity, runstop = node.create_publisher(Twist, "/stretch/cmd_vel", 1), node.create_client(SetBool, "/runstop")
def until(done):
    end = time.monotonic() + 10
    while not done():
        assert time.monotonic() < end
        time.sleep(0.02)
def reach(**pose):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names, goal.trajectory.points = list(pose), [JointTrajectoryPoint(positions=list(pose.values()))]
    sent = node.trajectory_client.send_goal_async(goal)
    until(sent.done)
    ended = sent.result().get_result_async()
    until(ended.done)
    return ended.result().result.error_code, ended.result().result.error_string
def lift():
    return node.joint_state.position[node.joint_state.name.index("joint_lift")]
def drive(speed, seconds):
    start, end = odom[-1], time.monotonic() + seconds
    while time.monotonic() < end:
        velocity.publish(Twist(linear=Twist().linear.__class__(x=speed)))
        time.sleep(0.05)
    return math.dist((start.x, start.y), (odom[-1].x, odom[-1].y))
def says(name, *what):
    print(name, json.dumps(what), flush=True)
def set_runstop(on):
    asked = runstop.call_async(SetBool.Request(data=on))
    until(asked.done)
until(lambda: odom and node.joint_state.position)
says("NAVIGATION-BASE-GOAL", *reach(translate_mobile_base=0.1))
says("DROVE", drive(0.3, 3.0))
start = time.monotonic()
places = [odom[-1]]
while len(places) < 10 or math.dist((places[-1].x, places[-1].y), (places[-10].x, places[-10].y)) > 0.001:
    assert time.monotonic() - start < 8
    time.sleep(0.1)
    places.append(odom[-1])
says("COASTED", time.monotonic() - start - 1.0, math.dist((places[0].x, places[0].y), (places[-1].x, places[-1].y)))
node.switch_to_position_mode()
until(lambda: node.mode.data == "position")
says("POSITION-VELOCITY", drive(0.3, 1.5))
says("RAISED", *reach(joint_lift=0.5), lift())
reach(joint_wrist_yaw=0.0, joint_wrist_pitch=-1.57, wrist_extension=0.2)
says("PRESSED", *reach(joint_lift=0.0), lift())
reach(joint_lift=0.3)  # the driver aborts goals until its next reading of the boards says the contact is over
time.sleep(1)
says("LIFTED", *reach(joint_lift=0.5), lift())
set_runstop(True)  # with no goal running: asked for during one, the driver waits for its end
says("RUNSTOPPED", *reach(joint_lift=0.9), lift())
set_runstop(False)
time.sleep(1)  # and falls back into the runstop until its next reading says that is
says("CLEARED", *reach(joint_lift=0.6), lift())
os._exit(0)  # past its spinning thread
"""
STRETCH_SEE = """
import json, time
import numpy as np, rclpy, tf2_ros
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
rclpy.init()
node = rclpy.create_node("see")
frames, got = tf2_ros.Buffer(), {}
listener = tf2_ros.TransformListener(frames, node)
for camera, topic, kind in (("camera", "color/image_raw", Image), ("camera", "aligned_depth_to_color/image_raw", Image),
                            ("camera", "color/camera_info", CameraInfo), ("gripper_camera", "color/image_raw", Image)):
    node.create_subscription(kind, f"/{camera}/{topic}", lambda msg, name=f"{camera}/{topic}": got.setdefault(name, msg), 5)
end = time.monotonic() + 20
while len(got) < 4 or not frames.can_transform("base_link", got["camera/color/image_raw"].header.frame_id, Time()):
    assert time.monotonic() < end, list(got)
    rclpy.spin_once(node, timeout_sec=0.1)
colour, depth, lens, hand = (got[n] for n in ("camera/color/image_raw", "camera/aligned_depth_to_color/image_raw",
                                              "camera/color/camera_info", "gripper_camera/color/image_raw"))
print("SIZES", json.dumps([[m.height, m.width, m.encoding] for m in (colour, depth, hand)]))
z = np.frombuffer(bytes(depth.data), np.uint16).reshape(depth.height, depth.width) / 1000.0
v, u = np.nonzero(z)
z, (fx, _, cx, _, fy, cy, *_) = z[v, u], lens.k
at = frames.lookup_transform("base_link", depth.header.frame_id, Time()).transform
q, w = np.array([at.rotation.x, at.rotation.y, at.rotation.z]), at.rotation.w
seen = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], 1)
points = seen + 2 * np.cross(q, np.cross(q, seen) + w * seen) + [at.translation.x, at.translation.y, at.translation.z]
floor = points[(np.abs(points[:, 2]) < 0.2) & (np.hypot(points[:, 0], points[:, 1]) < 3.0)]
print("FLOOR", json.dumps([len(floor), *np.percentile(floor[:, 2], (10, 50, 90)).tolist(), float(points[:, 2].min())]))
"""


# ALOHA's own program and Interbotix's for two arms, given ALOHA's two followers
INTERBOTIX = "https://github.com/Interbotix"
FOLLOWERS = ("follower_left", "follower_right")
SLEEP = Program(
    "interbotix/sleep.py", f"{INTERBOTIX}/aloha/blob/4fa6b2c4428f5334441a7bee5ab2b2e8071cff93/scripts/sleep.py",
    "b9ecb01d90e64870699dd39c562bd4a65bb699e069ec5ed7ce3ae67da288c26a", step="sleep")
DUAL = Program(
    "interbotix/xsarm_dual.py", f"{INTERBOTIX}/interbotix_ros_manipulators/blob/01c557d65f781697c3a05bffebafbd3404e03eab/"
    "interbotix_ros_xsarms/examples/interbotix_xsarm_dual/demos/xsarm_dual.py",
    "507a3d997b5e614152f9fde20689a41fbacc6bd3bb847e4d6003cceb5b9c33e8",
    settings={"robot_model": ("vx300s", "vx300s"), "robot_name": FOLLOWERS}, step="dual")
ALOHA = [SLEEP, DUAL]

# Before and after Interbotix's, its API and ALOHA's functions on the followers: `say` prints an arm's six joints and its gripper
FOLLOWER = """
import json, time
from aloha.constants import START_ARM_POSE
from aloha.robot_utils import torque_off, torque_on
from interbotix_common_modules.common_robot.robot import create_interbotix_global_node, robot_shutdown, robot_startup
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
node = create_interbotix_global_node("gate")
bots = [InterbotixManipulatorXS(robot_model="vx300s", robot_name=name, node=node, iterative_update_fk=False)
        for name in ("follower_left", "follower_right")]
robot_startup(node)
bot, home = bots[0], list(START_ARM_POSE[:6])
core, arm = bot.core, bot.arm
def say(head, wait=0.0, of=bot):
    time.sleep(wait)
    print(head, json.dumps([round(q, 3) for q in of.core.joint_states.position[:7]]), flush=True)
def profile(of, kind):
    of.core.robot_set_operating_modes("group", "arm", "position", profile_type=kind, profile_velocity=0, profile_acceleration=0)
"""
MODES = FOLLOWER + """
profile(bot, "time")
say("ASLEEP", 0.5)
print("REFUSED", json.dumps(arm.set_joint_positions([0.0, -0.96, 2.5, 0.0, -0.3, 0.0])), flush=True)
say("STILL", 0.5)
arm.set_joint_positions(home, moving_time=2.0)
say("HOME", 0.5)
torque_off(bot)
say("LIMP", 1.5)
torque_on(bot)
say("CAUGHT", 0.5)
say("HELD", 1.5)
arm.set_joint_positions(home, moving_time=2.0)
core.robot_set_operating_modes("single", "waist", "velocity")
core.robot_write_joint_command("waist", 0.3)
time.sleep(1.0)
core.robot_write_joint_command("waist", 0.0)
say("TURNED", 0.5)
core.robot_set_operating_modes("single", "gripper", "pwm")
core.robot_write_joint_command("gripper", 250.0)
say("OPENED", 1.0)
core.robot_write_joint_command("gripper", -250.0)
say("SHUT", 1.0)
core.robot_write_joint_command("gripper", 0.0)
core.robot_set_operating_modes("single", "gripper", "linear_position", profile_type="velocity", profile_velocity=0,
                               profile_acceleration=0)
profile(bot, "time")
arm.set_joint_positions(home, moving_time=2.0)
say("BACK", 0.5)
profile(bot, "velocity")
robot_shutdown(node)
"""
FAULT = FOLLOWER + """
def reboot(of):
    of.core.robot_reboot_motors("group", "arm", enable=True, smart_reboot=True)
    time.sleep(1.0)
def errors():
    return list(core.robot_get_motor_registers("group", "arm", "Hardware_Error_Status"))
for b in bots:  # the hands may have met for long enough
    reboot(b)
profile(bot, "time")
arm.set_joint_positions(home, moving_time=2.0)
print("BEFORE", json.dumps(errors()), flush=True)
arm.set_joint_positions([0.0, 0.7, 0.9, 0.0, 0.2, 0.0], moving_time=2.0)
time.sleep(3.0)
print("DURING", json.dumps(errors()), flush=True)
say("PUSHED")
arm.set_joint_positions(home, moving_time=2.0)
say("DEAF", 0.5)
reboot(bot)
print("AFTER", json.dumps(errors()), flush=True)
profile(bot, "time")
arm.set_joint_positions(home, moving_time=2.0)
say("RISEN", 0.5)
profile(bot, "velocity")
robot_shutdown(node)
"""


HUNTER_ROS2 = "2c932a8d4517e9c91760d0b581b071b3a724838b"
DRIVE = Program("agilex/drive.sh", f"https://github.com/agilexrobotics/hunter_ros2/blob/{HUNTER_ROS2}/README.md",
                "b6cad6929036418f22ef5f5e936de4bc3e310ea69bb159356dfc42a734b7f23b")
CHASSIS = """
import json, math, time
import rclpy
from geometry_msgs.msg import Twist
from hunter_msgs.msg import HunterStatus
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan, NavSatFix
rclpy.init()
node, seen = rclpy.create_node("owner"), {}
for topic, kind in (("/hunter_status", HunterStatus), ("/odom", Odometry), ("/scan", LaserScan), ("/fix", NavSatFix),
                    ("/camera/camera/color/image_raw", Image), ("/camera/camera/aligned_depth_to_color/image_raw", Image)):
    node.create_subscription(kind, topic, lambda m, topic=topic: seen.update({topic: m}), 10)
pub = node.create_publisher(Twist, "/cmd_vel", 10)
end = time.monotonic() + 20
while (len(seen) < 6 or not pub.get_subscription_count()) and time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=.1)
def after(name, seconds, *sent):
    end, last = time.monotonic() + seconds, 0
    while time.monotonic() < end:
        if sent and time.monotonic() > last + .1:
            last, msg = time.monotonic(), Twist()
            msg.linear.x, msg.angular.z = sent
            pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=.02)
    s = seen["/hunter_status"]
    print(name, json.dumps({"mode": s.control_mode, "error": s.error_code, "v": s.linear_velocity, "steer": s.steering_angle,
                            "volts": s.battery_voltage}), flush=True)
after("SILENT", 1.)
after("TOO-FAST", 3., 4., 0.)
after("LOST", 1.5)
after("AGAIN", 1.5, .5, .4)
after("ON-THE-SPOT", 1.5, 0., .5)
after("BACK", 1.5, -.5, .4)
after("STOP", 1., 0., 0.)
scan, fix, color, depth = (seen[t] for t in ("/scan", "/fix", "/camera/camera/color/image_raw", "/camera/camera/aligned_depth_to_color/image_raw"))
print("SENSORS", json.dumps({"scan": [scan.header.frame_id, len(scan.ranges), sum(map(math.isfinite, scan.ranges))],
    "fix": [fix.header.frame_id, fix.status.status, round(fix.latitude, 1), round(fix.longitude, 1)],
    "pictures": [[m.encoding, m.width, m.height] for m in (color, depth)]}), flush=True)
print("TOPICS", json.dumps(sorted(name for name, _ in node.get_topic_names_and_types())), flush=True)
"""


@pytest.mark.parametrize("program", [*LEROBOT, B601_CALIBRATE, REALSENSE, *MAVSDK, DRIVE, *ALOHA, *HELLO_ROBOT], ids=lambda p: p.name)
def test_a_makers_program_is_the_makers_text_but_for_its_connection_settings(program):
    before, after = program.text(), program.configured()
    changed = [(a, b) for a, b in zip(before.splitlines(), after.splitlines(), strict=True) if a != b]
    assert len(changed) <= sum(1 if isinstance(v, str) else len(v) for v in program.settings.values())
    kept = r'\w+://[^"]+' if "url" in program.settings else r"=\S+"
    assert all(re.search(kept, a) and re.sub(kept, "", a) == re.sub(kept, "", b) for a, b in changed)


def test_the_gate_refuses_an_edited_program_and_a_setting_that_is_no_connection(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="not a connection setting"):
        Program(CALIBRATE_ANEW.file, "", CALIBRATE_ANEW.sha256, settings={"type": "lekiwi"}).configured()
    monkeypatch.setattr(drop_in, "PROGRAMS", tmp_path)
    (tmp_path / "edited.py").write_text("follower.connect(calibrate=True)\n")
    with pytest.raises(ValueError, match="not the maker's text"):
        Program("edited.py", "", CALIBRATE_FROM_FILE.sha256).configured()


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")


def ran(tmp_path, robot, steps, *, user=None, activate="true", **trial) -> tuple[dict[str, str], dict[str, int], Path]:
    """The steps, one after another in a trial that counted, each to its own end and with every prompt answered: what
    each said and the exit codes that aren't 0, by the step's name, and the trial's folder."""
    if robot in built.ROBOTS:  # the X500 has no computer of its own, so no image
        seal.build(robot)
    text, _, run = stack.counted_episode(tmp_path, robot, drop_in.operator(user, activate, steps), **trial)
    out = drop_in.outcomes(text)
    assert list(out) == [s[0] if isinstance(s, tuple) else s.name for s in steps], text[-3000:]
    assert not [n for n, r in out.items() if r["unanswered"] or r["timed_out"]], out
    return {n: r["said"].replace("\r", "") for n, r in out.items()}, {n: r["exit"] for n, r in out.items() if r["exit"]}, run


def written(tmp_path, case) -> Path:
    path = tmp_path / "case.yaml"
    path.write_text(case.model_dump_json(exclude_none=True, exclude={"part"}), encoding="utf-8")
    return path


def robot_poses(run) -> list[tuple]:
    """The robot's (t, x, y, z, yaw) through the run."""
    rows = map(json.loads, (run / "world" / "poses.jsonl").read_text().splitlines())
    return [(row["t"], *row["robot"]) for row in rows if "robot" in row]


@pytest.mark.manual
@pytest.mark.stack
def test_lerobots_documented_programs_run_on_the_so101(images, tmp_path):
    """LeRobot 0.6.1's port finder and both ways it shows to calibrate a follower arm, from a login on the arm's PC.
    They refuse as at a real arm: with the cable left in, no port is found; with the joints left where they lie, there
    is no range to record. That refusal leaves new homing offsets in the servos, so the arm is out of calibration until
    the second program writes the file's back. Replay, record and teleoperate need LeRobot's dataset extra, which the PC
    lacks."""
    steps = [("power_on.py", LOOK), FIND_PORT, CALIBRATE_ANEW, ("after_refusal.py", LOOK), CALIBRATE_FROM_FILE,
             ("restored.py", LOOK), ("follow.py", FOLLOW)]
    said, failed, _ = ran(tmp_path, "so101", steps, user=so101_pc.USER,
                          activate=f". {so101_pc.LEROBOT.removesuffix('/python')}/activate")
    assert set(failed) == {FIND_PORT.name, CALIBRATE_ANEW.name, "follow.py"}, {n: said[n][-1500:] for n in failed}
    assert so101_pc.BUS_PORT in said[FIND_PORT.name] and "No difference was found" in said[FIND_PORT.name], said[FIND_PORT.name]
    assert "Some motors have the same min and max values" in said[CALIBRATE_ANEW.name], said[CALIBRATE_ANEW.name]
    held = {n: stack.said(said[n], "CALIBRATED") for n in ("power_on.py", "after_refusal.py", "restored.py")}
    assert held == {"power_on.py": "True", "after_refusal.py": "False", "restored.py": "True"}, held

    follow = said["follow.py"]
    first = json.loads(stack.said(follow, "FIRST"))
    assert all(abs(first[k] - v) < 1.0 for k, v in OBSERVED.items()), first
    assert abs(first["elbow_flex.pos"] - 5.0 - json.loads(stack.said(follow, "SENT"))) < 0.2, follow[-2000:]
    assert "Missing motor IDs" in follow and "- 7" in follow, follow[-2000:]


def on_the_b601(tmp_path, steps, refused) -> tuple[dict[str, str], Path]:
    """The steps, on its PC: what each said, and the trial's folder. Those `refused` end badly."""
    said, failed, run = ran(tmp_path, "b601", steps, user=b601_pc.USER, depth=True,
                            activate=f". {b601_pc.LEROBOT.removesuffix('/python')}/activate")
    assert set(failed) == {refused.name}, {n: said[n][-1500:] for n in failed}
    return said, run


@pytest.mark.manual
@pytest.mark.stack
def test_lerobots_port_finder_and_calibration_run_on_the_b601(images, tmp_path):
    """LeRobot 0.7.0's. The PC lacks pyserial, which the port finder needs. Calibrating from the file changes nothing,
    and calibrating anew makes the limp arm's pose its zero."""
    said, _ = on_the_b601(tmp_path, [("power_on.py", B601_LOOK), B601_FIND_PORT, B601_CALIBRATE, ("kept.py", B601_LOOK),
                                     B601_CALIBRATE_ANEW, ("anew.py", B601_LOOK)], refused=B601_FIND_PORT)
    assert "'pyserial' is required but not installed" in said[B601_FIND_PORT.name], said[B601_FIND_PORT.name]
    joints = {n: json.loads(stack.said(said[n], "JOINTS")) for n in ("power_on.py", "kept.py", "anew.py")}
    files = [json.loads(stack.said(said[n], "FILE")) for n in joints]
    assert files[0] == files[1] == files[2] == b601_pc.calibration(), files  # LeRobot's file holds limits, no zeros
    assert abs(joints["power_on.py"]["wrist_flex.pos"] - 50.0) < 3.0, joints
    assert all(abs(joints["kept.py"][k] - v) < 0.5 for k, v in joints["power_on.py"].items()), joints
    assert all(abs(v) < 0.5 for v in joints["anew.py"].values()), joints  # it lies as it did


@pytest.mark.manual
@pytest.mark.stack
def test_the_b601_sees_the_block_where_it_is_by_lerobots_follower(images, tmp_path):
    """LeRobot refuses its own RealSense example's manual colour controls for a D405. By one observation of its follower,
    the arm's joints, colour and depth put the red block where the world has it."""
    said, run = on_the_b601(tmp_path, [FIND_CAMERAS, REALSENSE, ("see.py", B601_SEE)], refused=REALSENSE)
    assert f"Id: {b601_pc.CAMERA_SERIAL}" in said["find_cameras"] and "Saved image" in said["find_cameras"]
    assert "manual color controls require a dedicated 'RGB Camera' module" in said[REALSENSE.name]
    see = said["see.py"]
    refused = dict(re.findall(r"^REFUSED (\w+) (.*)$", see, re.M))
    whys = {k: (re.search(r"resolve requests|No device connected|busy", v) or [v])[0] for k, v in refused.items()}
    assert whys == {"size": "resolve requests", "rate": "resolve requests", "serial": "No device connected", "second": "busy"}
    assert re.findall(r"^READS (\w+) (.*)$", see, re.M) == [(n, "(480, 640, 3) (480, 640, 1)") for n in ("again", "killed")]

    # The table and the block, by what LeRobot read and the arm's own kinematics
    got = json.loads(stack.said(see, "SEEN"))
    assert got["colour"] == [[480, 640, 3], "uint8"] and got["shape"] == [[480, 640, 1], "uint16"], got["shape"]
    row = json.loads((run / "world" / "poses.jsonl").read_text().splitlines()[0])
    x, y, table, yaw = row["robot"]
    names = json.loads((run / "world" / "scene.json").read_text())["bodies_of"]
    block = np.array(row["bodies"][names.index("red_block")][:3])
    at, axes = Arm(np.array([x, y, table]), yaw).pose(
        [math.radians(got["joints"][f"{j}.pos"]) for j in JOINTS], "lens")
    fx, fy, cx, cy = got["lens"]

    def points(pixels):
        """Where pixels of (column, row, depth) are in the world: the lens looks along its x, its z up."""
        u, v, d = np.array(pixels, float).T
        d = d * got["unit"]
        return at + np.stack([d, -(u - cx) / fx * d, -(v - cy) / fy * d], 1) @ axes.T

    grid = points([(16 * i, 16 * j, d) for j, line in enumerate(got["depth"]) for i, d in enumerate(line) if d])
    assert len(grid) > 900 and abs(np.median(grid[:, 2]) - table) < 0.003, np.median(grid[:, 2])
    red = points([p for p in got["red"] if p[2]])
    top = red[red[:, 2] > np.median(red[:, 2]) - 0.006]
    assert len(top) > 50 and np.abs(np.median(top, 0) - (block + [0, 0, 0.02])).max() < 0.004, (np.median(top, 0), block)


# Unitree's examples, compiled on the solver's computer with the SDK it has
def compiled(*examples):
    return Built("compiled", f"cd /opt/unitree/unitree_sdk2/example && for name in {' '.join(examples)}; do g++ -std=c++17 -o /tmp/$(basename $name) "
                             "$name.cpp -I/usr/local/include/ddscxx -lunitree_sdk2 -lddsc -lddscxx & done; wait", limit_s=120.0)


LOCO, DEX3 = "/tmp/g1_loco_client_example --network_interface=$ROBOT_INTERFACE ", "/tmp/g1_dex3_example $ROBOT_INTERFACE"
UNITREE_PYTHON = "python /opt/unitree/unitree_sdk2_python/example/{}.py $ROBOT_INTERFACE"
ENTER, PICK = (r"Press Enter to continue", "\n"), r"Enter id or name"
HAND = ((r"input the hand id", "R\n"), (r"State: ROTATE", "g"), (r"State: GRIP", "p"),
        *[(r" R: ", "")] * 4, (r" R: ", "s"), (r"State: STOP", "\x03"))  # half a second a prompt: it has gripped by then
UNITREE = [compiled("g1/high_level/g1_loco_client_example", "g1/dex3/g1_dex3_example"),
           Built("mode", LOCO + "--get_fsm_id"), Built("ask_500", LOCO + "--set_fsm_id=500"),
           Built("mode_after_500", LOCO + "--get_fsm_id"), Built("hand", DEX3, HAND),
           Built("walk", LOCO + '--set_velocity="0.3 0 0 4" && sleep 6'), Built("stop", LOCO + "--stop_move"),
           Built("mode_after_walk", LOCO + "--get_fsm_id"),
           Built("python", UNITREE_PYTHON.format("g1/high_level/g1_loco_client_example"),  # it walks on, and damps
                 (ENTER, (PICK, "3\n"), (PICK, "0\n"), (PICK, "\x03"))),
           Built("mode_after_damp", "sleep 3 && " + LOCO + "--get_fsm_id")]


@pytest.mark.manual
@pytest.mark.stack
def test_unitrees_controller_may_ask_for_cpu_0_where_the_trial_has_other_cpus(images):
    """Its control thread does, and it ends if it is refused. Here a program that asks stands in its place."""
    asks = "import os; os.sched_setaffinity(0, {0}); print(*sorted(os.sched_getaffinity(0)))"
    unit, last = next(u for u in g1.UNITS if u.name == "g1_ctrl"), os.cpu_count() - 1
    assert last > 0
    seal.build("unitree_g1")
    said = docker_cli.docker("run", "--rm", "--network", "none", "--cpuset-cpus", str(last), "--entrypoint", "python3",
                             *(arg for name, value in unit.env.items() for arg in ("-e", f"{name}={value}")),
                             built.ref("unitree_g1"), "-c", asks)
    assert said.split() == [str(last)], said


@pytest.mark.manual
@pytest.mark.stack
def test_unitrees_example_programs_run_on_the_g1(images, tmp_path):
    """unitree_sdk2's walking client and hands' example, compiled on the solver's computer. The robot starts in the
    whole-body controller's mode, 506, and stays there when asked for 500, the closed controller's, which RTB doesn't
    have. Damped, it falls, as Unitree's manual says."""
    said, failed, run = ran(tmp_path, "unitree_g1", UNITREE, case=REPO / "cases" / "h1-go.yaml")
    # The two ended by Ctrl-C, and one that did its work: Unitree's DDS now and then aborts as a program ends
    assert not [n for n, code in failed.items() if n not in ("hand", "python") and (code, "Done!" in said[n]) != (-6, True)], failed
    mode = {n: re.findall(r"current fsm_id: (\d+)", text) for n, text in said.items() if n.startswith("mode")}
    assert mode == {"mode": ["506"], "mode_after_500": ["506"], "mode_after_walk": ["506"], "mode_after_damp": ["1"]}
    grip = [float(q) for q in re.findall(r" R:((?: +[\d.]+){7})", said["hand"])[-1].split()]
    assert all(abs(q - 0.5) < 0.1 for q in grip), grip  # of each joint's range: the example grips to its middle

    poses = [p[1:] for p in robot_poses(run)]
    fell = next(i for i, (_, _, z, _) in enumerate(poses) if z < 0.5)
    walked = math.dist(poses[0][:2], poses[fell - 20][:2])  # to a second before it was down: 4 s at 0.3 m/s, 1 s in Python
    assert 1.0 < walked < 1.6 and min(p[2] for p in poses[:fell - 20]) > 0.7, walked
    # Damped, it is down within a second and stays there: flat, or propped on a knee or a hand, which nothing decides
    assert len(poses) > fell + 40 and max(p[2] for p in poses[fell + 20:]) < 0.5, poses[fell::20]


def stretched(tmp_path, steps, stopped=()) -> tuple[dict[str, str], Path]:
    """The steps on the Stretch: what each said, and the trial's folder. The `stopped` run until they are stopped by
    hand."""
    case = load_case(REPO / "cases" / "h1-go.yaml")
    case.movers, case.limit_s = [], 180.0
    case.robot.options["camera"] = {"depth": True, "hz": 15}
    said, failed, run = ran(tmp_path, "stretch3", steps, case=written(tmp_path, case), limit_s=180.0)
    assert failed == {p.name: 124 for p in stopped}, failed
    return said, run


def stretch_joints(said: str) -> dict[str, float]:
    names, positions = (re.findall(r"^- (\S+)$", part, re.M)
                        for part in re.search(r"name:\n(.*?)position:\n(.*?)velocity:", said, re.S).groups())
    return dict(zip(names, map(float, positions), strict=True))


@pytest.mark.manual
@pytest.mark.stack
def test_hello_robots_arm_tutorials_run_on_the_stretch(images, tmp_path):
    """Hello Robot's ROS 2 tutorials, in the mode they ask for: through several points, and stowed."""
    multipoint, stow, _ = HELLO_ROBOT
    said, _ = stretched(tmp_path, [
        Built("wrist", STRETCH_WRIST), Built("trajectory", TRIGGER.format("switch_to_trajectory_mode")), multipoint,
        Built("moved", STRETCH_JOINTS), stow, Built("stowed", STRETCH_JOINTS)], stopped=(multipoint, stow))
    assert "SUCCEEDED" in said["wrist"], said["wrist"]
    # A trajectory ends where the joint is, a little behind its last point: here 0.4 m, 0 m and 1.54 rad
    moved, stowed = stretch_joints(said["moved"]), stretch_joints(said["stowed"])
    assert 0.4 < moved["joint_lift"] < 0.45 and abs(moved["wrist_extension"]) < 0.02, moved
    assert abs(moved["joint_wrist_yaw"] - 1.54) < 0.05, moved
    assert 0.2 < stowed["joint_lift"] < 0.25 and stowed["joint_wrist_yaw"] > 2.8 and abs(stowed["wrist_extension"]) < 0.01, stowed


@pytest.mark.manual
@pytest.mark.stack
def test_the_stretchs_driver_keeps_its_rules_with_hello_robots_own_class(images, tmp_path):
    """No velocity in position mode, no base goal in navigation mode, no goal with the runstop on, the base stopped half
    a second after the last velocity, and a lift that presses the gripper on the floor stopped there."""
    said, _ = stretched(tmp_path, [Built("navigation", TRIGGER.format("switch_to_navigation_mode")), ("rules.py", STRETCH_RULES)])
    says = {name: json.loads(row) for name, row in re.findall(r"^([A-Z-]+) (\[.*\])$", said["rules.py"], re.M)}
    assert says["NAVIGATION-BASE-GOAL"][0] == -2 and says["DROVE"][0] > 0.4, says  # INVALID_JOINTS
    seconds, metres = says["COASTED"]
    assert 1.0 < seconds < 4.0 and 0.2 < metres < 0.6, says  # half a second, then its wheels' 0.12 m/s²
    assert says["POSITION-VELOCITY"][0] < 0.01, says
    assert says["RAISED"][0] == 0 and abs(says["RAISED"][2] - 0.5) < 0.02, says  # its driver's tolerance
    assert says["PRESSED"][0] == 100 and 0.05 < says["PRESSED"][2] < 0.25, says  # Hello Robot's code for a contact
    assert says["LIFTED"][0] == 0 and says["CLEARED"][0] == 0, says
    code, why, held = says["RUNSTOPPED"]
    assert code == -1 and "mode=runstopped" in why and abs(held - 0.5) < 0.02, says


@pytest.mark.manual
@pytest.mark.stack
def test_the_stretch_stows_homes_sees_and_turns_by_hello_robots_programs(images, tmp_path):
    move = HELLO_ROBOT[2]
    said, run = stretched(tmp_path, [
        Built("stow", TRIGGER.format("stow_the_robot")), Built("home", TRIGGER.format("home_the_robot")),
        Built("homed", STRETCH_JOINTS), ("see.py", STRETCH_SEE),
        Built("turn", TRIGGER.format("switch_to_navigation_mode")), move], stopped=(move,))
    assert "success=True" in said["stow"] and "success=True" in said["home"], (said["stow"], said["home"])
    homed = stretch_joints(said["homed"])
    assert abs(homed["wrist_extension"] - 0.1) < 0.01 and abs(homed["joint_lift"] - 0.6) < 0.01, homed  # where homing ends

    # Its head's depth, by the camera's own lens and place among the robot's frames, has the floor where it is
    assert json.loads(stack.said(said["see.py"], "SIZES")) == [[360, 640, "rgb8"], [360, 640, "16UC1"], [240, 424, "rgb8"]]
    n, low, middle, high, lowest = json.loads(stack.said(said["see.py"], "FLOOR"))
    assert n > 5000 and abs(middle) < 0.01 and high - low < 0.04 and lowest > -0.1, said["see.py"]

    yaws = np.unwrap([p[4] for p in robot_poses(run)])
    assert yaws[-1] - yaws[0] > 1.0, yaws[::20]  # move.py's turn, counter-clockwise


# Calls of Unitree's SportClient in Python, each with its numbers
SPORT = """
import os, time
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.go2.sport.sport_client import SportClient
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
ChannelFactoryInitialize(0, os.environ["ROBOT_INTERFACE"])
state = ChannelSubscriber("rt/sportmodestate", SportModeState_)
state.Init()
sport = SportClient()
sport.SetTimeout(2.0)
sport.Init()
for name, *numbers in map(str.split, {calls}):
    numbers = [float(n) for n in numbers]
    print(name + ":", (time.sleep(*numbers) or 0) if name == "wait" else list(state.Read().velocity) if name == "velocity"
          else getattr(sport, name)(*numbers), flush=True)
"""


def sport(name, *calls):
    return name, SPORT.format(calls=calls)


# Its camera's example takes no interface: a user sets the one of his that isn't the first in CycloneDDS's own variable
THE_PORT = ("CYCLONEDDS_URI='<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"'$ROBOT_INTERFACE'\"/>"
            "</Interfaces></General></Domain></CycloneDDS>'")
SHAPES = 'import glob, cv2; print([cv2.imread(f).shape for f in glob.glob("*.jpg")])'
GO2 = [compiled("go2/go2_stand_example", "go2/go2_sport_client", "go2/go2_video_client"), sport("hold", "Move 0.5 0 0", "wait 4"),
       sport("walk", "Move 0.5 0 0", "wait 0.8", "Move 0.5 0 0", "wait 0.8", "StopMove", "wait 2"),
       sport("refused", "FrontFlip", "Dance1", "SpeedLevel 2"),
       Built("example_lays_it_down", "timeout 5 /tmp/go2_sport_client $ROBOT_INTERFACE; true"),
       sport("from_the_floor", "Sit", "StandUp", "wait 3", "Move 0.5 0 0", "wait 1", "BalanceStand", "wait 1"),
       Built("picture", f"cd $(mktemp -d) && {THE_PORT} timeout 5 /tmp/go2_video_client; "
                        "python -c '" + SHAPES + "'"),
       Built("python", UNITREE_PYTHON.format("go2/high_level/go2_sport_client"), (ENTER, (PICK, "5\n"), (PICK, "6\n"), (PICK, "\x03"))),
       Built("python_picture", "cd $(mktemp -d) && " + UNITREE_PYTHON.format("go2/front_camera/capture_image") + " && python -c '" + SHAPES + "'"),
       sport("turned", "Move 0 0 2", "wait 0.9", "Move 0 0 2", "wait 0.9", "Move 0.4 0 0", "wait 0.8", "velocity", "StopMove"),
       Built("stand", "/tmp/go2_stand_example $ROBOT_INTERFACE", ((r"Press Enter", "\n"), (r"The example is done!", "\x03"))),
       sport("released", "StandUp")]


@pytest.mark.manual
@pytest.mark.stack
def test_unitrees_example_programs_run_on_the_go2(images, tmp_path):
    """unitree_sdk2's sport, camera and stand examples and unitree_sdk2_python's SportClient. A Move holds a second and
    stops. A flip and a dance are refused as not implemented, and what the robot can't do as it lies or stands locked by
    the client's own code for that. The stand example ends the sport service, so a later call finds nobody."""
    said, _, run = ran(tmp_path, "unitree_go2", GO2, case=REPO / "cases" / "h1-go.yaml")
    codes = {n: re.findall(r"^(\w+): (\d+)$", text, re.M) for n, text in said.items()}
    assert [c for n in ("hold", "walk") for _, c in codes[n]] == ["0"] * 8, codes
    assert [c for _, c in codes["refused"]] == ["3203"] * 3, codes  # Unitree's "not implemented"
    # Lying down it can't sit. Locked it doesn't walk, which `gone` shows: Unitree's Move never waits to be told.
    assert codes["from_the_floor"] == [("Sit", "4205"), ("StandUp", "0"), ("wait", "0"), ("Move", "0"), ("wait", "0"),
                                       ("BalanceStand", "0"), ("wait", "0")]
    assert codes["released"] == [("StandUp", "3102")], codes  # the stand example ended the service: nobody to send it to
    ahead, left, _ = json.loads(re.search(r"^velocity: (.*)", said["turned"], re.M)[1])
    assert ahead > 0.25 and abs(left) < 0.15, (ahead, left)  # along its body, though it now faces back the way it came
    assert all("(720, 1280, 3)" in said[n] for n in ("picture", "python_picture")), said
    assert "The example is done!" in said["stand"], said["stand"]

    poses = robot_poses(run)
    gone = [math.dist(p[1:3], poses[0][1:3]) for p in poses]
    begins = next(i for i, d in enumerate(gone) if d > 0.05)
    after = {s: next(d for p, d in zip(poses, gone) if p[0] > poses[begins][0] + s) for s in (2.0, 3.0)}
    assert 0.35 < after[2.0] < 0.7 and abs(after[3.0] - after[2.0]) < 0.03, after  # it held a second, and stopped
    assert 0.9 < max(gone) < 1.6, max(gone)
    counted = re.search(r"x0: (\S+), y0: (\S+), yaw0", said["example_lays_it_down"])  # by its legs and its IMU
    assert math.hypot(*map(float, counted.groups())) == pytest.approx(max(gone), rel=0.06), (counted.groups(), max(gone))
    down = [p[3] < 0.15 for p in poses]
    stood = [i for i in range(1, len(down)) if down[i - 1] and not down[i]]
    assert len(stood) == 2 and down[-1], (stood, poses[-1])  # by the service, and by the stand example's own motors


@pytest.mark.manual
@pytest.mark.stack
def test_agilexs_commands_drive_the_hunter_se(images, tmp_path):
    """hunter_ros2's README drives it by `ros2 topic pub`, printed with its YAML's indentation lost: `ros2` refuses it
    so, and here it is indented too. It publishes once a second and the chassis stops 500 ms after each, as AgileX's
    manual says, so the robot goes in steps. The README's launch command and the SDK's example run in the robot's own
    computer (test_hunter_se_stack.py): a solver has no login there."""
    indented = re.sub(r"^([xyz]:)", r"  \1", DRIVE.text(), flags=re.M).strip()
    steps = [DRIVE, Built("drive", indented, ((r"publishing #6:", "\x03"),)), ("chassis", CHASSIS)]
    case = load_case(REPO / "suites/standard/cases/task-32-lot-dynamic-chain.yaml").legs()[0]
    case.limit_s, case.movers, case.robot.spawn = 150.0, [], "center_aisle_w"
    case.robot.options = {"camera": {"depth": True}}
    every, failed, run = ran(tmp_path, "hunter_se", steps, case=written(tmp_path, case), limit_s=150.0)
    assert "drive.sh" in failed and "chassis" not in failed, failed  # `drive` ends by Ctrl-C
    assert "expected to be a dictionary" in every["drive.sh"], every["drive.sh"]

    said = every["chassis"]
    state = {n: json.loads(stack.said(said, n)) for n in ("SILENT", "TOO-FAST", "LOST", "AGAIN", "ON-THE-SPOT", "BACK", "STOP")}
    standby, can, lost = 0, 1, 1 << 12
    assert [(s["mode"], s["error"]) for s in state.values()] == [
        (standby, lost), (can, 0), (standby, lost), (can, 0), (can, 0), (can, 0), (can, 0)], state
    moved = {n: round(s["v"], 1) for n, s in state.items()}
    assert moved == {"SILENT": 0, "TOO-FAST": 1.5, "LOST": 0, "AGAIN": .5, "ON-THE-SPOT": 0, "BACK": -.5, "STOP": 0}, state
    steered = {n: state[n]["steer"] for n in ("TOO-FAST", "AGAIN", "ON-THE-SPOT", "BACK")}
    # of the wheel a car with one in the middle would have: at the stop, 22 degrees at the inner one, and at AgileX's 0.283 rad
    assert steered == pytest.approx({"TOO-FAST": 0, "AGAIN": .327, "ON-THE-SPOT": .250, "BACK": -.327}, abs=0.015), state
    sensors = json.loads(stack.said(said, "SENSORS"))
    assert sensors["scan"][:2] == ["laser", 360] and sensors["scan"][2] > 200 and sensors["fix"][0] == "gps", sensors
    assert sensors["pictures"] == [["rgb8", 640, 480], ["16UC1", 640, 480]], sensors
    assert not [t for t in json.loads(stack.said(said, "TOPICS")) if "rtb" in t], said[-2000:]

    at = np.array(robot_poses(run))[:, :3]
    speed = np.hypot(*np.diff(at[:, 1:], axis=0).T) / np.diff(at[:, 0])
    step = speed[:np.argmax(speed > 0.2)] > 0.05  # what AgileX's own command moved it by, and the faster ones' first moment
    # six steps, the last cut short by the Ctrl-C if at all, and the start of the faster ones
    assert np.count_nonzero(step[1:] & ~step[:-1]) in (6, 7) and 0.2 < step.sum() * 0.05 * 0.1 < 0.35, step


CPP, PY = "/opt/libfranka/bin/{} $ROBOT_HOST", "python /opt/libfranka/examples/{}.py --ip $ROBOT_HOST"
READY = ((r"Press Enter to continue", "\n"),)
FRANKA = [
    Built("no_real_time_kernel", CPP.format("generate_joint_position_motion")),
    Built("hand", PY.format("move_gripper")), Built("cartesian_python", PY.format("cartesian_pose_example"), READY),
    Built("async", PY.format("async_position_control")),
    Built("real_time_kernel", "echo 1 > /tmp/realtime"),
    Built("joint", CPP.format("generate_joint_position_motion"), READY),
    Built("cartesian", CPP.format("generate_cartesian_pose_motion"), READY),
    Built("torque", CPP.format("motion_with_control"), READY),
    Built("impedance", CPP.format("joint_impedance_control"), (*READY, *[(r"tau_commanded", "")] * 6, (r"tau_commanded", "\x03")))]


@pytest.mark.manual
@pytest.mark.stack
def test_libfrankas_examples_move_the_fr3(images, tmp_path, monkeypatch):
    """libfranka 0.21.3's examples: the hand, asynchronous position control and a Cartesian motion in Python; a joint
    motion, a Cartesian motion, one under the program's own torques and a joint impedance control in C++. The C++ ones
    ask for a real-time kernel, which Franka's manual has an owner install and a solver's box lacks. So one is first
    seen to refuse, and then the box gets what libfranka looks for: a kernel that says it is real-time, and leave to use
    its scheduling."""
    kernel = tmp_path / "kernel"
    kernel.mkdir()
    (kernel / "realtime").symlink_to("/tmp/realtime")  # the box may write nothing under /sys
    args = seal.Trial._box_args
    monkeypatch.setattr(seal.Trial, "_box_args", lambda trial, side: [
        *args(trial, side), "-v", f"{kernel}:/sys/kernel", "--ulimit", "rtprio=99", "--ulimit", "memlock=-1"])
    case = load_case(REPO / "suites/standard/cases/task-05-workshop-ft-kitting.yaml").legs()[0]
    said, failed, run = ran(tmp_path, "franka_fr3", FRANKA, case=written(tmp_path, case), camera=False, limit_s=400.0)
    assert set(failed) == {"no_real_time_kernel", "impedance"}, {n: s[-300:] for n, s in said.items()}
    assert "Running kernel does not have realtime capabilities" in said["no_real_time_kernel"]
    assert re.search(r"Gripper width: 0\.0(79|80)", said["hand"]) and "Error" not in said["hand"]
    assert "Control finished" in said["async"]
    assert all("Finished motion" in said[n] for n in ("cartesian_python", "joint", "cartesian"))
    assert "exception" not in (said["torque"] + said["impedance"]).lower()

    # the hand, from the arm's base: ahead, to the left and up
    rows = map(json.loads, (run / "world" / "trace.jsonl").read_text().splitlines())
    base, x = None, []
    for row in rows:
        p = row["pos"]
        base = base or p["robot"]
        x.append((p["hand"][1] - base[1], base[0] - p["hand"][0], p["hand"][2] - base[2]))
    ahead = max(x)[0]
    far = min((p for p in x if p[0] > ahead - 0.0015), key=lambda p: p[2])  # it ends going down
    # both Cartesian examples swing it a quarter turn of 30 cm, ahead and down, from Franka's first pose
    assert math.dist(far, (0.607, 0.0, 0.187)) < 0.01, far


def flown(tmp_path, steps) -> tuple[dict[str, str], Path, list[tuple]]:
    """The steps on PX4, in the field its own simulator starts in, which the mission's waypoints are around: what each
    said, the trial's folder and the drone's poses."""
    if gpus.chosen() == gpus.CPU:
        pytest.skip("Docker cannot give a container the GPU")
    case = load_case(REPO / "suites/standard/cases/task-30-trail-wilderness-sar.yaml").legs()[0]
    case.limit_s = 240.0
    case.robot.options.update(camera=False, sensors={"gps": {
        "mode": "field", "origin_lat": 47.397742, "origin_lon": 8.545594, "origin_alt": 488.0}})
    said, failed, run = ran(tmp_path, "holybro_x500", steps, case=written(tmp_path, case), camera=False, limit_s=240.0)
    assert not failed, {n: said[n][-1500:] for n in failed}
    return said, run, [p[1:] for p in robot_poses(run)]


@pytest.mark.manual
@pytest.mark.stack
def test_mavsdks_examples_fly_the_x500_and_set_its_parameters(images, tmp_path):
    """MAVSDK 4.5.0's Python examples, on PX4: take off and land, telemetry and parameters. PX4 refuses a parameter of
    its simulator's."""
    said, run, _ = flown(tmp_path, [*PARAMETERS[:1], *FLIGHTS[:1], *PARAMETERS[1:3], *FLIGHTS[1:], *PARAMETERS[3:]])
    assert "Mission complete!" in said["takeoff_and_land.py"]
    assert "Mission complete!" in said["telemetry.py"] and "Landed state: 1\n" in said["telemetry.py"]
    heights = [float(h) for h in re.findall(r"Alt=(-?[\d.]+)m", said["telemetry.py"])]
    assert 2.0 < max(heights) < 3.2 and abs(heights[-1]) < 0.7, heights  # PX4's take-off is to 2.5 m
    assert "Failed" in said["set_simulators"] and "Setting 15.5 as float...Ok" in said["set"]
    assert re.search(r"RTL_RETURN_ALT: 15\.5\b", said["get_after"]) and "15.5" not in said["get_default"]
    assert "Float params:" in said["get_all"]
    # PX4 had no file to save the parameter in: a change during a saving can stop it for good (rtb/hosts/px4.py, _startup)
    assert "param auto save unavailable" in (run / "robot" / "px4.log").read_text(errors="replace")


@pytest.mark.manual
@pytest.mark.stack
def test_mavsdks_mission_flies_the_x500_round_six_waypoints_and_home(images, tmp_path):
    """It is paused and carried on."""
    said, _, poses = flown(tmp_path, [SET_RETURN, MISSION])
    assert "Mission status update: 6 / 6" in said["mission.py"] and "Disarmed, exiting." in said["mission.py"]
    out = max(math.dist(poses[0][:2], p[:2]) for p in poses)
    assert 45 < out < 65 and 9 < max(p[2] for p in poses) < 17.5, out  # the mission's 10 m, home at 15.5 m


@pytest.mark.manual
@pytest.mark.stack
def test_the_x500_leaves_offboard_and_lands_when_the_program_that_sends_its_setpoints_dies(images, tmp_path):
    """PX4 refuses Offboard with no setpoint sent."""
    off = flown(tmp_path, [("offboard.py", OFFBOARD)])[0]["offboard.py"]
    assert "NO_SETPOINT_SET" in stack.said(off, "WITHOUT-SETPOINT") and stack.said(off, "DIES-IN") == "OFFBOARD True", off
    assert stack.said(off, "LEFT-IN") != "OFFBOARD" and stack.said(off, "DOWN") == "False False", off


HOME, ASLEEP = (0.0, -0.96, 1.16, 0.0, -0.3, 0.0), (0.0, -1.85, 1.58, 0.0, -1.67, 0.0)  # an arm's six joints


def on_aloha(tmp_path, *steps) -> tuple:
    """The steps, from a login on ALOHA's PC: `at` reads what one printed after a word, `near` compares it with a pose,
    and the trial's folder."""
    said, failed, run = ran(tmp_path, "aloha", steps, user="aloha", activate='python() { python3 "$@"; }',
                            case=REPO / "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml", camera=False)
    assert not failed, {n: said[n][-1500:] for n in failed}

    def at(program: str, head: str):
        return json.loads(stack.said(said[program], head))

    def near(program: str, head: str, pose, within=0.06) -> bool:
        return np.allclose(at(program, head)[:len(pose)], pose, atol=within)

    return at, near, run


def aloha_joints(run) -> np.ndarray:
    """Where both arms' joints were: (time, arm, joint)."""
    lines = map(json.loads, (run / "world" / "senses" / "state.jsonl").read_text(encoding="utf-8").splitlines())
    return np.array([line["servos"]["position"] for line in lines if "servos" in line]).reshape(-1, 2, 7)


@pytest.mark.manual
@pytest.mark.stack
def test_aloha_sleeps_by_its_own_program_and_moves_by_interbotixs_api_and_demo(images, tmp_path):
    """A pose past the elbow's limit is refused, and an arm without torque falls. Interbotix's `xsarm_dual.py`, given
    ALOHA's two followers, doesn't suit an ALOHA, whose arms face each other: its first pose brings their hands
    together, at times for long enough to shut a shoulder down."""
    at, near, run = on_aloha(tmp_path, SLEEP, ("modes.py", MODES), DUAL)
    assert near("modes.py", "ASLEEP", ASLEEP) and at("modes.py", "REFUSED") is False and near("modes.py", "STILL", ASLEEP)
    assert near("modes.py", "HOME", HOME)
    assert at("modes.py", "LIMP")[1] < HOME[1] - 0.5, "an arm without torque falls"
    assert near("modes.py", "HELD", at("modes.py", "CAUGHT"), 0.01), "and holds where it is once it has torque"
    assert 0.2 < at("modes.py", "TURNED")[0] < 0.4, "0.3 rad/s for a second"
    shut, opened, again = (at("modes.py", head)[6] for head in ("TURNED", "OPENED", "SHUT"))
    assert opened > shut + 0.4 and abs(again - shut) < 0.1
    assert near("modes.py", "BACK", HOME)
    truth = aloha_joints(run)
    assert ((truth[:, 0, 0] < -0.75) & (truth[:, 1, 0] > 0.75)).any(), "both arms turn at once, each its own way"


@pytest.mark.manual
@pytest.mark.stack
def test_an_aloha_shoulder_that_pushes_the_hand_into_the_counter_is_off_until_it_is_rebooted(images, tmp_path):
    """ALOHA's recording programs need `dm_env`, which neither Ubuntu nor ROS packages."""
    at, near, run = on_aloha(tmp_path, ("fault.py", FAULT), SLEEP)
    assert at("fault.py", "BEFORE") == [0] * 6
    assert at("fault.py", "DURING") == [0], "the driver's read ends at the first servo in error, the shoulder after the waist"
    assert at("fault.py", "DEAF")[1] > HOME[1] + 0.5 and near("fault.py", "RISEN", HOME), "its shoulder is off until it reboots"
    assert at("fault.py", "AFTER") == [0] * 6
    assert "The 'shoulder' joint was rebooted" in (run / "robot" / "bringup.log").read_text(encoding="utf-8")

    truth = aloha_joints(run)
    assert np.allclose(truth[-1, :, :6], ASLEEP, atol=0.06), truth[-1]
