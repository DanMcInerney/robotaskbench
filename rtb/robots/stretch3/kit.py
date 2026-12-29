"""The Hello Robot Stretch 3 with its Dex Wrist 3, driven by Hello Robot's own `stretch_ros2` driver in the robot's
container (realtime.py), which a solver meets as it is (wire.py). On an unsealed run `drive` and `joints` go to a node
of RTB's on the robot (relay.py). A sealed run has none, and the verbs are refused."""

from __future__ import annotations

import json

import numpy as np

from rtb.hosts.realtime.kit import RealtimeKit
from rtb.kits.base import refuse, rounded
from rtb.kits.picture_ring import Pictures, rgb8
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.rplidar_a1 import TURN_HZ
from rtb.kits.sheet import Arg, Camera, Command, Sensor, Sheet, StateField
from rtb.kits.surfaces import Floors
from rtb.mujoco.assets import attach, copy_options

from . import body, camera, ports, realtime as sr
from .camera import GRIPPER, HEAD, HZ, LENSES
from .plant import NOMINAL_V, Plant
from .stepper import STEP_S

BOOT_CHECK_EVERY = 25  # steps between looks at the units' logs in the boot: 50 ms
READY = b"Changed to mode = position"  # the driver's log, once it takes commands
SCANS = b"current scan mode"  # the lidar node's, once the head is measuring

_VMAX, _WMAX = 0.3, 1.9  # `stretch_body`'s 0.3 m/s at a wheel, and what that is on the spot
_DRIVE = "/stretch/cmd_vel, geometry_msgs/Twist, in navigation mode only (/switch_to_navigation_mode)."
_JOINTS = ("/stretch_controller/follow_joint_trajectory, control_msgs/action/FollowJointTrajectory: in position mode one point with a position for "
           "each joint named, in trajectory mode points with times.")

SHEET = Sheet(
    id="stretch3",
    product="Stretch 3 (Dex Wrist 3, stretch gripper)",
    maker="Hello Robot",
    category="mobile manipulator",
    price="$24,950",
    sold="Hello Robot's shop",
    interface="Hello Robot's ROS 2 driver, stretch_core's stretch_driver over stretch_body, on the robot's own computer. Local",
    body="A 24 kg mobile base 0.34 m wide on two driven wheels and a caster, a mast 1.41 m tall, a lift with 1.1 m of travel, an arm that "
         "telescopes 0.52 m out of the robot's right side, a wrist that yaws, pitches and rolls, and a gripper of two rubber cups; a "
         "RealSense D435i on a head that pans and tilts, a D405 at the gripper, an RPLidar A1 on the base, an IMU in the base and an "
         "accelerometer in the wrist",
    pose="/odom: position from where the driver started, by its wheels, and it drifts",
    capabilities=frozenset({"base.planar", "arm", "gripper"}),
    commands=(
        Command("drive", "velocity",
                (Arg("linear", unit="m/s", lo=-_VMAX, hi=_VMAX, default=0.0, doc="forward"),
                 Arg("angular", unit="rad/s", lo=-_WMAX, hi=_WMAX, default=0.0, doc="counter-clockwise")),
                _DRIVE),
        Command("joints", "joint",
                (Arg("joint_lift", unit="m", lo=0.0, hi=1.1, default=None), Arg("wrist_extension", unit="m", lo=0.0, hi=0.52, default=None),
                 *(Arg(j, unit="rad", default=None) for j in ("joint_wrist_yaw", "joint_wrist_pitch", "joint_wrist_roll")),
                 Arg("gripper_aperture", unit="m", default=None),
                 *(Arg(j, unit="rad", default=None) for j in ("joint_head_pan", "joint_head_tilt")),
                 Arg("translate_mobile_base", unit="m", default=None, doc="forward from here, not with rotate_mobile_base"),
                 Arg("rotate_mobile_base", unit="rad", default=None, doc="counter-clockwise from here")),
                _JOINTS),
    ),
    sensors=(
        Sensor("joints", "encoders", "each joint's position, speed and effort, on /stretch/joint_states", 30.0,
               "the boards' and servos' own registers, as Hello Robot's driver reads them", "V/M"),
        Sensor("lidar", "lidar", "Slamtec RPLidar A1M8, 8,000 samples a second to 12 m, on /scan", TURN_HZ,
               "rays from the lidar's place, with its error and its protocol's steps, through Slamtec's own node", "V/M"),
        Sensor("imu", "imu", "Bosch BNO085 in the base, on /imu_mobile_base, and an accelerometer in the wrist, on /imu_wrist", 20.0,
               "the body's own, with noise, offsets and a drifting heading; no magnetometer", "V/M"),
    ),
    state=(
        StateField("/stretch/joint_states", "sensor_msgs/JointState", "m, rad", 30.0),
        StateField("/odom", "nav_msgs/Odometry, from the wheels", "SI", 30.0),
        StateField("/battery", "sensor_msgs/BatteryState", "V, A", 30.0),
        StateField("/mode, /is_homed, /is_runstopped", "the driver's state"),
    ),
    cameras=(
        Camera("head", f"a RealSense D435i on the head, on its side, on /camera/color/image_raw (rgb8, {LENSES[HEAD][0]} x {LENSES[HEAD][1]}) "
               "and its camera_info, with depth aligned to it where the task turns depth on", LENSES[HEAD][2], "realsense",
               (0.0, 0.0, 0.0), 0.0, *LENSES[HEAD][:2], ev="V/M", hz=HZ, stands=(0.05, 1.32, 0.0), depth_m=(0.12, 6.0)),
        Camera("gripper", f"a RealSense D405 at the gripper, on /gripper_camera/color/image_raw (rgb8, {LENSES[GRIPPER][0]} x "
               f"{LENSES[GRIPPER][1]}) and its camera_info", LENSES[GRIPPER][2], "d405_cam", (0.0, 0.0, 0.0), 0.0,
               *LENSES[GRIPPER][:2], ev="V/M", model_camera=body.GRIPPER_CAMERA),
    ),
    notes=(
        "The driver, its modes, its limits, its odometry and its guarded contacts are Hello Robot's own stretch_ros2 and stretch_body, "
        "unmodified, on ROS 2 Jazzy.",
        "The robot's six circuit boards and their firmware, its servos and its lidar are RTB's own models, which answer on their serial "
        "ports in their own protocols. Hello Robot's firmware does not run here.",
        "The cameras' node is RTB's, in the place of Intel's realsense2_camera, with its topic names and types. The D405's depth, the infrared, "
        "the point clouds, the cameras' own IMU and the head's wide-angle navigation camera are not published.",
        "stretch_body's own Python interface, the gamepad, the speakers and microphones are not here: there is no login on the robot.",
        "Checked in simulation only: the simulated robot has not been compared with a real Stretch 3.",
    ),
    sources=("https://github.com/hello-robot/stretch_ros2", "https://github.com/hello-robot/stretch_body",
             "https://docs.hello-robot.com/0.3/hardware/hardware_guide_stretch_3/"),
)


class Pilot(_Pilot):
    """Turns gently: the wheels take 2.5 s to reach their 0.3 m/s and as long to stop."""

    VMAX, WMAX = 0.28, 0.6
    ARRIVE_M, ARRIVE_YAW = 0.12, 0.12
    K_TURN = 0.8
    TURN_IN_PLACE = 0.35

    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        turn = float(np.clip(wz, -self.WMAX, self.WMAX))
        room = _VMAX - abs(turn) * sr.WHEELS_APART_M / 2
        return [{"verb": "drive", "linear": float(np.clip(vx, -room, room)), "angular": turn}]


class Kit(RealtimeKit):
    sheet = SHEET
    REALTIME = sr.REALTIME
    STEP_NS = round(STEP_S * 1e9)
    DEVICES = "rtb.robots.stretch3.devices"
    SEALED = "use the robot's own ROS 2 interface"
    PICTURES_FIXED_SIZE = True
    PICTURES_DEPTH = True
    radius = 0.28  # the base's corners and the stowed arm, from between the wheels
    half_height = 0.7
    root = "base_link"
    hands = ("link_SG3_gripper_body", "link_gripper_finger_left", "link_gripper_finger_right", "rubber_tip_left", "rubber_tip_right")
    feet = ("link_left_wheel", "link_right_wheel")

    def build(self, scene, prefix, pos, yaw):
        child = body.spec()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.robot = Plant(model, data, prefix, self.tables, rng.spawn(1)[0], Floors(self.place))
        self.lens = model.camera(prefix + body.HEAD_CAMERA).id
        self.grasp = model.body(prefix + "link_grasp_center").id
        self.laser = model.site(prefix + "laser").id

    def booted(self, host) -> bool:
        if self.steps % BOOT_CHECK_EVERY:
            return False
        return READY in host.log("driver") and SCANS in host.log("lidar")

    def step_body(self, moment) -> None:
        self.robot.step(moment.t_ns)

    def ring_pictures(self, crossing):
        head, gripper = (rgb8(width, height) for width, height, _ in LENSES.values())
        return Pictures(crossing, camera.PARTS, lambda rgb, views: (*head(rgb), *gripper(views["gripper"])))

    def camera_frame(self, *, data=None) -> tuple[np.ndarray, np.ndarray]:
        """x forward and z up in its picture: the head camera hangs on its side."""
        d = self.data if data is None else data
        right, up, back = d.cam_xmat[self.lens].reshape(3, 3).T
        return d.cam_xpos[self.lens], np.stack([-back, -right, up], axis=1)

    def hand_pos(self) -> np.ndarray:
        return self.data.xpos[self.grasp].copy()

    def facts(self) -> dict:
        return {"controlled": self.robot.driven}

    def set_supply(self, fraction: float) -> None:
        self.robot.volts = NOMINAL_V * fraction

    def _say(self, **said) -> dict | None:
        return self.relayed(json.dumps(said).encode() + b"\n")

    def on_drive(self, args, t):
        return self._say(velocity=[float(args["linear"]), float(args["angular"])])

    def on_joints(self, args, t):
        asked = {name: float(value) for name, value in args.items() if value is not None}
        return self._say(joints=asked) if asked else refuse("joints: none given")

    def senses_index(self):
        return [{"name": "joints", "kind": "joints", "names": [*ports.MOTORS, *body.SERVOS],
                 "fields": {"position": "degrees at a stepper's shaft, a servo's counts"},
                 "carried_by": "/stretch/joint_states, from the boards' status and the servos' Present Position"},
                {"name": "imu", "kind": "imu", "fields": {"accel": "m/s²", "gyro": "rad/s"}, "carried_by": "/imu_mobile_base"}]

    def senses(self):
        told = self.robot.told
        return {"joints": {"position": rounded([*(b.position for b in self.robot.boards.boards.values()),
                                                *(s[0].value("PRESENT_POSITION") for s in self.robot.servos.values())], 1)},
                "imu": {"accel": rounded(told[:3], 3), "gyro": rounded(told[3:6], 4)}}

    def own_report(self) -> dict:
        return {**super().own_report(), "boards": {n: {"contacts": b.contacts, "stopped": b.stopped}
                                                    for n, b in self.robot.boards.boards.items()}}
