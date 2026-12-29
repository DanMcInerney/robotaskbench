"""The Franka Research 3 (arm v2.1, the one Franka sells) with the Franka Hand and two RealSense D435s, driven through
libfranka at the robot's address (wire.py, realtime.py). On an unsealed run `joints` and `hand` go to RTB's program on
the robot's computer (drive.py). A sealed run has none, and the verbs are refused."""

from __future__ import annotations

import json
import math
import os

import numpy as np

from rtb.core.references.station import Jaws
from rtb.kits.arm_pilot import StationPilot, shuts
from rtb.kits.base import rounded
from rtb.kits.motor_bus import MotorBusKit
from rtb.kits.picture_ring import Pictures, rgb8
from rtb.kits.sheet import Arg, Camera, Command, Sensor, Sheet, StateField
from rtb.mujoco.assets import attach, copy_options

from . import camera
from . import realtime as fr
from .arm import Arm, hand_down
from .body import FINGER_OPEN_M, JOINTS, START, STEP_S, fr3_spec

OPEN_M, GRIP_N = 2 * FINGER_OPEN_M, 40.0  # the hand's whole opening, and RTB's own driving's grip, of the hand's 70 N
HELD_S = 0.5  # how long its controller has held it when the boot ends
_FCI = "Franka's own interface (libfranka): "

SHEET = Sheet(
    id="franka_fr3",
    product="Franka Research 3 (arm v2.1, Franka Hand)",
    maker="Franka Robotics",
    category="seven-joint research arm with torque sensors in its joints, bolted down",
    price="Quoted by Franka and its distributors",
    sold="Franka Robotics and its distributors",
    interface="The Franka Control Interface: libfranka (C++) or pylibfranka (Python), Apache-2.0, on a computer on the robot's own "
              "wire, at 1 kHz. Local",
    body="A 17 kg arm of seven joints, each with a torque sensor, reaching 0.855 m, and a two-fingered hand that opens 80 mm and "
         "grips with up to 70 N. Two RealSense D435s, which are Intel's and not part of the arm: one on a stand, one on the hand",
    pose="None: the base is where it is bolted, and the state has the joints' angles and the hand's pose from them",
    capabilities=frozenset({"arm", "gripper"}),
    commands=(
        Command("joints", "joint", tuple(Arg(j, unit="rad", default=None) for j in JOINTS),
                _FCI + "Robot::control with joint or Cartesian positions or velocities or with torques, at 1 kHz, or "
                "AsyncPositionControlHandler with targets at any rate."),
        Command("hand", "joint", (Arg("width", unit="m", lo=0.0, hi=OPEN_M, doc="between the fingers"),
                                  Arg("force", unit="N", lo=0.0, hi=70.0, default=0.0, doc="to grip with; 0 moves the fingers with no grip")),
                _FCI + "Gripper::homing, move, grasp, stop and readOnce."),
    ),
    sensors=(
        Sensor("joints", "encoders", "each joint's angle, speed and torque, in the state", 1000.0,
               "the body's own, with noise, and each torque with an offset that stays", "V/M"),
        Sensor("accelerometers", "imu", "twelve in the links, in the state", 1000.0, "the body's own, with noise", "V/M"),
    ),
    state=(
        StateField("franka::RobotState", "libfranka's whole state: the joints, the hand's pose, the external torques and forces it "
                   "estimates, contacts, errors and the mode", "SI", 1000.0),
        StateField("franka::GripperState", "the hand's opening, its most, whether it holds something, its temperature", "SI", 50.0),
    ),
    cameras=(Camera("front", f"a RealSense D435 on a stand, on {camera.topic(camera.FRONT)} (rgb8, 640 x 360, 42.5 degrees high) and its "
                    "camera_info, with depth aligned to it where the task turns depth on", camera.FOVY_DEG, "front_camera", (0.0, 0.0, 0.0), 0.0,
                    camera.WIDTH, camera.HEIGHT, ev="V/M", hz=camera.HZ,
                    latency_s=fr.CAMERA_LATENCY_S, depth_m=(0.12, 6.0)),
             Camera("wrist", f"a RealSense D435 on the hand, looking past the fingers, on {camera.topic(camera.WRIST)} and its camera_info",
                    camera.FOVY_DEG, "wrist_camera", (0.0, 0.0, 0.0), 0.0, camera.WIDTH, camera.HEIGHT, ev="V/M",
                    hz=camera.HZ, latency_s=fr.CAMERA_LATENCY_S)),
    notes=(
        "The robot's side of the interface is RTB's own stand-in for Franka's control box, whose program Franka doesn't publish. It "
        "keeps Franka's published limits, error names and rules, and what those leave open is RTB's: the filter of the estimated "
        "forces, how the arm stops, how it makes its own way to an asynchronous target, and how far a motion may begin from where "
        "the arm is held (3 mrad, or 1.5 mm).",
        "A command that comes late is timed by the state it answers. Several missed while the arm speeds up or slows down can still "
        "end the motion as a jump in acceleration, and 20 in a row stop the robot, as Franka's do.",
        "Not here: guiding by hand, the buttons, Desk and its safety settings, the vacuum gripper, and the error "
        "power_limit_violation. The hand's temperature is always 30 degrees, and it has been homed at power-on.",
        "The arm's masses, joint friction, rotor inertias, limits and shape are Franka's own (franka_description). The noise of its "
        "sensors, the grip of its finger pads, the places of both cameras and their delay are RTB's.",
        "The cameras' nodes are RTB's, in the place of Intel's realsense2_camera, with its topic names and types; the infrared, the "
        "point cloud and the wrist camera's depth are not published.",
        "Checked in simulation only: nothing here has been compared with a real FR3.",
    ),
    sources=("https://github.com/frankarobotics/libfranka", "https://github.com/frankarobotics/franka_description",
             "https://frankarobotics.github.io/docs"),
)


class Kit(MotorBusKit):
    sheet = SHEET
    REALTIME = fr.REALTIME
    SEALED = "use Franka's interface"
    STEP_NS = round(STEP_S * 1e9)  # as its interface does
    PICTURES_FIXED_SIZE = True
    PICTURES_DEPTH = True
    root = "link0"
    hands = ("left_finger", "right_finger")
    fixed = True  # bolted to its station
    radius = 0.13
    reach = 0.855  # m, Franka's, to the middle of the wrist
    half_height = 0.45
    camera_housing = ("front_camera", "wrist_camera")
    JAWS = Jaws(tips_m=0.009, palm_m=0.037, grasp_z_m=0.014, open_max_m=OPEN_M, carry_m=0.25)

    def build(self, scene, prefix, pos, yaw):
        child = fr3_spec()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    @staticmethod
    def reaching(mount, yaw: float):
        """Whether the arm bolted at `mount` gets its fingers to a point, down and turned to a heading."""
        arm = Arm(mount, yaw)
        return lambda p, heading: arm.solve(p, hand_down(heading), START) is not None

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.robot = fr.Body(model, data, prefix, rng.spawn(1)[0])
        self.tcp = model.site(prefix + "tcp").id
        self.base_pos, self.base_yaw = self.view.pos(), self.view.yaw()
        self.said = {"q": list(START), "hand": None}

    def booted(self, host) -> bool:
        """Its controller has held it for `HELD_S`, and on an unsealed run RTB's driving has connected to it."""
        return self.robot.commands >= HELD_S / STEP_S and (not self.options.get("relay") or os.path.exists(self.relay.path))

    def ring_pictures(self, crossing):
        rgb = rgb8(camera.WIDTH, camera.HEIGHT)
        return Pictures(crossing, camera.PARTS, lambda front, views: rgb(front) + rgb(views[camera.WRIST]))

    def hand_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp].copy()

    def hand_pose(self) -> dict:
        """The point between the fingertips, and the heading they close along."""
        x, y, z = (float(v) for v in self.hand_pos())
        along = self.data.site_xmat[self.tcp].reshape(3, 3)[:, 1]
        return {"x": x, "y": y, "z": z, "yaw": math.atan2(float(along[1]), float(along[0]))}

    def joints(self) -> np.ndarray:
        return self.data.qpos[self.robot.q[:7]].copy()

    def _say(self, **said) -> dict | None:
        self.said.update(said)
        return self.relayed(json.dumps(self.said).encode() + b"\n")

    def on_joints(self, args, t):
        return self._say(q=[now if args[j] is None else args[j] for j, now in zip(JOINTS, self.said["q"])])

    def on_hand(self, args, t):
        return self._say(hand=[args["width"], args["force"]])

    def senses_index(self):
        return [{"name": "joints", "kind": "joints", "names": [*JOINTS, "finger"], "fields": {"position": "rad, and m", "torque": "N·m, and N"},
                 "carried_by": "libfranka's RobotState and GripperState"}]

    def senses(self):
        q, _, torque = self.robot.told or (None,) * 3
        return {} if q is None else {"joints": {"position": rounded(q, 4), "torque": rounded(torque, 2)}}


class Pilot(StationPilot):
    """Drives the arm with `joints` and `hand`. `move_hand_to` may turn the hand as `frame` (its axes, in columns), and
    `grip` may give its `force`."""

    QDOT, HAND_V = 1.2, 0.35
    ACROSS, ARRIVE_M = -math.pi / 2, 0.004

    def reset(self, case, world, obs):
        super().reset(case, world, obs)
        self.ik = Arm(self.kit.base_pos, self.kit.base_yaw)

    def near(self):
        return self.q_goal

    def grip(self, cmd):
        if shuts(cmd):
            return [{"verb": "hand", "width": 0.0, "force": float(cmd.get("force", GRIP_N))}]
        return [{"verb": "hand", "width": min(OPEN_M, float(cmd.get("width", OPEN_M)))}]

    def hand_solver(self, cmd, yaw):
        frame = np.asarray(cmd["frame"], float) if "frame" in cmd else hand_down(yaw)
        return lambda p, q: self.ik.solve(p, frame, q)

    def action(self, speed=0.0):
        return {"verb": "joints", **{j: float(q) for j, q in zip(JOINTS, self.q_goal)}}
