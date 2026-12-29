"""The Unitree G1 (29 joints, Dex3-1 hands), walked and balanced by Unitree's own published controller in the robot's
container (realtime.py), on the network and topics a real G1 has (wire.py). On an unsealed run `whole_body`, `arms` and
`hands` go to RTB's program on the robot (docker/unitree_g1/drive.cpp). A sealed run has none and refuses the verbs."""

from __future__ import annotations

import json
import math

import numpy as np

from rtb.kits.base import rounded
from rtb.kits.motor_bus import MotorBusKit
from rtb.kits.picture_ring import raw_pictures
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.realsense_feed import CAMERA
from rtb.kits.sheet import Arg, Camera, Command, Sensor, Sheet, StateField
from rtb.mujoco.assets import attach, copy_options

from . import bus, realtime as gr

ARMS = bus.BODY[15:]
HANDS = bus.HANDS
REST = tuple(float(q) for q in gr.STANCE[15:29])  # Unitree's own standing pose for its arms
HEIGHT = 0.74  # Unitree's: the top of its policy's command range (deploy.yaml)

_BASE = (
    Arg("vx", unit="m/s", lo=-1.0, hi=1.0, default=0.0, doc="forward"),
    Arg("vy", unit="m/s", lo=-1.0, hi=1.0, default=0.0, doc="left"),
    Arg("wz", unit="rad/s", lo=-1.0, hi=1.0, default=0.0, doc="counter-clockwise"),
    Arg("yaw", unit="rad", lo=-2.2, hi=2.2, default=0.0, doc="the torso over the pelvis"),
    Arg("pitch", unit="rad", lo=0.0, hi=1.3, default=0.0, doc="the torso, forward"),
    Arg("roll", unit="rad", lo=-0.4, hi=0.4, default=0.0, doc="the torso, to its right"),
    Arg("height", unit="m", lo=0.3, hi=HEIGHT, default=HEIGHT, doc="the pelvis over the floor"),
)
_WHOLE_BODY = ("rt/whole_body_sdk (ROS 2: /whole_body_sdk, std_msgs/String), JSON {\"base_cmd\": [vx, vy, wz, yaw, pitch, roll, height], "
               "\"arm_q\": [14 angles]}: both keys, or the message is ignored. Send it again at 10 Hz or more: a second after the "
               "last one the robot stands and takes its arms back.")

SHEET = Sheet(
    id="unitree_g1",
    product="G1 EDU (29 joints, Dex3-1 hands)",
    maker="Unitree",
    category="humanoid robot",
    price="From $16,000; the EDU versions with hands are quoted",
    sold="Unitree's shop and distributors",
    interface="Unitree's DDS topics on the robot's own wired network (unitree_sdk2, unitree_sdk2_python, or ROS 2 with "
              "unitree_ros2's messages), and its published whole-body controller, unifolm-decoupled-wbt, on rt/whole_body_sdk. Local",
    body="A 34 kg humanoid, 1.32 m tall: six joints a leg, three at the waist, seven an arm, and two three-fingered Dex3-1 "
         "hands of seven joints each; IMUs in the pelvis and the torso, and a RealSense D435i in the head, looking down",
    pose="rt/odommodestate: position from where it was switched on, by its legs and its IMU, and it drifts",
    capabilities=frozenset({"base.planar", "arm", "gripper"}),
    commands=(
        Command("whole_body", "velocity", _BASE, _WHOLE_BODY),
        Command("arms", "joint", tuple(Arg(j.removesuffix("_joint"), unit="rad", default=None) for j in ARMS),
                "arm_q of the same message: left then right, each shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw."),
        Command("hands", "joint", tuple(Arg(j.removesuffix("_joint"), unit="rad", default=None) for j in HANDS),
                "unitree_hg HandCmd_ on rt/dex3/{left,right}/cmd: seven motors, thumb 0 to 2, middle 0 and 1, index 0 and 1."),
    ),
    sensors=(
        Sensor("joints", "encoders", "each motor's angle, speed and torque, on rt/lowstate and rt/dex3/{left,right}/state", 500.0,
               "the body's own, with noise", "V/M"),
        Sensor("imu", "imu", "the pelvis's on rt/lowstate, the torso's on rt/secondary_imu", 500.0,
               "the body's own, with noise, a small tilt and a slow drift of heading", "V/M"),
    ),
    state=(
        StateField("rt/lowstate", "unitree_hg LowState_: the 29 motors, the pelvis's IMU, the gamepad", "SI", 500.0),
        StateField("rt/odommodestate", "unitree_go SportModeState_: position, velocity and heading since power-on", "SI", 500.0),
    ),
    cameras=(Camera("front", "a RealSense D435i in the head, 47.6 degrees down, on /camera/camera/color/image_raw (rgb8, 640 x 480, "
                    "42.5 degrees high) and its camera_info, with depth aligned to it where the task turns depth on",
                    gr.CAMERA_FOVY_DEG, "torso_link", gr.CAMERA_POS, -math.degrees(gr.CAMERA_PITCH), gr.CAMERA_WIDTH, gr.CAMERA_HEIGHT,
                    ev="V/M", hz=gr.CAMERA_HZ, stands=(0.05, 1.25, 47.0),
                    depth_m=(0.12, 6.0)),),
    notes=(
        "The balance, the walk and the arms are Unitree's published whole-body controller, unmodified, in its decoupled mode (506), "
        "which the robot is in from the start. Unitree's product firmware has other modes (500, 801), arm gestures, rt/arm_sdk and a "
        "motion switcher, whose programs Unitree doesn't publish: they are not here, and a request for one is refused.",
        "The \"sport\" service (SetFsmId, SetVelocity, GetFsmId and their kin) and rt/odommodestate are RTB's own stand-ins for closed "
        "programs. The service presses the gamepad's buttons for the published controller: 1 is damping, 4 is stand, 506 walks.",
        "The head's MID-360 lidar is not here. The camera's node is RTB's, in the place of Intel's realsense2_camera, with its topic "
        "names and types; the infrared, the point cloud and the camera's own IMU are not published.",
        "Checked in simulation only: Unitree's controller on RTB's body has not been compared with a real G1.",
    ),
    sources=("https://github.com/unitreerobotics/unifolm-decoupled-wbt", "https://github.com/unitreerobotics/unitree_sdk2"),
)


class Pilot(_Pilot):
    """Drives the base with `whole_body`. It walks 0.68 m/s of 0.8 and turns 0.9 rad/s of 1.0 on the spot (measured)."""

    VMAX, WMAX = 0.7, 0.8
    ARRIVE_M, ARRIVE_YAW = 0.15, 0.2
    RESEND_S = 0.5

    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        return [{"verb": "whole_body", "vx": vx, "vy": vy, "wz": wz}]


class Kit(MotorBusKit):
    sheet = SHEET
    REALTIME = gr.REALTIME
    STEP_NS = bus.PERIOD_NS
    SEALED = "send the robot's own messages"
    PICTURES_FIXED_SIZE = True
    PICTURES_DEPTH = True
    radius = 0.28
    half_height = 0.66
    root = "pelvis"
    hands = tuple(f"{side}_hand_{finger}_link" for side in ("left", "right")
                  for finger in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"))
    feet = ("left_ankle_roll_link", "right_ankle_roll_link")
    camera_housing = ("torso_link",)  # the head, whose shell is around the lens

    def build(self, scene, prefix, pos, yaw):
        child = gr.body()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.robot = gr.Body(model, data, prefix, rng.spawn(1)[0])
        self.palms = [model.body(f"{prefix}{side}_wrist_yaw_link").id for side in ("left", "right")]
        self.said = {"base_cmd": [0.0] * 6 + [HEIGHT], "arm_q": list(REST), "hands": [0.0] * len(HANDS)}

    def booted(self, host) -> bool:
        return self.robot.stands(float(self.data.time))

    def step_body(self, moment) -> None:
        self.robot.step(float(self.data.time))

    def ring_pictures(self, crossing):
        return raw_pictures(crossing, CAMERA, gr.CAMERA_WIDTH, gr.CAMERA_HEIGHT)

    def hand_pos(self) -> np.ndarray:
        """The right hand's palm, 9 cm past its wrist."""
        palm = self.palms[1]
        return self.data.xpos[palm] + self.data.xmat[palm].reshape(3, 3)[:, 0] * 0.09

    def _say(self, **said) -> dict | None:
        self.said.update(said)
        return self.relayed(json.dumps(self.said).encode() + b"\n")

    def on_whole_body(self, args, t):
        return self._say(base_cmd=[args[a.name] for a in _BASE])

    def on_arms(self, args, t):
        return self._say(arm_q=[now if args[j.removesuffix("_joint")] is None else args[j.removesuffix("_joint")]
                                for j, now in zip(ARMS, self.said["arm_q"])])

    def on_hands(self, args, t):
        return self._say(hands=[now if args[j.removesuffix("_joint")] is None else args[j.removesuffix("_joint")]
                                for j, now in zip(HANDS, self.said["hands"])])

    def senses_index(self):
        return [{"name": "imu", "kind": "imu", "fields": {"orientation": "w x y z", "gyro": "rad/s", "accel": "m/s²"},
                 "carried_by": "rt/lowstate's imu_state, the pelvis's"},
                {"name": "joints", "kind": "joints", "names": list(bus.MOTORS), "fields": {"position": "rad", "torque": "N·m"},
                 "carried_by": "rt/lowstate and rt/dex3/{left,right}/state"}]

    def senses(self):
        told = self.robot.told
        if told is None:
            return {}
        imu, q, torque = told
        return {"imu": {"orientation": rounded(imu[:4], 4), "gyro": rounded(imu[4:7], 3), "accel": rounded(imu[7:], 2)},
                "joints": {"position": rounded(q, 3), "torque": rounded(torque, 2)}}
