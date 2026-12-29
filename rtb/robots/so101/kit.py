"""The SO-101 follower arm (The Robot Studio, Hugging Face LeRobot): a five-joint desktop arm with a gripper and a wrist
camera, bolted to a station and driven by LeRobot 0.6.1's `SO101Follower`, unmodified, on the arm's PC (realtime.py).

This kit is what lies below LeRobot: the body (Menagerie's SO-101, rtb/kits/so101_arm.py), the servos' positions and
goals in the tables, over which the devices process answers the bus, and the wrist camera's pictures. The servos' torque
is off at power-on, and the arm lies folded (`limp`) until RTB's relay (in unsealed runs) or a solver runs a follower.
"""

from __future__ import annotations

import functools
import math

import mujoco
import numpy as np

from rtb.core.references.station import Jaws
from rtb.kits import so101_arm
from rtb.kits.arm_pc import SEALED_BOOT_NS
from rtb.kits.arm_pilot import StationPilot
from rtb.kits.picture_ring import raw_pictures
from rtb.kits.sheet import Arg, Camera, Sensor, Sheet, StateField
from rtb.kits.sheet import Command as SheetCommand
from rtb.kits.so101_arm import GRIP_LO, sag
from rtb.kits.sts3215 import MISSING
from rtb.mujoco.assets import attach, copy_options
from rtb.mujoco.robots.arm_ik import ARM, CAMERA, GAP, GRIP, REST, ArmKinematics
from rtb.robots.lekiwi.kit import WRIST_FOVY

from . import realtime as sr
from .wire import REALTIME

# as an owner sets the arm down: the shoulder on its stop, the elbow folded, the gripper shut on the board
FOLDED = np.array([0.0, -1.745, 1.6, 1.2, 0.0, GRIP_LO])
LIMP_S = 2.0
# The lens's axes in Menagerie's wrist camera's frame (columns). It looks along the camera's -z, and its picture, 480
# wide and 640 tall, is turned: up is the camera's -x
LENS_AXES = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])

_joint_args = tuple(Arg(f"{n}.pos", unit="degrees", lo=-180.0, hi=180.0, default=None, clamp=True,
                        doc=f"{n.replace('_', ' ')} target") for n in ARM)
SHEET = Sheet(
    id="so101",
    product="SO-101 follower arm",
    maker="The Robot Studio and Hugging Face LeRobot (open hardware; kits from several sellers)",
    category="open-source five-joint desktop arm with a gripper, clamped to a table",
    price="$121.94 in parts for the follower arm (The Robot Studio's bill of materials, V)",
    sold="Built from its bill of materials and printed parts, or bought as a kit (several sellers, A)",
    interface="LeRobot (Python, Apache-2.0) on the PC the arm is plugged into: the `so101_follower` robot "
              "(`SO101Follower`), whose send_action takes each joint's target in degrees and the gripper's from 0 to "
              "100 and whose get_observation reads them back, through its Feetech bus over the arm's USB serial bus "
              "adapter (/dev/ttyACM0, 1 Mbps). Local; the wrist camera is its own USB camera",
    body="Five revolute joints (shoulder pan and lift, elbow flex, wrist flex and roll) and a gripper whose moving jaw "
         "closes onto a fixed one, each a Feetech STS3215 servo: 0.65 kg (Menagerie's model), its hand reaching 0.34 m "
         "from the shoulder with the fingers straight down and 0.44 m tilted, at the height of the surface it stands "
         "on. Clamped down, it never moves its base; its zero is stretched out level ahead",
    pose="None: the base is where it is clamped, and the servos report the joints' angles",
    capabilities=frozenset({"arm", "gripper"}),
    commands=(
        SheetCommand("send_action", "joint",
                     (*_joint_args,
                      Arg(f"{GRIP}.pos", lo=0.0, hi=100.0, default=None, clamp=True, doc="0 shut, 100 open")),
                     "SO101Follower.send_action, on the arm's PC: targets for any of the six servos (the others keep "
                     "theirs), each servo holding a goal past its range at its end. Each one drives toward its target "
                     "with its own position loop, at LeRobot's P of 16, so the arm sags under its own weight: about 3 "
                     "degrees at the shoulder and 2 at the elbow reaching out over the surface, which puts the hand "
                     "some 2 cm low."),
    ),
    sensors=(
        Sensor("wrist", "camera", "USB camera on The Robot Studio's wrist mount, 640 x 480 at 30 fps (MJPG), turned "
               "90 degrees in the mount", 30.0, "drawn at the case's rate, upright, 480 x 640, 64 degrees along its "
               "640 rows: LeKiwi's wrist camera, on the same mount (lens: RTB's assumption). On the arm's PC, "
               "LeRobot's zmq camera serves it (the notes)", "V/M"),
        Sensor("servos", "encoders", "STS3215: 12-bit magnetic encoders (4096 steps, 0.088 degrees); position, speed, "
               "load, voltage, current and temperature on the bus (LeRobot reads positions)", None, "six emulated "
               "STS3215s that LeRobot's follower reads over its serial bus: the MuJoCo joints' angles in whole encoder "
               "steps", "V/M"),
    ),
    state=(
        StateField("<joint>.pos", "the six servos' positions: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, "
                   "wrist_roll (degrees, 0 at the model's zero) and gripper (0 shut, 100 open), in encoder steps",
                   "degrees"),
    ),
    cameras=(Camera("wrist", "480 x 640 at 30 fps, on the fixed jaw, looking past the jaws", WRIST_FOVY, "lens",
                    (0.0, 0.0, 0.0), 0.0, 480, 640, ev="V/M", latency_s=0.1),),
    notes=(
        "The arm is bolted to its station: nothing moves its base, and it has no position of its own to report. "
        "Where its station stands, and what lies on it, the task says.",
        "LeRobot 0.6.1 runs on the arm's PC, unmodified, with its calibration file for the follower (`id` "
        "my_awesome_follower_arm), so connect() never asks for one. Every action reaches the servos as its follower "
        "writes them on the bus: position mode, P 16, I 0 and D 32, and the gripper's torque limited as LeRobot "
        "limits it, all written by connect().",
        "The servos' torque is off at power-on: the arm lies limp, folded, its gripper shut on the board in front "
        "of the base, until a program connects the follower.",
        "Positions are what get_observation reads: whole encoder steps, 360/4095 degrees each as LeRobot scales them; "
        "the gripper's 0 to 100 spans its travel. The bus is modelled at 1 Mbps, each packet's bytes counted, and a "
        "servo answers after its Return_Delay_Time.",
        MISSING,
        "The wrist camera is drawn by RTB's renderer through a pinhole lens. On the arm's PC, LeRobot reads it with "
        "its zmq camera (camera_name `wrist`, at 127.0.0.1:5555), fed from the world's pictures, where the real arm's "
        "camera is a USB device that LeRobot's OpenCV camera reads. There, and through RTB's tools, a frame comes no "
        "sooner than 0.1 s after it is taken (USB and the MJPG decode, LeKiwi's assumption).",
        "Degrees are measured from the Menagerie model's zero, the arm stretched out level, where RTB's calibration "
        "puts LeRobot's zero; a real arm's zero comes from its own calibration.",
        "The arm's PC, its account (`lerobot`) and its 4 CPUs and 8 GB are RTB's assumptions: LeRobot's guide names "
        "none.",
    ),
    sources=("https://huggingface.co/docs/lerobot/so101",
             "https://pypi.org/project/lerobot/0.6.1/",
             "https://github.com/TheRobotStudio/SO-ARM100",
             "https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101"),
)


def so101_spec() -> mujoco.MjSpec:
    """The arm with a body `lens` where Menagerie's wrist camera is, looking along its +x, its picture's up its +z."""
    s = so101_arm.spec()
    cam = s.camera(CAMERA)
    quat = np.asarray(cam.quat, float) / np.linalg.norm(cam.quat)
    rot, lens = np.zeros(9), np.zeros(4)
    mujoco.mju_quat2Mat(rot, quat)
    mujoco.mju_mat2Quat(lens, (rot.reshape(3, 3) @ LENS_AXES).ravel())
    cam.parent.add_body(name="lens", pos=list(cam.pos), quat=list(lens))
    return s


@functools.cache
def limp() -> tuple[float, ...]:
    """The five joints and the jaw where the arm settles from `FOLDED` with its torque off, on a board flush with its
    base. Off its shoulder's stop it would fall forward onto its jaw."""
    spec = so101_arm.spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.1], contype=1, conaffinity=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    q = [int(m.joint(n).qposadr[0]) for n in (*ARM, GRIP)]
    d.qpos[q] = FOLDED
    for _ in range(round(LIMP_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return tuple(float(d.qpos[i]) for i in q)


class Kit(so101_arm.Kit):
    sheet = SHEET
    REALTIME = REALTIME
    SEALED = "a sealed solver runs LeRobot's follower on the arm's PC"
    root = "base"
    fixed = True  # bolted to its station
    radius = 0.1  # the base's footprint about the pan axis (Menagerie's meshes: 14 x 11 cm)
    # The hand, for the station's reference, about its hand point (arm_ik.py's TCP). `tips_m`: the fixed jaw's lowest
    # box is 2.1 cm under it (Menagerie), 1 mm over the surface in a grip. `fixed_m`: that jaw's tips are 3.25 cm to one
    # side. `carry_m`: the most at which the hand reaches all of the tray. `lean_deg`: a held thing leaned 18.6 at the
    # most (measured). `reach_m`: how far out the hand still points within 15 degrees of down, so a thing doesn't tip
    JAWS = Jaws(tips_m=0.021, palm_m=0.025, grasp_z_m=0.022, open_max_m=float(GAP[-1, 1]), carry_m=0.12,
                fixed_m=0.0325, lean_deg=20.0, reach_m=0.35)

    def build(self, scene, prefix, pos, yaw):
        child = so101_spec()
        copy_options(child, scene, noslip_iterations=3)  # noslip for grasps
        attach(scene, child, prefix, pos, yaw)

    @staticmethod
    def reaching(mount, yaw: float):
        """Whether the arm bolted at `mount` gets its fingers to a point, straight down and turned to a heading."""
        model = so101_arm.spec().compile()
        arm = ArmKinematics(model, mujoco.MjData(model), "", arm_body=model.body("base").id)
        turn = np.array([[math.cos(yaw), math.sin(yaw), 0.0], [-math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        return lambda p, heading: arm.solve(turn @ (p - np.asarray(mount)), heading - yaw, REST, tilts=(0,)) is not None

    def lie(self):
        self.data.qpos[[*self.arm.jq, self.arm.gq]] = limp()
        self.data.ctrl[[*self.arm.act, self.arm.gact]] = 0.0

    def booted(self, host) -> bool:
        """With RTB's relay, once its follower reads the servos. Without it nothing runs, so `SEALED_BOOT_NS` on."""
        if self.options.get("relay"):
            return self.looping
        return self.steps * self.control_dt * 1e9 >= SEALED_BOOT_NS

    def ring_pictures(self, crossing):
        return raw_pictures(crossing, sr.CAMERA, *sr.CAMERA_SIZE)  # the PC's feed encodes it

    def senses_index(self):
        return [{"name": "servos", "kind": "joints", "names": [*ARM, GRIP], "fields": {"position": "steps"},
                 "carried_by": "Present_Position: the STS3215s' registers on the serial bus, which LeRobot's "
                               "get_observation reads"}]

    def senses(self):
        return {"servos": {"position": [self.servos[i].present()[0] for i in sorted(self.servos)]}}

    def lens_pos(self):
        return self.arm.camera()[0]



def unfolded(q: np.ndarray) -> np.ndarray:
    """The elbow at REST's, which takes the gripper off the shoulder."""
    out = np.array(q, dtype=float)
    out[ARM.index("elbow_flex")] = REST[ARM.index("elbow_flex")]
    return out


class Pilot(StationPilot):
    """Drives the arm with send_action targets. `move_hand_to` tilts the hand outward as little as the reach needs, or
    `tilt` degrees exactly.

    The first move goes by `REST`, the elbow first: from the limp pose another joint would press the gripper into the
    shoulder and jam the arm."""

    AIM_RAD = 0.01  # a look is over once every joint is this near: a lens in its place may still point past its target

    def reset(self, case, world, obs):
        super().reset(case, world, obs)
        self.jaw = so101_arm.Grip(self.kit.arm)
        self.sag = np.zeros(len(ARM))

    def accept(self, cmd):
        if cmd.get("verb") == "send_action":  # passed on as it is: the joints hold the targets it sets
            self.q_goal = np.array([math.radians(float(cmd.get(f"{n}.pos", math.degrees(q))))
                                    for n, q in zip(ARM, self.q_goal)])
            if cmd.get(f"{GRIP}.pos") is not None:
                self.jaw.set(cmd[f"{GRIP}.pos"])
        return super().accept(cmd)

    def grip(self, cmd):
        self.jaw.take(cmd)
        return [self.action()]

    def hand_solver(self, cmd, yaw):
        tilts = {} if cmd.get("tilt") is None else {"tilts": (float(cmd["tilt"]),)}
        return lambda p, q: self.kit.arm.solve(p, yaw, q, either_way=False, **tilts)

    def lens_solver(self, target, back):
        return lambda p, q: self.kit.arm.look(p, target, q)

    def readying(self, move):
        qs, *rest = move
        return np.array([qs[0], unfolded(qs[0]), REST, *qs[1:]]), *rest

    def settle(self):
        self.sag = sag(self.sag, self.q_goal, self.kit.joints())

    def there(self, goal):
        aimed = not goal.lens or np.abs(self.q_goal - self.kit.joints()).max() < self.AIM_RAD
        return aimed and super().there(goal)

    def drive(self):
        self.jaw.follow()
        return super().drive()

    def holding(self):
        return [self.action()] if self.jaw.shutting else []

    def action(self, speed=0.0):
        return {"verb": "send_action", f"{GRIP}.pos": round(self.jaw.pos, 3),
                **{f"{n}.pos": round(math.degrees(float(v)), 3) for n, v in zip(ARM, self.q_goal + self.sag)}}
