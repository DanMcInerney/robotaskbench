"""The reBot Arm B601-DM (Seeed Studio): a six-joint desktop arm with a parallel gripper and a RealSense D405 on its
wrist, bolted to a station and driven by LeRobot 0.7.0's `RebotB601Follower`, unmodified, on the arm's PC (realtime.py).

This kit is what lies below LeRobot: the body (body.py), each motor's law on its newest command (motors.py), its
feedback in the tables, over which the devices process answers the bus, and the wrist camera's pictures. The motors are
off at power-on and the arm lies limp, until RTB's relay (in unsealed runs) or a sealed solver runs a follower."""

from __future__ import annotations

import math

import numpy as np

from rtb.core.references.station import Jaws
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.relay import JsonLines
from rtb.kits import realsense_sdk
from rtb.kits.arm_pc import SEALED_BOOT_NS
from rtb.kits.arm_pilot import StationPilot, shuts
from rtb.kits.damiao import COMMAND, MAPPINGS, MISSING, SENSED, SENSED_AT, Command, to_float, to_uint
from rtb.kits.picture_ring import Pictures, rgb8
from rtb.kits.sheet import Arg, Camera, Sensor, Sheet, StateField
from rtb.kits.sheet import Command as SheetCommand
from rtb.mujoco.assets import attach, copy_options

from . import devices as dev
from . import realtime as br
from .arm import Arm, hand_down, limp, looking_at
from .body import (
    FINGER_TRAVEL_M,
    GRIPPER,
    JOINTS,
    KD,
    KD_MAX,
    KP,
    LIMITS_DEG,
    MODEL_JOINTS,
    MOTORS,
    b601_spec,
    joint_deg,
)
from .motors import Law
from .wire import REALTIME

POS_STEP_RAD = 25.0 / 65535  # a Damiao feedback frame's position: 16 bits over -12.5..12.5 rad (motorbridge)
NAMES = (*JOINTS, GRIPPER)  # the seven motors, in their ids' order
# the sit-down pose, the model's zero: folded upright, the wrist straight, the hand clear of the board and the base
READY = np.zeros(len(JOINTS))
# the D405's colour stream at 640 x 480: its 87 x 58 degrees are at 16:9, and 58 across the 480 rows is assumed
WRIST_FOVY = 58.0

_NAMES = {"shoulder_pan": "shoulder pan", "shoulder_lift": "shoulder lift", "elbow_flex": "elbow",
          "wrist_flex": "wrist flex", "wrist_yaw": "wrist yaw", "wrist_roll": "wrist roll"}
_joint_args = tuple(Arg(f"{n}.pos", unit="degrees", lo=LIMITS_DEG[n][0], hi=LIMITS_DEG[n][1], default=None, clamp=True,
                        doc=f"{_NAMES[n]} target") for n in JOINTS)
SHEET = Sheet(
    id="b601",
    product="reBot Arm B601-DM",
    maker="Seeed Studio",
    category="open-source six-joint desktop arm with a parallel gripper, bolted to a table, a desk or a shelf",
    price="$1,499 assembled (Seeed's datasheet, excluding VAT, V); from about $1,200 by configuration (A); the "
          "gripper kit alone $199 (V)",
    sold="Seeed Studio and resellers (V; Switch Science lists it sold out, A)",
    interface="LeRobot (Python, Apache-2.0) on the PC the arm is plugged into: the `rebot_b601_follower` robot, "
              "whose send_action takes each joint's target in degrees and whose get_observation reads them back, "
              "through motorbridge (Damiao's protocol) over the arm's USB-CAN serial bridge (/dev/ttyACM0, 921600 "
              "baud): MIT mode on the six joints with the gains of LeRobot's DM profile, FORCE_POS on the gripper. "
              "Local; the D405 is its own USB 3 camera",
    body="Six revolute joints (Damiao 4340P motors at the shoulder and elbow, 4310s at the wrist) and a parallel "
         "gripper on a rack and pinion (a 4310): about 5 kg, its hand reaching about 0.5 m from the base at the "
         "height of the surface it stands on. Bolted down, it never moves its base: its zero is folded as it sits, "
         "the gripper ahead and 0.19 m up",
    pose="None: the base is where it is bolted, and the motors report the joints' angles",
    capabilities=frozenset({"arm", "gripper"}),
    commands=(
        SheetCommand("send_action", "joint",
                     (*_joint_args,
                      Arg(f"{GRIPPER}.pos", unit="degrees", lo=LIMITS_DEG[GRIPPER][0], hi=LIMITS_DEG[GRIPPER][1],
                          default=None, clamp=True, doc="0 shut, -270 open 10 cm between the fingers")),
                     "RebotB601Follower.send_action, on the arm's PC: targets for any of the seven motors (the others "
                     "keep theirs), clipped to LeRobot's soft limits. Each joint's motor pulls toward its target as a "
                     "spring and a damper (MIT mode, kp 45 N m/rad at the shoulder and elbow, 8 or 9 at the wrist, no "
                     "torque of its own), so a joint that gravity loads settles short of its target: about 14 degrees "
                     "at the shoulder with the arm reaching out to the surface. The gripper moves at up to 900 degrees "
                     "a second and squeezes with 7% of its motor's torque."),
    ),
    sensors=(
        Sensor("wrist", "camera", "Intel RealSense D405 on Seeed's wrist mount: colour up to 1280 x 720 at 30 fps, "
               "87 x 58 degrees; depth from 7 to 50 cm", 30.0, "colour and optional aligned depth, drawn at the case's rate, 640 x 480 "
               "with 58 degrees across its rows (RTB's assumption for that size). On "
               "the arm's PC, LeRobot's RealSense camera reads it (the notes)", "V/M"),
        Sensor("motors", "encoders", "each Damiao motor's position in its feedback frame: 16 bits over +-12.5 rad "
               "(0.022 degrees)", None, "the MuJoCo joints' angles, in each motor's feedback frame on the bus when "
               "LeRobot asks for it", "V/M"),
    ),
    state=(
        StateField("<motor>.pos", "the seven motors' positions: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, "
                   "wrist_yaw, wrist_roll (degrees, 0 at the sit-down pose) and gripper (its pinion's degrees: 0 shut, "
                   "-270 open), in the feedback's steps", "degrees"),
    ),
    cameras=(Camera("wrist", "Intel RealSense D405 on the wrist: colour, 640 x 480 at 30 fps, looking ahead of the "
                    "fingers and down", WRIST_FOVY, "wrist_cam", (0.0, 0.0, 0.0), 0.0, 640, 480, ev="V/M",
                    latency_s=0.07, depth_m=(0.07, 0.50)),),
    notes=(
        "The arm is bolted to its station: nothing moves its base, and it has no position of its own to report. "
        "Where its station stands, and what lies on it, the task says.",
        "LeRobot 0.7.0 runs on the arm's PC, unmodified, with its calibration file for the follower (`id` "
        "rebot_b601), so connect() never asks for one. Every action reaches the motors as its follower sends them "
        "through motorbridge: MIT frames with LeRobot's kp and kd (kd as motorbridge sends it, at most 5 N m s/rad), "
        "and a velocity and a torque of 0. So the arm sags under its own weight and what it holds: no gravity is "
        "compensated, as on the real arm. A follower set to Damiao's POS_VEL mode gets the motors' own position "
        "loop, whose gains are RTB's (Damiao publishes none).",
        "The motors are off at power-on: the arm lies limp where its sit-down pose lets it fall, the wrist bent "
        "about 50 degrees until the palm rests on the forearm, until a program enables them.",
        "The gripper is driven in Damiao's FORCE_POS mode, as LeRobot's DM profile has it: toward its target at up to "
        "900 degrees a second, with 7% of the 4310's torque, which squeezes with about 33 N a finger. That -270 "
        "degrees opens the fingers fully, 10 cm apart, is RTB's assumption.",
        "Positions are what get_observation reads: each motor's feedback frame, at its resolution. LeRobot asks each "
        "motor for one and reads what the bridge has already brought back, without waiting, so a reading is the "
        "last answer to arrive. The bus is modelled: USB full speed to Damiao's bridge and a 1 Mbit/s CAN bus, each "
        "frame's bits counted, and a motor answers 0.1 ms after a frame (RTB's assumption). That times the answers "
        "alone: a motor acts on a frame, and takes the reading it answers with, as soon as the bridge has the frame, "
        "up to 5 ms before the frame's end on the bus with LeRobot's loop, and up to 71 ms with a program that fills "
        "the bus. Once the bus is over 20 ms behind, the bridge takes no more until it catches up, so a program that "
        "writes faster than the bus carries has to wait (RTB's figure: Damiao publishes no size for the bridge's "
        "buffer). The motors' own noise and backlash are not modelled.",
        MISSING,
        "The D405's colour stream is drawn by RTB's renderer through a pinhole lens, and its depth, where a case turns "
        "it on, through the same one, to the millimetre. On the arm's PC, LeRobot's own RealSense camera reads both, by "
        f"the serial number {br.CAMERA_SERIAL}, as on the real arm. Under it, RTB's stand-in for Intel's pyrealsense2 "
        "module serves the world's pictures: 640 x 480 at 30, 15 or 5 frames a second, with depth in the D405's unit, "
        "0.1 mm, and 0 where it has none. A real D405 has more sizes and rates, its colour has some lens distortion, and "
        "its depth can miss shiny, clear and plain surfaces, where RTB's has only noise and stray missing points. "
        "On the PC, and through RTB's tools, a frame comes no sooner than 0.07 s after it is taken (RTB's assumption for "
        "USB 3 and the driver); through the tools it has no capture time.",
        "Degrees are measured from the model's zero, the arm folded as it sits, which LeRobot's calibration takes as "
        "its zero; a real arm's zero is its own calibration.",
        "The rotors' inertia through their gears and the joints' friction are RTB's estimates; Seeed publishes "
        "neither. The arm's PC, its account (`rebot`) and its 4 CPUs and 8 GB are RTB's assumptions: Seeed names none.",
    ),
    sources=("https://www.seeedstudio.com/reBot-Arm-B601-DM-Assembled-Kit-with-Power-Supply-Bundle.html",
             "https://github.com/Seeed-Projects/reBot-DevArm",
             "https://pypi.org/project/lerobot/0.7.0/",
             "https://github.com/huggingface/lerobot/tree/ae2b57f12223c8c5184fcd814eb63cd9ce7de203/src/lerobot/"
             "robots/rebot_b601_follower",
             "https://pypi.org/project/motorbridge/0.5.6/",
             "https://github.com/motorbridge/motorbridge"),
)


def _fed_back(name: str, rad: float) -> float:
    """Clamped and truncated to the feedback frame's 16 bits, as motorbridge decodes it."""
    pmax = MAPPINGS[MOTORS[name]][0]
    return to_float(to_uint(rad, -pmax, pmax, 16), -pmax, pmax, 16)


class Kit(JsonLines, RealtimeKit):
    sheet = SHEET
    PICTURES_FIXED_SIZE = True
    PICTURES_DEPTH = True
    REALTIME = REALTIME
    DEVICES = "rtb.robots.b601.devices"
    SEALED = "a sealed solver runs LeRobot's follower on the arm's PC"
    root = "base_link"
    hands = ("end_link", "finger_left_link", "finger_right_link")
    fixed = True  # bolted to its station
    radius = 0.12  # the base's footprint, 14 x 20 cm
    half_height = 0.35
    camera_housing = ("wrist_cam",)  # the D405's own shell, which its lens looks out of
    # The hand, for the station's reference, about its hand point (`GRASP`), 3 cm over a gripped thing's bottom, which
    # leaves the fingertips 5 mm over the surface. `carry_m`: the most at which the arm, pointing down, covers the tray
    JAWS = Jaws(tips_m=0.025, palm_m=0.048, grasp_z_m=0.03, open_max_m=0.1, carry_m=0.14)

    def build(self, scene, prefix, pos, yaw):
        child = b601_spec()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    @staticmethod
    def reaching(mount, yaw: float):
        """Whether the arm bolted at `mount` gets its fingers to a point, straight down and turned to a heading."""
        arm, folded = Arm(mount, yaw), np.zeros(len(JOINTS))
        return lambda p, heading: arm.solve("grasp", p, hand_down(heading), folded) is not None

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        joints = [model.joint(prefix + MODEL_JOINTS[n]) for n in JOINTS]
        self.jq = np.array([int(j.qposadr[0]) for j in joints])
        self.act = np.array([model.actuator(prefix + n).id for n in JOINTS])
        self.grip_act = model.actuator(prefix + GRIPPER).id
        self.fingers = np.array([int(model.joint(prefix + f).qposadr[0]) for f in ("finger_left", "finger_right")])
        self.grasp = model.site(prefix + "grasp").id
        self.lens = model.site(prefix + "lens").id
        self.base_pos, self.base_yaw = self.view.pos(), self.view.yaw()
        # each motor: its actuator, its joint's angle and speed addresses, its gear, its law and its register file
        self.supply_fraction = 1.0
        self.motors = []
        for name, a in zip(NAMES, [*self.act, self.grip_act]):
            joint = int(model.actuator_trnid[a, 0])
            self.motors.append((a, int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]),
                                float(model.actuator_gear[a, 0]), Law(name), self.tables.registers(dev.motor_file(name))))
        arm, fingers = limp()
        data.qpos[self.jq] = arm
        data.qpos[self.fingers] = fingers

    def bus(self) -> tuple[int, int, int, int]:
        """The program's frames, the enabled and the held motors (bit = id - 1), and the frames no motor could take."""
        return self.tables.sample(dev.BUS).read()

    def booted(self, host) -> bool:
        """With RTB's relay, once every motor has acted on a command. Without it, `SEALED_BOOT_NS` on: nothing of the
        arm's runs until the solver runs it."""
        if self.options.get("relay"):
            return self.bus()[2] == dev.ALL
        return self.steps * self.control_dt * 1e9 >= SEALED_BOOT_NS

    def ring_pictures(self, crossing):
        """RGB, and the lens it is drawn through."""
        return Pictures(crossing, realsense_sdk.COLOR, rgb8(*br.CAMERA_SIZE), lens={})

    def step_body(self, moment) -> None:
        self.follow()

    def sense_body(self) -> None:
        """Each motor's angle, speed and torque, in the motor's units, for its feedback frames."""
        q, v, force = self.data.qpos, self.data.qvel, self.data.actuator_force
        for a, qa, da, gear, _, mem in self.motors:
            mem[SENSED_AT:SENSED_AT + SENSED.size] = SENSED.pack(gear * float(q[qa]), gear * float(v[da]),
                                                                 float(force[a]))

    def set_supply(self, fraction: float) -> None:
        self.supply_fraction = fraction

    def follow(self) -> None:
        """Each motor's newest command as its actuator's law for the coming step."""
        m, d, dt = self.model, self.data, self.control_dt
        for a, qa, da, gear, law, mem in self.motors:
            law_now = law.torque(Command.unpack(mem[0:COMMAND.size]), gear * float(d.qpos[qa]), gear * float(d.qvel[da]),
                                 dt, self.supply_fraction)
            m.actuator_gainprm[a, 0] = law_now.gain
            m.actuator_biasprm[a, :3] = (law_now.b0, law_now.b1, law_now.b2)
            m.actuator_forcerange[a] = (-law_now.limit, law_now.limit)
            d.ctrl[a] = law_now.ctrl

    def senses_index(self):
        return [{"name": "motors", "kind": "joints", "names": list(NAMES), "fields": {"position": "degrees"},
                 "carried_by": "each Damiao motor's feedback frame, which LeRobot's get_observation reads"}]

    def senses(self):
        """In LeRobot's degrees, as the feedback frames carry them."""
        return {"motors": {"position": [round(math.degrees(_fed_back(name, gear * float(self.data.qpos[qa]))), 4)
                                        for name, (_, qa, _, gear, _, _) in zip(NAMES, self.motors)]}}

    def own_report(self):
        frames, _, _, bad = self.bus()
        return {**super().own_report(), "bus_frames": frames, "bad_commands": bad}

    def hand_pos(self):
        return self.data.site_xpos[self.grasp].copy()

    def lens_pos(self):
        return self.data.site_xpos[self.lens].copy()

    def hand_pose(self) -> dict:
        """The hand point, the heading of the jaws' axis and the fingers' tilt from straight down."""
        rot = self.data.site_xmat[self.grasp].reshape(3, 3)
        x, y = rot[:, 0], rot[:, 1]
        p = self.data.site_xpos[self.grasp]
        return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": math.atan2(float(y[1]), float(y[0])),
                "tilt": math.acos(max(-1.0, min(1.0, -float(x[2]))))}

    def joints(self) -> np.ndarray:
        return self.data.qpos[self.jq].copy()


class Pilot(StationPilot):
    """Drives the arm with send_action targets, the hand straight down.

    A target adds to the joint's place what gravity pulls it back by (`Arm.holding`), the damping's lag (MIT mode damps
    toward 0, not the profile's speed), and an integral once the profile is done. The first move goes by `READY`:
    straight from the limp pose the hand would drag over the base and the board."""

    QDOT, T_MIN = 1.0, 0.5
    ARRIVE_M = 0.006
    KI, I_MAX = 3.0, math.radians(5.0)
    OPEN_M = 0.08
    LOOK_DIST, LOOK_MORE_M = 0.3, 0.06

    def reset(self, case, world, obs):
        super().reset(case, world, obs)
        kit = self.kit
        self.ik = Arm(kit.base_pos, kit.base_yaw)
        self.weight = Arm(kit.base_pos, kit.base_yaw)  # its own, since the planning thread may be using `ik`
        self.lead = np.array([min(KD[n], KD_MAX) / KP[n] for n in JOINTS])
        self.integral = np.zeros(len(JOINTS))
        self.grip_cmd = 0.0
        self.sent: dict | None = None

    def accept(self, cmd):
        if cmd.get("verb") == "send_action":  # passed on as it is
            self.sent = None
        return super().accept(cmd)

    def grip(self, cmd):
        width = float(cmd.get("width", self.OPEN_M))
        self.grip_cmd = 0.0 if shuts(cmd) else joint_deg(GRIPPER, min(FINGER_TRAVEL_M, max(0.0, width / 2)))
        return [self.action()]

    def hand_solver(self, cmd, yaw):
        frame = hand_down(yaw)
        return lambda p, q: self.ik.solve("grasp", p, frame, q)

    def lens_solver(self, target, back):
        return lambda p, q: self.ik.solve("lens", p, looking_at(p, target, -np.array([*back, 0.0])), q)

    def readying(self, move):
        qs, p, _, *lens = move
        via = self.ik.pose(READY, "lens" if lens else "grasp")[0]
        here = self.kit.lens_pos() if lens else self.kit.hand_pos()
        return np.array([qs[0], READY, *qs[1:]]), p, float(np.linalg.norm(via - here) + np.linalg.norm(p - via)), *lens

    def settle(self):
        missed = self.q_goal - self.kit.joints()
        self.integral = np.clip(self.integral + self.KI * self.kit.control_dt * missed, -self.I_MAX, self.I_MAX)

    def holding(self):
        """Arrived, the targets again once the integral has moved one by a hundredth of a degree."""
        if not self.arrived:
            return []
        self.settle()
        last, action = self.sent, self.action()
        if last is not None and all(abs(action[k] - last[k]) < 0.01 for k in action if k != "verb"):
            self.sent = last
            return []
        return [action]

    def action(self, speed=0.0):
        target = self.weight.holding(self.q_goal) + self.lead * speed + self.integral
        self.sent = {"verb": "send_action", f"{GRIPPER}.pos": round(self.grip_cmd, 3),
                     **{f"{n}.pos": round(math.degrees(float(v)), 3) for n, v in zip(JOINTS, target)}}
        return self.sent
