"""The reBot Arm B601-DM (Seeed Studio): a six-joint desktop arm with a parallel gripper and an Intel RealSense D405 on
its wrist, bolted to a station, driven by LeRobot's own `RebotB601Follower` on the arm's PC.

Sources: LeRobot 0.7.0's `rebot_b601_follower` and its DM motor profile, motorbridge 0.5.6's Damiao protocol (which
LeRobot's follower drives the motors through), Seeed's reBot-DevArm repository (its MJCF, meshes and the D405's mount),
and Seeed's datasheet. The interface is LeRobot's: `send_action` takes each joint's target in degrees, clipped to the
soft limits LeRobot's profile sets; `get_observation` reads each motor's position back in degrees. The body and its
motors are rtb/robots/b601/body.py's; its kinematics, for the pilot, rtb/robots/b601/arm.py's.

The arm's PC runs LeRobot 0.7.0, unmodified, in a robot's container of its own on the real clock (rtb/hosts/realtime/;
rtb/robots/b601/realtime.py), in every episode: every action reaches the motors as LeRobot's follower sends it, through
motorbridge and Damiao's USB-CAN bridge on the PC's /dev/ttyACM0, and LeRobot decides everything it decides on the
real arm: the motors' modes, their gains, the soft limits, and when it reads their feedback. This kit is what lies
below it: the bridge and the seven motors on its CAN bus (rtb/kits/damiao.py), answered by the world at the bus's times,
whose commands drive the MuJoCo body and whose feedback is read from it, and the wrist camera's pictures.

- **The kit** is the host's base (`RealtimeKit`, rtb/hosts/realtime/kit.py): it meets the robot's launcher, powers it on
  and boots it on the wall clock, then advances the host before each physics step, the motors' feedback written from
  the body before (`sense`) and their commands put on it after (`follow`).
- **The bus is answered by the devices process** (rtb/robots/b601/devices.py), not by this kit's thread: each motor's
  register file is the tables', where the devices process writes the command the program's frames set and this kit
  writes the motor's angle, speed and torque each step, so a slow physics step makes a reading old and never an answer
  late. What the kit reads of the bus itself (`held`, `frames`) is one sample the process writes.
- **The motors** are the body's actuators, limp at power-on as the real ones are (the arm settles where its sit-down
  pose lets it fall: rtb/robots/b601/arm.py's `limp`), each following its motor's newest command in its mode
  (rtb/robots/b601/motors.py): MIT on the joints and FORCE_POS on the gripper as LeRobot's DM profile sends them, so the
  arm sags under its own weight and what it holds, as the real one does under LeRobot.
- **An unsealed run** is RTB's own hosting, a pilot's, a tools-mode solver's or a cheater's: RTB's relay on the PC
  (rtb/kits/lerobot_relay.py, `relay: true`, which only `kits.wire.relayed` sets) makes LeRobot's follower as an owner's
  script does, sends it each `send_action` and passes each `get_observation`'s state back, which `observe_state`
  gives. A sealed run has no relay, so `send_action` is refused there: a sealed solver logs in to the PC and runs
  LeRobot itself (rtb/robots/b601/wire.py).
- **The camera**: the plant's renderer draws the D405's colour stream, at the case's rate, asked each step of the
  episode, and its frames are the plant's as for any robot (an agent's through RTB's tools, the run's record); on its
  own thread each picture also goes, as RGB, into the ring in the camera's volume (`ring_pictures`), which the feed on
  the PC serves as LeRobot's zmq camera reads it (rtb/kits/zmq_feed.py): the stated change of the camera's source.
- **Its base** is welded where the case's station puts it (`fixed`): it never moves, falls or reports a position.

The pilot (privileged) drives the arm through `send_action` alone: the generic `move_hand_to`, `grip`, `stop` and
`hold`, and `look_at`, which points the wrist camera at a point, each solved on the arm's own model
(rtb/robots/b601/arm.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from rtb.core.profiles import min_jerk, move_duration, progress
from rtb.core.references.station import Jaws
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.relay import JsonLines
from rtb.kits import lerobot_relay
from rtb.kits.damiao import COMMAND, MAPPINGS, MISSING, SENSED, SENSED_AT, Command, to_float, to_uint
from rtb.kits.picture_ring import Pictures, raw_parts, rgb8
from rtb.kits.pilot import Hold, Idle
from rtb.kits.pilot import Pilot as _Pilot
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
# The sit-down pose, the model's zero: the arm folded upright, the wrist straight, the hand off the board and clear of
# the base, where the pilot's first move goes by (`Pilot`)
READY = np.zeros(len(JOINTS))
# The D405's colour stream at 640 x 480 (its 87 x 58 degrees are at 16:9; RTB keeps 58 degrees across the 480 rows)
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
               "the arm's PC, LeRobot's zmq camera serves it (the notes)", "V/M"),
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
                    latency_s=0.07, real_hz=30.0),),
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
        "The D405's colour stream is drawn by RTB's renderer through a pinhole lens. When enabled, aligned depth is a 16-bit PNG in mm (zero invalid). "
        "On the arm's PC, LeRobot reads it with its zmq camera (camera_name `wrist`, at 127.0.0.1:5555), fed from "
        "the world's pictures, where the real arm's D405 is a USB 3 device that LeRobot's RealSense camera reads. "
        "There, and through RTB's tools, a frame comes no sooner than 0.07 s after it is taken (RTB's assumption for "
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
    """An angle as the motor's feedback frame carries it, clamped to its range and truncated to the frame's 16 bits
    (rtb/kits/damiao.py's `encode_feedback`), as motorbridge decodes it: the angle LeRobot reads."""
    pmax = MAPPINGS[MOTORS[name]][0]
    return to_float(to_uint(rad, -pmax, pmax, 16), -pmax, pmax, 16)


class Kit(JsonLines, RealtimeKit):
    sheet = SHEET
    PICTURES_FIXED_SIZE = True
    PICTURES_DEPTH = True
    REALTIME = REALTIME
    DEVICES = "rtb.robots.b601.devices"
    RELAY_SOCKET = lerobot_relay.SOCKET
    SEALED = "a sealed solver runs LeRobot's follower on the arm's PC"
    root = "base_link"
    fixed = True  # bolted to its station
    radius = 0.12  # the base's footprint, 14 x 20 cm
    half_height = 0.35
    camera_sees_self = True  # the wrist camera sees the fingers
    camera_housing = ("wrist_cam",)  # the D405's own shell, which its lens looks out of
    records = False  # a test's: every frame on the bus in the devices process's log, which the test asks it for
    #                  (`bus_log`: "bus ns, h2m or m2h, CAN id, hex", as the world served it)
    # The station's reference's view of the hand (rtb/core/references/station.py's `Jaws`), about its hand point
    # (rtb/robots/b601/body.py's `GRASP`): the fingertips 2.5 cm below it and the palm 4.8 cm above it, the hand
    # point 3 cm over a thing's bottom in a grip (the fingertips 5 mm over the surface), the fingers 10 cm apart open;
    # a carried thing at most 14 cm over the surface, where the arm reaches it, pointing down, over all of the tray
    JAWS = Jaws(tips_m=0.025, palm_m=0.048, grasp_z_m=0.03, open_max_m=0.1, carry_m=0.14)

    def build(self, scene, prefix, pos, yaw):
        child = b601_spec()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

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
        # each motor: its actuator, the joint it drives (its angle there and its speed), its gear, its law and its
        # register file, which is the tables' (`layout`): its command the devices process's, its feedback the plant's
        self.supply_fraction = 1.0
        self.motors = []
        for name, a in zip(NAMES, [*self.act, self.grip_act]):
            joint = int(model.actuator_trnid[a, 0])
            self.motors.append((a, int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]),
                                float(model.actuator_gear[a, 0]), Law(name), self.tables.registers(dev.motor_file(name))))
        # switched off, as at power-on: limp where its sit-down pose lets it fall
        arm, fingers = limp()
        data.qpos[self.jq] = arm
        data.qpos[self.fingers] = fingers

    # ---------------------------------------------------------------- the arm's PC
    def layout(self):
        return dev.layout()

    def devices_config(self, seed):
        return {"records": True} if self.records else {}

    def bus(self) -> tuple[int, int, int, int]:
        """The program's frames on the bus, the enabled motors and the held ones (bit = id - 1), and the frames no motor
        could act on: the devices process's word (rtb/robots/b601/devices.py's `BUS`)."""
        return self.tables.sample(dev.BUS).read()

    def booted(self, host) -> bool:
        """With RTB's relay, once every motor has acted on a command of its mode since it was enabled: the relay's first
        hold, LeRobot's follower connected (the bus's own word). Without it, the PC's units up `SEALED_BOOT_NS` on the
        boot's clock: nothing of the arm's runs until the solver runs it."""
        if self.options.get("relay"):
            return self.bus()[2] == dev.ALL
        return self.steps * self.step_ns >= br.SEALED_BOOT_NS

    def ring_pictures(self, crossing):
        """The wrist camera's pictures for the arm's PC, as the renderer draws them (RGB), which its feed encodes as
        LeRobot's image server does (rtb/kits/zmq_feed.py; the base owns the rest)."""
        return Pictures(crossing, raw_parts(br.CAMERA, *br.CAMERA_SIZE), rgb8(*br.CAMERA_SIZE))

    # ---------------------------------------------------------------- control
    def step_body(self, moment) -> None:
        self.follow()

    def sense_body(self) -> None:
        """Each motor's angle, speed and torque into its register file, in the motor's units: what its feedback frames
        carry until the next step."""
        q, v, force = self.data.qpos, self.data.qvel, self.data.actuator_force
        for a, qa, da, gear, _, mem in self.motors:
            mem[SENSED_AT:SENSED_AT + SENSED.size] = SENSED.pack(gear * float(q[qa]), gear * float(v[da]),
                                                                 float(force[a]))

    def set_supply(self, fraction: float) -> None:
        self.supply_fraction = fraction

    def follow(self) -> None:
        """Each motor's newest command, as the bus left it, its actuator's law for the coming step (motors.py)."""
        m, d, dt = self.model, self.data, self.control_dt
        for a, qa, da, gear, law, mem in self.motors:
            law_now = law.torque(Command.unpack(mem[0:COMMAND.size]), gear * float(d.qpos[qa]), gear * float(d.qvel[da]),
                                 dt, self.supply_fraction)
            m.actuator_gainprm[a, 0] = law_now.gain
            m.actuator_biasprm[a, :3] = (law_now.b0, law_now.b1, law_now.b2)
            m.actuator_forcerange[a] = (-law_now.limit, law_now.limit)
            d.ctrl[a] = law_now.ctrl

    # ---------------------------------------------------------------- reads
    def senses_index(self):
        return [{"name": "motors", "kind": "joints", "names": list(NAMES), "fields": {"position": "degrees"},
                 "carried_by": "each Damiao motor's feedback frame, which LeRobot's get_observation reads"}]

    def senses(self):
        """Each motor's angle as its feedback frame carries it (`_fed_back`), in LeRobot's degrees."""
        return {"motors": {"position": [round(math.degrees(_fed_back(name, gear * float(self.data.qpos[qa]))), 4)
                                        for name, (_, qa, _, gear, _, _) in zip(NAMES, self.motors)]}}

    def own_report(self):
        frames, _, _, bad = self.bus()
        return {**super().own_report(), "bus_frames": frames, "bad_commands": bad}

    def hand_pos(self):
        return self.data.site_xpos[self.grasp].copy()

    def hand_pose(self) -> dict:
        """The hand point, the heading of the jaws' axis and the fingers' tilt from straight down."""
        rot = self.data.site_xmat[self.grasp].reshape(3, 3)
        x, y = rot[:, 0], rot[:, 1]
        p = self.data.site_xpos[self.grasp]
        return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": math.atan2(float(y[1]), float(y[0])),
                "tilt": math.acos(max(-1.0, min(1.0, -float(x[2]))))}

    def joints(self) -> np.ndarray:
        return self.data.qpos[self.jq].copy()

    def fallen(self):
        return False  # bolted down


# ---------------------------------------------------------------- the pilot's goals
@dataclass(frozen=True)
class ArmMove:
    """A move of the arm (`move_hand_to`'s or `look_at`'s): the joints from `t0` for `duration` through the waypoints
    `qs` on one profile, the site `site` to the world point `p`."""
    verb: str
    t0: float
    duration: float
    qs: np.ndarray
    site: str
    p: np.ndarray
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class ArmHeld:
    """A move whose profile is done with its site within ARRIVE_M of its point: the joints held at `q`."""
    verb: str
    q: np.ndarray
    arrived: ClassVar[bool] = True


@dataclass(frozen=True)
class Refused:
    """A move the IK could not solve: the arm held where it was (a move under way stops where its profile had it),
    and not arrived."""
    verb: str
    arrived: ClassVar[bool] = False


_MOVES = frozenset({Hold, ArmMove})  # what a verb may set from any goal
_NEXT: dict[type, frozenset[type]] = {
    Idle: _MOVES | {Refused}, Hold: _MOVES | {Refused}, Refused: _MOVES | {Refused},
    ArmMove: _MOVES | {ArmHeld, Refused}, ArmHeld: _MOVES | {Refused},
}
_BASE_VERBS = ("move_to_point", "follow_path", "rotate", "move_by_speed", "land")


class Pilot(_Pilot):
    """Drives the B601 with send_action targets from its own model's IK (privileged, rtb/robots/b601/arm.py):
    - `move_hand_to {x, y, z, yaw?, line?}`: the hand point to a world point with the fingers straight down and the
      jaws closing across `yaw` (radians; across the way from the base when not given). `line: true` carries the hand
      along the straight line from where it is: the IK is solved every LINE_STEP_M along it, each from the last;
    - `look_at {x, y, z, dist?}`: the wrist camera `dist` from a world point (0.3 m unless given), above it and looking
      at it with its picture upright: the first of `LOOKS` the IK solves, from the base's side of the point, from
      nearly straight over it, then from beyond it (a point near the base);
    - `grip {close, width?}`: shut (the motor squeezes whatever is between the fingers), or open `width` metres
      between the fingers (8 cm unless given);
    - `stop`, `hold`: the joints held where they are.
    A move goes on one minimum-jerk profile through its solutions, at most QDOT rad/s per joint and HAND_V m/s at the
    hand. Each target is sent where the joint is to be, plus what gravity pulls it back by (`Arm.holding`), plus the
    motors' damping over their stiffness times the profile's speed (MIT mode damps toward 0, not toward the
    profile's speed), plus an integral of what is left once the profile is done (KI, at most I_MAX): what any
    developer of the real arm would send, all through send_action. The arm lies limp at power-on, its fingers on the
    board and its palm on its base's shell, and LeRobot's connect holds it there: until a move has taken it through
    `READY`, the sit-down pose with the wrist straight, each move goes by it on the same profile, as a developer's
    first action brings the arm up from where it lay (a move straight from there drags the hand over the base and the
    board, which MIT mode, with no integral, leaves short). The goals: the base's `Idle` and `Hold`, and
    `ArmMove` while a move runs, `ArmHeld` once its site is within ARRIVE_M of its point, `Refused` for a move the IK
    cannot solve, which stops a move under way where it is, so that `arrived` is never a move given before. A base's
    verbs are refused: the arm is bolted down."""
    NEXT = _NEXT
    QDOT, HAND_V, T_MIN = 1.0, 0.25, 0.5
    LINE_STEP_M = 0.01
    ARRIVE_M = 0.006
    KI, I_MAX = 3.0, math.radians(5.0)
    OPEN_M = 0.08
    LOOK_DIST = 0.3
    # where look_at puts the lens: its elevation over the point (degrees), how much further than `dist`, and which side
    # of the point (1 the base's, -1 beyond it), the first the IK solves: near the base, from nearly straight above
    LOOKS = ((55.0, 0.0, 1), (45.0, 0.0, 1), (65.0, 0.0, 1), (55.0, 0.06, 1), (55.0, -0.06, 1), (35.0, 0.0, 1),
             (75.0, 0.0, 1), (85.0, 0.0, 1), (35.0, 0.0, -1))

    def reset(self, case, world, obs):
        self.entity = case.robot.entity
        kit = self.kit
        self.ik = Arm(kit.base_pos, kit.base_yaw)
        self.lead = np.array([min(KD[n], KD_MAX) / KP[n] for n in JOINTS])
        self.integral = np.zeros(len(JOINTS))
        self.q_goal = kit.joints()  # where the profile last put the joints
        self.grip_cmd = 0.0
        self.sent: dict | None = None
        self.readied = False  # whether a move has taken the arm through READY since power-on (the class's text)
        super().reset(case, world, obs)

    def inner_sensors(self):
        return {"hand": self.kit.hand_pose()}

    # ---------------------------------------------------------------- verbs
    def accept(self, cmd):
        verb = cmd.get("verb")
        if verb in _BASE_VERBS:
            raise ValueError(f"the {self.kit.sheet.product} is bolted to its station: it has no base to {verb}")
        if verb == "look_at":
            return self.look(cmd)
        if verb in ("stop", "hold"):
            self.q_goal = self.kit.joints()
        if verb == "send_action":  # the kit's own, passed on as it is: the joints hold the targets it sets
            self.sent = None
        return super().accept(cmd)

    def arm(self, cmd):
        if cmd["verb"] == "grip":
            close = cmd.get("close", cmd.get("state") not in (None, "open"))
            width = float(cmd.get("width", self.OPEN_M))
            self.grip_cmd = 0.0 if close else joint_deg(GRIPPER, min(FINGER_TRAVEL_M, max(0.0, width / 2)))
            return [self._action(self.q_goal, np.zeros(len(JOINTS)))]
        p = np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)
        yaw = cmd.get("yaw")
        if yaw is None:  # across the way from the base: the jaws close side to side as the hand reaches out
            yaw = math.atan2(p[1] - self.ik.base[1], p[0] - self.ik.base[0]) + math.pi / 2
        frame = hand_down(float(yaw))
        q_now = self.kit.joints()
        here = self.kit.data.site_xpos[self.kit.grasp].copy()
        n = max(1, math.ceil(float(np.linalg.norm(p - here)) / self.LINE_STEP_M)) if cmd.get("line") else 1
        qs = [q_now]
        for k in range(1, n + 1):
            q = self.ik.solve("grasp", p if k == n else here + (p - here) * (k / n), frame, qs[-1])
            if q is None:
                return self._refused("move_hand_to")
            qs.append(q)
        return self._move("move_hand_to", np.array(qs), "grasp", p, float(np.linalg.norm(p - here)))

    def look(self, cmd):
        target = np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)
        dist = float(cmd.get("dist", self.LOOK_DIST))
        back = self.ik.base[:2] - target[:2]
        back = back / max(float(np.linalg.norm(back)), 1e-6)
        q_now = self.kit.joints()
        for elevation, more, side in self.LOOKS:
            e, b = math.radians(elevation), side * back
            lens = target + (dist + more) * np.array([b[0] * math.cos(e), b[1] * math.cos(e), math.sin(e)])
            q = self.ik.solve("lens", lens, looking_at(lens, target, -np.array([*b, 0.0])), q_now)
            if q is not None:
                here = self.kit.data.site_xpos[self.kit.lens].copy()
                return self._move("look_at", np.array([q_now, q]), "lens", lens, float(np.linalg.norm(lens - here)))
        return self._refused("look_at")

    def _refused(self, verb: str) -> list[dict]:
        cut = isinstance(self.goal, ArmMove)
        self._to(Refused(verb))
        return [self._action(self.q_goal, np.zeros(len(JOINTS)))] if cut else []

    def _move(self, verb: str, qs: np.ndarray, site: str, p: np.ndarray, travel_m: float) -> list[dict]:
        if not self.readied:  # by READY first, from where the arm lay (the class's text)
            via = self.ik.pose(READY, site)[0]
            here = self.kit.data.site_xpos[self.kit.grasp if site == "grasp" else self.kit.lens]
            travel_m = float(np.linalg.norm(via - here) + np.linalg.norm(p - via))
            qs = np.array([qs[0], READY, *qs[1:]])
        travel = float(np.abs(np.diff(qs, axis=0)).sum(axis=0).max())
        self._to(ArmMove(verb, self.t, move_duration(travel / self.QDOT, travel_m, self.HAND_V, self.T_MIN), qs, site, p))
        return []

    # ---------------------------------------------------------------- each tick
    def drive(self):
        goal = self.goal
        if isinstance(goal, ArmMove):
            qs = goal.qs
            s = progress(self.t, goal.t0, goal.duration)
            u = min_jerk(s) * (len(qs) - 1)  # along the waypoints, on the one profile
            k = min(int(u), len(qs) - 2)
            q = qs[k] + (qs[k + 1] - qs[k]) * (u - k)
            self.readied = self.readied or u >= 1.0  # a move planned before it was readied goes by READY first
            speed = (30.0 * s * s * (1.0 - s) ** 2 / goal.duration) * (len(qs) - 1) * (qs[k + 1] - qs[k])
            self.q_goal = q
            if s >= 1.0:
                self._integrate(q)
                site = self.kit.grasp if goal.site == "grasp" else self.kit.lens
                if float(np.linalg.norm(self.kit.data.site_xpos[site] - goal.p)) < self.ARRIVE_M:
                    self._to(ArmHeld(goal.verb, q))
            return [self._action(q, speed)]
        if isinstance(goal, ArmHeld):
            self._integrate(goal.q)
            return self._resend(goal.q)
        return []  # idle or holding: the motors hold the last targets

    def _integrate(self, q) -> None:
        dt = self.kit.control_dt
        self.integral = np.clip(self.integral + self.KI * dt * (np.asarray(q) - self.kit.joints()), -self.I_MAX,
                                self.I_MAX)

    def _resend(self, q) -> list[dict]:
        """The holding targets again where the integral moved one of them by a hundredth of a degree or more."""
        action = self._action(q, np.zeros(len(JOINTS)), commit=False)
        if self.sent is not None and all(abs(action[k] - self.sent[k]) < 0.01 for k in action if k != "verb"):
            return []
        self.sent = action
        return [action]

    def _action(self, q, speed, commit: bool = True) -> dict:
        target = self.ik.holding(q) + self.lead * speed + self.integral
        action = {"verb": "send_action", **{f"{n}.pos": round(math.degrees(float(v)), 3) for n, v in zip(JOINTS, target)},
                  f"{GRIPPER}.pos": round(float(self.grip_cmd), 3)}
        if commit:
            self.sent = action
        return action

    def velocity(self, vx, vy, vz, wz):
        raise ValueError(f"the {self.kit.sheet.product} has no base")

    def halt(self):
        self.q_goal = self.kit.joints()
        return [self._action(self.q_goal, np.zeros(len(JOINTS)))]
