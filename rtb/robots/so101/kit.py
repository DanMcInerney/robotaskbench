"""The SO-101 follower arm (The Robot Studio, Hugging Face LeRobot): a five-joint desktop arm with a gripper and a
camera on its wrist, bolted to a station, driven by LeRobot's own `SO101Follower` on the arm's PC: the device level, on
the bus RTB already answers for LeKiwi, whose arm it is.

Sources: LeRobot 0.6.1's `so_follower` (its config, its follower and the Feetech bus it drives the servos through), its
SO-101 guide, The Robot Studio's SO-ARM100 repository and bill of materials, and Menagerie's SO-101 model (Apache-2.0),
unchanged (rtb/kits/so101_arm.py). The interface is LeRobot's: `send_action` takes each joint's target in degrees and
the gripper's from 0 to 100; `get_observation` reads them back.

The arm's PC runs LeRobot 0.6.1, unmodified, in a robot's container of its own on the real clock (rtb/hosts/realtime/;
rtb/robots/so101/realtime.py), in every episode: every action reaches the servos as LeRobot's follower sends it, over
the Feetech bus on the PC's /dev/ttyACM0, and LeRobot decides everything it decides on the real arm: the servos' mode
and gains, the gripper's torque limits, when it reads them. This kit is what lies below it: the six STS3215 servos on
that bus (rtb/kits/sts3215.py), answered by the world at the wire's times, whose goals drive the MuJoCo body and whose
positions are read from it, and the wrist camera's pictures.

- **The kit** is the host's base (`RealtimeKit`, rtb/hosts/realtime/kit.py): it meets the robot's launcher, powers it on
  and boots it on the wall clock, then advances the host before each physics step, the servos read from the body before
  (`sense_body`) and their goals put on it after (`step_body`).
- **The bus is answered by the devices process** (rtb/robots/so101/devices.py), not by this kit's thread: the servos'
  six register files are the tables', where this kit writes each step's present positions and reads the goals the
  program's writes set, so a slow physics step makes a reading old and never an answer late.
- **The servos** are the SO-101's (rtb/kits/so101_arm.py): their torque is off at power-on, and the arm lies limp where
  an owner sets it down folded (`limp`), until LeRobot's follower connects and turns it on; under physics basic each then
  holds its goal as the model's position servo, under calibrated as BAM's STS3215 law.
- **An unsealed run** is RTB's own hosting: RTB's relay on the PC (rtb/kits/lerobot_relay.py) makes LeRobot's follower,
  sends it each `send_action` and passes each observation's state back (rtb/hosts/realtime/relay.py's `JsonLines`). A
  sealed run has no relay: its solver logs in to the PC and runs LeRobot itself (rtb/robots/so101/wire.py).
- **The camera**: the plant's renderer draws it at the case's rate, and each picture also goes, as RGB, into the ring in
  the camera's volume (`ring_pictures`), which the feed on the PC serves as LeRobot's zmq camera reads it
  (rtb/kits/zmq_feed.py). It looks out where Menagerie's model has its wrist camera, The Robot Studio's mount on the
  fixed jaw, its picture upright (the body `lens`: `so101_spec`), as LeKiwi's wrist camera, on the same mount, gives it.
- **Its base** is welded where the case's station puts it (`fixed`): it never moves, falls or reports a position.

The pilot (privileged) drives the arm through `send_action` alone: `move_hand_to`, `grip`, `stop` and `hold`, and
`look_at`, which points the wrist camera at a point, each solved on the arm's own model (rtb/mujoco/robots/arm_ik.py),
on the real clock off the world's thread (`Pilot`).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import mujoco
import numpy as np

from rtb.core.profiles import min_jerk, move_duration, progress
from rtb.core.references.station import Jaws
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.relay import JsonLines
from rtb.kits import lerobot_relay, so101_arm
from rtb.kits.picture_ring import Pictures, raw_parts, rgb8
from rtb.kits.pilot import Hold, Idle
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.sheet import Arg, Camera, Sensor, Sheet, StateField
from rtb.kits.sheet import Command as SheetCommand
from rtb.kits.so101_arm import GRIP_HI, GRIP_LO
from rtb.kits.sts3215 import MISSING, Servo
from rtb.mujoco.assets import attach, copy_options
from rtb.mujoco.robots.arm_ik import ARM, CAMERA, GAP, GRIP, GRIP_OPEN, REST, ArmKinematics
from rtb.robots.lekiwi.kit import WRIST_FOVY

from . import devices as dev
from . import realtime as sr
from .wire import REALTIME

# As an owner sets the arm down with its servos off: the shoulder on its stop, the elbow folded, the gripper shut on the
# board, where it settles in `LIMP_S` (`limp`)
FOLDED = np.array([0.0, -1.745, 1.6, 1.2, 0.0, GRIP_LO])
LIMP_S = 2.0
# The lens's axes in Menagerie's wrist camera's frame (columns): it looks along the camera's -z, and the picture's up is
# the camera's -x, so the picture is upright, 480 wide and 640 tall (rtb/robots/lekiwi/kit.py's text: the camera is
# turned in its mount)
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
                     "with its own position loop, at LeRobot's P of 16, so the arm sags a little under its own "
                     "weight."),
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
                    (0.0, 0.0, 0.0), 0.0, 480, 640, ev="V/M", latency_s=0.1, real_hz=30.0),),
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


def so101_spec(calibrated: bool = False) -> mujoco.MjSpec:
    """The arm (rtb/kits/so101_arm.py's `spec`) with the body `lens` where Menagerie's wrist camera is, its axes
    `LENS_AXES`: a kit's first camera looks along its body's +x, the picture's up its +z (rtb/kits/sheet.py's
    `Camera`)."""
    s = so101_arm.spec(calibrated)
    cam = s.camera(CAMERA)
    quat = np.asarray(cam.quat, float) / np.linalg.norm(cam.quat)
    rot, lens = np.zeros(9), np.zeros(4)
    mujoco.mju_quat2Mat(rot, quat)
    mujoco.mju_mat2Quat(lens, (rot.reshape(3, 3) @ LENS_AXES).ravel())
    cam.parent.add_body(name="lens", pos=list(cam.pos), quat=list(lens))
    return s


@functools.lru_cache(maxsize=2)
def limp(calibrated: bool) -> tuple[float, ...]:
    """The five joints and the jaw where the arm comes to rest with its servos' torque off, on a board flush with its
    base, as a station's surface is: the arm at power-on. Set down `FOLDED`, it settles for `LIMP_S` with the physics'
    own limp servos (basic's actuators following their joints, so only damping slows them; calibrated's giving no torque), the
    shoulder on its stop and the gripper on the board in front of the base, about 18 cm out; it moves under 0.0005 rad/s
    after, both ways. (Set down with the shoulder off its stop, the arm crept seven times as fast under basic and fell
    forward onto its jaw under calibrated.)"""
    spec = so101_arm.spec(calibrated)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.0, 1.0, 0.1], contype=1, conaffinity=1)
    m = spec.compile()
    d = mujoco.MjData(m)
    q = [int(m.joint(n).qposadr[0]) for n in (*ARM, GRIP)]
    act = [m.actuator(n).id for n in (*ARM, GRIP)]
    d.qpos[q] = FOLDED
    for _ in range(round(LIMP_S / m.opt.timestep)):
        d.ctrl[act] = 0.0 if calibrated else d.qpos[q]
        mujoco.mj_step(m, d)
    return tuple(float(d.qpos[i]) for i in q)


class Kit(JsonLines, RealtimeKit):
    sheet = SHEET
    REALTIME = REALTIME
    DEVICES = "rtb.robots.so101.devices"
    RELAY_SOCKET = lerobot_relay.SOCKET
    SEALED = "a sealed solver runs LeRobot's follower on the arm's PC"
    root = "base"
    fixed = True  # bolted to its station
    radius = 0.1  # the base's footprint about the pan axis (Menagerie's meshes: 14 x 11 cm)
    camera_sees_self = True  # the wrist camera sees the jaws
    records = False  # a test's: every packet on the bus in the devices process's log, which the test asks it for
    #                  (`bus_log`: "host ns, h2s or s2h, hex", as the world served it)
    PHYSICS_CALIBRATED = ("arm servos",)  # each servo BAM's STS3215 (rtb/kits/sts3215_law.py), as LeKiwi's arm's
    # The station's reference's view of the hand (rtb/core/references/station.py's `Jaws`), about its hand point,
    # arm_ik.py's TCP: the jaws' lowest point 2.1 cm under it (the fixed jaw's lowest box, Menagerie's collision
    # geometry), so 1 mm over the surface in a grip (with 4 mm, 112 of the stations' 120 reference runs passed, to 114);
    # the fixed jaw's tips 3.25 cm to one side of it, the jaws GAP's widest apart, the palm 4.5 cm over it; a carried
    # thing kept at most 12 cm over the surface, where the hand reaches over all of the tray, tilted at its far side; a
    # held thing leaning up to 20 degrees across the jaws (the most of the stations' things in their puts was 18.6, a
    # tin, whose bottom then stood on the rim); and a thing put down at most 35 cm from the base. At a put's height the
    # hand reaches 28 to 30 cm out pointing straight down, and 35 to 36 cm within 15 degrees of it: a tray's far corner,
    # 38 to 39 cm out, takes 30 degrees or more, and a tin let go of there, tilted past the 38 degrees at which it
    # stands, tipped onto the rim (the arm's IK at the four stations' trays, and the reference's runs, 2 December 2026)
    JAWS = Jaws(tips_m=0.021, palm_m=0.045, grasp_z_m=0.022, open_max_m=float(GAP[-1, 1]), carry_m=0.12,
                fixed_m=0.0325, lean_deg=20.0, reach_m=0.35)

    def build(self, scene, prefix, pos, yaw):
        child = so101_spec(self.physics == "calibrated")
        copy_options(child, scene, noslip_iterations=3)  # the SO-101's options, plus noslip for grasps, as LeKiwi's
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.arm = ArmKinematics(model, data, prefix, arm_body=model.body(prefix + "base").id)
        self.joint_range = np.array([model.joint(prefix + n).range for n in ARM])
        # switched off, as at power-on: limp where an owner set it down, until the first step's servos (`step_body`)
        q = limp(self.physics == "calibrated")
        data.qpos[[*self.arm.jq, self.arm.gq]] = q
        data.ctrl[[*self.arm.act, self.arm.gact]] = 0.0 if self.physics == "calibrated" else q
        # each servo's register file is the tables' (`layout`), set up here, before the devices process exists
        self.servos = {c["id"]: Servo(c["id"], c["homing_offset"], c["range_min"], c["range_max"],
                                      mem=self.tables.registers(dev.servo_file(c["id"])))
                       for c in self.calibration().values()}
        self.arm_servos = so101_arm.Servos(self.servos, self.arm, self.physics == "calibrated")
        self.motor_probes = self.arm_servos.probes

    # ---------------------------------------------------------------- the arm's PC
    def layout(self):
        return dev.layout()

    def devices_config(self, seed):
        return {"records": True} if self.records else {}

    def calibration(self) -> dict:
        """LeRobot's calibration file for the arm (what `SO101Follower.calibrate` writes): the SO-101's
        (rtb/kits/so101_arm.py). docker/so101/calibration.json is this, which tests/test_so101_realtime.py holds it
        to."""
        return so101_arm.calibration(self.joint_range, [*ARM, GRIP])

    @property
    def looping(self) -> bool:
        """LeRobot's follower has read the servos with every torque on: the devices process's word."""
        return bool(self.tables.sample(dev.BUS).read()[1])

    def booted(self, host) -> bool:
        """With RTB's relay, once its follower has connected and read the servos (`looping`). Without it, the PC's units
        up `SEALED_BOOT_NS` on the boot's clock: nothing of the arm's runs until the solver runs it."""
        if self.options.get("relay"):
            return self.looping
        return self.steps * self.step_ns >= sr.SEALED_BOOT_NS

    def start(self, case, seed):
        """The servos as the physics holds them at power-up (each goal where it is), then the base's boot."""
        self.arm_servos.sense()
        for s in self.servos.values():
            s.hold()
        super().start(case, seed)

    def ring_pictures(self, crossing):
        """The wrist camera's pictures for the arm's PC, as the renderer draws them (RGB), which its feed encodes as
        LeRobot's image server does (rtb/kits/zmq_feed.py; the base owns the rest)."""
        w, h = sr.CAMERA_SIZE
        enc = rgb8(w, h)

        def _fit_rgb8(rgb, views=None):
            if rgb.shape != (h, w, 3):
                from PIL import Image

                rgb = np.asarray(Image.fromarray(np.ascontiguousarray(rgb)).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)
            return enc(rgb, views)

        return Pictures(crossing, raw_parts(sr.CAMERA, w, h), _fit_rgb8)

    # ---------------------------------------------------------------- control
    def angular_controls(self):
        return self.arm_servos.angular_controls()

    def set_supply(self, fraction: float) -> None:
        if self.arm_servos.laws:
            self.arm_servos.supply_v = so101_arm.SUPPLY_V * fraction
        else:
            super().set_supply(fraction)

    def sense_body(self) -> None:
        self.arm_servos.sense()

    def step_body(self, moment) -> None:
        self.arm_servos.follow(self.control_dt)

    # ---------------------------------------------------------------- reads
    def senses_index(self):
        """The six servos' present positions, as their registers hold them for the follower's reads
        (rtb/record/senses.py)."""
        return [{"name": "servos", "kind": "joints", "names": [*ARM, GRIP], "fields": {"position": "steps"},
                 "carried_by": "Present_Position: the STS3215s' registers on the serial bus, which LeRobot's "
                               "get_observation reads"}]

    def senses(self):
        return {"servos": {"position": [self.servos[i].present()[0] for i in sorted(self.servos)]}}

    def own_report(self):
        return {**super().own_report(), "bus_packets": self.tables.sample(dev.BUS).read()[0]}

    def hand_pos(self):
        return self.arm.hand_pos()

    def hand_pose(self) -> dict:
        """The hand point, the heading of the jaws' axis toward the moving jaw, and the fingers' tilt from straight
        down."""
        h = self.arm.hand()
        return {"x": float(h[0]), "y": float(h[1]), "z": float(h[2]), "yaw": float(h[3]), "tilt": float(h[4])}

    def joints(self) -> np.ndarray:
        return self.data.qpos[self.arm.jq].copy()

    def fallen(self):
        return False  # bolted down


# ---------------------------------------------------------------- the pilot's goals
@dataclass(frozen=True)
class ArmMove:
    """A move of the arm (`move_hand_to`'s or `look_at`'s): the joints from `t0` for `duration` through the waypoints
    `qs` on one profile, the hand point or the lens (`lens`) to the world point `p`."""
    verb: str
    t0: float
    duration: float
    qs: np.ndarray
    lens: bool
    p: np.ndarray
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class ArmPlanning:
    """A move asked for on the real clock, whose joints `plan` solves off the world's thread (`Pilot`): the servos hold
    their last targets until it has, and the move is not arrived."""
    verb: str
    plan: Future
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class ArmHeld:
    """A move whose profile is done with its point within ARRIVE_M: the joints held at `q`."""
    verb: str
    q: np.ndarray
    arrived: ClassVar[bool] = True


@dataclass(frozen=True)
class Refused:
    """A move the IK could not solve: the arm held where it was (a move under way stops where its profile had it),
    and not arrived."""
    verb: str
    arrived: ClassVar[bool] = False


_MOVES = frozenset({Hold, ArmMove, ArmPlanning})  # what a verb may set from any goal
_NEXT: dict[type, frozenset[type]] = {
    Idle: _MOVES | {Refused}, Hold: _MOVES | {Refused}, Refused: _MOVES | {Refused},
    ArmPlanning: _MOVES | {Refused}, ArmMove: _MOVES | {ArmHeld, Refused}, ArmHeld: _MOVES | {Refused},
}
_BASE_VERBS = ("move_to_point", "follow_path", "rotate", "move_by_speed", "land")


class Pilot(_Pilot):
    """Drives the SO-101 with send_action targets from its own model's IK (privileged, rtb/mujoco/robots/arm_ik.py):
    - `move_hand_to {x, y, z, yaw?, tilt?, line?}`: the hand point to a world point with the fingers down, or tilted
      outward as little as the arm needs to reach (`tilt`, in degrees, takes one exactly), the moving jaw toward `yaw`
      (radians; across the way from the base when not given). `line: true` carries the hand along the straight line from
      where it is: the IK is solved every LINE_STEP_M along it, each from the last;
    - `look_at {x, y, z, dist?}`: the wrist camera `dist` from a world point (LOOK_DIST unless given), above it and
      looking at it: the first of `LOOKS` the IK solves, from the base's side of the point at its elevations, then from
      beyond it (a point near the base);
    - `grip {close, width?}`: shut (the servo squeezes whatever is between the jaws), or open `width` metres between
      them (GRIP_OPEN's 7 cm unless given);
    - `stop`, `hold`: the joints held where they are.
    A move goes on one minimum-jerk profile through its solutions, at most QDOT rad/s per joint and HAND_V m/s at the
    hand, as LeKiwi's arm's. Every action names all six servos: where the profile has the joints, and the gripper's
    newest target. The arm lies limp at power-on with its gripper on the board, against the shoulder, and LeRobot's
    connect holds it there: until a move has taken it through `REST`, the hand pulled in and up, each move goes by it on
    the same profile, as a developer's first action lifts the arm from where it lay, the elbow unfolded first
    (`unfolded`): straight from the limp pose, a shoulder or a wrist servo that leads the elbow's presses the gripper
    into the shoulder, and the arm jams there (2 December 2026, the first moves at the four stations). The goals: the
    base's `Idle` and `Hold`, and `ArmMove` while a move runs, `ArmHeld` once its point is within ARRIVE_M, `Refused`
    for a move the IK cannot solve, which stops a move under way where it is, so that `arrived` is never a move given
    before. A base's verbs are refused: the arm is bolted down.

    On the real clock (`kit.host`: a stack's world, whose physics steps wait for their moments on the wall), a move's
    joints are solved off the world's thread, on the process's one planning thread (`_planner`): `ArmPlanning` holds
    the servos' last targets until they are, and the move runs from that tick. A line's IK takes up to 0.3 s at a
    station's far places, where each centimetre's point tries all 11 starts at a tilt that fails before one that works,
    and a world may run no more than its robot's 75 ms late: solved on its thread, every pick of the stations'
    references was void, the world 94 to 289 ms late (2 December 2026, on DGX Sparks). Beside a 2 ms loop of physics
    steps, that thread delayed the loop 0.3 ms at the most (MuJoCo lets go of Python's lock as it computes). In process
    each move is solved at once, as before, so a run there repeats to the bit."""
    NEXT = _NEXT
    QDOT, HAND_V, T_MIN = 1.5, 0.25, 0.4
    LINE_STEP_M = 0.01
    ARRIVE_M = 0.01
    LOOK_DIST = 0.2
    # where look_at puts the lens: its elevation over the point (degrees), how much further than `dist`, and which side
    # of the point (1 the base's, -1 beyond it), the first the IK solves
    LOOKS = ((55.0, 0.0, 1), (45.0, 0.0, 1), (65.0, 0.0, 1), (55.0, 0.04, 1), (55.0, -0.04, 1), (35.0, 0.0, 1),
             (75.0, 0.0, 1), (85.0, 0.0, 1), (35.0, 0.0, -1))

    def reset(self, case, world, obs):
        self.entity = case.robot.entity
        self.q_goal = self.kit.joints()  # where the profile last put the joints
        self.grip_cmd = _percent(float(self.kit.data.qpos[self.kit.arm.gq]))
        self.readied = False  # whether a move has taken the arm through REST since power-on (the class's text)
        self.base_xyz = self.kit.arm.base()[0]  # bolted: read once, not from the IK's data while a plan uses it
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
            self.q_goal = np.array([math.radians(float(cmd.get(f"{n}.pos", math.degrees(q))))
                                    for n, q in zip(ARM, self.q_goal)])
            if cmd.get(f"{GRIP}.pos") is not None:
                self.grip_cmd = float(cmd[f"{GRIP}.pos"])
        return super().accept(cmd)

    def arm(self, cmd):
        kit = self.kit
        if cmd["verb"] == "grip":
            close = cmd.get("close", cmd.get("state") not in (None, "open"))
            rad = GRIP_OPEN if "width" not in cmd else float(np.interp(float(cmd["width"]), GAP[:, 1], GAP[:, 0]))
            self.grip_cmd = 0.0 if close else _percent(rad)
            return [self._action(self.q_goal)]
        p = np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)
        yaw = cmd.get("yaw")
        if yaw is None:  # across the way from the base: the jaws close side to side as the hand reaches out
            yaw = math.atan2(p[1] - self.base_xyz[1], p[0] - self.base_xyz[0]) + math.pi / 2
        tilts = {} if cmd.get("tilt") is None else {"tilts": (float(cmd["tilt"]),)}
        q_now = kit.joints()
        here = kit.arm.hand_pos()
        n = max(1, math.ceil(float(np.linalg.norm(p - here)) / self.LINE_STEP_M)) if cmd.get("line") else 1
        return self._planned("move_hand_to", functools.partial(self._hand, p, float(yaw), tilts, q_now, here, n))

    def _hand(self, p: np.ndarray, yaw: float, tilts: dict, q_now: np.ndarray, here: np.ndarray,
              n: int) -> tuple | None:
        """`move_hand_to`'s joints at `n` points to `p`, each solved from the last's: what `_move` takes, or None where
        a point has none."""
        qs = [q_now]
        for k in range(1, n + 1):
            # the commanded point itself at the end: here + (p - here) can miss it by an ulp
            q = self.kit.arm.solve(p if k == n else here + (p - here) * (k / n), yaw, qs[-1], either_way=False,
                                   **tilts)
            if q is None:
                return None
            qs.append(q)
        return np.array(qs), False, p, float(np.linalg.norm(p - here))

    def look(self, cmd):
        target = np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)
        dist = float(cmd.get("dist", self.LOOK_DIST))
        here = self.kit.arm.camera()[0]
        return self._planned("look_at", functools.partial(self._look, target, dist, self.kit.joints(), here))

    def _look(self, target: np.ndarray, dist: float, q_now: np.ndarray, here: np.ndarray) -> tuple | None:
        """`look_at`'s joints: the first lens of `LOOKS` the IK solves, as what `_move` takes, or None where none."""
        back = self.base_xyz[:2] - target[:2]
        back = back / max(float(np.linalg.norm(back)), 1e-6)
        for elevation, more, side in self.LOOKS:
            e, b = math.radians(elevation), side * back
            lens = target + (dist + more) * np.array([b[0] * math.cos(e), b[1] * math.cos(e), math.sin(e)])
            q = self.kit.arm.look(lens, target, q_now)
            if q is not None:
                return np.array([q_now, q]), True, lens, float(np.linalg.norm(lens - here))
        return None

    def _planned(self, verb: str, plan: Callable[[], tuple | None]) -> list[dict]:
        """The move whose joints `plan` solves: at once in process, and on the real clock off the world's thread, the
        servos holding their last targets meanwhile (the class's text)."""
        if self.kit.host is None:
            return self._take(verb, plan())
        self._to(ArmPlanning(verb, _planner().submit(plan)))
        return []

    def _take(self, verb: str, planned: tuple | None) -> list[dict]:
        return self._refused(verb) if planned is None else self._move(verb, *planned)

    def _refused(self, verb: str) -> list[dict]:
        cut = isinstance(self.goal, ArmMove)
        self._to(Refused(verb))
        return [self._action(self.q_goal)] if cut else []

    def _move(self, verb: str, qs: np.ndarray, lens: bool, p: np.ndarray, travel_m: float) -> list[dict]:
        if not self.readied:  # by REST first, from where the arm lay, the elbow unfolded first (the class's text)
            qs = np.array([qs[0], unfolded(qs[0]), REST, *qs[1:]])
        travel = float(np.abs(np.diff(qs, axis=0)).sum(axis=0).max())
        duration = move_duration(travel / self.QDOT, travel_m, self.HAND_V, self.T_MIN)
        self._to(ArmMove(verb, self.t, duration, qs, lens, p))
        return []

    # ---------------------------------------------------------------- each tick
    def drive(self):
        goal = self.goal
        if isinstance(goal, ArmPlanning):
            if not goal.plan.done():
                return []  # the servos hold their last targets
            self._take(goal.verb, goal.plan.result())  # the move from this tick, or refused: no action of its own
            goal = self.goal
        if isinstance(goal, ArmMove):
            qs = goal.qs
            s = progress(self.t, goal.t0, goal.duration)
            u = min_jerk(s) * (len(qs) - 1)  # along the waypoints, on the one profile
            k = min(int(u), len(qs) - 2)
            self.q_goal = qs[k] + (qs[k + 1] - qs[k]) * (u - k)
            self.readied = self.readied or u >= 1.0  # a move planned before it was readied goes by REST first
            if s >= 1.0:
                at = self.kit.arm.camera()[0] if goal.lens else self.kit.arm.hand_pos()
                if float(np.linalg.norm(at - goal.p)) < self.ARRIVE_M:
                    self._to(ArmHeld(goal.verb, self.q_goal))
            return [self._action(self.q_goal)]
        return []  # idle, holding or held: the servos hold the last targets

    def _action(self, q) -> dict:
        return {"verb": "send_action", **{f"{n}.pos": round(math.degrees(float(v)), 3) for n, v in zip(ARM, q)},
                f"{GRIP}.pos": round(float(self.grip_cmd), 3)}

    def velocity(self, vx, vy, vz, wz):
        raise ValueError(f"the {self.kit.sheet.product} has no base")

    def halt(self):
        self.q_goal = self.kit.joints()
        return [self._action(self.q_goal)]


@functools.cache
def _planner() -> ThreadPoolExecutor:
    """The thread this process's SO-101 pilots solve their moves on, on the real clock (`Pilot`): one, so that one
    plan at a time uses an arm's IK data, and none of them the world's thread."""
    return ThreadPoolExecutor(1, thread_name_prefix="rtb-so101-plan")


def unfolded(q: np.ndarray) -> np.ndarray:
    """The joints `q` with the elbow at REST's: the first stage of the move that readies the arm (`Pilot`), which takes
    the gripper off the shoulder before anything else moves (4.5 mm a tenth of a radian from the limp pose)."""
    out = np.array(q, dtype=float)
    out[ARM.index("elbow_flex")] = REST[ARM.index("elbow_flex")]
    return out


def _percent(jaw_rad: float) -> float:
    """The jaw servo's angle as LeRobot's gripper.pos: 0 shut to 100 open over its travel (rtb/kits/so101_arm.py)."""
    return float(np.clip(100.0 * (jaw_rad - GRIP_LO) / (GRIP_HI - GRIP_LO), 0.0, 100.0))
