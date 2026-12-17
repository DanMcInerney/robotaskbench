"""LeKiwi (Hugging Face LeRobot): an SO-101 arm on a three-omniwheel base, driven by LeRobot's own LeKiwi host.

Sources: LeRobot's `rtb/robots/lekiwi/kit.py`,
`config_lekiwi.py` and `so_follower.py`, its LeKiwi and SO-101 docs, and The Robot Studio's SO-101 bill of materials.
The interface is LeRobot's: one action holds the base's body velocity (x.vel, y.vel in m/s, theta.vel in degrees/s) and
the arm's position targets (degrees; the gripper 0-100); the observation holds the arm's positions, the base's
body-frame velocity read back from its wheels, and the cameras.

The robot's onboard program is LeRobot 0.6.1's own host (`lekiwi_host`), unmodified, in a robot's container of its own
on the real clock (rtb/hosts/realtime/), in every
episode: every action reaches it as `LeKiwiClient` sends it, and everything the robot does, it decides: the 30 Hz loop,
the 500 ms watchdog that stops the base, the actions it drops, the wheel kinematics and the arm's calibration. This kit
is what lies below it: nine STS3215 servos on its serial bus (rtb/kits/sts3215.py), answered by the world at the wire's
times, whose goals drive the MuJoCo body and whose presents are read from it, and the cameras' pictures.

- **The kit** is the host's base (`RealtimeKit`, rtb/hosts/realtime/kit.py): it meets the robot's launcher, powers it on
  and boots it on the wall clock, then advances the host before each physics step, the servos read from the body before
  and their goals put on it after.
- **The bus is answered by the devices process** (rtb/robots/lekiwi/devices.py),
  not by this kit's thread: the servos' nine register files are the tables', and this kit's plant side writes each
  step's presents (Present_Position and Present_Velocity, `sense_servos`) and reads the goals the host's writes set
  (`follow_servos`), the only registers it ever touches, so a slow physics step makes a present old and never an answer
  late. What the kit reads of the bus itself (`looping`, `packets`) is one sample the process writes.
- **An unsealed run** is RTB's own hosting, a pilot's, a tools-mode solver's or a cheater's: RTB's relay on the robot
  (lekiwi.realtime's `RELAY`, `relay: true`, which only `kits.wire.relayed` sets) sends `send_action` as LeKiwiClient
  does and passes each observation's state back, which `observe_state` gives. A sealed run has no relay, so
  `send_action` is refused there: a sealed solver's own LeKiwiClient drives the host.

Body: Menagerie's SO-101 (Apache-2.0) on a 0.3 m round chassis. LeRobot uses 5 cm to convert wheel speeds
to m/s. The nominal VEX 4 inch wheel gives 5.08 cm. Neither the encoders nor the solver see chassis truth.
Under basic the wheels follow a lagged goal and the base has synthetic drift. Under calibrated the STS velocity loop
drives a shaft per wheel. The same tire shear pushes the chassis at floor height and loads each shaft.
Three frictionless skids at the wheel positions supply individual normal loads, including load transfer.
The rolling model assumes stationary supporting surfaces and averages over roller transitions.

The 7.4 V STS3215, 345:1 gearing, is one model choice. LeKiwi also comes in 12 V builds. The motor
and reflected inertia come from the arm's BAM fit. That fit is not a measurement of velocity mode,
wheel backdrive, rolling drag or tire grip. No separate roller meshes, contacts or MuJoCo DOFs are needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import mujoco
import numpy as np

from rtb.core.materials import contact_pair, resolve_material, rolling_resistance
from rtb.core.odometry import MotionError
from rtb.core.profiles import min_jerk, move_duration, progress
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.relay import JsonLines
from rtb.kits.base import body_twist
from rtb.kits.picture_ring import Pictures
from rtb.kits.pilot import NEXT, VERBS, Arrived
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits import so101_arm, sts3215_law
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet, StateField
from rtb.kits.so101_arm import GRIP_HI, GRIP_LO, STEPS_PER_RAD
from rtb.kits.sts3215 import Servo
from rtb.mujoco.assets import attach, copy_options
from rtb.mujoco.attachments import duel_kit
from rtb.mujoco.robots.arm_ik import ARM, GAP, GRIP, GRIP_OPEN, ArmKinematics

from . import devices as dev
from . import realtime as lr
from .wire import REALTIME

WHEEL_R, BASE_R = 0.05, 0.125
WHEEL_ANGLES = np.radians(np.array([240.0, 0.0, 120.0]) - 90.0)
KIN = np.array([[math.cos(a), math.sin(a), BASE_R] for a in WHEEL_ANGLES])  # body (x, y, theta) -> wheel m/s
_WHEEL_AXES = KIN.tolist()  # scalar arithmetic in the per-wheel loop
STEPS_PER_DEG = 4096.0 / 360.0
CHASSIS_R, CHASSIS_Z0, CHASSIS_Z1 = 0.15, 0.03, 0.12  # the round chassis: radius, bottom and top above the floor
ARM_X = 0.07  # the arm's base, ahead of the centre on the top plate
LOOP_HZ = 30.0  # the host's max_loop_freq_hz
LIN_GAIN, ANG_GAIN = 60.0, 4.0  # the base's velocity servo: N per m/s, N m per rad/s
FORCE_MAX, TORQUE_MAX = 40.0, 8.0
WHEEL_IDS = (7, 8, 9)  # left, back, right (LeKiwi's motor ids)
# basic only: what the base does against what its wheels say (RTB's assumptions; LeRobot and the BOM publish none, except the
# wheel, a VEX 4 inch omniwheel): the wheel's true radius against LeRobot's 0.05 m, per-episode scale errors of the
# chassis against the wheels (along, across, turning), white noise on the distance, and a heading that veers by an
# angle per metre driven (its sign and size drawn once); the same on every floor
WHEEL_R_TRUE = 0.0508
SLIP = dict(scale_sd=0.03, cross_sd=0.05, turn_scale_sd=0.05, noise=0.01)
VEER_SD = 0.03  # rad per metre driven
# The wheel servos' Present_Velocity: a lag behind Goal_Velocity (LeRobot sets the servos' acceleration to 254, so
# short) and read noise: a constant and a fraction of the speed (ticks/s; RTB's assumptions)
SERVO_TAU_S = 0.03  # basic only
SERVO_NOISE, SERVO_NOISE_FRAC = 3.0, 0.01
# Physics calibrated analytical 3-omniwheel STS3215 motor + surface traction constants
WHEEL_KV = 0.65  # estimated duty per (rad/s) velocity-loop error
WHEEL_MASS = 0.05  # kg, estimated, carried by each skid
WHEEL_INERTIA = sts3215_law.ARMATURE + 0.5 * WHEEL_MASS * WHEEL_R_TRUE**2  # kg m², solid disk + reflected rotor
# The cameras: the BOM's two USB cameras are one model, whose lens RTB takes to see 50 degrees across 480 pixels. The
# wrist one is turned 90 degrees in its mount (LeRobot's ROTATE_90), so its frame is 480 wide and 640 tall, and the
# field across its 640 pixels is vertical
FRONT_FOVY = 50.0
WRIST_FOVY = math.degrees(2.0 * math.atan(math.tan(math.radians(FRONT_FOVY / 2.0)) * 640.0 / 480.0))  # 63.7

_joint_args = tuple(Arg(f"arm_{n}.pos", unit="degrees", lo=-180.0, hi=180.0, default=None, clamp=True,
                        doc=f"{n.replace('_', ' ')} target") for n in ARM)
SHEET = Sheet(
    id="lekiwi",
    # Its reference's time over a way (rtb/core/estimate.py): least squares over the 185 Go, Dock and Find tasks
    # recorded for it in tests/baselines/ on 27 November 2026 whose ways the case's people keep clear of, and the
    # `margin` that puts the estimate over every one of them with a tenth to spare. A `find_s` under nothing is what
    # the fit takes back of the reference's wait for a thing that is a mover, counted in full (`estimate._wait_s`).
    # `python -m rtb dev pace --robot lekiwi` gives these numbers again from the baselines in the tree, and how they stand.
    pace=Pace(start_s=3.37, speed_mps=0.2591, dock_s=0.46, leg_s=1.29, find_s=-1.35, margin=1.19),
    product="LeKiwi",
    maker="Hugging Face LeRobot (SIGRobotics-UIUC design; kits from Seeed Studio)",
    category="low-cost, open-source mobile manipulator",
    price="Base kit $225.73 at RobotShop (on demand, A) or $260 wired (AIFITLAB, A); plus an SO-101 follower arm "
          "($121.94 in parts, V) and a Raspberry Pi 5: about $450-550 built (RTB's sum)",
    sold="Sold as kits and parts (Seeed Studio and resellers; several listings out of stock, A)",
    interface="LeRobot (Python, Apache-2.0): the LeKiwi host on the robot's Raspberry Pi and a client on a laptop "
              "(`LeKiwiClient`, given the Pi's address), over ZeroMQ: actions pushed to port 5555 as JSON, "
              "observations pushed from port 5556 (a JSON header of the state, then a JPEG for each camera) at up to "
              "30 Hz; Feetech STS3215 servos on one serial bus. Local",
    body="A 0.3 m round chassis on three omniwheels (4 inch VEX wheels, 0.125 m from the centre; LeRobot's kinematics "
         "assume a 5 cm radius), so it drives in any "
         "direction and turns in place; LeRobot's speed presets go up to 0.3 m/s and 90 degrees/s. An SO-101 arm "
         "(5 joints and a gripper) on the top plate, its base 0.125 m above the floor and 7 cm ahead of the centre",
    pose="None: the base reports its body-frame velocity as the wheel servos read it, not a position. A developer "
         "integrates it, and the wheels slip",
    capabilities=frozenset({"base.planar", "arm", "gripper"}),
    commands=(
        Command("send_action", "velocity",
                (Arg("x.vel", unit="m/s", lo=-1.0, hi=1.0, doc="forward"),
                 Arg("y.vel", unit="m/s", lo=-1.0, hi=1.0, doc="left"),
                 Arg("theta.vel", unit="degrees/s", lo=-360.0, hi=360.0, doc="counter-clockwise"),
                 *_joint_args,
                 Arg(f"arm_{GRIP}.pos", lo=0.0, hi=100.0, default=None, clamp=True, doc="0 closed, 100 open")),
                "LeKiwi.send_action: the base's body velocity (required) and the arm's targets (any of the six; the "
                "rest keep theirs). An action with no arm target is dropped, as LeRobot 0.6.1's host drops it on "
                "the real robot (its write of no goals raises, and it logs 'Message fetching failed'): send the "
                "arm's targets with every action, the ones it holds included. If a wheel would exceed its speed "
                "limit, all three are slowed together. The host commands zero speed 0.5 s after the last action it took."),
    ),
    sensors=(
        Sensor("front", "camera", "USB camera, 640 x 480 at 30 fps (MJPG), on the chassis front, rotated 180 degrees "
               "in LeRobot's config", 30.0, "rendered at the case's rate; 50 degrees vertical, tipped 10 degrees "
               "down, as the LeKiwi repository's URDF and printed base camera mount hold it", "V/M"),
        Sensor("wrist", "camera", "USB camera, 480 x 640 at 30 fps (MJPG), on the gripper, rotated 90 degrees in "
               "LeRobot's config", 30.0, "rendered with the front camera, by the same renderer at the case's rate; "
               "where Menagerie's SO-101 has its wrist camera (`wrist_cam`, on the fixed jaw's camera mount, looking "
               "past the jaw tips); 64 degrees vertical and 50 across: the front's lens, turned (lens: RTB's "
               "assumption)", "V/M"),
        Sensor("servos", "encoders", "STS3215: 12-bit magnetic encoders (4096 steps, 0.088 degrees); position, speed, "
               "load, voltage, current and temperature on the bus (LeRobot reads positions and wheel speeds)", LOOP_HZ,
               "nine emulated STS3215s that LeRobot's own host reads over its serial bus: the MuJoCo joint "
               "positions in whole encoder steps and noisy wheel speeds. Physics calibrated uses shaft motion under "
               "load, basic a lagged speed command", "V/M"),
    ),
    state=(
        StateField("arm_<joint>.pos", "the six servo positions: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, "
                   "wrist_roll (degrees, 0 at the model's zero) and gripper (0 closed, 100 open), in encoder steps",
                   "", LOOP_HZ),
        StateField("x.vel, y.vel, theta.vel", "the base's body-frame velocity from the wheel servos' Present_Velocity "
                   "through LeRobot's kinematics (what the wheels do, not what the chassis does)", "m/s, degrees/s",
                   LOOP_HZ),
    ),
    cameras=(Camera("front", "640 x 480 at 30 fps, on the chassis front", FRONT_FOVY, "base", (0.14, 0.0, 0.08),
                    -10.0, 640, 480, ev="M", latency_s=0.1, real_hz=30.0),
             # posed as Menagerie's SO-101 poses its own wrist camera, so its pos and pitch go unused; captured
             # 640 x 480 and turned 90 degrees clockwise, as LeRobot's config turns it
             Camera("wrist", "480 x 640 at 30 fps, on the gripper, looking past the jaws", WRIST_FOVY,
                    "arm/camera_mount", (0.0, 0.0, 0.0), 0.0, 480, 640, ev="V/M", latency_s=0.1,
                    model_camera="arm/wrist_cam", rotate=90, real_hz=30.0)),
    notes=(
        "The robot runs LeRobot 0.6.1's own host program (lekiwi_host), unmodified, on the real clock, on a computer "
        "held to a Raspberry Pi 5's four CPUs: its loop, its watchdog and what it drops are LeRobot's. Only its servos "
        "and cameras are emulated: the servo bus answers at 1 Mbps as the servos do, and the two USB cameras are "
        "LeRobot's zmq camera, fed the pictures the simulation draws.",
        "Its loop's time is the host's own on this computer, which is not a Raspberry Pi 5's: its bus reads, its JPEG "
        "encoding and its send take what they take here, and a loop that takes longer than 33 ms delays the next, as "
        "on the robot.",
        "Camera frames come in get_observation as images with no capture time; RTB assumes a frame reaches the host "
        "no sooner than 0.1 s after it is taken (USB and the MJPG decode), and the host's network link adds its own delay.",
        "Call get_observation in a fast loop, and keep the newest: LeRobot's link queues what you don't read, so a client "
        "that reads a few times a second gets state and pictures about a second old. The images it returns are RGB, "
        "as LeRobot's client decodes them: OpenCV's imwrite, which expects BGR, saves red as blue.",
        "The VEX 4 inch wheels have a nominal radius of 5.08 cm. LeRobot assumes 5 cm. Physics calibrated uses "
        "7.4 V STS3215s, a velocity loop, wheel inertia, gearbox drag and surface-dependent traction. "
        "The velocity loop and rolling resistance are estimates. Physics basic uses lag and synthetic drift.",
        "The velocity read back is what the wheels did, so it can drift from the chassis motion. The wheels "
        "can slip against a wall. LeRobot's laptop client has only send_action and get_observation. The "
        "host commands zero speed after 0.5 s without an action.",
        "Arm positions are whole encoder steps as LeRobot reads them (360/4095 degrees a step; the gripper, 1/1245 "
        "of its travel).",
        "Degrees are measured from the Menagerie model's zero, where RTB's calibration puts LeRobot's zero; a real "
        "arm's zero comes from its own calibration.",
        "Both cameras are drawn by one renderer, the wrist one just after the front one, at the case's rate: each "
        "observation's two frames show the same moment.",
        "The wrist camera is where Menagerie's SO-101 model has it (The Robot Studio's camera mount on the fixed jaw); "
        "LeKiwi's own wrist mounts, for its webcam or Arducam, are not modelled. Its lens is taken to be the "
        "front's (the BOM lists two of one camera), turned 90 degrees.",
    ),
    sources=("https://huggingface.co/docs/lerobot/lekiwi",
             "https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/robots/lekiwi/lekiwi.py",
             "https://github.com/SIGRobotics-UIUC/LeKiwi/blob/efa608d7ee5a495a4803b1d28cd0c955b4f1e033/BOM.md",
             "https://akizukidenshi.com/goodsaffix/STS3215-C001%20SEPC.pdf",
             "https://github.com/TheRobotStudio/SO-ARM100"),
)


def body_from_wheels(raw: np.ndarray) -> np.ndarray:
    """LeRobot's _wheel_raw_to_body, the wheels' speeds (ticks/s) as the body's (x m/s, y m/s, theta degrees/s): how
    the chassis moves under them, before the real wheel's radius and the slip."""
    wheel_lin = np.radians(np.asarray(raw, float) / STEPS_PER_DEG) * WHEEL_R
    x, y, th = np.linalg.solve(KIN, wheel_lin)
    return np.array([x, y, math.degrees(th)])


def lekiwi_spec(calibrated: bool = False) -> mujoco.MjSpec:
    """LeKiwi's body (the module's text); with `calibrated`, physics calibrated's arm (rtb/kits/so101_arm.py's `spec`)."""
    s = mujoco.MjSpec()
    s.modelname = "lekiwi"
    arm = so101_arm.spec(calibrated)
    copy_options(arm, s, noslip_iterations=3)  # the SO-101's options, plus noslip for grasps
    base = s.worldbody.add_body(name="base", pos=[0, 0, CHASSIS_Z0])
    base.add_freejoint(name="root")
    h = (CHASSIS_Z1 - CHASSIS_Z0) / 2
    base.add_geom(name="chassis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CHASSIS_R, h], pos=[0, 0, h],
                  mass=2.2, rgba=[0.92, 0.92, 0.9, 1])
    visual = {"contype": 0, "conaffinity": 0, "mass": 0}
    base.add_geom(name="top_plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CHASSIS_R - 0.01, 0.003],
                  pos=[0, 0, 2 * h + 0.003], rgba=[0.15, 0.15, 0.16, 1], **visual)
    for i, a in enumerate(WHEEL_ANGLES):  # drawn where LeRobot's kinematics put them: drive direction a, so the
        phi = a - math.pi / 2             # wheel sits at a - 90 degrees, its axle pointing at the centre
        radius = WHEEL_R_TRUE if calibrated else WHEEL_R
        base.add_geom(name=f"wheel{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, 0.012],
                      pos=[BASE_R * math.cos(phi), BASE_R * math.sin(phi), radius - CHASSIS_Z0],
                      zaxis=[math.cos(phi), math.sin(phi), 0], rgba=[0.1, 0.1, 0.1, 1], **visual)
    for i, a in enumerate(WHEEL_ANGLES - math.pi / 2 if calibrated else np.radians([0.0, 120.0, 240.0])):
        radius = BASE_R if calibrated else 0.11
        base.add_geom(name=f"skid{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012],
                      pos=[radius * math.cos(a), radius * math.sin(a), -CHASSIS_Z0 + 0.012], friction=[0, 0, 0],
                      condim=1, priority=1, mass=WHEEL_MASS, rgba=[0.3, 0.3, 0.3, 1])
    base.add_site(name="drive", pos=[0, 0, -CHASSIS_Z0 if calibrated else 0.02])
    for name, gear, lim in (("drive_x", [1, 0, 0, 0, 0, 0], FORCE_MAX), ("drive_y", [0, 1, 0, 0, 0, 0], FORCE_MAX),
                            ("drive_yaw", [0, 0, 0, 0, 0, 1], TORQUE_MAX)):
        s.add_actuator(name=name, target="drive", trntype=mujoco.mjtTrn.mjTRN_SITE, gear=gear,
                       ctrllimited=not calibrated, ctrlrange=[-lim, lim])
    base.add_geom(name="lens", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.016, 0.012],
                  pos=[CHASSIS_R - 0.004, 0, 0.08], rgba=[0.03, 0.03, 0.04, 1], **visual)
    s.attach(arm, prefix="arm/", frame=base.add_frame(pos=[ARM_X, 0, CHASSIS_Z1 - CHASSIS_Z0 + 0.006]))
    return s


class JpegPairs(Pictures):
    """LeKiwi's pairs. Their report keeps the two names its own ring gave the time a pair's JPEGs take, beside the
    kits' own, for who reads them from result.json (`plant.pictures`)."""

    def report(self) -> dict:
        found = super().report()
        return {**found, "encode_ms": found["convert_ms"], "max_encode_ms": found["max_convert_ms"]}


class Kit(JsonLines, RealtimeKit):
    sheet = SHEET
    REALTIME = REALTIME
    DEVICES = "rtb.robots.lekiwi.devices"
    RELAY_SOCKET = lr.REFERENCE_SOCKET
    SEALED = "a sealed solver drives LeKiwi with LeKiwiClient"
    radius = CHASSIS_R + 0.02
    half_height = 0.35
    root = "base"
    camera_sees_self = True
    records = False  # a test's: every packet on the bus in the devices process's log, which the test asks it for (`bus_log`)
    #                  ("host ns, h2s or s2h, hex", as the world served it)

    # The balloon duel's (rtb/mujoco/attachments.py), in the base's frame (0.03 m above the floor; its top plate 0.09 above
    # that): the balloon on a stalk leaning back from the plate's rear, its centre 0.35 m above the floor, behind the arm;
    # the needle's mast on the plate's front right, clear of the arm at rest (whose parts lie within about 9 cm of the
    # centre line, the wrist camera's mount on its left), the tip 0.28 m ahead of the centre, beyond the jaws' 0.23.
    ATTACHMENTS = duel_kit("base", stalk_from=(-0.10, 0.0, 0.09), balloon_at=(-0.16, 0.0, 0.32),
                           mast_from=(0.08, -0.11, 0.09), needle_tip=(0.28, -0.11, 0.32))

    # physics calibrated: BAM STS3215 arm servos with torque/current/overload limits + surface-dependent omniwheel traction
    PHYSICS_CALIBRATED = ("arm servos", "omniwheel traction")

    def build(self, scene, prefix, pos, yaw):
        child = self.fitted(lekiwi_spec(calibrated=self.physics == "calibrated"))
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        # the SO-101's kinematics on the moving base (the pilot's privileged IK, the hand's pose), at its rest pose
        self.arm = ArmKinematics(model, data, prefix + "arm/", arm_body=model.body(prefix + "arm/base").id)
        self.arm.rest()
        self.joint_range = np.array([model.joint(prefix + "arm/" + n).range for n in ARM])
        self.drive = np.array([model.actuator(prefix + n).id for n in ("drive_x", "drive_y", "drive_yaw")])
        data.ctrl[self.drive] = 0.0
        self.wheel_speed = np.zeros(3)  # shaft speeds in encoder ticks/s
        self._wheel_pos = [0.0] * 3
        self._skids = {model.geom(prefix + f"skid{i}").id: i for i in range(3)}
        self._cf_buf = np.zeros(6)
        if self.physics == "calibrated":
            self.wheel_slipping = [False] * 3
            self._wheel_mat = resolve_material(self.options.get("wheel_material"), default="omni_roller")
            self._laws = [sts3215_law.Law(0.0) for _ in WHEEL_IDS]
            # Bound the impulse that cancels slip. Three contacts share one chassis. Their translation
            # and yaw axes are orthogonal, with pitch/roll lever h. Use only the chassis inertia as a
            # conservative lower bound, even with an extended or moving arm.
            root = self.view.root
            inertia = min(model.body_inertia[root])
            height = model.body_ipos[root, 2] + CHASSIS_Z0
            translation = 1 / model.body_mass[root] + height**2 / inertia
            turning = BASE_R**2 / inertia
            self._contact_mass = float(1 / (3 * max(translation, turning) + WHEEL_R_TRUE**2 / WHEEL_INERTIA))
        else:
            self.wheel_raw = np.zeros(3)
            self.slip = MotionError(rng, **SLIP)
            self.veer = VEER_SD * float(rng.standard_normal())
            self.want = np.zeros(3)
        self.read_rng = rng.spawn(1)[0]
        self._sample_time = None
        cal = self.calibration()
        # each servo's register file is the tables' (`layout`), set up here, before the devices process exists, and then the
        # plant's presents and the host's writes
        self.servos = {c["id"]: Servo(c["id"], c["homing_offset"], c["range_min"], c["range_max"],
                                      mem=self.tables.registers(dev.servo_file(c["id"])))
                       for c in cal.values()}
        # the arm's six on the body; under physics calibrated each one's law, from where its joint is at rest
        self.arm_servos = so101_arm.Servos(self.servos, self.arm, self.physics == "calibrated")
        self.motor_probes = self.arm_servos.probes

    # ---------------------------------------------------------------- the robot's computer
    def layout(self):
        return dev.layout()

    def devices_config(self, seed):
        return {"records": True} if self.records else {}

    @property
    def looping(self) -> bool:
        """The host's loop has read its servos with every torque on (`booted`): the devices process's word."""
        return bool(self.tables.sample(dev.BUS).read()[1])

    @property
    def packets(self) -> int:
        """The host's packets on the bus, as the devices process counted them."""
        return self.tables.sample(dev.BUS).read()[0]

    def booted(self, host) -> bool:
        """The host's loop has begun (the world's own view of its bus: lekiwi.realtime's text)."""
        return self.looping

    def ring_pictures(self, crossing):
        """The cameras' pairs for the robot, as their JPEGs, made on the renderer's thread (lekiwi.realtime's text; the
        base owns the rest)."""
        cam_opt = self.options.get("camera")
        q = int(cam_opt["quality"]) if isinstance(cam_opt, dict) and "quality" in cam_opt else lr.FEED_QUALITY
        return JpegPairs(crossing, lr.PARTS, lambda rgb, views: lr.jpeg_pair(rgb, views, quality=q))

    def start(self, case, seed):
        """The servos as the physics holds them at power-up (each goal where it is), then the base's boot."""
        self.sense_servos(self.servos)
        for s in self.servos.values():
            s.hold()
        super().start(case, seed)

    def calibration(self) -> dict:
        """LeRobot's calibration file for these servos (what `LeKiwi.calibrate` writes): the arm's six as the SO-101's
        (rtb/kits/so101_arm.py), the wheels a full turn."""
        cal = so101_arm.calibration(self.joint_range, [f"arm_{n}" for n in (*ARM, GRIP)])
        for sid, wheel in zip(WHEEL_IDS, ("left", "back", "right")):
            cal[f"base_{wheel}_wheel"] = so101_arm.entry(sid, 0, 0, 4095)
        return cal

    def set_supply(self, fraction: float) -> None:
        if self.arm_servos.laws:
            self.arm_servos.supply_v = sts3215_law.SUPPLY_V * fraction
        else:
            super().set_supply(fraction)

    def angular_controls(self):
        return self.arm_servos.angular_controls()

    def sense_servos(self, servos: dict[int, Servo]) -> None:
        """The servos' presents from the physics now: the arm's positions in whole encoder steps, the wheels' speeds
        (Present_Velocity, ticks/s, with read noise)."""
        if servos is self.servos:
            self.arm_servos.sense()
        else:
            so101_arm.sense(servos, self.data.qpos, self.arm)
        if self._sample_time != self.data.time:
            self._noise = (SERVO_NOISE + SERVO_NOISE_FRAC * np.abs(self.wheel_speed)) * self.read_rng.standard_normal(3)
            self._sample_time = self.data.time
        for i, sid in enumerate(WHEEL_IDS):
            law = self._laws[i] if self.physics == "calibrated" else None
            servos[sid].sense(round(self._wheel_pos[i]) % 4096, round(float(self.wheel_speed[i] + self._noise[i])), law)

    def follow_servos(self) -> None:
        self.arm_servos.follow(self.control_dt)
        if self.physics != "calibrated":
            for i, sid in enumerate(WHEEL_IDS):
                sv = self.servos[sid].snapshot()
                self.wheel_raw[i] = sv.goal_velocity() if sv.torque and sv.velocity_mode else 0

    def sense_body(self) -> None:
        self.sense_servos(self.servos)

    def _wheel_loads(self) -> list[float]:
        """The last solved normal loads (N), including transfer under acceleration or a moving arm."""
        loads = [0.0] * 3
        # Read the pair and normal columns without building Python objects for each MjContact.
        contacts = self.data.contact
        for ci, (g1, g2) in enumerate(zip(contacts.geom1, contacts.geom2)):
            if g1 in self._skids:
                wheel, other, up = self._skids[g1], g2, -contacts.frame[ci, 2]
            elif g2 in self._skids:
                wheel, other, up = self._skids[g2], g1, contacts.frame[ci, 2]
            else:
                continue
            # Vertical support on uneven ground. Basic physics requires wheel contact.
            if self.physics != "calibrated":
                up = float(abs(up) >= .35)
            if up <= 0 or self.model.geom_bodyid[other] in self.view.bodies:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, self._cf_buf)
            loads[wheel] += max(0.0, float(up * self._cf_buf[0]))
        return loads

    def step_body(self, moment) -> None:
        """The servos' goals on the body for the step."""
        h = self.control_dt
        self.follow_servos()
        if self.physics == "calibrated":
            self._step_base_calibrated(h)
            return
        # Clamp raw ticks/s to STS3215 max no-load speed (~3400 ticks/s) and gate drive on actual ground contact
        w_clamped = np.clip(self.wheel_raw, -3400.0, 3400.0)
        self.wheel_speed += (w_clamped - self.wheel_speed) * (1.0 - math.exp(-h / SERVO_TAU_S))
        self._drive(h)
        if sum(self._wheel_loads()) <= 0.1:
            self.data.ctrl[self.drive] = 0.0
            return
        lin, ang = body_twist(self.view)
        err = np.array([self.want[0] - lin[0], self.want[1] - lin[1], self.want[2] - ang[2]])
        self.data.ctrl[self.drive] = np.clip(err * np.array([LIN_GAIN, LIN_GAIN, ANG_GAIN]),
                                             [-FORCE_MAX, -FORCE_MAX, -TORQUE_MAX], [FORCE_MAX, FORCE_MAX, TORQUE_MAX])

    def _step_base_calibrated(self, dt: float) -> None:
        """A shaft per wheel, driven by motor torque and the tire reaction. MuJoCo integrates the base."""
        loads = self._wheel_loads()
        smap = getattr(self, "surface_map", None)
        scale = float(smap.friction_scale) if smap is not None else 1.0
        lin, ang = body_twist(self.view)
        vx = float(lin[0] - CHASSIS_Z0 * ang[1])
        vy = float(lin[1] + CHASSIS_Z0 * ang[0])
        wz = float(ang[2])
        volts = self.arm_servos.supply_v
        fx = fy = yaw = 0.0
        for gid, i in self._skids.items():
            sv, law = self.servos[WHEEL_IDS[i]].snapshot(), self._laws[i]
            omega = float(self.wheel_speed[i]) / STEPS_PER_RAD
            goal = sv.goal_velocity() / STEPS_PER_RAD
            cap = sv.max_torque_ratio
            active = law.powered(sv.torque and sv.velocity_mode, cap, volts)
            dv = sv.acceleration_steps_s2 * dt / STEPS_PER_RAD
            if not active:
                law.target_speed = omega
            elif dv:
                law.target_speed += min(dv, max(-dv, goal - law.target_speed))
            else:
                law.target_speed = goal
            duty = (sts3215_law.KT * law.target_speed / volts + WHEEL_KV * (law.target_speed - omega)) if active else 0.0
            torque = law.drive(duty, omega, active, dt, max_torque_ratio=cap,
                               current_limit_a=sv.protection_current_a, overload_threshold=sv.overload_threshold,
                               protective_torque=sv.protective_torque_ratio, protection_time_s=sv.protection_time_s,
                               volts=volts)

            load = loads[i]
            self.wheel_slipping[i] = False
            if load:
                x, y = self.data.geom_xpos[gid, :2]
                surface = smap.surface_at(float(x), float(y)) if smap is not None else "wood"
                mu = contact_pair(self._wheel_mat, surface).mu_slide * scale
                c_rr = rolling_resistance(self._wheel_mat, surface)
                tx, ty, r = _WHEEL_AXES[i]
                # Along the shaft's rolling direction, shear brakes the faster side. Across it,
                # the little rollers turn freely except for rolling drag. Limit both impulses
                # by the local friction cone and the relative motion left to dissipate.
                rim = omega * WHEEL_R_TRUE
                along = vx * tx + vy * ty + wz * r
                across = -vx * ty + vy * tx
                speed = math.hypot(rim, across)
                drag = min(min(c_rr, mu) * load / speed, self._contact_mass / dt) if speed else 0.0
                limit = mu * load
                lateral = -drag * across
                available = math.sqrt(max(0., limit**2 - lateral**2))
                stick = self._contact_mass * (rim - along) / dt
                traction = min(available, max(-available, stick))
                self.wheel_slipping[i] = abs(stick) > available
                torque -= (traction + drag * rim) * WHEEL_R_TRUE
                fx += tx * traction - ty * lateral
                fy += ty * traction + tx * lateral
                yaw += r * traction

            # Implicit Coulomb and viscous losses, even with power off. Friction cannot reverse rotation.
            momentum = WHEEL_INERTIA * omega + dt * torque
            moving = max(0.0, abs(momentum) - dt * sts3215_law.FRICTION)
            speed_new = math.copysign(moving, momentum) / (WHEEL_INERTIA + dt * sts3215_law.VISCOUS)
            self.wheel_speed[i] = speed_new * STEPS_PER_RAD
            self._wheel_pos[i] += (omega + speed_new) * (0.5 * dt * STEPS_PER_RAD)
        self.data.ctrl[self.drive] = (fx, fy, yaw)

    def _drive(self, dt: float) -> None:
        """The body velocity the chassis is driven to: the wheels' speeds through the real wheel, with slip."""
        x, y, th = body_from_wheels(self.wheel_speed)  # LeRobot's kinematics, which assume a 5 cm wheel
        k = WHEEL_R_TRUE / WHEEL_R
        vx, vy, w = x * k, y * k, math.radians(th) * k
        w += self.veer * math.hypot(vx, vy)  # a heading that veers with the distance driven
        self.want = np.array(self.slip.apply(vx * dt, vy * dt, w * dt, dt)) / dt

    # ---------------------------------------------------------------- reads
    def senses_index(self):
        """The nine servos' present positions and the wheels' speeds, as their registers hold them for the host's reads
        (rtb/record/senses.py)."""
        names = [n for n, c in sorted(self.calibration().items(), key=lambda kv: kv[1]["id"])]
        bus = "the STS3215s' registers on the serial bus, read by lekiwi_host and sent in its observation"
        return [{"name": "servos", "kind": "joints", "names": names, "fields": {"position": "steps"},
                 "carried_by": "Present_Position: " + bus},
                {"name": "wheels", "kind": "joints", "names": names[-len(WHEEL_IDS):], "fields": {"speed": "steps/s"},
                 "carried_by": "Present_Velocity: " + bus}]

    def senses(self):
        s = self.servos
        return {"servos": {"position": [s[i].present()[0] for i in sorted(s)]},
                "wheels": {"speed": [s[i].present()[1] for i in WHEEL_IDS]}}

    def own_report(self):
        out = {**super().own_report(), "bus_packets": self.packets}
        if self.pictures is not None:  # the ring's side, in any phase as LeKiwi's report has always had it (the base's
            out["pictures"] = self.pictures.report()  # is the episode's); the renderer's own is the plant's `camera`
        return out

    def hand_pos(self):
        return self.data.site_xpos[self.arm.tcp].copy()

    def hand_pose(self) -> dict:
        h = self.arm.hand()
        return {"x": float(h[0]), "y": float(h[1]), "z": float(h[2]), "yaw": float(h[3]), "tilt": float(h[4])}

    def fallen(self):
        return self.view.up_z() < 0.3


@dataclass(frozen=True)
class ArmMove:
    """`move_hand_to`'s goal while the arm moves: the joints from `t0` for `duration` through the waypoints `qs` on one
    profile, the hand to `p`."""
    t0: float
    duration: float
    qs: np.ndarray
    p: np.ndarray
    verb: ClassVar[str] = "move_hand_to"
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class ArmHeld:
    """An arm move that has arrived, its profile done with the hand within ARRIVE_HAND of its point: the servos hold its
    last targets, the joints `q`."""
    q: np.ndarray
    verb: ClassVar[str] = "move_hand_to"
    arrived: ClassVar[bool] = True


@dataclass(frozen=True)
class Refused:
    """A `move_hand_to` the IK could not solve, given where a goal had been reached: still, and not arrived."""
    verb: ClassVar[str] = "move_hand_to"
    arrived: ClassVar[bool] = False


_VERBS = VERBS | {ArmMove}
_NEXT = {**{goal: moves | {ArmMove} for goal, moves in NEXT.items()},
         ArmMove: _VERBS | {ArmHeld}, ArmHeld: _VERBS | {Refused}, Arrived: _VERBS | {Refused}, Refused: _VERBS}


class Pilot(_Pilot):
    """Drives LeKiwi's base with send_action velocities (re-sent every 0.2 s: the host stops the base after 0.5 s),
    and its arm with send_action joint targets from the SO-101's IK (privileged), on a minimum-jerk profile at most
    1.5 rad/s per joint and 0.25 m/s at the hand, as RTB's arm moves. Every action holds all six of the arm's targets
    (LeRobot 0.6.1's host drops one with none): where the arm was at the start, then where it was last sent, by the
    pilot or by a send_action passed through (a case's `setup`).

    `move_hand_to` may also give `tilt` (degrees from straight down, outward: 90 has the fingers, and what they hold,
    pointing ahead), which the IK then takes exactly instead of the least of its tilts that works, and `line: true`,
    which carries the hand along the straight line from where it is: the IK is solved every LINE_STEP_M along it, each
    from the last, so the arm keeps one shape, and the joints pass through those solutions on the one profile, its
    duration their summed travel at QDOT. A line the IK breaks on is refused as an unreachable point is: not arrived.

    The arm's goals are the base's (pilot.py) and three more: `ArmMove`, a move on its profile; `ArmHeld` once it has
    arrived, the servos holding its last targets; and `Refused`, an unreachable `move_hand_to` given where a goal had
    been reached, the base's `Arrived` or an `ArmHeld` (one given while the base or the arm moves leaves that move going
    on, not arrived). `stop` and `hold` end an arm move, moving or held, where the arm is."""
    NEXT = _NEXT
    VMAX, WMAX, VY_MAX = 0.25, 1.2, 0.25
    HOLONOMIC = True  # three omniwheels: it drives in any direction
    ARRIVE_M, ARRIVE_YAW = 0.03, 0.03
    PASS_M = 0.12
    TURN_IN_PLACE = 0.4
    QDOT, HAND_V, T_MIN = 1.5, 0.25, 0.4
    LINE_STEP_M = 0.01
    ARRIVE_HAND = 0.02  # the servos sag about 1.5 cm with the arm reaching out to the floor

    def reset(self, case, world, obs):
        self.base_v = np.zeros(3)
        self.entity = case.robot.entity  # the side's kit, in a match, before the base's reset reads it
        q = self.kit.data.qpos
        self.joint_cmd = {f"arm_{n}.pos": float(math.degrees(q[j])) for n, j in zip(ARM, self.kit.arm.jq)}
        self.grip_cmd = 100.0 * (float(q[self.kit.arm.gq]) - GRIP_LO) / (GRIP_HI - GRIP_LO)
        super().reset(case, world, obs)

    def inner_sensors(self):
        return {"hand": self.kit.hand_pose()}

    def velocity(self, vx, vy, vz, wz):
        self.base_v = np.array([vx, vy, math.degrees(wz)])
        return [self._action()]

    def _action(self) -> dict:
        return {"verb": "send_action", "x.vel": float(self.base_v[0]), "y.vel": float(self.base_v[1]),
                "theta.vel": float(self.base_v[2]), **self.joint_cmd, f"arm_{GRIP}.pos": self.grip_cmd}

    def arm(self, cmd):
        verb = cmd["verb"]
        if verb == "grip":
            close = cmd.get("close", cmd.get("state") not in (None, "open"))
            # open as RTB's SO-101 opens (0.8 rad, a 7 cm gap): wide open, the moving jaw swings into a cup
            self.grip_cmd = 0.0 if close else round(100.0 * (GRIP_OPEN - GRIP_LO) / (GRIP_HI - GRIP_LO), 2)
            if "width" in cmd:
                rad = float(np.interp(float(cmd["width"]), GAP[:, 1], GAP[:, 0]))
                self.grip_cmd = float(np.clip(100.0 * (rad - GRIP_LO) / (GRIP_HI - GRIP_LO), 0, 100))
            return [self._action()]
        p = np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)
        arm = self.kit.arm
        q_now = self.kit.data.qpos[arm.jq].copy()
        arm.sync()  # the arm's base moves with the chassis
        tilts = {} if cmd.get("tilt") is None else {"tilts": (float(cmd["tilt"]),)}
        here = self.kit.data.site_xpos[arm.tcp].copy()
        dist = float(np.linalg.norm(p - here))
        n = max(1, math.ceil(dist / self.LINE_STEP_M)) if cmd.get("line") else 1
        qs = [q_now]
        for k in range(1, n + 1):
            # the commanded point itself at the end: here + (p - here) can miss it by an ulp
            q = arm.solve(p if k == n else here + (p - here) * (k / n), cmd.get("yaw"), qs[-1], **tilts)
            if q is None:
                if self.goal.arrived:
                    self._to(Refused())
                return []
            qs.append(q)
        qs = np.array(qs)
        travel = float(np.abs(np.diff(qs, axis=0)).sum(axis=0).max())
        dur = move_duration(travel / self.QDOT, dist, self.HAND_V, self.T_MIN)
        self._to(ArmMove(self.t, dur, qs, p))
        return []

    def drive(self):
        goal = self.goal
        if isinstance(goal, ArmMove):
            qs, p = goal.qs, goal.p
            s = progress(self.t, goal.t0, goal.duration)
            u = min_jerk(s) * (len(qs) - 1)  # along the waypoints, on the one profile
            k = min(int(u), len(qs) - 2)
            q = qs[k] + (qs[k + 1] - qs[k]) * (u - k)
            self._arm_at(q)
            if s >= 1.0 and np.linalg.norm(self.kit.data.site_xpos[self.kit.arm.tcp] - p) < self.ARRIVE_HAND:
                self._to(ArmHeld(q))
            return [self._action()]
        if isinstance(goal, ArmHeld):
            self._arm_at(goal.q)
            return []  # the servos hold the last targets
        return super().drive()

    def _arm_at(self, q) -> None:
        """The arm's targets the joints `q`, the base still."""
        self.joint_cmd = {f"arm_{n}.pos": float(math.degrees(v)) for n, v in zip(ARM, q)}
        self.base_v = np.zeros(3)

    def accept(self, cmd):
        verb = cmd.get("verb")
        if verb == "send_action":  # the kit's own, passed on as it is: the arm holds the targets it sets
            self.joint_cmd.update({k: float(v) for k, v in cmd.items() if k in self.joint_cmd})
            if cmd.get(f"arm_{GRIP}.pos") is not None:
                self.grip_cmd = float(cmd[f"arm_{GRIP}.pos"])
        if verb in ("stop", "hold") and isinstance(self.goal, (ArmMove, ArmHeld)):
            q = self.kit.data.qpos[self.kit.arm.jq]
            self.joint_cmd = {f"arm_{n}.pos": float(math.degrees(v)) for n, v in zip(ARM, q)}
        return super().accept(cmd)

    def halt(self):
        self.last_sent = None
        self.base_v = np.zeros(3)
        return [self._action()]
