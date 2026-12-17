"""The Pupper v3: the maker's own stack, unmodified at the pin, in a robot's container of its own on the
real clock (rtb/hosts/realtime/), on the kit's boards, motors and hub
(rtb/robots/pupper/board.py). A solver comes in by `ssh` and the Foxglove bridge (rtb/robots/pupper/wire.py) as an owner
on the same Wi-Fi does (§8.2, §8.3).

- **The kit** is the host's base (`RealtimeKit`, rtb/hosts/realtime/kit.py): it meets the robot's launcher, powers it on and boots it on
  the wall clock, then advances the host before each physics step. Before each substep the body's boards and motors act
  (`pupper.realtime.ScenePupper.drive`): the commands in force, the motors' torques, and the IMU's truth at each step's start.
- **The devices** are two kinds. The boards are mailboxes the physics process keeps (`mailboxes`: `pupper.realtime.Boards`
  publishes their replies and takes their frames at each step); the hub is the devices process's (`pupper.devices`), which
  answers it from the IMU's truth, on the wall's time, whatever the physics is doing.
- **An unsealed run** is RTB's own hosting, a pilot's, a tools-mode solver's, a replay's or a cheater's: RTB's own small node, the
  relay (rtb/kits/drive.py, `relay: true`, which only `kits.wire.relayed` sets), takes the velocities of `cmd_vel`
  over the host's reference link (`on_cmd_vel`) and does with them what a solver does at the login, as the sheet says. It sends
  nothing back. A sealed run has no relay, so `cmd_vel` is refused there: a sealed solver publishes /cmd_vel itself.

- **The camera** (rtb/robots/pupper/realtime.py's text): the plant's
  renderer draws it from the body's `camera` site, 5 pictures a second in every case (the sheet's `Camera.hz`,
  camera_ros's rate on the robot), asked at the physics step each is due (rtb/mujoco/eye.py). Each picture goes two ways
  on the renderer's thread: to the plant's frame, which RTB's robot tools serve on an unsealed run, and, as `bgr8`, into
  the ring in the camera's volume (`pictures`, the camera's `tap`), which RTB's node on the robot's computer publishes
  as `camera_node` does. The first picture, of the scene as it's built, is in the ring before power-on, or the run ends
  by name.

Its cases are the house's Go and Dock, by its camera, with no directions from the owner.
"""

from __future__ import annotations

import math

import numpy as np

from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.tables import seed_of
from rtb.kits import bno08x, drive
from rtb.kits.base import refuse, rounded
from rtb.kits.picture_ring import Pictures, bgr8, raw_parts
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.pilot import wrap
from rtb.kits.ros_camera_feed import CAMERA
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet, StateField
from rtb.mujoco.assets import attach, copy_options
from rtb.robots import robot

from . import board as pb
from . import devices as pd
from . import realtime as pr
from .wire import REALTIME

_CMD_VEL = ("geometry_msgs/Twist on /cmd_vel, through cmd_vel_mux, once the neural_controller is active. The robot keeps the last command "
            "until the next, and the maker's controller sets no limit of its own. What RTB measured of the policy in RTB's physics, one "
            "run each: forward, it walks 0.35 m/s of 0.45, and of 0.3 it stood in one run and walked 0.23 m/s in "
            "another; turning 0.41 rad/s at 0.45 m/s and 0.5 rad/s; in place it turns 0.12 rad/s of 0.5, 0.3 of 0.7, about 0.5 of 1.0 and "
            "0.9 of 1.5, and at 2.0 it fell, twice in two tries; backward 0.26 m/s of 0.45; sideways 0.04 m/s of 0.3.")

# The camera as the product is, which each look's line goes on from (`Camera.real` and `real_calibrated`)
_CAMERA = ("an IMX296 global-shutter sensor behind a 222 degree fisheye, read by camera_ros at 1400 x 1050 in bgr8, 5 frames a second, "
           "on /camera/image_raw, with a JPEG of each on /camera/image_raw/compressed and /camera/camera_info beside them")

SHEET = Sheet(
    id="pupper",
    # Its reference's time over a way (rtb/core/estimate.py): least squares over the 12 Go, Dock and Find tasks
    # recorded for it in tests/baselines/ on 27 November 2026 whose ways the case's people keep clear of, and the
    # `margin` that puts the estimate over every one of them with a tenth to spare. Its 12 are the house's Dock and
    # Find, which cannot tell a leg's cost or a Find's end from the rest as a body's: both are left at nothing. `python
    # -m rtb dev pace --robot pupper` gives these numbers again from the baselines in the tree, and how they stand.
    pace=Pace(start_s=3.61, speed_mps=0.3141, dock_s=4.71, margin=1.20),
    product="Pupper v3",
    maker="Stanford",
    category="quadruped research robot of open-source design, which no maker sells assembled",
    price="About $2,000 to build (from the Stanford Pupper v3 bill of materials)",
    sold="Kits from third parties: Present Perfection (San Jose) and AIFitLab (China), by the docs' sourcing page",
    interface="The maker's ROS 2 Jazzy stack on its Raspberry Pi 5, reached by ssh as `pi` and by the Foxglove bridge's websocket on "
              "the robot's network: /cmd_vel (geometry_msgs/Twist) through cmd_vel_mux, "
              "/controller_manager/switch_controller, /joy's e-stop button, /joint_states, the IMU broadcaster's topic and the "
              "camera's /camera/image_raw, /camera/image_raw/compressed and /camera/camera_info. Local",
    body="A 12-joint quadruped of 3.2 kg (the docs round it to 3), its motors on CAN behind two SPI boards at 520 Hz, with a BNO08x "
         "IMU on I2C and a fisheye camera at its front",
    pose="the walking policy's own estimate; the robot publishes no odometry, so a solver integrates what it sends and hears",
    capabilities=frozenset({"base.planar"}),
    commands=(
        Command("cmd_vel", "velocity",
                (Arg("linear.x", unit="m/s", doc="forward"), Arg("linear.y", unit="m/s", default=0.0, doc="left"),
                 Arg("angular.z", unit="rad/s", default=0.0, doc="counter-clockwise")),
                "Published on /cmd_vel by RTB's own ROS 2 node on the robot's computer, which activates the policy on the first: " + _CMD_VEL,
                sealed_doc="You publish it from the login: " + _CMD_VEL),
    ),
    sensors=(
        Sensor("joints", "encoders", "the motors' encoders through the boards, published on /joint_states", 520.0,
               "each joint's angle and rate through the board's frame (rtb/robots/pupper/board.py)", "V/M", tools=False),
        Sensor("imu", "imu", "BNO08x on /dev/i2c-1, published on /imu_sensor_broadcaster/imu", 100.0,
               "the hub's rotation vector and gyro through its SHTP reports (rtb/kits/bno08x.py)", "V/M", tools=False),
    ),
    state=(
        StateField("/joint_states", "the joint_state_broadcaster's topic", "SI", 520.0, tools=False),
    ),
    cameras=(Camera("front", _CAMERA + "; here a lens without distortion that sees 133 degrees high and 144 wide, with the fisheye's scale "
                    "at its centre, and what the fisheye sees past that is not drawn",
                    pr.CAMERA_FOVY_DEG, "base_link", (0.0, 0.0, 0.0), 0.0, pr.CAMERA_WIDTH, pr.CAMERA_HEIGHT, ev="V/M",
                    stamped=True, hz=pr.CAMERA_HZ, real_hz=pr.CAMERA_HZ, lens=pr.CAMERA_LENS,
                    real_calibrated=_CAMERA + "; here drawn through that fisheye by its maker's calibration (the double-sphere model: fx = fy = "
                    "228.81, cx 680, cy 479, xi -0.00092, alpha 0.62007), all 222 degrees of it in a circle 442 pixels across its "
                    "radius, black outside it, as camera_info says; the robot's own body is not drawn, so where the lens would see its "
                    "front and forelegs at the circle's rim, the world beyond them is"),),
    notes=(
        "`pi` has `sudo` and reaches /dev/spidev0.* and /dev/i2c-1 from a login, as on the robot (read in the maker's setup, not measured on "
        "hardware). The buses here are the kit's: the battery's ADC at 0x48 doesn't answer, and a statically linked "
        "program gets EPERM from them.",
        "A solver can't: press gamepad buttons (no gamepad), restart robot.service (no systemd), see Raspberry Pi OS (the image is "
        "Ubuntu 24.04), trace a program (ptrace answers EPERM, as root too) or go over the computer's 4 CPUs and "
        "8 GB.",
        "The camera's topics come from RTB's own node, in the place of camera_ros's camera_node, which needs the Raspberry Pi's "
        "libcamera and a camera: the same topic names and types, bgr8 at 1400 x 1050, 5 a second, each header's stamp the "
        "robot's clock when the picture was drawn, the clock of the robot's other topics. The lens is drawn "
        "without distortion (the camera's entry), from a mount assumed at the middle of the body's front face, and the camera does "
        "not see the robot's own legs. /diagnostics is not published.",
        "The maker's programs are started flat by RTB's launcher, not by `ros2 launch` (O6).",
        "RTB's own ROS 2 node that publishes /cmd_vel where RTB itself drives the robot is not on the robot while a solver "
        "has it: no RTB node is there but the camera's, and the solver uses the robot's own interfaces, from the login and "
        "the Foxglove bridge.",
    ),
    sources=("https://github.com/Nate711/pupperv3-monorepo", "https://pupper-v3-documentation.readthedocs.io"),
)


class Pilot(_Pilot):
    """Drives the Pupper with cmd_vel, the shape of it from what the walking policy does (the sheet's numbers): below a forward speed it
    may stand, so it walks at `VMAX` or not at all; in place it hardly turns below about 1 rad/s and it fell at 2.0, so a turn in place is
    always `WMAX`. Walking, it steers by up to `WALK_W`, the fastest turn measured clear of a wall. It keeps a command until the next,
    so one is sent when it changes and again every `RESEND_S`, for a first message a new subscriber missed; arriving sends the zero
    that stops it. 0.45 m/s rather than more, the speed every walking number here is for."""
    VMAX, WMAX = robot("pupper").drive.max  # the manifest's
    WALK_W = 0.5  # rad/s
    ARRIVE_M, ARRIVE_YAW = 0.15, 0.25  # it takes about a second to stop
    RESEND_S = 0.5

    def toward(self, pose, target, dist: float, last: bool) -> tuple[float, float, float, float]:
        d = target[:2] - pose[:2]
        err = wrap(math.atan2(d[1], d[0]) - pose[3])
        if abs(err) > self.TURN_IN_PLACE:
            return 0.0, 0.0, 0.0, err
        return self.VMAX, 0.0, 0.0, float(np.clip(self.K_TURN * err, -self.WALK_W, self.WALK_W))

    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        if vx == 0.0 and wz != 0.0:
            wz = math.copysign(self.WMAX, wz)
        return [{"verb": "cmd_vel", "linear.x": vx, "linear.y": vy, "angular.z": wz}]


class Kit(RealtimeKit):
    sheet = SHEET
    PICTURES_FIXED_SIZE = True
    REALTIME = REALTIME
    DEVICES = "rtb.robots.pupper.devices"
    RELAY_SOCKET = pr.REFERENCE_SOCKET
    radius = 0.2
    half_height = 0.14
    root = "base_link"

    def build(self, scene, prefix, pos, yaw):
        child = pr.body()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        if self.step_ns != pb.SUBSTEP_NS:
            raise ValueError(f"the Pupper steps at {pb.SUBSTEP_NS / 1e6:g} ms, not {self.step_ns / 1e6:g} ms")
        self._noise = rng.spawn(1)[0]  # the hub's: the devices process draws it (`devices_config`)
        self.pupper = pr.ScenePupper(model, data, prefix, imu=self.tables.sample(pd.IMU))  # set down, unpowered, and settled
        self._boards = pr.Boards(self.REALTIME, self.pupper)
        self.camera_site = model.site(prefix + pr.CAMERA_SITE).id

    def ring_pictures(self, crossing):
        """The robot's own copy of each picture, in `bgr8` (the module's text; the base owns the rest), with the lens
        they're drawn through under the case's look calibrated, for camera_info (rtb/robots/pupper/realtime.py's text)."""
        lens = pr.CAMERA_LENS.camera_info() if self.look == "calibrated" else None
        return Pictures(crossing, raw_parts(CAMERA, pr.CAMERA_WIDTH, pr.CAMERA_HEIGHT),
                        bgr8(pr.CAMERA_WIDTH, pr.CAMERA_HEIGHT), lens)

    def camera_frame(self, *, data=None) -> tuple[np.ndarray, np.ndarray]:
        """The body's `camera` site, whose axes are the camera's, x forward and z up (rtb/robots/pupper/realtime.py's `body`)."""
        d = self.data if data is None else data
        return d.site_xpos[self.camera_site], d.site_xmat[self.camera_site].reshape(3, 3)

    def layout(self):
        return pd.layout()

    def devices_config(self, seed):
        """What the devices process is made with (rtb/robots/pupper/devices.py's `make`): the hub's noise, the generator spawned in `bind`,
        rebuilt there from its seed sequence."""
        return {"noise": seed_of(self._noise)}

    def mailboxes(self):
        return self._boards

    def booted(self, host) -> bool:
        return self._boards.booted(host)

    def step_body(self, moment) -> None:
        self.pupper.drive(moment)

    def on_cmd_vel(self, args, t):
        if not self.options.get("relay"):
            return refuse("cmd_vel goes through RTB's own node on an unsealed run only: a sealed solver publishes /cmd_vel from its login")
        why = self.relay.send(drive.line(args["linear.x"], args["linear.y"], args["angular.z"]))
        return refuse(why) if why else None

    def senses_index(self):
        """The hub's newest reports and the boards' last replies, with each motor's torque as it applies it
        (rtb/record/senses.py)."""
        return [{"name": "imu", "kind": "imu",
                 "fields": {"rotation": "i j k real", "game_rotation": "i j k real", "gyro": "rad/s", "accel": "m/s²"},
                 "carried_by": "/imu_sensor_broadcaster/imu, from the BNO08x's reports on /dev/i2c-1"},
                {"name": "joints", "kind": "joints", "names": [m.joint for m in self.pupper.motors],
                 "fields": {"position": "rad", "speed": "rad/s", "torque": "N·m"},
                 "carried_by": "/joint_states, from the boards' SPI replies (the torque is the motors' own, not sent)"}]

    def senses(self):
        p = self.pupper
        joints = {"torque": rounded((p.data.ctrl[a] for _, _, _, a in p._drive), 3)}
        if all(b.newest for b in p.boards):
            replies = [qv for b in p.boards for leg in b.newest for qv in leg]
            joints["position"] = rounded((q for q, _ in replies), 4)
            joints["speed"] = rounded((v for _, v in replies), 3)
        names = {bno08x.ROTATION_VECTOR: "rotation", bno08x.GAME_ROTATION_VECTOR: "game_rotation",
                 bno08x.GYROSCOPE: "gyro", bno08x.ACCELEROMETER: "accel"}
        imu = {names[rid]: rounded(bno08x.report_values(rid, data), 4)
               for rid, data in pd.reported(self.tables.sample(pd.HUB).read()).items()}
        return {"joints": joints, "imu": imu} if imu else {"joints": joints}

    def own_report(self) -> dict:
        """For the result, beside the gate's verdict (the base's): what the boards and the hub counted against the robot's own
        programs (a NaN, a bad checksum, a flood), each the robot's and not the world's."""
        p = self.pupper
        *_, dropped, ignored = self.tables.sample(pd.HUB).read()
        return {**super().own_report(), "bad_checksums": [b.bad_checksums for b in p.boards],
                "bad_commands": [b.bad_commands for b in p.boards], "hub": {"dropped": dropped, "ignored": ignored}}

