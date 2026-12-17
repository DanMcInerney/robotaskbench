"""ROBOTIS TurtleBot3 Burger: a 1 kg two-wheeled ROS 2 robot, its own code in the loop, on the real-time host (rtb/hosts/realtime/). Since PR T6 it holds the
retired Create 3's twelve pairs (Go, Cover and Dock in h1, o1, s1 and d1).

**What runs, and where.** The robot computer's three ROS 2 programs, ROBOTIS's, unmodified, on the real clock in the
robot's own container (rtb/robots/turtlebot3/realtime.py, docker/turtlebot3.Dockerfile): robot_state_publisher,
coin_d4_driver and turtlebot3_node, as `ubuntu` on the host name `ubuntu`. In the world's container, in two processes
(rtb/hosts/realtime/devices.py): the physics process, which this kit's plant side
runs in, and the devices process, which answers what the programs call (rtb/robots/turtlebot3/devices.py). The devices
process holds what lies below the programs: the OpenCR board's firmware (ROBOTIS's OpenCR 1.5.2 sketch with Dynamixel2Arduino
0.6.2, a 32-bit Linux program: rtb/robots/turtlebot3/firmware.py's `Board`), stepped a tick a millisecond on the wall as
the board's MCU runs, which is hardware and so the world's; the Dynamixel bus of the two XL430-W250-Ts on it
(rtb/kits/dynamixel.py; their register files rtb/kits/xseries.py's, shared with this plant side as the tables'); the
ICM-20648's errors and noise; and the robot's two USB ports, real ptys whose masters it holds: `/dev/ttyACM0`, the
OpenCR's USB CDC device (`AcmPort`: OUT and IN transfers, and cdc-acm's class requests from the node's termios and its
open), and `/dev/tb3_lidar`, the lidar's USB serial bridge. This plant side keeps what needs the physics: the XL430s'
Present values and velocity-mode torques (rtb/kits/xl430.py), the IMU's truth, and the LDS-03 head (rtb/kits/lds03.py,
cast from the `lidar` site), whose packets reach the tty on a stream of the tables.

**How a solver reaches it**: ROS 2 on its own network, as on the robot's Wi-Fi (rtb/robots/turtlebot3/wire.py). An
unsealed run, RTB's own hosting (a pilot's, a tools-mode solver's, a replay's, a cheater's), has RTB's relay on the
robot's computer (the drive's relay, rtb/kits/drive.py, `relay: true`), which publishes each `cmd_vel` the kit
takes (`on_cmd_vel`). A sealed run has no relay, so `cmd_vel` is refused there: a sealed solver publishes /cmd_vel
itself. A run doesn't repeat on the wall's clock; a reference's time to success is held to its baseline's within the
robot's band (`Realtime.time_band_s`). One of ROBOTIS's programs that ends by itself is the gate's `died`: on a healthy
host it counts against the solver, whose DDS messages reach every one of them with no login, and with the host starved it voids the run (rtb/hosts/realtime/gate.py). An answer of the
board's that takes longer than turtlebot3_node waits, or physics older than the board may read, voids it (`Limits`: the
world's lateness, never the board's).

**The board keeps the wall's time** in the devices process: the real OpenCR keeps its own time and answers turtlebot3_node within a few
ms whatever else happens, reading sensors a few ms old. So the firmware and the board's USB tick on the wall, in a process
that never waits on the physics (rtb/robots/turtlebot3/devices.py's text), from the newest physics there is: the servos'
Present values the newest step left in their registers, and the IMU's truth the newest step's `control` wrote
(`_newest_physics`). A step that falls behind the wall doesn't hold the board back or make its answer late. How far the
physics fell behind the wall in a second, the row's lag, is how old the newest physics the board read got, less a step,
and the gate's `world_late` voids a run where that passed `LIMITS.lag_ms` (the host's standard 75 ms:
rtb/robots/turtlebot3/realtime.py).

**The physics steps every 2 ms**, while the firmware ticks every 1 ms on the wall, so the board runs two ticks a step, each from the newest
physics, and the robot's programs see the rates they did. The 1 ms step held the world's one thread for more of each
second than a loaded machine gave it (T's diag4 and smokes, 5 November); for a 0.22 m/s differential drive 500 Hz is
ample. The XL430s' PI loops run once a step, at 500 Hz, their integrals gaining per second what the 1 kHz loop's did
(rtb/kits/xl430.py): a drive, a turn in place and an arc ended within 0.3 mm and 0.002 rad of the 1 ms step's (T's check).

**Boot** (`start`): the firmware alone at rest for `FIRMWARE_LEAD_NS` (9 s, assumed: the devices process's text), run in
the devices process before it meets the robot's launcher, as fast as it goes, from the IMU's truth at rest and the pack
that `start` writes first; then the robot computer's power-on, the host's clock's 0, from which the firmware's clock leads
the host's by `FIRMWARE_LEAD_NS`. The boot ends (`booted`) once turtlebot3_node has said "Run!" and the lidar's driver has
started the head; the episode's 0 is the ready line after it. Through the firmware's own boot the IMU reads the robot at
rest on the floor (gravity's reaction in the board's frame, no rate), since the physics doesn't step before power-on;
MuJoCo's sensors hold the state of the last step from then on.

**Each physics step** (`control`): the servos' Present values from the joints, the IMU's truth and the pack's voltage,
written to the tables for the board; the step waits for its moment on the wall; then at that moment `h`, the driver's
commands for the head, the lidar's packets measured by `h` (given to the devices process's tty on a stream) and the servos'
torques for the step from their registers as the board left them. **The board** is the devices process's: the firmware's
ticks that have ended on the wall (normally one; more where that process was held up) with what reached the board's USB in
each and the IMU's readings from the newest truth, and the board's USB IN transfers queued for the node.

**The IMU's readings** are the physics' accelerometer and gyro at the `imu` site (the board's frame, x forward, y left,
z up; MuJoCo's, as the newest step computed them), with white noise at the datasheet's densities over the 500 Hz a 1 kHz
reading spans, 0.015 dps/√Hz and 230 µg/√Hz (assumed, §3.6: typicals), which the chip's filter (chips/icm20648.c)
narrows to its band, and each axis's offset per seed within the datasheet's tolerances (`GYRO_OFFSET`,
`ACCEL_OFFSET`): the gyro's, which the firmware's calibration takes out, and the accelerometer's, which stays. The
gyro's sensitivity per seed and its zero-rate output's walk from power-on (`GYRO_SENSITIVITY`, and `GYRO_WALK` in the devices process) stay too.
The kit owns these errors, not the chip's model, which turns the readings it is given into registers: it draws them per
seed, the offsets and the sensitivity here and the noise's generator spawned for the devices process, which applies them
(`devices_config`).

**The robot as built** (`WHEEL_ERRORS`, per seed): its tyres' rolling radius and its track are its own, where
ROBOTIS's programs keep their nominal 0.033 m and 0.160 m, so turtlebot3_node's /odom drifts as a real Burger's does.

**The camera** (rtb/robots/turtlebot3/camera.py): ROBOTIS's Raspberry Pi
camera for the TurtleBot3, drawn by the plant's renderer at the case's rate from the sheet's mount on the base
(`turtlebot3.camera.POS`, looking level ahead); the body's massless `camera` site marks the same place and is not what
the renderer reads. Each picture goes on the renderer's thread, as `bgr8`, into the ring in the camera's volume
(`ring_pictures`), where the robot's own `camera` unit reads it and publishes camera_ros's topics. The rest is the
real-time kit's base's, as for every such camera (rtb/hosts/realtime/kit.py): the first picture in the ring before the
boot, a picture of now asked for each step of the episode, and one that doesn't reach the ring counted, which voids the
run. A run that doesn't render makes no ring, and the unit publishes nothing.

**The pack voltage** is the robot option `pack_v` (V, default 12.0: §3.6), the board's ADC and the servos' supply.
**The faults** a bench makes (`fault`, `FAULTS`) are the kit's, one entry for the ways a fault is made.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import mujoco
import numpy as np

from rtb.core import cachefile
from rtb.core.world import REPO
from rtb.hosts.realtime.kit import Booting, Episode, Gap, Holding, RealtimeKit
from rtb.hosts.realtime.tables import seed_of
from rtb.kits import drive
from rtb.kits.base import refuse, rounded
from rtb.kits.lds03 import COMMAND, LDS03, Head, Raycaster, Returning, stream_sink
from rtb.kits.picture_ring import Pictures, bgr8, raw_parts
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.ros_camera_feed import CAMERA
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet, StateField
from rtb.kits.surfaces import floors_of
from rtb.kits.xl430 import XL430
from rtb.moves import refused
from rtb.mujoco.assets import attach, copy_options
from rtb.robots import robot

from . import camera as tc
from . import devices as td
from . import realtime as tr
from .build import BUILD
from .firmware import TICK_NS
from .wire import REALTIME

STEP_NS = 2 * TICK_NS  # the physics' step, 2 ms, two of the firmware's 1 ms ticks (the module's text)
PACK_V = 12.0  # the default pack voltage (§3.6)
BOOT_CHECK_EVERY = 25  # steps between looks at the units' logs in the boot: 50 ms
RUN = b"Run!"  # turtlebot3_node's log, once its loop runs

# The model: ROBOTIS's robotis_mujoco_menagerie at d8344c0 (2 February 2026), robotis_tb3, Apache-2.0 (its LICENSE),
# fetched into assets/cache on first use; each file's sha256 is its committed blob's
MODEL_COMMIT = "d8344c0dbe7a00208d0301111523dde65efc174a"
MODEL_URL = f"https://raw.githubusercontent.com/ROBOTIS-GIT/robotis_mujoco_menagerie/{MODEL_COMMIT}/robotis_tb3"
MODEL_CACHE = REPO / "assets" / "cache" / "robotis_tb3" / MODEL_COMMIT[:7]
MODEL_FILES = {
    "turtlebot3_burger.xml": "5558b3539fc34d4d5aa443b55918ed7e83de5373a94a94539b56e17cc5623f1f",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "assets/burger_base.stl": "7d7f3329a437b43bbcbbec59f9a2d1df1d88b59c3882c543d979baf73670f025",
    "assets/lds.stl": "98f0bd7046159f83caab9509293112ef13534368535669124b91b5114c3132f6",
    "assets/left_tire.stl": "578c9452ee51c2f71e5e6723b503d784e58a6ac317fa53ee308e645f204c8d6a",
    "assets/right_tire.stl": "407aaf271ba7051c6186b220e1dc36b2a6eca688fced66a3347f49747b684596",
}
# What RTB changes (§6.2): the base's mass to the URDF's total (1.0017 kg with the wheels' 0.0285 each), its inertia
# scaled with it; the IMU and lidar sites where the URDF has imu_link and base_scan (base_link is 0.010 m above the
# model's base, at the floor); the wheels driven by torque; a 2 ms step; and the caster made to roll. In the
# menagerie the rear drags at the floor's friction of 1, so a 0.1 m/s drive made 0.074 m/s, the wheels slipping, for
# two reasons (measured): MuJoCo takes the larger condim and friction of two touching geoms, so the sphere's condim 1
# and friction 1e-4 lost to the floor's 3 and 1; and the base mesh holds the ball too, its pole 0.12 mm below the
# sphere's bottom, so its hull carried the rear. RTB gives the sphere priority 1, so its own parameters govern its
# contacts, and builds the hull without the ball's vertices, those within `BALL_HALF` of the sphere's x and y and below
# `BALL_TOP` (the lowest vertex outside the ball, the housing's, is at 7.0 mm: measured), so the sphere carries the
# rear as the real ball rolls and the hull clears the floor by 7 mm
BASE_MASS = 0.9447
BALL_HALF = 0.014  # m
BALL_TOP = 0.007  # m above the floor, in the base's frame
IMU_POS = (-0.032, 0.0, 0.078)
LIDAR_POS = (-0.032, 0.0, 0.182)
WHEELS = ("wheel_left", "wheel_right")  # the joints of servos 1 and 2
# Each axis's offset per seed, uniform within the ICM-20648 datasheet's initial tolerances: the
# gyro's zero-rate output, ±5 dps at 25 °C, which the firmware's 512-sample calibration at boot and turtlebot3_node's
# recalibration take out as on the robot; and the accelerometer's zero-g output, ±25 mg on the component, which no
# calibration of ROBOTIS's takes out
GYRO_OFFSET = math.radians(5.0)  # rad/s, each axis's bound
ACCEL_OFFSET = 0.025 * 9.80665  # m/s², each axis's bound
# The gyro's other error drawn per episode, which no calibration of ROBOTIS's takes out (T6's repair, H1): each axis's
# sensitivity, uniform within TDK's ±1.5% (TDK's ICM-20648 product sheet, 5 June 2019, "Gyro Sensitivity Error": stated;
# uniform assumed). Its zero-rate output's walk from power-on is the devices process's
# (rtb/robots/turtlebot3/devices.py's `GYRO_WALK`)
GYRO_SENSITIVITY = 0.015  # each axis's bound, a fraction of the rate
# The robot as built, not as ROBOTIS's code takes it (T6's repair, H1): turtlebot3_node and the firmware keep their
# nominal wheels, 0.033 m in radius and 0.160 m apart (third_party/robotis/turtlebot3.cpp), and the robot's own are
# drawn per episode, normal (RTB's assumptions: ROBOTIS publishes no tolerance for them). The tyres' effective rolling
# radius, the distance a tyre rolls per radian of its servo's shaft: a scale the pair shares (the rubber's compression
# under the robot's 1 kg, the moulding, the wear: `radius_sd`) and each tyre's own part on top (`tyre_sd`), so the
# robot curves a little. The model's tyre meshes roll 0.033 m a radian (measured: 33.01 mm at the rims) and keep their
# shape: a tyre's radius is its servo's shaft against its joint (`shaft`). And the effective track, where across the
# 18 mm tyres they bear (`track_sd`; the meshes are 18.2 mm wide): the wheels' bodies move out or in.
WHEEL_ERRORS = {"radius_sd": 0.015, "tyre_sd": 0.003, "track_sd": 0.015}
_ZERO3 = np.zeros(3)  # read only
TRACK_HALF = 0.08  # m: each wheel's distance from the centre, as the firmware turns angular.z into wheel speeds
TYRE_R = 0.033  # m: the tyres' radius, ROBOTIS's and the model's meshes' (the robot's own: `WHEEL_ERRORS`)

# The faults a bench makes (`Kit.fault`; the ways they are made, the bus's, the USB link's, the supply's and the lidar
# head's, have this one entry since PR T6), and what each does. The bench's driver makes one more on the robot's
# computer, `killnode` (rtb/robots/turtlebot3/realtime.py)
SAG_V = 10.9  # the `sag` fault's pack voltage, under the firmware's 11.0 V (§8)
FAULTS = {
    "drop2": "the bus: ID 2's next sync-read status withheld",
    "unplug2": "the bus: ID 2 off it, and so without power",
    "cut": "the USB link: the node's bytes lost from then on (its heartbeat stops)",
    "unlink": "the USB link: nothing crosses it either way from then on",
    "sag": f"the supply: the pack at {SAG_V} V",
    "stall": "the lidar: its head stops, as a stalled head does, until its driver's start command",
    "late<ms>": "the world: its devices process held <ms> ms before the board's answer to the node's next velocity WRITE goes "
                "out, as a stalled host holds it (late30: 30 ms), the answer whose margin to the node's timeout is the least",
}


def model_dir() -> Path:
    """ROBOTIS's Burger MJCF, its meshes and licence at the pinned commit (`cachefile.fetch_pinned`). The host fetches
    before the world image builds (tests/test_turtlebot3.py's `world` fixture, and tests/test_kits.py's contract (a),
    which builds a dark kit's spec; PR T4b's repair, H1)."""
    return cachefile.fetch_pinned(MODEL_CACHE, MODEL_FILES, lambda name: f"{MODEL_URL}/{name}", "the Burger model",
                                  f"robotis_mujoco_menagerie {MODEL_COMMIT[:7]}", "rtb.robots.turtlebot3.kit.model_dir()")


def stl_vertices(path: Path) -> np.ndarray:
    """A binary STL's distinct vertices, in its own units."""
    raw = path.read_bytes()
    (n,) = struct.unpack_from("<I", raw, 80)
    if len(raw) != 84 + 50 * n:
        raise RuntimeError(f"{path}: not a binary STL of {n} triangles")
    tri = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    return np.unique(tri["v"].reshape(-1, 3), axis=0).astype(float)


def burger_spec() -> mujoco.MjSpec:
    d = model_dir()
    s = mujoco.MjSpec.from_file(str(d / "turtlebot3_burger.xml"))
    s.meshdir = str(d / "assets")
    s.option.timestep = STEP_NS / 1e9
    base = s.body("base")
    k = BASE_MASS / base.mass
    base.mass = BASE_MASS
    base.inertia = [v * k for v in base.inertia]
    (caster,) = [g for g in base.geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE]
    caster.priority = 1  # its condim 1 and friction 1e-4 govern its contacts, as the Create 3's and LeKiwi's casters'
    (hull,) = [g for g in base.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname == "burger_base"
               and g.contype]
    if hull.alt.type != mujoco.mjtOrientation.mjORIENTATION_QUAT or list(hull.quat) != [1.0, 0.0, 0.0, 0.0]:
        raise RuntimeError("burger_base's hull geom is rotated: the caster's vertices are found in the base's frame")
    mesh = s.mesh("burger_base")
    v = stl_vertices(d / "assets" / "burger_base.stl") * np.asarray(mesh.scale)
    at = v + np.asarray(hull.pos)  # the base's frame (the geom has no rotation: checked above)
    ball = ((np.abs(at[:, 0] - caster.pos[0]) < BALL_HALF) & (np.abs(at[:, 1] - caster.pos[1]) < BALL_HALF)
            & (at[:, 2] < BALL_TOP))
    if (at[~ball, 2] < BALL_TOP - 1e-6).any():
        raise RuntimeError("burger_base.stl: vertices below the caster's housing outside its ball")
    s.add_mesh(name="burger_base_hull", uservert=v[~ball].ravel().tolist())
    hull.meshname = "burger_base_hull"
    base.add_site(name="imu", pos=list(IMU_POS))
    base.add_site(name="lidar", pos=list(LIDAR_POS))
    base.add_site(name="camera", pos=list(tc.POS))  # the Raspberry Pi camera's lens: massless (rtb/robots/turtlebot3/camera.py)
    for name in WHEELS:  # velocity actuators become torque motors, unlimited: the XL430's line sets the torque
        s.delete(s.actuator(name))
        s.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrllimited=False)
    for name, kind in (("imu_accel", mujoco.mjtSensor.mjSENS_ACCELEROMETER), ("imu_gyro", mujoco.mjtSensor.mjSENS_GYRO)):
        s.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    return s


_CMD_VEL = ("turtlebot3_node truncates each to 0.01 (m/s, rad/s) and keeps the last until another comes. The firmware "
            "sets each wheel's goal to linear.x - 0.08 x angular.z (left) and linear.x + 0.08 x angular.z (right) m/s, "
            "and a wheel's servo refuses a goal over 0.2097 m/s without a word: that wheel keeps its last goal. So the "
            "robot drives as told only while |linear.x| + 0.08 x |angular.z| <= 0.2097 (0.2 m/s with 1.0 rad/s leaves "
            "the right wheel where it was). The firmware stops the wheels 0.5 s after turtlebot3_node's last "
            "heartbeat.")

SHEET = Sheet(
    id="turtlebot3",
    # Its reference's time over a way (rtb/core/estimate.py): least squares over the 53 Go, Dock and Find tasks
    # recorded for it in tests/baselines/ on 27 November 2026 whose ways the case's people keep clear of, and the
    # `margin` that puts the estimate over every one of them with a tenth to spare. A `find_s` under nothing is what
    # the fit takes back of the reference's wait for a thing that is a mover, counted in full (`estimate._wait_s`).
    # `python -m rtb dev pace --robot turtlebot3` gives these numbers again from the baselines in the tree, and how they
    # stand.
    pace=Pace(start_s=5.67, speed_mps=0.2009, dock_s=-0.29, leg_s=0.50, find_s=-2.11, margin=1.14),
    product="TurtleBot3 Burger",
    maker="ROBOTIS",
    category="open-source ROS 2 differential-drive research and teaching robot",
    price="About $550-$700 from ROBOTIS and its resellers (RTB's reading of 2026 listings; not checked in this PR)",
    sold="Sold assembled-kit by ROBOTIS and resellers",
    interface="ROS 2 (Jazzy here), on the robot's Raspberry Pi: turtlebot3_bringup's robot.launch.py runs "
              "turtlebot3_node, the LDS-03's driver and robot_state_publisher, and its camera.launch.py the Raspberry "
              "Pi camera's node. The robot takes geometry_msgs/TwistStamped "
              "on /cmd_vel and publishes /odom, /imu, /scan, /joint_states, /battery_state, /sensor_state, "
              "/magnetic_field, /tf and the camera's /camera/image_raw, /camera/image_raw/compressed and "
              "/camera/camera_info, over Fast DDS on ROS_DOMAIN_ID 30. Local",
    body="A 0.178 x 0.138 m two-wheeled base, 0.192 m tall, about 1 kg: two XL430-W250-T servos in velocity mode on "
         "wheels of 0.033 m radius 0.160 m apart (ROBOTIS's figures), a ball caster behind, an LDS-03 lidar on top, and a Raspberry "
         "Pi Camera Module v2 on a mount at the front, 0.10 m above the floor, looking level ahead. "
         "Each wheel's servo refuses a "
         "goal over 0.2097 m/s, so the robot drives as told only while |linear.x| + 0.08 x |angular.z| <= 0.2097 m/s "
         "(cmd_vel); the 0.22 m/s and 2.84 rad/s ROBOTIS lists cannot be reached. Its top speed on a floor is "
         "unmeasured",
    pose="/odom: turtlebot3_node's odometry from switch-on, in the odom frame where the robot started, x forward: "
         "distance from the wheels' encoders at ROBOTIS's wheel radius, heading from the IMU's attitude. It drifts, as "
         "a real Burger's does: each robot's tyres roll a little more or less than ROBOTIS's figure, and the gyro's "
         "sensitivity is off by up to 1.5% and its zero-rate output wanders after the calibration at boot",
    capabilities=frozenset({"base.planar"}),
    # what the robot does with a command, from ROBOTIS's code. turtlebot3_node sends each
    # as a whole number of 0.01s; the firmware limits linear to 0.2108 and angular to 2.635 apart, then each wheel's
    # goal is (int)((v -/+ 0.08 w) x 1263.63), limited to 337 (turtlebot3_motor_driver.cpp); the XL430 refuses a
    # goal over its Velocity Limit, 265 (0.2097 m/s), and the firmware's Sync Write has no reply, so the wheel keeps
    # its last goal. Each Arg's range is what is never refused alone (0.21 m/s gives 265, 0.22 is limited to 0.2108,
    # 266; 2.63 rad/s gives 265, 2.64 gives 266), so out of range is refused (the sheet's default), not clipped
    commands=(
        Command("cmd_vel", "velocity",
                (Arg("linear.x", unit="m/s", lo=-0.21, hi=0.21, doc="forward"),
                 Arg("angular.z", unit="rad/s", lo=-2.63, hi=2.63, doc="counter-clockwise")),
                "Published on /cmd_vel (geometry_msgs/TwistStamped) by RTB's own ROS 2 node on the robot's computer, "
                "as a solver's node would. " + _CMD_VEL,
                sealed_doc="The /cmd_vel topic, geometry_msgs/TwistStamped, which your own ROS 2 node publishes. "
                           + _CMD_VEL),
    ),
    # all three reach a solver only on the robot's ROS 2 topics (`tools=False`): RTB's tools carry none of them. The
    # camera is the sheet's `cameras`, which the tools' `observe` carries too
    sensors=(
        Sensor("lidar", "lidar", "LDS-03: 360 degrees, 0.05-12 m, about 10 Hz, accurate to 10 mm to 1 m, 20 mm beyond",
               10.0,
               "rtb/kits/lds03.py behind the driver's tty: rays from the lidar site, with the head's range error, "
               "packets as the head sends them",
               "V/M", tools=False),
        Sensor("imu", "imu", "ICM-20648 on the OpenCR: 3-axis gyro and accelerometer", 1125.0,
               "the physics' accelerometer and gyro with the datasheet's noise, its zero-rate and zero-g offsets and "
               "the gyro's sensitivity per seed, and the zero-rate output's walk, through the chip's register model "
               "(chips/icm20648.c), read by ROBOTIS's driver in the firmware", "V/M", tools=False),
        Sensor("wheels", "encoders", "XL430-W250-T: 4096-step absolute encoders, velocity, load, voltage", 50.0,
               "the joints' angles and speeds in register units (rtb/kits/xl430.py)", "V/M", tools=False),
    ),
    state=(
        StateField("odom", "turtlebot3_node's nav_msgs/Odometry on /odom, from the wheels' positions and the IMU's "
                   "heading", "m, rad", 20.0, tools=False),
    ),
    # ROBOTIS's camera for the TurtleBot3, as its camera.launch.py runs it:
    # an option its owner fits, which this Burger has. Each picture's header carries the time it was taken (`stamped`)
    cameras=(Camera("front", "Raspberry Pi Camera Module v2 (Sony IMX219, 62.2 x 48.8 degrees, fixed focus) on a mount "
                    f"at the front: {tc.WIDTH} x {tc.HEIGHT}, as camera_ros publishes it on /camera/image_raw (bgr8) and "
                    "/camera/image_raw/compressed (JPEG), each stamped with the time it was taken; about 30 frames a "
                    "second on the robot", tc.FOVY_DEG, "base", tc.POS, 0.0, tc.WIDTH, tc.HEIGHT, ev="V/M",
                    stamped=True, real_hz=tc.REAL_HZ),),
    notes=(
        "The camera is ROBOTIS's documented option for the TurtleBot3, the Raspberry Pi Camera Module v2, which an "
        "owner buys and fits; a Burger as sold has none. ROBOTIS documents no dimension of its mount: it is where "
        "ROBOTIS's Gazebo model of a Burger with a camera has it, and it weighs nothing here.",
        "The camera's ROS 2 node is RTB's own, publishing the pictures the simulation draws on the topics camera_ros's "
        "camera_node publishes for ROBOTIS's camera.launch.py, with its frame_id, camera; it runs from the robot's "
        "boot, where an owner starts the launch. camera_ros's parameters, its /camera/set_camera_info service and "
        "its /diagnostics are not there. The pictures are a pinhole camera's, sharp, with no sensor noise, rolling "
        "shutter or exposure control. /camera/image_raw is bgr8, where camera.launch.py's default format gives bgra8 on "
        "the robot: three bytes a pixel in place of four, with no alpha.",
        "The firmware boots for 9 s before the robot computer starts (assumed), and the episode starts once "
        "turtlebot3_node runs and the lidar spins.",
        # A Burger after ROBOTIS's SBC setup
        "The robot computer's programs run as its login user, ubuntu, on the host name ubuntu, as on a Burger after "
        "ROBOTIS's setup: their DDS discovery says so (fastdds.physical_data.user and .host).",
        "The robot computer's programs are started flat by RTB's launcher, not by `ros2 launch`, with the arguments "
        "and parameters robot.launch.py gives them.",
        "On this host the OpenCR's USB answers come from the simulation on the wall clock, where the real board "
        "answers within a millisecond. turtlebot3_node waits about 35 ms for each, and an answer that arrives after "
        "that would put the node's reads out of step. A run counts while each answer takes under 32.1 ms from its "
        "request's arrival; one that takes longer doesn't count.",
        "RTB's own ROS 2 node, which publishes /cmd_vel where RTB itself drives the robot, is not on the robot while "
        "a solver has it: no RTB node is there but the camera's, and the solver's own ROS 2 node publishes /cmd_vel.",
        "The XL430's control loop rate and its step response are not published: RTB steps its PI loop at 500 Hz, "
        "the physics' 2 ms step, with the integral gaining per second what a 1 kHz loop's would.",
    ),
    sources=("https://emanual.robotis.com/docs/en/platform/turtlebot3/overview/",
             "https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/",
             "https://github.com/ROBOTIS-GIT/OpenCR", "https://github.com/ROBOTIS-GIT/turtlebot3",
             "https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie",
             "https://emanual.robotis.com/docs/en/platform/turtlebot3/appendix_raspi_cam/",
             "https://emanual.robotis.com/docs/en/platform/turtlebot3/sbc_setup/",
             "https://github.com/christianrauch/camera_ros"),
)


class Kit(RealtimeKit):
    sheet = SHEET
    REALTIME = REALTIME
    DEVICES = td.__name__  # the board and the ttys are the devices process's (the module's text)
    RELAY_SOCKET = tr.REFERENCE_SOCKET
    KIT_OPTIONS = RealtimeKit.KIT_OPTIONS | {"pack_v"}
    radius = 0.13  # the base's corners from the model's origin, 0.032 m behind its centre
    half_height = 0.1
    root = "base"
    firmware_build = BUILD  # the episode cache's key carries its identity (the robot base's `firmware_identity`)
    records = False  # a bench's: the bus's, the USB link's and the lidar's records, and the firmware's tick log, saved
    PHYSICS_CALIBRATED = ("lidar returns",)  # lds03.py's `Returning`: through glass met askew, a dark surface seen nearer

    def build(self, scene, prefix, pos, yaw):
        child = burger_spec()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def set_supply(self, fraction: float) -> None:
        self.pack_v = self.nominal_v * fraction

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        if self.step_ns != STEP_NS:
            raise ValueError(f"the Burger steps at {STEP_NS / 1e6:g} ms, not {self.step_ns / 1e6:g} ms")
        self.prefix = prefix
        self.base_id = model.body(prefix + "base").id
        joints = [model.joint(prefix + n) for n in WHEELS]
        self.qadr = [int(j.qposadr[0]) for j in joints]
        self.dadr = [int(j.dofadr[0]) for j in joints]
        self.act = [model.actuator(prefix + n).id for n in WHEELS]
        self.accel = int(model.sensor(prefix + "imu_accel").adr[0])
        self.gyro = int(model.sensor(prefix + "imu_gyro").adr[0])
        self.imu_site = model.site(prefix + "imu").id
        self._rest = None  # the specific force at rest, once computed
        # each servo's mount: its horn faces out of the robot, so a joint turns the servo's own positive way where
        # its axis points outward (+1, the left wheel) and the other way where it points inward (-1, the right)
        mujoco.mj_kinematics(model, data)
        self.mounts = []
        for j in joints:
            out = data.xpos[j.bodyid[0]] - data.xpos[self.base_id]
            self.mounts.append(1 if float(np.dot(data.xaxis[j.id], out)) > 0 else -1)
        self.laws = {sid: XL430(m, loop_s=STEP_NS / 1e9) for sid, m in zip((1, 2), self.mounts)}
        self.friction: list[float | None] = [None, None]  # each wheel joint's frictionloss as last set (`_drive`)
        self.noise = rng.spawn(1)[0]  # the IMU's noise: the devices process draws it (`devices_config`)
        self.lidar_noise = rng.spawn(1)[0]  # the LDS-03's range error (lds03.py), a stream of its own
        self.gyro_offset = GYRO_OFFSET * rng.uniform(-1.0, 1.0, 3)
        self.accel_offset = ACCEL_OFFSET * rng.uniform(-1.0, 1.0, 3)
        self.gyro_scale = 1.0 + GYRO_SENSITIVITY * rng.uniform(-1.0, 1.0, 3)
        n = rng.standard_normal(4)  # the robot's own wheels (`WHEEL_ERRORS`)
        self.tyres = [TYRE_R * (1.0 + WHEEL_ERRORS["radius_sd"] * float(n[0]) + WHEEL_ERRORS["tyre_sd"] * float(e))
                      for e in n[1:3]]
        self.shaft = [TYRE_R / r for r in self.tyres]  # each servo's shaft radians a radian of its wheel's joint
        self.track = TRACK_HALF * 2.0 * (1.0 + WHEEL_ERRORS["track_sd"] * float(n[3]))
        for j in joints:
            model.body_pos[j.bodyid[0], 1] *= self.track / (2.0 * TRACK_HALF)
        self.nominal_v = self.pack_v = float(self.options.get("pack_v", PACK_V))
        # the wheels' register files are the tables' (`layout`), set up here, before the devices process exists, and then the
        # physics' Present items and the firmware's writes
        self.servos = {d.id: d for d in td.wheels(self.tables)}
        self.unplugged: set[int] = set()  # servos a fault has taken off the bus
        self.imu_truth, self.pack = self.tables.sample(td.IMU), self.tables.sample(td.PACK)
        self.power, self.readings = self.tables.sample(td.POWER), self.tables.sample(td.READINGS)
        self.scan, self.lidar_commands = self.tables.stream(td.SCAN), self.tables.stream(td.LIDAR_COMMANDS)
        self.boot: dict = {}
        self.faults: list[str] = []  # the faults made, "kind@ns" on the host's clock
        # the head, stopped until the driver's start command reaches it (lds03.py): it casts only once commanded
        cast = (Returning(model, data, prefix + "lidar", floors_of(self.world.name), self.base_id)
                if self.physics == "calibrated" else Raycaster(model, data, prefix + "lidar", self.base_id))
        self.lidar = LDS03(cast, stream_sink(self.scan), noise=self.lidar_noise)

    # ---------------------------------------------------------------- the boot
    def layout(self):
        return td.layout()

    def ring_pictures(self, crossing):
        """The robot's own copy of each picture, `bgr8` into the ring (the module's text; the base owns the rest). A `tap`,
        so the plant's own frame stays for RTB's robot tools."""
        enc = bgr8(tc.WIDTH, tc.HEIGHT)

        def _fit_bgr8(rgb, views=None):
            if rgb.shape != (tc.HEIGHT, tc.WIDTH, 3):
                from PIL import Image

                rgb = np.asarray(Image.fromarray(np.ascontiguousarray(rgb)).resize((tc.WIDTH, tc.HEIGHT), Image.Resampling.BILINEAR), dtype=np.uint8)
            return enc(rgb, views)

        return Pictures(crossing, raw_parts(CAMERA, tc.WIDTH, tc.HEIGHT), _fit_bgr8)

    def devices_config(self, seed):
        """What the devices process is made with (rtb/robots/turtlebot3/devices.py's `make`): the IMU's errors drawn in `bind`, and the
        generator for its noise, spawned there and rebuilt there from its seed sequence."""
        return {"records": self.records, "gyro_offset": self.gyro_offset.tolist(), "accel_offset": self.accel_offset.tolist(),
                "gyro_scale": self.gyro_scale.tolist(), "noise": seed_of(self.noise)}

    def start(self, case, seed):
        self._newest_physics()  # the robot at rest, which the firmware's lead in the devices process reads
        self._sense()
        super().start(case, seed)  # the lead, power-on, the boot to `booted`, the clock again at 0 for the episode
        self.boot.update(booted_s=round(self.steps * STEP_NS / 1e9, 3), firmware_lead_s=td.FIRMWARE_LEAD_NS / 1e9)

    def booted(self, host) -> bool:
        """turtlebot3_node runs ("Run!": it found the board and its servos, and its loop has started) and the lidar's driver
        has started the head."""
        if self.steps % BOOT_CHECK_EVERY:
            return False
        return self.lidar.head is not Head.STOPPED and RUN in host.log("turtlebot3_node")

    # ---------------------------------------------------------------- each physics step
    def sense_body(self) -> None:
        self._sense()  # the newest physics, for the board's ticks while the host waits for the step's moment
        self._newest_physics()

    def step_body(self, moment) -> None:
        for record in iter(self.lidar_commands.take, None):  # the driver's start and stop, as they reached the tty
            self.lidar.command(*COMMAND.unpack(record))
        self.lidar.measure(moment.t_ns)
        self._drive()
        # OpenCR disconnects the whole motor bus on undervoltage. Stop before
        # missing replies corrupt odometry. Neither a solver log nor a reachable
        # node exit is evidence of a power cut.
        if (self.pack_v < 11.0 and self.in_episode and self.device_failure is None
                and not self.power.read()[0]):
            self.device_failure = {"t_s": moment.t_ns / 1e9,
                                   "why": f"OpenCR cut motor power at {self.pack_v:.2f} V"}

    def fault(self, kind: str, t_ns: int) -> None:
        """Make fault `kind` (`FAULTS`) now, between steps, at `t_ns` on the host's clock: here for the pack's and the head's,
        in the devices process for the board's, the bus's and the USB link's (`HostClient.fault`), which takes them from
        the robot's power-on (`Booting`) until its close: refused by name in any other phase, `Met` among them."""
        if kind not in FAULTS and td.late_ms(kind) is None:
            raise ValueError(f"no fault {kind!r}; faults: {', '.join(FAULTS)}")
        if kind not in ("sag", "stall") and not isinstance(self.phase, (Booting, Holding, Gap, Episode)):
            raise refused("turtlebot3.Kit", "fault", self.phase)
        if kind == "sag":
            self.nominal_v = self.pack_v = SAG_V
        elif kind == "stall":
            self.lidar.stall(t_ns)
        else:
            if kind == "unplug2":
                self.unplugged.add(2)  # off the bus, so without power: the physics knows it as the bus does
            self.host.fault(kind, t_ns)
        self.faults.append(f"{kind}@{t_ns}")

    def _supplied(self, sid: int) -> bool:
        """A servo has power while the board's DXL power pin is on and it is on the bus (a fault can unplug it)."""
        return self.power.read()[0] == 1 and sid not in self.unplugged

    def _sense(self) -> None:
        _, *resets = self.power.read()  # each servo's power-ups so far, which the physics rebases its encoder's turns at
        for servo, n in zip(self.servos.values(), resets):
            servo.turn_resets = n
        q, v = self.data.qpos, self.data.qvel
        for (sid, phys), qa, da, k in zip(self.laws.items(), self.qadr, self.dadr, self.shaft):
            with self.servos[sid].group():  # a SYNC READ sees one step's Present items
                phys.sense(self.servos[sid], float(q[qa]) * k, float(v[da]) * k, self.pack_v, self._supplied(sid))

    def _drive(self) -> None:
        """Each servo's torque for the coming step, and its joint's friction as its torque state stands (xl430.py's
        `friction`: the bearing's with the torque on, the gearbox's back-driven with it off; PR T4b's repair, ML1),
        both the shaft's, at the joint through the tyre's radius (`shaft`)."""
        v = self.data.qvel
        for k, ((sid, phys), da, act, s) in enumerate(zip(self.laws.items(), self.dadr, self.act, self.shaft)):
            servo, supplied = self.servos[sid], self._supplied(sid)
            if (f := phys.friction(servo, supplied)) != self.friction[k]:
                self.friction[k] = f
                self.model.dof_frictionloss[da] = f * s
            self.data.ctrl[act] = phys.torque(servo, float(v[da]) * s, self.pack_v, supplied) * s

    def _newest_physics(self) -> None:
        """The IMU's truth from the newest step and the pack's voltage, for the board's ticks in the devices process, written as
        they stand before the step."""
        if not self.steps:  # the physics not yet stepped: the robot stands still on the floor, gravity's reaction on it
            if self._rest is None:  # nothing moves while it boots, so the site's frame is one for the whole boot
                self._rest = self.data.site_xmat[self.imu_site].reshape(3, 3).T @ -self.model.opt.gravity
            force, rate = self._rest, _ZERO3
        else:
            s = self.data.sensordata
            force, rate = s[self.accel:self.accel + 3], s[self.gyro:self.gyro + 3]
        self.imu_truth.write(*force, *rate)
        self.pack.write(self.pack_v)

    # ---------------------------------------------------------------- commands (an unsealed run's, by RTB's relay)
    def on_cmd_vel(self, args, t):
        """RTB's relay on the robot's computer publishes it (the drive's relay, rtb/kits/drive.py), on an unsealed
        run only."""
        if not self.options.get("relay"):
            return refuse("cmd_vel goes through RTB's own node on an unsealed run only: a sealed solver publishes "
                          "/cmd_vel from its own ROS 2 node")
        why = self.relay.send(drive.line(args["linear.x"], 0.0, args["angular.z"]))
        return refuse(why) if why else None

    # ---------------------------------------------------------------- the record
    def observe_state(self):
        return {}  # the robot reports over ROS 2, not RTB's tool

    def senses_index(self):
        """The lidar's newest ring as its packets carried it, the IMU's and the pack's readings the board's newest tick
        took, and the wheels' registers (rtb/record/senses.py)."""
        from rtb.kits.lds03 import RANGE_M, STEP_DEG, N

        return [{"name": "scan", "kind": "scan", "unit": "mm", "count": N, "first_deg": STEP_DEG, "step_deg": STEP_DEG,
                 "clockwise": True, "range_mm": [round(r * 1000) for r in RANGE_M], "frame": "base_scan",
                 "mount": self.mount(self.model.site(self.prefix + "lidar").id),
                 "carried_by": "/scan (LDS-03, about 10 Hz), from coin_d4_driver"},
                {"name": "imu", "kind": "imu", "fields": {"accel": "m/s²", "gyro": "rad/s"},
                 "carried_by": "/imu, from the OpenCR's ICM-20648 through turtlebot3_node; here the readings the chip is given, "
                               "before its filter and 16-bit quantization (firmware/opencr/chips/icm20648.c)"},
                {"name": "wheels", "kind": "joints", "names": list(WHEELS),
                 "fields": {"position": "steps", "speed": "0.229 rpm"},
                 "carried_by": "/joint_states, from the XL430s' Present_Position and Present_Velocity"},
                {"name": "power", "kind": "figures", "fields": {"pack": "V"},
                 "carried_by": "/battery_state, from the OpenCR's reading of the pack; here the pack's voltage, before the "
                               "board's ADC"}]

    def senses(self):
        """The episode's (rtb/record/senses.py reads them after each of its ticks): refused by name before or after it."""
        phase = self.phase
        if not isinstance(phase, Episode):
            raise refused("turtlebot3.Kit", "senses", phase)
        out = {"wheels": {"position": [self.servos[i].value("PRESENT_POSITION") for i in (1, 2)],
                          "speed": [self.servos[i].value("PRESENT_VELOCITY") for i in (1, 2)]}}
        *r, ticks = self.readings.read()  # the board's newest tick's, the devices process's
        if ticks:
            out["imu"] = {"accel": rounded(r[0:3], 3), "gyro": rounded(r[3:6], 4)}
            out["power"] = {"pack": round(r[6], 2)}
        ring = self.lidar.ring
        if ring is not None:
            out["scan"] = {"t": round((ring[0] - phase.anchor_ns) / 1e9, 3), "mm": ring[1]}
        return out

    def own_report(self):
        """The plant's side and the devices process's, which `ask_kit` fetches (rtb/robots/turtlebot3/devices.py's `asked`): a process
        that has failed leaves out its keys, and the gate says so."""
        if self.host is None:
            return {}
        theirs = self.host.ask_kit({"report": True}) or {}
        faults = [*self.faults, *theirs.pop("faults", ())]
        out = {**super().own_report(), **theirs, "pack_v": self.pack_v,
               "imu": {**theirs.get("imu", {}), "gyro_offset_rad_s": [round(float(x), 6) for x in self.gyro_offset],
                       "gyro_scale": [round(float(x), 6) for x in self.gyro_scale],
                       "accel_offset_m_s2": [round(float(x), 6) for x in self.accel_offset]},
               "wheels": {"tyre_radius_m": [round(r, 6) for r in self.tyres], "track_m": round(self.track, 6)},
               "lidar": {"dropped": self.scan.dropped}}  # packets the devices process was too slow to take (4 s of them)
        out["boot"] = {**theirs.get("boot", {}), **self.boot}
        if self.in_episode:  # the boot's end to the episode's first step
            out["boot"]["gap_ms"] = round((self.phase.anchor_ns - self.boot["booted_s"] * 1e9) / 1e6, 2)
        out["exits"] = dict(self.host.exits)
        if faults:
            out["faults"] = faults
        return out

    def save(self, out_dir):
        super().save(out_dir)
        if not self.records or self.host is None:
            return
        out = Path(out_dir) / "turtlebot3"
        out.mkdir(parents=True, exist_ok=True)
        self.host.ask_kit({"save": str(out)})
        (out / "lidar.log").write_text("".join("%s %s %s\n" % e for e in self.lidar.log), encoding="utf-8")



class Pilot(_Pilot):
    """Drives the Burger with cmd_vel, which RTB's relay publishes on the robot's computer (`on_cmd_vel`). The
    robot keeps a command until the next, so one is sent when it changes and again every `RESEND_S`. The faster wheel
    is kept within `ENVELOPE` (|linear.x| + 0.08 |angular.z|): over the servo's 0.2097 m/s its goal would be refused, the
    wheel would keep its last speed and the robot veer (the sheet's cmd_vel). The pilot keeps the turn it wants and
    slows the drive to stay inside. 0.2 m/s ahead and 1.5 rad/s, with the
    envelope at 0.205 m/s, a margin under 0.2097 for the pilot's rounding to 0.001 (RTB's assumption); the alternative,
    asking for the 0.21 the sheet allows alone, leaves no room to steer at full speed."""
    VMAX, WMAX = robot("turtlebot3").drive.max  # the manifest's
    ARRIVE_M = 0.1
    RESEND_S = 1.0
    ENVELOPE = 0.205  # m/s at the faster wheel

    def velocity(self, vx, vy, vz, wz):
        w = float(np.clip(wz, -self.WMAX, self.WMAX))
        room = max(0.0, self.ENVELOPE - TRACK_HALF * abs(w))
        return [{"verb": "cmd_vel", "linear.x": float(np.clip(vx, -room, room)), "angular.z": w}]
