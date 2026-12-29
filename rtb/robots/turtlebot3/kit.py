"""ROBOTIS TurtleBot3 Burger: a 1 kg two-wheeled ROS 2 robot with its maker's code in the loop, on the real-time host.

ROBOTIS's three programs run in the robot's container (realtime.py), and its OpenCR's firmware, the servos' bus and both
USB ports in the devices process (devices.py). Here are the servos' Present values and torques, the IMU's truth and the
lidar's head. The two sides meet in the tables. The board never waits: a late physics step makes its readings old, never
its answer late. Past `LIMITS.lag_ms` that voids the run."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import mujoco
import numpy as np

from rtb.core import cachefile
from rtb.core.world import REPO
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.tables import seed_of
from rtb.kits import drive
from rtb.kits.base import rounded
from rtb.kits.lds03 import COMMAND, LDS03, Raycaster, stream_sink
from rtb.kits.picture_ring import bgr8, raw_pictures
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.ros_camera_feed import CAMERA
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet, StateField
from rtb.kits.surfaces import Floors
from rtb.kits.xl430 import XL430
from rtb.mujoco.assets import attach, copy_options
from rtb.robots import robot

from . import camera as tc
from . import devices as td
from .firmware import TICK_NS
from .wire import REALTIME

STEP_NS = 2 * TICK_NS  # 2 ms, MuJoCo's default and ample at 0.22 m/s: a loaded machine can't keep up with 1 ms steps
PACK_V = 12.0  # the default pack voltage (assumed)
BOOT_CHECK_EVERY = 25  # steps between looks at the units' logs in the boot: 50 ms
RUN = b"Run!"  # turtlebot3_node's log, once its loop runs

# ROBOTIS's robotis_mujoco_menagerie at d8344c0, robotis_tb3, Apache-2.0. Each sha256 is its committed blob's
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
# What RTB changes in it: the base's mass, to the URDF's total (1.0017 kg with the wheels' 0.0285 each); the IMU's and
# lidar's sites, from the URDF; torque-driven wheels; the step; and a caster that rolls. As shipped the caster drags at
# the floor's friction and the wheels slip (0.1 m/s makes 0.074, measured). So the sphere gets priority 1, and the base
# mesh loses the ball's vertices, which would touch the floor too: those within `BALL_HALF` in x and y, below `BALL_TOP`
BASE_MASS = 0.9447
BALL_HALF = 0.014  # m
BALL_TOP = 0.007  # m above the floor, in the base's frame
IMU_POS = (-0.032, 0.0, 0.078)
LIDAR_POS = (-0.032, 0.0, 0.182)
WHEELS = ("wheel_left", "wheel_right")  # the joints of servos 1 and 2
# Each axis's offset, uniform (assumed) within the ICM-20648 datasheet's initial tolerances (DS-000179 v1.5, Tables 1
# and 2): the gyro's ±5 dps, which the calibrations at boot take out, and the accelerometer's ±25 mg, which stays
GYRO_OFFSET = math.radians(5.0)  # rad/s, each axis's bound
ACCEL_OFFSET = 0.025 * 9.80665  # m/s², each axis's bound
# Each axis's gyro sensitivity, uniform (assumed) within TDK's ±1.5% (ICM-20648 product sheet, 5 June 2019)
GYRO_SENSITIVITY = 0.015  # each axis's bound, a fraction of the rate
# The robot's own wheels, normal (assumed: ROBOTIS publishes no tolerance): a scale the tyres share, each tyre's own
# part, and the track. ROBOTIS's code keeps its nominal 0.033 m and 0.160 m, so /odom drifts as a real Burger's does.
# The meshes keep their shape: a tyre's radius is its servo's shaft against its joint (`shaft`)
WHEEL_ERRORS = {"radius_sd": 0.015, "tyre_sd": 0.003, "track_sd": 0.015}
_ZERO3 = np.zeros(3)  # read only
TRACK_HALF = 0.08  # m: each wheel's distance from the centre, as the firmware turns angular.z into wheel speeds
TYRE_R = 0.033  # m: ROBOTIS's nominal radius, and the meshes' (33.01 mm at the rims, measured)

# the faults a bench makes (`Kit.fault`)
FAULTS = {
    "drop2": "the bus: ID 2's next sync-read status withheld",
    "late<ms>": "the world: its devices process held <ms> ms before the board's answer to the node's next velocity WRITE goes "
                "out, as a stalled host holds it (late30: 30 ms), the answer whose margin to the node's timeout is the least",
}


def model_dir() -> Path:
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
    caster.priority = 1  # its condim 1 and friction 1e-4 govern its contacts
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
    base.add_site(name="camera", pos=list(tc.POS))  # the camera's lens: massless, and not what the renderer reads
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
    # Its reference's time over a way (rtb/core/estimate.py), fitted to tests/baselines/ by `python -m rtb dev pace
    # --robot turtlebot3`. `find_s` is negative because the wait for a moving thing is counted in full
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
    # From ROBOTIS's code: the firmware sets each wheel's goal to (int)((v -/+ 0.08 w) x 1263.63), limited to 337
    # (turtlebot3_motor_driver.cpp). The XL430 refuses one over its Velocity Limit, 265, and a Sync Write has no reply,
    # so the wheel keeps its last goal. Each Arg's range is what is never refused alone: 0.21 m/s or 2.63 rad/s make 265
    commands=(
        Command("cmd_vel", "velocity",
                (Arg("linear.x", unit="m/s", lo=-0.21, hi=0.21, doc="forward"),
                 Arg("angular.z", unit="rad/s", lo=-2.63, hi=2.63, doc="counter-clockwise")),
                "The /cmd_vel topic, geometry_msgs/TwistStamped, which your own ROS 2 node publishes. " + _CMD_VEL),
    ),
    sensors=(
        Sensor("lidar", "lidar", "LDS-03: 360 degrees, 0.05-12 m, about 10 Hz, accurate to 10 mm to 1 m, 20 mm beyond",
               10.0,
               "rtb/kits/lds03.py behind the driver's tty: rays from the lidar site, with the head's range error, "
               "packets as the head sends them",
               "V/M"),
        Sensor("imu", "imu", "ICM-20648 on the OpenCR: 3-axis gyro and accelerometer", 1125.0,
               "the physics' accelerometer and gyro with the datasheet's noise, its zero-rate and zero-g offsets and "
               "the gyro's sensitivity per seed, and the zero-rate output's walk, through the chip's register model "
               "(chips/icm20648.c), read by ROBOTIS's driver in the firmware", "V/M"),
        Sensor("wheels", "encoders", "XL430-W250-T: 4096-step absolute encoders, velocity, load, voltage", 50.0,
               "the joints' angles and speeds in register units (rtb/kits/xl430.py)", "V/M"),
    ),
    state=(
        StateField("odom", "turtlebot3_node's nav_msgs/Odometry on /odom, from the wheels' positions and the IMU's "
                   "heading", "m, rad", 20.0),
    ),
    cameras=(Camera("front", "Raspberry Pi Camera Module v2 (Sony IMX219, 62.2 x 48.8 degrees, fixed focus) on a mount "
                    f"at the front: {tc.WIDTH} x {tc.HEIGHT}, as camera_ros publishes it on /camera/image_raw (bgr8) and "
                    "/camera/image_raw/compressed (JPEG), each stamped with the time it was taken; about 30 frames a "
                    "second on the robot", tc.FOVY_DEG, "base", tc.POS, 0.0, tc.WIDTH, tc.HEIGHT, ev="V/M",
                    stands=(0.08, 0.10, 0.0)),),
    notes=(
        "The camera is ROBOTIS's documented option for the TurtleBot3, the Raspberry Pi Camera Module v2, which an "
        "owner buys and fits; a Burger as sold has none. ROBOTIS documents no dimension of its mount: it is where "
        "ROBOTIS's Gazebo model of a Burger with a camera has it, and it weighs nothing here.",
        "The camera's ROS 2 node is RTB's own, publishing the pictures the simulation draws on the topics camera_ros's "
        "camera_node publishes for ROBOTIS's camera.launch.py, with its frame_id, camera; it runs from the robot's "
        "boot, where an owner starts the launch. camera_ros's parameters, its /camera/set_camera_info service and "
        "its /diagnostics are not there. The pictures are a pinhole camera's, sharp, with no sensor noise or rolling "
        "shutter. /camera/image_raw is bgr8, where camera.launch.py's default format gives bgra8 on "
        "the robot: three bytes a pixel in place of four, with no alpha.",
        "The firmware boots for 9 s before the robot computer starts (assumed), and the episode starts once "
        "turtlebot3_node runs and the lidar spins.",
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
    STEP_NS = STEP_NS
    DEVICES = td.__name__
    SEALED = "publish /cmd_vel from your own ROS 2 node"
    KIT_OPTIONS = RealtimeKit.KIT_OPTIONS | {"pack_v"}
    radius = 0.13  # the base's corners from the model's origin, 0.032 m behind its centre
    half_height = 0.1
    root = "base"
    feet = ("wheel_left", "wheel_right")

    def build(self, scene, prefix, pos, yaw):
        child = burger_spec()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def set_supply(self, fraction: float) -> None:
        self.pack_v = self.nominal_v * fraction

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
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
        # each servo's horn faces out of the robot, so its positive way is its joint's on the left wheel only
        mujoco.mj_kinematics(model, data)
        self.mounts = []
        for j in joints:
            out = data.xpos[j.bodyid[0]] - data.xpos[self.base_id]
            self.mounts.append(1 if float(np.dot(data.xaxis[j.id], out)) > 0 else -1)
        self.laws = {sid: XL430(m, loop_s=STEP_NS / 1e9) for sid, m in zip((1, 2), self.mounts)}
        self.friction: list[float | None] = [None, None]  # each wheel joint's frictionloss as last set (`_drive`)
        self.noise = rng.spawn(1)[0]  # the IMU's, which the devices process draws (`devices_config`)
        self.lidar_noise = rng.spawn(1)[0]  # the LDS-03's range error, a stream of its own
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
        # set up before the devices process exists: from then only the Present items are the physics'
        self.servos = {d.id: d for d in td.wheels(self.tables)}
        self.imu_truth, self.pack = self.tables.sample(td.IMU), self.tables.sample(td.PACK)
        self.power, self.readings = self.tables.sample(td.POWER), self.tables.sample(td.READINGS)
        self.scan, self.lidar_commands = self.tables.stream(td.SCAN), self.tables.stream(td.LIDAR_COMMANDS)
        self.faults: list[str] = []  # the faults made, "kind@ns" on the host's clock
        cast = Raycaster(model, data, prefix + "lidar", Floors(self.place), self.base_id)
        self.lidar = LDS03(cast, stream_sink(self.scan), noise=self.lidar_noise)

    def ring_pictures(self, crossing):
        return raw_pictures(crossing, CAMERA, tc.WIDTH, tc.HEIGHT, bgr8)

    def devices_config(self, seed):
        return {**super().devices_config(seed), "gyro_offset": self.gyro_offset.tolist(),
                "accel_offset": self.accel_offset.tolist(), "gyro_scale": self.gyro_scale.tolist(),
                "noise": seed_of(self.noise)}

    def set_down(self) -> None:
        self._newest_physics()  # the robot at rest, which the firmware reads while it runs alone
        self._sense()

    def booted(self, host) -> bool:
        """turtlebot3_node has found the board and its servos, and the lidar's driver has started the head."""
        if self.steps % BOOT_CHECK_EVERY:
            return False
        return self.lidar.since is not None and RUN in host.log("turtlebot3_node")

    def sense_body(self) -> None:
        self._sense()  # the newest physics, for the board's ticks while the host waits for the step's moment
        self._newest_physics()

    def step_body(self, moment) -> None:
        for record in iter(self.lidar_commands.take, None):  # the driver's start and stop, as they reached the tty
            self.lidar.command(*COMMAND.unpack(record))
        self.lidar.measure(moment.t_ns)
        self._drive()
        # The OpenCR cuts the motor bus on undervoltage: stop before missing replies corrupt the odometry. A solver can
        # reach its log and a node's exit, so neither is evidence of a power cut
        if (self.pack_v < 11.0 and self.in_episode and self.device_failure is None
                and not self.power.read()[0]):
            self.device_failure = {"t_s": moment.t_ns / 1e9,
                                   "why": f"OpenCR cut motor power at {self.pack_v:.2f} V"}

    def fault(self, kind: str, t_ns: int) -> None:
        """Makes a fault of `FAULTS` now, between steps, at `t_ns` on the host's clock."""
        if kind not in FAULTS and td.late_ms(kind) is None:
            raise ValueError(f"no fault {kind!r}; faults: {', '.join(FAULTS)}")
        self.host.ask_kit({"fault": kind, "t_ns": t_ns})
        self.faults.append(f"{kind}@{t_ns}")

    def _sense(self) -> None:
        on, *resets = self.power.read()  # each servo's power-ups so far: its encoder's turns are rebased at each
        for servo, n in zip(self.servos.values(), resets):
            servo.turn_resets = n
        q, v = self.data.qpos, self.data.qvel
        for (sid, phys), qa, da, k in zip(self.laws.items(), self.qadr, self.dadr, self.shaft):
            with self.servos[sid].group():  # a SYNC READ sees one step's Present items
                phys.sense(self.servos[sid], float(q[qa]) * k, float(v[da]) * k, self.pack_v, on == 1)

    def _drive(self) -> None:
        """Each servo's torque for the coming step, and its friction: the bearing's with the torque on, the back-driven
        gearbox's with it off. Both are the shaft's, scaled to the joint (`shaft`)."""
        v, supplied = self.data.qvel, self.power.read()[0] == 1
        for k, ((sid, phys), da, act, s) in enumerate(zip(self.laws.items(), self.dadr, self.act, self.shaft)):
            servo = self.servos[sid]
            if (f := phys.friction(servo, supplied)) != self.friction[k]:
                self.friction[k] = f
                self.model.dof_frictionloss[da] = f * s
            self.data.ctrl[act] = phys.torque(servo, float(v[da]) * s, self.pack_v, supplied) * s

    def _newest_physics(self) -> None:
        if not self.steps:  # not yet stepped, so no sensor data: at rest on the floor, gravity's reaction and no rate
            if self._rest is None:
                self._rest = self.data.site_xmat[self.imu_site].reshape(3, 3).T @ -self.model.opt.gravity
            force, rate = self._rest, _ZERO3
        else:
            s = self.data.sensordata
            force, rate = s[self.accel:self.accel + 3], s[self.gyro:self.gyro + 3]
        self.imu_truth.write(*force, *rate)
        self.pack.write(self.pack_v)

    def on_cmd_vel(self, args, t):
        return self.relayed(drive.line(args["linear.x"], 0.0, args["angular.z"]))

    def observe_state(self):
        return {}  # the robot reports over ROS 2, not RTB's tool

    def senses_index(self):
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
        out = {"wheels": {"position": [self.servos[i].value("PRESENT_POSITION") for i in (1, 2)],
                          "speed": [self.servos[i].value("PRESENT_VELOCITY") for i in (1, 2)]}}
        *r, ticks = self.readings.read()  # the board's newest tick's
        if ticks:
            out["imu"] = {"accel": rounded(r[0:3], 3), "gyro": rounded(r[3:6], 4)}
            out["power"] = {"pack": round(r[6], 2)}
        ring = self.lidar.ring
        if ring is not None:
            out["scan"] = {"t": round((ring[0] - self.anchor_ns) / 1e9, 3), "mm": ring[1]}
        return out

    def own_report(self):
        """A devices process that failed leaves its keys out."""
        if self.host is None:
            return {}
        theirs = self.host.ask_kit({"report": True}) or {}
        faults = [*self.faults, *theirs.pop("faults", ())]
        out = {**super().own_report(), **theirs, "pack_v": self.pack_v,
               "imu": {**theirs.get("imu", {}), "gyro_offset_rad_s": [round(float(x), 6) for x in self.gyro_offset],
                       "gyro_scale": [round(float(x), 6) for x in self.gyro_scale],
                       "accel_offset_m_s2": [round(float(x), 6) for x in self.accel_offset]},
               "wheels": {"tyre_radius_m": [round(r, 6) for r in self.tyres], "track_m": round(self.track, 6)},
               "lidar": {"dropped": self.scan.dropped}}  # packets the devices process was too slow to take
        booted_ns = self.boot_steps * STEP_NS
        out["boot"] = {**theirs.get("boot", {}), "booted_s": round(booted_ns / 1e9, 3)}
        if self.in_episode:  # the boot's end to the episode's first step
            out["boot"]["gap_ms"] = round((self.anchor_ns - booted_ns) / 1e6, 2)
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
    """Drives the Burger with cmd_vel, sent when it changes and every `RESEND_S`. The faster wheel stays within
    `ENVELOPE`: past the servo's limit its goal is refused and the robot veers. So the turn slows the drive."""
    VMAX, WMAX = robot("turtlebot3").drive.max  # the manifest's
    ARRIVE_M = 0.1
    RESEND_S = 1.0
    ENVELOPE = 0.205  # m/s at the faster wheel: under 0.2097, with room for rounding to 0.001 (assumed)

    def velocity(self, vx, vy, vz, wz):
        w = float(np.clip(wz, -self.WMAX, self.WMAX))
        room = max(0.0, self.ENVELOPE - TRACK_HALF * abs(w))
        return [{"verb": "cmd_vel", "linear.x": float(np.clip(vx, -room, room)), "angular.z": w}]
