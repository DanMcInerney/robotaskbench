"""The Unitree Go2 on the real-time host. `go2_board` (docker/unitree_go2/board.cpp) is RTB's and stands in for all of
the Go2's own programs: the "sport", "motion_switcher" and "videohub" services, the topics, and the legs' controller. It
is told only what a Go2 measures (its joints, its IMU, the force under each foot, the lidar's points), and works out for
itself where it is and how fast it goes. At power-on the robot stands up by itself, as a real one does."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from rtb.hosts.realtime import PICTURES, RELAY_SOCKET, BootFailed, Limits, Mailbox, Realtime, Unit, login_env
from rtb.kits import motor_bus
from rtb.mujoco.robots.senses import Fusion

from . import bus

# the robot's port on its cable, or its loopback where nothing is plugged in (an unsealed run)
PORT = "export ROBOT_PORT=$(sh /opt/rtb/go2/port.sh ) && exec "
# No message is over 1,400 bytes: a cloud or a picture is cut into DDS's own fragments and never into IP's, whose
# reassembly pool every trial on a machine shares
CYCLONEDDS = ('<CycloneDDS><Domain id="any"><General><Interfaces><NetworkInterface name="${ROBOT_PORT}"/></Interfaces>'
              "<MaxMessageSize>1400B</MaxMessageSize><FragmentSize>1300B</FragmentSize></General></Domain></CycloneDDS>")
UNITS = (Unit("go2_board", ("sh", "-c", f"{PORT}go2_board {bus.PATH} {PICTURES}"), "unitree"),)
REALTIME = Realtime(
    "unitree_go2", cpus=2, memory="2g", units=UNITS,
    nodes=(Mailbox(bus.PATH, bus.GROUP, bus.FRAME, 170_000, bus.SPI_HZ),),
    env={**login_env("unitree"),
         "CYCLONEDDS_URI": CYCLONEDDS},
    reference_units=(Unit("drive", ("sh", "-c", f'{PORT}go2_drive "$ROBOT_PORT" {RELAY_SOCKET}'), "unitree", ends=True),),
    limits=Limits(loop=bus.PATH, loop_hz=450, loop_unit="go2_board"), time_band_rel=0.1)

# The front camera's place is Unitree's (the URDF's front_camera joint). An owner's calibration measured 90 degrees
# across 1280 x 720 (fx 864, k1 -0.35, k2 0.10): RTB draws a pinhole as wide, without the distortion. The rate is RTB's
CAMERA_POS, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FOVY_DEG, CAMERA_HZ = (0.33, 0.0, 0.04), 1280, 720, 58.6, 10.0
JPEG_QUALITY = 85

# The L1 lidar's place is Unitree's (the URDF's radar_joint). Its sheet: 21,600 points a second over the half of space
# its base faces away from, 11 turns a second, 180 sweeps up and down (assumed even), 0.05 to 30 m, within 2 cm
LIDAR_POS, LIDAR_PITCH = (0.28945, 0.0, -0.046825), 2.8782
LIDAR_POINTS, LIDAR_TURNS, LIDAR_SWEEPS, LIDAR_M, LIDAR_NOISE_M = 21_600, 11.0, 180.0, (0.05, 30.0), 0.01

# how it lies at power-on: folded, as Unitree's own stand example lays it down
LYING = np.array([-0.1, 1.36, -2.65, 0.1, 1.36, -2.65, -0.3, 1.36, -2.65, 0.3, 1.36, -2.65])
STANDING = np.tile([0.0, 0.86, -1.72], 4)  # as its controller stands it, 0.30 m high
STOOD_M, STOOD_S, BOOT_S = 0.27, 2.0, 15.0
# the sensors' errors, one standard deviation of a sample's noise and of what stays through a run (all estimated)
GYRO_NOISE, ACC_NOISE, ANGLE_NOISE, SPEED_NOISE, FOOT_NOISE_N = 0.005, 0.05, 0.0005, 0.02, 2.0
TILT_OFF, YAW_DRIFT = math.radians(0.3), 2e-4  # rad; rad/s


def body() -> mujoco.MjSpec:
    """MuJoCo Menagerie's Go2."""
    from rtb.mujoco.assets import menagerie_spec

    spec = motor_bus.driven(menagerie_spec("unitree_go2", "go2"), bus.PERIOD_NS)
    for a in spec.actuators:
        a.forcelimited, a.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-a.ctrlrange[1], a.ctrlrange[1]]
    for what, kind in (("gyro", mujoco.mjtSensor.mjSENS_GYRO), ("acc", mujoco.mjtSensor.mjSENS_ACCELEROMETER)):
        spec.add_sensor(name=f"imu-{what}", type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    for leg in bus.LEGS:
        spec.body(f"{leg}_calf").add_site(name=f"{leg}_foot", pos=spec.geom(leg).pos, size=[0.03, 0.03, 0.03])
        spec.add_sensor(name=f"{leg}_force", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE,
                        objname=f"{leg}_foot")
    return spec


def _lowest(model, data, geom: int) -> float:
    centre, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
    turn = data.geom_xmat[geom].reshape(3, 3)
    return float(data.geom_xpos[geom][2] + turn[2] @ centre - np.abs(turn[2]) @ half)


class Lidar:
    """Each point is a ray from where the robot is at that step. What its own legs hide comes back as nothing."""

    def __init__(self, model, data, root_body: int, rng: np.random.Generator):
        self.model, self.data, self.root_body, self.rng = model, data, root_body, rng
        self.own = np.flatnonzero(model.body_rootid[model.geom_bodyid] == root_body)
        c, s = math.cos(LIDAR_PITCH), math.sin(LIDAR_PITCH)
        self.mount = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        self.taken = 0

    def points(self, t: float) -> tuple[int, np.ndarray]:
        """The points since the last call, up to `t` on its clock, in its own frame, and the first's number."""
        until = int(t * LIDAR_POINTS)
        if until < self.taken or until - self.taken > bus.POINTS:  # the clock started again, or it was off
            self.taken = max(0, until - bus.POINTS)
        first, n = self.taken, until - self.taken
        self.taken = until
        if not n:
            return first, np.zeros((0, 3))
        when = np.arange(first, until) / LIDAR_POINTS
        round_, up = 2 * math.pi * LIDAR_TURNS * when, math.pi / 2 * (1 - np.abs(1 - 2 * (LIDAR_SWEEPS * when % 1)))
        rays = np.stack([np.cos(up) * np.cos(round_), np.cos(up) * np.sin(round_), np.sin(up)], axis=1)
        turn = self.data.xmat[self.root_body].reshape(3, 3)
        origin = self.data.xpos[self.root_body] + turn @ LIDAR_POS
        geom, far = np.empty(n, dtype=np.int32), np.empty(n)
        mujoco.mj_multiRay(self.model, self.data, origin, (rays @ (turn @ self.mount).T).ravel(), None, 1, self.root_body, geom, far,
                           None, n, LIDAR_M[1])
        seen = (geom >= 0) & (far >= LIDAR_M[0]) & (far <= LIDAR_M[1]) & ~np.isin(geom, self.own)
        return first, rays * np.where(seen, far + self.rng.normal(0, LIDAR_NOISE_M, n), 0.0)[:, None]


class Body(motor_bus.Body):
    """With no `lidar`, no point ever comes."""

    down = staticmethod(bus.down)

    def __init__(self, model, data, prefix: str, rng: np.random.Generator, *, pose=LYING, lidar: bool = True):
        super().__init__(model, data, rng, [prefix + name for name in bus.MOTORS])
        self.root_body = model.body(prefix + "base").id
        self.free = int(model.jnt_qposadr[model.body_jntadr[self.root_body]])
        self.imu = model.site(prefix + "imu").id
        self.gyro, self.acc = (int(model.sensor(f"{prefix}imu-{w}").adr[0]) for w in ("gyro", "acc"))
        self.feet = np.array([int(model.sensor(f"{prefix}{leg}_force").adr[0]) for leg in bus.LEGS])
        self.lidar = Lidar(model, data, self.root_body, rng.spawn(1)[0]) if lidar else None
        self.lidar_on = False  # as the board has it, once it is up
        self.stood_at: float | None = None
        data.qpos[self.q] = pose
        mujoco.mj_kinematics(model, data)
        mine = [g for g in np.flatnonzero(model.body_rootid[model.geom_bodyid] == self.root_body) if model.geom_contype[g]]
        floor = data.qpos[self.free + 2] - model.body_pos[self.root_body][2]
        data.qpos[self.free + 2] += floor + 0.002 - min(_lowest(model, data, g) for g in mine)
        self.floor, self.fusion = floor, Fusion(rng, YAW_DRIFT, TILT_OFF)
        mujoco.mj_forward(model, data)

    def sense(self, t: float) -> tuple[np.ndarray, ...]:
        """What it measures of itself, as `bus.up` packs it."""
        d, n = self.data, len(bus.MOTORS)
        s, noise = d.sensordata, self.rng.normal
        return (self.fusion(d.site_xmat[self.imu], t),
                s[self.gyro:self.gyro + 3] + noise(0, GYRO_NOISE, 3), s[self.acc:self.acc + 3] + noise(0, ACC_NOISE, 3),
                d.qpos[self.q] + noise(0, ANGLE_NOISE, n), d.qvel[self.v] + noise(0, SPEED_NOISE, n), d.qacc[self.v].copy(),
                d.actuator_force[self.motors].copy(), np.maximum(0, s[self.feet] + noise(0, FOOT_NOISE_N, 4)))

    def publish(self, path: str, t_ns: int) -> bytes:
        t = t_ns / 1e9
        self.told = self.sense(t)
        first, points = self.lidar.points(t) if self.lidar and self.lidar_on else (0, None)
        return bus.up(t_ns // 1_000_000, *self.told, first=first, points=points)

    def ask(self, lidar_on: bool, asked: np.ndarray) -> None:
        self.lidar_on = lidar_on
        super().ask(asked)

    def stands(self, t: float) -> bool:
        """It has stood up and stayed up for `STOOD_S`."""
        if self.data.qpos[self.free + 2] - self.floor < STOOD_M:
            self.stood_at = None
        elif self.stood_at is None:
            self.stood_at = t
        if self.stood_at is None and t > BOOT_S:
            raise BootFailed("the robot did not stand up")
        return self.stood_at is not None and t >= self.stood_at + STOOD_S
