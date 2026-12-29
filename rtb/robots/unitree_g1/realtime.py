"""The Unitree G1 on the real-time host. Unitree's own, unmodified, are its controller `g1_ctrl` (the balance, the walk
and the arms) and its example client `stand`, which asks for the stand and then for mode 506, as an owner does at
power-on. RTB's are `g1_board` (docker/unitree_g1/board.cpp), the parts Unitree publishes no source of (the motor board,
the hands, the "sport" service and the odometry), and the `camera` node, in the place of Intel's.

The robot is held up by its pelvis until its controller balances it, as an owner's gantry holds it.
"""

from __future__ import annotations

import math
import shlex

import mujoco
import numpy as np

from rtb.hosts.realtime import PICTURES, RELAY_SOCKET, BootFailed, Limits, Mailbox, Realtime, Unit, login_env
from rtb.kits import motor_bus, realsense_feed
from rtb.mujoco.robots.senses import Fusion

from . import bus

FOLDER = "/opt/unitree/deploy/robots/g1_29dof"
# the robot's port on its cable, or its loopback where nothing is plugged in (an unsealed run)
PORT = 'port=$(sh /opt/rtb/g1/port.sh ) && exec '
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_HZ, CAMERA_FOVY_DEG = 640, 480, 15.0, 42.5  # a D435i's colour, at one of its own rates
CAMERA_POS, CAMERA_PITCH = (0.0576235, 0.01753, 0.42987), 0.8307767239493009  # Unitree's URDF, on torso_link
UNITS = (
    Unit("g1_board", ("sh", "-c", f'{PORT}g1_board {bus.PATH} "$port"'), "unitree"),
    # its control thread asks for CPU 0, which a trial may not have
    Unit("g1_ctrl", ("sh", "-c", f'{PORT}./build/g1_ctrl --network "$port"'), "unitree", {"LD_PRELOAD": "/usr/local/lib/anycpu.so"},
         cwd=FOLDER),
    Unit("stand", ("sh", "-c", f'{PORT}sh /opt/rtb/g1/stand.sh "$port"'), "unitree", ends=True),
    Unit("camera", ("sh", "-c", f'port=$(sh /opt/rtb/g1/port.sh ) && {{ [ "$port" = lo ] || '
                    f'export FASTRTPS_DEFAULT_PROFILES_FILE=/opt/rtb/g1/fastdds.xml ; }} && exec ' + shlex.join(realsense_feed.argv(
                        PICTURES, "/opt/rtb/g1", "/camera/camera", CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FOVY_DEG))), "unitree"),
)
REALTIME = Realtime(
    "unitree_g1", cpus=4, memory="4g", units=UNITS, setup=". /opt/ros/jazzy/setup.sh",
    nodes=(Mailbox(bus.PATH, bus.GROUP, bus.FRAME, 170_000, bus.SPI_HZ),),
    env=login_env("unitree"),
    reference_units=(Unit("drive", ("sh", "-c", f'{PORT}g1_drive "$port" {RELAY_SOCKET}'), "unitree", ends=True),),
    limits=Limits(loop=bus.PATH, loop_hz=450, loop_unit="g1_board"), time_band_rel=0.1)

# the pose it is held in, and stands in: Unitree's own (config.yaml's FixStand)
STANCE = np.array([-0.2, 0, 0, 0.42, -0.23, 0] * 2 + [0, 0, 0] + [0.35, 0.18, 0, 0.4, 0, 0, 0]
                  + [0.35, -0.18, 0, 0.4, 0, 0, 0] + [0] * 14)
DROP_M = 0.006  # its soles over the floor while it is held
BALANCING_KP = 150.0  # the first motor's stiffness: Unitree's stand asks for 100, its decoupled controller for 200
HELD_ON_S, STOOD_S = 1.0, 2.0
# the sensors' errors, one standard deviation of a sample's noise and of what stays through a run (all estimated)
GYRO_NOISE, ACC_NOISE, ANGLE_NOISE, SPEED_NOISE = 0.005, 0.05, 0.0005, 0.02
TILT_OFF, YAW_DRIFT = math.radians(0.3), 2e-4  # rad; rad/s


def body() -> mujoco.MjSpec:
    """MuJoCo Menagerie's G1 with its Dex3-1 hands."""
    from rtb.mujoco.assets import menagerie_spec

    return motor_bus.driven(menagerie_spec("unitree_g1", "g1_with_hands"), bus.PERIOD_NS)


class Body(motor_bus.Body):
    down = staticmethod(bus.down)

    def __init__(self, model, data, prefix: str, rng: np.random.Generator):
        super().__init__(model, data, rng, [prefix + name for name in bus.MOTORS])
        self.root = int(model.body(prefix + "pelvis").jntadr[0])
        self.free, self.free_v = int(model.jnt_qposadr[self.root]), int(model.jnt_dofadr[self.root])
        self.imus = [(model.site(f"{prefix}imu_in_{at}").id,
                      *(int(model.sensor(f"{prefix}imu-{at}-{what}").adr[0]) for what in ("angular-velocity", "linear-acceleration")))
                     for at in ("pelvis", "torso")]
        data.qpos[self.q] = STANCE
        mujoco.mj_kinematics(model, data)
        soles = [g for g in range(model.ngeom) if model.geom_contype[g]
                 and model.body(model.geom_bodyid[g]).name in (f"{prefix}left_ankle_roll_link", f"{prefix}right_ankle_roll_link")]
        floor = data.qpos[self.free + 2] - model.body_pos[model.jnt_bodyid[self.root]][2]
        data.qpos[self.free + 2] += floor + DROP_M - min(data.geom_xpos[g][2] - model.geom_size[g][0] for g in soles)
        self.gantry: np.ndarray | None = data.qpos[self.free:self.free + 7].copy()  # where it is held; None once let go
        self.stiff = 0.0  # its first motor, as asked
        self.balancing_at: float | None = None  # when its own controller took hold
        self.let_go_at: float | None = None
        self.fusions = [Fusion(rng, YAW_DRIFT, TILT_OFF) for _ in self.imus]
        mujoco.mj_forward(model, data)

    def _imu(self, t: float, site: int, gyro: int, acc: int, fusion: Fusion) -> np.ndarray:
        """Its orientation, its rates and its specific force."""
        s = self.data.sensordata
        return np.concatenate([fusion(self.data.site_xmat[site], t), s[gyro:gyro + 3] + self.rng.normal(0, GYRO_NOISE, 3),
                               s[acc:acc + 3] + self.rng.normal(0, ACC_NOISE, 3)])

    def publish(self, path: str, t_ns: int) -> bytes:
        d, n = self.data, len(bus.MOTORS)
        t = t_ns / 1e9
        pelvis, torso = (self._imu(t, *imu, fusion) for imu, fusion in zip(self.imus, self.fusions))
        q, torque = d.qpos[self.q] + self.rng.normal(0, ANGLE_NOISE, n), d.actuator_force[self.motors].copy()
        self.told = pelvis, q, torque
        return bus.up(t_ns // 1_000_000, pelvis, torso, q, d.qvel[self.v] + self.rng.normal(0, SPEED_NOISE, n), d.qacc[self.v], torque)

    def ask(self, asked: np.ndarray) -> None:
        super().ask(asked)
        self.stiff = asked[0, 3]

    def step(self, t: float) -> None:
        """Before the physics step at `t`: held up until its controller has balanced it for `HELD_ON_S`."""
        if self.gantry is None:
            return
        if self.balancing_at is None and self.stiff >= BALANCING_KP:
            self.balancing_at = t
        if self.balancing_at is not None and t >= self.balancing_at + HELD_ON_S:
            self.gantry, self.let_go_at = None, t
            return
        self.data.qpos[self.free:self.free + 7] = self.gantry
        self.data.qvel[self.free_v:self.free_v + 6] = 0.0

    def stands(self, t: float) -> bool:
        """It has stood by itself for `STOOD_S`. A fall fails the boot."""
        if self.let_go_at is None:
            return False
        w, x, y, z = self.data.qpos[self.free + 3:self.free + 7]
        if 1 - 2 * (x * x + y * y) < 0.8:
            raise BootFailed("the robot fell as its controller took hold")
        return t >= self.let_go_at + STOOD_S
