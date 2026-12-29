"""The Franka Research 3 on the real-time host. `fr3_control` (docker/franka_fr3/control.cpp) is RTB's, in the place of
Franka's control box, whose program Franka doesn't publish: it answers libfranka by Franka's own message definitions,
the arm on port 1337 and the hand on 1338. The cameras' nodes are RTB's in the place of Intel's.

The controller and the physics each step at the interface's 1 kHz on their own time, so a command may act a step late.
"""

from __future__ import annotations

import mujoco
import numpy as np

from rtb.hosts.realtime import RELAY_SOCKET, Limits, Mailbox, Realtime, Unit, login_env
from rtb.kits import motor_bus

from . import bus, camera
from .body import ACCELEROMETERS, FINGER_OPEN_M, FINGERS, JOINTS, START

FOLDER = "/opt/rtb/fr3"
CAMERA_LATENCY_S = 0.05  # from the exposure to a program (estimated)
UNITS = (
    Unit("fr3_control", ("fr3_control", bus.PATH, "/opt/franka/fr3v2_1.urdf"), "franka"),
    *(Unit(name, ("python3", f"{FOLDER}/camera.py", name), "franka", env={"FASTRTPS_DEFAULT_PROFILES_FILE": f"{FOLDER}/fastdds.xml"})
      for name in camera.NAMES),
)
REALTIME = Realtime(
    "franka_fr3", cpus=2, memory="1g", units=UNITS, setup=". /opt/ros/jazzy/setup.sh",
    nodes=(Mailbox(bus.PATH, bus.GROUP, bus.FRAME, 20_000, bus.SPI_HZ),),
    env=login_env("franka"),
    reference_units=(Unit("drive", ("python3", f"{FOLDER}/drive.py", RELAY_SOCKET), "franka",
                          env={"PYTHONPATH": "/opt/libfranka", "LD_LIBRARY_PATH": "/opt/libfranka/lib"}, ends=True),),
    limits=Limits(loop=bus.PATH, loop_hz=1800, loop_unit="fr3_control"), time_band_rel=0.1,
    docker_args=("--ulimit", "rtprio=10"))

# the sensors' errors, one standard deviation of a sample's noise and of what stays through a run (all estimated)
ANGLE_NOISE, SPEED_NOISE, TORQUE_NOISE, TORQUE_OFF = 2e-6, 5e-4, 0.02, 0.05  # rad, rad/s, N m, N m
ACC_NOISE = 0.05  # m/s^2


class Body(motor_bus.Body):
    down = staticmethod(bus.down)

    def __init__(self, model, data, prefix: str, rng: np.random.Generator):
        super().__init__(model, data, rng, [prefix + name for name in (*JOINTS, FINGERS[0])])
        self.fingers = np.array([int(model.joint(prefix + f).qposadr[0]) for f in FINGERS])
        at = [int(model.sensor(prefix + name).adr[0]) for name in ACCELEROMETERS]
        self.acc = np.array([[a, a + 1, a + 2] for a in at]).ravel()
        self.off = rng.normal(0, TORQUE_OFF, len(JOINTS))
        data.qpos[self.q[:7]], data.qpos[self.fingers] = START, FINGER_OPEN_M
        mujoco.mj_forward(model, data)
        still, zero = np.ones(8), np.zeros(8)  # held by its brakes until its controller holds it
        self.ask(np.column_stack([data.qpos[self.q], zero, data.qfrc_bias[self.v], 5000 * still, 300 * still, 100 * still]))

    def _link_torque(self) -> np.ndarray:
        """What the joints' torque sensors feel: the motors' torque less what their rotors and friction took."""
        m, d, v = self.model, self.data, self.v[:7]
        torque = d.actuator_force[self.motors[:7]] - m.dof_armature[v] * d.qacc[v] - m.dof_damping[v] * d.qvel[v]
        rubs = np.flatnonzero(d.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
        friction = np.zeros(m.nv)
        friction[d.efc_id[rubs]] = d.efc_force[rubs]
        return torque + friction[v]

    def publish(self, path: str, t_ns: int) -> bytes:
        d, draw = self.data, self.rng.standard_normal(7 + 7 + 7 + 36)
        q, dq = d.qpos[self.q], d.qvel[self.v]
        q[:7] += ANGLE_NOISE * draw[:7]
        dq[:7] += SPEED_NOISE * draw[7:14]
        torque = np.append(self._link_torque() + self.off + TORQUE_NOISE * draw[14:21], d.actuator_force[self.motors[7]])
        self.told = q, dq, torque
        return bus.up(t_ns // 1_000_000, q, dq, torque, d.sensordata[self.acc] + ACC_NOISE * draw[21:])

    def ask(self, asked: np.ndarray) -> None:
        super().ask(asked)
        self.model.actuator_forcerange[self.motors] = np.outer(asked[:, 5], (-1, 1))
