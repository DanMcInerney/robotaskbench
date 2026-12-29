"""The Stretch 3 behind its serial ports, in the physics: what its boards and servos do to its body each step, and what
they sense. The base's IMU is a BNO085 at the 20 reports a second its firmware asks for, with bno08x.py's errors, which
stand in for the wrist's ADXL343's too. The battery doesn't run down in a trial."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from rtb.kits import bno08x, rplidar_a1, xservo
from rtb.kits.lds03 import Raycaster
from rtb.kits.surfaces import Floors
from rtb.kits.xseries import CURRENT_MODE
from rtb.mujoco.robots.senses import Fusion

from . import body, devices, ports
from .stepper import STEP_S, Boards

NOMINAL_V, IDLE_A = 12.6, 2.5  # two lead-acid batteries at rest, and the computer's and electronics' current (assumed)
WINDING_OHM = 1.0  # a stepper's (assumed)
AMBIENT_C = 32.0  # inside the base (assumed)
IMU_STEPS = round(0.05 / STEP_S)


class Imu:

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.fusion = Fusion(rng, bno08x.DRIFT, bno08x.TILT)
        self.gyro_offset = bno08x.GYRO_OFFSET * rng.standard_normal(3)
        self.accel_offset = bno08x.ACCEL_OFFSET * rng.standard_normal(3)
        self.bumps = [0.0] * 8  # its last eight readings' largest, squared

    def report(self, t_ns: int, mat: np.ndarray, gyro: np.ndarray, accel: np.ndarray) -> tuple[float, ...]:
        """A status's 16 figures: acceleration, rates, field (0), roll, pitch and heading in degrees, the quaternion."""
        a = accel + self.accel_offset + bno08x.ACCEL_NOISE * self.rng.standard_normal(3)
        g = gyro + self.gyro_offset + bno08x.GYRO_NOISE * self.rng.standard_normal(3)
        w, x, y, z = self.fusion(mat, t_ns / 1e9)
        roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))))
        heading = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        roll += 180.0 if roll < 0 else -180.0  # the chip hangs upside down, and its firmware turns this one figure back
        return (*a, *g, 0.0, 0.0, 0.0, roll, pitch, heading, w, x, y, z)


class Plant:

    def __init__(self, model, data, prefix: str, tables, rng: np.random.Generator, floors: Floors):
        self.model, self.data = model, data
        self.volts = NOMINAL_V
        name = lambda n: prefix + n  # noqa: E731
        reach = [model.joint(name(j)) for j in body.ARM_JOINTS]
        self.reach_q = [int(j.qposadr[0]) for j in reach]
        self.turns = {m: (int(model.joint(name(j)).qposadr[0]), int(model.joint(name(j)).dofadr[0])) for m, j in body.JOINTS.items()}
        self.motors = {m: model.actuator(name(m)).id for m in ports.MOTORS}
        self.reach_v = [int(j.dofadr[0]) for j in reach]
        self._stow(name)
        mujoco.mj_forward(model, data)
        self.boards = Boards(tables, {m: self._joint(m) for m in ports.MOTORS})
        self.servos = {}
        for n, s in body.SERVOS.items():
            joint = model.joint(name(s.joint))
            q, v = int(joint.qposadr[0]), int(joint.dofadr[0])
            registers = s.model(s.id, tables.registers(devices.servo_file(n)), BAUD_RATE=2, RETURN_DELAY_TIME=0,
                                OPERATING_MODE=4 if s.range[1] > 4095 else 3)
            law = xservo.XServo(s.model, STEP_S, s.ratio, s.zero, body.PITCH_LOOP_A if n == "wrist_pitch" else xservo.AMPS)
            law.step(registers, float(data.qpos[q]), 0.0, self.volts)
            if s.range[1] > 4095:  # it has kept its turns since it was homed, and the flag that says so
                registers.set("TURNS", 0)
                registers.write(CALIBRATED_FLAG, b"\x01")
            if n == "wrist_pitch":  # it floats, as stretch_body leaves it when it stops
                registers.write(registers.ITEMS["OPERATING_MODE"].addr, bytes([CURRENT_MODE]))
                registers.write(registers.ITEMS["TORQUE_ENABLE"].addr, b"\x01")
                registers.set("GOAL_CURRENT", round(FLOAT_A / xservo.AMPS))
            self.servos[n] = (registers, law, model.actuator(name(n)).id, q, v)
        self.imu, self.imu_site = Imu(rng.spawn(1)[0]), model.site(name("base_imu")).id
        self.gyro, self.accel, self.wrist = (int(model.sensor(name(s)).adr[0]) for s in ("base_gyro", "base_accel", "wrist_accel"))
        self.wrist_rng = rng.spawn(1)[0]
        self.wrist_offset = bno08x.ACCEL_OFFSET * self.wrist_rng.standard_normal(3)
        self.body_sample, self.wrist_sample = tables.sample(ports.BODY), tables.sample(ports.WRIST)
        self.lidar_orders, capsules = tables.stream(devices.LIDAR_ORDERS), tables.stream(devices.CAPSULES)
        self.lidar = rplidar_a1.RPLidarA1(Raycaster(model, data, name("laser"), floors, model.body(name("laser")).id),
                                          lambda at, data: capsules.put(rplidar_a1.STAMP.pack(at) + data), rng.spawn(1)[0])
        self.steps = 0
        self.driven = False  # whether an order has moved it yet: a push before that is no motion of its own
        self.told: tuple[float, ...] = (0.0,) * 16
        self.amps = IDLE_A

    def _stow(self, name) -> None:
        d, m, stowed = self.data, self.model, body.STOWED
        d.qpos[self.reach_q] = stowed["arm"] / len(self.reach_q)
        d.qpos[self.turns["lift"][0]] = stowed["lift"]
        for n, s in body.SERVOS.items():
            d.qpos[int(m.joint(name(s.joint)).qposadr[0])] = stowed[n]
        slide = body.finger(stowed["stretch_gripper"]) / body.SLIDE
        d.qpos[int(m.joint(name("joint_gripper_slide")).qposadr[0])] = slide
        for side in ("left", "right"):
            d.qpos[int(m.joint(name(f"joint_gripper_finger_{side}_open")).qposadr[0])] = slide * body.SLIDE

    def _joint(self, motor: str) -> float:
        if motor == "arm":
            return float(self.data.qpos[self.reach_q].sum())
        return float(self.data.qpos[self.turns[motor][0]])

    def step(self, t_ns: int) -> None:
        d = self.data
        forces = self.boards.step(t_ns, {m: self._joint(m) for m in ports.MOTORS}, self.volts)
        for m, force in forces.items():
            d.ctrl[self.motors[m]] = force
        amps = 0.0
        for registers, law, actuator, q, v in self.servos.values():
            xservo.apply(self.model, d, actuator, v, law.step(registers, float(d.qpos[q]), float(d.qvel[v]), self.volts))
            amps += abs(law.duty * law.current)
        heat = sum((b.effort_asked / 57.95) ** 2 for b in self.boards.boards.values()) * WINDING_OHM
        work = sum(max(0.0, forces[m] * float(d.qvel[self.turns[m][1]] if m != "arm" else d.qvel[self.reach_v].sum())) for m in forces)
        self.amps += 0.02 * (IDLE_A + amps + (heat + work) / self.volts - self.amps)
        if self.steps % IMU_STEPS == 0:
            self._sense(t_ns)
        while (order := self.lidar_orders.take()) is not None:
            self.lidar.command(rplidar_a1.STAMP.unpack_from(order)[0], order[rplidar_a1.STAMP.size:])
        self.lidar.measure(t_ns)
        self.driven = (self.driven or any(b.driven for b in self.boards.boards.values())
                       or any(abs(s[0].value("VELOCITY_TRAJECTORY")) > DRIVEN for s in self.servos.values()))
        self.steps += 1

    def _sense(self, t_ns: int) -> None:
        d, s = self.data, self.data.sensordata
        still = self.steps == 0
        mat = d.site_xmat[self.imu_site]
        accel = mat.reshape(3, 3).T @ -self.model.opt.gravity if still else s[self.accel:self.accel + 3]
        self.told = self.imu.report(t_ns, mat, s[self.gyro:self.gyro + 3], accel)
        self.body_sample.write(*self.told, self.volts, self.amps, AMBIENT_C)
        noise = bno08x.ACCEL_NOISE * self.wrist_rng.standard_normal(3)
        self.wrist_sample.write(*(s[self.wrist:self.wrist + 3] + self.wrist_offset + noise))


DRIVEN = 5  # a servo on its way to a goal, in its speed's units (0.12 rad/s): a count's correction is slower
FLOAT_A = -0.13  # stretch_body's current_float_A
CALIBRATED_FLAG = 661  # the last indirect byte, where stretch_body keeps that a servo has been homed
