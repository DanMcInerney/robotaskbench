"""The XL430-W250-T's velocity mode as physics: what its registers (xseries.py's `XL430W250`) ask becomes a torque on
its wheel's joint, and the joint's motion its Present values. "Stated" is the e-Manual's.

A pass follows its velocity-mode diagram: the profile, the PI loop, the PWM cap, then a DC motor's line through the
stated stall torque and no-load speed. Assumed: the PI's units (0.229 rpm in, 0.113 % PWM out), an integral as of a 1
kHz loop, held within the cap, the shaft's true speed read, an open circuit with the torque off, and an encoder absolute
within a turn.
"""

from __future__ import annotations

import math

from .xseries import PULSES_PER_REV, VELOCITY_MODE, XL430W250


STALL_NM = ((9.0, 1.0), (11.1, 1.4), (12.0, 1.5))  # (V, N·m), at the output shaft (stated)
NO_LOAD_RPM = ((9.0, 47.0), (11.1, 57.0), (12.0, 61.0))  # (V, rpm) (stated)
FULL_DUTY = 885  # PWM units (stated: 0.113 % each)
# The joint's friction with the torque on, as the line already holds the gearbox's. Assumed: a plain bearing (μ 0.05,
# d 8 mm) under half the robot's weight (4.9 N), ½·μ·F·d. It must stay under the 0.0074 N·m that the line leaves at 265
# units and 12 V, so that the line sets the top speed.
BEARING_NM = 0.001
BACKDRIVE_NM = 0.1  # with it off, the gearbox back-driven (assumed: robotis_mujoco_menagerie's wheel frictionloss)
RPM = 0.229  # a unit of every speed (stated)
PROFILE_RPM_PER_MIN = 214.577  # Profile Acceleration's unit, rev/min² (stated)
KVP_SCALE, KVI_SCALE = 128.0, 65536.0  # stated
KVI_S = 0.001  # the loop time KVI's output is per (assumed)
TEMPERATURE_C = 25  # assumed
LOAD_FULL = 1000  # Present Load's range, ±1,000 in 0.1 % (stated)
RPM_PER_RAD_S = 60.0 / (2.0 * math.pi)
PULSES_PER_RAD = PULSES_PER_REV / (2.0 * math.pi)


def at_voltage(points: tuple[tuple[float, float], ...], volts: float) -> float:
    """A stated figure at `volts`, linear between the stated voltages and beyond them (assumed)."""
    (v0, y0), (v1, y1) = points[:2] if volts < points[1][0] else points[1:3]
    return y0 + (y1 - y0) * (volts - v0) / (v1 - v0)


class XL430:
    """One servo on one wheel joint. `mount` (+1 or -1) is the joint's turn for the servo's CCW, seen from its horn, and
    `loop_s` the time between two calls of `torque`."""

    def __init__(self, mount: int, loop_s: float):
        self.mount, self.loop_s = mount, loop_s
        self.trajectory = 0.0  # 0.229 rpm units, the servo's direction
        self.integral = 0.0  # PWM units
        self.pwm = 0.0
        self.tau = 0.0  # N·m, the servo's direction
        self.resets = None  # the servo's `turn_resets` when turns were last taken off
        self.turns0 = 0  # pulses taken off then

    def torque(self, servo: XL430W250, omega: float, volts: float, powered: bool) -> float:
        """The joint's torque (N·m) for its speed `omega` (rad/s)."""
        speed = self.mount * omega * RPM_PER_RAD_S / RPM
        if not powered or not servo.torque:
            self.trajectory, self.integral, self.pwm, self.tau = speed, 0.0, 0.0, 0.0
            return 0.0
        if (mode := servo.value("OPERATING_MODE")) != VELOCITY_MODE:
            raise NotImplementedError(f"XL430 ID {servo.id}: torque on in Operating Mode {mode}; only velocity mode "
                                      "(1) is modelled")
        goal = float(servo.goal_velocity)
        accel = servo.value("PROFILE_ACCELERATION")
        if accel == 0:
            self.trajectory = goal
        else:
            step = accel * PROFILE_RPM_PER_MIN / 60.0 * self.loop_s / RPM
            self.trajectory += max(-step, min(step, goal - self.trajectory))
        cap = float(min(servo.value("PWM_LIMIT"), abs(servo.value("GOAL_PWM"))))
        kp, ki = servo.value("VELOCITY_P_GAIN") / KVP_SCALE, servo.value("VELOCITY_I_GAIN") / KVI_SCALE
        error = self.trajectory - speed
        self.integral = max(-cap, min(cap, self.integral + ki * error * (self.loop_s / KVI_S)))
        self.pwm = max(-cap, min(cap, kp * error + self.integral))
        rpm = speed * RPM
        self.tau = at_voltage(STALL_NM, volts) * (self.pwm / FULL_DUTY - rpm / at_voltage(NO_LOAD_RPM, volts))
        return self.mount * self.tau

    def friction(self, servo: XL430W250, powered: bool) -> float:
        """The joint's frictionloss (N·m)."""
        return BEARING_NM if powered and servo.torque else BACKDRIVE_NM

    def sense(self, servo: XL430W250, angle: float, omega: float, volts: float, powered: bool) -> None:
        """Write the Present values from the joint's angle (rad) and speed (rad/s)."""
        pulses = self.mount * angle * PULSES_PER_RAD
        if powered and servo.turn_resets != self.resets:  # the encoder starts again within one turn (stated)
            self.turns0 = math.floor(pulses / PULSES_PER_REV) * PULSES_PER_REV
            self.resets = servo.turn_resets
        speed = self.mount * omega * RPM_PER_RAD_S / RPM
        load = round(LOAD_FULL * self.tau / at_voltage(STALL_NM, volts))
        servo.sense(position=round(pulses) - self.turns0, velocity=round(speed),
                    load=max(-LOAD_FULL, min(LOAD_FULL, load)), voltage=round(volts * 10), temperature=TEMPERATURE_C)
