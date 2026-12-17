"""The XL430-W250-T's velocity mode as physics: what its register file asks
(rtb/kits/xseries.py's `XL430W250`, which the OpenCR's firmware writes over the bus) becomes a torque on its wheel's
joint, and the joint's motion becomes its Present values. rtb/robots/turtlebot3/kit.py steps one `XL430` a wheel, once a
physics step, between the firmware's tick and the physics. The figures are the e-Manual's, as the OpenCR note read
them, or RTB's, marked "assumed".

**The servo's control diagram** (stated: the e-Manual's velocity-mode diagram), one pass a step:
1. **The profile.** Goal Velocity (104, in the physics' direction: the register's sign flipped by Drive Mode's reverse
   bit, `XL430W250.goal_velocity`) becomes the velocity trajectory, which moves toward it by Profile Acceleration (108)
   in 214.577 rev/min² units (stated), or jumps to it when that is 0 (stated: 0 is infinite acceleration).
2. **The PI loop**, KVP = P / 128 and KVI = I / 65,536 (stated: Velocity P Gain 78 and I Gain 76), on the error
   between the trajectory and the present velocity, both in 0.229 rpm units, gives PWM in 0.113 % units (the diagram's
   units, assumed: the e-Manual gives the gains' scale but not the units they act on, nor the loop rate). The loop runs
   once a physics step, `loop_s` (the rate is not published): the Burger's 2 ms, 500 Hz. The integral gains KVI's
   output each millisecond of it, as a 1 kHz loop's would (assumed: RTB took the loop as 1 kHz before the Burger's step
   became 2 ms, and keeps the integral's action per second). The integral is
   held within the PWM cap (assumed: the diagram shows no anti-windup), and cleared while the torque is off.
3. **The PWM cap**: PWM Limit (36) and Goal PWM (100), the smaller (stated: both cap velocity mode's output). PWM
   Limit's factory 885 is full duty (885 × 0.113 % = 100 %, stated unit).
4. **The motor**, a DC motor's line through the two stated points at the input voltage V: τ = τ_stall(V) · (d − ω/ω₀(V)),
   d the duty (PWM / 885), ω the output shaft's speed. τ_stall is 1.0, 1.4 and 1.5 N·m at 9.0, 11.1 and 12.0 V, and the
   no-load speed ω₀ 47, 57 and 61 rpm (stated); between those voltages both are linear in V, and outside them they
   follow the nearer segment (assumed). With the torque off, or the bus unpowered, the motor gives no torque (the
   H-bridge open; assumed). At d = 0 with the torque on it brakes, as the line says.
5. **Present Load** (126) is the torque's share of τ_stall(V) in 0.1 % (stated unit; the e-Manual calls it an
   inferred output, not a measured torque), held to ±1,000. **Present Velocity** (128) is the shaft's speed in 0.229
   rpm units, rounded; **Present Position** (132) its angle in pulses (4,096 a turn), counted over turns in velocity
   mode, from the angle within one turn at each of the servo's turn resets while it has power (`turn_resets`: power-up,
   REBOOT; stated: multi-turn in velocity mode, re-read within one turn at each; the absolute encoder's reading
   assumed as the joint's angle modulo a turn). The PI loop reads the shaft's true speed, not its
   rounded register (assumed: the servo's own velocity estimate is not published). **Present Input Voltage** (144) is V;
   **Present Temperature** (146) 25 °C (assumed: no heating is modelled).

**The joint's friction**.
The motor's line is measured at the output shaft, so it holds the gearbox's own loss: with the torque on the joint
gets only the output bearing's friction, `bearing_nm`. With the torque off, or the bus unpowered, the line gives
nothing and the joint gets the gearbox back-driven, `backdrive_nm`. The kit sets the joint's frictionloss from it
whenever it changes. So at 12 V a straight run tops out at the line's speed, at the Velocity Limit's 265 units, and a
Burger with its torque off does not roll freely when pushed. Nothing published measures either figure, nor the
Burger's top speed on a floor.

**The mount.** A wheel's joint turns `mount` times the servo's own positive direction (CCW seen from its horn): +1
for the left wheel's servo, -1 for the right's, whose horn faces the other way (`rtb/robots/turtlebot3/kit.py`), so that
with ID 2's reverse Drive Mode equal goals drive the robot straight.

**Each model's figures** are a `Motor`, in `MOTORS` by its register file (rtb/kits/xseries.py's classes), so that
another XL430-family servo adds its own beside the XL430-W250-T's (PR T4b's repair, L5).

Only velocity mode is modelled: a servo with its torque on in another Operating Mode ends the run by name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .xseries import XL430W250


@dataclass(frozen=True)
class Motor:
    """A Dynamixel model's motor, as velocity mode drives it."""

    stall_nm: tuple[tuple[float, float], ...]  # (V, the stall torque at the output shaft, N·m)
    no_load_rpm: tuple[tuple[float, float], ...]  # (V, the no-load speed at the output shaft, rpm)
    full_duty: int  # PWM units at 100 % duty
    bearing_nm: float  # the joint's friction with the torque on (the line holds the gearbox's)
    backdrive_nm: float  # with the torque off: the gearbox back-driven


XL430_W250_T = Motor(
    stall_nm=((9.0, 1.0), (11.1, 1.4), (12.0, 1.5)),  # stated
    no_load_rpm=((9.0, 47.0), (11.1, 57.0), (12.0, 61.0)),  # stated
    full_duty=885,  # 0.113 % a unit (stated); PWM Limit's factory value
    # assumed: the output bearing under the wheel's half of the robot's weight, ½·μ·F·d with a plain bearing's μ of
    # 0.05, F 4.9 N and d 8 mm (a ball bearing's μ of 0.0015 would give 3e-5 N·m); under the 0.0074 N·m the line leaves
    # at 265 units and 12 V, with the floor's rolling resistance (about 0.003 N·m), so the line sets the top speed
    bearing_nm=0.001,
    backdrive_nm=0.1,  # assumed: robotis_mujoco_menagerie's wheel joints' frictionloss; nothing published measures it
)
MOTORS = {XL430W250: XL430_W250_T}  # by register file
PROFILE_RPM_PER_MIN = 214.577  # Profile Acceleration's unit, rev/min² (stated)
KVP_SCALE, KVI_SCALE = 128.0, 65536.0  # KVP = P / 128, KVI = I / 65,536 (stated)
LOOP_S = 0.001  # the servo's control loop, a pass a physics step, unless `XL430`'s loop_s says otherwise
KVI_S = 0.001  # the loop time KVI's output is per (assumed: the module's text)
VELOCITY_MODE = 1
TEMPERATURE_C = 25  # assumed
LOAD_FULL = 1000  # Present Load's range, ±1,000 in 0.1 % (stated)
RPM_PER_RAD_S = 60.0 / (2.0 * math.pi)
PULSES_PER_RAD = XL430W250.PULSES_PER_REV / (2.0 * math.pi)


def at_voltage(points: tuple[tuple[float, float], ...], volts: float) -> float:
    """A stated figure at `volts`: linear between the stated voltages, the nearer segment's line outside them."""
    (v0, y0), (v1, y1) = points[:2] if volts < points[1][0] else points[1:3]
    return y0 + (y1 - y0) * (volts - v0) / (v1 - v0)


class XL430:
    """One XL430-W250-T on one wheel joint: `torque(servo, omega, volts, powered)` once a step of `loop_s` seconds gives
    the torque on the joint (N·m, the joint's direction) for the joint's speed `omega` (rad/s); `sense(servo, angle,
    omega, volts)` writes the Present values from the joint's angle and speed; `friction(servo, powered)` is the joint's
    friction (N·m). `mount` is +1 or -1 (the module's text); `model` is the servo's register file."""

    def __init__(self, mount: int, model: type = XL430W250, loop_s: float = LOOP_S):
        if mount not in (1, -1):
            raise ValueError(f"a mount sign is +1 or -1, not {mount}")
        self.mount = mount
        self.motor = MOTORS[model]
        self.loop_s = loop_s
        self._ki = loop_s / KVI_S  # KVI's outputs a pass
        self.trajectory = 0.0  # the velocity trajectory, 0.229 rpm units, the servo's direction
        self.integral = 0.0  # KVI's accumulated output, PWM units
        self.pwm = 0.0  # the last output, PWM units (Present PWM is not modelled: the register reads 0)
        self.tau = 0.0  # the motor's last torque, N·m, the servo's direction
        self.resets = None  # the servo's `turn_resets` when the turns were last taken off
        self.turns0 = 0  # pulses: whole turns taken off the joint's angle at the servo's last turn reset

    def torque(self, servo: XL430W250, omega: float, volts: float, powered: bool) -> float:
        """The joint torque for this step (N·m)."""
        speed = self.mount * omega * RPM_PER_RAD_S / XL430W250.RPM_PER_UNIT  # 0.229 rpm units, the servo's direction
        if not powered or not servo.torque:
            self.trajectory, self.integral, self.pwm, self.tau = speed, 0.0, 0.0, 0.0
            return 0.0
        if servo.mode != VELOCITY_MODE:
            raise NotImplementedError(f"XL430 ID {servo.id}: torque on in Operating Mode {servo.mode}; only velocity "
                                      "mode (1) is modelled")
        goal = float(servo.goal_velocity)
        accel = servo.profile_acceleration
        if accel == 0:
            self.trajectory = goal
        else:  # units of 214.577 rev/min², as 0.229 rpm units a loop
            step = accel * PROFILE_RPM_PER_MIN / 60.0 * self.loop_s / XL430W250.RPM_PER_UNIT
            self.trajectory += max(-step, min(step, goal - self.trajectory))
        p, i = servo.velocity_gains
        cap = float(min(servo.pwm_limit, abs(servo.goal_pwm)))
        error = self.trajectory - speed
        self.integral = max(-cap, min(cap, self.integral + i / KVI_SCALE * error * self._ki))
        self.pwm = max(-cap, min(cap, p / KVP_SCALE * error + self.integral))
        rpm = speed * XL430W250.RPM_PER_UNIT
        m = self.motor
        self.tau = at_voltage(m.stall_nm, volts) * (self.pwm / m.full_duty - rpm / at_voltage(m.no_load_rpm, volts))
        return self.mount * self.tau

    def friction(self, servo: XL430W250, powered: bool) -> float:
        """The joint's frictionloss (N·m): the bearing's with the torque on and the bus powered, else the gearbox's
        back-driven (the module's text)."""
        return self.motor.bearing_nm if powered and servo.torque else self.motor.backdrive_nm

    def sense(self, servo: XL430W250, angle: float, omega: float, volts: float, powered: bool) -> None:
        """The Present values from the joint's angle (rad) and speed (rad/s) now, in register units."""
        pulses = self.mount * angle * PULSES_PER_RAD
        if powered and servo.turn_resets != self.resets:  # the encoder read afresh, within one turn
            self.turns0 = math.floor(pulses / XL430W250.PULSES_PER_REV) * XL430W250.PULSES_PER_REV
            self.resets = servo.turn_resets
        speed = self.mount * omega * RPM_PER_RAD_S / XL430W250.RPM_PER_UNIT
        load = round(LOAD_FULL * self.tau / at_voltage(self.motor.stall_nm, volts))
        servo.sense(position=round(pulses) - self.turns0, velocity=round(speed),
                    load=max(-LOAD_FULL, min(LOAD_FULL, load)), voltage=round(volts * 10), temperature=TEMPERATURE_C)
