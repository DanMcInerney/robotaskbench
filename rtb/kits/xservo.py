"""The X series' motors, gears and control loops, for xseries.py's full models (`Firmware`): what their registers ask of
a joint, once a physics step. "Stated" is ROBOTIS's e-Manual.

At the horn i = (V·duty - K·ω) / R gives K·i, and the gears take `loss` of it. Each model's five figures are fitted to
its performance graph (stated), read off the picture at 20 torques to about 1 % of an axis. The rated stall torques are
momentary, and higher. Assumed: the same loss resists being back-driven, and the circuit is open with the torque off.
Not modelled: heating, the gears' play, and the rotor's inertia, which isn't published.

The loops take the encoder's whole counts and the shaft's true speed. The diagrams and the gains' scales are stated.
That gains act on counts, speed units and milliseconds is assumed: the XL430's factory P and D then damp each other.
"""

from __future__ import annotations

import math
import struct
from collections import namedtuple
from dataclasses import dataclass

from .xseries import (CURRENT_MODE, CURRENT_POSITION_MODE, OVERLOAD_ERROR, PULSES_PER_REV, PWM_MODE, REVERSE, TIME_PROFILE,
                      VELOCITY_MODE, WATCHDOG_ERROR, XC430W240, XL430W250Full, XM430W350, XM540W270, Firmware, homing)

FULL_DUTY = 885  # PWM units (stated: 0.113 % each)
AMPS = 2.69e-3  # a unit of the XMs' currents (stated)
RPM = 0.229  # a unit of every speed (stated)
RATE = 214.577 / 60.0 / RPM  # a unit of Profile Acceleration (stated: 214.577 rev/min²), in speed units a second
COUNTS_PER_RAD = PULSES_PER_REV / (2.0 * math.pi)
UNITS_PER_RAD_S = 60.0 / (2.0 * math.pi) / RPM
COUNTS_PER_UNIT_S = RPM / 60.0 * PULSES_PER_REV  # a speed unit, in counts a second
WATCHDOG_S = 0.020  # a unit of Bus Watchdog (stated)
OVERLOAD, OVERLOAD_S = 0.9, 1.0  # assumed: the share of the most current the supply can drive, and how long
IN_POSITION, FOLLOWING = 10, 50  # assumed: counts from the goal, and behind the profile, for Moving Status
TEMPERATURE_C = 25  # assumed
STEP, RECTANGLE, TRIANGLE, TRAPEZOID = 0, 1, 2, 3  # Moving Status's profile types (stated)


@dataclass(frozen=True)
class Motor:
    """A model's motor and gears at the horn."""

    ohm: float
    nm_per_a: float  # K: also V·s/rad
    loss_nm: tuple[float, float, float]  # by the motor's torque: at none, and its first and second powers

    def loss(self, motor_nm: float) -> float:
        t = abs(motor_nm)
        a, b, c = self.loss_nm
        return a + t * (b + t * c)


MOTORS = {  # stall and no load as fitted, and as rated
    XM540W270: Motor(2.71, 3.73, (0.396, 0.222, 0.0125)),  # 12 V: 9.1 N·m, 4.4 A, 29.8 rpm; 10.6, 4.4, 30
    XM430W350: Motor(5.59, 2.28, (0.261, 0.206, 0.0)),  # 12 V: 3.6 N·m, 2.1 A, 46.9 rpm; 4.1, 2.3, 46
    XC430W240: Motor(8.44, 1.52, (0.091, 0.238, 0.072)),  # 12 V: 1.2 N·m, 1.4 A, 71 rpm; 1.9, 1.4, 70
    XL430W250Full: Motor(9.62, 1.69, (0.165, 0.400, 0.034)),  # 11.1 V: 0.9 N·m, 1.2 A, 53.7 rpm; 1.4, 1.3, 57
}


@dataclass(frozen=True)
class Drive:
    """What a servo puts on its joint: its torque now (N·m), its fall with speed (N·m·s/rad), and friction (N·m)."""

    torque: float
    damping: float
    friction: float


def apply(model, data, actuator: int, dof: int, *drives: Drive) -> None:
    """One joint's drives on its motor (gear 1). Implicit damping keeps a stiff servo on a light link stable."""
    damping = sum(d.damping for d in drives)
    model.dof_damping[dof] = damping
    model.dof_frictionloss[dof] = sum(d.friction for d in drives)
    data.ctrl[actuator] = sum(d.torque for d in drives) + damping * data.qvel[dof]


def _reader(*names: str):
    """The registers `names`, in one unpacking. The XL430's and XC430's Goal Current is reserved, and reads 0."""
    items = sorted((XM540W270.ITEMS[n] for n in names), key=lambda i: i.addr)
    fmt, at = "<", 0
    for i in items:
        fmt += f"{i.addr - at}x" + ("bhxi" if i.signed else "BHxI")[i.size - 1]
        at = i.addr + i.size
    return namedtuple("Asked", [i.name.lower() for i in items]), struct.Struct(fmt)


_Asked, _ASKED = _reader(
    "DRIVE_MODE", "OPERATING_MODE", "HOMING_OFFSET", "MOVING_THRESHOLD", "TORQUE_ENABLE", "VELOCITY_I_GAIN", "VELOCITY_P_GAIN",
    "POSITION_D_GAIN", "POSITION_I_GAIN", "POSITION_P_GAIN", "FEEDFORWARD_2ND_GAIN", "FEEDFORWARD_1ST_GAIN", "BUS_WATCHDOG",
    "GOAL_PWM", "GOAL_CURRENT", "GOAL_VELOCITY", "PROFILE_ACCELERATION", "PROFILE_VELOCITY", "GOAL_POSITION", "TURNS",
    "TORQUE_ONS", "PACKETS")
_PRESENT = struct.Struct("<HBBhhiiii")  # Realtime Tick to Position Trajectory
_PRESENT_AT = XM540W270.ITEMS["REALTIME_TICK"].addr


class Profile:
    """One way to a goal (counts) from `p` at `v` (counts/s): up to a cruise, along it and down to rest (stated).
    `velocity` and `acceleration` are rates, or milliseconds if `by_time`."""

    def __init__(self, goal: int, p: float, v: float, velocity: int, acceleration: int, by_time: bool):
        self.goal, self.p, self.v = goal, p, v
        d = goal - p
        self.cruise = self.t1 = self.t2 = self.t3 = 0.0  # the cruise's speed, start and end, and the profile's end
        self.kind = STEP if velocity == 0 else RECTANGLE if acceleration == 0 else TRAPEZOID
        if self.kind == STEP or d == 0 and v == 0:
            return
        if by_time:
            self.t3 = velocity / 1000.0
            self.t1 = min(acceleration / 1000.0, self.t3 / 2.0)
            self.t2 = self.t3 - self.t1
            self.cruise = (d - v * self.t1 / 2.0) / self.t2
            return
        top = velocity * COUNTS_PER_UNIT_S
        if self.kind == RECTANGLE:
            self.cruise = math.copysign(top, d)
            self.t2 = self.t3 = abs(d) / top
            return
        a = acceleration * RATE * COUNTS_PER_UNIT_S
        way = math.copysign(1.0, d - v * abs(v) / (2.0 * a))  # past where it would stop, or short of it
        self.cruise = way * top
        along = d - (self.cruise ** 2 - v * v) / (2.0 * a) * math.copysign(1.0, self.cruise - v) - self.cruise * top / (2.0 * a)
        if along * way < 0.0:
            self.kind = TRIANGLE
            self.cruise = way * math.sqrt(max(0.0, way * a * d + v * v / 2.0))
            along = 0.0
        self.t1 = abs(self.cruise - v) / a
        self.t2 = self.t1 + (along / self.cruise if along else 0.0)
        self.t3 = self.t2 + abs(self.cruise) / a

    def at(self, t: float) -> tuple[float, float, float, bool]:
        """`t` seconds in: position, speed, acceleration, and whether it is still on its way."""
        if t >= self.t3:
            return float(self.goal), 0.0, 0.0, False
        if t < self.t1:
            a = (self.cruise - self.v) / self.t1
            return self.p + t * (self.v + a * t / 2.0), self.v + a * t, a, True
        left = self.t3 - t
        down = self.t3 - self.t2
        if t < self.t2:
            return self.goal - self.cruise * (self.t2 - t + down / 2.0), self.cruise, 0.0, True
        a = self.cruise / down
        return self.goal - a * left * left / 2.0, a * left, -a, True


class XServo:
    """One servo on one joint. `ratio` is the servo's turns for one of the joint's, negative where its horn faces the
    other way, `zero` the encoder's count at the joint's zero, `loop_a` the amps that current-based position control
    asks for by a unit of its loop (assumed: the register's)."""

    def __init__(self, model: type[Firmware], dt: float, ratio: float = 1.0, zero: float = 2048.0, loop_a: float = AMPS):
        self.motor = MOTORS[model]
        self.has_current = "PRESENT_CURRENT" in model.ITEMS
        self.dt, self.ratio, self.zero, self.loop_a = dt, ratio, zero, loop_a
        self.clock = 0.0
        self.current = 0.0  # A, in the register's direction
        self.duty = 0.0  # -1 to 1
        self._placed = False  # whether the encoder has been read once
        self._ons = -1  # TORQUE_ONS when the loops last started
        self._profile, self._begun = Profile(0, 0.0, 0.0, 0, 0, False), 0.0
        self._velocity = self._velocity_goal = self._slope = 0.0  # the velocity trajectory, in speed units
        self._integral = 0.0
        self._packets, self._quiet = -1, 0.0
        self._over = 0.0

    def step(self, servo: Firmware, angle: float, omega: float, volts: float, powered: bool = True) -> Drive:
        """The coming step's, from the joint's `angle` (rad) and speed `omega` (rad/s). Writes the Present registers."""
        count = round(self.zero + self.ratio * angle * COUNTS_PER_RAD)
        if not self._placed:
            servo.set("ENCODER", count)
            servo.single_turn()
            self._placed = True
        self.clock += self.dt
        if not powered:
            servo.set("ENCODER", count)
            self.current = self.duty = 0.0
            self._ons = -1
            return Drive(0.0, 0.0, abs(self.ratio) * self.motor.loss(0.0))
        asked = self._ask(servo)
        sign = -1 if asked.drive_mode & REVERSE else 1
        way = sign * self.ratio
        speed = way * omega  # rad/s at the horn, in the register's direction
        present = sign * (count - asked.turns + homing(asked.homing_offset, asked.operating_mode))
        damping = 0.0
        if asked.torque_enable:
            if self._watched_out(asked):
                with servo.group():
                    servo.set("ENCODER", count)
                    servo.stay()
                    servo.set("BUS_WATCHDOG", WATCHDOG_ERROR)
                asked = self._ask(servo)
                self._start(asked, present, 0.0)  # with no profile (stated)
            if asked.torque_ons != self._ons:
                self._start(asked, present, speed)
            damping = self._drive(asked, present, speed, volts)
        else:
            self.current = self.duty = self._over = 0.0
            self._start(asked, present, speed)
            self._ons = -1
        self._sense(servo, asked, count, present, speed, volts)
        return Drive(way * self.motor.nm_per_a * self.current, way * way * damping,
                     abs(self.ratio) * self.motor.loss(self.motor.nm_per_a * self.current))

    @staticmethod
    def _ask(servo: Firmware) -> _Asked:
        return _Asked._make(_ASKED.unpack_from(servo.mem[:]))  # one copy, so never half of a write

    def _start(self, asked: _Asked, present: int, speed: float) -> None:
        """Start the loops from rest where the servo is."""
        self._ons = asked.torque_ons
        self._profile, self._begun = Profile(present, present, 0.0, 0, 0, False), self.clock
        self._velocity = self._velocity_goal = speed * UNITS_PER_RAD_S
        self._integral = 0.0

    def _watched_out(self, asked: _Asked) -> bool:
        if asked.packets != self._packets or not 0 < asked.bus_watchdog < WATCHDOG_ERROR:
            self._packets, self._quiet = asked.packets, 0.0
            return False
        self._quiet += self.dt
        return self._quiet > asked.bus_watchdog * WATCHDOG_S

    def _drive(self, asked: _Asked, present: int, speed: float, volts: float) -> float:
        """Set the winding's current for this step. Returns the damping it brings at the horn."""
        m, mode = self.motor, asked.operating_mode
        cap = abs(asked.goal_pwm)
        slope, unit = 0.0, AMPS  # how the loop's output falls with speed, a rad/s; a current loop's unit
        if mode == PWM_MODE:
            asks = asked.goal_pwm
        elif mode == CURRENT_MODE:
            asks = asked.goal_current
        elif mode == VELOCITY_MODE:
            asks, slope = self._velocity_loop(asked, speed, cap)
        else:
            if mode == CURRENT_POSITION_MODE:
                unit = self.loop_a
                cap = abs(asked.goal_current) * AMPS / unit
            asks, slope = self._position_loop(asked, present, speed, cap)
        short = m.nm_per_a ** 2 / m.ohm  # the damping of a motor held at a voltage
        back = m.nm_per_a * speed
        if mode in (CURRENT_MODE, CURRENT_POSITION_MODE):
            most = abs(asked.goal_pwm) / FULL_DUTY * volts
            self.current = max((-most - back) / m.ohm, min((most - back) / m.ohm, asks * unit))
            damping = m.nm_per_a * slope * unit if self.current == asks * unit else short
        else:
            self.current = (asks / FULL_DUTY * volts - back) / m.ohm
            damping = short + m.nm_per_a / m.ohm * volts * slope / FULL_DUTY
        self.duty = (self.current * m.ohm + back) / volts if volts else 0.0
        self._over = self._over + self.dt if abs(self.current) * m.ohm >= OVERLOAD * volts else 0.0
        return damping

    def _velocity_loop(self, asked: _Asked, speed: float, cap: int) -> tuple[float, float]:
        if asked.goal_velocity != self._velocity_goal:
            self._velocity_goal = asked.goal_velocity
            gap, a = abs(asked.goal_velocity - self._velocity), asked.profile_acceleration
            self._slope = math.inf if a == 0 else gap / (a / 1000.0) if asked.drive_mode & TIME_PROFILE else a * RATE
        most = self._slope * self.dt
        self._velocity += max(-most, min(most, self._velocity_goal - self._velocity))
        p, i = asked.velocity_p_gain / 128.0, asked.velocity_i_gain / 65536.0
        error = self._velocity - speed * UNITS_PER_RAD_S
        self._integral = max(-cap, min(cap, self._integral + i * error * self.dt * 1000.0))
        return _held(p * error + self._integral, cap, p * UNITS_PER_RAD_S)

    def _position_loop(self, asked: _Asked, present: int, speed: float, cap: float) -> tuple[float, float]:
        if asked.goal_position != self._profile.goal:
            p, v, _, _ = self._profile.at(self.clock - self._begun)
            self._profile = Profile(asked.goal_position, p, v, asked.profile_velocity, asked.profile_acceleration,
                                    bool(asked.drive_mode & TIME_PROFILE))
            self._begun = self.clock
        at, v, a, _ = self._profile.at(self.clock - self._begun)
        error = at - present
        self._integral = max(-cap, min(cap, self._integral + asked.position_i_gain / 65536.0 * error * self.dt * 1000.0))
        d = asked.position_d_gain / 16.0 / 1000.0  # on counts a millisecond
        asks = (asked.position_p_gain / 128.0 * error + self._integral + d * (v - speed * COUNTS_PER_RAD)
                + asked.feedforward_1st_gain / 4.0 * v / 1e3 + asked.feedforward_2nd_gain / 4.0 * a / 1e6)
        return _held(asks, cap, d * COUNTS_PER_RAD)

    def _sense(self, servo: Firmware, asked: _Asked, count: int, present: int, speed: float, volts: float) -> None:
        units = round(speed * UNITS_PER_RAD_S)
        at, v, _, going = self._profile.at(self.clock - self._begun)
        mode, status = asked.operating_mode, 0
        if mode == VELOCITY_MODE:
            v, going = self._velocity * COUNTS_PER_UNIT_S, False
        elif asked.torque_enable and mode not in (CURRENT_MODE, PWM_MODE):
            status = (self._profile.kind << 4 | (abs(at - present) > FOLLOWING) << 3 | going << 1
                      | (abs(self._profile.goal - present) <= IN_POSITION))
        if self.has_current:
            at_126, most = self.current / AMPS, 32767
        else:  # Present Load: the share of the most the supply can drive, 0.1 %
            at_126, most = 1000.0 * self.current * self.motor.ohm / volts if volts else 0.0, 1000
        with servo.group():
            servo.set("ENCODER", count)
            servo.mem[_PRESENT_AT:_PRESENT_AT + _PRESENT.size] = _PRESENT.pack(
                int(self.clock * 1000.0) & 0x7FFF, going or abs(units) > asked.moving_threshold, status,
                round(self.duty * FULL_DUTY), round(max(-most, min(most, at_126))), units, present, round(v / COUNTS_PER_UNIT_S), round(at))
            servo.supply(round(volts * 10.0))
            servo.set("PRESENT_TEMPERATURE", TEMPERATURE_C)
            if self._over >= OVERLOAD_S:
                servo.shut_down(OVERLOAD_ERROR)


def _held(asks: float, cap: float, slope: float) -> tuple[float, float]:
    """A loop's output within its limit, at which it no longer answers to the speed."""
    return (asks, slope) if -cap <= asks <= cap else (math.copysign(cap, asks), 0.0)
