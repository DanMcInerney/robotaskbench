"""The STS3215-C001's power stage, 345:1 at a nominal 7.4 V, for the SO-101 and LeKiwi.

BAM's M1 (Rhoban/bam a3d02daa3d97c0af5736bc9f47b3209537db7141, Apache-2.0) fits an effective DC motor, the reflected
inertia and the gearbox's losses to a pendulum's motion, and the C001's datasheet bounds the locked torque. Estimates:
the current (no calibrated ammeter), the thermal rise and the foldback, and accelerations, which extrapolate BAM's 12 V
measurements of firmware 3.10. I and D are not identified. See docs/physical-validation.md.
"""

from __future__ import annotations

import math

import mujoco

from .sts3215 import Limits

# bam/params/feetech_sts3215_7_4V/m1.json and bam/feetech/actuator.py
KT = 1.1776311631627974  # N m/A, or V/(rad/s)
R_OHM = 2.478681934101461
ARMATURE = 0.02608291141307205  # kg m²
FRICTION = 0.05152047758105413  # N m
VISCOUS = 0.05989161871380604  # N m/(rad/s)
ERROR_GAIN = 0.166 * 1.0049367060648848  # oscilloscope reading times fitted gain ratio
MAX_PWM = 0.97
MAX_SPEED = 5.2883481319359  # rad/s, of the internal target
SUPPLY_V = 7.4
STALL_NM = 19.5 * 0.0980665  # C001 A/1 p. 3: kgf cm at 7.4 V
STALL_A = 2.5  # same locked-rotor test


def joint_setup(joint) -> None:
    """A servo's hinge with M1's gearbox. The back-EMF's damping is `Law`'s, and goes with the torque."""
    joint.frictionloss, joint.armature = FRICTION, ARMATURE
    joint.damping = [VISCOUS, 0.0, 0.0]


def actuator_setup(actuator) -> None:
    """A servo's actuator as the law drives it: its control is the joint's torque in N m, which the law bounds."""
    actuator.set_to_motor()
    actuator.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    actuator.ctrllimited = actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE


# estimated: about 60 °C over ambient at a 10 W stall
TEMP_AMBIENT_C = 30.0
THERMAL_R_C_PER_W = 5.5
THERMAL_TAU_S = 45.0
STALL_SPEED_RAD_S = 0.35


def powered(on: bool, limits: Limits, volts: float) -> bool:
    return on and limits.torque > 0 and volts > 0


class Law:
    """One servo's law. With no acceleration given, its target moves at the fitted slew rate."""

    def __init__(self, angle: float):
        self.target = angle
        self.target_speed = 0.0
        self.duty = 0.0
        self.current_a = 0.0
        self.volts = SUPPLY_V
        self.temp_c = TEMP_AMBIENT_C
        self._overload_s = 0.0
        self.overloaded = False

    @property
    def load_frac(self) -> float:
        return self.duty / MAX_PWM

    def readout(self) -> dict:
        """For the referee's physics trace, independent of packet delivery."""
        return {"target_rad": round(self.target, 5), "volts": round(self.volts, 3),
                "current_a": round(self.current_a, 4), "duty": round(self.duty, 4),
                "overload": self.overloaded}

    def torque(self, goal: float, angle: float, speed: float, p_gain: int, on: bool, dt: float, *,
               acceleration: float = 0.0, max_speed: float = MAX_SPEED, limits: Limits = Limits(),
               volts: float = SUPPLY_V) -> float:
        """The joint's torque (N m) for the coming step of `dt` s: angles in rad, speeds in rad/s."""
        cruise = min(max_speed or MAX_SPEED, MAX_SPEED)
        if not powered(on, limits, volts):
            # the reference follows the shaft, so the torque comes on from there, however old the goal
            self.target, self.target_speed = angle, 0.0
        elif acceleration:
            # the largest end speed that leaves room to brake: (v0 + v1) dt / 2 this tick, then v1² / (2 a) to stop
            error = goal - self.target
            v = self.target_speed
            dv = acceleration * dt
            left = error - v * dt / 2
            braking = math.sqrt(2 * acceleration * abs(left) + (dv / 2)**2) - dv / 2
            desired = math.copysign(min(cruise, braking), left)
            self.target_speed = min(v + dv, max(v - dv, desired))
            self.target += (v + self.target_speed) * dt / 2
        else:
            self.target_speed = 0.0
            step = cruise * dt
            self.target = min(max(goal, self.target - step), self.target + step)
        return self.drive((self.target - angle) * p_gain * ERROR_GAIN, speed, on, dt, limits, volts)

    def drive(self, asked: float, speed: float, on: bool, dt: float, limits: Limits, volts: float) -> float:
        """The motor's torque in N m, before the gearbox's losses, for the duty `asked` for. The back-EMF is of the
        shaft's speed, in rad/s."""
        self.volts = float(volts)
        if not powered(on, limits, volts):
            self.duty = 0.0
            self.current_a = 0.0
            self._overload_s = 0.0
            self.overloaded = False
            self.temp_c += (TEMP_AMBIENT_C - self.temp_c) * min(1.0, dt / THERMAL_TAU_S)
            return 0.0

        pwm_cap = MAX_PWM * (min(limits.torque, limits.protective) if self.overloaded else limits.torque)
        duty = min(max(asked, -pwm_cap), pwm_cap)

        if limits.overload:  # by the load asked for, before the foldback
            load = min(1.0, abs(asked) / MAX_PWM)
            if load >= limits.overload and abs(speed) <= STALL_SPEED_RAD_S:
                self._overload_s += dt
                if self._overload_s >= limits.protection_s:
                    self.overloaded = True
            else:
                self._overload_s = max(0.0, self._overload_s - 2.0 * dt)
                if load < 0.5 * limits.overload:
                    self.overloaded = False

        # Extrapolated to zero speed, M1 exceeds both of the C001's stall ratings. Bound the powered part of the current
        # and of the torque apart, and leave the braking current of a backdriven shaft whole.
        emf = KT * speed
        backdrive = -emf / R_OHM
        fraction = volts / SUPPLY_V
        source = STALL_A * fraction
        forward, reverse = max(0.0, backdrive), min(0.0, backdrive)
        i_arm = min(source + forward, max(-source + reverse, duty * volts / R_OHM + backdrive))
        if limits.current_a:
            i_arm = min(limits.current_a, max(-limits.current_a, i_arm))
        duty = min(pwm_cap, max(-pwm_cap, (i_arm * R_OHM + emf) / volts))
        peak = STALL_NM * fraction
        tau = min(peak + KT * forward, max(-peak + KT * reverse, KT * i_arm))

        heat_c = TEMP_AMBIENT_C + (i_arm * i_arm * R_OHM) * THERMAL_R_C_PER_W
        self.temp_c = min(85.0, max(20.0, self.temp_c + (heat_c - self.temp_c) * min(1.0, dt / THERMAL_TAU_S)))
        self.duty = duty
        self.current_a = i_arm
        return tau
