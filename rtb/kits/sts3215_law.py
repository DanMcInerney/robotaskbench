"""STS3215-C001, 345:1, nominal 7.4 V. SO-101 and LeKiwi share this calibrated power stage.

BAM M1 (Rhoban/bam a3d02daa3d97c0af5736bc9f47b3209537db7141, Apache-2.0) fits an effective
DC motor, reflected inertia and gearbox losses to pendulum motion. Use its P gain, rate and friction,
without transferring the rig's zero offset or adding another transport delay. The C001 datasheet
constrains locked torque. Effective current is a model estimate, not a calibrated ammeter.

Acceleration settings extrapolate BAM's 12 V firmware 3.10 measurements. Thermal rise and foldback
are estimates. I and D are not identified. See docs/physical-validation.md for tests and limitations.
"""

from __future__ import annotations

import math

import mujoco

# bam/params/feetech_sts3215_7_4V/m1.json and bam/feetech/actuator.py
KT = 1.1776311631627974  # N m/A, or V/(rad/s)
R_OHM = 2.478681934101461
ARMATURE = 0.02608291141307205  # kg m²
FRICTION = 0.05152047758105413  # N m
VISCOUS = 0.05989161871380604  # N m/(rad/s)
ERROR_GAIN = 0.166 * 1.0049367060648848  # oscilloscope reading times fitted gain ratio
MAX_PWM = 0.97
MAX_SPEED = 5.2883481319359  # rad/s of internal target
SUPPLY_V = 7.4
STALL_NM = 19.5 * 0.0980665  # C001 A/1 p. 3, kgf cm to N m at 7.4 V
STALL_A = 2.5  # same locked-rotor test


def joint_setup(joint) -> None:
    """A servo's hinge (an `MjsJoint`, or a joint default's) as BAM's m1 has its gearbox: friction, viscous damping and
    armature. The back-EMF's damping is the law's own (`Law.torque`), and goes with the torque."""
    joint.frictionloss, joint.armature = FRICTION, ARMATURE
    joint.damping = [VISCOUS, 0.0, 0.0]


def actuator_setup(actuator) -> None:
    """A servo's actuator (an `MjsActuator`) as the law drives it: its control is the joint's torque in N m, unbounded
    (the law bounds it), in place of a position actuator's gain and bias."""
    actuator.set_to_motor()
    actuator.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    actuator.ctrllimited = actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE


# Thermal model constants (1st-order copper winding rise: ~10 W stall -> ~60 °C rise with 45 s time constant)
TEMP_AMBIENT_C = 30.0
THERMAL_R_C_PER_W = 5.5
THERMAL_TAU_S = 45.0
STALL_SPEED_RAD_S = 0.35


class Law:
    """One servo's law (the module's text).

    State: rate-limited `target`, overload stall timer (`_overload_s`, `overloaded`), first-order
    winding temperature (`temp_c`), and last-step telemetry (`duty`, `current_a`, `tau_nm`, `volts`).

    Without acceleration registers the trajectory bench uses the fitted target slew rate only.
    """

    def __init__(self, angle: float):
        self.target = angle
        self.target_speed = 0.0
        self.duty = 0.0
        self.current_a = 0.0
        self.tau_nm = 0.0
        self.volts = SUPPLY_V
        self.temp_c = TEMP_AMBIENT_C
        self._overload_s = 0.0
        self.overloaded = False

    @property
    def load_frac(self) -> float:
        return self.duty / MAX_PWM

    @staticmethod
    def powered(enabled: bool, max_torque_ratio: float, volts: float) -> bool:
        return enabled and max_torque_ratio > 0 and volts > 0

    def readout(self) -> dict:
        """Controller state for the referee's physics trace, independent of packet delivery."""
        return {"target_rad": round(self.target, 5), "volts": round(self.volts, 3),
                "current_a": round(self.current_a, 4), "duty": round(self.duty, 4),
                "overload": self.overloaded}

    def torque(
        self,
        goal: float,
        angle: float,
        speed: float,
        p_gain: int,
        on: bool,
        dt: float,
        *,
        acceleration: float = 0.0,
        max_speed: float = MAX_SPEED,
        max_torque_ratio: float = 1.0,
        current_limit_a: float | None = None,
        overload_threshold: float | None = None,
        protective_torque: float = 0.20,
        protection_time_s: float = 2.0,
        volts: float = SUPPLY_V,
    ) -> float:
        """The joint's torque (N m) for the coming step of `dt` s: `goal` and `angle` in rad, `speed` in rad/s, `p_gain`
        the P_Coefficient register, `on` the torque switch."""
        cruise = min(max_speed or MAX_SPEED, MAX_SPEED)
        on = self.powered(on, max_torque_ratio, volts)
        if not on:
            # With no drive the internal reference follows the shaft. Re-enabling starts a
            # fresh profile from there, even if the host wrote the goal long ago.
            self.target, self.target_speed = angle, 0.0
        elif acceleration:
            # Choose the largest end speed that leaves room to brake. The distance includes
            # this tick's trapezoid (v0 + v1) dt / 2 and the stopping distance v1² / (2 a).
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
        raw_duty = (self.target - angle) * p_gain * ERROR_GAIN
        return self.drive(raw_duty, speed, on, dt, max_torque_ratio=max_torque_ratio, current_limit_a=current_limit_a,
                          overload_threshold=overload_threshold, protective_torque=protective_torque,
                          protection_time_s=protection_time_s, volts=volts)

    def drive(
        self,
        raw_duty: float,
        speed: float,
        on: bool,
        dt: float,
        *,
        max_torque_ratio: float,
        current_limit_a: float | None,
        overload_threshold: float | None,
        protective_torque: float,
        protection_time_s: float,
        volts: float,
    ) -> float:
        """Shared power stage for position and velocity control. Return motor torque in N m before gearbox losses.
        Back-EMF uses the measured shaft speed in rad/s. The speed target never enters this calculation."""
        self.volts = float(volts)
        if not self.powered(on, max_torque_ratio, volts):
            self.duty = 0.0
            self.current_a = 0.0
            self.tau_nm = 0.0
            self._overload_s = 0.0
            self.overloaded = False
            self.temp_c += (TEMP_AMBIENT_C - self.temp_c) * min(1.0, dt / THERMAL_TAU_S)
            return 0.0

        # Effective PWM ceiling from Max_Torque_Limit / Torque_Limit, folded back on overload trip
        pwm_cap = MAX_PWM * min(1.0, max(0.0, float(max_torque_ratio)))
        if self.overloaded:
            pwm_cap = min(pwm_cap, MAX_PWM * min(1.0, max(0.0, float(protective_torque))))

        duty = min(max(raw_duty, -pwm_cap), pwm_cap)

        # Update overload stall timer based on requested load (before foldback) vs threshold
        if overload_threshold is not None and overload_threshold > 0.0:
            req_load = min(1.0, abs(min(max(raw_duty, -MAX_PWM), MAX_PWM)) / MAX_PWM)
            if req_load >= overload_threshold and abs(speed) <= STALL_SPEED_RAD_S:
                self._overload_s += dt
                if self._overload_s >= protection_time_s:
                    self.overloaded = True
            else:
                self._overload_s = max(0.0, self._overload_s - 2.0 * dt)
                if self.overloaded and req_load < 0.5 * overload_threshold:
                    self.overloaded = False

        # M1 is an effective fit to a moving pendulum. Its unconstrained extrapolation at
        # zero speed exceeds both C001 stall ratings. Limit the powered component of current
        # and shaft torque separately, leaving the braking current from backdriving intact.
        emf = KT * speed
        backdrive = -emf / R_OHM
        fraction = volts / SUPPLY_V
        source = STALL_A * fraction
        forward, reverse = max(0.0, backdrive), min(0.0, backdrive)
        i_arm = min(source + forward, max(-source + reverse, duty * volts / R_OHM + backdrive))
        if current_limit_a is not None:
            i_arm = min(current_limit_a, max(-current_limit_a, i_arm))
        duty = min(pwm_cap, max(-pwm_cap, (i_arm * R_OHM + emf) / volts)) if volts else 0.0
        peak = STALL_NM * fraction
        tau = min(peak + KT * forward, max(-peak + KT * reverse, KT * i_arm))

        # 1st-order copper I^2 R winding heating
        heat_c = TEMP_AMBIENT_C + (i_arm * i_arm * R_OHM) * THERMAL_R_C_PER_W
        self.temp_c = min(85.0, max(20.0, self.temp_c + (heat_c - self.temp_c) * min(1.0, dt / THERMAL_TAU_S)))
        self.duty = duty
        self.current_a = i_arm
        self.tau_nm = tau
        return tau
