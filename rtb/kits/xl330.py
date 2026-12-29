"""The XL330-M288-T's position mode as physics: what its registers (rtb/kits/xseries.py's `XL330M288`) ask becomes a
torque and a friction on its joint, and its Present values.

The law and its numbers are BAM's M6 model (Rhoban/bam at `62bd8ce`, Apache-2.0: `bam/dynamixel/actuator.py`,
`bam/mjlab.py`), on which the walking policy was trained (microduck_rl `bae39f5`). Where it and the servo differ,
training wins: the policy is valid only on the body it trained on. What training randomised is fixed: no supply sag, no
command delay, nominal friction and armature. Not modelled: PWM Slope, which `robotd` sets to 255, and heating.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco

from .xseries import PULSES_PER_REV, XL330M288


@dataclass(frozen=True)
class Bam:
    """BAM's identified M6 parameters for one servo model (N·m, ohm, kg·m², rad/s)."""

    kt: float
    R: float
    armature: float
    friction_base: float
    friction_stribeck: float
    load_friction_motor: float
    load_friction_external: float
    load_friction_motor_stribeck: float
    load_friction_external_stribeck: float
    load_friction_motor_quad: float
    load_friction_external_quad: float
    dtheta_stribeck: float
    alpha: float
    friction_viscous: float


XL330_M6 = Bam(  # bam/params/xl330/m6.json at 62bd8ce
    kt=0.36601349688984386, R=2.8113923539223227, armature=0.0018077432831600838,
    friction_base=0.004771183165566, friction_stribeck=0.004676345799486616,
    load_friction_motor=0.2667860954283698, load_friction_external=8.515871897059342e-06,
    load_friction_motor_stribeck=1.0722918395099123e-05, load_friction_external_stribeck=0.08077928978935671,
    load_friction_motor_quad=0.009972471242139415, load_friction_external_quad=0.004902565732332559,
    dtheta_stribeck=2.890372094130307, alpha=8.683259907618984, friction_viscous=0.005359668274599504)
KP_DIVISOR = 256  # BAM's XL330_KP_DIVISOR ("empirically observed (manual mentions 128)")
FULL_DUTY = 885  # BAM's XL330_PWM_LIMIT: PWM units at 100 % duty
FORCE_LIMIT_V = 8.2  # the top of training's supply, whose stall torque bounds the actuators
STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)  # both mjlab.py's
STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)
PULSES_PER_RAD = PULSES_PER_REV / (2.0 * math.pi)
CENTRE = 2048  # the pulse at the joint's zero, as `robotd` reads positions (duck-control/src/bus.rs)
UNITS_PER_RAD_S = 60.0 / (2.0 * math.pi) / 0.229  # Present Velocity's
POSITION_MODE = 3
TEMPERATURE_C = 25  # assumed
UNMODELLED = ("POSITION_I_GAIN", "POSITION_D_GAIN", "FEEDFORWARD_1ST_GAIN", "FEEDFORWARD_2ND_GAIN",
              "PROFILE_ACCELERATION", "PROFILE_VELOCITY")  # 0 with the torque on, for BAM models none


def joint_setup(joint: mujoco.MjsJoint, armature: float = XL330_M6.armature) -> None:
    """A servo's hinge as training built it (mjlab.py's `edit_spec`). Its friction and damping are set each step. Its
    friction constraint is stiff: at MuJoCo's own a loaded joint creeps at 0.02 rad/s."""
    joint.armature = armature
    joint.damping = [0.0, 0.0, 0.0]
    joint.frictionloss = 0.0
    joint.solref_friction = list(STIFF_SOLREF_FRICTION)
    joint.solimp_friction = list(STIFF_SOLIMP_FRICTION)


def actuator_setup(actuator: mujoco.MjsActuator) -> None:
    """As training built it: a motor whose force is the law's torque."""
    actuator.set_to_motor()
    actuator.gear = [1.0, 0, 0, 0, 0, 0]
    actuator.ctrllimited = False
    actuator.forcelimited = True
    limit = FORCE_LIMIT_V * XL330_M6.kt / XL330_M6.R
    actuator.forcerange = [-limit, limit]


class XL330:
    """One servo on one hinge. Its encoder is on the output side of the gear's play, so angles are taken there and
    speeds at the hinge, as in training. `built` is the Homing Offset it was assembled with."""

    def __init__(self, built: int = 0):
        self.built = built
        self.duty = 0.0  # -1 to 1
        self.current = 0.0  # A

    def present(self, servo: XL330M288, angle: float) -> float:
        """Present Position at the encoder's `angle` (rad), continuous as in training, not whole pulses."""
        return CENTRE + angle * PULSES_PER_RAD - self.built + servo.value("HOMING_OFFSET")

    def torque(self, servo: XL330M288, angle: float, omega: float, volts: float) -> float:
        """The motor's torque (N·m): a P loop on the encoder's `angle` (rad), the current limit, then the PWM cap."""
        b = XL330_M6
        if not servo.torque or volts <= 0.0:
            self.duty = 0.0
            self.current = 0.0
            return 0.0
        if servo.value("OPERATING_MODE") != POSITION_MODE:
            raise NotImplementedError(f"XL330 ID {servo.id}: torque on in Operating Mode "
                                      f"{servo.value('OPERATING_MODE')}; only position mode (3) is modelled")
        if set_ := [name for name in UNMODELLED if servo.value(name)]:
            raise NotImplementedError(f"XL330 ID {servo.id}: torque on with {', '.join(set_)} set; BAM's law "
                                      "models the P gain only")
        error = servo.value("GOAL_POSITION") - self.present(servo, angle)
        duty = error * servo.value("POSITION_P_GAIN") / (KP_DIVISOR * FULL_DUTY)
        limit = servo.value("CURRENT_LIMIT") / 1000.0
        centre, span = b.kt * omega / volts, b.R * limit / volts
        duty = min(max(duty, centre - span), centre + span)
        cap = min(servo.value("PWM_LIMIT"), abs(servo.value("GOAL_PWM"))) / FULL_DUTY
        self.duty = min(max(duty, -cap), cap)
        self.current = (volts * self.duty - b.kt * omega) / b.R
        return b.kt * self.current

    def friction(self, motor: float, external: float, omega: float) -> float:
        """The joint's frictionloss (N·m): M6's budget for the `motor`'s torque (the step before's) and the
        `external`."""
        b = XL330_M6
        stribeck = math.exp(-((abs(omega) / b.dtheta_stribeck) ** b.alpha))
        loss = b.friction_base + stribeck * b.friction_stribeck
        loss += abs(external * b.load_friction_external - motor * b.load_friction_motor)
        loss += stribeck * abs(external * b.load_friction_external_stribeck - motor * b.load_friction_motor_stribeck)
        drive = abs(motor) > abs(external)
        quad = b.load_friction_external_quad * external ** 2 if drive else b.load_friction_motor_quad * motor ** 2
        return loss + stribeck * quad

    def sense(self, servo: XL330M288, angle: float, omega: float, volts: float) -> None:
        """Write the Present values from the encoder's angle (rad) and speed (rad/s)."""
        servo.set("PRESENT_PWM", round(self.duty * FULL_DUTY))
        servo.set("PRESENT_CURRENT", max(-32768, min(32767, round(self.current * 1000.0))))
        servo.set("PRESENT_VELOCITY", round(omega * UNITS_PER_RAD_S))
        servo.set("PRESENT_POSITION", round(self.present(servo, angle)))
        servo.supply(round(volts * 10))
        servo.set("PRESENT_TEMPERATURE", TEMPERATURE_C)
