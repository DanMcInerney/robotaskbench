"""The XL330-M288-T's position mode as physics: what its register file
asks (rtb/kits/xseries.py's `XL330M288`, which the Microduck's `robotd` writes over the bus) becomes a torque on its
servo's joint, a friction on that joint, and its Present values. rtb/robots/microduck/kit.py steps one `XL330` a servo,
once a physics step, between the robot's programs' turns and the physics.

**BAM's M6 model of the XL330** (Rhoban/bam at `62bd8ce`, branch `mjlab_frictionloss`, the commit microduck_rl's
`uv.lock` pins; Apache-2.0): the law and the identified numbers, written here from BAM's published code (`bam/
actuator.py`'s `VoltageControlledActuator`, `bam/dynamixel/actuator.py`'s `XL330Actuator`, `bam/mjlab.py`'s
`BamActuator`) and `bam/params/xl330/m6.json` (read). The walking policy v8 was trained on it, through mjlab's
`BamActuator` and microduck_rl's `BacklashEncoderBamActuator` (read: microduck_rl `bae39f5`,
`microduck_constants.py`, `actuator/friction_dr_bam.py`), so this module follows that backend where it and the
design's text differ (below). One pass a physics step:
1. **The position loop**, P only, in the register file's own units: the duty is (Goal Position - Present Position) x
   Position P Gain / (256 x 885) (BAM's `error_gain`, (4,096 / 2 pi) / (`XL330_KP_DIVISOR` 256 x `XL330_PWM_LIMIT`
   885); "empirically observed (manual mentions 128)", BAM's comment). Present Position here is the encoder's
   reading through the gear's play with the servo's Homing Offset added, continuous, as BAM's law takes it
   (the firmware's own reading is whole pulses: assumed continuous, as training had it). Position I and D Gain,
   the feedforward gains and the profile must be 0, as `robotd` writes them and the factory leaves them: a servo
   with its torque on with any of them set ends the run by name (BAM models none of them), as does one in another
   Operating Mode than 3 (position).
2. **The firmware's current limiter** (BAM's `max_current`, the XL330Actuator's 1.75 A, here the servo's Current
   Limit (38) in mA): the duty is held within the window that keeps I = (duty x V - kt x w) / R inside the limit,
   then within the PWM cap, min(PWM Limit (36), |Goal PWM| (100)) / 885, applied last (BAM: "the battery reality").
3. **The motor**: tau = kt x V x duty / R - kt^2 x w / R, w the servo hinge's own speed (the motor's side of the
   play, as training feeds it: `BacklashEncoderBamActuator`'s `cmd.vel`). With the torque off it gives nothing.
4. **The gearbox's friction** (BAM's M6 budget), for the coming step: the Coulomb term, the Stribeck term, the
   directional load terms on the motor's and the external torque, and the quadratic term, each Stribeck-weighted by
   exp(-(|w| / dtheta)^alpha); the external torque is the joint's -bias + constraint force without its own friction
   constraint's, the motor's the actuator force of the step before (mjlab.py's `compute`). It goes to MuJoCo as the
   joint's `frictionloss`, and the viscous term as its `damping`, so MuJoCo's solver does the static clipping, as in
   training (`joint_setup` stiffens the friction constraint as mjlab's `stiff_frictionloss` does).
5. **Present values**: Present PWM (124) the duty in 885ths; Present Current (126) I in mA; Present Velocity (128)
   the encoder's speed (the hinge's and the play's) in 0.229 rpm units; Present Position (132) the encoder's
   reading with the Homing Offset, rounded; Present Input Voltage (144) the supply; Present Temperature (146) 25 C
   (assumed: no heating is modelled).

**Homing Offset** (20) is modelled here (xseries.py's not-modelled list names it for the other models): the servo's
encoder reads 2,048 + q x 4,096 / 2 pi - `built` at the joint's angle q (the model's), `built` being the offset the
robot was assembled with (the knees' -512: the maker's `KNEE_HOMING_OFFSET`, from the flashing rig every servo went
through), and Present Position adds the register's offset to it. So a servo as built reads 2,048 + q x 4,096 / 2 pi,
which is how `robotd` reads it (position = 2 pi x raw / 4,096 - pi, read: `duck-control/src/bus.rs`), and a
factory-fresh knee (offset 0) reads 512 pulses off, as on the robot.

**Friction in training.** Rather than subtracting friction directly from torque, BAM's mjlab backend at the pinned commit writes the budget
into MuJoCo's `frictionloss` and `damping` instead, and drives a `motor` actuator held to +-8.2 V x kt / R (training's
supply's top). Both are taken from the backend.

**What training randomised, RTB fixes**: the supply (the kit's `pack_v`, 7.4 V by default) with
no sag, no command delay, nominal friction and armature.

Not modelled: PWM Slope (62), which `robotd` sets to 255 and BAM has no term for; the profile and trajectory registers
(they must be 0); heating; Hardware Error Status's causes other than the supply's (xseries.py).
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


XL330_M6 = Bam(  # bam/params/xl330/m6.json at 62bd8ce (read), every figure as fitted
    kt=0.36601349688984386, R=2.8113923539223227, armature=0.0018077432831600838,
    friction_base=0.004771183165566, friction_stribeck=0.004676345799486616,
    load_friction_motor=0.2667860954283698, load_friction_external=8.515871897059342e-06,
    load_friction_motor_stribeck=1.0722918395099123e-05, load_friction_external_stribeck=0.08077928978935671,
    load_friction_motor_quad=0.009972471242139415, load_friction_external_quad=0.004902565732332559,
    dtheta_stribeck=2.890372094130307, alpha=8.683259907618984, friction_viscous=0.005359668274599504)
KP_DIVISOR = 256  # BAM's XL330_KP_DIVISOR
FULL_DUTY = 885  # BAM's XL330_PWM_LIMIT: PWM units at 100 % duty
FORCE_LIMIT_V = 8.2  # the actuators' force range is this supply's stall torque: training's vin_range top
STIFF_SOLREF_FRICTION = (-5.0e4, -2.0e2)  # mjlab.py's _STIFF_SOLREF_FRICTION
STIFF_SOLIMP_FRICTION = (0.99, 0.9999, 0.001, 0.5, 2.0)  # mjlab.py's _STIFF_SOLIMP_FRICTION
PULSES_PER_RAD = PULSES_PER_REV / (2.0 * math.pi)
CENTRE = 2048  # the pulse at the joint's zero, as `robotd` reads positions
UNITS_PER_RAD_S = 60.0 / (2.0 * math.pi) / 0.229  # Present Velocity's 0.229 rpm units a rad/s
POSITION_MODE = 3
TEMPERATURE_C = 25  # assumed
UNMODELLED = ("POSITION_I_GAIN", "POSITION_D_GAIN", "FEEDFORWARD_1ST_GAIN", "FEEDFORWARD_2ND_GAIN",
              "PROFILE_ACCELERATION", "PROFILE_VELOCITY")  # what must be 0 with the torque on (the module's text)


def joint_setup(joint: mujoco.MjsJoint, bam: Bam = XL330_M6) -> None:
    """A servo's hinge as training built it (mjlab.py's `edit_spec`): BAM's armature for the rotor, no damping or
    friction of the model's own (the budget replaces them each step), and a stiff friction constraint."""
    joint.armature = bam.armature
    joint.damping = [0.0, 0.0, 0.0]
    joint.frictionloss = 0.0
    joint.solref_friction = list(STIFF_SOLREF_FRICTION)
    joint.solimp_friction = list(STIFF_SOLIMP_FRICTION)


def actuator_setup(actuator: mujoco.MjsActuator, bam: Bam = XL330_M6) -> None:
    """A servo's actuator as training built it: a motor of gear 1 whose force is the law's torque, held to the stall
    torque at `FORCE_LIMIT_V`."""
    actuator.set_to_motor()
    actuator.gear = [1.0, 0, 0, 0, 0, 0]
    actuator.ctrllimited = False
    actuator.forcelimited = True
    limit = FORCE_LIMIT_V * bam.kt / bam.R
    actuator.forcerange = [-limit, limit]


class XL330:
    """One XL330-M288-T on one hinge: `torque` gives the motor's torque for the coming step, `friction` the joint's
    frictionloss for it, `sense` writes the Present values. `built` is the Homing Offset the robot was assembled
    with (the module's text)."""

    def __init__(self, built: int = 0, bam: Bam = XL330_M6):
        self.built = built
        self.bam = bam
        self.duty = 0.0  # the last duty, -1 to 1
        self.current = 0.0  # the motor's last current, A

    def present(self, servo: XL330M288, angle: float) -> float:
        """Present Position at the encoder's angle `angle` (rad, the model's), continuous: the loop's reading."""
        return CENTRE + angle * PULSES_PER_RAD - self.built + servo.value("HOMING_OFFSET")

    def torque(self, servo: XL330M288, angle: float, omega: float, volts: float) -> float:
        """The motor's torque (N·m, the joint's direction) for the encoder's angle `angle` (rad) and the hinge's
        speed `omega` (rad/s), on `volts`."""
        b = self.bam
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
        """The joint's frictionloss (N·m) for the coming step: BAM's M6 budget for the motor's torque `motor` (the
        actuator's force of the step before), the `external` torque on the joint and the hinge's speed `omega`."""
        b = self.bam
        stribeck = math.exp(-((abs(omega) / b.dtheta_stribeck) ** b.alpha))
        loss = b.friction_base + stribeck * b.friction_stribeck
        loss += abs(external * b.load_friction_external - motor * b.load_friction_motor)
        loss += stribeck * abs(external * b.load_friction_external_stribeck - motor * b.load_friction_motor_stribeck)
        drive = abs(motor) > abs(external)
        quad = b.load_friction_external_quad * external ** 2 if drive else b.load_friction_motor_quad * motor ** 2
        return loss + stribeck * quad

    def sense(self, servo: XL330M288, angle: float, omega: float, volts: float) -> None:
        """The Present values from the encoder's angle (rad) and speed (rad/s) now, in register units."""
        servo.set("PRESENT_PWM", round(self.duty * FULL_DUTY))
        servo.set("PRESENT_CURRENT", max(-32768, min(32767, round(self.current * 1000.0))))
        servo.set("PRESENT_VELOCITY", round(omega * UNITS_PER_RAD_S))
        servo.set("PRESENT_POSITION", round(self.present(servo, angle)))
        servo.supply(round(volts * 10))
        servo.set("PRESENT_TEMPERATURE", TEMPERATURE_C)
