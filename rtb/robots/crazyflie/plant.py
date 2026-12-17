"""The Crazyflie 2.1+'s physical side for its firmware in the loop: its
body, what its four motors, propellers and battery do with the PWM the firmware drives, and what its sensors read each
1 ms tick for the emulated chips. The kit (rtb/robots/crazyflie/kit.py) and the bench (rtb/robots/crazyflie/bench.py)
build the same body; rtb/robots/crazyflie/drone.py composes the rest with the firmware and the radio, one tick at a
time.

**The body** (`crazyflie_spec`): Menagerie's Bitcraze Crazyflie 2 (MIT; its collision hulls and a 27 g mass), given
the three decks' mass (37.9 g in all: the Flow deck, the Multi-ranger and the WiFi camera deck) and four rotors in
place of Menagerie's thrust and moment motors (`add_rotors`), and stepped every 1 ms, the firmware's tick. It stands
on its motor mounts at power-on. With the launcher deck (`Fit.LAUNCHER`, rtb/robots/crazyflie/launcher.py) it carries
5.0 g more in the top stack, so 42.9 g, its centre of mass raised to where the two masses balance and its inertia taken
about there, with the barrel's mouth at `MUZZLE`. With the marker too (`Fit.MARKED`, a versus case's robot option) it
carries a bright sphere on a short mast above its decks, so another drone's camera can find it (`_fit_marker`).

**Motors and propellers** (Bitcraze's 2.1+ figures, `platform_defaults_cf2.h:67-75`, the curve the firmware's own
battery compensation inverts, `motors.c`): a motor's voltage is its duty times the battery's loaded voltage; its
thrust follows the cubic fit of thrust against motor voltage, reached through a first-order lag; the propeller's drag
torque is the thrust times THRUST2TORQUE. **Rotors**, numbered and turning as `power_distribution_quadrotor.c`'s mixer
has them (and `controller_pid.c`, which negates the yaw command before it):

| Motor | Arm | Where (x forward, y left) | Turns (from above) | Its drag turns the body |
|---|---|---|---|---|
| M1 | front right | (+a, -a) | anticlockwise | clockwise (-z) |
| M2 | back right | (-a, -a) | clockwise | anticlockwise (+z) |
| M3 | back left | (-a, +a) | anticlockwise | clockwise (-z) |
| M4 | front left | (+a, +a) | clockwise | anticlockwise (+z) |

with a = ARM_LENGTH / sqrt(2). `add_rotors` puts them on the body as four MuJoCo site actuators whose control is the
rotor's thrust in N.

**The battery:** the kit's open-circuit curve against the charge used (`V_CURVE`) less the internal resistance's drop;
the current is the motors' power over the voltage, plus the electronics'. A rotor's power goes as its thrust^1.5,
scaled so that the stock 29 g drone hovers for 7 minutes on its 250 mAh. The firmware reads
the loaded voltage (as the nRF51 does) and computes its charge from its own table.

**The readings** (`Readout`): rtb/robots/crazyflie/sensing.py's models, as the chips take them, each tick in a fixed
order with one seeded generator per drone and episode: the IMU every tick; the barometer every 20 ms (the BMP388 at 50
Hz), held between; the Flow deck's look at the surface below (a ray) and whether it tracks, every 10 ms, and its motion
every tick; each VL53L1x's measurement at the tick the firmware said it finishes (DONE(n - 1)'s due mask); the battery's
voltage. What the sensors look at is MuJoCo's world (`Rangers`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from rtb.mujoco.assets import menagerie_spec

from .firmware import VL53_BACK, VL53_COUNT, VL53_FLOW, VL53_FRONT, VL53_LEFT, VL53_RIGHT, VL53_UP, Fit, Readings
from .sensing import BARO_TEMPERATURE_C, OFFSET_SD_M, TILT_MIN, Baro, ChipImu, FlowDeck, G, cone, pressure_pa

DT = 0.001  # the firmware's tick: one exchange per ms of simulated time
# the body
MASS_BASE, MASS_FLOW, MASS_RANGER = 0.029, 0.0016, 0.0023   # takeoff weight, Flow deck v2, Multi-ranger (V)
MASS_CAMERA = 0.005                     # the WiFi camera deck, "5 grams" (V, Bitcraze's announcement, November 2026)
MASS = MASS_BASE + MASS_FLOW + MASS_RANGER + MASS_CAMERA
# The launcher deck: 5.0 g, an estimate, where a real build would weigh
# about 7.5 g. It sits in the top stack on the centre line, its mass centred LAUNCHER_AT above the body origin, a box
# of LAUNCHER_SIZE for its own inertia (est.). Its barrel is level and points forward on the centre line, its mouth
# just ahead of and below the camera's lens, out of the camera's view, and about 10 mm above the whole drone's
# centre of mass.
MASS_LAUNCHER = 0.005
LAUNCHER_AT = (0.0, 0.0, 0.014)
LAUNCHER_SIZE = (0.040, 0.020, 0.010)
MUZZLE = (0.020, 0.0, 0.012)
MASS_WITH_LAUNCHER = MASS + MASS_LAUNCHER
# The visual marker (without one, another drone is 1 pixel at 10 m, whereas
# a bright sphere 10 cm across is 6 x 5 pixels at 5 m): a hollow sphere MARKER_DIAMETER across, fluorescent orange,
# its centre MARKER_AT above the body origin on a thin mast that stands on the Multi-ranger deck's middle, clear of the
# propellers (the sphere's lowest point 3.5 cm up, the propellers' disks at 2 cm) and above the camera's view (it covers
# 55 to 153 degrees above the lens's axis, the camera 37.6 at most). Its mass, RTB's estimate: the shell 0.6 g (a
# 12 um metallised film sphere, as a small foil balloon is, 0.031 m2 at about 17 g/m2), the mast and its foot 0.4 g
# (a 2 mm carbon tube); 1.0 g in all. It collides with nothing (it is drawn, and counted in the mass and inertia), a
# pellet passes through it, and the rangers do not see it (they leave out their own body): on a real drone the mast
# would stand off the up-ranger's cone.
MASS_MARKER_SHELL, MASS_MARKER_MAST = 0.0006, 0.0004
MASS_MARKER = MASS_MARKER_SHELL + MASS_MARKER_MAST
MARKER_DIAMETER = 0.10
MARKER_AT = (0.0, 0.0, 0.085)
MARKER_RGBA = (1.0, 0.35, 0.0, 1.0)  # fluorescent orange, saturated: the brightest thing in a street's picture
# Drawn glowing, as fluorescent paint in daylight is brighter than its shading would make it (est.): the renderer's
# material emission, so its colour holds in shade and through the camera's JPEG
MARKER_EMISSION = 0.8
MAST_FOOT_Z = 0.0235  # the mast stands on the Multi-ranger deck's top
MENAGERIE_MASS = 0.027                  # the model's own mass: its inertia scales by MASS / this
RADIUS = 0.0685                         # 46 mm to a motor (the firmware's ARM_LENGTH) plus a 22.5 mm propeller
HALF_HEIGHT = 0.0155                    # the collision hulls run from -12.5 to +18.5 mm about the body origin
FOOT = 0.0125                           # the body origin's height when it stands on its motor mounts
# (origin in the body frame, axis) of each ranger; the Multi-ranger's stand on the deck's four short arms
MULTI = {"front": ((0.035, 0.0, 0.0225), (1.0, 0.0, 0.0)), "back": ((-0.035, 0.0, 0.0225), (-1.0, 0.0, 0.0)),
         "left": ((0.0, 0.035, 0.0225), (0.0, 1.0, 0.0)), "right": ((0.0, -0.035, 0.0225), (0.0, -1.0, 0.0)),
         "up": ((0.0, 0.0, 0.0245), (0.0, 0.0, 1.0))}
ZRANGE = ((0.0, 0.0, -0.0005), (0.0, 0.0, -1.0))   # the Flow deck's, under the board at the body origin's height
# The WiFi camera deck's lens, in the body frame: on the deck's front edge, looking forward, level. Bitcraze has not yet
# published the deck's drawing or how it stacks with the Multi-ranger (both mount on top), so the place is RTB's: under
# the Multi-ranger, which keeps its height, with the lens inside the airframe's collision hulls.
CAMERA_LENS = (0.016, 0.0, 0.016)
V_CURVE = ((0.0, 0.05, 0.5, 0.9, 1.0), (4.15, 4.02, 3.78, 3.45, 3.0))   # RTB's 1-cell LiPo curve against charge used
# platform_defaults_cf2.h, 2.1+ propellers (CONFIG_CRAZYFLIE_21_PLUS, the default). Bitcraze's PWM-to-thrust table
# (crazyflie-firmware docs, 2015: a Crazyflie 2.0 with its stock propellers on a bench supply) reads 24.4, 46.0 and
# 57.9 g for the whole drone at 50, 75 and 93.75 % PWM, where this curve gives 19.3, 34.0 and 49.5 g at the table's
# voltages: another drone and propeller, so the firmware's own curve for the 2.1+ is the one used.
VMOTOR2THRUST = (-0.02476537915958403, 0.06523793527519485, -0.026792504967750107, 0.006776789303971145)
THRUST_MIN, THRUST_MAX = 0.012817578393224994, 0.12  # N per motor: what the firmware commands, at most
THRUST2TORQUE = 0.0069928948992470565  # m
ARM_LENGTH = 0.046  # m
# The motor and propeller's thrust time constant: 0.072 s fitted on a Crazyflie 2.1's flight logs, which matches the
# 0.073 s of Bitcraze's M1 step response (Eschmann, Albani and Loianno, arXiv 2404.07837 v2, 2024; Forster's 2015
# thesis had 0.065 s for the 2.0). Not measured on a 2.1+ (unconfirmed for it).
MOTOR_TAU_S = 0.072
ARM = ARM_LENGTH / math.sqrt(2.0)
ROTORS = ((ARM, -ARM, -1.0), (-ARM, -ARM, 1.0), (-ARM, ARM, -1.0), (ARM, ARM, 1.0))  # M1..M4: x, y, drag torque's sign
MOTORS = ("m1", "m2", "m3", "m4")
# the battery
CAPACITY_C = 0.250 * 3600.0  # the 2.1+'s 250 mAh LiPo, 7 minutes of flight (Bitcraze's 2.1+ datasheet, Rev 1)
R_INTERNAL = 0.045  # ohm, RTB's (assumed; nothing published): the kit's 0.12 V sag at hover thrust
I_ELECTRONICS = 0.10  # A: "~100mA when not flying", a Bitcraze engineer on their forum (informal; unconfirmed)
V_NOMINAL = 3.7  # V: the mid-discharge voltage the 7 minutes are taken at
HOVER_STOCK_N = MASS_BASE * G / 4.0  # one rotor's thrust holding the stock drone
POWER_K = (CAPACITY_C / (7.0 * 60.0) - I_ELECTRONICS) * V_NOMINAL / (4.0 * HOVER_STOCK_N ** 1.5)  # W / N^1.5
# the sensors' rates, in ticks
BARO_TICKS, FLOW_TICKS = 20, 10
SHUTTER_LIT = 1000  # RTB's (assumed): the PMW3901's shutter in a well-lit room (the firmware uses it only adaptively)
# each VL53L1x: its place on the board (the body frame) and its axis, its mode (zranger2.c: medium; multiranger.c
# leaves ST's default, long)
VL53 = {VL53_FLOW: (ZRANGE, "medium"), VL53_FRONT: (MULTI["front"], "long"), VL53_BACK: (MULTI["back"], "long"),
        VL53_UP: (MULTI["up"], "long"), VL53_LEFT: (MULTI["left"], "long"), VL53_RIGHT: (MULTI["right"], "long")}

# ---------------------------------------------------------------- physics calibrated (a case's `physics: calibrated`)
# What NanoBench's flights showed of a real Crazyflie that basic leaves out (flight validation's "For
# E4"), each applied by the kit to the body (rtb/robots/crazyflie/kit.py's `Kit`), and the drag measured again by
# validate/'s `, calibrated` rows. basic is unchanged by any of it. Not here: the thrust curve, 7 to 9 % over what the recorded
# drone needed, which was another drone (a 2.1 with other propellers): a 2.1+'s flights come first.
PHYSICS_CALIBRATED = ("rotor drag", "ground effect", "imbalance", "start charge")
# Rotor drag (blade flapping and induced drag: Mahony, Kumar and Corke, "Multirotor Aerial Vehicles", IEEE Robotics &
# Automation Magazine 19(3), 2012): a force across the rotors' axis against the body's velocity through the air,
# growing with the speed (MuJoCo's fluid force, which basic has alone, grows with its square) and with each rotor's speed,
# taken as the square root of its thrust. Sized on NanoBench's 85 flights (validate/crazyflie-notes.json's `drag`):
# the force across the body's axis grows by 0.4062 m/s^2 per m/s, of which the plant's fluid force gives 0.0562; the
# rest, at the recorded 40.85 g drone's hover, is this. Fitted to the flights its row measures it on, so that row says
# how well a force linear in the speed carries them, not an independent check.
RECORDED_MASS = 0.04085  # kg: NanoBench's drone (rtb/validate/crazyflie.py)
ROTOR_DRAG_PER_S = 0.4062 - 0.0562  # 1/s: the recorded force per speed less the plant's own, at the recorded hover
DRAG_K = ROTOR_DRAG_PER_S * RECORDED_MASS / (4.0 * math.sqrt(RECORDED_MASS * G / 4.0))  # N/(m/s) per sqrt(N) a rotor
# Ground effect (Cheeseman and Bennett, "The effect of the ground on a helicopter rotor in forward flight", ARC R&M
# 3021, 1955): a rotor at height z over a surface gives 1 / (1 - (r / 4z)^2) of its thrust in free air, r its radius.
# The law overstates the lift where z is under r, so z is taken as r there: 6.7 % more at the most, inside the 4 to 9 %
# under 4 cm NanoBench's take-offs and landings suggest (weak: transients only). z is how far the rotors' air goes
# along their axis to the surface it meets, as the Flow deck looks (the floor, a table's top, or, tipped over, a wall),
# every 10 ms: `Readout.h`, its upward part, over R22. So a drone nearly on its side, its deck to a wall 2 m away, has
# the lift of 2 m and not of `h`'s few cm. One upside down blows its air up and has none: `h`, held to 1 mm or more, is
# then no height.
PROP_RADIUS = 0.0225  # m: the propeller's (RADIUS's 22.5 mm)
# Each unit's imbalance: a real drone's centre of mass is not at its rotors' centre and its four motors are not equal,
# and its controller holds a torque against that from the moment it lifts off. NanoBench's one unit held a median
# 6.3 % of its roll and pitch authority and 1.6 % of its yaw authority (validate/crazyflie-notes.json, each flight's
# `torque_mNm` over the authority, rtb/robots/crazyflie/kit.py's `authority`, at the recorded weight): one unit's
# flights, so a calibrated drone's figures are one of its flights' each, drawn by the seed, in a direction drawn by the seed
# (the one unit's own direction is its own), the yaw's sign too. As lever arms (m: torque per newton of the rotors'
# summed thrust, validate/crazyflie.py's `balance`).
TILT_SHARES_PCT = (1.4, 1.6, 1.9, 1.9, 1.9, 2.0, 2.1, 2.1, 2.2, 2.2, 2.4, 2.4, 2.4, 2.5, 2.6, 2.6, 2.7, 2.7, 2.7, 2.8,
                   3.1, 3.1, 3.7, 4.2, 4.7, 4.9, 5.0, 5.0, 5.3, 5.5, 5.7, 5.8, 5.9, 5.9, 5.9, 5.9, 6.0, 6.1, 6.2, 6.2,
                   6.2, 6.3, 6.3, 6.4, 6.4, 6.5, 6.5, 6.6, 6.6, 6.7, 6.7, 6.8, 6.9, 6.9, 6.9, 7.0, 7.0, 7.0, 7.0, 7.1,
                   7.2, 7.2, 7.2, 7.2, 7.2, 7.3, 7.4, 7.4, 7.5, 7.5, 7.6, 7.7, 7.7, 7.9, 8.0, 8.0, 8.0, 8.1, 8.3, 8.3,
                   8.3, 8.4, 8.5, 8.5, 8.6)
YAW_SHARES_PCT = (0.0, 0.1, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3, 0.3, 0.4, 0.4, 0.4, 0.5, 0.5, 0.5, 0.6, 0.6, 0.6, 0.6, 0.7,
                  0.7, 0.7, 0.8, 0.8, 0.8, 0.9, 1.0, 1.0, 1.1, 1.2, 1.2, 1.2, 1.3, 1.3, 1.3, 1.3, 1.4, 1.4, 1.5, 1.5,
                  1.5, 1.6, 1.6, 1.9, 1.9, 2.0, 2.0, 2.1, 2.2, 2.2, 2.3, 2.5, 2.6, 2.7, 2.7, 2.9, 2.9, 3.0, 3.1, 3.1,
                  3.2, 3.2, 3.5, 3.7, 3.9, 5.4, 5.8, 5.9, 7.0, 12.0, 12.0, 12.3, 12.4, 14.6, 14.7, 15.0, 15.2, 15.4,
                  15.7, 15.7, 16.1, 16.7, 17.5, 18.4, 20.1)
# A start charge: RTB's assumption, a battery charged and then left, or flown a little, before the episode: up to a
# tenth of its charge used, drawn by the seed (0.1 of V_CURVE's charge is about 4.0 V at rest, where a full one is 4.15).
START_USED_MAX = 0.1


def rotor_drag(thrust: np.ndarray, v_body: np.ndarray) -> np.ndarray:
    """calibrated's rotor drag (N, the body frame) at these four thrusts (N) and this velocity (m/s, the body frame): against
    the velocity across the rotors' axis, DRAG_K times the rotors' square-rooted thrusts, summed."""
    k = DRAG_K * float(np.sum(np.sqrt(np.maximum(thrust, 0.0))))
    return np.array([-k * float(v_body[0]), -k * float(v_body[1]), 0.0])


def ground_factor(height_m: float, upright: float = 1.0) -> float:
    """calibrated's ground effect: the share of its free-air thrust a rotor gives, its air meeting a surface whose distance
    along the rotor's axis has this upward part, with that axis this far up (R22, the upward part of its unit
    vector)."""
    if upright <= 0.0:
        return 1.0
    z = max(height_m / upright, PROP_RADIUS)
    return 1.0 / (1.0 - (PROP_RADIUS / (4.0 * z)) ** 2)


@dataclass(frozen=True)
class Individual:
    """One drone as physics calibrated has it, its own of every drone built: its imbalance as three lever arms (m; the torque
    about the body's x, y and z per newton of the rotors' summed thrust) and its battery's charge used at switch-on.
    basic's drone is `BALANCED`."""

    arms: tuple[float, float, float]
    used: float

    @classmethod
    def drawn(cls, rng: np.random.Generator) -> Individual:
        """A drone by the seed (the constants' text): one recorded flight's share of each authority, in a direction of
        the seed's."""
        tilt = TILT_SHARES_PCT[int(rng.integers(len(TILT_SHARES_PCT)))] / 100.0 * ARM
        yaw = YAW_SHARES_PCT[int(rng.integers(len(YAW_SHARES_PCT)))] / 100.0 * THRUST2TORQUE
        heading = float(rng.uniform(0.0, 2.0 * math.pi))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        return cls((tilt * math.cos(heading), tilt * math.sin(heading), sign * yaw),
                   float(rng.uniform(0.0, START_USED_MAX)))

    def torque(self, thrust: np.ndarray) -> np.ndarray:
        """The drone's own torque (N m, the body frame) at these four thrusts: its imbalance."""
        return np.array(self.arms) * float(np.sum(np.maximum(thrust, 0.0)))

    def facts(self) -> dict:
        return {"imbalance_mm": [round(a * 1e3, 4) for a in self.arms], "start_charge_used": round(self.used, 4)}


BALANCED = Individual((0.0, 0.0, 0.0), 0.0)  # basic's: its centre of mass at its rotors' centre, four equal motors, full


def thrust_of(v_motor: float) -> float:
    """A motor's steady thrust (N) at this voltage: the cubic fit, never negative."""
    c0, c1, c2, c3 = VMOTOR2THRUST
    return max(0.0, c0 + v_motor * (c1 + v_motor * (c2 + v_motor * c3)))


class Motors:
    """The four motors' thrust, lagging the steady thrust their voltage gives."""

    def __init__(self):
        self.thrust = np.zeros(4)

    def step(self, dt: float, duty, vbat: float) -> np.ndarray:
        target = np.array([thrust_of(d * vbat) for d in duty])
        self.thrust += (1.0 - math.exp(-dt / MOTOR_TAU_S)) * (target - self.thrust)
        return self.thrust


class Battery:
    """The LiPo's charge used (0 full, 1 empty), its current and its loaded voltage. `endless`: not the real robot's
    battery (the kit's robot option `battery: endless`, rtb/robots/crazyflie/kit.py): no charge is ever used, so it
    stays as full as it began however long the drone flies; its voltage still sags under the motors' current, as a full
    battery's does."""

    def __init__(self, used: float = 0.0, endless: bool = False):
        self.used, self.endless = used, endless
        self.current = I_ELECTRONICS
        self.voltage = self.open_circuit() - R_INTERNAL * self.current

    def open_circuit(self) -> float:
        return float(np.interp(self.used, *V_CURVE))

    def step(self, dt: float, thrust: np.ndarray) -> float:
        power = POWER_K * float(np.sum(np.maximum(thrust, 0.0) ** 1.5))
        self.current = power / self.voltage + I_ELECTRONICS
        if not self.endless:
            self.used = min(1.0, self.used + self.current * dt / CAPACITY_C)
        self.voltage = self.open_circuit() - R_INTERNAL * self.current
        return self.voltage


def add_rotors(spec: mujoco.MjSpec, body: str = "cf2") -> None:
    """The four rotors on the body, in place of Menagerie's thrust and moment actuators (and its hover keyframe, which
    sets their controls): sites rotor1..4 at the motors, actuators motor1..4 whose control is the thrust in N, along
    the body's z, with the propeller's drag torque about it."""
    for name in ("body_thrust", "x_moment", "y_moment", "z_moment"):
        spec.delete(spec.actuator(name))
    for key in list(spec.keys):
        spec.delete(key)
    b = spec.body(body)
    for i, (x, y, turn) in enumerate(ROTORS, start=1):
        b.add_site(name=f"rotor{i}", pos=[x, y, 0.0])
        spec.add_actuator(name=f"motor{i}", trntype=mujoco.mjtTrn.mjTRN_SITE, target=f"rotor{i}",
                          gear=[0.0, 0.0, 1.0, 0.0, 0.0, turn * THRUST2TORQUE], ctrllimited=False)


def mass(fit: Fit) -> float:
    """The whole drone's mass (kg)."""
    return (MASS_WITH_LAUNCHER if fit.launcher else MASS) + (MASS_MARKER if fit.marker else 0.0)


def crazyflie_spec(fit: Fit = Fit.STOCK) -> mujoco.MjSpec:
    """The drone (see the module's text): Menagerie's airframe at the decks' mass, standing on its motor mounts, with
    its four rotors and the decks drawn, stepped every DT; with what `fit` adds to its mass, its centre and its look."""
    s = menagerie_spec("bitcraze_crazyflie_2", "cf2")
    body = s.body("cf2")
    body.pos = [0.0, 0.0, FOOT]  # standing on its motor mounts (Menagerie's keyframe hovers it at 0.1 m)
    k = MASS / MENAGERIE_MASS
    body.mass = MASS
    body.inertia = [x * k for x in body.inertia]
    if fit.launcher:
        _fit_launcher(body)
    if fit.marker:
        _fit_marker(s, body)
    visual = dict(contype=0, conaffinity=0, mass=0)
    body.add_geom(name="flow_deck", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0105, 0.014, 0.001],
                  pos=[0.0, 0.0, -0.006], rgba=[0.12, 0.12, 0.13, 1], **visual)
    body.add_geom(name="ranger_deck", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0175, 0.0175, 0.001],
                  pos=[0.0, 0.0, 0.0225], rgba=[0.1, 0.35, 0.18, 1], **visual)
    for name, (x, y) in {"front": (0.03, 0.0), "back": (-0.03, 0.0), "left": (0.0, 0.03), "right": (0.0, -0.03)}.items():
        body.add_geom(name=f"ranger_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.004, 0.0015],
                      pos=[x, y, 0.0225], rgba=[0.08, 0.08, 0.09, 1], **visual)
    body.add_geom(name="camera_deck", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0175, 0.0175, 0.001],
                  pos=[0.0, 0.0, CAMERA_LENS[2] - 0.003], rgba=[0.15, 0.15, 0.16, 1], **visual)
    body.add_geom(name="camera_lens", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.003, 0.001],
                  pos=list(CAMERA_LENS), quat=[0.7071068, 0.0, 0.7071068, 0.0], rgba=[0.02, 0.02, 0.03, 1], **visual)
    add_rotors(s)
    s.option.timestep = DT
    return s


def _fit_launcher(body) -> None:
    """The launcher deck's 5 g on the body, which is Menagerie's airframe and the other decks at the body origin: the
    two masses' centre and their inertia about it (each mass's own, moved there by the parallel-axis rule; both
    centres lie on the body's z axis, so the inertia stays diagonal), and the deck and its barrel drawn."""
    m0, ml, zl = body.mass, MASS_LAUNCHER, LAUNCHER_AT[2]
    zc = ml * zl / (m0 + ml)
    a, b, c = LAUNCHER_SIZE
    own = (ml / 12 * (b * b + c * c), ml / 12 * (a * a + c * c), ml / 12 * (a * a + b * b))
    shift = (m0 * zc * zc + ml * (zl - zc) ** 2,) * 2 + (0.0,)
    body.inertia = [i0 + i1 + d for i0, i1, d in zip(body.inertia, own, shift)]
    body.mass = m0 + ml
    body.ipos = [0.0, 0.0, zc]
    visual = dict(contype=0, conaffinity=0, mass=0)
    body.add_geom(name="launcher", type=mujoco.mjtGeom.mjGEOM_BOX, size=[x / 2 for x in LAUNCHER_SIZE],
                  pos=list(LAUNCHER_AT), rgba=[0.25, 0.22, 0.2, 1], **visual)
    length = LAUNCHER_SIZE[0]
    body.add_geom(name="barrel", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.0035, length / 2],
                  pos=[MUZZLE[0] - length / 2, MUZZLE[1], MUZZLE[2]], quat=[0.7071068, 0.0, 0.7071068, 0.0],
                  rgba=[0.3, 0.3, 0.32, 1], **visual)


def _add_mass(body, m: float, at: tuple[float, float, float], own: tuple[float, float, float]) -> None:
    """A mass `m` at body point `at` (on the body's z axis, as every added mass is, so the inertia stays diagonal),
    with its own inertia `own` about its centre: the body's mass, its centre of mass and its inertia about the new
    centre (the parallel-axis rule)."""
    m0, c0 = body.mass, np.array(body.ipos, float)
    za = np.asarray(at, float)
    if abs(za[0]) > 1e-12 or abs(za[1]) > 1e-12 or abs(c0[0]) > 1e-12 or abs(c0[1]) > 1e-12:
        raise ValueError("an added mass sits on the body's z axis")
    zc = (m0 * c0[2] + m * za[2]) / (m0 + m)
    shift = (m0 * (c0[2] - zc) ** 2 + m * (za[2] - zc) ** 2,) * 2 + (0.0,)
    body.inertia = [i0 + i1 + d for i0, i1, d in zip(body.inertia, own, shift)]
    body.mass = m0 + m
    body.ipos = [0.0, 0.0, zc]


def _fit_marker(spec: mujoco.MjSpec, body) -> None:
    """The marker on the body (MASS_MARKER's text): the shell, a thin sphere's inertia (2/3 m r^2), and the mast, a
    thin rod's (m l^2 / 12 across it), both added at their centres; the sphere and the mast drawn, colliding with
    nothing, the sphere glowing (MARKER_EMISSION)."""
    r = MARKER_DIAMETER / 2
    zs = MARKER_AT[2]
    shell = 2.0 / 3.0 * MASS_MARKER_SHELL * r * r
    _add_mass(body, MASS_MARKER_SHELL, MARKER_AT, (shell, shell, shell))
    length = zs - r - MAST_FOOT_Z
    zm = MAST_FOOT_Z + length / 2
    rod = MASS_MARKER_MAST * length * length / 12.0
    _add_mass(body, MASS_MARKER_MAST, (0.0, 0.0, zm), (rod, rod, 0.0))
    visual = dict(contype=0, conaffinity=0, mass=0)
    glow = spec.add_material(name="marker_glow", rgba=list(MARKER_RGBA), emission=MARKER_EMISSION)
    body.add_geom(name="marker", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], pos=list(MARKER_AT),
                  material=glow.name, **visual)
    body.add_geom(name="marker_mast", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.001, length / 2],
                  pos=[0.0, 0.0, zm], rgba=[0.08, 0.08, 0.09, 1], **visual)


@dataclass
class Truth:
    """The drone's true state at a tick, as the sensors see it."""
    pos: np.ndarray  # the body origin, world frame
    R: np.ndarray  # body to world
    omega: np.ndarray  # body rate, body frame (rad/s)
    v_w: np.ndarray  # velocity, world frame
    spec_force: np.ndarray  # an ideal accelerometer's reading, body frame (m/s^2)


AT_REST = Truth(np.array([0.0, 0.0, FOOT]), np.eye(3), np.zeros(3), np.zeros(3), np.array([0.0, 0.0, G]))


class Readout:
    """One drone's sensors as its firmware's chips take them (see the module's text). `around`: what the rangers and
    the Flow deck look at (`Rangers` over MuJoCo's world), with the same generator `rng`. `newest` is the last tick's
    readings and `answers` each ranger's last answer, which the run's record keeps."""

    def __init__(self, rng, around, outdoors: bool = False):
        self.around = around
        self.imu, self.baro, self.flow = ChipImu(rng), Baro(rng), FlowDeck(rng, outdoors)
        self.offset = [OFFSET_SD_M * float(rng.standard_normal()) for _ in range(VL53_COUNT)]
        self.rays = [(np.array(VL53[i][0][0]), cone(VL53[i][0][1]), VL53[i][1]) for i in range(VL53_COUNT)]
        self.shutter = round(SHUTTER_LIT / self.flow.light)
        self.pressure = 0.0
        self.tracking = False
        self.seeing_floor = True
        self.h = 1.0
        self.r22 = 1.0
        self.newest: Readings | None = None  # the newest tick's, for the run's record (rtb/record/senses.py)
        self.answers: dict[int, tuple[float, float, float, float, int]] = {}  # each VL53L1x's newest, by chip

    def readings(self, n: int, truth: Truth, due: int, vbat: float, thrust_share: float) -> Readings:
        """GO(n)'s readings: `due` is DONE(n - 1)'s VL53L1x mask, `thrust_share` the thrust as a share of hover."""
        R, omega = truth.R, truth.omega
        gyro, acc = self.imu.sample(DT, omega, truth.spec_force, thrust_share)
        if n % BARO_TICKS == 0:
            self.pressure = pressure_pa(self.baro.read(BARO_TICKS * DT, float(truth.pos[2]) - FOOT, thrust_share))
        flow = self.flow
        w, r = omega, flow.lever  # the sensor's own velocity, body frame: v + w x r (np.cross is slow on 3-vectors)
        v_cam = R.T @ truth.v_w + np.array([w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2],
                                           w[0] * r[1] - w[1] * r[0]])
        if n % FLOW_TICKS == 0:  # the PMW3901 looks at the surface below and tracks it, or not, for 10 ms
            dist, surface = self.around.surface_below(truth.pos + R @ flow.lever, -R[:, 2])
            self.r22 = float(R[2, 2])
            self.h = min(max(dist * self.r22, 1e-3), 100.0)
            flow.look(surface, self.h, self.r22, abs(float(omega[2])))
            self.seeing_floor = self.r22 > TILT_MIN
            self.tracking = flow.window(v_cam, omega, self.seeing_floor)
        if self.tracking:
            cx, cy = flow.counts(DT, v_cam, omega, self.r22, self.h, self.seeing_floor)
            counts = (-cy, -cx)  # the chip's own axes: flowdeck_v1v2.c takes x = -deltaY, y = -deltaX
            squal = max(1, min(255, round(flow.squal)))
        else:
            counts, squal = (0.0, 0.0), 0  # it tracks nothing: no motion this window
        vl53 = {}
        for i in range(VL53_COUNT):
            if due >> i & 1:
                origin, rays, mode = self.rays[i]
                vl53[i] = self.around.answer(truth.pos + R @ origin, rays @ R.T, mode, self.offset[i])
        self.answers.update(vl53)
        self.newest = Readings(specific_force=tuple(float(x) for x in acc), angular_rate=tuple(float(x) for x in gyro),
                               pressure_pa=self.pressure, temperature_c=BARO_TEMPERATURE_C, vbat_v=vbat,
                               flow_counts=counts, squal=squal, shutter=self.shutter, vl53=vl53)
        return self.newest


def truth_of(data: mujoco.MjData, root: int, joint_vel: int, acc_adr: slice) -> Truth:
    """The drone's truth from MuJoCo: `joint_vel` is its free joint's qvel address (its angular velocity is in the
    body frame there), `acc_adr` its accelerometer's sensordata (computed in the last step)."""
    return Truth(data.xpos[root].copy(), data.xmat[root].reshape(3, 3).copy(),
                 data.qvel[joint_vel + 3:joint_vel + 6].copy(), data.qvel[joint_vel:joint_vel + 3].copy(),
                 data.sensordata[acc_adr].copy())
