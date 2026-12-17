"""The launcher deck's mechanism, the world's side: a CO2 BB launcher, modelled
as if the drone's owner had built a very small airsoft launcher on Bitcraze's prototyping deck and wired it to the
firmware, a stated exception to "real products only". The firmware's side is Bitcraze's own
firmware with the deck's out-of-tree driver (firmware/crazyflie/launcher/), and the three pins between the two are
firmware/crazyflie/chips/launcher.c's. What the body carries (its mass, where it sits, the barrel) is
rtb/robots/crazyflie/plant.py's; the pellet's flight once it leaves the barrel is the world's (rtb/mujoco/pellets.py).

**The mechanism** (`Launcher`), stepped every 1 ms tick after the firmware's:
- a gearmotor turns a cam while the firmware holds IO1 high (DONE's `launcher`). One turn takes TURN_S. Its rest
  position, where the driver stops it, is the hammer cocked. At TRIP_AT of a turn the cam trips the hammer, which
  strikes the valve: one dose of CO2 goes behind the BB in the chamber, and the BB leaves (a shot). With no BB
  chambered the dose goes all the same (a dry trip). At the turn's end the cam has cocked the hammer again and the feed
  spring chambers the next BB from the magazine, if there is one;
- the two switches the firmware reads (GO's `launcher`): the hammer cocked (IO2) and a BB chambered (IO4);
- it starts loaded: ROUNDS BBs, one in the chamber, the hammer cocked; or empty (`unload`), as the hunt's drones start, with the hammer cocked and nothing to feed;
- a supply pad loads it (`reload`, the world's: rtb/mujoco/supply.py): the magazine filled to ROUNDS BBs in all, one
  chambered if the hammer is cocked, and the tank filled with warm gas. The cam comes to rest a little past where it
  started (the firmware stops the motor a tick after it reads the hammer cocked), so "cocked" is where the cam is,
  short of its trip or past the turn's end, not the turn's exact start.

**The tank and the chill** (`Tank`): one number, the tank's temperature. Boiling off a dose cools it by CHILL_C, and it
warms back towards the air's (AIR_C) with time constant WARM_TAU_S. The muzzle speed goes as the square root of the
tank's pressure, CO2's saturated vapour pressure at that temperature (`co2_pressure`, Span and Wagner's equation),
from MUZZLE_SPEED at the air's temperature: a fast burst slows. Nothing counts the gas left: the tank holds seven
doses (0.7 g at 0.10 g a shot), so the magazine runs out first.

**The muzzle speed** is 45 m/s, not the 120 of a CO2 pistol that the plan had: at 120 the drone does not hold its hover
through its own shot (`MUZZLE_SPEED` says how it was measured).

**A shot** (`Trip`): the dose's muzzle speed, whether a BB left, and the recoil it gives the drone (`recoil_ns`): the
BB's momentum and the gas's, the gas's taken as GAS_IMPULSE_NS at 120 m/s (GAS_AT_MPS) and in proportion to the
dose's speed.
The kit turns it into the world's `Shot` (rtb/robots/crazyflie/kit.py).

Estimates with no source (each RTB's): the cycle (TURN_S), where in it the hammer trips (TRIP_AT), the gas's momentum,
the chill per shot and the warming's time constant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# The BB: a 0.20 g, 5.95 mm plastic BB, the usual for a CO2 pistol (Wikipedia, "Airsoft pellets"), with the drag
# coefficient measured by radar for airsoft BBs (arXiv 1811.05797), in air at 20 degrees and sea level.
BB_MASS_KG = 0.20e-3
BB_DIAMETER_M = 5.95e-3
BB_DRAG_CD = 0.40
AIR_DENSITY = 1.204  # kg/m^3, at 20 degrees C and 101.325 kPa
BB_DRAG_PER_M = AIR_DENSITY * BB_DRAG_CD * math.pi * (BB_DIAMETER_M / 2) ** 2 / (2 * BB_MASS_KG)  # 1/m: a = -k |v| v
# The muzzle speed with a 0.20 g BB at the air's temperature. The plan's was 120 m/s, a CO2 pistol's (they are listed at
# 116 to 140, C1), but the 42.9 g drone cannot hold a hover through its own shot at that: the recoil (44 mN s, about
# 10 mm above its centre of mass) pitched it past 80 degrees and down to the floor from 1 m, and two seeds of three
# tumbled in the burst. Lowered to the fastest of the speeds tried at which
# one shot left the hover within 10 cm of its height on every seed, with no tumble, and the whole burst did too:
# 45 m/s, 0.20 J.
MUZZLE_SPEED = 45.0
GAS_IMPULSE_NS = 0.020  # N s at GAS_AT_MPS: 0.10 g of CO2 leaving at about 200 m/s (est., C1)
GAS_AT_MPS = 120.0  # the muzzle speed GAS_IMPULSE_NS is for; the gas's momentum goes in proportion to the speed
ROUNDS = 6  # the magazine, as the gas allows
TURN_S = 0.3  # one turn of the cam (est.): about three shots a second
TRIP_AT = 0.1  # where in a turn the hammer trips (est.): 30 ms after the motor starts
AIR_C = 20.0  # the air's temperature, and the tank's at rest
CHILL_C = 4.0  # a dose's boiling cools the tank by this much (est., from 17 J a dose and about 4 J/K of tank)
WARM_TAU_S = 20.0  # the tank warms back towards the air's with this time constant (est.: most of the way in a minute)
COCKED, CHAMBERED = 1, 2  # the switches' bits, as GO's launcher (crazyflie.firmware.LAUNCHER_*)
_EPS = 1e-9
_TRIPPED, _RECOCKED = TRIP_AT - _EPS, 1.0 - _EPS  # the cam's places at its trip and at the turn's end

# CO2's saturated vapour pressure (Span and Wagner, J. Phys. Chem. Ref. Data 25, 1509, 1996, eq. 3.13)
CO2_TC_K, CO2_PC_PA = 304.1282, 7.3773e6
CO2_A, CO2_T = (-7.0602087, 1.9391218, -1.6463597, -3.2995634), (1.0, 1.5, 2.0, 4.0)


def co2_pressure(t_c: float) -> float:
    """CO2's saturated vapour pressure (Pa) at t_c degrees C, below its critical point."""
    t = t_c + 273.15
    if t >= CO2_TC_K:
        raise ValueError(f"{t_c} degrees C is above CO2's critical point: the tank holds no liquid")
    tau = 1.0 - t / CO2_TC_K
    return CO2_PC_PA * math.exp(CO2_TC_K / t * sum(a * tau ** e for a, e in zip(CO2_A, CO2_T)))


class Tank:
    """The CO2 tank's temperature (degrees C), and the muzzle speed a dose gives at it."""

    def __init__(self):
        self.t_c = AIR_C

    def step(self, dt: float) -> None:
        self.t_c += (AIR_C - self.t_c) * (1.0 - math.exp(-dt / WARM_TAU_S))

    def speed(self) -> float:
        return MUZZLE_SPEED * math.sqrt(co2_pressure(self.t_c) / co2_pressure(AIR_C))

    def dose(self) -> float:
        """One dose let out: the muzzle speed it gives, and the tank cooled by its boiling."""
        v = self.speed()
        self.t_c -= CHILL_C
        return v


@dataclass(frozen=True)
class Trip:
    """The hammer tripped: one dose of gas at `speed` (m/s at the muzzle), with a BB in front of it or not."""
    speed: float
    bb: bool

    @property
    def recoil_ns(self) -> float:
        """The impulse on the drone, backwards along the barrel (N s): the BB's momentum and the gas's."""
        return (BB_MASS_KG * self.speed if self.bb else 0.0) + GAS_IMPULSE_NS * self.speed / GAS_AT_MPS


class Launcher:
    """The mechanism of one drone's launcher (see the module's text)."""

    def __init__(self):
        self.tank = Tank()
        self.phase = 0.0  # the cam's place in its turn, from 0 at rest
        self.chambered = True
        self.magazine = ROUNDS - 1  # the BBs left in the magazine, the chambered one apart

    @property
    def cocked(self) -> bool:
        return bool(self.switches() & COCKED)

    @property
    def rounds(self) -> int:
        """The BBs aboard: the magazine's and the chambered one."""
        return self.magazine + (1 if self.chambered else 0)

    def unload(self) -> None:
        """Nothing in the chamber or the magazine."""
        self.magazine, self.chambered = 0, False

    def reload(self) -> None:
        """A supply pad's load: ROUNDS BBs aboard, one chambered if the hammer is cocked (else the feed chambers it at
        the turn's end), and the tank's gas fresh at the air's temperature."""
        self.magazine = ROUNDS - (1 if self.chambered else 0)
        if not self.chambered and self.cocked:
            self.magazine -= 1
            self.chambered = True
        self.tank.t_c = AIR_C

    def switches(self) -> int:
        """The switches that are closed, as GO's launcher: the hammer cocked while the cam is short of its trip or past
        the turn's end, where it has cocked it again; a BB chambered."""
        return (0 if _TRIPPED <= self.phase < _RECOCKED else COCKED) | (CHAMBERED if self.chambered else 0)

    def step(self, dt: float, motor: bool) -> Trip | None:
        """One tick of `dt` with the cam's motor on or off: the trip in it, if any."""
        self.tank.step(dt)
        if not motor:
            return None
        before, self.phase = self.phase, self.phase + dt / TURN_S
        trip = None
        if before < _TRIPPED <= self.phase:  # (the ticks' sum of dt / TURN_S falls short by its last bits)
            trip = Trip(self.tank.dose(), self.chambered)
            self.chambered = False
        if self.phase >= _RECOCKED:
            self.phase = max(self.phase - 1.0, 0.0)
            if self.magazine and not self.chambered:
                self.magazine -= 1
                self.chambered = True
        return trip
