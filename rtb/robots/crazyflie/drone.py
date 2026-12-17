"""One Crazyflie 2.1+ in the loop, a 1 ms tick at a time: its sensors, its firmware, its radio, its motors and its battery, composed once, for the bench
(rtb/robots/crazyflie/bench.py) and the kit (rtb/robots/crazyflie/kit.py). Physics is the world's: each tick the drone
takes its truth at n and gives back its rotors' thrust for [n, n + 1), which the world applies and steps.

**On the clock owner** (rtb/hosts/clock.py, the design's PR C). The drone is a tick participant, alone on its clock: its
owner, the kit or the bench, makes a `ClockGroup` whose step is a tick (STEP_NS), adds the drone with `add_tick` and
starts it; then, for each tick, it sets `truth` (the drone at n), advances the group one step (`advance(drone.n)`: tick
n is the group's step n, from power-on) and applies `thrust`. A paced group paces each tick before it
(`ClockGroup.pace`: over the wire). The radio is the world's (rtb/robots/crazyflie/radio.py), not a link of the group's,
so a tick sends nothing the group carries.

`tick`, tick n, in this order:
1. what the link's client sent since the last tick, once the group has paced it (`listen`: the kit's wire);
2. the readings at n (rtb/robots/crazyflie/plant.py's `Readout`), with DONE(n - 1)'s VL53L1x due mask, the battery's
   voltage and the thrust's share of hover (the vibration), and the launcher deck's switches when it carries one;
3. the uplink the radio sends this tick (none while no link is open);
4. the board: GO(n) and DONE(n) (rtb/robots/crazyflie/firmware.py's `Board`, or one of its replays);
5. the ACK down through the radio, and what came down to the link's client (`deliver`);
6. the motors from DONE(n)'s duty and the battery's voltage, then the battery from their thrust: `thrust`;
7. the launcher's mechanism from DONE(n)'s cam motor (rtb/robots/crazyflie/launcher.py): `trip`, the hammer's trip in
   this tick or None, for its owner to fire. `begin` is steps 1 to 3 and GO(n) sent, `end` the wait for DONE(n) and
   steps 5 to 7 (`ClockGroup.begin` and `finish`), so a world of two drones runs both firmwares at once
   (rtb/mujoco/plant.py's `step`).

**The link** is the world's Crazyradio (rtb/robots/crazyflie/radio.py) over one queue of CRTP packets to send (`out`:
RTB's own client's, or a solver's) and one receiver (`deliver`) for what comes down. It opens at power-on and polls
until the drone answers. `disconnect` closes it, as a cflib client does; `connect` opens a new one, with a new safelink
handshake: cflib opens a link only when its client asks, never on its own (after it reported the link lost, or closed
it). `hand_to` closes it and gives its two ends to another client (over the wire, RTB's client's to the solver's), with
what that client's `listen` brings up each tick.
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from rtb.hosts.clock import Stamped

from .firmware import Done, Fit
from .launcher import Launcher, Trip
from .plant import DT, Battery, Motors, Readout, Truth, mass
from .radio import Radio
from .sensing import G

STEP_NS = round(DT * 1e9)  # a tick: the step of the drone's clock


class Drone:
    """One drone (see the module's text). `board`: its firmware (a `Board`, `FirmwareReplay` or `MotorReplay`);
    `readout`: its sensors over what they look at; `out` and `deliver`: its link's two ends; `fit`: what it carries,
    which its board was made for too; `endless_battery`: a battery that does not run down, which is not the real
    robot's (rtb/robots/crazyflie/plant.py's `Battery`; the kit's robot option `battery: endless`); `used`: its
    battery's charge used at switch-on (physics calibrated's start charge, rtb/robots/crazyflie/plant.py's `Individual`; 0 is
    full)."""

    name = "crazyflie"
    links: frozenset[int] = frozenset()  # its radio is the world's, not a link of the group's

    def __init__(self, board, readout: Readout, out: deque[bytes], deliver: Callable[[bytes], None],
                 fit: Fit = Fit.STOCK, endless_battery: bool = False, used: float = 0.0):
        self.board, self.readout = board, readout
        self.endless_battery = endless_battery
        self.weight_n = mass(fit) * G
        self.launcher: Launcher | None = Launcher() if fit.launcher else None
        self.trip: Trip | None = None  # the last tick's trip of the launcher's hammer
        self.out, self.deliver = out, deliver
        self.listen: Callable[[], None] | None = None  # the client's, each tick: what it sent since the last, to `out`
        self.motors, self.battery = Motors(), Battery(used, endless=endless_battery)
        self.radio: Radio | None = Radio(out)  # None: the link is closed
        self.n = 0  # ticks stepped
        self.truth: Truth | None = None  # the drone at tick n, its owner's to set before each
        self.thrust: np.ndarray | None = None  # the last tick's: the rotors' thrust (N) for its physics step
        self.done: Done | None = None  # the last tick's outputs
        self.due = 0  # DONE(n - 1)'s VL53L1x chips finishing at n

    def tick(self, t0_ns: int, t1_ns: int, rx: Stamped) -> Stamped:
        """Tick n, the group's step over (t0_ns, t1_ns]: `truth` in, `thrust` out (see the module's text)."""
        self.begin(t0_ns, t1_ns, rx)
        return self.end()

    def begin(self, t0_ns: int, t1_ns: int, rx: Stamped) -> None:
        """`tick`'s first half, steps 1 to 3 and GO(n) sent: the firmware runs while the world does other work (the other
        drone's `begin`); `end` waits for DONE(n) and does the rest."""
        if t0_ns != self.n * STEP_NS:
            raise RuntimeError(f"the Crazyflie is at tick {self.n}, the group's step at {t0_ns} ns")
        if self.listen is not None:
            self.listen()
        radio = self.radio
        share = float(self.motors.thrust.sum()) / self.weight_n
        readings = self.readout.readings(self.n, self.truth, self.due, self.battery.voltage, share)
        if self.launcher is not None:
            readings.launcher = self.launcher.switches()
        self.board.send(readings, radio.uplink() if radio else None)

    def end(self) -> Stamped:
        """`tick`'s second half: DONE(n), then steps 5 to 7."""
        n, radio = self.n, self.radio
        done = self.board.receive()
        down = radio.downlink(n, done.ack) if radio else None
        if down is not None:
            self.deliver(down)
        self.due = done.vl53_due
        self.thrust = self.motors.step(DT, done.duty, self.battery.voltage)
        self.battery.step(DT, self.thrust)
        if self.launcher is not None:
            self.trip = self.launcher.step(DT, bool(done.launcher))
        self.done = done
        self.n += 1
        return {}

    def resupply(self) -> None:
        """A supply pad's service, between two ticks (rtb/mujoco/supply.py): the launcher loaded and its tank filled, and
        a fresh battery in place of the one it flew on (a hot swap, RTB's shortcut: a real one powers the drone off)."""
        if self.launcher is not None:
            self.launcher.reload()
        self.battery = Battery(endless=self.endless_battery)

    def disconnect(self) -> None:
        """The client closes its link, as cflib's does: the radio stops polling, and what was queued is dropped."""
        self.radio = None
        self.out.clear()

    def connect(self) -> None:
        """A new link, in place of any there, as cflib opens one when its client asks: it polls until the drone answers,
        then runs a new safelink handshake. It sends what is queued."""
        self.radio = Radio(self.out)

    def hand_to(self, out: deque[bytes], deliver: Callable[[bytes], None], listen: Callable[[], None]) -> None:
        """The client closes its link, and the link's two ends become another client's (the kit's, over the wire, to
        the solver's), whose own link `connect` opens when it asks, and whose `listen` brings up, each tick, what it
        sent since the last."""
        self.disconnect()
        self.out, self.deliver, self.listen = out, deliver, listen
