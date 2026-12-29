"""The control loop of the Stretch 3's four stepper boards (arm, lift and two wheels), run in the physics.

RTB's own, from what Hello Robot's firmware does (2bb6b015, protocol p5), in its order (`Board.cycle`). Angles are the
motor's, in degrees, as `stretch_body`'s gains are; efforts are ticks. The loop runs every millisecond.
- In sync mode a command waits for a pulse on the sync line, but for one into `SAFETY`.
- The runstop, and the wheels' watchdog after a second with no velocity, force `SAFETY`: only the lift then holds.
- A guarded contact, the effort beyond a command's threshold for 50 ms, forces `SAFETY` until the next command.

A stepper's holding torque (Hello Robot's figure) is with both windings at the rated current, so it is divided by root
two: 50 N an amp at the lift, 46 at the arm, 24 at a wheel's rim (an older `stretch_body` has 75, 56 and 21). Not
modelled: its fall with speed, detents, heating, and the board's trace, load test and encoder calibration."""

from __future__ import annotations

import math
import struct
from collections import namedtuple
from dataclasses import dataclass

from .ports import (ACTIVE, ALL, BOARD_ON_US, COMMAND, GAINS, IDLE, LIMITS, MOTORS, NEW_SEGMENT, NEXT_SEGMENT, ORDERS,
                    RESET_TRAJECTORY, RUNSTOP_LINE, SYNC, TRIGGER, WAITING)

CYCLE_S, CYCLES_A_STEP = 1e-3, 2
STEP_S = CYCLE_S * CYCLES_A_STEP
TICKS_PER_A, MOST_A = 57.95, 4.4  # 255 ticks at the most
DEG, RAD = 180.0 / math.pi, math.pi / 180.0

SAFETY, FREEWHEEL, HOLD, POSITION, VELOCITY, TO_POSITION, AT_SPEED, CURRENT, BY_INCREMENT, TRAJECTORY = range(10)
DRIVEN_DEG_S = 60.0  # a motor on its way somewhere: 1.4 cm/s at a wheel. Closing on where it already is is slower
_GUARDED = frozenset({POSITION, VELOCITY, TO_POSITION, AT_SPEED, BY_INCREMENT, TRAJECTORY})

Gains = namedtuple("Gains", "p i d lpf i_most vp vi vd vlpf vi_most behind most_pos most_neg advance near_deg near_deg_s "
                            "speed_lpf effort_lpf safety_stiffness safety_amps config voltage_lpf")
_GAINS = struct.Struct("<20fBf")
SAFE_HOLD, RUNSTOPS, SYNCS, GUARDS, FLIP_ENCODER, FLIP_EFFORT, WATCHDOG = 1, 2, 4, 8, 16, 32, 64  # its config's bits
Command = namedtuple("Command", "mode x v a stiffness amps contact_pos contact_neg increment")
_COMMAND = struct.Struct("<B7fB")
_SEGMENT, _LIMITS, _TRIGGER = struct.Struct("<7fB"), struct.Struct("<2f"), struct.Struct("<If")
MARK, RESTART, UNCALIBRATE, CALIBRATED, MARK_ON_CONTACT = 1, 2, 16, 32, 64  # a trigger's bits

LIFT_AMPS = 1.0  # what holds the lift and arm up: this robot's calibration (`i_feedforward`, config/user_params.yaml)
RUNSTOP_MS, GUARD_MS, WATCHDOG_MS, MOVED_MS = 80, 50, 1000, 250
STIFFNESS_SLEW = 0.1  # a millisecond

# the diagnostic bits of a status
_CALIBRATED, _RUNSTOP, _NEAR, _NEAR_SPEED, _MOVING, _AT_LIMIT, _SPEEDING, _GOING, _ENCODER = 1, 2, 4, 8, 16, 32, 64, 128, 256
_IN_CONTACT, _WAITS, _RUNS, _RUN_WAITS, _SYNCED = 512, 2048, 4096, 8192, 16384


@dataclass(frozen=True)
class Motor:
    """N·m an amp, the joint's metres (a wheel's radians) for one radian of the motor, and which way it faces."""

    nm_per_a: float
    ratio: float
    mount: int


def _nm_per_a(holding_nm: float, rated_a: float = 2.8) -> float:
    return holding_nm / math.sqrt(2.0) / rated_a


_ARM = 0.0167 * 10 / 3.875 / (2.0 * math.pi)  # a chain of 10 teeth, 3.875:1 (stretch_body's `arm`)
_LIFT = 0.005 * 12 / (2.0 * math.pi)  # a belt's pinion of 12 teeth (its `lift`)
MOTOR = {"arm": Motor(_nm_per_a(1.26), _ARM, 1), "lift": Motor(_nm_per_a(1.9), _LIFT, -1),
         "left_wheel": Motor(_nm_per_a(1.26), 1.0 / 3.875, -1), "right_wheel": Motor(_nm_per_a(1.26), 1.0 / 3.875, 1)}
# config and safety amps, from each board's flash: all it needs in `SAFETY`, before `stretch_body` sends them again
_REVERSED = FLIP_ENCODER | FLIP_EFFORT
FLASH = {"arm": (RUNSTOPS | SYNCS | GUARDS, 0.0), "lift": (SAFE_HOLD | RUNSTOPS | SYNCS | GUARDS | _REVERSED, LIFT_AMPS),
         "left_wheel": (RUNSTOPS | SYNCS | WATCHDOG | _REVERSED, 0.0), "right_wheel": (RUNSTOPS | SYNCS | WATCHDOG, 0.0)}


class Ramp:
    """The velocity generator: a speed ramped to the one asked for, and the position it leads to."""

    def __init__(self):
        self.at = self.speed = self.acceleration = 0.0
        self.behind = 0.0  # the most the motor may be behind before `at` waits for it
        self.speeding = False

    def start(self, at: float, speed: float) -> None:
        self.at, self.speed = at, speed

    def step(self, asked: float, now: float) -> float:
        most = self.acceleration * CYCLE_S
        self.speed = min(asked, self.speed + most) if self.speed < asked else max(asked, self.speed - most)
        if abs(now - self.at) < self.behind:
            self.at += self.speed * CYCLE_S
        self.speeding = self.speed != asked
        return self.at


class Trapezoid:
    """The motion generator: to a position by the greatest speed and acceleration, from its place and speed."""

    def __init__(self):
        self.at = self.speed = 0.0
        self.top = self.acceleration = 0.0
        self.goal: float | None = None
        self.parts: list[tuple[float, float]] = []  # what is left of the plan: (seconds, acceleration)
        self.speeding = False

    def start(self, at: float, speed: float) -> None:
        self.at, self.speed, self.goal = at, speed, None

    def limits(self, top: float, acceleration: float) -> None:
        self.top, self.acceleration, self.goal = top, acceleration, None

    def step(self, goal: float) -> float:
        if goal != self.goal:
            self.goal = goal
            self._plan(goal)
        left = CYCLE_S
        while self.parts:
            seconds, a = self.parts[0]
            t = min(left, seconds)
            self.at += t * (self.speed + a * t / 2.0)
            self.speed += a * t
            left -= t
            self.speeding = a != 0.0
            if t < seconds:
                self.parts[0] = (seconds - t, a)
                return self.at
            self.parts.pop(0)
        self.at, self.speed, self.speeding = goal, 0.0, False
        return self.at

    def _plan(self, goal: float) -> None:
        """To a cruise, along it, and to rest at `goal`, braking first if it goes the wrong way or too fast to stop."""
        a, top, v = self.acceleration, self.top, self.speed
        self.parts = []
        if a <= 0.0 or top <= 0.0:
            return
        d = goal - self.at
        rest = v * abs(v) / (2.0 * a)  # where braking at once would take it
        way = math.copysign(1.0, d - rest)
        cruise = way * top
        up = cruise - v
        along = d - (cruise * cruise - v * v) / (2.0 * a) * (math.copysign(1.0, up) if up else 1.0) - cruise * top / (2.0 * a)
        if along * way < 0.0:  # no room for the cruise
            cruise = way * math.sqrt(max(0.0, way * a * d + v * v / 2.0))
            up, along = cruise - v, 0.0
        for seconds, rate in ((abs(up) / a, math.copysign(a, up)), (along / cruise if along else 0.0, 0.0),
                              (abs(cruise) / a, -math.copysign(a, cruise))):
            if seconds > 0.0:
                self.parts.append((seconds, rate))


class Board:
    """`zero` is the encoder's angle at the joint's zero."""

    def __init__(self, motor: Motor, flash: tuple[int, float], position: float):
        self.motor, self.ramp = motor, Ramp()
        self.gains = Gains(*(0.0,) * 22)._replace(most_pos=MOST_A, most_neg=-MOST_A, config=flash[0], safety_amps=flash[1])
        self._new_gains(self.gains)
        self.command = self.asked = Command(SAFETY, *(0.0,) * 7, 0)
        self.new_command = self.new_gains = False
        self.trigger = 0
        self.marked = 0.0  # what a trigger says the position is
        self.limits: tuple[float, float] | None = None
        self.pulses = self.pulses_seen = 0
        self.line, self.line_ms = False, 0
        self.stopped = True  # as it boots, until it sees the runstop's line low
        self.encoder = 0.0
        self.zero = 0.0
        self.position = position / motor.ratio * DEG  # degrees, as `hold` and the rest
        self.placed = False
        self.speed = self.speed_told = 0.0
        self.hold = self.traced = self.position
        self.hold_ms = 0  # cycles left in which new gains take the hold's position again
        self.calibrated = True  # its owner homed it
        self.stiffness = 0.0
        self.integral = self.derivative = self.error = 0.0
        self.effort = 0.0
        self.over_ms = self.contacts = 0
        self.contact = self.mark_waits = False
        self.watchdog = WATCHDOG_MS
        self.target = 0.0  # of a move by an increment
        self.trapezoid = Trapezoid()
        self.run, self.run_waits = IDLE, False
        self.segment = self.next_segment = self.loaded = None
        self.run_s = self.run_at = 0.0
        self.run_id = 0
        self.history = [self.position] * MOVED_MS
        self.moving = False
        self.cycles = self.taken = 0
        self.diag = 0

    @property
    def driven(self) -> bool:
        """Whether an order has it moving, or could: not where it only holds, however it is pushed."""
        mode = self.command.mode
        speed = (self.ramp.speed if mode in (VELOCITY, AT_SPEED)
                 else self.trapezoid.speed if mode in (TO_POSITION, BY_INCREMENT, TRAJECTORY) else 0.0)
        return abs(speed) > DRIVEN_DEG_S or mode in (POSITION, CURRENT)

    def full(self, kind: int) -> bool:
        """Whether an order of this kind must wait, since the loop hasn't taken the last."""
        return (self.new_command if kind == COMMAND else self.new_gains if kind == GAINS else self.trigger != 0
                if kind == TRIGGER else self.loaded is not None if kind in (NEXT_SEGMENT, NEW_SEGMENT) else False)

    def order(self, kind: int, payload: bytes) -> None:
        if kind == SYNC:
            self.pulses += 1
            return
        if kind == RUNSTOP_LINE:
            self.line = payload != b"\0"
            return
        self.taken += 1
        if kind == COMMAND:
            self.asked, self.new_command = Command._make(_COMMAND.unpack(payload)), True
        elif kind == GAINS:
            self.gains, self.new_gains = Gains._make(_GAINS.unpack(payload)), True
        elif kind == TRIGGER:
            self.trigger, self.marked = _TRIGGER.unpack(payload)
        elif kind == LIMITS:
            self.limits = tuple(x * DEG for x in _LIMITS.unpack(payload))
        elif kind == RESET_TRAJECTORY:
            self.traced = self.position
            self._end_run()
        elif kind == NEW_SEGMENT:
            self.loaded, self.run_waits = (True, _SEGMENT.unpack(payload)), self.syncs
        elif self.run == ACTIVE and payload[-1] == self.segment[7] + 1:  # any other is dropped, though the board says it took it
            self.loaded = (False, _SEGMENT.unpack(payload))

    def cycle(self, shaft: float) -> float:
        """One millisecond with the shaft at `shaft` radians: the motor's current (A), positive as the shaft counts."""
        g = self.gains
        self._runstop_line()
        self._run_step()
        if self.new_gains:
            self.new_gains, self.hold_ms = False, 10
            self._new_gains(g)
        self._sense(shaft)
        if self.hold_ms:
            self.hold, self.hold_ms = self.position, self.hold_ms - 1
        mode = self.command.mode
        if self.stopped and self.runstops or self.watches and self.watchdog == 0:
            self.asked = self.asked._replace(mode=SAFETY)
            self.command = self.command._replace(mode=SAFETY)
        waits = self.syncs and (self.new_command and self.pulses == self.pulses_seen or self.run == WAITING)
        if self.new_command and (not self.syncs or self.pulses != self.pulses_seen or self.asked.mode == SAFETY):
            waits = False
            self._take(mode)
        c = self.command
        self.watchdog = max(0, self.watchdog - 1) if c.mode in (VELOCITY, AT_SPEED) else WATCHDOG_MS
        want = g.safety_stiffness if c.mode == SAFETY else c.stiffness
        self.stiffness = (min(want, self.stiffness + STIFFNESS_SLEW) if want > self.stiffness
                          else max(want, self.stiffness - STIFFNESS_SLEW))
        if self.trigger & RESTART:
            self.trapezoid.start(self.position, self.speed)
            self.ramp.start(self.position, self.speed)
        self.trigger = 0
        near = self._law(c, g)
        most = (g.most_pos if self.effort_asked > 0.0 else g.most_neg) * TICKS_PER_A
        effort = self.effort_asked
        if abs(effort) > abs(most):
            effort, near = most, near | _AT_LIMIT
        self.effort = self.effort_a * self.effort + (1.0 - self.effort_a) * effort
        self._guard(c)
        self._diagnose(near, waits)
        self.cycles = (self.cycles + 1) & 0xFFFF
        return (-1.0 if g.config & FLIP_EFFORT else 1.0) * effort / TICKS_PER_A

    def _runstop_line(self) -> None:
        if self.line:
            self.line_ms = min(self.line_ms + 1, RUNSTOP_MS)
            if self.line_ms == RUNSTOP_MS:
                self.stopped = True
        else:
            self.stopped, self.line_ms = False, 0

    def _new_gains(self, g: Gains) -> None:
        self.holds, self.runstops, self.syncs, self.guards, self.flips, self.watches = (
            bool(int(g.config) & bit) for bit in (SAFE_HOLD, RUNSTOPS, SYNCS, GUARDS, FLIP_ENCODER, WATCHDOG))
        self.d_a, self.speed_a, self.told_a, self.effort_a = (
            math.exp(-2.0 * math.pi * f * CYCLE_S) for f in (g.lpf, g.vlpf, g.speed_lpf, g.effort_lpf))
        self.ramp.behind = abs(g.behind)

    def _sense(self, shaft: float) -> None:
        self.encoder = shaft * DEG
        if not self.placed:  # its count was marked before the episode, where the joint is
            self.zero = self.encoder - (-self.position if self.flips else self.position)
            self.placed = True
        before = self.position
        if self.trigger & MARK_ON_CONTACT:
            self.mark_waits, self.mark_at = True, self.marked
        marks_contact = self.mark_waits and self.contact
        if self.trigger & MARK or marks_contact:
            self.hold = before = (self.mark_at if marks_contact else self.marked) * DEG
            if marks_contact:
                self.mark_waits = False
            self.zero = self.encoder - (-self.hold if self.flips else self.hold)
            self.speed = self.speed_told = 0.0
            self.trapezoid.start(self.hold, 0.0)
        if self.trigger & UNCALIBRATE:
            self.calibrated = False
        if self.trigger & CALIBRATED:
            self.calibrated = True
        self.position = -(self.encoder - self.zero) if self.flips else self.encoder - self.zero
        self.moved = self.position - before
        self.speed = self.speed_a * self.speed + (1.0 - self.speed_a) * self.moved / CYCLE_S
        self.speed_told = self.told_a * self.speed_told + (1.0 - self.told_a) * self.moved / CYCLE_S

    def _take(self, mode_before: int) -> None:
        asked, was = self.asked, self.command
        self.new_command = self.run_waits = self.contact = False
        self.pulses_seen, self.watchdog = self.pulses, WATCHDOG_MS
        x = asked.x
        if asked.mode == BY_INCREMENT and asked.increment != was.increment:
            self.target, x = self.position + asked.x * DEG, was.x
        self.command = asked._replace(x=x)
        self.push, self.pull = abs(asked.contact_pos) * TICKS_PER_A, -abs(asked.contact_neg) * TICKS_PER_A
        speeds, moves = asked.mode in (VELOCITY, AT_SPEED), asked.mode in (TO_POSITION, BY_INCREMENT, TRAJECTORY)
        changed = asked.mode != mode_before
        if changed:
            if asked.mode in (SAFETY, HOLD):
                self.hold = self.position
            elif speeds:
                self.ramp.start(self.position, self.speed)
            elif moves:
                self.trapezoid.start(self.position, self.speed)
            if asked.mode == TRAJECTORY:
                self.traced = self.position
        if speeds:
            self.ramp.acceleration = abs(asked.a) * DEG
        if moves and (changed or (asked.v, asked.a) != (was.v, was.a)):
            self.trapezoid.limits(abs(asked.v) * DEG, abs(asked.a) * DEG)

    push = pull = 0.0  # ticks: the command's contact thresholds

    def _law(self, c: Command, g: Gains) -> int:
        """The effort the mode asks for (`effort_asked`), and the status bits about its target."""
        mode, at = c.mode, self.position
        if mode == FREEWHEEL or mode == CURRENT or mode == SAFETY and not self.holds:
            self.error = 0.0
            self.effort_asked = c.amps * TICKS_PER_A if mode == CURRENT else 0.0
            return 0
        if mode == VELOCITY:
            before, self.error = self.error, 0.0
            self.ramp.step(c.v * DEG, at)
            self.error = self.ramp.speed - self.speed
            self._integrate(g.vi * self.error, g.vi_most)
            self.effort_asked = (g.vp * self.error + self.integral - g.vd * (self.error - before)) * self.stiffness
            return _NEAR_SPEED * (abs(self.error) < g.near_deg_s) | _SPEEDING * self.ramp.speeding | _GOING * (self.ramp.speed != 0.0)
        said = 0
        if mode == SAFETY or mode == HOLD:
            goal = to = self.hold
        elif mode == POSITION:
            goal = to = self._within(c.x * DEG) if self.calibrated else c.x * DEG
        elif mode == AT_SPEED:
            goal, to = self.ramp.step(c.v * DEG, at), math.inf
            said = _NEAR_SPEED * (abs(c.v * DEG - self.speed) < g.near_deg_s)
            said |= _SPEEDING * self.ramp.speeding | _GOING * (self.ramp.speed != 0.0)
        else:
            goal, to = self._to_target(c)
            said = _SPEEDING * self.trapezoid.speeding | _GOING * (self.trapezoid.speed != 0.0)
        self.error = goal - at
        self._integrate(g.i * self.error, g.i_most)
        self.derivative = self.d_a * self.derivative - (1.0 - self.d_a) * g.d * self.moved
        effort = g.p * self.error + self.integral + self.derivative
        stiffness, amps = (g.safety_stiffness, g.safety_amps) if mode == SAFETY else (self.stiffness, c.amps)
        self.effort_asked = effort * stiffness + amps * TICKS_PER_A
        return said | _NEAR * (abs(to - at) < g.near_deg)

    effort_asked = moved = mark_at = 0.0

    def _to_target(self, c: Command) -> tuple[float, float]:
        """Where a move through the motion generator has got to, and where it goes."""
        if c.mode == BY_INCREMENT:
            if self.calibrated:
                self.target = self._within(self.target)
            to = goal = self.target
        elif c.mode == TO_POSITION:
            to = goal = self._within(c.x * DEG)
        else:
            to, goal = c.x * DEG, self._within(self.run_at * DEG)
        if self.stiffness == 0.0:  # it floats, and the generator with it
            self.trapezoid.start(self.position, self.speed)
            return self.position, to
        if c.mode == TRAJECTORY:
            if self.run != ACTIVE:
                return self.traced, to
            self.traced = self.position
        return self.trapezoid.step(goal), to

    def _within(self, x: float) -> float:
        return x if self.limits is None else min(max(x, self.limits[0]), self.limits[1])

    def _integrate(self, more: float, most: float) -> None:
        self.integral = max(-most, min(most, self.integral + more))

    def _guard(self, c: Command) -> None:
        if not self.guards:
            self.contact, self.contacts, self.over_ms = False, 0, 0
        elif self.pull <= self.effort <= self.push:
            self.over_ms = 0
        else:
            self.over_ms += 1
            if self.over_ms > GUARD_MS:
                self.contacts += 1
                if not self.contact and c.mode in _GUARDED:
                    self.contact, self.hold = True, self.position
                    if c.mode == TRAJECTORY:
                        self._end_run()
                    self.command = c._replace(mode=SAFETY)

    def _end_run(self) -> None:
        self.run, self.run_waits, self.run_id = IDLE, False, 0
        self.segment = self.next_segment = self.loaded = None
        self.run_s = self.run_at = 0.0

    def _run_step(self) -> None:
        if self.loaded is not None:
            starts, segment = self.loaded
            self.loaded = None
            if starts:
                self.segment = segment
            else:
                self.next_segment = segment if segment[0] > 0.0 else None  # one of no length ends the trajectory
        if self.run == IDLE:
            self.run_id = 0
            if self.segment is None:
                return
            self.run, self.run_s = WAITING if self.run_waits else ACTIVE, 0.0
        if self.run == WAITING:
            self.run_id = 1
            if self.run_waits:
                return
            self.run = ACTIVE
        t, (lasts, a0, a1, a2, a3, a4, a5, self.run_id) = self.run_s, self.segment
        self.run_at = a0 + t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))
        if t < lasts:
            self.run_s = min(lasts, t + CYCLE_S)
        elif self.next_segment is not None:
            self.segment, self.next_segment, self.run_s = self.next_segment, None, 0.0
        else:
            self.run, self.segment, self.run_id = IDLE, None, 0

    def _diagnose(self, said: int, waits: bool) -> None:
        i = self.cycles % MOVED_MS
        moving = abs(self.position - self.history[i]) * (1000 / MOVED_MS) > self.gains.near_deg_s
        self.history[i] = self.position
        self.diag = (said | _CALIBRATED * self.calibrated | _RUNSTOP * (self.stopped and self.runstops) | _MOVING * moving
                     | _ENCODER | _IN_CONTACT * self.contact | _WAITS * bool(waits) | _RUNS * (self.run == ACTIVE)
                     | _RUN_WAITS * (self.run == WAITING) | _SYNCED * self.syncs)

    def status(self, t_us: int, volts: float) -> tuple:
        return (self.command.mode, self.effort, self.position * RAD, self.speed_told * RAD, self.error * RAD, self.diag,
                BOARD_ON_US + t_us, 0.0, self.contacts & 0xFFFFFFFF, self.run_at, self.run_id, (volts + 0.3) * 1024.0 / 20.0,
                self.taken, self.cycles, self.run)


class Boards:

    def __init__(self, tables, positions: dict[str, float]):
        self.orders = tables.stream(ORDERS)
        self.samples = [tables.sample(m) for m in MOTORS]
        self.boards = {m: Board(MOTOR[m], FLASH[m], positions[m]) for m in MOTORS}
        self.shafts = {m: 0.0 for m in MOTORS}
        self.waiting: bytes | None = None  # an order whose board hasn't taken the last of its kind
        for m in MOTORS:
            self.shafts[m] = positions[m] / MOTOR[m].ratio * MOTOR[m].mount

    def step(self, t_ns: int, joints: dict[str, float], volts: float) -> dict[str, float]:
        """Two cycles of each board to `t_ns`, with the joints at `joints` (m, rad): the forces (N, N·m)."""
        forces = dict.fromkeys(MOTORS, 0.0)
        shafts = {m: joints[m] / MOTOR[m].ratio * MOTOR[m].mount for m in MOTORS}
        for k in range(1, CYCLES_A_STEP + 1):
            self._take_orders()
            for m, board in self.boards.items():
                before = self.shafts[m]
                forces[m] += board.cycle(before + (shafts[m] - before) * k / CYCLES_A_STEP)
        self.shafts = shafts
        for m, sample in zip(MOTORS, self.samples):
            motor = MOTOR[m]
            sample.write(*self.boards[m].status(t_ns // 1000, volts))
            forces[m] *= motor.nm_per_a * motor.mount / motor.ratio / CYCLES_A_STEP
        return forces

    def _take_orders(self) -> None:
        """In turn, up to one that its board has no room for until its next cycle."""
        while (record := self.waiting or self.orders.take()) is not None:
            to, kind, payload = record[0], record[1], record[2:]
            boards = self.boards.values() if to == ALL else (self.boards[MOTORS[to]],)
            if to != ALL and self.boards[MOTORS[to]].full(kind):
                self.waiting = record
                return
            self.waiting = None
            for board in boards:
                board.order(kind, payload)
