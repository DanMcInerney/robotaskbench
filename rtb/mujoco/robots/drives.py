"""The ways an imported robot moves, one class for each `locomotion.kind` (`DRIVES`), by its motors. A robot whose model
has none for it is pushed itself, by no more than its tyres could.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from ...core.materials import contact_pair, rolling_resistance
from .motors import within

G = 9.81
WHEELS = ("wheel", "drive", "tire")  # how a model names the motors of its wheels


class Order:
    verb = "hold"  # what the robot says it is doing

    def moves(self, t: float) -> bool:
        return False


@dataclass(frozen=True)
class Hold(Order):
    """On the ground stand still, in the air hover."""


@dataclass(frozen=True)
class Land(Order):
    verb = "land"


@dataclass(frozen=True)
class GoTo(Order):
    points: tuple[tuple[float, float, float], ...]  # to the last by way of the others
    yaw: float | None = None  # to turn to there
    reckoned: bool = False  # in the robot's own odometry, not the world
    verb = "move_to_point"

    def moves(self, t):
        return True


@dataclass(frozen=True)
class Speed(Order):
    ahead: float
    left: float
    up: float
    turn: float
    until: float
    verb = "move_by_speed"

    def moves(self, t):
        return t <= self.until and any((self.ahead, self.left, self.up, self.turn))


@dataclass(frozen=True)
class Steer(Order):
    speed: float
    angle: float
    until: float
    verb = "drive_ackermann"

    def moves(self, t):
        return t <= self.until and bool(self.speed or self.angle)


@dataclass(frozen=True)
class Raw(Order):
    """The solver turns every motor itself."""

    verb = "raw"

    def moves(self, t):
        return True


def bearing(robot, order: GoTo) -> tuple[float, float, float | None]:
    """How far a goal is, how far round from the robot's nose, and how far it has yet to turn once there."""
    (x, y, _), yaw = robot.goal(order)
    here, facing = robot.view.pos(), robot.view.yaw()
    dx, dy = x - here[0], y - here[1]
    return math.hypot(dx, dy), math.remainder(math.atan2(dy, dx) - facing, math.tau), \
        None if yaw is None else math.remainder(yaw - facing, math.tau)


def asked(robot, order, t: float, *, sideways: bool = False) -> tuple[float, float, float]:
    loc = robot.traits.locomotion
    fast, spin = loc.max_speed_mps or 0.8, loc.max_yaw_rate_rad_s or 2.0
    if isinstance(order, Speed) and t <= order.until:
        return within(order.ahead, fast), within(order.left, fast) if sideways else 0.0, within(order.turn, spin)
    if not isinstance(order, GoTo):
        return 0.0, 0.0, 0.0
    far, off, turn = bearing(robot, order)
    if far < 0.12:
        return 0.0, 0.0, within(2.0 * (turn or 0.0), spin)
    v = min(fast, 1.8 * far)
    if sideways:
        return v * math.cos(off), v * math.sin(off), within(2.2 * off, spin)
    return v * math.cos(off) if abs(off) < 1.2 else 0.0, 0.0, within(2.2 * off, spin)


class Drive:
    """It goes nowhere: bolted down, or on legs that only stand."""

    flies = False
    aloft = False  # a flyer's motors run
    near = 0.15  # metres from its goal it counts as there
    pivots = True  # it can turn where it stands
    motors = ()  # those it turns, so that nothing else does

    def __init__(self, robot):
        pass

    def step(self, robot, order, t: float) -> None:
        """Turn the motors as `order` asks at `t`."""

    def travel(self, robot) -> tuple[float, float, float] | None:
        """How far ahead, left and round the wheels have rolled, by their encoders, gripping or not; None without any."""
        return None


class Push(Drive):
    """A base whose model has no wheels, or whose wheels roll sideways too: pushed along, within its tyres' grip."""

    def __init__(self, robot):
        m, root = robot.model, robot.view.root
        self.sideways = robot.traits.locomotion.kind == "omni"
        self.arm = (robot.traits.locomotion.track_m or 0.34) / 2
        self.rolled = np.zeros(3)
        rims = [m.jnt_bodyid[j] for name, j in robot.parts.joints.items() if any(w in name.lower() for w in WHEELS)]
        slippery(m, [g for g in range(m.ngeom) if m.geom_bodyid[g] in (root, *rims) and m.geom_contype[g]])  # the push has their grip

    def step(self, robot, order, t):
        ahead, left, turn = asked(robot, order, t, sideways=self.sideways)
        self.rolled += np.array([ahead, left, turn]) * robot.model.opt.timestep  # its wheels turn as asked
        yaw, d, root = robot.view.yaw(), robot.data, robot.view.root
        x, y = robot.view.pos()[:2]
        floor = robot.underfoot.made_of(float(x), float(y))
        weight = robot.mass * G * max(0.0, robot.view.up_z())
        grip = max(0.02, contact_pair(robot.foot_material, floor).mu_slide * robot.underfoot.scale) * weight
        drag = rolling_resistance(robot.foot_material, floor) * weight
        moving, turning = d.cvel[root, 3:5], float(d.cvel[root, 2])
        way = np.array([math.cos(yaw) * ahead - math.sin(yaw) * left, math.sin(yaw) * ahead + math.cos(yaw) * left])
        force = 45.0 * robot.mass * (way - moving)
        force *= min(1.0, grip / max(1e-9, float(np.linalg.norm(force))))
        speed = float(np.linalg.norm(moving))
        force -= drag * math.tanh(speed / 0.025) * moving / max(speed, 1e-6)
        torque = within(4.0 * robot.mass * (turn - turning), grip * self.arm) - 0.7 * drag * self.arm * math.tanh(turning / 0.15)
        d.xfrc_applied[root, :2], d.xfrc_applied[root, 5] = force, torque

    def travel(self, robot):
        return tuple(self.rolled)


class Wheels(Drive):
    """A side of wheels each way, which steer by turning at different speeds, none faster than its top speed."""

    def __init__(self, robot):
        self.motors = robot.parts.named(*WHEELS)
        self.sides, self.radius, self.apart = wheels(robot, self.motors)
        m = robot.model  # its casters roll any way, which a sphere fixed to the body does not
        slippery(m, [g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] == robot.view.root and m.geom_contype[g]
                     and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE])

    def step(self, robot, order, t):
        ahead, _, turn = asked(robot, order, t)
        self.roll(ahead - turn * self.apart / 2, ahead + turn * self.apart / 2, robot.traits.locomotion.max_speed_mps or 0.8)

    def roll(self, left: float, right: float, fast: float) -> None:
        less = min(1.0, fast / max(abs(left), abs(right), 1e-9))
        for side, v in zip(self.sides, (left, right)):
            for motor, way in side:
                motor.spin(way * less * v / self.radius)

    def travel(self, robot):
        left, right = (self.radius * sum(way * motor.at for motor, way in side) / len(side) for side in self.sides)
        return (left + right) / 2, 0.0, (right - left) / self.apart


class Car(Wheels):
    """It steers its front wheels and drives its rear ones, each by its own place on the turn."""

    near, pivots = 0.25, False

    def __init__(self, robot):
        steering, turned = robot.parts.named("steer"), robot.parts.named(*WHEELS)
        self.sides, self.radius, self.apart = wheels(robot, [m for m in turned if m not in steering])
        self.motors = [*turned, *steering]
        self.steering = [(m, left_of(robot, m)) for m in steering]
        loc = robot.traits.locomotion
        self.base, self.most = loc.wheelbase_m or self._wheelbase(robot), loc.max_steer_rad or 0.52

    def _wheelbase(self, robot) -> float:
        ahead = robot.data.xmat[robot.view.root].reshape(3, 3)[:, 0]
        front, rear = (np.mean([ahead @ robot.data.xanchor[m.joint] for m in motors]) for motors in
                       ([m for m, _ in self.steering], [m for side in self.sides for m, _ in side]))
        return float(front - rear)

    def step(self, robot, order, t):
        fast = robot.traits.locomotion.max_speed_mps or 2.5
        v, angle = self._asked(robot, order, t, fast)
        curve = math.tan(angle) / self.base  # one over the turn's radius
        for motor, y in self.steering:
            motor.to(math.atan(curve * self.base / max(1 - curve * y, 0.1)))
        self.roll(v * (1 - curve * self.apart / 2), v * (1 + curve * self.apart / 2), fast * (1 + abs(curve) * self.apart / 2))

    def _asked(self, robot, order, t, fast: float) -> tuple[float, float]:
        if isinstance(order, Steer) and t <= order.until:
            return within(order.speed, fast), within(order.angle, self.most)
        if isinstance(order, Speed) and t <= order.until:
            v = within(order.ahead, fast)
            return v, within(math.atan2(self.base * order.turn * (-1 if v < -0.05 else 1), max(0.25, abs(v))), self.most)
        if not isinstance(order, GoTo):
            return 0.0, 0.0
        far, off, _ = bearing(robot, order)
        if far < 0.18:
            return 0.0, 0.0
        behind = abs(off) >= 1.5  # it backs its tail toward a goal behind it until its nose is round
        aim = math.remainder(off + math.pi, math.tau) if behind else off
        angle = within(math.atan2(2 * self.base * math.sin(aim), max(0.6, min(2.2, far))), self.most)
        return (-min(1.2, 0.8 * far), -angle) if behind else (min(fast, 1.35 * far) * max(0.35, math.cos(off / 2)), angle)


class Rotors(Drive):
    """A multirotor's flight controller: it leans by at most 20 degrees, and its rotors take 35 ms to follow. A pusher,
    if it has one, gives the speed ahead instead."""

    flies, near = True, 0.25

    def __init__(self, robot):
        m, rotors = robot.model, []
        self.pusher, ways, middle = None, [], m.body_ipos[robot.view.root]
        for motor in robot.parts.motors.values():
            if m.actuator_trntype[motor.id] != mujoco.mjtTrn.mjTRN_SITE:
                continue
            gear, at = m.actuator_gear[motor.id], m.site_pos[m.actuator_trnid[motor.id, 0]] - middle
            if abs(gear[2]) < 1e-4:
                self.pusher = motor
            else:
                rotors.append(motor)
                ways.append([gear[2], at[1] * gear[2] + gear[3], -at[0] * gear[2] + gear[4], gear[5]])
        self.ids = np.array([motor.id for motor in rotors], dtype=int)
        self.lo, self.hi = np.nan_to_num([[motor.lo, motor.hi] for motor in rotors], posinf=25.0, neginf=0.0).reshape(-1, 2).T
        self.mix = np.linalg.pinv(np.array(ways).T) if len(ways) >= 4 else None  # lift, roll, pitch and turn to thrusts
        self.thrust, self.trim, self.down_s = np.zeros(len(ways)), np.zeros(3), 0.0
        self.inertia = np.maximum(m.body_inertia[robot.view.root], 1e-4)

    def step(self, robot, order, t):
        dt = float(robot.model.opt.timestep)
        if isinstance(order, (GoTo, Speed)):
            self.aloft = True
        if not self.aloft:
            self.trim[:] = 0.0
            self._spin(robot.data, self.thrust * 0.0, dt)
            return
        loc, d, root = robot.traits.locomotion, robot.data, robot.view.root
        fast, climb, spin = loc.max_speed_mps or 6.0, loc.max_climb_mps or 2.5, min(2.0, loc.max_yaw_rate_rad_s or 1.8)
        turned, moving, yaw = d.xmat[root].reshape(3, 3), d.cvel[root, 3:6], robot.view.yaw()
        want, turn, nose = np.zeros(3), 0.0, yaw
        if isinstance(order, Land):
            want[2] = -0.55
            touching = any((b[0] in robot.view.bodies) != (b[1] in robot.view.bodies)
                           for b in robot.model.geom_bodyid[d.contact.geom[:d.ncon]])
            self.down_s = self.down_s + dt if touching and abs(moving[2]) < 0.08 else 0.0
            if self.down_s >= 0.22:
                self.aloft, self.down_s = False, 0.0
                self.thrust[:] = 0.0
                return
        elif isinstance(order, GoTo):
            (x, y, z), face = robot.goal(order)
            gap = np.array([x, y, z]) - robot.view.pos()
            far = math.hypot(gap[0], gap[1])
            want[:2] = gap[:2] * min(fast / max(far, 1e-6), 0.6)  # slow enough near it to stop there
            want[2] = within(1.8 * gap[2], climb)
            nose = face if face is not None else math.atan2(gap[1], gap[0]) if far > 0.6 else yaw
            turn = within(2.0 * math.remainder(nose - yaw, math.tau), spin)
        elif isinstance(order, Speed) and t <= order.until:
            ahead, left, c, s = within(order.ahead, fast), within(order.left, fast), math.cos(yaw), math.sin(yaw)
            want[:] = c * ahead - s * left, s * ahead + c * left, within(order.up, climb)
            turn = within(order.turn, spin)
            nose = yaw + 0.25 * turn
        # the speed it lacks, and what it has lacked so far: a steady wind, a sagging battery
        most = np.array([2.8, 2.8, 4.5])
        lacks = want - moving
        self.trim = self.trim * (1 - 2 * dt) if isinstance(order, Land) else np.clip(self.trim + [0.55, 0.55, 1.4] * lacks * dt, -most, most)
        pull = [2.4, 2.4, 3.6] * lacks + self.trim
        pull[2] = min(max(pull[2], -0.55 * G), 0.85 * G) + G
        pull[:2] *= min(1.0, pull[2] * math.tan(math.radians(20.0)) / max(1e-9, math.hypot(pull[0], pull[1])))
        up = pull / np.linalg.norm(pull)
        left = np.cross(up, [math.cos(nose), math.sin(nose), 0.0])
        left /= np.linalg.norm(left)
        aim = np.column_stack([np.cross(left, up), left, up])
        lean = 0.5 * (aim.T @ turned - turned.T @ aim)
        rates = turned.T @ d.cvel[root, :3]
        twist = -self.inertia * [90 * lean[2, 1] + 22 * rates[0], 90 * lean[0, 2] + 22 * rates[1],
                                 22 * lean[1, 0] + 7.5 * (rates[2] - turn)]
        lift = robot.mass * min(max(float(pull @ turned[:, 2]), 0.1 * G), 2.6 * G)
        if self.pusher is not None:
            ahead, now = (math.cos(yaw) * v[0] + math.sin(yaw) * v[1] for v in (want, moving))
            self.pusher.put(2.5 * robot.mass * max(0.0, ahead - 0.5 * now) if ahead > 0.4 else 0.0)
        if self.mix is None:  # a model with no rotors: it is pushed along its own axis
            d.xfrc_applied[root] = np.concatenate([lift * turned[:, 2], turned @ np.clip(twist, -0.5 * robot.mass, 0.5 * robot.mass)])
            return
        # turning takes only what lift and lean leave, as in PX4: in full it would leave too little lift to rise
        thrust = np.clip(self.mix[:, :3] @ [lift, twist[0], twist[1]], self.lo, self.hi)
        turning = self.mix[:, 3] * twist[2]
        room = np.where(turning > 0, self.hi - thrust, thrust - self.lo) / np.maximum(np.abs(turning), 1e-9)
        self._spin(d, thrust + turning * min(1.0, float(room.min())), dt)

    def _spin(self, data, thrust, dt: float) -> None:
        self.thrust += (thrust - self.thrust) * dt / (0.035 + dt)
        data.ctrl[self.ids] = self.thrust


class Boat(Drive):
    """A propeller and a rudder, on water that bears the hull 4 cm deep and drags at it. On land it does nothing."""

    near = 0.25

    def __init__(self, robot):
        motors = robot.parts.motors.values()
        self.propeller = next((m for m in motors if any(w in m.name.lower() for w in ("prop", "thrust"))), None)
        self.rudder = next((m for m in motors if any(w in m.name.lower() for w in ("rudder", "yaw"))), None)
        self.water_z = max(float(robot.data.xpos[robot.view.root, 2]) + 0.07, 0.14)

    def step(self, robot, order, t):
        d, root, kg, yaw = robot.data, robot.view.root, robot.mass, robot.view.yaw()
        deep = self.water_z - robot.view.pos()[2]
        if deep <= 0:
            for motor in filter(None, (self.propeller, self.rudder)):
                motor.put(0.0)
            return
        ahead, _, turn = asked(robot, order, t)
        nose, side = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        moving, rates = d.cvel[root, 3:6], d.cvel[root, :3]
        v, drift = nose @ moving[:2], side @ moving[:2]
        push, twist = 6.0 * kg * (ahead - v), 1.8 * kg * (turn - rates[2])
        water = np.zeros(6)
        water[:2] = nose * -(0.8 * v * abs(v) + 0.6 * kg * v) + side * -12.0 * kg * drift
        water[2] = min(2.2, deep / 0.04) * kg * G - 8.0 * kg * moving[2]
        water[3:5] = (6.0 * kg * np.cross(d.xmat[root].reshape(3, 3)[:, 2], [0, 0, 1]) - 1.2 * kg * rates)[:2]
        if self.propeller is not None:
            self.propeller.put(push)
        else:
            water[:2] += nose * push
        if self.rudder is not None:
            self.rudder.put(twist)
            water[5] = -0.8 * kg * rates[2]
        else:
            water[5] = twist
        d.xfrc_applied[root] = water


def left_of(robot, motor) -> float:
    d, root = robot.data, robot.view.root
    return float(d.xmat[root].reshape(3, 3)[:, 1] @ (d.xanchor[motor.joint] - d.xpos[root]))


def wheels(robot, motors):
    """The left wheels and the right, each with which way round it rolls ahead; their radius; and how far apart they
    are."""
    m, d, loc = robot.model, robot.data, robot.traits.locomotion
    y = {motor: left_of(robot, motor) for motor in motors if motor.joint is not None}
    axle = d.xmat[robot.view.root].reshape(3, 3)[:, 1]
    sides = [[(motor, 1.0 if d.xaxis[motor.joint] @ axle >= 0 else -1.0) for motor in y if (y[motor] > 0) is left] for left in (True, False)]
    rims = {m.jnt_bodyid[motor.joint] for motor in y}  # of a wheel's three half sizes the middle one is its radius
    radii = [np.sort(m.geom_aabb[g, 3:])[1] for g in range(m.ngeom) if m.geom_contype[g] and m.geom_bodyid[g] in rims]
    apart = np.mean([v for v in y.values() if v > 0]) - np.mean([v for v in y.values() if v <= 0])
    return sides, loc.wheel_radius_m or float(np.median(radii)), loc.track_m or float(apart)


def slippery(model, geoms) -> None:
    """What drags on the floor under a driven robot without gripping it."""
    model.geom_friction[geoms], model.geom_priority[geoms] = [0.015, 0.001, 0.0001], 2
    model.pair_friction[np.isin(model.pair_geom1, geoms) | np.isin(model.pair_geom2, geoms), :2] = 0.015


def _wheeled(robot) -> Drive:
    return Wheels(robot) if robot.parts.named(*WHEELS) else Push(robot)


DRIVES = {"none": Drive, "diff": _wheeled, "omni": Push, "ackermann": Car, "legged": Drive, "rotor": Rotors, "vtol": Rotors, "marine": Boat}
