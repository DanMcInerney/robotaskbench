"""The pilot: lets an agent that speaks RTB's generic verbs drive a kit through the kit's own SDK commands.

The scripted references and the cheaters (rtb/core/references/, rtb/testing/cheaters.py) send `move_to_point`,
`follow_path`, `rotate`, `move_by_speed`, `land`, `move_hand_to`, `grip`, `stop` and `hold`. A kit refuses all of
them: it takes only its product's commands. The runner wraps such an agent in its kit's `Pilot`, which keeps the
verb's goal and, every control tick, sends the SDK commands that carry it out, closing the loop on the truth (it is
privileged, like the reference itself). The robot only ever receives SDK commands, so a reference that succeeds
through its pilot shows the task can be done through the real interface.

The inner agent sees RTB's generic observation (`t`, `pose`, `active`, `arrived`, `sensors`): `pose` is the true pose
(x, y, z, yaw), `active` the verb of the goal it holds, `arrived` the pilot's own judgement, and an arm's
`sensors.hand` comes from the kit's privileged helpers.

**The goal** (`goal`) is one of: `Idle` at the start, holding still under no verb; `Hold` after `stop`, `hold` or a
`move_by_speed` whose time ran out; `ToPoints` (`move_to_point`, `follow_path`: the points left, the yaw to end on),
`Rotate` (the yaw), `Speed` (the velocity, until when) and `Land`, each from its verb; `Arrived` when a point, a turn
or a landing is reached, under the verb it reached. A verb sets its goal whatever the goal was; only a goal that can
be reached becomes `Arrived` (`NEXT`). A kit adds its own (LeKiwi's arm move). `active` and `arrived` are read from
the goal.

A kit's Pilot subclass says how to speak its SDK, through these hooks:
- `velocity(vx, vy, vz, wz)`: the SDK command(s) for a body-frame velocity (m/s, rad/s), already within limits;
- `halt()`: the command(s) that stop the robot where it is;
- `takeoff()` / `land()`: a flyer's;
- `hand(p, yaw)` / `grip(close)`: an arm's, given a world point for the hand.
Limits and tolerances are class attributes (VMAX, WMAX, VY_MAX, VZ_MAX, ARRIVE_M, ARRIVE_YAW). SPEED_VY_MAX, where
a kit sets it, is move_by_speed's sideways limit in place of VY_MAX: a base that walks to a point facing it (the K1)
can still be given a sideways speed directly. A holonomic base (HOLONOMIC) drives straight at a point in any
direction, turning toward it on the way. UNSAFE lists the kit's commands that switch off the product's own safety
features; the pilot sends them first for an inner agent that asks (`unsafe = True`: the rammer, which must reach a
person to show the referee counts the contact).

The pilot drives the solver its case names (`case.robot.entity`): a lone solver's `robot`, or a match's side, `a` or
`b`, whose truth it reads and whose kit it speaks to. An inner agent with a `pace` under 1 (the house's `paced` level,
`PacedReference`) is flown at that share of the kit's speed limits: VMAX, VY_MAX, SPEED_VY_MAX, VZ_MAX and WMAX. A
pace needs a pilot: an agent that sets one where none speaks for it is refused (`piloted`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from ..moves import no_move
from ..core.agents import Agent
from ..core.commands import refuse_reason
from ..core.requests import Report
from ..core.angles import wrap


@dataclass(frozen=True)
class Idle:
    verb: ClassVar[str] = "hold"
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class Hold:
    verb: ClassVar[str] = "hold"
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class ToPoints:
    verb: str  # move_to_point or follow_path
    targets: tuple[np.ndarray, ...]  # the points left, the next first
    yaw: float | None  # the yaw to end on, if any
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class Rotate:
    yaw: float
    verb: ClassVar[str] = "rotate"
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class Speed:
    v: np.ndarray  # vx, vy, vz, yaw rate
    until: float
    verb: ClassVar[str] = "move_by_speed"
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class Land:
    verb: ClassVar[str] = "land"
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class Arrived:
    verb: str  # the verb whose goal was reached
    arrived: ClassVar[bool] = True


Goal = Idle | Hold | ToPoints | Rotate | Speed | Land | Arrived
IDLE, HOLD, LAND = Idle(), Hold(), Land()
VERBS = frozenset({Hold, ToPoints, Rotate, Speed, Land})  # the goals a verb sets, from any goal
NEXT: dict[type, frozenset[type]] = {
    Idle: VERBS, Hold: VERBS, Speed: VERBS, Arrived: VERBS,
    ToPoints: VERBS | {Arrived}, Rotate: VERBS | {Arrived}, Land: VERBS | {Arrived},
}


class Pilot(Agent):
    privileged = True
    speaks = "sdk"
    VMAX, WMAX, VY_MAX, VZ_MAX = 0.3, 1.0, 0.0, 0.0
    SPEED_VY_MAX: float | None = None  # move_by_speed's sideways limit, where it is not VY_MAX
    ARRIVE_M, ARRIVE_YAW = 0.1, 0.1
    PASS_M = 0.15  # a follow_path waypoint before the last counts as passed this close
    TURN_IN_PLACE = 0.6  # rad: heading error past which a base turns before it drives
    K_TURN = 2.0
    RESEND_S = 0.2  # a velocity command is sent again at least this often (kits whose velocity commands expire)
    FLYER = False
    HOLONOMIC = False
    UNSAFE: tuple[dict, ...] = ()
    NEXT = NEXT  # the goal's moves (the module's text); a kit that adds goals extends it

    def __init__(self, inner: Agent, plant):
        self.inner, self.plant = inner, plant
        self.name = inner.name
        self.entity = "robot"  # the lone solver's until `reset` reads the case: a kit's own reset may reach `kit` first

    @property
    def kit(self):
        return self.plant.body(self.entity)

    # ---------------------------------------------------------------- the inner agent's view
    def reset(self, case, world, obs):
        self.case, self.entity = case, case.robot.entity
        pace = getattr(self.inner, "pace", 1.0)
        if not 0.0 < pace <= 1.0:
            raise ValueError(f"a pace is a share of the kit's speed limits, in (0, 1], not {pace!r}")
        cls = type(self)
        self.VMAX, self.VY_MAX, self.VZ_MAX, self.WMAX = (pace * v for v in (cls.VMAX, cls.VY_MAX, cls.VZ_MAX, cls.WMAX))
        self.SPEED_VY_MAX = None if cls.SPEED_VY_MAX is None else pace * cls.SPEED_VY_MAX
        self.goal: Goal = IDLE
        self.last_sent: tuple | None = None
        self.last_sent_t = -1e9
        self.t = float(obs["t"])
        self.truth = self.plant.truth()
        self.pending = [dict(c) for c in self.UNSAFE] if getattr(self.inner, "unsafe", False) else []
        self.inner.reset(case, world, self.inner_obs(obs))

    @property
    def verb(self) -> str:
        return self.goal.verb

    @property
    def arrived(self) -> bool:
        return self.goal.arrived

    def _to(self, goal) -> None:
        """The goal's one move (the module's text): a move `NEXT` does not hold raises."""
        if type(goal) not in self.NEXT[type(self.goal)]:
            raise no_move(f"{type(self).__module__}.Pilot.goal", self.goal, goal)
        self.goal = goal

    def next_task(self, case, world, obs):
        """A case with several tasks has given the next: the inner agent's, from where the robot stands. What the
        pilot is in the middle of (a flight, a goal it holds) stays as it is."""
        self.case = case
        self.t, self.truth = float(obs["t"]), self.plant.truth()
        self.inner.next_task(case, world, self.inner_obs(obs))

    def inner_obs(self, obs: dict) -> dict:
        x, y, z = (float(v) for v in self.truth.pos[self.entity][:3])
        yaw = float(self.truth.robot(self.entity, "yaw", 0.0))
        return {"t": obs["t"], "pose": np.array([x, y, z, yaw]), "active": self.verb, "arrived": self.arrived,
                "sensors": self.inner_sensors(), **({"radio": obs["radio"]} if "radio" in obs else {})}

    def inner_sensors(self) -> dict:
        return {}

    def pose(self) -> np.ndarray:
        x, y, z = (float(v) for v in self.truth.pos[self.entity][:3])
        return np.array([x, y, z, float(self.truth.robot(self.entity, "yaw", 0.0))])

    # ---------------------------------------------------------------- a tick
    def act(self, obs, truth=None):
        self.t, self.truth = float(obs["t"]), truth
        out, self.pending = self.pending, []
        for cmd in self.inner.act(self.inner_obs(obs), truth if self.inner.privileged else None):
            if isinstance(cmd, Report) or (isinstance(cmd, dict) and cmd.get("verb") == "radio_send"):
                out.append(cmd)
            else:
                out += self.accept(cmd)
        out += self.drive()
        return out

    # RTB's verbs this pilot carries itself (`accept`), each only where its kit's datasheet has what the verb needs
    CARRIED: ClassVar[tuple[str, ...]] = ("move_to_point", "follow_path", "rotate", "move_by_speed", "stop", "hold",
                                          "land", "move_hand_to", "grip")

    def accept(self, cmd: dict) -> list[dict]:
        """Take one generic verb: set the goal the ticks pursue; return any SDK commands it needs at once. A verb the
        kit cannot carry (`land` on a robot that does not fly, `grip` with no gripper) is refused by why, as
        `commands.refuse_reason` refuses it of any other body: taken, it would do nothing and say nothing, and a ground
        robot told to land would drive on at its last speed. What the kit has is its datasheet's, as the case names it
        (a body that is no kit, the kinematic plant's point, has none to check), not its body's: the kinematic plant,
        on which tests drive pilots, has no body to reach."""
        from . import sheet_for

        verb = cmd.get("verb")
        sheet = sheet_for(self.case.robot.name, self.case.robot.options) if verb in self.CARRIED else None
        if sheet is not None and (why := refuse_reason(cmd, set(sheet.capabilities))) is not None:
            raise ValueError(f"the {sheet.id} pilot cannot carry it: {why}")
        if verb in ("move_to_point", "follow_path"):
            pts = [cmd] if verb == "move_to_point" else cmd["points"]
            self._to(ToPoints(verb, tuple(self._point(p) for p in pts),
                              None if cmd.get("yaw") is None else float(cmd["yaw"])))
            return self.ensure_airborne()
        if verb == "rotate":
            self._to(Rotate(float(cmd["yaw"])))
            return self.ensure_airborne()
        if verb == "move_by_speed":
            self._to(Speed(np.array([cmd.get("vx", 0.0), cmd.get("vy", 0.0), cmd.get("vz", 0.0),
                                     cmd.get("yaw_rate", 0.0)], dtype=float),
                           self.t + float(cmd.get("ttl_s", 0.5))))
            return self.ensure_airborne()
        if verb in ("stop", "hold"):
            held = isinstance(self.goal, Hold)
            self._to(HOLD)
            return [] if held else self.halt()
        if verb == "land":
            self._to(LAND)
            return self.land_now()
        if verb in ("move_hand_to", "grip"):
            return self.arm(cmd)
        if verb in self.kit.sheet.by_name:  # the kit's own command (an agent that already speaks it): as it is
            return [cmd]
        raise ValueError(f"the {self.kit.sheet.id} pilot cannot carry {verb!r}: neither one of RTB's verbs nor one of "
                         f"the kit's commands")

    def _point(self, p) -> np.ndarray:
        if isinstance(p, dict):
            return np.array([p["x"], p["y"], p.get("z", math.nan)], dtype=float)
        p = list(p)
        return np.array([p[0], p[1], p[2] if len(p) > 2 else math.nan], dtype=float)

    def drive(self) -> list[dict]:
        """The SDK commands for this tick toward the current goal."""
        goal = self.goal
        if isinstance(goal, Speed):
            if self.t >= goal.until:
                self._to(HOLD)
                return self.halt()
            vx, vy, vz, wz = goal.v
            return self.send_velocity(*self.clip(vx, vy, vz, wz, self.SPEED_VY_MAX))
        if isinstance(goal, ToPoints):
            return self.drive_point()
        if isinstance(goal, Rotate):
            err = wrap(goal.yaw - self.pose()[3])
            if abs(err) < self.ARRIVE_YAW:
                self._to(Arrived(goal.verb))
                return self.halt()
            return self.send_velocity(0.0, 0.0, 0.0, float(np.clip(self.K_TURN * err, -self.WMAX, self.WMAX)))
        if isinstance(goal, Land):
            return self.landing()
        return self.idle()

    def drive_point(self) -> list[dict]:
        pose, goal = self.pose(), self.goal
        target = goal.targets[0]
        d = target[:2] - pose[:2]
        dist = float(np.hypot(*d))
        last = len(goal.targets) == 1
        if not last and dist < self.PASS_M:
            self._to(replace(goal, targets=goal.targets[1:]))
            return self.drive_point()
        if last and dist < self.ARRIVE_M and self.height_ok(target):
            if goal.yaw is not None:
                err = wrap(goal.yaw - pose[3])
                if abs(err) >= self.ARRIVE_YAW:
                    return self.send_velocity(0.0, 0.0, self.vz_to(target),
                                              float(np.clip(self.K_TURN * err, -self.WMAX, self.WMAX)))
            self._to(Arrived(goal.verb))
            return self.halt()
        return self.send_velocity(*self.toward(pose, target, dist, last))

    def toward(self, pose, target, dist: float, last: bool) -> tuple[float, float, float, float]:
        """Body-frame velocity toward a target: turn first if far off heading, then drive, slowing near the end.
        A holonomic base (VY_MAX > 0) also slides to stay on the line."""
        d = target[:2] - pose[:2]
        err = wrap(math.atan2(d[1], d[0]) - pose[3])
        w = float(np.clip(self.K_TURN * err, -self.WMAX, self.WMAX))
        vz = self.vz_to(target)
        if self.HOLONOMIC:  # straight at it in the body frame, turning toward it at half the usual rate
            c, s = math.cos(pose[3]), math.sin(pose[3])
            bx, by = c * d[0] + s * d[1], -s * d[0] + c * d[1]
            speed = min(self.VMAX, max(0.05, 1.0 * dist)) if last else self.VMAX
            n = max(math.hypot(bx, by), 1e-9)
            return bx / n * speed, by / n * speed, vz, 0.5 * w
        if self.FLYER and not math.isnan(target[2]) and abs(target[2] - pose[2]) > 0.25:
            return 0.0, 0.0, vz, w  # climb or descend to the target's height before going across
        if abs(err) > self.TURN_IN_PLACE:
            return 0.0, 0.0, vz, w
        v = self.VMAX * max(0.0, math.cos(err)) ** 2
        if last:
            v = min(v, max(0.05, 1.0 * dist))
        vy = 0.0
        if self.VY_MAX > 0:
            c, s = math.cos(pose[3]), math.sin(pose[3])
            lateral = -s * d[0] + c * d[1]
            vy = float(np.clip(1.5 * lateral * (1.0 if abs(err) < 0.3 else 0.0), -self.VY_MAX, self.VY_MAX))
        return v, vy, vz, w

    def vz_to(self, target) -> float:
        if not self.FLYER or math.isnan(target[2]):
            return 0.0
        return float(np.clip(1.0 * (target[2] - self.pose()[2]), -self.VZ_MAX, self.VZ_MAX))

    def height_ok(self, target) -> bool:
        return not self.FLYER or math.isnan(target[2]) or abs(target[2] - self.pose()[2]) < 0.2

    def clip(self, vx, vy, vz, wz, vy_max: float | None = None):
        vy_max = self.VY_MAX if vy_max is None else vy_max
        n = math.hypot(vx, vy)
        if n > self.VMAX:
            vx, vy = vx * self.VMAX / n, vy * self.VMAX / n
        return (vx, float(np.clip(vy, -vy_max, vy_max)), float(np.clip(vz, -self.VZ_MAX, self.VZ_MAX)),
                float(np.clip(wz, -self.WMAX, self.WMAX)))

    def send_velocity(self, vx, vy, vz, wz) -> list[dict]:
        key = tuple(round(float(x), 3) for x in (vx, vy, vz, wz))
        if key == self.last_sent and self.t - self.last_sent_t < self.RESEND_S:
            return []
        self.last_sent, self.last_sent_t = key, self.t
        return self.velocity(*key)

    def idle(self) -> list[dict]:
        """Holding or arrived: keep the robot still (kits whose velocity commands expire need nothing)."""
        return []

    # ---------------------------------------------------------------- hooks a kit fills in
    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        raise NotImplementedError

    def halt(self) -> list[dict]:
        self.last_sent = None
        return self.velocity(0.0, 0.0, 0.0, 0.0)

    def ensure_airborne(self) -> list[dict]:
        return []

    def land_now(self) -> list[dict]:
        return []

    def landing(self) -> list[dict]:
        return []

    def arm(self, cmd: dict) -> list[dict]:
        return []


def needs_pilot(case, agent) -> bool:
    from . import is_kit

    return is_kit(case.robot.name) and getattr(agent, "speaks", "verbs") == "verbs"


def pilot_for(case, agent: Agent, plant) -> Agent:
    from . import kit_module

    return kit_module(case.robot.name).Pilot(agent, plant)


def piloted(case, agent: Agent, plant) -> Agent:
    """`agent` as it drives the solver `case.robot` on `plant`: in its kit's pilot where it speaks RTB's verbs to a kit,
    else as it is. A pace (`PacedReference`) is the pilot's to keep, so an agent with one and no pilot is refused."""
    # Direct-MuJoCo dev proxy (`DirectDevKit`, opt-in only for step_locked/sweep/stress/fork) natively speaks RTB's verbs
    adapter = getattr(plant, "adapters", {}).get(case.robot.entity) if hasattr(plant, "adapters") else None
    if getattr(adapter, "_direct_dev_proxy", False):
        if getattr(agent, "pace", 1.0) != 1.0:
            adapter._pace = float(agent.pace)
        return agent
    if needs_pilot(case, agent):
        return pilot_for(case, agent, plant)
    if getattr(agent, "pace", 1.0) != 1.0:
        raise ValueError(f"{agent.name} flies at a pace of {agent.pace}, which only a kit's pilot keeps, and "
                         f"{case.robot.name} driven so has none")
    return agent
