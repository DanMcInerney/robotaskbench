"""What the pilots (pilot.py) of robots with arms share.

`ArmPilot` moves a hand: the joints for its way (`way`), and one profile through them (`reach`). A robot with a base or
with two arms takes these. `StationPilot` is the whole pilot of one arm bolted to its station but for what is the arm's
own: its inverse kinematics (`hand_solver`, `lens_solver`), its commands (`action`, `grip`) and how it takes up what its
joints miss (`settle`).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..core.profiles import min_jerk, move_duration, progress
from .pilot import Arrived, Pilot

LINE_STEP_M = 0.01


@dataclass(frozen=True)
class Reach:
    """The joints from `t0` for `duration` through the waypoints `qs` on one profile, to bring the hand, or the wrist
    camera's lens (`lens`), to the world point `p`."""

    verb: str
    t0: float
    duration: float
    qs: np.ndarray
    p: np.ndarray
    lens: bool = False
    arrived: ClassVar[bool] = False

    def at(self, t: float) -> tuple[float, float, np.ndarray, np.ndarray]:
        """How far along it is at `t`, from 0 to 1 and in waypoints, and the joints' angles and speeds."""
        s, last = progress(t, self.t0, self.duration), len(self.qs) - 1
        u = min_jerk(s) * last
        k = min(int(u), last - 1)
        leg = self.qs[k + 1] - self.qs[k]
        return s, u, self.qs[k] + leg * (u - k), (30.0 * s * s * (1.0 - s) ** 2 / self.duration) * last * leg


@dataclass(frozen=True)
class Planning:
    """A move whose joints are being solved: the arm holds its last targets."""

    verb: str
    plan: Future
    arrived: ClassVar[bool] = False


@dataclass(frozen=True)
class Refused:
    """A move no angles of the arm's make: it stays where it is."""

    verb: str
    arrived: ClassVar[bool] = False


def shuts(cmd: dict) -> bool:
    """Whether a `grip` closes the hand."""
    return cmd.get("close", cmd.get("state") not in (None, "open"))


def point(cmd: dict) -> np.ndarray:
    return np.array([cmd["x"], cmd["y"], cmd["z"]], dtype=float)


def way(solve: Callable, q: np.ndarray, here: np.ndarray, p: np.ndarray, line: bool = False) -> np.ndarray | None:
    """The joints from `q` to where `solve(point, last joints)` puts the hand at `p`, and with `line` at each centimetre
    of the straight line there from `here`. None where a point has none."""
    n = max(1, math.ceil(float(np.linalg.norm(p - here)) / LINE_STEP_M)) if line else 1
    qs = [q]
    for k in range(1, n + 1):
        # the commanded point itself at the end: here + (p - here) can miss it by an ulp
        q = solve(p if k == n else here + (p - here) * (k / n), qs[-1])
        if q is None:
            return None
        qs.append(q)
    return np.array(qs)


class ArmPilot(Pilot):
    QDOT, HAND_V, T_MIN = 1.5, 0.25, 0.4  # a joint's speed (rad/s), the hand's (m/s), and a move's least time (s)

    def inner_sensors(self):
        return {"hand": self.kit.hand_pose()}

    def reach(self, verb: str, qs: np.ndarray, p: np.ndarray, far: float, lens: bool = False) -> Reach:
        """The move through `qs` from now, whose hand or lens goes `far` metres to `p`."""
        travel = float(np.abs(np.diff(qs, axis=0)).sum(axis=0).max())
        return Reach(verb, self.t, move_duration(travel / self.QDOT, far, self.HAND_V, self.T_MIN), qs, p, lens)


class StationPilot(ArmPilot):
    """Drives one bolted arm by its joints' targets, from its own model's kinematics (privileged):
    - `move_hand_to {x, y, z, yaw?, line?}`: the hand to a world point, pointing down, its jaws closing along `yaw`
      (radians; across the way from the base unless given). `line: true` keeps to a straight line
    - `look_at {x, y, z, dist?}`, with a wrist camera: its lens `dist` from a world point, looking at it
    - `grip {close, width?}`: shut, squeezing what is between the jaws, or open `width` metres
    - `stop`, `hold`: the joints held where they are

    A line can take 0.3 s to solve, which on the world's thread would void the run as late, so on the real clock another
    thread solves it (`_planner`). In process it is solved at once, so that a run repeats to the bit."""

    ACROSS = math.pi / 2  # from the way to a point to the way the jaws close
    ARRIVE_M = 0.005
    LOOK_DIST = 0.2
    # the lens in look_at: its elevation (degrees), how much further than `dist` in LOOK_MORE_M, its side of the point (1
    # the base's)
    LOOKS = ((55.0, 0, 1), (45.0, 0, 1), (65.0, 0, 1), (55.0, 1, 1), (55.0, -1, 1), (35.0, 0, 1), (75.0, 0, 1),
             (85.0, 0, 1), (35.0, 0, -1))
    LOOK_MORE_M = 0.04

    def reset(self, case, world, obs):
        self.entity = case.robot.entity
        self.base = self.kit.view.pos()
        self.q_goal = self.kit.joints()  # where the profile last put the joints
        self.readied = False  # whether a move has gone by the arm's ready pose (`readying`) since power-on
        super().reset(case, world, obs)

    # ---------------------------------------------------------------- what is the arm's own
    def hand_solver(self, cmd: dict, yaw: float) -> Callable:
        """`solve(point, last joints)` for the hand of a `move_hand_to`, its jaws closing along `yaw`."""
        raise NotImplementedError

    def lens_solver(self, target: np.ndarray, back: np.ndarray) -> Callable:
        """`solve(point, last joints)` for the lens looking at `target`, `back` the level way from there to its side."""
        raise NotImplementedError

    def action(self, speed: np.ndarray | float = 0.0) -> dict:
        """The command that sends the joints to `q_goal`, going at `speed` (rad/s)."""
        raise NotImplementedError

    def grip(self, cmd: dict) -> list[dict]:
        raise NotImplementedError

    def near(self) -> np.ndarray:
        """The joints a move starts from."""
        return self.kit.joints()

    def readying(self, move: tuple) -> tuple:
        """The first `move` since power-on (`reach`'s arguments after its verb), by way of a pose clear of the arm's own
        base."""
        return move

    def settle(self) -> None:
        """Each tick from a move's end: take up what the joints still miss of `q_goal`."""

    def there(self, goal: Reach) -> bool:
        at = self.kit.lens_pos() if goal.lens else self.kit.hand_pos()
        return float(np.linalg.norm(at - goal.p)) < self.ARRIVE_M

    # ---------------------------------------------------------------- the verbs
    def accept(self, cmd):
        return self.look(cmd) if cmd.get("verb") == "look_at" else super().accept(cmd)

    def arm(self, cmd):
        if cmd["verb"] == "grip":
            return self.grip(cmd)
        p, here = point(cmd), self.kit.hand_pos()
        yaw = cmd.get("yaw")
        if yaw is None:
            yaw = math.atan2(p[1] - self.base[1], p[0] - self.base[0]) + self.ACROSS
        solve, q, line = self.hand_solver(cmd, float(yaw)), self.near(), bool(cmd.get("line"))

        def plan():
            qs = way(solve, q, here, p, line)
            return None if qs is None else (qs, p, float(np.linalg.norm(p - here)))

        return self._plan("move_hand_to", plan)

    def look(self, cmd):
        target, here, q = point(cmd), self.kit.lens_pos(), self.near()
        dist = float(cmd.get("dist", self.LOOK_DIST))
        back = self.base[:2] - target[:2]
        back = back / max(float(np.linalg.norm(back)), 1e-6)

        def plan():
            for elevation, more, side in self.LOOKS:
                e, b = math.radians(elevation), side * back
                lens = target + (dist + more * self.LOOK_MORE_M) * np.array([b[0] * math.cos(e), b[1] * math.cos(e), math.sin(e)])
                qs = way(self.lens_solver(target, b), q, here, lens)
                if qs is not None:
                    return qs, lens, float(np.linalg.norm(lens - here)), True
            return None

        return self._plan("look_at", plan)

    def _plan(self, verb: str, plan: Callable[[], tuple | None]) -> list[dict]:
        if self.kit.host is None:
            return self._go(verb, plan())
        self.goal = Planning(verb, _planner().submit(plan))
        return []

    def _go(self, verb: str, move: tuple | None) -> list[dict]:
        if move is None:
            cut = isinstance(self.goal, Reach)
            self.goal = Refused(verb)
            return [self.action()] if cut else []
        self.goal = self.reach(verb, *(move if self.readied else self.readying(move)))
        return []

    def drive(self):
        if isinstance(self.goal, Planning):
            if not self.goal.plan.done():
                return []
            self._go(self.goal.verb, self.goal.plan.result())
        goal = self.goal
        if not isinstance(goal, Reach):
            return self.holding()
        s, u, self.q_goal, speed = goal.at(self.t)
        self.readied = self.readied or u >= 1.0
        if s >= 1.0:
            self.settle()
            if self.there(goal):
                self.goal = Arrived(goal.verb)
        return [self.action(speed)]

    def holding(self) -> list[dict]:
        """A tick with no move: the arm holds its last targets."""
        return []

    def halt(self):
        self.q_goal = self.kit.joints()
        return [self.action()]


@functools.cache
def _planner() -> ThreadPoolExecutor:
    """One thread, so that one plan at a time uses an arm's model."""
    return ThreadPoolExecutor(1, thread_name_prefix="rtb-arm-plan")
