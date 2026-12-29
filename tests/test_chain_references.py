"""LeKiwi's Carry and Push references from the starts of drawn chains, which a case with one task never has. Each runs
through its own `reset` and `act` against `Stand`, a kinematic stand-in for the world, and is judged by its outcome:
where the things end, and how near the walls, the furniture and the things the robot and its box came. LeKiwi itself
runs only in a stack, where `rtb dev gates` runs these chains."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.checks.state import State
from rtb.core.footprints import Footprints, segment_polygon_distance
from rtb.core.placement import object_starts
from rtb.core.references import pushway
from rtb.core.references.arm import FetchReference
from rtb.core.references.push import PushReference
from rtb.core.world import WorldMap
from rtb.places.solids import obstacle_polygons

DT = 0.1
DRIVE_MPS = 0.26  # LeKiwi's pace along a path, by its recorded runs
PUSH_MPS = 0.155  # and pushing a carton
R = 0.17  # its footprint's radius
GRIP_M = 0.06  # a grip closed with the hand point this near an object's centre, across and up, holds it


@dataclass
class Stand:
    """LeKiwi's base, hand and grip, and the case's loose things: the base goes where it is sent at LeKiwi's pace, a
    closed grip holds what it closes on, and the chassis shoves what it runs into. `slips`: the grasps whose object
    falls from the jaws as their lift ends. `aside`: the degrees to the left of each shove that a shoved thing goes."""

    case: object
    world: WorldMap
    seed: int
    slips: int = 0
    aside: float = 0.0
    base: np.ndarray = None
    yaw: float = 0.0
    hand: np.ndarray = field(default_factory=lambda: np.array([0.26, 0.0, 0.2]))  # ahead, aside and up of the base
    held: str | None = None
    grasps: int = 0
    rows: list = field(default_factory=list)  # each tick: t, the base, the things, what the reference sent

    def __post_init__(self):
        placed = object_starts(self.case, self.world, self.seed)
        self.things = {n: np.array(placed[n][:3], float) for n in placed}
        self.turns = {n: float(placed[n][3]) for n in placed}
        self.sizes = {o.name: o.extent() for o in self.case.objects}
        self.base, self.yaw = self.case.robot.start(self.world)[:2].copy(), float(self.case.robot.yaw)

    def run(self, agent, leg, limit_s: float) -> None:
        motion, arrived, t = None, True, 0.0
        agent.reset(leg, self.world, {})
        while t < limit_s:
            hand = self._hand()
            things = {n: p.copy() for n, p in self.things.items()}
            truth = State(t=t, pos={"robot": np.array([*self.base, 0.0]), **things},
                          radius={"robot": R}, contacts={frozenset(("robot", self.held))} if self.held else set(),
                          engine_contacts=True,
                          extra={"robots": {"robot": {"yaw": self.yaw}},
                                 "objects": {n: {"touching_static": n != self.held} for n in self.things},
                                 "object_frames": {n: _turned(a) for n, a in self.turns.items()}})
            obs = {"t": t, "pose": np.array([*self.base, 0.0, self.yaw]), "arrived": arrived,
                   "sensors": {"hand": {"x": hand[0], "y": hand[1], "z": hand[2], "yaw": self.yaw}}}
            out = agent.act(obs, truth)
            self.rows.append((t, self.base.copy(), {n: p.copy() for n, p in self.things.items()}, out))
            for cmd in out:
                motion, arrived = self._take(cmd, t, motion, arrived)
            if any(c["verb"] == "hold" for c in out):
                return
            motion, arrived = self._move(motion, arrived, t)
            t += DT

    def _hand(self) -> np.ndarray:
        return np.array([*(self.base + _rot(self.yaw) @ self.hand[:2]), self.hand[2]])

    def _take(self, cmd: dict, t: float, motion, arrived):
        verb = cmd["verb"]
        if verb in ("follow_path", "move_to_point"):
            pts = cmd["points"] if verb == "follow_path" else [[cmd["x"], cmd["y"]]]
            return ("path", [np.array(p, float) for p in pts], cmd.get("yaw")), False
        if verb == "move_by_speed":
            return ("speed", cmd.get("vx", 0.0), cmd.get("vy", 0.0), cmd.get("yaw_rate", 0.0), t + cmd["ttl_s"]), False
        if verb == "move_hand_to":
            to = np.array([cmd["x"], cmd["y"], cmd["z"]])
            self.hand = np.array([*(_rot(-self.yaw) @ (to[:2] - self.base)), to[2]])
            return ("hand", t + 0.5), False
        if verb == "grip":
            hand = self._hand()
            if not cmd["close"]:
                self._drop()
            else:
                near = [n for n, p in self.things.items()
                        if np.linalg.norm(p[:2] - hand[:2]) < GRIP_M and abs(p[2] - hand[2]) < GRIP_M]
                if near:
                    self.held, self.offset, self.grasps = near[0], self.things[near[0]] - hand, self.grasps + 1
            return motion, arrived
        return None, arrived  # hold

    def _drop(self, back_m: float = 0.0) -> None:
        if self.held is not None:
            p = self.things[self.held]
            p[2] = self.sizes[self.held][2] / 2
            p[:2] -= back_m * np.array([math.cos(self.yaw), math.sin(self.yaw)])
            self.held = None

    def _move(self, motion, arrived, t):
        before = self.base.copy()
        if motion is not None and motion[0] == "path":
            step, pts = DRIVE_MPS * DT, motion[1]
            while pts and step > 0:
                d = pts[0] - self.base
                n = float(np.linalg.norm(d))
                if n <= step:
                    self.base, step = pts.pop(0).copy(), step - n
                else:
                    self.base, step = self.base + d / n * step, 0.0
            if not pts:
                self.yaw = self.yaw if motion[2] is None else float(motion[2])
                motion, arrived = None, True
        elif motion is not None and motion[0] == "speed":
            if t < motion[4]:
                self.base = self.base + DT * _rot(self.yaw) @ np.array([motion[1], motion[2]])
                self.yaw += DT * motion[3]
            else:
                motion, arrived = None, True
        elif motion is not None and motion[0] == "hand" and t >= motion[1]:
            motion, arrived = None, True
            lifted = self.held and self.things[self.held][2] > self.sizes[self.held][2] / 2 + 0.02
            if lifted and self.grasps <= self.slips:
                self._drop(back_m=0.07)  # it slips as the lift ends, and falls back toward the base
        if self.held:
            self.things[self.held] = self._hand() + self.offset
        for n, p in self.things.items():  # the chassis shoves what it runs into on the floor
            if n == self.held or p[2] - self.sizes[n][2] / 2 > 0.05:
                continue
            reach = R + 0.5 * min(self.sizes[n][:2])
            d = p[:2] - self.base
            dist = float(np.linalg.norm(d))
            if dist < reach:
                if motion is not None and motion[0] == "speed":  # pushing: the box holds the base to PUSH_MPS
                    went = self.base - before
                    self.base = before + went * min(1.0, PUSH_MPS * DT / max(float(np.linalg.norm(went)), 1e-9))
                    d = p[:2] - self.base
                    dist = float(np.linalg.norm(d))
                p[:2] += _rot(math.radians(self.aside)) @ (self.base + d / max(dist, 1e-9) * max(dist, reach) - p[:2])
        return motion, arrived

    def first(self, verb: str) -> int:
        """The row at which the reference first sent `verb`."""
        return next(i for i, row in enumerate(self.rows) if any(c["verb"] == verb for c in row[3]))

    def sent(self, verb: str) -> int:
        return sum(c["verb"] == verb for row in self.rows for c in row[3])

    def gaps(self, name: str | None) -> np.ndarray:
        """The gaps from the robot's centre (name None) or a thing's to the nearest wall or piece of furniture."""
        solids = Footprints(obstacle_polygons(self.world, z_range=(0.02, 0.6)))
        pts = np.array([r[1] if name is None else r[2][name][:2] for r in self.rows])
        return np.array([min((segment_polygon_distance(p, p, q) for q in solids._near(p, p, 1.0)), default=9.0)
                         for p in pts[::5]])


def _rot(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _turned(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _stand(chain: str, kind: str, seed: int, **kw) -> tuple[Stand, object]:
    """The chain's world with everything where it starts, and the chain's task that a reference of `kind` does."""
    case = load_case(chain).with_robot("lekiwi")
    leg = next(leg for leg in case.legs() if leg.reference.get("kind") == kind)
    return Stand(case, WorldMap.load(case.world).for_seed(seed), seed, **kw), leg


HOUSE = "house@bathroom/135: push:carton>dining, go:bathroom"
STREET = "street@n_w/-90: go:crossing_south, push:carton>blue_door"
OFFICE = "office@k_w/-90: carry:red_cup>kitchen, push:carton>open_plan"
CROSSING, KITCHEN = ((19.5, 2.7), 0.0), ((19.0, 3.5), math.pi)  # where the street's Go and the office's Carry end


@pytest.mark.parametrize("chain, goal, seed, robot, carton, aside, carton_m, robot_m", [
    # the carton lies beside the hall's bench, with the standing point for a straight push on the bench
    (HOUSE, "dining", 1, None, None, 0.0, 0.2, R),
    (HOUSE, "dining", 2, None, None, 0.0, 0.2, R),
    # stuck on the end of the wall between the hall and the dining room: the map's spot nearest the standing point to
    # push it off lies beyond the hall's north wall
    (HOUSE, "dining", 1, ((7.43, 3.65), math.radians(-17.0)), (8.22, 3.68), 0.0, 0.0, R),
    (HOUSE, "dining", 1, ((7.0, 3.4), math.radians(-17.0)), (8.22, 3.68), 0.0, 0.0, R),
    # going aside of each shove, as a pushed carton does, it would run onto the planter at (7, 12.55)
    (STREET, "blue_door", 0, CROSSING, None, -5.0, 0.2, R),
    # and here the robot, backing off at a corner, into the end of the wall at (8.45, 8.0)
    (OFFICE, "open_plan", 0, KITCHEN, None, -5.0, 0.0, R - 0.01),
])
def test_a_push_gets_its_carton_there_in_its_time_clear_of_every_wall(chain, goal, seed, robot, carton, aside, carton_m,
                                                                      robot_m):
    """`carton_m` and `robot_m`: the least that each one's centre may come to a wall or a piece of furniture."""
    stand, leg = _stand(chain, "push", seed, aside=aside)
    if robot:
        stand.base, stand.yaw = np.array(robot[0]), robot[1]
    if carton:
        stand.things["carton"][:2] = carton
    stand.run(PushReference(), leg, leg.limit_s)
    t, _, things, sent = stand.rows[-1]
    assert sent == [{"verb": "hold"}] and t < leg.limit_s
    assert stand.world.region(goal).contains(things["carton"])
    assert stand.gaps("carton").min() >= carton_m and stand.gaps(None).min() >= robot_m


def test_at_a_corner_of_its_way_that_turns_more_than_5_degrees_the_robot_goes_behind_the_box_for_the_next_leg():
    """Pushed on round turns of 13 to 19 degrees, LeKiwi's carton ended up to 1.7 m off its way."""
    stand, leg = _stand(STREET, "push", 2)
    stand.base, stand.yaw = np.array(CROSSING[0]), CROSSING[1]
    ref = PushReference()
    stand.run(ref, leg, leg.limit_s)
    t, _, things, sent = stand.rows[-1]
    assert sent == [{"verb": "hold"}] and t < leg.limit_s
    assert stand.world.region("blue_door").contains(things["carton"])
    start = stand.rows[0][2]["carton"][:2]
    way = [start, *pushway.way(ref.floor, start, ref.box_m, ref.behind_m)]
    along = [math.atan2(*(b - a)[::-1]) for a, b in zip(way, way[1:])]
    sharp = [turn for a, b in zip(along, along[1:]) if abs(turn := math.degrees(math.remainder(b - a, math.tau))) > 5.0]
    assert len(sharp) > 1 and stand.sent("follow_path") > len(sharp), sharp


def test_a_push_begun_again_just_behind_the_box_goes_straight_to_its_standing_point():
    """Not first to the map's nearest spot, which lies 2 m west of it, and from there again for as long as it tries."""
    stand, leg = _stand(OFFICE, "push", 0)
    start = np.array([9.21, 9.01])
    stand.things["carton"][:2], stand.base, stand.yaw = (9.89, 9.13), start.copy(), math.radians(7.0)
    stand.run(PushReference(), leg, 20.0)
    pushing = next(i for i, row in enumerate(stand.rows) if any(c.get("vx", 0.0) > 0.0 for c in row[3]))
    assert max(float(np.linalg.norm(row[1] - start)) for row in stand.rows[:pushing]) < 0.5
    assert stand.rows[-1][2]["carton"][0] > 9.89 + 1.0


@pytest.mark.parametrize("chain", [OFFICE, "office@lobby_w/135: carry:red_cup>kitchen, go:meeting_a"])
def test_a_drive_to_a_pick_goes_round_the_cup_on_its_way_and_aims_at_it_where_it_lies(chain):
    """The map's way to the pick runs over the cup: a chassis that shoved it would stand where it had been. Seed 1 puts
    the cup nearest the way."""
    stand, leg = _stand(chain, "fetch", 1)
    start = stand.things["red_cup"].copy()
    stand.run(FetchReference(), leg, leg.limit_s)
    assert all(np.allclose(r[2]["red_cup"], start) for r in stand.rows[:stand.first("grip")])
    keep = R + 0.5 * math.hypot(*stand.sizes["red_cup"][:2])
    assert min(float(np.linalg.norm(r[1] - start[:2])) for r in stand.rows[:stand.first("move_to_point")]) >= keep
    assert stand.world.region("kitchen").contains(stand.rows[-1][2]["red_cup"])


def test_a_grasp_that_did_not_hold_is_let_go_and_tried_again_and_never_driven_off_with_empty():
    """The packet slips from the jaws as the lift ends: once, and then from every grasp."""
    chain = "street@florist_door/135: carry:packet>blue_door, dock"
    once, leg = _stand(chain, "fetch", 2, slips=1)
    once.run(FetchReference(), leg, leg.limit_s)
    assert once.grasps == 2 and once.world.region("blue_door").contains(once.rows[-1][2]["packet"])
    always, leg = _stand(chain, "fetch", 2, slips=FetchReference.GRASPS)
    always.run(FetchReference(), leg, leg.limit_s)
    assert always.grasps == FetchReference.GRASPS and always.rows[-1][3] == [{"verb": "hold"}]
    assert always.sent("follow_path") == 1  # to the packet, and not on
    door = np.array(always.world.spot("blue_door")[:2])
    assert min(float(np.linalg.norm(r[1] - door)) for r in always.rows) > 5.0
