"""LeKiwi's Carry and Push references from the starts of drawn chains (rtb/core/references/arm.py, push.py,
pushway.py), which a tier-1 case never has. Wave 3's chains failed from such starts on a DGX Spark (29 November 2026): a
carton lying beside the hall's bench, with the standing point for a straight push on the bench; a drive to the pick
that ran over the cup it was to pick; a packet that slipped from the jaws as the lift ended, and was not missed.

LeKiwi runs only on the real-time host, as a stack (`rtb dev gates` runs these chains there). Here each reference runs
through its own `reset` and `act`, from the chain's start, against `Stand`: a kinematic stand-in for the world, the
base going where its commands send it at LeKiwi's pace, the hand where it is sent, a closed grip holding what it closes
on, and the chassis shoving what it runs into. What the tests read is the run's outcome: where the things end, how near
the walls, the furniture and the things the robot and its box came, and the reference's states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.checks.state import State
from rtb.core.footprints import Footprints, obstacle_polygons
from rtb.core.pairs import case_for
from rtb.core.placement import object_starts
from rtb.core.references import pushway
from rtb.core.references.arm import FetchReference, Going, Letting
from rtb.core.references.push import PushReference, Pushing
from rtb.core.world import WorldMap

pytestmark = pytest.mark.contract

CASES = Path(__file__).resolve().parents[1] / "cases"

DT = 0.1
DRIVE_MPS = 0.26  # LeKiwi's pace along a path (a DGX Spark's traces, 29 November 2026)
PUSH_MPS = 0.155  # and pushing a carton
R = 0.17  # its footprint's radius
GRIP_M = 0.06  # a grip closed with the hand point this near an object's centre, across and up, holds it


@dataclass
class Stand:
    """The world a reference acts on here: LeKiwi's base, hand and grip, and the case's loose things, kinematic (the
    module's text). `slips`: the grasps whose object falls from the jaws as their lift ends. `aside`: the degrees to the
    left of each shove that a shoved thing goes (a pushed carton goes aside: 0.2 to 0.3 m on a long push on a DGX Spark)."""

    case: object
    world: WorldMap
    seed: int
    slips: int = 0
    aside: float = 0.0
    base: np.ndarray = None
    yaw: float = 0.0
    hand: np.ndarray = field(default_factory=lambda: np.array([0.26, 0.0, 0.2]))  # ahead, aside and up, in the base's frame
    held: str | None = None
    grasps: int = 0
    rows: list = field(default_factory=list)  # each tick: t, the base, the things, the reference's state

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
            truth = State(t=t, pos={"robot": np.array([*self.base, 0.0]), **{n: p.copy() for n, p in self.things.items()}},
                          radius={"robot": R}, contacts={frozenset(("robot", self.held))} if self.held else set(),
                          engine_contacts=True,
                          extra={"robots": {"robot": {"yaw": self.yaw}},
                                 "objects": {n: {"touching_static": n != self.held} for n in self.things},
                                 "object_frames": {n: _turned(a) for n, a in self.turns.items()}})
            obs = {"t": t, "pose": np.array([*self.base, 0.0, self.yaw]), "arrived": arrived,
                   "sensors": {"hand": {"x": hand[0], "y": hand[1], "z": hand[2], "yaw": self.yaw}}}
            out = agent.act(obs, truth)
            self.rows.append((t, self.base.copy(), {n: p.copy() for n, p in self.things.items()},
                              type(agent.state).__name__))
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
            if self.held and self.grasps <= self.slips and self.things[self.held][2] > self.sizes[self.held][2] / 2 + 0.02:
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

    def gaps(self, name: str | None) -> np.ndarray:
        """Each tick's gap from the robot's centre (name None) or a thing's to the nearest wall or piece of furniture."""
        solids = Footprints(obstacle_polygons(self.case, self.world, z_range=(0.02, 0.6)))
        pts = np.array([r[1] if name is None else r[2][name][:2] for r in self.rows])
        return np.array([min(_gap(p, q) for q in solids._near(p, p, 1.0)) if solids._near(p, p, 1.0) else 9.0
                         for p in pts[::5]])


def _rot(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def _turned(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _gap(p, poly) -> float:
    from rtb.core.footprints import segment_polygon_distance

    return segment_polygon_distance(p, p, poly)


def _first(chain: str, kind: str):
    case = load_case(chain).with_robot("lekiwi")
    return case, next(leg for leg in case.legs() if leg.reference.get("kind") == kind)


@pytest.mark.parametrize("seed", [1, 2])
def test_a_push_from_beside_the_hall_bench_goes_round_it_to_the_dining_room_clear_of_every_wall(seed):
    """Chain 01 (house@bathroom/135: push:carton>dining, go:bathroom) failed on seeds 1 and 2 on a DGX Spark: the carton lies
    beside the hall's bench, the standing point for a straight push was on the bench, and the robot crept against it
    until the time ran out. The way is now worked out on the floor (pushway.py): a first short push from a side the
    robot fits at, then out of the hall by its doorway. The carton gets to the dining room in the Push's 240 s, its
    centre never within its half side of a wall or a piece of furniture (as the stand-in pushes it: a disc), nor the
    robot's within its radius (a straight push here: 5 and 12 cm from the bench)."""
    case, leg = _first("house@bathroom/135: push:carton>dining, go:bathroom", "push")
    world = WorldMap.load(case.world).for_seed(seed)
    stand = Stand(case, world, seed)
    stand.run(PushReference(), leg, leg.limit_s)
    t, _, things, state = stand.rows[-1]
    assert state == "Done" and t < leg.limit_s
    assert world.region("dining").contains(things["carton"])
    assert stand.gaps("carton").min() >= 0.2 and stand.gaps(None).min() >= R


@pytest.mark.parametrize("robot", [(7.43, 3.65), (7.0, 3.4)])
def test_a_carton_stuck_on_the_end_of_a_wall_is_pushed_off_it_from_where_the_robot_walks_round_it(robot):
    """Chain 01, seed 1, on a DGX Spark (29 November 2026, at 01a0b916): the carton drifted 0.3 m off its way and stuck on
    the end of the wall between the hall and the dining room, 1.1 m from its goal. Pushed off it to the south-east, the
    robot's standing point lay 0.65 m north-west of it, and the spot nearest that point (corr_study) lay beyond the
    hall's north wall: the robot went round by the dining room and the corridor, 10 m, and stood against that wall
    until the time ran out. From where it stood then, 0.5 m from the standing point, the robot now goes straight there;
    from 1.2 m back it walks there across the floor round the carton. Either way it keeps its radius from every wall,
    and the carton gets to the dining room."""
    case, leg = _first("house@bathroom/135: push:carton>dining, go:bathroom", "push")
    world = WorldMap.load(case.world).for_seed(1)
    stand = Stand(case, world, 1)
    stand.things["carton"][:2], stand.base, stand.yaw = (8.22, 3.68), np.array(robot), math.radians(-17.0)
    stand.run(PushReference(), leg, leg.limit_s)
    t, _, things, state = stand.rows[-1]
    assert state == "Done" and t < leg.limit_s
    assert world.region("dining").contains(things["carton"])
    assert stand.gaps(None).min() >= R


def test_at_a_corner_of_its_way_that_turns_more_than_5_degrees_the_robot_goes_behind_the_box_for_the_next_leg():
    """Chain 09 (street@n_w/-90: go:crossing_south, push:carton>blue_door) on a DGX Spark (29 November 2026, at a7d80c97):
    at its way's first corner the reference pushed on round turns of 13 to 19 degrees, as it then did up to 20. The
    carton first went the wrong way, came round at 0.3 to 1.7 degrees a second and ended 0.2 to 1.7 m off its way; on
    seed 2 it stuck on a parked car until the time ran out (chain 01's seed 1 stuck so on the end of a wall, after 15).
    From the crossing, the robot now goes behind the carton again at each corner that turns more than 5 degrees, and the
    carton gets to the blue door."""
    case, leg = _first("street@n_w/-90: go:crossing_south, push:carton>blue_door", "push")
    world = WorldMap.load(case.world).for_seed(2)
    stand = Stand(case, world, 2)
    stand.base, stand.yaw = np.array([19.5, 2.7]), 0.0
    ref = _Kept(PushReference())
    stand.run(ref, leg, leg.limit_s)
    t, _, things, state = stand.rows[-1]
    assert state == "Done" and t < leg.limit_s
    assert world.region("blue_door").contains(things["carton"])
    turns = [math.degrees(math.acos(float(np.clip(a.u @ b.u, -1.0, 1.0)))) for a, b in zip(ref.states, ref.states[1:])
             if isinstance(a, Pushing) and isinstance(b, Pushing) and a.to is not b.to]
    assert all(turn <= 5.0 for turn in turns), turns


def test_a_carton_gone_aside_toward_a_planter_is_pushed_on_from_where_it_lies_and_keeps_clear_of_it():
    """A pushed carton goes aside of its way: 0.2 to 0.3 m on a long push on a DGX Spark (29 November 2026; tier-1 pushes
    and chains 01 and 09, at 01a0b916 and a7d80c97), and a way's leg passes a corner by little more than its half
    diagonal. Going 5 degrees to the right of each shove on the stand-in, chain 09's carton (street@n_w/-90:
    go:crossing_south, push:carton>blue_door) ran onto the planter at (7, 12.55), the robot after it. Once the carton,
    going on along its leg, would pass a footprint nearer than its half diagonal, the reference now pushes along its way
    from where it lies: the carton's centre keeps 0.2 m from every footprint, the robot's its radius, and the carton
    gets to the blue door."""
    case, leg = _first("street@n_w/-90: go:crossing_south, push:carton>blue_door", "push")
    world = WorldMap.load(case.world).for_seed(0)
    stand = Stand(case, world, 0, aside=-5.0)
    stand.base, stand.yaw = np.array([19.5, 2.7]), 0.0  # at the crossing, after the Go
    stand.run(PushReference(), leg, leg.limit_s)
    t, _, things, state = stand.rows[-1]
    assert state == "Done" and t < leg.limit_s
    assert world.region("blue_door").contains(things["carton"])
    assert stand.gaps("carton").min() >= 0.2 and stand.gaps(None).min() >= R


def test_a_push_begun_again_just_behind_the_box_goes_straight_to_its_standing_point():
    """Chain 05 (office@k_w/-90: carry:red_cup>kitchen, push:carton>open_plan), on the stand-in: backed off the carton
    at its way's corner by the open plan to go behind it for the leg east, the robot stood 0.13 m from its standing
    point, and the map's spot nearest that point lay 2 m west. Its way there dropped the standing point (within 0.2 m
    of where it stood) and kept the spot: it drove 2 m from the carton and pushed from there, and 10 s on had not
    reached it, five times over, until its tries ran out. It now goes straight to the standing point and pushes the
    carton on."""
    case, leg = _first("office@k_w/-90: carry:red_cup>kitchen, push:carton>open_plan", "push")
    world = WorldMap.load(case.world).for_seed(0)
    stand = Stand(case, world, 0)
    start = np.array([9.21, 9.01])
    stand.things["carton"][:2], stand.base, stand.yaw = (9.89, 9.13), start.copy(), math.radians(7.0)
    stand.run(PushReference(), leg, 20.0)
    pushing = next(i for i, row in enumerate(stand.rows) if row[3] == "Pushing")
    assert max(float(np.linalg.norm(row[1] - start)) for row in stand.rows[:pushing]) < 0.5
    assert stand.rows[-1][2]["carton"][0] > 9.89 + 1.0


def test_backing_off_at_a_corner_past_the_end_of_a_wall_the_robot_keeps_clear_of_it():
    """Chain 05 (office@k_w/-90: carry:red_cup>kitchen, push:carton>open_plan), seed 0, on a DGX Spark (29 November 2026, at
    a7d80c97): the carton went aside as it was pushed past the end of the wall at (8.45, 8.0), and at its way's first
    corner the robot backed off 0.4 m straight back, to go behind the carton for the leg east, into that wall's end.
    Going 5 degrees to the right of each shove on the stand-in, the robot backing so came 0.12 m from it. It now backs
    off only as far as it keeps clear: from where the Carry left it in the kitchen, the robot keeps its radius from
    every footprint, and the carton gets to the open plan."""
    case, leg = _first("office@k_w/-90: carry:red_cup>kitchen, push:carton>open_plan", "push")
    world = WorldMap.load(case.world).for_seed(0)
    stand = Stand(case, world, 0, aside=-5.0)
    stand.base, stand.yaw = np.array([19.0, 3.5]), math.pi  # where the Carry left it
    stand.run(PushReference(), leg, leg.limit_s)
    t, _, things, state = stand.rows[-1]
    assert state == "Done" and t < leg.limit_s
    assert world.region("open_plan").contains(things["carton"])
    assert stand.gaps(None).min() >= R


class _Kept:
    """A reference's `reset` and `act`, passed through, with its state after each tick kept (`states`)."""

    def __init__(self, agent):
        self.agent, self.states = agent, []

    def reset(self, case, world, obs):
        self.agent.reset(case, world, obs)

    def act(self, obs, truth=None):
        out = self.agent.act(obs, truth)
        self.states.append(self.agent.state)
        return out

    @property
    def state(self):
        return self.agent.state


def test_every_tier_1_push_goes_straight_at_its_goal_as_it_always_did():
    """Each shipped Push case's carton, from every seed's start, has the goal alone for its way: the straight line to it
    keeps clear and the robot stands behind it. So its reference sets out as it did before the way was worked out (the
    first command, a path to behind the box facing the goal), and its recorded baseline holds."""
    for name in ("h1", "o1", "s1", "d1"):
        case = case_for(load_case(CASES / f"{name}-push.yaml"), "lekiwi")
        for seed in case.seeds.dev + case.seeds.test:
            world = WorldMap.load(case.world).for_seed(seed)
            stand = Stand(case, world, seed)
            ref = PushReference()
            stand.run(ref, case, DT / 2)
            goal = world.spot(case.reference["goal"])[:2]
            box = stand.things[case.reference["object"]][:2]
            assert np.allclose(ref.state.to, goal), (name, seed)
            assert np.allclose(ref.state.u, (goal - box) / np.linalg.norm(goal - box)), (name, seed)
            way = pushway.way(ref.floor, box, ref.box_m, ref.behind_m)
            assert len(way) == 1 and np.allclose(way[0], goal), (name, seed)


@pytest.mark.parametrize("chain", ["office@k_w/-90: carry:red_cup>kitchen, push:carton>open_plan",
                                   "office@lobby_w/135: carry:red_cup>kitchen, go:meeting_a"])
def test_a_drive_to_a_pick_goes_round_the_cup_on_its_way_and_aims_at_it_where_it_lies(chain):
    """Chains 05 and 06 failed on a DGX Spark: from their starts the graph's way to the pick's `via` (op_mid to op_e) runs over
    the cup, which lies a metre east of op_mid; the chassis shoved it, and the reference stood where it had been and
    tipped it. The drive now goes round it, the cup untouched until the jaws close on it, and the cup is put down in the
    kitchen (seed 1, whose cup lies nearest the way)."""
    case, leg = _first(chain, "fetch")
    world = WorldMap.load(case.world).for_seed(1)
    stand = Stand(case, world, 1)
    start = stand.things["red_cup"].copy()
    stand.run(FetchReference(), leg, leg.limit_s)
    before = stand.rows[:[r[3] for r in stand.rows].index("Grasping")]  # the drive to `via`, and in to the cup
    assert all(np.allclose(r[2]["red_cup"], start) for r in before)
    keep = R + 0.5 * math.hypot(*stand.sizes["red_cup"][:2])
    assert min(float(np.linalg.norm(r[1] - start[:2])) for r in before if r[3] == Going.__name__) >= keep
    assert world.region("kitchen").contains(stand.rows[-1][2]["red_cup"])


def test_a_grasp_that_did_not_hold_is_let_go_and_tried_again_and_the_last_one_holds():
    """Chain 10 (street@florist_door/135: carry:packet>blue_door, dock) failed on a DGX Spark's seed 2: the packet slipped
    from the jaws as the lift ended, and the reference drove to the blue door with nothing. It reads whether its grasp
    held (the referee's `holds`): one that did not is let go and tried again, and the packet is put down on the blue
    door's step. A packet that slips from every grasp, GRASPS of them, is left: it holds where it is, never driving to
    the door empty."""
    case, leg = _first("street@florist_door/135: carry:packet>blue_door, dock", "fetch")
    world = WorldMap.load(case.world).for_seed(2)
    once = Stand(case, world, 2, slips=1)
    once.run(FetchReference(), leg, leg.limit_s)
    states = [r[3] for r in once.rows]
    assert Letting.__name__ in states and once.grasps == 2
    assert world.region("blue_door").contains(once.rows[-1][2]["packet"])
    always = Stand(case, world, 2, slips=FetchReference.GRASPS)
    always.run(FetchReference(), leg, leg.limit_s)
    assert always.grasps == FetchReference.GRASPS and always.rows[-1][3] == "Holding"
    went = [r[3] for r in always.rows]
    assert "Putting" not in went and "Going" not in went[went.index("Aiming"):]  # one drive: to the packet, not on
    door = np.array(world.spot("blue_door")[:2])
    assert min(float(np.linalg.norm(r[1] - door)) for r in always.rows) > 5.0
