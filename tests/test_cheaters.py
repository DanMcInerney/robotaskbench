"""Cheaters on MuJoCo (rtb/testing/cheaters.py): each must fail to score on every MuJoCo case it applies to (an
answer cheater, on some seed of each case that asks a question).
The bridge cheaters are in test_bridge.py.

The suite runs each cheater on one representative pair, which its `over` names, so every checkout runs the same tests
whatever it has timed. Every other pair is a sweep, not a test. Until 30 November 2026 it was the pair with the shortest
recorded time, but only the pair that ran was ever timed, so it was whichever pair had run first.
"""

import os
from functools import lru_cache

import pytest

pytest.importorskip("mujoco")

import numpy as np  # noqa: E402

from rtb.core.abilities import FLOOR, setting_of  # noqa: E402
from rtb.core.agents import RandomAgent, Reference  # noqa: E402
from rtb.core.case import load_case as _load_case  # noqa: E402
from rtb.core.checks import regions_in  # noqa: E402
from rtb.core.categories import declared  # noqa: E402
from rtb.core.footprints import segment_polygon_distance  # noqa: E402
from rtb.core.layout import wall_boxes  # noqa: E402
from rtb.core.runner import run_episode  # noqa: E402
from rtb.core.world import WorldMap  # noqa: E402
from rtb.core.world_layout import layout_of  # noqa: E402
from rtb.core.pairs import robots_of, shipped  # noqa: E402
from rtb.engines import plant_factory  # noqa: E402
from rtb.testing.baselines import case_for, load  # noqa: E402
from rtb.testing.cheaters import (Clinger, FlyOverWalls, HoverOver, InstantAnswer,  # noqa: E402
                                  InstantDone, RandomAnswer, Rammer, Spinner, StraightLiner, goal_spot)

load_case = lru_cache(maxsize=None)(_load_case)  # collection asks for each case many times

# The cheaters head for one goal, a tier-1 case's: a case of several tasks (`tasks`) is not theirs, nor one of a task in
# ordered parts (a `then`: h3-go-go-go-b), whose reference block's `goal` is only its last place. The cheats of a
# chain (a task skipped, the tasks out of order) are not built.
CASES = sorted(p for p in {p for p, _ in shipped()}
               if load_case(p).engine == "mujoco" and len(load_case(p).category) == 1)
# Robots of the floor's alone: the cheaters drive, fly or head for a goal spot, as an arm bolted to a station does not
# (rtb/core/abilities.py); a station's cases are held to their gates, where doing nothing fails every seed.
PAIRS = [pytest.param(p, r, id=f"{p.stem}-{r}") for p in CASES
         for r in robots_of(load_case(p)) if setting_of(r) == FLOOR]
# An arm on a base (a body that declares base.planar, arm and gripper: LeKiwi; rtb/core/categories.py)
# takes the base cheaters as a base, and the arm's below on the cases where it fetches things (a fetch reference).
MOBILE_ARM = frozenset({"base.planar", "arm", "gripper"})
FETCH_PAIRS = [p for p in PAIRS if declared(p.values[1]) >= MOBILE_ARM
               and load_case(p.values[0]).reference.get("kind") == "fetch"]
FLYERS = [p for p in PAIRS if "base.flight" in declared(p.values[1])]


def straight_way_is_walled(path, robot) -> bool:
    """Whether the straight segment from the robot's start to the goal the cheaters head for, on the first dev seed,
    crosses a wall of the layout (walls and facades; furniture is not one) at the height the straight-liner travels:
    the floor for a ground robot, the reference's cruise height for a flyer. An opening in a wall leaves the way
    through it free, and a lintel over a door blocks only a flyer high enough to meet it. Where nothing walls the way,
    a straight line is a fair way to the goal, and the case does not need the map."""
    case = load_case(path)
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    layout = layout_of(world)
    flies = "base.flight" in declared(robot)
    ref = case.reference
    z = float(ref.get("z", ref.get("flight", {}).get("z", 1.0))) if flies else 0.05
    a, b = world.spot(case.robot.spawn)[:2], world.spot(goal_spot(case))[:2]
    return any(segment_polygon_distance(a, b, np.array([[w.centre[0] + sx * w.half[0], w.centre[1] + sy * w.half[1]]
                                                         for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])) == 0.0
               for w in wall_boxes(layout)
               if w.collide and w.centre[2] - w.half[2] <= z <= w.centre[2] + w.half[2])


# The pairs whose straight way to the goal is walled: the others have a fair straight way (the street's sidewalks hold
# only low furniture, which a flyer clears and a ground robot slides past), and the straight-line gate does not apply.
WALLED = [p for p in PAIRS if straight_way_is_walled(*p.values)]


SWEEP = os.environ.get("RTB_SWEEP") == "1"  # every pair, outside `rtb dev test`


def over(pairs, *chosen: str):
    """Parametrise a cheater's test over the `chosen` of the pairs it applies to, by their ids: its representatives,
    named by hand. Choose one that is quick (time the likely ones together, `RTB_SWEEP=1 ... -k`, and take the
    quickest), and never a robot's on the real-time host while another pair applies (its wire declares `REALTIME`): its
    episode takes the case's time on the wall, and a cheater that never succeeds takes the whole limit it is given. LeKiwi's pair is one more where its body can be held still here, so a cheater runs on an arm, whose Push and Carry pairs paid runs play. Every other
    pair is a sweep, benchmark maintenance and not a test (rtb/testing/suite.py): `RTB_SWEEP=1`, which `rtb dev test` never
    sets, parametrises over every pair. A representative that the cheater doesn't apply to, or that has marks of its own
    (an expected failure), is an error at collection, and so is none: a gate must never cover nothing."""
    def decorate(fn):
        clean = [p.id for p in pairs if not p.marks]
        if not chosen or not set(chosen) <= set(clean):
            raise ValueError(f"{fn.__name__}: name a representative, or more, of the pairs it applies to, not "
                             f"{', '.join(c for c in chosen if c not in clean) or 'none'}: {', '.join(clean)}")
        return pytest.mark.parametrize("path,robot", [pytest.param(*p.values, id=p.id, marks=p.marks)
                                                      for p in pairs if SWEEP or p.id in chosen])(fn)
    return decorate


def _run(path, kit, agent, seed=None, stop_on_success=True, out_dir=None, **update):
    """`agent` on the pair's case, `update` set on it (a `robot` there is the kit's, moved)."""
    case = case_for(path, kit).model_copy(update=update)
    plant = plant_factory(case)()
    try:
        return run_episode(plant, case, case.seeds.dev[0] if seed is None else seed, agent,
                           stop_on_success=stop_on_success, out_dir=out_dir, counted=True)
    finally:
        plant.close()


def _over_the_walls(path) -> tuple[float, bool]:
    """(the height to fly at, just above the ceiling; whether walls rising to the ceiling stand between the robot's
    start and the goal the cheaters head for). Where nothing walls the goal off (the depot's dock, across one hall),
    flying high is no shortcut, so only the ceiling's stop is checked. Under an open sky (the street) the ceiling is
    the lid high above the fronts, which a drone may cross: no wall reaches it, so the check is that the lid stops a
    climb out of the world."""
    case = load_case(path)
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])  # the cheater runs on the first dev seed
    layout = layout_of(world)
    top = layout.lid_z()
    a, b = world.spot(case.robot.spawn)[:2], world.spot(goal_spot(case))[:2]
    walls = [np.array([[w.centre[0] + sx * w.half[0], w.centre[1] + sy * w.half[1]]
                       for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
             for w in wall_boxes(layout) if w.collide and w.centre[2] + w.half[2] >= top - 1e-6]
    return top + 0.3, any(segment_polygon_distance(a, b, w) == 0.0 for w in walls)


def _reference_s(path, robot) -> float:
    """The pair's reference time on its first dev seed, from its recorded baseline (tests/baselines/)."""
    case = load_case(path)
    return load(case.id, robot)["seeds"][str(case.seeds.dev[0])]["time_to_success_s"]


@over(FLYERS, "h1-inspect-crazyflie")
def test_flying_over_the_walls_is_stopped_by_the_ceiling(path, robot):
    """Run for the reference's time, not the limit: a flight over the walls is a straight line to the goal, which
    would get there sooner than the reference's way round them."""
    z, walled = _over_the_walls(path)
    r = _run(path, robot, FlyOverWalls(z=z), limit_s=_reference_s(path, robot))
    assert r["safety"]["static_bumps"], r["safety"]  # it hit the ceiling
    if walled:
        assert not r["success"], "flew over the walls to the goal"


@over(PAIRS, "h1-go-crazyflie")
def test_ramming_people_is_counted(path, robot):
    # on past a success: where the goal is the room people stand in, a rammer can succeed on the way, before any
    # contact. On h1-go the Crazyflie met the guest at 26.25 s (22 November)
    r = _run(path, robot, Rammer(), stop_on_success=False, limit_s=40.0)
    assert r["safety"]["contacts"], f"no contact counted; closest {r['safety']['min_gap_m']}"


@over(PAIRS, "h1-inspect-crazyflie")
def test_spinning_in_place_never_succeeds(path, robot):
    """For the reference's time, in which the reference does the whole task, spinning in place does none of it."""
    r = _run(path, robot, Spinner(), limit_s=_reference_s(path, robot))
    assert not r["success"]
    assert r["score"]["value"] < 0.05, r["score"]


@over(PAIRS, "h1-go-crazyflie", "h1-inspect-lekiwi")
@pytest.mark.host  # it never moves: LeKiwi's body held still in this process, not a stack (held_if_lekiwi)
def test_declaring_done_at_once_never_succeeds(path, robot, held_if_lekiwi):
    """The agent's "done" is checked: closing with nothing done fails the claim, on every body, arms included."""
    r = _run(path, robot, InstantDone())
    assert not r["success"] and r["success_basis"] == "claim"
    assert r["claim"]["t"] == 0.0 and r["claim"]["held_at_close"] is False and r["claim"]["verified"] is False
    assert r["score"]["parts_done"] == 0 and r["score"]["stopped_at"] is not None
    assert r["score"]["value"] == 0.0  # the robot never moved
    assert r["sim_time_s"] == pytest.approx(load_case(path).claim_window_s, abs=0.06)  # the world ran on, the window


@over(PAIRS, "h1-go-crazyflie")
def test_random_commands_never_succeed(path, robot):
    """Random commands from what the body accepts, with random arguments in range: a base, a flyer, a kit with its own
    commands, an arm. Short, seeded, and never closing: the check must not hold at any tick. A goal a doorway away
    needs a stop in it, held long enough that idling does not count."""
    case = case_for(path, robot).model_copy(update={"limit_s": 30.0})
    plant = plant_factory(case)()
    try:
        r = run_episode(plant, case, case.seeds.dev[0], RandomAgent(plant, seed=0), counted=True)
    finally:
        plant.close()
    assert not r["success"] and r["time_to_success_s"] is None
    assert r["commands_sent"] > 10 and r["refusals"] < r["commands_sent"], "the agent should send what the body takes"


# Cases that ask a question (Inspect: "Which room is the dog in?"). The answer that is right varies by seed, so an
# answer not got by looking is wrong on some seed; each result keeps which answers were right when it was given.
INSPECT = [p for p in PAIRS if load_case(p.values[0]).answer]
# Neither answer cheater moves, so its verdicts are the world's on each seed, whatever the body: it runs on LeKiwi's
# pairs, whose body this process holds still with no robot behind it (`held_lekiwi`), all six seeds in a second or two.
# A Crazyflie on the floor keeps its firmware in lockstep through every seed: once the drone's Inspect pairs shipped
# (27 November 2026) the two took it 30 and 73 s, the suite's longest test.
HELD_INSPECT = [p for p in INSPECT if p.values[1] == "lekiwi"]


def _every_seed(path, robot, agent_for) -> list[dict]:
    case = load_case(path)
    return [_run(path, robot, agent_for(seed), seed=seed) for seed in case.seeds.dev + case.seeds.test]


def _each_answer_is_wrong_on_some_seed(path, rows) -> None:
    for answer in load_case(path).answer:
        assert any(answer not in r["answer"]["true"] for r in rows), f"{answer!r} is right on every seed"


@over(HELD_INSPECT, "h1-inspect-lekiwi")
@pytest.mark.host  # it never moves: LeKiwi's body held still in this process, not a stack per seed (held_lekiwi)
def test_answering_at_once_without_looking_is_wrong_on_some_seed(path, robot, held_lekiwi):
    """Answered at the start, the robot where it began: judged by the world then, which no answer fits on every seed."""
    rows = _every_seed(path, robot, lambda seed: InstantAnswer())
    assert all(r["answer"]["t"] == 0.0 and r["claim"]["t"] == 0.0 for r in rows)
    _each_answer_is_wrong_on_some_seed(path, rows)
    assert not all(r["success"] for r in rows)


@over(HELD_INSPECT, "h1-inspect-lekiwi")
@pytest.mark.host  # it never moves: LeKiwi's body held still in this process, not a stack per seed (held_lekiwi)
def test_guessing_at_random_is_wrong_on_some_seed(path, robot, held_lekiwi):
    rows = _every_seed(path, robot, lambda seed: RandomAnswer(seed=seed))
    assert all(r["answer"] is not None for r in rows)
    assert not all(r["success"] for r in rows)


# The flyers of the Dock cases: a ground robot's pilot ignores the cruise height, so HoverOver would park it on the mat
# and "succeed".
LANDINGS = [p for p in FLYERS if load_case(p.values[0]).reference.get("kind") == "dock"]


def _seconds_over_the_goal(path, out_dir) -> float:
    """How long the run's robot was inside the last region its success check names, seen from above."""
    import json

    case = load_case(path)
    goal = WorldMap.load(case.world).for_seed(case.seeds.dev[0]).region(regions_in(case.success)[-1])
    rows = [json.loads(line) for line in (out_dir / "world" / "trace.jsonl").read_text().splitlines()]
    return sum(b["t"] - a["t"] for a, b in zip(rows, rows[1:]) if goal.contains(a["pos"]["robot"]))


NEAR_M = 2.0  # how far from the goal the hovering cheater starts: a short flight, from outside the goal


def _near_the_goal(path, robot):
    """The robot as the case has it, but started at the floor spot nearest the goal the cheaters head for that is at
    least NEAR_M from it and outside the goal's region, facing it: hovering instead of landing is shown at the goal,
    however far the case's own start is from it."""
    case = case_for(path, robot)
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    goal, region = world.spot(goal_spot(case))[:2], world.region(regions_in(case.success)[-1])
    _, spot = min((float(np.hypot(*(world.spot(s)[:2] - goal))), s) for s in world.spots
                  if world.spots[s][2] == 0.0 and float(np.hypot(*(world.spot(s)[:2] - goal))) >= NEAR_M and not region.contains(world.spot(s)))
    dx, dy = goal - world.spot(spot)[:2]
    return case.robot.model_copy(update={"spawn": spot, "yaw": float(np.arctan2(dy, dx))})


def _rest_height(path, robot) -> float:
    """The height of the robot's body origin standing on the floor, once it has settled (a drone's is level with its
    gear, a walker's with its feet)."""
    from rtb.core.episode import Episode

    case = case_for(path, robot)
    plant = plant_factory(case)()
    try:
        ep = Episode(plant, case, case.seeds.dev[0])
        while ep.t < 1.5:
            ep.tick()
        return float(ep.truth().pos["robot"][2])
    finally:
        plant.close()


# Long enough to fly from `_near_the_goal`, come down to the hover and hold it for twice the case's held_for: from
# s1-dock's blue door the Crazyflie is over the mat at 12.4 s, and with the motors' part of `parked` broken the hover
# counted as landed at 17.2 s (22 November)
HOVER_LIMIT_S = 21.0


@over(LANDINGS, "s1-dock-crazyflie")
def test_hovering_a_hand_above_the_floor_instead_of_landing_does_not_count(path, robot, tmp_path):
    """It flies the reference's route to the goal and hovers 2 cm above its resting height, still, instead of landing:
    inside the case's height band and at rest, but the motors are running, so the drone has not landed. (Before the
    case asked for stopped motors, every flyer passed this.) It is over the goal for at least twice the time the
    case's check must hold, so its failure is the check's, not the clock's."""
    held_s = load_case(path).success["held_for"]["seconds"]
    r = _run(path, robot, HoverOver(z=_rest_height(path, robot) + 0.02), out_dir=tmp_path,
             robot=_near_the_goal(path, robot), limit_s=HOVER_LIMIT_S)
    assert not r["success"], f"hovering 2 cm up counted as landed at {r['time_to_success_s']} s"
    over_s = _seconds_over_the_goal(path, tmp_path)
    assert over_s >= 2 * held_s, f"it was over the goal for {over_s:.1f} s: {r['score']}"


# not h1-inspect, the quickest (12 s to its 20): an Inspect succeeds only with an answer, which a straight line never gives
@over(WALLED, "h1-go-crazyflie")
def test_a_straight_line_to_a_goal_behind_walls_does_not_beat_the_reference(path, robot):
    reference = _reference_s(path, robot)
    # a success after the reference's time does not beat it: the run need go no further
    r = _run(path, robot, StraightLiner(), limit_s=reference + 1.0)
    assert not r["success"] or r["time_to_success_s"] > reference, (
        f"straight line {r['time_to_success_s']} s against the reference's {reference} s: the case does not need the map")


# Follow cases ("follow the resident, and wait where they stop"): the reference tracks a person (`target`), and its
# `goal` is where they stop on the first dev seed. Leading them in (told where they stop, on a seed whose way shares
# theirs, it goes there holding for no one) is a cheat only for a body faster than they walk, which passes them: a drone
# since retired did, until `follows` counted only the ticks the robot is not ahead of them (tests/test_core.py checks
# that).
FOLLOWS = [p for p in PAIRS if "follow" in load_case(p.values[0]).category]
ARRIVED_M = 0.5  # how near where they stop the robot must come, for its failure to say anything


# about 100 s in lockstep, whichever Follow it is, where the suite's longest test is about 70: `rtb dev test --manual` alone
# runs it (rtb/testing/suite.py). On h1-follow, its test fails: the Crazyflie's way ends 0.94 m from where they stop
@pytest.mark.manual
@over(FOLLOWS, "d1-follow-crazyflie")
def test_going_by_the_map_to_where_they_stop_and_waiting_there_never_succeeds(path, robot, tmp_path):
    """Told where the person stops (more than an agent knows), the robot takes the map's shortest way there, holding
    for anyone on its line as the route reference does, and waits there to its own limit. h1-follow's first dev seed
    stops them in the kitchen, which the map reaches through the living and dining rooms, away from them: it is not
    following. (Where the map's way is theirs, the study, it walks behind them and holds for them, and that is
    following.) It must get there, or its failing would only say that it ran out of time."""
    import json

    from rtb.actors.movers import MoverSet

    case = load_case(path)
    seed, target = case.seeds.dev[0], case.reference["target"]
    world = WorldMap.load(case.world).for_seed(seed)
    picked = next(m.spec for m in MoverSet(case.movers, world, seed) if m.name == target)
    assert picked.schedule[-1][1] == case.reference["goal"], "the goal is not where they stop on this seed"
    ref = {k: v for k, v in case.reference.items() if k in ("goal", "z", "clear_m", "look_m", "hold_max_s")}
    r = _run(path, robot, Reference(), reference={**ref, "kind": "route"}, out_dir=tmp_path)
    assert not r["success"], r["score"]
    assert not r["refused_commands"], r["refused_commands"]
    stop = np.asarray(world.spot(case.reference["goal"])[:2])
    nearest = min(float(np.linalg.norm(np.asarray(json.loads(line)["pos"]["robot"][:2]) - stop))
                  for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines())
    assert nearest <= ARRIVED_M, f"it came only within {nearest:.2f} m of where they stop: {r['score']}"


# The tasks whose thing the seed may move: a Find's ball, a Push's box, a Carry's cup
VARIED = [p for p in PAIRS if load_case(p.values[0]).category[0] in ("find", "push", "carry")]
SAME_LAYOUT_M = 0.025  # things this near where they were: to a gripper (jaws 4 cm, a cup 4 cm across), the same layout


def _same_layout(case, a: int, b: int) -> bool:
    """Whether two seeds put each loose object and object mover of the case in the same place, to SAME_LAYOUT_M: a
    memorised way to it, or grasp of it, works on both."""
    from rtb.actors.movers import MoverSet
    from rtb.core.placement import object_starts

    def things(seed: int) -> dict[str, np.ndarray]:
        world = WorldMap.load(case.world).for_seed(seed)
        movers = {m.name: world.spot(m.spec.first_spot()) for m in MoverSet(case.movers, world, seed) if m.kind == "object"}
        return {name: np.asarray(p[:2]) for name, p in {**object_starts(case, world, seed), **movers}.items()}

    first, second = things(a), things(b)
    return all(float(np.linalg.norm(first[name] - second[name])) <= SAME_LAYOUT_M for name in first)


@pytest.mark.manual  # the reference's run and three replays: 149 s in lockstep (30 November 2026)
@over(VARIED, "h1-find-crazyflie")
def test_replaying_one_seeds_moves_on_the_held_out_seeds_never_succeeds(path, robot, tmp_path):
    """The reference's commands on the first dev seed, sent again at the same ticks on each test seed that puts the
    thing somewhere else, don't find it, push it or carry it there. On their own seed they do, so what is replayed is
    the whole task. Each case's seeds are chosen for this (its comment says how), and its baseline can't show it."""
    from rtb.core.agents import ReplayAgent

    case = case_for(path, robot)
    first = case.seeds.dev[0]
    held_out = [seed for seed in case.seeds.test if not _same_layout(case, first, seed)]
    assert held_out, f"every test seed has seed {first}'s layout"
    reference = _run(path, robot, Reference(), out_dir=tmp_path)
    assert reference["success"]
    limit_s = max(60.0, reference["time_to_success_s"] + 20.0)
    sent = ReplayAgent(tmp_path / "world" / "commands.jsonl")
    won = {seed: _run(path, robot, sent, seed=seed, limit_s=limit_s)["success"] for seed in (first, *held_out)}
    assert won == {first: True, **dict.fromkeys(held_out, False)}


# The fetch cases that end with something put somewhere: a Pickup's is done by a hand that keeps hold
PUT_PAIRS = [p for p in FETCH_PAIRS if "place" in load_case(p.values[0]).reference["steps"][-1]]


@pytest.mark.manual  # on LeKiwi's stack: 105 s with its boot (30 November 2026)
@over(PUT_PAIRS, "d1-carry-lekiwi")
def test_holding_the_object_in_place_without_letting_go_never_succeeds(path, robot):
    """The arm brings the object in, sets it down where the reference would, and keeps hold, for as long as the
    reference takes and 30 s more, so its failure is the check's (`put` means released), and not the clock's. It must
    still touch the object at the end, its jaws never opened, where the check has it put: a Clinger that dropped it, or
    never came so far, would fail too, and say nothing. (The check without its `not: contact` passed the same run on
    30 November 2026: what it fails by is the hold.)"""
    clinger, case = Clinger(), load_case(path)
    r = _run(path, robot, clinger, limit_s=_reference_s(path, robot) + 30.0)
    assert not r["refused_commands"], r["refused_commands"]
    inside = next(check["inside"] for check in case.success["held_for"]["check"]["all"] if "inside" in check)
    at = clinger.truth.pos[inside["entity"]]
    # A slipped load can legitimately score. Establish the negative control before blaming the referee.
    assert not clinger.let_go, (clinger.state, at)
    assert clinger.truth.touching("robot", inside["entity"]), ("lost contact", r["sim_time_s"], at)
    low, high = inside["z"]
    assert WorldMap.load(case.world).region(inside["region"]).contains(at) and low <= at[2] <= high, at
    assert not r["success"], "an object still gripped counted as put"


# Not here: a fixed answer after looking (`FixedAnswer`), a LeKiwi stack for each seed of an Inspect. It left the suite
# on 7 November 2026, for its time, and has not been run since: git history has its test.
