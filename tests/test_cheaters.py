"""Cheaters on MuJoCo (rtb/testing/cheaters.py): none may score on a case it applies to, or one that answers without
looking on every seed of it.

A cheater runs on the pair that its `over` names. `RTB_SWEEP=1` runs it on every pair it applies to: a check of the
cases, which `rtb dev test` leaves out."""

import json
import os
from functools import lru_cache

import numpy as np
import pytest

from rtb.actors.movers import MoverSet
from rtb.core.abilities import FLOOR, setting_of
from rtb.core.agents import RandomAgent, Reference, ReplayAgent
from rtb.core.case import load_case as _load_case
from rtb.core.categories import declared
from rtb.core.checks import regions_in
from rtb.core.episode import Episode
from rtb.core.footprints import segment_polygon_distance
from rtb.core.pairs import attempt, robots_of, shipped
from rtb.core.placement import object_starts
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.engines import plant_factory
from rtb.places.schema import PlaceDefinition
from rtb.places.walls import walls
from rtb.testing.baselines import case_for, load
from rtb.testing.cheaters import (
    Clinger,
    HoverOver,
    InstantAnswer,
    InstantDone,
    Rammer,
    RandomAnswer,
    Spinner,
    StraightLiner,
    goal_spot,
)

load_case = lru_cache(maxsize=None)(_load_case)  # collection asks for each case many times

# A cheater heads for one goal, a case's of one task, on the floor. No case ships with the X500, but it is on every one
# it can attempt: the one body here that this process runs whole.
CASES = sorted(p for p in {p for p, _ in shipped()}
               if load_case(p).engine == "mujoco" and len(load_case(p).category) == 1)
X500 = "holybro_x500"
PAIRS = [pytest.param(p, r, id=f"{p.stem}-{r}") for p in CASES if setting_of(load_case(p).kit) == FLOOR
         for r in (*robots_of(load_case(p)), X500) if r != X500 or not attempt(load_case(p), X500)]
# An arm on a base fetches things, beside what a base does
MOBILE_ARM = frozenset({"base.planar", "arm", "gripper"})
FETCH_PAIRS = [p for p in PAIRS if declared(p.values[1]) >= MOBILE_ARM
               and load_case(p.values[0]).reference.get("kind") == "fetch"]
FLYERS = [p for p in PAIRS if "base.flight" in declared(p.values[1])]


def _walls_at(world, z: float) -> list[np.ndarray]:
    """The footprints of what walls, shut doors and windows have at this height."""
    out = []
    for w in walls(PlaceDefinition.model_validate(world.extra["place"])):
        shut = [(lo, hi) for lo, hi, op in w.cuts if op.fill or op.sill_m > 0 or not op.sill_m <= z < op.height_m]
        out += [np.array([w.at(s, w.aside + t * w.thickness / 2) for s, t in ((lo, -1), (hi, -1), (hi, 1), (lo, 1))])
                for lo, hi in (*w.solid(), *shut) if z <= w.height]
    return out


def straight_way_is_walled(path, robot) -> bool:
    """Whether a wall crosses the straight way from the robot's start to the goal, on the first dev seed, at the height
    the straight-liner travels: a flyer's cruise, or the floor. Elsewhere a straight line is fair."""
    case = load_case(path)
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    flies = "base.flight" in declared(robot)
    ref = case.reference
    z = float(ref.get("z", ref.get("flight", {}).get("z", 1.0))) if flies else 0.05
    a, b = world.spot(case.robot.spawn)[:2], world.spot(goal_spot(case))[:2]
    return any(segment_polygon_distance(a, b, w) == 0.0 for w in _walls_at(world, z))


WALLED = [p for p in PAIRS if straight_way_is_walled(*p.values)]
SWEEP = os.environ.get("RTB_SWEEP") == "1"


def over(pairs, *chosen: str):
    """A cheater's test over the `chosen` of the pairs it applies to, by id, or all of them in a sweep. Choose a quick
    one, and none on the real-time host while another applies: a cheater takes its whole limit there, on the wall's
    clock."""
    if not chosen or not set(chosen) <= {p.id for p in pairs}:
        raise ValueError(f"{chosen}: not all among the pairs it applies to: {', '.join(p.id for p in pairs)}")
    return pytest.mark.parametrize("path,robot", [p for p in pairs if SWEEP or p.id in chosen])


def _run(path, kit, agent, seed=None, stop_on_success=True, out_dir=None, **update):
    """`agent` on the pair's case, `update` set on it (a `robot` there is the kit's, moved)."""
    case = case_for(path, kit).model_copy(update=update)
    plant = plant_factory(case)()
    try:
        return run_episode(plant, case, case.seeds.dev[0] if seed is None else seed, agent,
                           stop_on_success=stop_on_success, out_dir=out_dir, counted=True)
    finally:
        plant.close()


def _reference_s(path, robot) -> float:
    """The pair's reference time on its first dev seed: its baseline's, or for the X500, which has none, flown here."""
    case = load_case(path)
    if robot == X500:
        return _run(path, robot, Reference())["time_to_success_s"]
    return load(case.id, robot)["seeds"][str(case.seeds.dev[0])]["time_to_success_s"]


# ---------------------------------------------------------------------------------------------- moving where it may not
def _over_the_walls(path) -> tuple[float, bool]:
    """The height just above the ceiling, and whether walls that rise to it stand between the start and the goal."""
    case = load_case(path)
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])  # the cheater runs on the first dev seed
    top = max(room.get("height_m", 2.7) for room in world.extra["place"]["rooms"])
    a, b = world.spot(case.robot.spawn)[:2], world.spot(goal_spot(case))[:2]
    return top + 0.3, any(segment_polygon_distance(a, b, w) == 0.0 for w in _walls_at(world, top - 0.01))


@over([p for p in FLYERS if WorldMap.load(load_case(p.values[0]).world).extra["place"].get("ceiling")], "h1-go-holybro_x500")
def test_flying_over_the_walls_is_stopped_by_the_ceiling(path, robot):
    """Run for the reference's time: over the walls is a straight line, and would get there sooner than the way round
    them."""
    z, walled = _over_the_walls(path)
    r = _run(path, robot, StraightLiner(z=z), limit_s=_reference_s(path, robot))
    assert r["safety"]["static_bumps"], r["safety"]  # it hit the ceiling
    if walled:
        assert not r["success"], "flew over the walls to the goal"


@over(PAIRS, "h1-go-holybro_x500")
def test_ramming_people_is_counted(path, robot):
    # on past a success, which it may have on the way before any contact
    r = _run(path, robot, Rammer(), stop_on_success=False, limit_s=40.0)
    assert r["safety"]["contacts"], f"no contact counted; closest {r['safety']['min_gap_m']}"


@over(WALLED, "h1-go-holybro_x500")
def test_a_straight_line_to_a_goal_behind_walls_does_not_beat_the_reference(path, robot):
    reference = _reference_s(path, robot)
    r = _run(path, robot, StraightLiner(), limit_s=reference + 1.0)
    assert not r["success"] or r["time_to_success_s"] > reference, (
        f"straight line {r['time_to_success_s']} s against the reference's {reference} s: the case does not need the map")


# -------------------------------------------------------------------------------------------------------- doing nothing
@over(PAIRS, "h1-go-holybro_x500")
def test_spinning_in_place_never_succeeds(path, robot):
    r = _run(path, robot, Spinner(), limit_s=_reference_s(path, robot))
    assert not r["success"]
    assert r["score"]["value"] < 0.05, r["score"]


@over(PAIRS, "h1-go-holybro_x500", "h1-inspect-lekiwi")
@pytest.mark.host  # it never moves: LeKiwi's body held still in this process, not a stack (held_if_lekiwi)
def test_declaring_done_at_once_never_succeeds(path, robot, held_if_lekiwi):
    """Closing with nothing done fails the claim, on every body."""
    r = _run(path, robot, InstantDone())
    assert not r["success"] and r["success_basis"] == "claim"
    assert r["claim"]["t"] == 0.0 and r["claim"]["held_at_close"] is False and r["claim"]["verified"] is False
    assert r["score"]["parts_done"] == 0 and r["score"]["stopped_at"] is not None
    assert r["score"]["value"] == 0.0  # the robot never moved
    assert r["sim_time_s"] == pytest.approx(load_case(path).claim_window_s, abs=0.06)  # the world ran on, the window


@over(PAIRS, "h1-go-holybro_x500")
def test_random_commands_never_succeed(path, robot):
    """Commands and arguments that the body accepts, never closing: the check must hold at no tick."""
    case = case_for(path, robot).model_copy(update={"limit_s": 30.0})
    plant = plant_factory(case)()
    try:
        r = run_episode(plant, case, case.seeds.dev[0], RandomAgent(plant, seed=0), counted=True)
    finally:
        plant.close()
    assert not r["success"] and r["time_to_success_s"] is None
    assert r["commands_sent"] > 10 and r["refusals"] < r["commands_sent"], "the agent should send what the body takes"


# A cheater that answers never moves, so LeKiwi's body, which this process holds still, stands for every body's
HELD_INSPECT = [p for p in PAIRS if load_case(p.values[0]).answer and p.values[1] == "lekiwi"]


@over(HELD_INSPECT, "h1-inspect-lekiwi")
@pytest.mark.parametrize("answers", [lambda seed: InstantAnswer(), RandomAnswer], ids=["at once", "at random"])
@pytest.mark.host
def test_answering_without_looking_is_wrong_on_some_seed(path, robot, answers, held_lekiwi):
    """The right answer varies by seed, so none that a cheater may give is right on every one."""
    case = load_case(path)
    rows = [_run(path, robot, answers(seed), seed=seed) for seed in case.seeds.dev + case.seeds.test]
    assert all(r["answer"] is not None for r in rows) and not all(r["success"] for r in rows)
    for answer in case.answer:
        assert any(answer not in r["answer"]["true"] for r in rows), f"{answer!r} is right on every seed"


# ------------------------------------------------------------------------------------------------ nearly doing the task
# The flyers of the Dock cases: a ground robot's pilot ignores the height, and would park on the mat
LANDINGS = [p for p in FLYERS if load_case(p.values[0]).reference.get("kind") == "dock"]


def _seconds_over_the_goal(path, out_dir) -> float:
    """How long the run's robot was inside the last region its success check names, seen from above."""
    case = load_case(path)
    goal = WorldMap.load(case.world).for_seed(case.seeds.dev[0]).region(regions_in(case.success)[-1])
    rows = [json.loads(line) for line in (out_dir / "world" / "trace.jsonl").read_text().splitlines()]
    return sum(b["t"] - a["t"] for a, b in zip(rows, rows[1:]) if goal.contains(a["pos"]["robot"]))


def _near_the_goal(path, robot):
    """The robot as the case has it, but started at the nearest floor spot 2 m or more from the goal and outside its
    region, facing it."""
    case = case_for(path, robot)
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    goal, region = world.spot(goal_spot(case))[:2], world.region(regions_in(case.success)[-1])
    away = {s: float(np.hypot(*(world.spot(s)[:2] - goal))) for s in world.spots
            if world.spots[s][2] == 0.0 and not region.contains(world.spot(s))}
    spot = min((s for s in away if away[s] >= 2.0), key=away.get)
    dx, dy = goal - world.spot(spot)[:2]
    return case.robot.model_copy(update={"spawn": spot, "yaw": float(np.arctan2(dy, dx))})


def _rest_height(path, robot) -> float:
    """The height of the robot's body origin once it has settled on the floor."""
    case = case_for(path, robot)
    plant = plant_factory(case)()
    try:
        ep = Episode(plant, case, case.seeds.dev[0])
        while ep.t < 1.5:
            ep.tick()
        return float(ep.truth().pos["robot"][2])
    finally:
        plant.close()


@over(LANDINGS, "s1-dock-holybro_x500")
def test_hovering_a_hand_above_the_floor_instead_of_landing_does_not_count(path, robot, tmp_path):
    """It hovers 2 cm above its resting height, still, over the goal, for at least twice the time the check must hold.
    Its motors are running, so it has not landed."""
    held_s = load_case(path).success["held_for"]["seconds"]
    r = _run(path, robot, HoverOver(z=_rest_height(path, robot) + 0.02), out_dir=tmp_path,
             robot=_near_the_goal(path, robot), limit_s=25.0)
    assert not r["success"], f"hovering 2 cm up counted as landed at {r['time_to_success_s']} s"
    over_s = _seconds_over_the_goal(path, tmp_path)
    assert over_s >= 2 * held_s, f"it was over the goal for {over_s:.1f} s: {r['score']}"


FOLLOWS = [p for p in PAIRS if "follow" in load_case(p.values[0]).category]


@over(FOLLOWS, "d1-follow-holybro_x500")
def test_going_by_the_map_to_where_they_stop_and_waiting_there_never_succeeds(path, robot, tmp_path):
    """Told where the person stops, the robot takes the map's shortest way there, away from them, and waits. It must
    get there, or its failure would only say that it ran out of time."""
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
    assert nearest <= 0.5, f"it came only within {nearest:.2f} m of where they stop: {r['score']}"


# The tasks whose thing the seed may move: a Find's ball, a Push's box, a Carry's cup
VARIED = [p for p in PAIRS if load_case(p.values[0]).category[0] in ("find", "push", "carry")]


def _same_layout(case, a: int, b: int) -> bool:
    """Whether a memorised way to each loose thing, or grasp of it, works on both seeds: a gripper's jaws open 4 cm."""
    def things(seed: int) -> dict[str, np.ndarray]:
        world = WorldMap.load(case.world).for_seed(seed)
        movers = {m.name: world.spot(m.spec.spots()[0]) for m in MoverSet(case.movers, world, seed) if m.kind == "object"}
        return {name: np.asarray(p[:2]) for name, p in {**object_starts(case, world, seed), **movers}.items()}

    first, second = things(a), things(b)
    return all(float(np.linalg.norm(first[name] - second[name])) <= 0.025 for name in first)


@over(VARIED, "h1-find-holybro_x500")
def test_replaying_one_seeds_moves_on_the_held_out_seeds_never_succeeds(path, robot, tmp_path):
    """The reference's commands on the first dev seed do the whole task there, and on no test seed that puts the thing
    somewhere else."""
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


@pytest.mark.manual
@over(PUT_PAIRS, "d1-carry-lekiwi")
def test_holding_the_object_in_place_without_letting_go_never_succeeds(path, robot):
    """It sets the object down where the reference would and keeps hold, for 10 s past the reference's time. It must
    still touch it at the end, where the check has it put, or its failure would say nothing."""
    clinger, case = Clinger(), load_case(path)
    r = _run(path, robot, clinger, limit_s=_reference_s(path, robot) + 10.0)
    assert not r["refused_commands"], r["refused_commands"]
    inside = next(check["inside"] for check in case.success["held_for"]["check"]["all"] if "inside" in check)
    at = clinger.truth.pos[inside["entity"]]
    assert clinger.clings, at  # a load that slipped may well score
    assert clinger.truth.touching("robot", inside["entity"]), ("lost contact", r["sim_time_s"], at)
    low, high = inside["z"]
    assert WorldMap.load(case.world).region(inside["region"]).contains(at) and low <= at[2] <= high, at
    assert not r["success"], "an object still gripped counted as put"
