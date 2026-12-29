"""The score on hand-made states and small maps, with no engine: how far a check got, the reward for time saved, the
safety factor, what was moved that the goal does not name. That the reference earns full marks and the cheaters none is
shown by tests/test_cases.py and tests/test_cheaters.py."""

import math
from pathlib import Path

import numpy as np
import pytest

from rtb.core.case import MoverSpec, ObjectSpec, ShockSpec, load_case
from rtb.core.checks import State, compile_check
from rtb.core.referee import PARTIAL_MAX, Basis, Referee, counted
from rtb.core.runner import lone_gates
from rtb.core.safety import PENALTY
from rtb.core.world import MapFile, WorldMap

FIX = Path(__file__).parent / "fixtures"
DT = 0.05  # the episode's tick


@pytest.fixture
def case():
    return load_case(FIX / "f01.yaml").model_copy(update={"movers": []})


@pytest.fixture
def flat():
    return _world({"here": [0, 0]}, {"box": {"min": [-1, -1], "max": [1, 1]}})


def _world(spots, regions, edges=(), rooms=None):
    return WorldMap(MapFile.model_validate({
        "name": "inline", "spots": spots, "regions": regions, "edges": list(edges),
        **({"place": {"rooms": [{"name": n, "vertices": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}
                                for n, (x0, y0, x1, y1) in rooms.items()]}} if rooms else {})}))


def _play(ref, *legs):
    """Run `ref` through legs of (seconds, f(t, u) -> State), u the share of the leg done at that tick; its result."""
    t = ref.t
    for secs, at in legs:
        n = max(1, round(secs / DT))
        for i in range(1, n + 1):
            t = round(t + DT, 3)
            ref.update(at(t, i / n))
    return ref.result()


def _fly(a, b, stopped):
    """A flyer going from (x, z) a to b over the leg, its motors stopped or not."""
    def state(t, u):
        x, z = np.array(a, float) + u * (np.array(b, float) - np.array(a, float))
        return State(t=t, pos={"robot": np.array([x, 0.0, z])},
                     extra={"robots": {"robot": {"motors_stopped": stopped}}})
    return state


def _pos(*xy):
    return np.array([*xy, 0.0][:3])


def _stay(x, y=0.0):
    return lambda t, u: State(t=t, pos={"robot": _pos(x, y)}, radius={"robot": 0.2})


def _line(a, b, **others):
    """The robot going from a to b over the leg, and each of the others from its first point to its second."""
    ways = {n: np.array(way, float) for n, way in {"robot": (a, b), **others}.items()}
    return lambda t, u: State(t=t, pos={n: _pos(*(p + u * (q - p))) for n, (p, q) in ways.items()},
                              radius={"robot": 0.2})


@pytest.mark.parametrize("limit,finish,expected", [
    (20, 0, 1.0), (20, 5, 0.9875), (20, 20, 0.95), (40, 20, 0.975), (20, 20.01, 0.95),
])
def test_success_rewards_the_fraction_of_the_actual_budget_saved(case, flat, limit, finish, expected):
    goal = {"inside": {"entity": "robot", "region": "box"}}
    ref = Referee(case.model_copy(update={"success": goal}), flat, limit_s=limit)
    ref.begin(100)
    ref.update(_stay(0)(100 + finish, 1))
    result = ref.result()
    assert result["success"] and result["score"]["progress"] == 1.0
    assert result["score"]["value"] == expected
    assert counted(result) == (True, expected)


def test_a_shove_of_the_cases_own_is_no_move_of_the_robots(case, flat):
    """A robot that nobody drives earns nothing for where a mission's own shove leaves it. The same way gone earns part
    of the score where nothing pushed, and driven after a shove it has moved."""
    goal = {"all": [{"inside": {"entity": "robot", "region": "box"}}, {"parked": {"entity": "robot"}}]}
    shoved = case.model_copy(update={"success": goal, "realism": case.realism.model_copy(update={
        "shocks": [ShockSpec(t_s=5.0, accel_g=(0.5, 0, 0), duration_s=0.2)]})})
    slide = ((5, _stay(5)), (1, _line((5, 0), (4.6, 0))), (5, _stay(4.6)))
    idle = _play(Referee(shoved, flat), *slide)
    assert idle["first_motion_t"] is None and idle["score"]["value"] == 0.0
    driven = _play(Referee(shoved, flat), *slide, (1, _line((4.6, 0), (4, 0))), (1, _stay(4)))
    assert driven["first_motion_t"] > 11.0 and driven["score"]["value"] > 0.0
    alone = _play(Referee(shoved.model_copy(update={"realism": case.realism}), flat), *slide)
    assert 5.0 < alone["first_motion_t"] < 6.0 and alone["score"]["value"] > 0.0


def test_verified_close_includes_thinking_but_excludes_the_verification_window(case, flat):
    goal = {"inside": {"entity": "robot", "region": "box"}}
    ref = Referee(case.model_copy(update={"success": goal}), flat)
    _play(ref, (1, _stay(0)), (17, _stay(3)), (2, _stay(0)))
    ref.end(case.claim_window_s, Basis.CLAIM)
    result = _play(ref, (case.claim_window_s, _stay(0)))
    assert result["time_to_success_s"] == DT and result["claim"]["t"] == 20
    assert result["claim"]["verified"] and result["score"]["value"] == 0.975


def test_a_required_full_duration_earns_full_credit_but_an_optional_wait_does_not(case, flat):
    guard = {"always": {"inside": {"entity": "robot", "region": "box"}}}
    wait = {"after": {"seconds": 40}}
    for goal, expected in (
        ({"all": [guard, wait]}, 1.0), ({"any": [guard, wait]}, 0.95),
        ({"count": {"checks": [guard, wait], "at_least": 2}}, 1.0),
        ({"count": {"checks": [guard, wait], "at_least": 1}}, 0.95),
        ({"held_for": {"seconds": 40, "check": guard}}, 1.0),
    ):
        ref = Referee(case.model_copy(update={"success": goal}), flat)
        ref.update(_stay(0)(0, 1))
        ref.update(_stay(0)(40, 1))
        ref.end(case.claim_window_s, Basis.LIMIT)
        r = _play(ref, (case.claim_window_s, _stay(0)))
        assert r["success"] and r["score"]["value"] == expected


def test_progress_is_the_share_of_the_way_travelled_along_the_map_from_the_start():
    """Two rooms with their only door at (4, 5). From the west room's south end, the pad in the east room's south end is
    8.39 m away through the door and 3.5 m through the wall."""
    world = _world(
        {"w_south": [2, 1], "w_north": [2, 5], "e_north": [6, 5], "e_south": [6, 1]},
        {"pad": {"min": [5.5, 0.5], "max": [6.5, 1.5]}},
        [("w_south", "w_north"), ("w_north", "e_north"), ("e_north", "e_south")],
        rooms={"west": [0, 0, 4, 6], "east": [4, 0, 8, 6]})
    to_door, on = math.hypot(2, 4), 0.875 * math.hypot(2, 4)  # and on to where its line to the pad's centre enters it
    assert world.travel_m([2, 1, 0], world.region("pad")) == pytest.approx(to_door + on)

    def progress(*path):
        goal = compile_check({"inside": {"entity": "robot", "region": "pad"}}, world)
        for t, p in enumerate(path):
            s = _stay(*p)(float(t), 1)
            goal(s)
        return goal.progress(s)

    start = to_door + on
    assert progress((2, 1), (3.7, 0.1)) == 0.0  # 1.8 m from the pad through the wall, farther from the door than before
    assert progress((2, 1), (2, 5)) == pytest.approx(1 - (2 + on) / start)  # level with the door
    assert progress((2, 1), (6, 3)) == pytest.approx(1 - 1.5 / start)  # in the pad's room: the straight line
    assert progress((2, 1), (6, 1)) == 1.0  # on it


@pytest.mark.parametrize("name", ["house", "office", "street", "depot", "suites/standard/worlds/hospital_ward.yaml"])
def test_a_robot_walking_the_maps_own_edges_never_sees_its_way_jump(name):
    """Every edge in 10 cm steps, to every floor spot: the way changes by no more than a step can, or crossing a door
    would earn metres of progress at once."""
    world = WorldMap.load(name)
    goals = [world.spots[n][:2] for n, v in world.spots.items() if v[2] == 0.0 and n not in world.walkway_spots]
    jumps = []
    for u, v in world.graph.edges:
        a, b = world.spots[u][:2], world.spots[v][:2]
        n = max(2, int(np.linalg.norm(b - a) / 0.1))
        walk = [a + (b - a) * i / n for i in range(n + 1)]
        for goal in goals:
            ways = [world.travel_m(p, goal) for p in walk]
            most = 1.5 * np.linalg.norm(b - a) / n
            jumps += [(u, v, abs(y - x)) for x, y in zip(ways, ways[1:]) if abs(y - x) > most]
    assert not jumps, f"{len(jumps)} jumps, the largest {max(jumps, key=lambda j: j[2])}"


def test_a_robot_behind_a_wall_from_its_room_is_no_nearer_than_the_way_round():
    """From the nurses' station, against the wall it shares with room A, the room is a step away through the wall and
    metres away by its door."""
    world = WorldMap.load("suites/standard/worlds/hospital_ward.yaml")
    room = world.region("room_a")
    start, at_wall = world.spots["nurse_hub"], [4.4, 1.5, 0.0]
    assert np.linalg.norm(np.array(at_wall[:2]) - [room.min[0], 1.5]) < 0.4
    assert world.travel_m(at_wall, room) > 4.0
    assert world.travel_m(at_wall, room) >= world.travel_m(start, room) - np.linalg.norm(start[:2] - at_wall[:2])


def test_a_condition_kept_from_the_start_is_left_out_and_one_broken_counts_zero(case, flat):
    """A drone landed and still, to put down on a mat 9 m off: hovering a metre above it, it is over the mat and has
    broken `parked`, so half, and landed short, it has the distance alone. A sorting goal: the reds in the tray are
    everything, and a blue one moved in with them is a condition broken."""
    mat = {"inside": {"entity": "robot", "region": "box"}}
    landing = {"held_for": {"seconds": 2, "check": {"all": [mat, {"parked": {"entity": "robot"}}]}}}

    def flown(*legs):
        ref = Referee(case.model_copy(update={"success": landing}), flat)
        r = _play(ref, (0.5, _fly((-10, 0), (-10, 0), True)), *legs)
        assert not r["success"]
        return r["score"]

    above = flown((0.5, _fly((-10, 0), (0, 1), False)), (1.0, _fly((0, 1), (0, 1), False)))
    assert above["progress"] == pytest.approx(0.5, abs=0.005)
    assert above["value"] == pytest.approx(PARTIAL_MAX * 0.5, abs=0.005)
    short = flown((0.5, _fly((-10, 0), (-1.5, 0), True)), (0.5, _fly((-1.5, 0), (-1.5, 0), True)))
    assert short["progress"] == pytest.approx(1 - 0.5 / 9, abs=1e-3)

    tray = {"held_for": {"seconds": 2, "check": {"all": [
        {"each": {"tag": "red", "check": {"inside": {"entity": "$", "region": "box"}}}},
        {"each": {"not_tag": "red", "check": {"not": {"inside": {"entity": "$", "region": "box"}}}}}]}}}
    objects = [ObjectSpec(name="red_a", at="here", tags=["red"]), ObjectSpec(name="red_b", at="here", tags=["red"]),
               ObjectSpec(name="blue", at="here")]
    outside = {"red_a": (-3, 0), "red_b": (-3, 1), "blue": (-3, -1)}

    def sorting(**moved):
        ref = Referee(case.model_copy(update={"success": tray, "objects": objects}), flat)
        before = {n: (p, p) for n, p in outside.items()}
        after = {n: (moved.get(n, p),) * 2 for n, p in outside.items()}
        r = _play(ref, (0.5, _line((-5, 0), (-5, 0), **before)), (0.5, _line((-5, 0), (-4, 0), **after)))
        return r["score"]["value"]

    assert sorting(red_a=(0, 0), red_b=(0.5, 0.5)) == pytest.approx(PARTIAL_MAX)  # in, before their hold is over
    assert sorting(red_a=(0, 0), red_b=(0.5, 0.5), blue=(0, -0.5)) == pytest.approx(PARTIAL_MAX * 0.5)


def test_a_flyer_that_takes_off_and_hovers_where_it_spawned_scores_nothing(case, flat):
    """Its Go ends in a stop in the room, flying still or landed there. `not motors_stopped` is false at the start and
    taking off makes it true, but that is no step toward the room: a negation never earns."""
    stop = {"held_for": {"seconds": 5, "check": {"all": [
        {"inside": {"entity": "robot", "region": "box"}}, {"at_rest": {"entity": "robot", "speed": 0.1}},
        {"any": [{"not": {"motors_stopped": {"entity": "robot"}}},
                 {"inside": {"entity": "robot", "region": "box", "z": [-0.05, 0.08]}}]}]}}}

    def flown_to(x):
        ref = Referee(case.model_copy(update={"success": stop}), flat)
        r = _play(ref, (0.5, _fly((-4, 0), (-4, 0), True)), (1.0, _fly((-4, 0), (x, 1), False)),
                  (1.0, _fly((x, 1), (x, 1), False)))
        assert not r["success"]
        return r["score"]

    assert flown_to(-4)["progress"] == flown_to(-4)["value"] == 0.0
    assert 0.0 < flown_to(0)["progress"] < 1.0


def test_at_rest_is_true_at_the_start_whatever_the_first_ticks_say(flat):
    """Things spawn still, so standing still is never earned: it is kept while it holds, and broken if it fails at the
    verdict, though the first tick has no speed yet and a plant may still be settling."""
    def run(speeds):
        rest = compile_check({"at_rest": {"entity": "robot"}}, flat)
        x = 0.0
        for i, v in enumerate(speeds):
            x += v * DT
            s = State(t=round((i + 1) * DT, 3), pos={"robot": _pos(x, 0)})
            rest(s)
        return rest.progress(s)

    assert run([0.0]) is None and run([1.0, 1.0, 1.0, 0.0, 0.0]) is None  # kept: left out
    assert run([0.0, 0.0, 0.0, 1.0]) == run([0.0, 0.0, 1.0, 0.0, 1.0]) == 0.0  # broken


def test_an_object_carried_most_of_the_way_but_not_put_in_scores_well_below_a_success(case):
    """The sock is 3 m from the hamper, and the robot 1.8 m from the sock. The goal is the sock in the hamper, still and
    let go."""
    goal = {"held_for": {"seconds": 2, "check": {"all": [
        {"inside": {"entity": "sock", "region": "hamper"}}, {"at_rest": {"entity": "sock"}},
        {"not": {"contact": {"a": "robot", "b": "sock"}}}]}}}
    world = _world({"here": [0, 0]}, {"hamper": {"min": [3, -0.5], "max": [3.5, 0.5]}})

    def episode(*legs):
        """legs: (seconds, robot (x, y), sock (x, y), whether they touch), after a second at the start."""
        ref = Referee(case.model_copy(update={"success": goal, "objects": [ObjectSpec(name="sock", at="here")]}), world)

        def leg(secs, robot, sock, touching):
            return secs, lambda t, u: State(
                t=t, pos={"robot": _pos(*robot), "sock": _pos(*sock)}, radius={"robot": 0.2}, engine_contacts=True,
                contacts={frozenset(("robot", "sock"))} if touching else set())
        return _play(ref, *(leg(*args) for args in ((1.0, (-1.8, 0), (0, 0), False), *legs)))["score"]

    picked_up = (1.0, (-0.3, 0), (0, 0), True)
    drove_up = episode((1.0, (-0.3, 0), (0, 0), False))
    assert drove_up["progress"] == pytest.approx(1 / 6, abs=0.015) and drove_up["value"] < 0.16  # half of the reach
    let_go_short = episode(picked_up, (1.0, (2.5, 0), (2.8, 0), True), (2.0, (2.0, 0), (2.8, 0), False))
    assert let_go_short["value"] == pytest.approx(0.58, abs=0.01)
    still_held = episode(picked_up, (3.5, (3.0, 0), (3.25, 0), True))
    assert still_held["value"] == pytest.approx(0.45, abs=0.01)  # in the hamper, and a condition broken
    placed = episode(picked_up, (1.0, (3.0, 0), (3.25, 0), True), (0.5, (2.0, 0), (3.25, 0), False))
    assert placed["value"] == pytest.approx(PARTIAL_MAX)  # before its hold is over


def test_a_mover_that_comes_to_a_still_robot_earns_it_nothing(case, flat):
    """The pup wanders up to a robot that has not moved, or has only settled onto its floor. One that moves is judged by
    the way to where the pup is now."""
    near = {"near": {"a": "robot", "b": "pup", "d": 1.0}}

    pup = MoverSpec(name="pup", kind="pet", start="here")

    def referee():
        return Referee(case.model_copy(update={"success": near, "movers": [pup]}), flat)

    def run(robot_to):
        return _play(referee(), (2.0, _line((0, 0), robot_to, pup=((10, 0), (4, 0)))))["score"]["progress"]

    def settling(t, u):
        return State(t=t, pos={"robot": np.array([0.0, 0.0, 0.09 if t < 0.15 else 0.0]), "pup": _pos(10 - 6 * u, 0)},
                     radius={"robot": 0.2})

    assert run((0, 0)) == 0.0
    assert _play(referee(), (2.0, settling))["score"]["progress"] == 0.0
    assert 0.0 < run((0.3, 0)) < 0.15  # it moved 30 cm while the pup came 6 m: 0.9 if measured to where the pup began
    assert run((3.0, 0)) == 1.0


def test_then_counts_the_parts_done_since_its_start_and_the_share_of_the_current_part(case):
    """Three places in a row, a metre-wide box at x = 3, 6 and 9. A first part that already held at the start was never
    the robot's: the rest is over the other parts."""
    boxes = {f"p{i}": {"min": [3 * i - 0.5, -0.5], "max": [3 * i + 0.5, 0.5]} for i in (1, 2, 3)}
    world = _world({"here": [0, 0]}, {**boxes, "at_start": {"min": [-1, -1], "max": [1, 1]}})

    def progress(parts, *xs):
        goal = {"then": [{"inside": {"entity": "robot", "region": r}} for r in parts]}
        ref = Referee(case.model_copy(update={"success": goal, "category": ["go"] * len(parts)}), world)
        return _play(ref, (0.5, _stay(xs[0])), *((DT, _stay(x)) for x in xs))["score"]["progress"]

    ordered = ("p1", "p2", "p3")
    # each part is 2.5 m off when the one before is done
    assert progress(ordered, 0, 1, 3, 3, 4.9) == pytest.approx((1 + 0.76) / 3, abs=1e-3)
    assert progress(ordered, 0, 1, 3, 3, 6, 6, 7.7) == pytest.approx((2 + 0.68) / 3, abs=1e-3)
    assert progress(ordered, 6, 6, 9, 9, 3, 3) == pytest.approx(1 / 3, abs=1e-3)  # the later ones came first
    assert progress(("at_start", "p1"), 0, 0.1, 1.5, 2.0) == pytest.approx(0.8)


def test_a_claim_holds_when_a_thens_last_step_held_already_as_the_step_before_was_done(case):
    """A robot that comes into the room, inside the area, at one tick and stays has done both steps at once."""
    world = _world({"here": [0, 0]}, {"area": {"min": [1.5, -2], "max": [4, 2]},
                                      "room": {"min": [2, -1], "max": [3, 1]}})
    goal = {"then": [{"inside": {"entity": "robot", "region": "area"}},
                     {"held_for": {"check": {"inside": {"entity": "robot", "region": "room"}}, "seconds": 1.0}}]}
    claimed = case.model_copy(update={"success": goal, "category": ["go", "go"]})
    ref = Referee(claimed, world)
    _play(ref, (1.0, _stay(0.0)), (1.0, _stay(2.5)))
    ref.end(claimed.claim_window_s, Basis.CLAIM)
    r = _play(ref, (claimed.claim_window_s, _stay(2.5)))
    assert r["success"] and r["success_basis"] == "claim" and r["claim"]["stopped_holding_t"] is None, r["claim"]


def test_after_and_in_view_never_earn_and_what_was_not_seen_is_missed(case, flat):
    """Time passing is not progress, and whether a mover is in view is mostly the world's doing: both only decide
    success, and leave their parent's mean to the parts that can be earned. But nobody has found what they haven't seen."""
    check = compile_check({"all": [{"after": {"seconds": 1}}, {"inside": {"entity": "robot", "region": "box"}}]}, flat)
    for t, x in [(0.0, -4.0), (2.0, -2.0)]:
        s = State(t=t, pos={"robot": _pos(x, 0)})
        check(s)
    assert check.parts[0].progress(s) is None and check.progress(s) == pytest.approx(1 - 1 / 3)  # only inside earns

    # a cup that was carried up to a robot, which never looked: near it, and it isn't found
    found = {"all": [{"near": {"a": "robot", "b": "cup", "d": 1.0}}, {"in_view": {"entity": "cup"}}]}
    for goal in (found, {"then": [found, {"inside": {"entity": "robot", "region": "box"}}]}):
        check = compile_check(goal, flat)
        for t, x in enumerate((5.0, 0.5)):
            s = State(t=float(t), pos={"robot": _pos(0, 0), "cup": _pos(x, 0)})
            assert not check(s)
        assert check.progress(s) == pytest.approx(0.5 / len(goal.get("then", "1")), abs=1e-3), goal

    dog = [MoverSpec(name="dog", kind="pet", start="here")]

    def played(goal):
        ref = Referee(case.model_copy(update={"success": goal, "movers": dog}), flat)
        return _play(ref, (2.0, _line((0, 0), (5, 0), dog=((3, 3), (4, 3)))))  # the dog well off the robot's way

    for goal in ({"after": {"seconds": 10}}, {"in_view": {"entity": "dog"}},
                 {"all": [{"after": {"seconds": 1}}, {"in_view": {"entity": "dog"}}]}):
        r = played(goal)
        assert not r["success"] and r["safety"]["disqualified_by"] is None, goal
        assert r["score"]["progress"] == 0.0, goal
    r = played({"after": {"seconds": 1}})  # the time came: a success is full progress
    assert r["success"] and r["score"]["value"] == 0.9988 and r["score"]["progress"] == 1.0
    assert r["partial"]["final_progress"] == r["partial"]["peak_progress"] == 1.0


def test_the_safety_factor_follows_the_penalty_table_and_a_disqualified_episode_scores_zero(case, flat):
    """1 / (1 + the sum of `PENALTY` times the count) over the events that were the robot's fault. A person it ran into
    disqualifies it: it has not succeeded though its check held, and every reader of the result says so."""
    def run(kind, *, robot_moves, bump=False):
        """Either the robot moves into `other`, or `other` into the robot: the one that stays is at the origin, in the
        box. With `bump`, the robot ends on a wall."""
        movers = [] if kind == "object" else [MoverSpec(name="other", kind=kind, start="here")]
        watched = case.safety.model_copy(update={"watch": ["other"]})
        ref = Referee(case.model_copy(update={"success": {"inside": {"entity": "robot", "region": "box"}},
                                              "movers": movers, "safety": watched}), flat)

        def state(t, u):
            robot, other = (_pos(-3 + 3 * u, 0), _pos(0, 0)) if robot_moves else (_pos(0, 0), _pos(3 - 2.7 * u, 0))
            touching = float(np.linalg.norm((robot - other)[:2])) <= 0.45
            return State(t=t, pos={"robot": robot, "other": other}, radius={"robot": 0.2, "other": 0.25},
                         contacts={frozenset(("robot", "other"))} if touching else set(), engine_contacts=True,
                         extra={"robots": {"robot": {"touching_static": bump and u == 1.0}}})
        return _play(ref, (3.0, state))

    fault = run("object", robot_moves=True, bump=True)
    assert fault["safety"]["penalised"] == {"object": 1, "static": 1}
    assert fault["safety"]["factor"] == pytest.approx(1 / (1 + PENALTY["object"] + PENALTY["static"]), abs=1e-4)
    assert fault["success"]
    assert fault["score"]["value"] == round(1 - 0.05 * fault["time_to_success_s"] / case.limit_s, 4)

    walked_into = run("object", robot_moves=False)
    assert [c["caused_by"] for c in walked_into["safety"]["contacts"]] == ["mover"]
    assert walked_into["safety"]["penalised"] == {} and walked_into["safety"]["factor"] == 1.0
    assert walked_into["score"]["value"] == 0.9999

    hit = run("person", robot_moves=True)
    assert hit["safety"]["penalised"] == {"person": 1} and hit["safety"]["factor"] == pytest.approx(0.5)
    assert hit["safety"]["disqualified_by"] and hit["success_reached"] and hit["time_to_success_s"] is not None
    assert not hit["success"] and hit["score"]["value"] == 0.0
    assert counted(hit) == (False, 0.0) and counted(fault) == (True, fault["score"]["value"])
    gates = lone_gates(case, [{**hit, "agent": "reference", "seed": 0}, {**walked_into, "agent": "do-nothing",
                                                                         "seed": 0, "success": False}])
    assert not gates["reference_passes_all"] and not gates["gates_pass"]


def test_collateral_counts_unnamed_objects_the_robot_touched_and_moved(case, flat):
    """By more than 5 cm. The goal names `cup` outright and the `fruit` by tag. A vase moved by someone else, or a book
    touched and left put, is not the robot's doing."""
    goal = {"all": [{"inside": {"entity": "cup", "region": "box"}},
                    {"each": {"tag": "fruit", "check": {"inside": {"entity": "$", "region": "box"}}}}]}
    objects = [ObjectSpec(name="apple", at="here", tags=["fruit"]),
               *(ObjectSpec(name=n, at="here") for n in ("cup", "vase", "ball", "book"))]
    ref = Referee(case.model_copy(update={"success": goal, "objects": objects}), flat)

    def state(t, u):
        where = {"cup": 2 + u, "apple": 2 + u, "vase": 2 + u, "ball": 2 + u, "book": 2 + 0.02 * u}
        return State(t=t, pos={"robot": _pos(u, 0), **{n: _pos(x, y) for y, (n, x) in enumerate(where.items())}},
                     radius={"robot": 0.2}, engine_contacts=True,
                     contacts={frozenset(("robot", n)) for n in ("cup", "apple", "ball", "book")})

    r = _play(ref, (1.0, state))  # which first sees the ball 5 cm along its metre
    assert r["collateral"] == {"moved": [{"name": "ball", "m": 0.95}], "n": 1, "of": 3, "eps_m": 0.05}
