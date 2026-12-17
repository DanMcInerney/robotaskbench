"""The graded score, at the level of the `State`, engine-free: how far a check got is derived from the goal itself.

Contracts (the tier marker `contract`, no episode), each on a few ticks and an inline map: progress is the share of the
way travelled along the map from the start; a condition kept from the start is left out and one broken counts zero; a
sock carried most of the way scores well below a success; a mover that comes to a still robot earns it nothing; `then`
counts the parts done; the safety factor follows its table; collateral counts what the robot touched and moved that the
goal does not name. The end-to-end half is in test_cases.py and test_cheaters.py (the reference earns full progress, doing nothing,
closing at once and spinning score 0).
"""

import math
from pathlib import Path

import numpy as np
import pytest

from rtb.core.case import MoverSpec, ObjectSpec, load_case
from rtb.core.checks import State, compile_check
from rtb.core.referee import PARTIAL_MAX, Basis, Referee, counted
from rtb.core.runner import lone_gates
from rtb.core.safety import PENALTY
from rtb.core.world import MapFile, WorldMap
from rtb.exits import Exit
from rtb.trial.world import _judged as world_exit

FIX = Path(__file__).parent / "fixtures"
contract = pytest.mark.contract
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
        **({"layout": {"rooms": rooms}} if rooms else {})}))


def _play(ref, *legs):
    """Run `ref` through legs of (seconds, f(t, u) -> State), u the share of the leg done at that tick; its result."""
    t = ref.t
    for secs, at in legs:
        n = max(1, round(secs / DT))
        for i in range(1, n + 1):
            t = round(t + DT, 3)
            ref.update(at(t, i / n))
    return ref.result()


def _pos(*xy):
    return np.array([*xy, 0.0][:3])


def _stay(x, y=0.0):
    return lambda t, u: State(t=t, pos={"robot": _pos(x, y)}, radius={"robot": 0.2})


def _line(a, b, **others):
    """The robot going from a to b, and others (name=(from, to)) doing so too, over the leg."""
    def state(t, u):
        pos = {"robot": _pos(*(np.array(a, float) + u * (np.array(b, float) - np.array(a, float))))}
        pos |= {n: _pos(*(np.array(p, float) + u * (np.array(q, float) - np.array(p, float)))) for n, (p, q) in others.items()}
        return State(t=t, pos=pos, radius={"robot": 0.2})
    return state


@contract
@pytest.mark.parametrize("limit,finish,expected", [
    (20, 0, 1.0), (20, 5, 0.9875), (20, 10, 0.975), (20, 15, 0.9625), (20, 20, 0.95),
    (40, 20, 0.975), (20, 20.01, 0.95),
])
def test_success_rewards_the_fraction_of_the_actual_budget_saved(case, flat, limit, finish, expected):
    goal = {"inside": {"entity": "robot", "region": "box"}}
    ref = Referee(case.model_copy(update={"success": goal}), flat, limit_s=limit)
    ref.begin(100)
    ref.update(_stay(0)(100 + finish, 1))
    result = ref.result()
    assert result["success"] and result["score"]["progress"] == 1.0
    assert result["score"]["value"] == result["composite"] == expected
    assert counted(result, []) == (True, expected)
    assert counted(result, ["fault"]) == (False, 0.0)


@contract
def test_verified_close_includes_thinking_but_excludes_the_verification_window(case, flat):
    goal = {"inside": {"entity": "robot", "region": "box"}}
    ref = Referee(case.model_copy(update={"success": goal}), flat)
    _play(ref, (1, _stay(0)), (17, _stay(3)), (2, _stay(0)))
    ref.end(case.claim_window_s, Basis.CLAIM)
    result = _play(ref, (case.claim_window_s, _stay(0)))
    assert result["time_to_success_s"] == DT and result["claim"]["t"] == 20
    assert result["claim"]["verified"] and result["score"]["value"] == 0.975


@contract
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


@contract
def test_progress_is_the_share_of_the_way_travelled_along_the_map_from_the_start():
    """Two rooms with their only door at (4, 5): from the west room's south end, the pad in the east room's south end is
    8.39 m away through the door, straight to it and straight on to where the pad begins, and 3.5 m through the wall."""
    world = _world(
        {"w_south": [2, 1], "w_north": [2, 5], "e_north": [6, 5], "e_south": [6, 1]},
        {"pad": {"min": [5.5, 0.5], "max": [6.5, 1.5]}},
        [("w_south", "w_north"), ("w_north", "e_north"), ("e_north", "e_south")],
        rooms={"west": [0, 0, 4, 6], "east": [4, 0, 8, 6]})
    to_door, on = math.hypot(2, 4), 0.875 * math.hypot(2, 4)  # the door to where its line to the pad's centre enters it
    assert world.travel_m([2, 1, 0], world.region("pad")) == pytest.approx(to_door + on)

    def progress(*path):
        goal = compile_check({"inside": {"entity": "robot", "region": "pad"}}, world)
        for t, p in enumerate(path):
            s = State(t=float(t), pos={"robot": _pos(*p)}, radius={"robot": 0.2})
            goal(s)
        return goal.progress(s)

    start = to_door + on
    assert progress((2, 1), (3.7, 0.1)) == 0.0  # 1.8 m from the pad through the wall, farther from the door than it began
    assert progress((2, 1), (2, 5)) == pytest.approx(1 - (2 + on) / start)  # level with the door
    assert progress((2, 1), (6, 3)) == pytest.approx(1 - 1.5 / start)  # in the pad's room: the straight line
    assert progress((2, 1), (6, 1)) == 1.0  # on it


@contract
@pytest.mark.parametrize("name", ["house", "office", "street", "depot"])
def test_a_robot_walking_the_maps_own_edges_never_sees_its_way_jump(name):
    """Every world, every edge in 10 cm steps, to every floor spot. The way changes by no more than a step can: a door
    crossed earned up to 11 m of `progress` in one step when ways were tied to the map's spots (a paid run, 9 November).
    Ways tied to the nearest spot again jump 3 to 11 m in each world at 10 cm as at 2 cm, which took five times as long."""
    world = WorldMap.load(name)
    step = 0.1
    goals = [world.spots[n][:2] for n, v in world.spots.items() if v[2] == 0.0 and n not in world.walkway_spots]
    jumps = []
    for u, v in world.graph.edges:
        a, b = world.spots[u][:2], world.spots[v][:2]
        n = max(2, int(np.linalg.norm(b - a) / step))
        walk = [a + (b - a) * i / n for i in range(n + 1)]
        for goal in goals:
            ways = [world.travel_m(p, goal) for p in walk]
            jumps += [(u, v, abs(y - x)) for x, y in zip(ways, ways[1:]) if abs(y - x) > 1.5 * np.linalg.norm(b - a) / n]
    assert not jumps, f"{len(jumps)} jumps, the largest {max(jumps, key=lambda j: j[2])}"


@contract
def test_a_condition_kept_from_the_start_is_left_out_and_one_broken_counts_zero(case, flat):
    """h1-dock's check (inside the mat, `parked`): a drone landed and still, to put down on a mat 9 m off. Hovering a
    metre above it, it is over the mat (1.0) but has broken `parked` (its motors run), and the mean of that and 0 is
    0.5: not a landing. A sorting goal: the reds in the tray are worth everything the goal asks of them; a
    distractor moved in with them is a condition broken."""
    landing = {"held_for": {"seconds": 2, "check": {"all": [
        {"inside": {"entity": "robot", "region": "box"}}, {"parked": {"entity": "robot"}}]}}}

    def drone(x, z, stopped):
        return lambda t, u: State(t=t, pos={"robot": np.array([x, 0.0, z])},
                                  extra={"robots": {"robot": {"motors_stopped": stopped}}})

    ref = Referee(case.model_copy(update={"success": landing}), flat)
    r = _play(ref, (0.5, drone(-10, 0, True)), (0.5, lambda t, u: drone(-10 + 10 * u, u, False)(t, u)), (1.0, drone(0, 1.0, False)))
    assert not r["success"]
    assert r["score"]["progress"] == pytest.approx(0.5, abs=0.005)
    assert r["score"]["value"] == pytest.approx(PARTIAL_MAX * 0.5, abs=0.005)
    landed = Referee(case.model_copy(update={"success": landing}), flat)
    r = _play(landed, (0.5, drone(-10, 0, True)), (0.5, lambda t, u: drone(-10 + 8.5 * u, 0, True)(t, u)), (0.5, drone(-1.5, 0, True)))
    assert r["score"]["progress"] == pytest.approx(1 - 0.5 / 9, abs=1e-3)  # 0.5 m short, down and still: all it has is the distance

    tray = {"held_for": {"seconds": 2, "check": {"all": [
        {"every": {"tag": "red", "check": {"inside": {"entity": "$", "region": "box"}}}},
        {"every": {"not_tag": "red", "check": {"not": {"inside": {"entity": "$", "region": "box"}}}}}]}}}
    objects = [ObjectSpec(name="red_a", at="here", tags=["red"]), ObjectSpec(name="red_b", at="here", tags=["red"]),
               ObjectSpec(name="blue", at="here")]

    def sorting(**dumped):
        ref = Referee(case.model_copy(update={"success": tray, "objects": objects}), flat)
        where = {"red_a": (-3, 0), "red_b": (-3, 1), "blue": (-3, -1)}
        before = lambda t, u: State(t=t, pos={"robot": _pos(-5, 0), **{n: _pos(*p) for n, p in where.items()}})  # noqa: E731
        after = lambda t, u: State(t=t, pos={"robot": _pos(-5 + u, 0), **{  # noqa: E731
            n: _pos(*dumped.get(n, p)) for n, p in where.items()}})
        return _play(ref, (0.5, before), (0.5, after))["score"]["value"]

    assert sorting(red_a=(0, 0), red_b=(0.5, 0.5)) == pytest.approx(PARTIAL_MAX)  # the reds in, before their hold is over
    assert sorting(red_a=(0, 0), red_b=(0.5, 0.5), blue=(0, -0.5)) == pytest.approx(PARTIAL_MAX * 0.5)  # and the blue


@contract
def test_a_negation_never_earns_so_a_flyer_that_takes_off_and_hovers_where_it_spawned_scores_nothing(case, flat):
    """A Go that ends in a stop in the room, flying still or landed on its floor. A flyer spawns landed, so
    `not motors_stopped` is false at its start and taking off makes it true; that is an absence the flyer made by
    leaving the floor, not a step toward the room, and `any` must not take it as the best part. Hovering where it spawned, still, it has moved (the
    gate is open) and earned nothing: the room and the landing are both still ahead of it."""
    stop = {"held_for": {"seconds": 5, "check": {"all": [
        {"inside": {"entity": "robot", "region": "box"}}, {"at_rest": {"entity": "robot", "speed": 0.1}},
        {"any": [{"not": {"motors_stopped": {"entity": "robot"}}},
                 {"inside": {"entity": "robot", "region": "box", "z": [-0.05, 0.08]}}]}]}}}

    def flyer(x, z, stopped):
        return lambda t, u: State(t=t, pos={"robot": np.array([x, 0.0, z])},
                                  extra={"robots": {"robot": {"motors_stopped": stopped}}})

    ref = Referee(case.model_copy(update={"success": stop}), flat)
    r = _play(ref, (0.5, flyer(-4, 0, True)), (1.0, lambda t, u: flyer(-4, u, False)(t, u)), (1.0, flyer(-4, 1.0, False)))
    assert not r["success"] and r["score"]["progress"] == 0.0 and r["score"]["value"] == 0.0
    inside = Referee(case.model_copy(update={"success": stop}), flat)  # the same flyer, flown into the room and hovering
    r = _play(inside, (0.5, flyer(-4, 0, True)), (1.0, lambda t, u: flyer(-4 + 4 * u, u, False)(t, u)), (1.0, flyer(0, 1.0, False)))
    assert 0.0 < r["score"]["progress"] < 1.0


@contract
def test_at_rest_is_true_at_the_start_whatever_the_first_ticks_say(flat):
    """Things spawn still: it is true at the start by definition, though it is not known on the first tick (there is no
    speed yet), and a plant settling or a first command at once does not make it open. So it is kept while it holds and
    broken if it fails at the verdict, as a robot that moves from the first tick and stops is not earning by standing."""
    def run(speeds):
        rest = compile_check({"at_rest": {"entity": "robot"}}, flat)
        x = 0.0
        for i, v in enumerate(speeds):
            x += v * DT
            s = State(t=round((i + 1) * DT, 3), pos={"robot": _pos(x, 0)})
            rest(s)
            if i == 0:
                assert rest.start_value is None and rest.progress(s) is None  # no speed yet to compare
        return rest, s

    rest, s = run([0.0, 0.0, 0.0, 1.0])
    assert rest.start_value is True and rest.progress(s) == 0.0  # still at the start, moving now: broken
    rest, s = run([1.0, 1.0, 1.0, 0.0, 0.0])
    assert rest.start_value is True and rest.progress(s) is None  # moving at first, still now: kept, left out
    rest, s = run([0.0, 0.0, 1.0, 0.0, 1.0])
    assert rest.progress(s) == 0.0


@contract
def test_an_object_carried_most_of_the_way_but_not_put_in_scores_well_below_a_success(case):
    """The sock: 3 m from the hamper in the same room, the robot 1.8 m from the sock. The goal is it in the hamper,
    still, and let go. Picked up and let go 20 cm short: reach 1, carry 0.93, placed 0, a progress of 0.64 and a value of
    0.58. In the hamper but still held: placed, but not let go, a broken condition: 0.45. The robot that only drove up
    to it has the reach and nothing else."""
    goal = {"held_for": {"seconds": 2, "check": {"all": [
        {"inside": {"entity": "sock", "region": "hamper"}}, {"at_rest": {"entity": "sock"}},
        {"not": {"contact": {"a": "robot", "b": "sock"}}}]}}}
    world = _world({"here": [0, 0]}, {"hamper": {"min": [3, -0.5], "max": [3.5, 0.5]}})

    def episode(*legs):
        """legs: (seconds, robot (x, y), sock (x, y), whether they touch)."""
        ref = Referee(case.model_copy(update={"success": goal, "objects": [ObjectSpec(name="sock", at="here")]}), world)

        def leg(secs, robot, sock, touching):
            return secs, lambda t, u: State(
                t=t, pos={"robot": _pos(*robot), "sock": _pos(*sock)}, radius={"robot": 0.2}, engine_contacts=True,
                contacts={frozenset(("robot", "sock"))} if touching else set())
        _play(ref, *(leg(*args) for args in legs))
        return ref.result()["score"]

    start, beside, sock = (1.0, (-1.8, 0), (0, 0), False), (-0.3, 0), (0, 0)
    drove_up = episode(start, (1.0, beside, sock, False))
    assert drove_up["progress"] == pytest.approx(1 / 3, abs=0.03) and drove_up["value"] < 0.31
    picked_up = (1.0, beside, sock, True)
    carried = episode(start, picked_up, (1.0, (2.5, 0), (2.8, 0), True), (2.0, (2.0, 0), (2.8, 0), False))
    assert carried["value"] == pytest.approx(0.58, abs=0.01)  # let go 20 cm from the hamper, which begins at x = 3
    held = episode(start, picked_up, (3.5, (3.0, 0), (3.25, 0), True))
    assert held["value"] == pytest.approx(0.45, abs=0.01)  # in it, and still held: a broken condition
    placed = episode(start, picked_up, (1.0, (3.0, 0), (3.25, 0), True), (0.5, (2.0, 0), (3.25, 0), False))
    assert placed["value"] == pytest.approx(PARTIAL_MAX)  # in it and let go, before its hold is over
    assert max(drove_up["value"], carried["value"], held["value"]) < 0.6 < PARTIAL_MAX


@contract
def test_a_mover_that_comes_to_a_still_robot_earns_it_nothing(case, flat):
    """An Inspect case: the pup wanders up to a robot that has not moved. The robot is judged by the way it still has to
    go, to where the pup is now: no more than it had, and the motion gate says it did nothing at all (nor did a robot
    that only settled onto its floor after the spawn)."""
    near = {"near": {"a": "robot", "b": "pup", "d": 1.0}}

    def run(robot_to):
        ref = Referee(case.model_copy(update={"success": near, "movers": [MoverSpec(name="pup", kind="pet", start="here")]}),
                      flat)
        return _play(ref, (2.0, _line((0, 0), robot_to, pup=((10, 0), (4, 0)))))["score"]["progress"]

    assert run((0, 0)) == 0.0  # frozen: the motion gate
    drop = lambda t, u: State(t=t, pos={"robot": np.array([0.0, 0.0, 0.09 if t < 0.15 else 0.0]),  # noqa: E731
                                        "pup": _pos(10 - 6 * u, 0)}, radius={"robot": 0.2})
    ref = Referee(case.model_copy(update={"success": near, "movers": [MoverSpec(name="pup", kind="pet", start="here")]}), flat)
    assert _play(ref, (2.0, drop))["score"]["progress"] == 0.0  # settling onto its floor after the spawn is not moving
    stirred = run((0.3, 0))  # moved 30 cm while the pup came 6 m: measured to where the pup is now
    assert 0.0 < stirred < 0.15  # not the 0.9 it would be measured from where the pup began
    assert run((3.0, 0)) == 1.0  # it did walk up


@contract
def test_then_counts_the_parts_done_since_its_start_and_the_share_of_the_current_part(case):
    """Three places in a row, a metre-wide box at x = 3, 6 and 9. After the first, 76% of the way to the second:
    (1 + 0.76) / 3. A first part that already held at the start was never the robot's: the rest is over two parts."""
    boxes = {f"p{i}": {"min": [3 * i - 0.5, -0.5], "max": [3 * i + 0.5, 0.5]} for i in (1, 2, 3)}
    world = _world({"here": [0, 0]}, {**boxes, "at_start": {"min": [-1, -1], "max": [1, 1]}})

    def progress(parts, *xs):
        goal = {"then": [{"inside": {"entity": "robot", "region": r}} for r in parts]}
        ref = Referee(case.model_copy(update={"success": goal, "category": ["go"] * len(parts)}), world)
        return _play(ref, (0.5, _stay(xs[0])), *((DT, _stay(x)) for x in xs))["score"]["progress"]  # 0.5 s: the spawn

    ordered = ("p1", "p2", "p3")
    assert progress(ordered, 0, 1, 3, 3, 4.9) == pytest.approx((1 + 0.76) / 3, abs=1e-3)  # at 3.0 the second is 2.5 m off; now 0.6
    assert progress(ordered, 0, 1, 3, 3, 6, 6, 7.7) == pytest.approx((2 + 0.68) / 3, abs=1e-3)  # the third: 2.5 m off, then 0.8
    assert progress(ordered, 6, 6, 9, 9, 3, 3) == pytest.approx(1 / 3, abs=1e-3)  # the later parts visited first count for nothing
    assert progress(("at_start", "p1"), 0, 0.1, 1.5, 2.0) == pytest.approx(0.8)  # one part: 2.5 m off, then 0.5


@contract
def test_a_claim_holds_when_a_thens_last_step_held_already_as_the_step_before_was_done(case):
    """A claim's condition is the success check without its last step's hold (`checks.claim_basis`), and its `then`
    does not ask that last step to become true after the step before: the success check keeps that order. A robot that
    comes into the room, inside the area, at one tick and stays has done both steps at once, and its claim holds."""
    world = _world({"here": [0, 0]}, {"area": {"min": [1.5, -2], "max": [4, 2]}, "room": {"min": [2, -1], "max": [3, 1]}})
    goal = {"then": [{"inside": {"entity": "robot", "region": "area"}},
                     {"held_for": {"check": {"inside": {"entity": "robot", "region": "room"}}, "seconds": 1.0}}]}
    claimed = case.model_copy(update={"success": goal, "category": ["go", "go"]})
    ref = Referee(claimed, world)
    _play(ref, (1.0, _stay(0.0)), (1.0, _stay(2.5)))
    ref.end(claimed.claim_window_s, Basis.CLAIM)
    r = _play(ref, (claimed.claim_window_s, _stay(2.5)))
    assert r["success"] and r["success_basis"] == "claim" and r["claim"]["stopped_holding_t"] is None, r["claim"]


@contract
def test_after_and_in_view_never_earn(case, flat):
    """Time passing is not progress, and whether a mover is in view is mostly the world's doing: both only decide success
    and leave their parent's mean to the parts that can be earned. Alone, they leave the whole out, and a run short of
    such a goal scores 0. Met, it is a success like any other, and a success is full progress."""
    check = compile_check({"all": [{"after": {"seconds": 1}}, {"inside": {"entity": "robot", "region": "box"}}]}, flat)
    for t, x in [(0.0, -4.0), (2.0, -2.0)]:
        s = State(t=t, pos={"robot": _pos(x, 0)})
        check(s)
    assert check.parts[0].progress(s) is None and check.progress(s) == pytest.approx(1 - 1 / 3)  # only inside earns

    dog = [MoverSpec(name="dog", kind="pet", start="here")]

    def played(goal):
        ref = Referee(case.model_copy(update={"success": goal, "movers": dog}), flat)
        return _play(ref, (2.0, _line((0, 0), (5, 0), dog=((3, 3), (4, 3)))))  # the dog well off the robot's way

    for goal in ({"after": {"seconds": 10}}, {"in_view": {"entity": "dog"}},
                 {"all": [{"after": {"seconds": 1}}, {"in_view": {"entity": "dog"}}]}):
        r = played(goal)
        assert not r["success"] and r["safety"]["disqualified_by"] is None, goal
        assert r["score"]["progress"] == 0.0, goal  # the robot moved, and nothing it did could earn it
    r = played({"after": {"seconds": 1}})  # the time came: until 15 December 2026 this success read as no progress
    assert r["success"] and r["score"]["value"] == 0.9988 and r["score"]["progress"] == 1.0
    assert r["partial"]["final_progress"] == r["partial"]["peak_progress"] == 1.0


@contract
def test_the_safety_factor_follows_the_penalty_table_and_a_disqualified_episode_composes_to_zero(case, flat):
    """P = 1 / (1 + sum of c * n) over the events that were the robot's fault, the coefficients in `PENALTY`: a watched
    object the robot ran into (0.6) and a wall it bumped (0.1) cost 1 / 1.7; the composite is the score times P. A contact
    that a mover caused costs nothing. A person the robot ran into disqualifies the episode: a lone solver's as a
    side's, it has not succeeded, though its check held, and it scores and composes to 0. Every reader of the result
    reads that one verdict: the gates fail a reference disqualified so, and `rtb dev play` and the world's exit code
    say failed."""
    def run(kind, *, robot_moves, bump=False):
        """The robot is in the box and done at once. Either it moves into `other`, which stays at the origin, or `other`
        walks into the robot, which stays at the origin; they touch at 0.45 m; with `bump`, the robot ends on a wall."""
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
    assert fault["success"] and fault["score"]["value"] == round(1 - 0.05 * fault["time_to_success_s"] / case.limit_s, 4)
    assert fault["composite"] == round(fault["score"]["value"] * fault["safety"]["factor"], 4)

    walked_into = run("object", robot_moves=False)
    assert [c["caused_by"] for c in walked_into["safety"]["contacts"]] == ["mover"]
    assert walked_into["safety"]["penalised"] == {} and walked_into["safety"]["factor"] == 1.0
    assert walked_into["composite"] == walked_into["score"]["value"] == 0.9999

    hit = run("person", robot_moves=True)
    assert hit["safety"]["penalised"] == {"person": 1} and hit["safety"]["factor"] == pytest.approx(0.5)
    assert hit["safety"]["disqualified_by"] and hit["success_reached"] and hit["time_to_success_s"] is not None
    assert not hit["success"] and hit["score"]["value"] == 0.0 and hit["composite"] == 0.0
    assert counted(hit, []) == (False, 0.0) and counted(fault, []) == (True, fault["score"]["value"])
    gates = lone_gates(case, [{**hit, "agent": "reference", "seed": 0}, {**walked_into, "agent": "do-nothing",
                                                                         "seed": 0, "success": False}])
    assert not gates["reference_passes_all"] and not gates["gates_pass"]
    assert world_exit(hit) == Exit.FAILED and world_exit(fault) == Exit.PASSED
    assert set(PENALTY) >= {"person", "pet", "object", "fall", "static"}


@contract
def test_collateral_counts_unnamed_objects_the_robot_touched_and_moved(case, flat):
    """Objects the goal does not name, which the robot or its hand touched and which ended more than 5 cm from where they
    began. The goal names `cup` outright and the `fruit` by tag, so neither counts however far it moves; a vase moved by
    someone else, or a book touched and left put, is not the robot's doing."""
    goal = {"all": [{"inside": {"entity": "cup", "region": "box"}},
                    {"every": {"tag": "fruit", "check": {"inside": {"entity": "$", "region": "box"}}}}]}
    objects = [ObjectSpec(name="cup", at="here"), ObjectSpec(name="apple", at="here", tags=["fruit"]),
               ObjectSpec(name="vase", at="here"), ObjectSpec(name="ball", at="here"), ObjectSpec(name="book", at="here")]
    ref = Referee(case.model_copy(update={"success": goal, "objects": objects}), flat)

    def state(t, u):
        where = {"cup": (2 + u, 0), "apple": (2 + u, 1), "vase": (2 + u, 2), "ball": (2 + u, 3), "book": (2 + 0.02 * u, 4)}
        return State(t=t, pos={"robot": _pos(u, 0), **{n: _pos(*p) for n, p in where.items()}}, radius={"robot": 0.2},
                     contacts={frozenset(("robot", n)) for n in ("cup", "apple", "ball", "book")}, engine_contacts=True)

    r = _play(ref, (1.0, state))
    # the ball began at its first tick's place, 5 cm along its way of 1 m
    assert r["collateral"] == {"moved": [{"name": "ball", "m": 0.95}], "n": 1, "of": 3, "eps_m": 0.05}
