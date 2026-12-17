"""The reference kinds no case in cases/ uses yet, each run end to end on its own small case in tests/fixtures (the
house, fixed spots and starts, one robot), through the kit's own commands:
- track (r02): the Crazyflie finds a wandering dog in another room and stays with it, low and facing it (the flyer
  half, which no shipped pair uses until the Crazyflie's camera deck). The ground half, a robot that follows a person
  through two doors and waits facing them, had the K1 (fixture r01, retired 5 November 2026) and waits for a robot that
  follows, the Microduck or the Pupper v3;
- push (r03): no episode runs it here. The K1 went round a box and pushed it to the front door; LeKiwi's four shipped Push
  pairs run the same reference end to end (tests/test_cases.py: LeKiwi's h1-push in `rtb dev test`, every pair under
  RTB_SWEEP=1), so r03
  stays for the contract checks that read its reference block;
- fetch (r04): LeKiwi picks the cup from whichever room the seed put it in (the pick's way in keyed by that spot) and
  sets it down on the floor.
And a Follow whose person comes at the robot head-on (F2's chains on the street and in the depot), on the kinematic
plant behind the Microduck's pilot: the track reference steps off their way, lets them by and follows them.
Plus the contract that a case's reference block names only what the case and its world have, and the coverage
reference's, since on a real clock the world waits for it: its work a tick is pinned, its commands are those of all the
work done at `via`, and the footprints it asks answer in arrays as one at a time (d1-cover, no episode). And, for the
same reason, a chain's later task is given its reference without the world's footprints worked out again.

The cases in cases/ that use these kinds are checked by tests/test_cases.py against their baselines, as every case is.
"""

import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from rtb.core import categories, footprints  # noqa: E402
from rtb.core.agents import LateReference, Reference, Started  # noqa: E402
from rtb.core.case import load_case  # noqa: E402
from rtb.core.checks.state import State  # noqa: E402
from rtb.core.episode import Episode  # noqa: E402
from rtb.core.footprints import Footprints, obstacle_polygons  # noqa: E402
from rtb.core.pairs import case_for  # noqa: E402
from rtb.core.placement import object_starts  # noqa: E402
from rtb.core.references import coverage, pushway  # noqa: E402
from rtb.core.references.coverage import CoverageReference  # noqa: E402
from rtb.core.references.route import Leg  # noqa: E402
from rtb.core.runner import run_episode  # noqa: E402
from rtb.core.world import WorldMap  # noqa: E402
from rtb.fake.plant import KinematicPlant  # noqa: E402
from rtb.robots.microduck.kit import Pilot as MicroduckPilot  # noqa: E402
from rtb.kits.pilot import pilot_for  # noqa: E402
from rtb.kits.wire import relayed  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402
from rtb.core.angles import wrap  # noqa: E402

FIX = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[1]


def track(case, seed: int = 0, until_done: bool = True):
    """The case's reference through its kit's pilot, tick by tick: (result, rows of t, robot x, y, z, yaw and the
    target's x, y)."""
    target = case.reference["target"]
    case = relayed(case)  # unsealed, as `run_episode`'s
    ep = Episode(MujocoPlant(), case, seed)
    try:
        agent = pilot_for(case, Reference(), ep.plant)
        agent.reset(case, ep.world, ep.solver.obs)
        rows = []
        while not ep.solver.over and not (until_done and ep.solver.referee.done):
            for cmd in agent.act(ep.solver.obs, ep.truth()):
                ep.solver.command(cmd)
            ep.tick()
            s = ep.truth()
            rows.append((ep.t, *s.pos["robot"][:3], s.robot("robot", "yaw"), *s.pos[target][:2]))
        return ep.result("reference"), np.array(rows)
    finally:
        ep.plant.close()


def clean(r):
    """No contact, no bump, no fall, nothing refused."""
    s = r["safety"]
    assert not (s["contacts"] or s["static_bumps"] or s["falls"]), s
    assert r["refused_commands"] == []


def test_a_flyer_finds_a_dog_in_another_room_and_stays_with_it_low_and_facing_it():
    """The Crazyflie flies the corridor at 1 m, then holds about 1 m from the dog at 0.6 m up (the case's goal_z),
    facing it, as a drone's camera needs."""
    case = load_case(FIX / "r02.yaml")
    r, rows = track(case)
    assert r["success"], r["score"]
    clean(r)
    t, xy, z, yaw, dog = rows[:, 0], rows[:, 1:3], rows[:, 3], rows[:, 4], rows[:, 5:7]
    assert z[(t > 4.0) & (t < 8.0)].min() > 0.9  # cruising (its takeoff reaches 1 m by about 4 s)
    held = t >= r["time_to_success_s"] - 10.0  # the 10 s it stayed with the dog, 0.3 to 0.7 m up (the case's check)
    dist = np.hypot(*(dog - xy).T)
    assert dist[held].max() < 1.4, dist[held].max()
    bearing = np.arctan2(dog[:, 1] - xy[:, 1], dog[:, 0] - xy[:, 0])
    assert np.median(np.abs([wrap(a) for a in (bearing - yaw)[held]])) < 0.35


# What the Microduck walks at its follow speed, `FOLLOW_VMAX` (rtb/robots/microduck/kit.py's Pilot)
MICRODUCK_FOLLOW_MPS = 0.41


class _MicroduckOnTheKinematicPlant(MicroduckPilot):
    """The Microduck's pilot, its limits and its stand-up delay, on the kinematic plant: it walks by the plant's
    `move_by_speed`, as long-lived as robotd's twist, and reads its pose from the plant's observation, since the
    plant's truth has no yaw. The plant refuses its stand-up verbs, which are the kit's."""

    def reset(self, case, world, obs):
        self.obs = obs
        super().reset(case, world, obs)

    def act(self, obs, truth=None):
        self.obs = obs
        return super().act(obs, truth)

    def pose(self) -> np.ndarray:
        return np.asarray(self.obs["pose"], dtype=float)

    def inner_obs(self, obs: dict) -> dict:
        return {**super().inner_obs(obs), "pose": np.asarray(obs["pose"], dtype=float)}

    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        return [{"verb": "move_by_speed", "vx": vx, "vy": vy, "yaw_rate": wz, "ttl_s": 0.5}]


@pytest.mark.parametrize("chain", ["street@n_blue/-45: follow:walker", "depot@fl_e/-135: follow:stocker"])
def test_a_follow_met_head_on_steps_off_its_persons_way_lets_them_by_and_follows_them(chain):
    """F2's chains 11, 12 and 15: the woman on the street crosses north toward
    a robot come down from the north, the depot's stocker sets off east toward one met from the east. Each gave way to
    the robot within yield_m and, once it had waited 2 s, walked on along a way that ran through it, never within
    0.15 m of a robot: with the track reference holding, facing them, neither moved again. The reference now steps off
    their way and lets them by (and, where one stands waiting for the robot to be farther off, gives them room along
    it), then follows them to the end of their walk, touching no one. The Follow alone, from the chain's start, on the
    kinematic plant at the Microduck's walking speed and footprint, behind its pilot. Seen to fail with the reference
    holding as it did (the street's woman stands for good, 0.30 m off), with no room given (the depot's stocker waits
    for good, 0.57 m off), and with the robot stepping aside only as far as lets them by, without the margin (both)."""
    case = load_case(chain).with_robot("point").with_options({"camera": None})  # the plant's camera: none to draw
    # stepped twice a tick: each takes under 0.5 s in a full suite; stepped once a tick, the depot's stocker never waits
    # within the release distance, so no room is asked of the robot
    plant = KinematicPlant(max_speed=MICRODUCK_FOLLOW_MPS, radius=categories.footprint_radius("microduck"),
                           physics_dt=0.025)
    r = run_episode(plant, case, case.seeds.dev[0], _MicroduckOnTheKinematicPlant(Reference(), plant))
    assert r["success"], r["score"]
    assert not r["safety"]["contacts"], r["safety"]["contacts"]


@pytest.mark.parametrize("robot,speed_mps", [("crazyflie", 0.93), ("lekiwi", 0.25)])
def test_a_go_across_peoples_ways_goes_over_each_as_its_person_steps_off_and_is_touched_by_neither(robot, speed_mps):
    """o1-go-b, each of its six seeds, on the kinematic plant at each listed body's pace and footprint: two people
    cross the corridor back and forth, do not see the robot, and walk through one on their line. The crossing
    reference reaches the room with no contact and no near miss. Seen to fail with the route reference the case had
    (touched on seed 2 as the drone, and on 0, 2 and 101 as LeKiwi)."""
    case = load_case(REPO / "cases" / "o1-go-b.yaml").with_robot("point").with_options({"camera": None})
    for seed in (*case.seeds.dev, *case.seeds.test):
        plant = KinematicPlant(max_speed=speed_mps, radius=categories.footprint_radius(robot), physics_dt=0.025)
        r = run_episode(plant, case, seed, Reference())
        s = r["safety"]
        assert r["success"] and not s["contacts"] and not s["near_misses"], (seed, r["score"], s["near_misses"])


@pytest.mark.contract
@pytest.mark.parametrize("fixture,edit,missing", [
    ("r02.yaml", {"target": "nobody"}, "reference target mover nobody"),
    ("r03.yaml", {"object": "crate"}, "reference object crate"),
    ("r04.yaml", {"steps": [{"pick": "red_cup", "via": {"living": "living_e"}, "face": 180}]},
     "reference via for red_cup at dining_n"),
    ("r04.yaml", {"steps": [{"pick": "red_cup", "via": {"living": "living_e", "dining_n": "dining", "hall": "hall"},
                             "face": 180}]}, "reference via key hall, not a spot of red_cup"),
    ("r04.yaml", {"steps": [{"place": "takeoff", "via": {"living": "living"}, "face": 180}]},
     "reference via by spot on a step that picks nothing"),
    ("r02.yaml", {"goal_mover": "nobody"}, "reference goal_mover nobody"),
    ("r02.yaml", {"setup": {"turtlebot3": [{"verb": "hold"}]}}, "reference setup robot turtlebot3"),
    ("../../cases/o1-go-b.yaml", {"crossings": {"c_z": "clerk"}}, "reference crossing spot c_z"),
    ("../../cases/o1-go-b.yaml", {"crossings": {"c_b": "nobody"}}, "reference crossing mover nobody"),
])
def test_a_track_push_or_keyed_fetch_reference_names_only_what_its_case_has(fixture, edit, missing):
    case = load_case(FIX / fixture)
    world = WorldMap.load(case.world)
    bad = case.model_copy(update={"reference": {**case.reference, **edit}})
    assert missing in bad.check_names(world)
    assert case.check_names(world) == []


@pytest.mark.contract
def test_a_fetch_reference_takes_only_its_own_keys():
    """A key a fetch block does not take, in the block or in a step, a retired option among them (`geometry`), is
    refused when the case loads, not ignored: `FetchBlock` owns the keys the reference reads (rtb/core/references/
    arm.py)."""
    case = load_case(FIX / "r04.yaml")
    world, ref = WorldMap.load(case.world), case.reference
    block = case.model_copy(update={"reference": {**ref, "geometry": {"lekiwi": {"stand_m": 0.3}}}})
    assert block.check_names(world) == ["fetch reference key geometry"]
    steps = [{**ref["steps"][0], "pitch": -0.3}, *ref["steps"][1:]]
    step = case.model_copy(update={"reference": {**ref, "steps": steps}})
    assert any("unknown key(s) ['pitch']" in m for m in step.check_names(world))


@pytest.mark.contract
@pytest.mark.parametrize("fixture,name", [("r02.yaml", "pup"), ("r03.yaml", "carton")])
def test_a_route_reference_may_aim_at_a_mover_or_at_a_loose_object_of_its_case(fixture, name):
    """`goal_mover` reads where the thing is from the truth, which holds the case's movers and its loose objects."""
    case = load_case(FIX / fixture)
    route = case.model_copy(update={"reference": {"kind": "route", "goal": "hall", "goal_mover": name}})
    assert route.check_names(WorldMap.load(case.world)) == []


def at_keep(polys: Footprints, keep: float, rng, n: int) -> np.ndarray:
    """n points exactly `keep` from a footprint: off an edge along its normal, or round a corner."""
    out = []
    for _ in range(n):
        q = polys.polys[rng.integers(len(polys.polys))]
        i = rng.integers(len(q))
        c, e = q[i], q[(i + 1) % len(q)] - q[i]
        if rng.random() < 0.3:
            a = rng.uniform(0, 2 * np.pi)
            out.append(c + keep * np.array([np.cos(a), np.sin(a)]))
        else:
            out.append(c + e * rng.random() + np.array([-e[1], e[0]]) / np.linalg.norm(e) * keep * rng.choice([-1, 1]))
    return np.array(out)


@pytest.mark.contract
# `robot_name`, not `robot`: an item parametrised by a robot runs in the world lane (rtb/testing/world_lane.py)
@pytest.mark.parametrize("chain, at, robot_name", [
    ("office@mat/-45: go:meeting_b, follow:walker", "meeting_b", "microduck"),
    ("office@op_c/135: go:corridor, cover:kitchen_floor", "corridor", "microduck"),
    ("street@n_w/-90: go:crossing_south, push:carton>blue_door", "crossing_south", "lekiwi"),
    ("office@op_c/135: go:corridor, carry:red_cup>kitchen", "corridor", "lekiwi")])
def test_a_chains_later_task_is_given_its_reference_with_the_worlds_footprints_made_ready(chain, at, robot_name,
                                                                                          monkeypatch):
    """A chain's later task is given its reference on the world's thread in a run in process, where a tick that waits
    for it is the world's lateness: on the real-time host the gate voids the run (`world_late`), the machine's fault.
    A Microduck chain whose follow came after a cover was void on every try on a DGX Spark (29 November 2026), the world 83
    ms late as the follow was given: the office's footprints, worked out again. The track, coverage and fetch
    references' footprints, and the push reference's floor (rtb/core/references/pushway.py, several times as long again),
    are made ready before the first step (`Reference.reset`), so none is worked out as the task is given. The world is
    one no reference has asked of yet (lit otherwise): what one ask made ready is no other's."""
    case = load_case(chain).with_robot(robot_name)
    world = _unasked(WorldMap.load(case.world).for_seed(case.seeds.dev[0]))
    room = world.region(at)  # where the first task ends: the robot is given the next there
    where = {"pose": np.array([*(np.add(room.min[:2], room.max[:2]) / 2), 0.05, 0.0]), "t": 60.0}
    agent = Reference()
    assert "_footprints" in _worked_out(monkeypatch, lambda: agent.reset(case, world, where))
    assert _worked_out(monkeypatch, lambda: agent.give(case.legs()[1], world, where)) == []


@pytest.mark.contract
@pytest.mark.parametrize("name", ["h1-push", "o1-push", "o1-carry", "s1-pickup"])
def test_a_reference_after_a_cold_start_is_set_to_work_with_the_worlds_footprints_made_ready(name, monkeypatch):
    """`LateReference` sets the case's reference to work at its first tick after the cold start, on the world's
    thread. LeKiwi's Push, Carry and Pickup failed there in the sweep's cold starts on a DGX Spark (29 November 2026): the
    push reference's floor (rtb/core/references/pushway.py), or the layout's footprints for the arm's drives, was worked
    out on that tick. Each task's reference is made ready at the late reference's own reset, before the first step, so
    neither is. The world is one no reference has asked of yet (lit otherwise)."""
    case = case_for(REPO / "cases" / f"{name}.yaml", "lekiwi")
    seed = case.seeds.dev[0]
    world = _unasked(WorldMap.load(case.world).for_seed(seed))
    agent = LateReference()
    assert "_footprints" in _worked_out(monkeypatch, lambda: agent.reset(case, world, {"t": 0.0}))
    assert agent.act({"t": 1.0}, None) == []  # cold
    obs, truth = _at_start(case, world, seed, agent.start_s)
    assert _worked_out(monkeypatch, lambda: agent.act(obs, truth)) == []
    assert isinstance(agent.phase, Started)


def _worked_out(monkeypatch, work) -> list[str]:
    """What `work` works out and does not take from what was made ready: `_footprints` for a layout's footprints and
    `_floor` for a push reference's floor, once each time. Counted, not timed: as a share of the thread's time (until
    30 November 2026) one reading in five full runs was 9.7 ms of 35, where 30 alone read 2.1."""
    made = []
    with monkeypatch.context() as patched:
        for module, name in ((footprints, "_footprints"), (pushway, "_floor")):
            def counted(*args, _real=getattr(module, name), _name=name):
                made.append(_name)
                return _real(*args)

            patched.setattr(module, name, counted)
        work()
    return made


def _at_start(case, world: WorldMap, seed: int, t: float) -> tuple[dict, State]:
    """What the robot reports and the referee's truth at t, with the robot and the case's things where they start."""
    x, y = case.robot.start(world)[:2]
    yaw = float(case.robot.yaw)
    placed = object_starts(case, world, seed)
    truth = State(t=t, pos={"robot": np.array([x, y, 0.0]), **{n: np.array(p[:3], float) for n, p in placed.items()}},
                  radius={"robot": categories.footprint_radius("lekiwi")},
                  extra={"robots": {"robot": {"yaw": yaw}},
                         "object_frames": {n: np.array([[np.cos(p[3]), -np.sin(p[3]), 0.0],
                                                        [np.sin(p[3]), np.cos(p[3]), 0.0], [0.0, 0.0, 1.0]])
                                           for n, p in placed.items()}})
    return {"t": t, "pose": np.array([x, y, 0.0, yaw]), "arrived": True}, truth


def _unasked(world: WorldMap) -> WorldMap:
    """The world lit otherwise: one no reference has asked of yet, so what one ask made ready is no other's."""
    other = copy.copy(world)
    other.extra = {**world.extra, "layout": {**world.extra["layout"], "lights": {"asked": time.monotonic_ns()}}}
    return other


@pytest.mark.contract
def test_the_footprints_answer_in_arrays_as_they_do_one_at_a_time():
    """`Footprints.free_each` and `clear_each`, which the coverage reference asks, answer as `free` and `clear` do: for
    points and segments anywhere round d1-cover's region, and for those exactly the distance from a footprint where
    the answer turns (`EACH_MARGIN_M`)."""
    case = case_for(REPO / "cases" / "d1-cover.yaml", "turtlebot3")
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    polys = Footprints(obstacle_polygons(case, world, z_range=(0.02, 0.15)))
    region = world.region(case.reference["region"])
    lo, hi = np.array(region.min[:2], float) - 1.0, np.array(region.max[:2], float) + 1.0
    rng = np.random.default_rng(0)
    for keep in (0.19, 0.4):
        p = np.concatenate([rng.uniform(lo, hi, (300, 2)), at_keep(polys, keep, rng, 200)])
        assert polys.free_each(p, keep).tolist() == [polys.free(x, keep) for x in p]
        b = p + rng.normal(0.0, 0.6, p.shape)
        b[::4], b[1::9] = at_keep(polys, keep, rng, len(b[::4])), p[1::9]  # ends where it turns, and points
        assert polys.clear_each(p, b, keep).tolist() == [polys.clear(x, y, keep) for x, y in zip(p, b)]


def sweep(case, world, radius, pace) -> tuple[list[str], list[dict]]:
    """The coverage reference driven tick by tick by a stand-in robot that reaches each point of the way to `via` 100
    ticks after it's sent there, and each of the sweep's `pace` ticks after: (each tick's commands, each tick's work:
    the points it tested (`Footprints.free_each`, the lanes' cut), the questions it asked (`clear_each`, their order)
    and their segments, and whether it was the tick at `via`)."""
    work = {"points": 0, "questions": 0, "segments": 0}

    class Counted(Footprints):
        def free_each(self, p, keep):
            work["points"] += len(p)
            return super().free_each(p, keep)

        def clear_each(self, a, b, keep):
            work["questions"] += 1
            work["segments"] += len(np.reshape(a, (-1, 2)))
            return super().clear_each(a, b, keep)

    ref = CoverageReference()
    ref._obstacles = lambda: Counted(CoverageReference._obstacles(ref).polys)
    spawn = world.spot(case.robot.spawn)
    pos = np.array([float(spawn[0]), float(spawn[1])])
    ref.reset(case, world, {"pose": [*pos, 0.0]})
    target, eta, arrived, log, ticks = None, 0, False, [], []
    for tick in range(20_000):
        truth = SimpleNamespace(radius={"robot": radius}, pos={"robot": np.array([*pos, 0.0])})
        before, swept = dict(work), ref.swept
        cmds = ref.act({"t": tick * 0.05, "pose": [*pos, 0.0], "arrived": arrived}, truth)
        ticks.append({**{k: v - before[k] for k, v in work.items()}, "via": ref.swept and not swept})
        log.append(json.dumps(cmds))
        for c in cmds:
            if c["verb"] == "move_to_point":
                target, eta, arrived = np.array([c["x"], c["y"]]), pace if ref.swept else 100, False
        if target is not None and not arrived:
            eta -= 1
            if eta <= 0:
                pos, arrived = target, True
        if ref.swept and ref.leg is Leg.DONE:
            return log, ticks
    raise AssertionError("the sweep never ended")


@pytest.mark.contract
@pytest.mark.parametrize("body", ["turtlebot3", "crazyflie"])  # not `robot`: no kit runs, so not in the world lane
def test_the_cover_reference_does_a_question_of_work_a_tick_and_commands_as_if_it_did_it_all_at_via(body,
                                                                                                   monkeypatch):
    """On a real clock the reference runs on the world's thread, which waits for it, and so do the robot's answers
    (rtb/core/references/coverage.py). Its work is pinned a tick, not timed: on d1-cover, with the robot 20 ticks to
    each point of the sweep, no tick tests a lane's point (they're cut at `reset`), and none asks the footprints more
    than one question, of 6 segments at the most (the tick at `via` orders the first piece all at once: here, one
    question). And each tick's commands, the robot 20 ticks to a point or 3, are those of ordering each piece only when
    the robot would otherwise reach the path's end (as when it outruns the order), and of cutting and ordering the
    lanes all at `via`."""
    case = case_for(REPO / "cases" / "d1-cover.yaml", body)
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    radius = categories.footprint_radius(body)
    slow, work = sweep(case, world, radius, 20)
    assert sum(t["points"] for t in work) == 0 and sum(t["via"] for t in work) == 1
    assert max(t["questions"] for t in work) == 1 and max(t["segments"] for t in work) <= 6
    assert sum('"move_to_point"' in t for t in slow) > 10
    each = [slow, sweep(case, world, radius, 3)[0]]
    monkeypatch.setattr(coverage, "ASKS", 0)  # each piece ordered as the robot reaches the path's end
    assert [sweep(case, world, radius, pace)[0] for pace in (20, 3)] == each
    monkeypatch.setattr(coverage, "AHEAD", 10**9)  # every piece ordered at `via` ...
    monkeypatch.setattr(categories, "footprint_radius", lambda robot: None)  # ... and every lane cut there
    assert [sweep(case, world, radius, pace)[0] for pace in (20, 3)] == each
