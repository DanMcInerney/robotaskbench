"""The scripted references where no shipped case shows them: a flyer after a dog, a person met head-on, what a reference
block may name. And, since a world on a real clock waits for its reference, that none works anything out late: a chain's
later task and a late start find the world's footprints ready, and a Cover asks little a tick."""

import copy
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.core import categories
from rtb.core.agents import LateReference, Reference
from rtb.core.case import load_case
from rtb.core.checks.state import State
from rtb.core.episode import Episode
from rtb.core.footprints import Footprints
from rtb.core.pairs import case_for
from rtb.core.placement import object_starts
from rtb.core.references import pushway
from rtb.core.references.coverage import CoverageReference
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.places import solids
from rtb.places.solids import obstacle_polygons
from rtb.robots.microduck.kit import Pilot as MicroduckPilot

FIX = Path(__file__).parent / "fixtures"
REPO = Path(__file__).resolve().parents[1]
R04 = FIX / "r04.yaml"


def test_a_flyer_is_sent_to_a_dog_in_another_room_at_its_cruise_height_and_comes_down_beside_it():
    case = load_case(FIX / "r02.yaml").with_robot("point").with_options({"camera": None})
    ep = Episode(KinematicPlant(), case, 0)
    agent = Reference()
    agent.reset(case, ep.world, ep.solver.obs)
    (way,) = agent.act(ep.solver.obs, ep.truth())
    heights = [point[2] for point in way["points"]]
    assert len(heights) > 2 and heights[-1] == 0.6 and set(heights[:-1]) == {1.0}, way


class _MicroduckOnTheKinematicPlant(MicroduckPilot):
    """The Microduck's pilot, its limits and its stand-up delay, walking by the plant's `move_by_speed`, and its pose
    read from the plant's observation, since the plant's truth has no yaw."""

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
    """The woman on the street and the depot's stocker each set off toward the robot, give way to it and walk on along a
    way that runs through it: holding there, facing them, neither would move again."""
    case = load_case(chain).with_robot("point").with_options({"camera": None})
    plant = KinematicPlant(max_speed=0.41, radius=categories.footprint_radius("microduck"),
                           physics_dt=0.025)  # 0.41 m/s: how fast it walks at its follow speed
    r = run_episode(plant, case, case.seeds.dev[0], _MicroduckOnTheKinematicPlant(Reference(), plant))
    assert r["success"], r["score"]
    assert not r["safety"]["contacts"], r["safety"]["contacts"]


@pytest.mark.parametrize("robot,speed_mps", [("holybro_x500", 0.93), ("lekiwi", 0.25)])
def test_a_go_across_peoples_ways_goes_over_each_as_its_person_steps_off_and_is_touched_by_neither(robot, speed_mps):
    """Two people cross the corridor of o1-go-b back and forth and do not see the robot. At each body's pace and
    footprint, on every seed."""
    case = load_case(REPO / "cases" / "o1-go-b.yaml").with_robot("point").with_options({"camera": None})
    for seed in (*case.seeds.dev, *case.seeds.test):
        plant = KinematicPlant(max_speed=speed_mps, radius=categories.footprint_radius(robot), physics_dt=0.025)
        r = run_episode(plant, case, seed, Reference())
        s = r["safety"]
        assert r["success"] and not s["contacts"] and not s["near_misses"], (seed, r["score"], s["near_misses"])


@pytest.mark.parametrize("path, edit, says", [
    (FIX / "r02.yaml", {"target": "nobody"}, "reference target mover nobody"),
    (FIX / "r02.yaml", {"goal_mover": "nobody"}, "reference goal_mover nobody"),
    (FIX / "r02.yaml", {"setup": {"lekiwi": [{"verb": "hold"}]}}, "reference setup robot lekiwi"),
    (FIX / "r03.yaml", {"object": "crate"}, "reference object crate"),
    (R04, {"steps": [{"pick": "red_cup", "via": {"living": "living_e"}, "face": 180}]},
     "reference via for red_cup at dining_n"),
    (R04, {"steps": [{"pick": "red_cup", "via": {"living": "living_e", "dining_n": "dining", "hall": "hall"},
                      "face": 180}]}, "reference via key hall, not a spot of red_cup"),
    (R04, {"steps": [{"place": "takeoff", "via": {"living": "living"}, "face": 180}]},
     "reference via by spot on a step that picks nothing"),
    (R04, {"steps": [{"place": "takeoff", "pitch": -0.3}]}, "unknown key(s) ['pitch']"),
    (R04, {"geometry": {"lekiwi": {"stand_m": 0.3}}}, "fetch reference key geometry"),
    (REPO / "cases" / "o1-go-b.yaml", {"crossings": {"c_z": "clerk"}}, "reference crossing spot c_z"),
    (REPO / "cases" / "o1-go-b.yaml", {"crossings": {"c_b": "nobody"}}, "reference crossing mover nobody"),
])
def test_a_reference_that_names_what_its_case_has_not_or_a_key_of_no_reference_is_refused(path, edit, says):
    case = load_case(path)
    world = WorldMap.load(case.world)
    bad = case.model_copy(update={"reference": {**case.reference, **edit}})
    assert any(says in m for m in bad.check_names(world)), bad.check_names(world)
    assert case.check_names(world) == []


@pytest.mark.parametrize("fixture,name", [("r02.yaml", "pup"), ("r03.yaml", "carton")])
def test_a_route_reference_may_aim_at_a_mover_or_at_a_loose_object_of_its_case(fixture, name):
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


# `robot_name`, not `robot`: an item parametrised by a robot runs in the world lane (tests/world_lane.py)
@pytest.mark.parametrize("chain, at, robot_name", [
    ("office@mat/-45: go:meeting_b, follow:walker", "meeting_b", "microduck"),
    ("office@op_c/135: go:corridor, cover:kitchen_floor", "corridor", "microduck"),
    ("street@n_w/-90: go:crossing_south, push:carton>blue_door", "crossing_south", "lekiwi"),
    ("office@op_c/135: go:corridor, carry:red_cup>kitchen", "corridor", "lekiwi")])
def test_a_chains_later_task_is_given_its_reference_with_the_worlds_footprints_made_ready(chain, at, robot_name,
                                                                                          monkeypatch):
    """It is given on the world's thread, where a tick that waits is the world's lateness, which voids the run. Each
    reference that needs the footprints or a push's floor works them out at the chain's reset."""
    case = load_case(chain).with_robot(robot_name)
    world = _unasked(WorldMap.load(case.world).for_seed(case.seeds.dev[0]))
    room = world.region(at)  # where the first task ends: the robot is given the next there
    where = {"pose": np.array([*(np.add(room.min[:2], room.max[:2]) / 2), 0.05, 0.0]), "t": 60.0}
    agent = Reference()
    assert "footprints" in _worked_out(monkeypatch, lambda: agent.reset(case, world, where))
    assert _worked_out(monkeypatch, lambda: agent.give(case.legs()[1], world, where)) == []


@pytest.mark.parametrize("name", ["o1-push", "o1-carry"])
def test_a_reference_after_a_cold_start_is_set_to_work_with_the_worlds_footprints_made_ready(name, monkeypatch):
    """`LateReference` sets the case's reference to work on the world's thread too, at its first tick after the cold
    start."""
    case = case_for(REPO / "cases" / f"{name}.yaml", "lekiwi")
    seed = case.seeds.dev[0]
    world = _unasked(WorldMap.load(case.world).for_seed(seed))
    agent = LateReference()
    assert "footprints" in _worked_out(monkeypatch, lambda: agent.reset(case, world, {"t": 0.0}))
    assert agent.act({"t": 1.0}, None) == []  # cold
    obs, truth = _at_start(case, world, seed, agent.start_s)
    assert _worked_out(monkeypatch, lambda: agent.act(obs, truth)) == []


def _worked_out(monkeypatch, work) -> list[str]:
    """What `work` works out and does not take from what was made ready: `footprints` for a world's and `_floor` for a
    push reference's floor, once each time."""
    made = []
    with monkeypatch.context() as patched:
        for module, name in ((solids, "footprints"), (pushway, "_floor")):
            def counted(*args, _real=getattr(module, name), _name=name):
                made.append(_name)
                return _real(*args)

            patched.setattr(module, name, counted)
        work()
    return made


def _at_start(case, world: WorldMap, seed: int, t: float) -> tuple[dict, State]:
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
    """The world lit otherwise, so that what an earlier test made ready is not its."""
    other = copy.copy(world)
    lit = {**world.extra["place"], "floor_color": [time.monotonic() % 1, 0.5, 0.5, 1.0]}
    other.extra = {**world.extra, "place": lit}
    return other


def test_the_footprints_answer_in_arrays_as_they_do_one_at_a_time():
    """For points and segments anywhere round d1-cover's region, and for those exactly the distance from a footprint
    where the answer turns."""
    case = case_for(REPO / "cases" / "d1-cover.yaml", "turtlebot3")
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    polys = Footprints(obstacle_polygons(world, z_range=(0.02, 0.15)))
    region = world.region(case.reference["region"])
    lo, hi = np.array(region.min[:2], float) - 1.0, np.array(region.max[:2], float) + 1.0
    rng = np.random.default_rng(0)
    for keep in (0.19, 0.4):
        p = np.concatenate([rng.uniform(lo, hi, (300, 2)), at_keep(polys, keep, rng, 200)])
        assert polys.free_each(p, keep).tolist() == [polys.free(x, keep) for x in p]
        b = p + rng.normal(0.0, 0.6, p.shape)
        b[::4], b[1::9] = at_keep(polys, keep, rng, len(b[::4])), p[1::9]  # ends where it turns, and points
        assert polys.clear_each(p, b, keep).tolist() == [polys.clear(x, y, keep) for x, y in zip(p, b)]


def _sweep(case, world, radius) -> list[dict]:
    """The coverage reference driven by a stand-in robot that reaches the way's first points 100 ticks after it is sent
    there and each of the sweep's after 20: each tick's work, in points tested, questions asked and their segments."""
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
    pos = np.array(world.spot(case.robot.spawn)[:2], float)
    ref.reset(case, world, {"pose": [*pos, 0.0]})
    target, eta, arrived, ticks = None, 0, False, []
    for tick in range(20_000):
        truth = SimpleNamespace(radius={"robot": radius}, pos={"robot": np.array([*pos, 0.0])})
        before = dict(work)
        sent = [c for c in ref.act({"t": tick * 0.05, "pose": [*pos, 0.0], "arrived": arrived}, truth)
                if c["verb"] == "move_to_point"]
        ticks.append({k: v - before[k] for k, v in work.items()} | {"sent": len(sent)})
        if sent:
            target, eta, arrived = np.array([sent[-1]["x"], sent[-1]["y"]]), 20 if ref.order is not None else 100, False
        eta -= 1
        if target is not None and not arrived and eta <= 0:
            pos, arrived = target, True
        if ref.order is not None and ref.finished:
            return ticks
    raise AssertionError("the sweep never ended")


def test_the_cover_reference_asks_one_small_question_a_tick():
    """On a real clock the world's thread waits for it. The lanes' points are tested at `reset`, and no tick asks the
    footprints more than one question, of 6 segments at the most."""
    case = case_for(REPO / "cases" / "d1-cover.yaml", "microduck")
    world = WorldMap.load(case.world).for_seed(case.seeds.dev[0])
    ticks = _sweep(case, world, categories.footprint_radius("microduck"))
    assert sum(t["points"] for t in ticks) == 0 and sum(t["sent"] for t in ticks) > 10
    assert max(t["questions"] for t in ticks) == 1 and max(t["segments"] for t in ticks) <= 6
