"""People, pets and cars as someone watching a trial sees them (rtb/actors). They walk here without an engine, but for
the last test's."""

import itertools
import math
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from rtb.actors.movers import MoverSet
from rtb.actors.yielding import MIN_GAP_M
from rtb.core.case import MoverSpec, load_case
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.mujoco.plant import MujocoPlant

FIX = Path(__file__).parent / "fixtures"
CASES = Path(__file__).parent.parent / "suites" / "standard" / "cases"
DT = 0.02
NOWHERE = np.array([1e3, 1e3, 0.0])  # a robot's, where nobody comes


def _stood(xy: np.ndarray, for_s: float, where: np.ndarray | None = None) -> bool:
    """Whether it stayed within half a metre for `for_s` at a stretch, of the steps `where` counts."""
    n = round(for_s / DT)
    return any(np.ptp(xy[k:k + n], axis=0).max() < 0.5 and (where is None or where[k:k + n].all())
               for k in range(0, len(xy) - n, 25))


def test_nothing_a_mission_asks_for_lies_where_people_walk():
    """They don't move loose things, so they would be seen to walk through one."""
    met = []
    for case in map(load_case, sorted(CASES.glob("*.yaml"))):
        world, folk = WorldMap.load(case.world), [m for m in case.movers if m.kind != "car"]
        things = [(o.name, spot, world.spots[spot][:2] + np.array(o.offset_at(spot))) for o in case.objects for spot in o.spots()]
        if not folk or not things:
            continue
        movers, ways = MoverSet(folk, world, 0), []
        for k in range(1500):
            movers.step(k * 0.2, 0.2, [(NOWHERE, 0.2)])
            ways += [m.pos[:2] for m in movers]
        met += [(case.id, name, spot) for name, spot, at in things if np.hypot(*(np.array(ways) - at).T).min() < 0.4]
    assert not met


def test_someone_who_waited_for_the_robot_goes_where_they_are_to_go():
    """The robot comes up after 20 s."""
    world = WorldMap.load("house")
    spec = MoverSpec(name="host", kind="person", start="kitchen", schedule=[[0, "living"]], waits_for_robot_m=1.0)
    movers = MoverSet([spec], world, 0)
    (host,) = movers
    for k in range(round(26.0 / DT)):
        at = host.pos + [1.2, 0.0, 0.0] if 20.0 <= k * DT < 20.1 else NOWHERE
        movers.step(k * DT, DT, [(at, 0.2)])
        assert host.goal == ("kitchen" if host.waiting else "living"), k * DT
    assert np.hypot(*(host.pos[:2] - world.spots["kitchen"][:2])) > 1.0


@pytest.mark.parametrize("hover_m", [0.0, 0.2])
@pytest.mark.parametrize("mission, seed", [("task-10", 0), ("task-27", 1), ("task-32", 2)])
def test_nobody_stands_for_long_before_a_robot_in_their_way(mission, seed, hover_m):
    """It is still, or drifts as a hovering drone does. They wait a few seconds, then go somewhere else, and never walk
    into it."""
    case = load_case(next(CASES.glob(f"{mission}-*.yaml")))
    world, spec = WorldMap.load(case.world).for_seed(seed), case.movers[0]

    def walk(robot_at) -> np.ndarray:
        movers, out = MoverSet([spec], world, seed), []
        for k in range(round(150.0 / DT)):
            movers.step(k * DT, DT, [(robot_at(k * DT), 0.2)])
            (person,) = movers
            out.append([*person.pos[:2], person.radius, not person.walker.path])
        return np.array(out)

    alone = walk(lambda t: NOWHERE)
    walked = np.cumsum(np.hypot(*np.diff(alone[:, :2], axis=0).T))
    middle = alone[int(np.searchsorted(walked, 0.4 * walked[-1])), :2]
    met = walk(lambda t: middle + hover_m * np.array([math.cos(t), math.sin(t)]))
    gap = np.hypot(*(met[:, :2] - middle).T) - 0.2 - met[:, 2]
    assert gap.min() < 1.5, "the robot was never in the way"
    assert gap.min() >= MIN_GAP_M - hover_m - 1e-6
    assert not _stood(met[:, :2], 8.0, (gap < 2.0) & (met[:, 3] == 0))


def test_a_person_walks_on_past_a_robot_that_waits_beside_their_way():
    world = WorldMap.load(str(FIX / "flat.yaml"))
    movers = MoverSet([MoverSpec(name="resident", start="hall", schedule=[(0.0, "living")])], world, 0)
    for k in range(round(15.0 / DT)):
        movers.step(k * DT, DT, [(np.array([3.0, 0.9]), 0.2)])
    assert movers.positions()["resident"][:2] == pytest.approx([6.0, 0.0])


def test_people_make_way_for_each_other():
    case = load_case(CASES / "task-16-hospital-rush-rounds.yaml")
    movers, gaps = MoverSet(case.movers, WorldMap.load(case.world), 0), []
    for k in range(round(300 / DT)):
        movers.step(k * DT, DT, [(NOWHERE, 0.2)])
        gaps += [math.dist(a.pos[:2], b.pos[:2]) - a.radius - b.radius for a, b in itertools.combinations(movers, 2)]
    assert min(gaps) > MIN_GAP_M - 0.01


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("mission", ["task-10", "task-20", "task-32"])
def test_people_with_nothing_in_their_way_never_give_it_up(mission, seed, monkeypatch):
    """Mission 20's resident walks at 0.18 m/s: slowly, but on."""
    case = load_case(next(CASES.glob(f"{mission}-*.yaml")))
    world = WorldMap.load(case.world).for_seed(seed)
    alone = [MoverSet([m.model_copy(update={"waits_for_robot_m": 0.0})], world, seed)
             for m in case.movers if m.kind == "person"]
    for m in itertools.chain(*alone):
        monkeypatch.setattr(m.goals, "elsewhere", lambda name=m.name: pytest.fail(f"{name} gave up their way"))
    for movers in alone:
        for k in range(round(300.0 / DT)):
            movers.step(k * DT, DT)


def _corners(car: np.ndarray) -> np.ndarray:
    x, y, yaw = car
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x, y]) + np.array([[1.8, 0.75], [1.8, -0.75], [-1.8, -0.75], [-1.8, 0.75]]) @ np.array([[c, s], [-s, c]])


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two cars' boxes overlap: none of their four axes parts them."""
    p, q = _corners(a), _corners(b)
    for yaw in (a[2], a[2] + math.pi / 2, b[2], b[2] + math.pi / 2):
        axis = np.array([math.cos(yaw), math.sin(yaw)])
        if (p @ axis).max() < (q @ axis).min() or (q @ axis).max() < (p @ axis).min():
            return False
    return True


@pytest.mark.parametrize("seed", [0, 1, 52, 68])
@pytest.mark.parametrize("mission, chased", [("task-18", False), ("task-28", False), ("task-28", True), ("task-35", True)])
def test_cars_keep_going_turn_as_cars_do_and_never_drive_through_each_other(mission, chased, seed):
    """The city's cars for five minutes, alone or with a robot on the first one's tail (it flees)."""
    case = load_case(next(CASES.glob(f"{mission}-*.yaml")))
    world = WorldMap.load(case.world).for_seed(seed)
    movers = MoverSet([m for m in case.movers if m.kind == "car"], world, seed)
    first, robot, out = next(iter(movers)), NOWHERE, []
    for k in range(round(300.0 / DT)):
        if chased:
            robot = first.pos - 6.0 * np.array([math.cos(first.yaw), math.sin(first.yaw), 0.0])
        movers.step(k * DT, DT, [(robot, 0.3)])
        out.append([[*m.pos[:2], m.yaw] for m in movers])
    cars = np.array(out).transpose(1, 0, 2)
    turned = (np.diff(cars[:, :, 2]) + math.pi) % math.tau - math.pi
    assert math.degrees(np.abs(turned).max()) / DT <= 46.0
    for car in cars:
        assert not _stood(car[:, :2], 25.0)
        assert np.hypot(*np.diff(car[:, :2], axis=0).T).sum() > 150.0
    for i, a in enumerate(cars):
        for b in cars[i + 1:]:
            near = np.flatnonzero(np.hypot(*(a - b).T[:2]) < 4.5)
            assert not any(_overlap(a[k], b[k]) for k in near[::5])


def test_the_sedan_speeds_up_for_any_robot_and_stops_for_one_that_stands_in_its_way():
    """For the second of the team as for the first. A drone above it is not in its way."""
    case = load_case(next(CASES.glob("task-35-*.yaml")))
    world = WorldMap.load(case.world).for_seed(0)

    def drives(beside: tuple[float, float]) -> tuple[float, float]:
        """Its top speed, and how near its middle comes to a robot put 12 m ahead of it, `beside` it and as high."""
        movers = MoverSet([m for m in case.movers if m.name == "suspect_car"], world, 0)
        (sedan,) = movers
        for k in range(round(2.0 / DT)):
            movers.step(k * DT, DT, [(NOWHERE, 0.4), (NOWHERE, 0.4)])
        x, y = math.cos(sedan.yaw), math.sin(sedan.yaw)
        robot = sedan.pos + np.array([12.0 * x - beside[0] * y, 12.0 * y + beside[0] * x, beside[1]])
        way = [sedan.pos.copy()]
        for k in range(round(2.0 / DT), round(5.0 / DT)):
            movers.step(k * DT, DT, [(NOWHERE, 0.4), (robot, 0.4)])
            way.append(sedan.pos.copy())
        way = np.array(way)[:, :2]
        return np.hypot(*np.diff(way, axis=0).T).max() / DT, np.hypot(*(way - robot[:2]).T).min()

    (fast, _), (_, stops), (_, low), (_, passes) = drives((6.0, 0.0)), drives((0.0, 0.3)), drives((0.0, 1.6)), drives((0.0, 8.0))
    assert fast == pytest.approx(5.2, abs=0.1)
    assert stops > 3.0 and low > 3.0 and passes < 1.0


def test_cars_mind_a_robot_in_the_engine_without_physics_too():
    plant = KinematicPlant()
    plant.reset(load_case(next(CASES.glob("task-18-*.yaml"))), 0)
    before = {n: at.copy() for n, at in plant.movers.positions().items()}
    plant.step(4.0)
    assert all(math.dist(before[n], at) > 1.0 for n, at in plant.movers.positions().items())


def test_a_seed_moves_everyone_the_same_way_in_every_run():
    """Python orders a set of names otherwise in each process."""
    code = """if True:
        from rtb.actors.movers import MoverSet
        from rtb.core.case import load_case
        from rtb.core.world import WorldMap
        for path in PATHS:
            case = load_case(path)
            movers = MoverSet(case.movers, WorldMap.load(case.world).for_seed(1), 1)
            for k in range(3000):
                movers.step(k * 0.02, 0.02)
            print({name: at.tolist() for name, at in movers.positions().items()})
    """.replace("PATHS", repr([str(next(CASES.glob(f"{m}-*.yaml"))) for m in ("task-15", "task-28")]))
    first, second = (subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed}, check=True,
                                    capture_output=True, text=True).stdout for seed in ("1", "2"))
    assert first == second and "suspect_car" in first


def test_a_carton_on_the_office_floor_stays_where_it_lies_as_people_walk_by():
    """Mission 8's, put on the coworkers' way."""
    case = load_case(next(CASES.glob("task-08-*.yaml")))
    case = case.model_copy(update={"objects": [o.model_copy(update={"offset": (0.0, 0.0), "at": "op_w"}) if o.name == "carton"
                                               else o for o in case.objects]})
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.build(case, 2)
        carton = plant.data.xpos[plant.object_bodies["carton"]]
        lay, nearest = carton.copy(), math.inf
        for _ in range(round(60.0 / DT)):
            plant.step(DT)
            nearest = min(nearest, *(math.dist(m.pos[:2], lay[:2]) for m in plant.movers))
        assert nearest < 0.4, "nobody walked by"
        assert math.dist(carton, lay) < 0.02
