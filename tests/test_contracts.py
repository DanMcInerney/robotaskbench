"""What the MuJoCo world does whatever the robot: what its cameras have a clear line to, how a loose object slides and
rolls, and what a shove and a delay do."""

from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.core.agents import Agent, Reference
from rtb.core.case import Case, MoverSpec, ObjectSpec, Realism, ShockSpec, load_case
from rtb.core.checks import compile_check, in_field, sight_points
from rtb.core.episode import Episode
from rtb.core.pairs import case_for
from rtb.core.placement import object_velocities
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.mujoco.objects import Releases, add_objects
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.importer import import_robot

CASES = Path(__file__).resolve().parents[1] / "cases"
FIXTURES = Path(__file__).parent / "fixtures"





# from the hall, facing east through the living room's open door, a person standing still at each spot
SIGHTS = {"living_w": "in view", "living": "beyond 3 m", "hall_n": "out of the field", "living_sw": "behind the wall"}


def test_in_view_sees_who_is_in_the_field_within_reach_and_not_behind_a_wall(held_lekiwi):
    go = case_for(CASES / "h1-go.yaml", "lekiwi")
    case = go.model_copy(update={"robot": go.robot.model_copy(update={"spawn": "hall", "yaw": 0.0})})
    people = [MoverSpec(name=f"p_{spot}", start=spot, yield_m=0.0) for spot in SIGHTS]
    looks = [{"in_view": {"entity": p.name}} for p in people] + [{"in_view": {"entity": "p_living", "max_m": 5}}]
    ep = Episode(MujocoPlant(), case.model_copy(update={"movers": people, "success": {"any": looks}}), 0)
    ep.tick()
    s = ep.truth()
    seen = {why for spot, why in SIGHTS.items() if compile_check({"in_view": {"entity": f"p_{spot}"}}, ep.world)(s)}
    assert seen == {"in view"} and compile_check(looks[-1], ep.world)(s)
    # some of the one behind the wall is in the first camera's field and reach, and no camera's line to them is clear
    cams, wall = s.extra["cameras"], s.extra["sight"]["p_living_sw"]
    assert min(in_field(next(iter(cams.values())), sight_points(s.pos["p_living_sw"], wall["span"]))) < 3.0
    assert wall["clear"] == {cam: [False, False, False] for cam in cams}

    plain = Episode(MujocoPlant(), case.model_copy(update={"movers": people}), 0)  # its checks ask for no sight
    plain.tick()
    assert not {"cameras", "sight"} & set(plain.truth().extra)


def test_the_plant_traces_the_sight_the_checks_and_the_agent_declare_and_the_referee_adds_nothing(held_lekiwi):
    """h1-inspect's success is an answer, so no check asks for a line of sight: the house's reference declares the dog
    it looks for (`Agent.looks_for`), and a client that declares nothing gets none."""
    case = case_for(CASES / "h1-inspect.yaml", "lekiwi")
    target = case.reference["target"]
    assert Reference.looks_for(case) == {target: 3.0}
    # a reference that is not an inspect one looks for nothing
    assert Reference.looks_for(case_for(CASES / "h1-go.yaml", "turtlebot3")) == {}

    def traced(**kw):
        ep = Episode(MujocoPlant(), case, 0, **kw)
        try:
            ep.tick()
            return set(ep.truth().extra.get("sight", {}))
        finally:
            ep.plant.close()

    assert traced() == set()  # a client that declares nothing
    assert traced(looks_for=Reference.looks_for(case)) == {target}


def _on_a_floor(thing: ObjectSpec, seed: int = 0):
    """A plane as smooth as the house's floors, with the thing as `add_objects` builds it: the model, and its case."""
    world = WorldMap.load(FIXTURES / "flat.yaml")
    case = load_case(FIXTURES / "f01.yaml", world).model_copy(update={"objects": [thing]})
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, 0.1])
    add_objects(spec, case, world, seed)
    return spec.compile(), case


def slide_m(friction: float | None) -> float:
    """How far a 0.2 m box shoved along the floor at 1 m/s slides in 3 s."""
    model, _ = _on_a_floor(ObjectSpec(name="slab", at="hall", size=(0.2, 0.2, 0.1), friction=friction))
    data = mujoco.MjData(model)
    data.qvel[0] = 1.0
    for _ in range(round(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return float(data.qpos[0] - model.qpos0[0])


def test_an_objects_friction_replaces_the_floors_even_when_it_is_lower():
    """v^2 / (2 mu g). MuJoCo takes the larger of two geoms' frictions unless one has priority."""
    assert slide_m(None) == pytest.approx(1.0 / (2 * 1.0 * 9.81), rel=0.1)
    assert slide_m(0.05) == pytest.approx(1.0 / (2 * 0.05 * 9.81), rel=0.1)


BALL = ObjectSpec(name="ball", at="hall", shape="sphere", size=(0.22,), mass=0.2, velocity=(0.5, 0.0))


def rolled(ball: ObjectSpec, robot_at=None, seconds: float = 3.0):
    """The ball on the floor with its `Releases` stepped as the plant steps them, the robot's centre at `robot_at(t)`
    with a 0.2 m footprint: when it was released, how far it went, and the data after `seconds`."""
    model, case = _on_a_floor(ball)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    releases = Releases(model, case, 0)
    every = round(0.02 / model.opt.timestep)
    for i in range(round(seconds / model.opt.timestep)):
        if i % every == 0:
            robot = None if robot_at is None else (np.array(robot_at(data.time)), 0.2)
            releases.step(model, data, float(data.time), robot)
        mujoco.mj_step(model, data)
    return releases.at, data.qpos[:2] - model.qpos0[:2], data


def test_a_ball_with_a_velocity_rolls_from_the_start_at_that_velocity_and_one_with_none_lies_still():
    """It is given the spin of a ball rolling at that speed, v / r, so it does not skid into its roll."""
    at, went, data = rolled(BALL)
    assert at == {"ball": 0.0} and 1.2 < went[0] < 1.5 and abs(went[1]) < 0.01
    assert 0.3 < data.qvel[0] < 0.5 and data.qvel[4] == pytest.approx(data.qvel[0] / 0.11, rel=0.05)
    at, went, _ = rolled(BALL.model_copy(update={"velocity": None}))
    assert at == {} and abs(went[0]) < 1e-3


def test_a_ball_that_waits_for_the_robot_lies_still_until_it_comes_that_close_and_the_seed_picks_its_way():
    """The robot, 0.2 m, comes at the ball, 0.11 m, from 4 m at 1 m/s: 1.0 m from it, surface to surface, at 2.69 s."""
    ball = BALL.model_copy(update={"velocity": [(0.0, 0.5), (0.0, -0.5)], "waits_for_robot_m": 1.0})
    x, y = WorldMap.load(FIXTURES / "flat.yaml").spot("hall")[:2]

    def coming(t):
        return x - 4.0 + t, y

    at, went, _ = rolled(ball, robot_at=coming, seconds=2.5)
    assert at == {"ball": None} and np.allclose(went, 0.0, atol=1e-3)
    at, went, _ = rolled(ball, robot_at=coming, seconds=4.0)
    case = _on_a_floor(ball)[1]
    picked = [object_velocities(case, seed)["ball"] for seed in range(20)]
    assert at["ball"] == pytest.approx(2.69, abs=0.03) and went[1] * picked[0][1] > 0.3
    assert set(picked) == {(0.0, 0.5), (0.0, -0.5)} and object_velocities(case, 7)["ball"] == picked[7]


@pytest.mark.parametrize("fields, why", [
    ({"waits_for_robot_m": 1.0}, "it has none"),
    ({"shape": "knife", "size": (0.05, 0.07, 0.1), "velocity": (0.3, 0.0)}, "a knife stands in its stand"),
    ({"velocity": []}, "a list of them"),
])
def test_an_object_that_waits_with_no_velocity_or_a_knife_given_one_is_refused(fields, why):
    with pytest.raises(ValueError, match=why):
        ObjectSpec(**{"name": "thing", "at": "hall", **fields})


def test_a_shove_moves_a_car_aside_a_fields_delay_holds_its_commands_back_and_its_battery_sags(tmp_path):
    car = import_robot("template:ackermann_car", tmp_path / "car", name="real_car")
    calm = Case.model_validate({
        "id": "shove", "engine": "mujoco", "world": "house", "say": "Drive east.", "category": ["go"],
        "seeds": {"dev": [0]}, "limit_s": 3.0, "robot": {"name": str(car), "spawn": "living"},
        "success": {"inside": {"entity": "robot", "region": "dining"}}})
    shove = ShockSpec(t_s=0.6, entity="robot", force_n=(0.0, 60.0, 0.0), duration_s=0.35, label="side_shove")

    class Straight(Agent):
        def act(self, obs, state=None):
            return [{"verb": "drive_ackermann", "speed": 1.2, "steer": 0.0, "ttl_s": 0.3}]

    ended = []
    rough = Realism(profile="field", battery_sag_pct=10.0, shocks=[shove])
    for case in (calm, calm.model_copy(update={"realism": rough})):
        with closing(MujocoPlant(render=False)) as plant:
            run_episode(plant, case, seed=0, agent=Straight())
            ended.append((plant.truth().pos["robot"], plant.report().get("realism_engine")))
    (straight, _), (shoved, field) = ended
    assert abs(shoved[1] - straight[1]) > 0.08 and shoved[0] < straight[0]
    assert [s["label"] for s in field["shocks_fired"]] == ["side_shove"] and field["commands_delayed"] > 0
    assert field["forced_voltage_drop_pct"] == pytest.approx(10.0, abs=0.05)
