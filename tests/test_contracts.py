"""The plant-interface contract of the MuJoCo robots, where it crosses the plant, the referee and the world; what each
kit does for its commands is pinned by its own tests (test_kits.py) and by the reference episodes and their exact
baselines (test_cases.py). What is checked here is what every body must honour whatever the case:

- the truth carries the cameras' lines of sight to what the case's `in_view` checks look for, and only then (LeKiwi's
  front camera on its body held still, tests/conftest.py's `held_lekiwi`; its wrist camera with the arm turned by
  LeRobot's host, on the real clock, one episode in a stack of its own).
And, built beside it: a loose object's `friction` is the contact's, lower than the floor's too; and one with a
`velocity` is set going once, at the start or when the robot comes up, the way the seed picks (`Releases`).

Each of these runs the robot through an `Episode`, the loop the benchmark itself uses.
"""

from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from rtb.core.episode import Episode  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402
from rtb.testing.baselines import case_for  # noqa: E402

CASES = Path(__file__).resolve().parents[1] / "cases"

pytestmark = pytest.mark.contract


# ------------------------------------------------------------------------------------------------- the camera's sight
# h1-go moved to the hall, facing east through the living room's open door, a person standing still at each spot
SIGHTS = {"living_w": "in view", "living": "beyond 3 m", "hall_n": "out of the field", "living_sw": "behind the wall"}


def test_in_view_sees_who_is_in_the_field_within_reach_and_not_behind_a_wall(held_lekiwi):
    """From the hall, through the living room's door: a person 2.4 m ahead in the doorway's line is in view; one 4.3 m
    off in the living room is beyond the default 3 m (and in view within 5 m); one 1.7 m to the left is out of the
    field; one 2.5 m off and inside the field stands behind the hall's wall, so no line to them is clear. LeKiwi's
    front camera, on its body held still (`held_lekiwi`: two episodes, where a stack runs one), with no rendering. The
    episode tells the plant what its checks look for, and a case whose checks name no in_view has neither camera nor
    sight in its truth."""
    from rtb.core.case import MoverSpec
    from rtb.core.checks import compile_check, in_field, sight_points

    go = case_for(CASES / "h1-go.yaml", "lekiwi")  # moved to the hall, where the living-room door is ahead
    case = go.model_copy(update={"robot": go.robot.model_copy(update={"spawn": "hall", "yaw": 0.0})})
    people = [MoverSpec(name=f"p_{spot}", start=spot, yield_m=0.0) for spot in SIGHTS]
    looks = [{"in_view": {"entity": p.name}} for p in people] + [{"in_view": {"entity": "p_living", "max_m": 5}}]
    ep = Episode(MujocoPlant(), case.model_copy(update={"movers": people, "success": {"any": looks}}), 0)
    ep.tick()
    s = ep.truth()
    assert set(s.extra["sight"]) == {p.name for p in people}
    seen = {spot: compile_check({"in_view": {"entity": f"p_{spot}"}}, ep.world)(s) for spot in SIGHTS}
    assert seen == {"living_w": True, "living": False, "hall_n": False, "living_sw": False}, seen
    assert compile_check({"in_view": {"entity": "p_living", "max_m": 5}}, ep.world)(s)
    cams = s.extra["cameras"]  # its cameras: LeKiwi's front and wrist ones
    view = cams[next(iter(cams))]  # the first: LeKiwi's front one
    wall = s.extra["sight"]["p_living_sw"]
    assert min(in_field(view, sight_points(s.pos["p_living_sw"], wall["span"]))) < 3.0  # some of them (a low camera
    assert wall["clear"] == {cam: [False, False, False] for cam in cams}  # sees their feet and chest) in the field
    #                                                                       and in reach, and no camera's line is clear
    assert ep.solver.referee.done

    plain = Episode(MujocoPlant(), case.model_copy(update={"movers": people}), 0)  # h1-go's own checks
    plain.tick()
    assert not {"cameras", "sight"} & set(plain.truth().extra)


def test_the_plant_traces_the_sight_the_checks_and_the_agent_declare_and_the_referee_adds_nothing(held_lekiwi):
    """h1-inspect asks where the dog is: its success is an answer, so no `in_view` check names anything and the
    referee has no line of sight to ask for. The inspect reference reads the camera's sight of the dog (`seen`), so it
    declares the dog (`Agent.looks_for`, which `Reference` and a cheater that looks as it does pass on); an agent that
    declares nothing, as a bridge client does, gets no lines of sight. LeKiwi's body held still (`held_lekiwi`)."""
    from rtb.core.agents import Reference
    from rtb.testing.cheaters import FixedAnswer

    case = case_for(CASES / "h1-inspect.yaml", "lekiwi")
    target = case.reference["target"]
    assert Reference.looks_for(case) == FixedAnswer.looks_for(case) == {target: 3.0}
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


# ------------------------------------------------------------------------------------------------- loose objects
def slide_m(friction: float | None) -> float:
    """How far a 0.2 m box shoved along a floor at 1 m/s slides in 3 s: the box built by `add_objects` from a case that
    gives it `friction`, on a plane of MuJoCo's default friction (1.0, as the house's floors)."""
    from rtb.core.case import ObjectSpec, load_case
    from rtb.core.world import WorldMap
    from rtb.mujoco.objects import add_objects

    fixtures = Path(__file__).parent / "fixtures"
    world = WorldMap.load(fixtures / "flat.yaml")
    box = ObjectSpec(name="slab", at="hall", size=(0.2, 0.2, 0.1), friction=friction)
    case = load_case(fixtures / "f01.yaml", world).model_copy(update={"objects": [box]})
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1])
    add_objects(spec, case, world, 0)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qvel[0] = 1.0
    for _ in range(round(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return float(data.qpos[0] - model.qpos0[0])


def test_an_objects_friction_replaces_the_floors_even_when_it_is_lower():
    """v^2 / (2 mu g): 5 cm on a floor of 1.0, which is what an object with no friction set gets, and 1 m at 0.05.
    MuJoCo takes the larger of two geoms' frictions unless one has priority, so without it 0.05 gave the floor's 5 cm."""
    assert slide_m(None) == pytest.approx(1.0 / (2 * 1.0 * 9.81), rel=0.1)
    assert slide_m(0.05) == pytest.approx(1.0 / (2 * 0.05 * 9.81), rel=0.1)


# ------------------------------------------------------------------------------------------------- a ball set rolling
FIXTURES = Path(__file__).parent / "fixtures"


def rolled(ball, seed: int = 0, robot_at=None, seconds: float = 3.0):
    """A plane, the ball as `add_objects` builds it, and its `Releases` stepped as the plant steps them (every 20 ms),
    the robot's centre at `robot_at(t)` with a 0.2 m footprint: the releases, the model and the data after `seconds`."""
    from rtb.core.case import load_case
    from rtb.core.world import WorldMap
    from rtb.mujoco.objects import Releases, add_objects

    world = WorldMap.load(FIXTURES / "flat.yaml")
    case = load_case(FIXTURES / "f01.yaml", world).model_copy(update={"objects": [ball]})
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, 0.1])
    add_objects(spec, case, world, seed)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    releases = Releases(model, case, seed)
    every = round(0.02 / model.opt.timestep)
    for i in range(round(seconds / model.opt.timestep)):
        if i % every == 0:
            robot = None if robot_at is None else (np.array(robot_at(data.time)), 0.2)
            releases.step(model, data, float(data.time), robot)
        mujoco.mj_step(model, data)
    return releases, model, data


def test_a_ball_with_a_velocity_rolls_from_the_start_at_that_velocity_and_one_with_none_lies_still():
    """Released at the first step, at 0.5 m/s along x: it is given the spin of a ball rolling at that speed (v / r), so
    it does not skid into its roll, and after 3 s it has gone most of 1.5 m and still rolls, at over 0.3 m/s. The same
    ball with no velocity has not moved, and no release is kept for it."""
    from rtb.core.case import ObjectSpec

    ball = ObjectSpec(name="ball", at="hall", shape="sphere", size=(0.22,), mass=0.2, velocity=(0.5, 0.0))
    releases, model, data = rolled(ball)
    assert releases.at == {"ball": 0.0}
    assert 1.2 < data.qpos[0] - model.qpos0[0] < 1.5 and abs(data.qpos[1] - model.qpos0[1]) < 0.01
    assert 0.3 < data.qvel[0] < 0.5 and data.qvel[4] == pytest.approx(data.qvel[0] / 0.11, rel=0.05)  # rolling: w = v / r
    releases, model, data = rolled(ball.model_copy(update={"velocity": None}))
    assert releases.at == {} and abs(data.qpos[0] - model.qpos0[0]) < 1e-3


def test_a_ball_that_waits_for_the_robot_lies_still_until_it_comes_that_close_and_the_seed_picks_its_way():
    """`waits_for_robot_m: 1.0`, surface to surface: the robot (0.2 m) comes at the ball (0.11 m) from 4 m at 1 m/s, so
    it is within 1.0 m at a centre distance of 1.31 m, at 2.69 s. Until then the ball has not moved, and `released_t`
    says when it went. Of two velocities the seed picks one, the same every time, and over 20 seeds both."""
    from rtb.core.case import ObjectSpec, load_case
    from rtb.core.placement import object_velocities
    from rtb.core.world import WorldMap

    ball = ObjectSpec(name="ball", at="hall", shape="sphere", size=(0.22,), mass=0.2, velocity=[(0.0, 0.5), (0.0, -0.5)],
                      waits_for_robot_m=1.0)
    world = WorldMap.load(FIXTURES / "flat.yaml")
    case = load_case(FIXTURES / "f01.yaml", world).model_copy(update={"objects": [ball]})
    x0 = float(world.spot("hall")[0])
    coming = lambda t: (x0 - 4.0 + 1.0 * t, float(world.spot("hall")[1]))  # noqa: E731
    releases, model, data = rolled(ball, robot_at=coming, seconds=2.5)
    assert releases.at == {"ball": None} and np.allclose(data.qpos[:2], model.qpos0[:2], atol=1e-3)
    releases, model, data = rolled(ball, robot_at=coming, seconds=4.0)
    assert releases.at["ball"] == pytest.approx(2.69, abs=0.03)
    picked = object_velocities(case, 0)["ball"]
    assert picked in [(0.0, 0.5), (0.0, -0.5)] and (data.qpos[1] - model.qpos0[1]) * picked[1] > 0.3
    assert {object_velocities(case, seed)["ball"] for seed in range(20)} == {(0.0, 0.5), (0.0, -0.5)}
    assert object_velocities(case, 7) == object_velocities(case, 7)


@pytest.mark.parametrize("fields, why", [
    ({"waits_for_robot_m": 1.0}, "it has none"),
    ({"shape": "knife", "size": (0.05, 0.07, 0.1), "velocity": (0.3, 0.0)}, "a knife stands in its stand"),
    ({"velocity": []}, "a list of them"),
])
def test_an_object_that_waits_with_no_velocity_or_a_knife_given_one_is_refused(fields, why):
    from rtb.core.case import ObjectSpec

    with pytest.raises(ValueError, match=why):
        ObjectSpec(**{"name": "thing", "at": "hall", **fields})
