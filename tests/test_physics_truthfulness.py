"""Robots and things move by forces the real ones have: a robot by its own motors and what it touches, a thing by what
pushes it, and nothing starts or stays inside another."""

import math
from contextlib import closing, contextmanager

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.episode import Episode
from rtb.mujoco.plant import MujocoPlant
from rtb.objects.articulated import add_articulated_object
from rtb.places.schema import PropSpec

ROVER = "tests/fixtures/robots/custom_rover/parking.yaml"
MISSIONS = "suites/standard/cases/"
KITCHEN = MISSIONS + "task-06-kitchen-bimanual-cleanup.yaml"


@contextmanager
def built(case):
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case(case) if isinstance(case, str) else case, 0)
        yield plant, plant.adapters["robot"].view


def kitchen():
    """Mission 6 with an imported two-armed robot."""
    case = load_case(KITCHEN)
    case.robot.name = "tests/fixtures/robots/two_arms"
    return case


def tilt(plant, body: int) -> float:
    return math.degrees(math.acos(float(np.clip(plant.data.xmat[body][8], -1.0, 1.0))))


def held_up_by(plant, bodies) -> float:
    """The contacts' normal force between these bodies and all others."""
    force, total = np.zeros(6), 0.0
    for i, contact in enumerate(plant.data.contact):
        inside = [int(plant.model.geom_bodyid[g]) in bodies for g in (contact.geom1, contact.geom2)]
        if inside[0] != inside[1]:
            mujoco.mj_contactForce(plant.model, plant.data, i, force)
            total += force[0]
    return total


def deepest_in_itself(plant, bodies) -> float:
    return max((-contact.dist for contact in plant.data.contact
                if all(int(plant.model.geom_bodyid[g]) in bodies for g in (contact.geom1, contact.geom2))), default=0.0)


@pytest.mark.parametrize("case, command, least_m", [
    (ROVER, {"verb": "move_by_speed", "vx": 1.6, "vy": 0.0, "yaw_rate": 0.35, "ttl_s": 5.0}, 2.5),
    (MISSIONS + "task-10-hospital-pharmacy-loop.yaml", {"verb": "joints", "translate_mobile_base": 0.5}, 0.3)])
def test_a_robot_on_the_ground_stands_and_drives_on_it_by_its_own_motors(case, command, least_m):
    with built(case) as (plant, view):
        root, bodies, d = view.root, set(view.bodies), plant.data
        weight = 9.81 * sum(plant.model.body_mass[b] for b in bodies)
        assert deepest_in_itself(plant, bodies) <= 0.012
        start_z = d.xpos[root][2]
        plant.step(1.0)
        assert abs(d.xpos[root][2] - start_z) <= 0.06 and held_up_by(plant, bodies) >= 0.65 * weight
        assert not d.xfrc_applied[root].any()
        plant.command(command)
        start, held = d.xpos[root][:2].copy(), []
        for _ in range(70):
            plant.step(0.05)
            assert not d.xfrc_applied[root].any() and tilt(plant, root) <= 8.0
            held.append(held_up_by(plant, bodies))
        assert np.linalg.norm(d.xpos[root][:2] - start) >= least_m and np.mean(held) >= 0.65 * weight


def test_a_rovers_wheels_clear_it_at_full_lock_and_it_backs_round_the_way_a_car_does():
    with built(ROVER) as (plant, view):
        for steer in (-0.52, 0.0, 0.52):
            plant.command({"verb": "drive_ackermann", "speed": 1.2, "steer": steer, "ttl_s": 2.0})
            for _ in range(15):
                plant.step(0.05)
                assert deepest_in_itself(plant, set(view.bodies)) <= 0.008, steer
    with built(ROVER) as (plant, view):
        heading = view.yaw()
        for _ in range(20):
            assert plant.command({"verb": "drive_ackermann", "speed": -1.2, "steer": 0.4, "ttl_s": 0.2})["ok"]
            plant.step(0.1)
        assert math.remainder(view.yaw() - heading, math.tau) < -0.15  # left lock, backwards: to the right


def test_a_quadrotor_flies_by_its_four_rotors_and_tilts_to_speed_up():
    with built(MISSIONS + "task-28-city-evasive-pursuit.yaml") as (plant, view):
        d, at, rotors = plant.data, plant.data.xpos[view.root], plant.adapters["robot"].drive.ids
        assert len(rotors) == 4
        start_z = at[2]
        plant.step(0.5)
        assert abs(at[2] - start_z) < 0.02  # on the ground, and not dropped there
        plant.command({"verb": "move_to_point", "x": 38.0, "y": 70.0, "z": 4.0})  # 12 m, the way it faces
        tilted = pushed = 0.0
        for _ in range(70):
            plant.step(0.05)
            assert not d.xfrc_applied[view.root, 3:].any()
            tilted, pushed = max(tilted, tilt(plant, view.root)), max(pushed, d.ctrl[rotors].max())
        assert tilted >= 10.0 and pushed > 2.5 and at[2] > 3.0 and at[0] < 44.0


def test_wind_drags_a_drone_once():
    """The engine's own air does it, so RTB adds no force of its own."""
    with built(MISSIONS + "task-29-yard-storm-survey.yaml") as (plant, view):
        plant.step(0.1)
        assert plant.model.opt.density > 0.5 and not plant.data.xfrc_applied[view.root, :3].any()


@pytest.mark.parametrize("case", [MISSIONS + "task-05-workshop-ft-kitting.yaml", KITCHEN])
def test_no_drawer_starts_inside_its_cabinet(case):
    with built(case) as (plant, _):
        for contact in plant.data.contact:
            names = [plant.model.geom(g).name for g in (contact.geom1, contact.geom2)]
            assert contact.dist >= -0.005 or not all("articulated/" in name for name in names), names


def test_a_hinged_door_opens_when_it_is_pushed():
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    add_articulated_object(spec, PropSpec(name="door", kind="hinged_door", pos=(0.0, 0.0, 0.0), size=(0.9, 0.08, 2.0)))
    model = spec.compile()
    data = mujoco.MjData(model)
    hinge = data.joint("articulated/door/hinge")
    hinge.qfrc_applied[0] = 8.0
    mujoco.mj_step(model, data, 400)
    assert hinge.qpos[0] > 1.2


def test_two_arms_pinch_a_block_and_lift_it():
    with built(kitchen()) as (plant, _):
        x, y, z = np.array(plant.truth().pos["scrap_block"], dtype=float)
        for seconds, command in ((0.0, {"verb": "grip", "close": False}),
                                 (1.5, {"verb": "move_hand_to", "x": x, "y": y, "z": z + 0.14}),
                                 (1.75, {"verb": "move_hand_to", "x": x, "y": y, "z": z + 0.006}),
                                 (1.0, {"verb": "grip", "close": True}),
                                 (1.75, {"verb": "move_hand_to", "x": x, "y": y, "z": z + 0.18})):
            plant.command({**command, "arm": "right"})
            plant.step(seconds)
        assert plant.truth().pos["scrap_block"][2] - z >= 0.10


def test_a_hand_that_closed_on_nothing_opens_again():
    with built(kitchen()) as (plant, _):
        fingers = []
        for close in (False, True, False):
            plant.command({"verb": "grip", "close": close, "arm": "right"})
            plant.step(1.5)
            fingers.append(plant.observe()["joints"]["right/left_finger"])
        opened, closed, reopened = fingers
        assert closed < opened - 0.02 and reopened == pytest.approx(opened, abs=0.002)


@pytest.mark.parametrize("arm, other", [("left", "right"), ("right", "left")])
def test_a_robot_has_moved_once_either_hand_has(arm, other):
    """Seen at the hands themselves, apart from the referee's own truth."""
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        ep = Episode(plant, kitchen(), 0)
        for _ in range(20):
            ep.tick()
        moving, still = (plant.data.site(f"robot/{side}/gripper").xpos for side in (arm, other))
        start, rest = moving.copy(), still.copy()
        x, y, z = start
        assert plant.command({"verb": "move_hand_to", "arm": arm, "x": x, "y": y, "z": z - 0.12})["ok"]
        crossed = None
        for _ in range(30):
            ep.tick()
            assert np.linalg.norm(still - rest) < 0.01
            if crossed is None and np.linalg.norm(moving - start) > 0.05:
                crossed = ep.t
        assert crossed is not None and ep.result("one-arm")["first_motion_t"] == pytest.approx(crossed)
