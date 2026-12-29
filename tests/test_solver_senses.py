"""What a solver is told of its robot is what the robot could know: against the simulator."""

import math
from contextlib import closing
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.odometry import DeadReckoning
from rtb.kits.lsm6dsv16x import SiteImu
from rtb.kits.wire import measured
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.importer import import_robot
from rtb.robots.stretch3.plant import Imu as StretchImu

FLYER = "suites/standard/cases/task-30-trail-wilderness-sar.yaml"
ROVER = "tests/fixtures/robots/custom_rover/parking.yaml"
ARMS = "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml"


def _plant(path, seed, robot=None):
    case = load_case(path).legs()[0]
    case.robot.name = robot or case.robot.name
    case.robot.options["camera"] = False
    plant = MujocoPlant(render=False)
    plant.reset(case, seed)
    return plant


def _reckoned(plant):
    """Where the drone takes itself to be, and its speed: east, north, up."""
    here = plant.body().observe()["odometry"]
    return np.array(here["position"]), np.array(here["velocity"])


def _carry(plant, speed, seconds):
    """Carried east at `speed`, sensors running: the error of its own position and speed."""
    robot, d = plant.body(), plant.data
    free, start = robot.view.dadr, d.time
    adr = plant.model.jnt_qposadr[plant.model.body_jntadr[robot.view.root]]
    x0, there = d.qpos[adr], robot.view.pos().copy()
    wrong_position, wrong_speed = [], []
    for i in range(1, round(seconds * 50) + 1):
        d.time = start + i / 50
        d.qpos[adr] = x0 + speed * i / 50
        d.qvel[:] = 0.0
        d.qvel[free] = speed
        mujoco.mj_forward(plant.model, d)
        robot.sample_sensors(d.time)
        if i % 5 == 0:
            position, moving = _reckoned(plant)
            wrong_position.append(position - (robot.view.pos() - there))
            wrong_speed.append(moving - (speed, 0.0, 0.0))
    return np.array(wrong_position), np.array(wrong_speed)


def test_position_and_speed_a_drone_reports_drift_from_the_truth():
    """Over 40 m and four seeds."""
    distance, speed, ends = 40.0, 5.0, []
    for seed in range(4):
        with closing(_plant(FLYER, seed)) as plant:
            position, moving = _carry(plant, speed, distance / speed)
        ends.append(np.hypot(*position[-1, :2]))
        assert np.hypot(*position[-20:, :2].mean(axis=0)) > 0.001 * distance  # it lasts: no jitter to average away
        assert 0.005 * speed < moving[:, 0].std() < 0.1 * speed
        assert 0.02 < np.sqrt((position[:, 2] ** 2).mean()) < 1.5
        assert moving[:, 2].std() > 0.01
    assert 0.005 * distance < max(ends) < 0.4 * distance


def test_a_compass_that_passes_due_west_does_not_turn_the_motion_round():
    here = DeadReckoning()
    here.add(0.0, 0.0, math.pi - 0.01)
    here.add(1.0, 0.0, (-math.pi + 0.01) - here.yaw)  # 0.02 rad on, read from the other side of half a turn
    assert (here.x, here.y) == pytest.approx((-1.0, 0.0), abs=1e-9)
    assert here.yaw == pytest.approx(-math.pi + 0.01)


def test_a_setpoint_is_flown_by_the_drones_own_estimate():
    """Or its error would give the drone's true position away: it would stop at the point itself."""
    with closing(_plant(FLYER, 1)) as plant:
        start = plant.body().view.pos().copy()
        plant.body().sensors["odometry"][0].here.x += 2.0  # it takes itself to be 2 m further east than it is
        goal = np.array([6.0, 4.0, 3.0])
        for _ in range(18 * 20):
            plant.command({"verb": "move_to_point", "frame": "odometry", **dict(zip("xyz", goal))})
            plant.step(0.05)
        reckoned, _ = _reckoned(plant)
        truly = plant.body().view.pos() - start
    assert reckoned == pytest.approx(goal, abs=0.3)
    assert truly == pytest.approx(goal - (2.0, 0.0, 0.0), abs=0.5)


@pytest.mark.parametrize("path,robot", [(FLYER, None), (ROVER, None), (ARMS, "tests/fixtures/robots/two_arms")])
def test_a_link_is_handed_nothing_only_the_simulator_knows(path, robot):
    with closing(_plant(path, 0, robot)) as plant:
        seen = measured(plant.observe())
        assert {"t", "joints", "odometry"} <= set(seen)
        assert not {"pose", "velocity", "angular_velocity", "hand", "hands", "arrived", "active"} & set(seen)
        assert "enu_m" not in seen.get("gps", {})


def _turned(yaw):
    return np.array([math.cos(yaw), -math.sin(yaw), 0, math.sin(yaw), math.cos(yaw), 0, 0, 0, 1.0])


def _faces(w, x, y, z):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _stretch(rng):
    imu = StretchImu(rng)
    return lambda yaw, t: _faces(*imu.report(round(t * 1e9), _turned(yaw), np.zeros(3), np.zeros(3))[-4:])


def _microduck(rng):
    data = SimpleNamespace(site_xmat=[None], time=0.0)
    imu = SiteImu(SimpleNamespace(site=lambda _: SimpleNamespace(id=0), sensor=lambda _: SimpleNamespace(adr=[0])), data,
                  "imu", "gyro", "accel", 100.0, rng)

    def read(yaw, t):
        data.site_xmat[0], data.time = _turned(yaw), t
        return _faces(*imu.game())
    return read


@pytest.mark.parametrize("robot", [_stretch, _microduck])
def test_a_robot_with_no_compass_loses_its_heading_little_by_little(robot):
    """Turned round ten times in each 5 minutes. A good IMU is a few degrees off by then, and worse later."""
    wrong = []
    for seed in range(12):
        read, now = robot(np.random.default_rng(seed)), []
        start = read(0.0, 0.0)
        for i in range(1, 2401):
            yaw = i * 20 * math.tau / 1200
            seen = read(yaw, i * 0.5)
            if i in (600, 2400):
                now.append(math.degrees(math.remainder(seen - start - yaw, math.tau)))
        wrong.append(now)
    early, late = np.sqrt(np.mean(np.square(wrong), axis=0))
    assert 0.5 < early < 12 and late > 2.5 * early


@pytest.mark.parametrize("held", [False, True])
def test_wheels_that_roll_sideways_count_on_while_something_holds_the_robot(held, tmp_path):
    wheels = "".join(f'<body name="wheel_{x}_{y}" pos="{x} {y} 0.04"><joint name="wheel_{x}_{y}" axis="0 1 0"/>'
                     '<geom type="cylinder" size="0.04 0.015" euler="90 0 0" mass="0.1"/></body>' for x in (-.1, .1) for y in (-.1, .1))
    (tmp_path / "bot.xml").write_text('<mujoco><worldbody><body name="base"><freejoint/><geom type="box" size="0.12 0.08 0.04" '
                                      f'pos="0 0 0.09" mass="3"/>{wheels}</body></worldbody></mujoco>')
    car = import_robot(tmp_path / "bot.xml", tmp_path / "car", locomotion="omni")
    with closing(_plant("cases/h1-go.yaml", 0, str(car))) as plant:
        body, d = plant.body(), plant.data
        plant.step(0.5)
        put, before, start = d.qpos.copy(), np.array(body.observe()["odometry"]["position"]), body.view.pos().copy()
        for _ in range(40):
            plant.command({"verb": "move_by_speed", "vx": 0.0, "vy": 0.2, "vz": 0.0, "yaw_rate": 0.0})
            plant.step(0.05)
            if held:
                d.qpos[:], d.qvel[:] = put, 0.0
        said = np.linalg.norm(np.array(body.observe()["odometry"]["position"]) - before)
        truly = np.linalg.norm(body.view.pos() - start)
    assert said == pytest.approx(0.4, abs=0.05)
    assert truly < 0.02 if held else truly == pytest.approx(said, abs=0.06)


def test_a_flyers_compass_is_near_north_and_never_exact():
    off = []
    for seed in range(6):
        with closing(_plant(FLYER, seed)) as plant:
            plant.step(0.5)
            x, y, z, w = plant.body().observe()["imu"]["orientation_xyzw"]
            off.append(math.remainder(_faces(w, x, y, z) - plant.body().view.yaw(), math.tau))
    assert math.radians(0.5) < np.sqrt(np.mean(np.square(off))) < math.radians(5)
