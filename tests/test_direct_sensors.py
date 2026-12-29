"""What a robot senses in this process, by the instruments it carries: each at its own rate, delay and place, whoever
reads it and however often."""

import base64
import io
import math
import os
from contextlib import closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from PIL import Image

from rtb.core.case import Case, load_case
from rtb.core.episode import Episode
from rtb.mujoco.plant import MujocoPlant
from rtb.record.capture import KEYFRAME_SPEC

ROVER = "tests/fixtures/robots/custom_rover/parking.yaml"


@contextmanager
def quick(case, ticks: int, *, render=False, control_dt=0.1):
    """The case's plant and its episode, `ticks` into it."""
    with closing(MujocoPlant(render=render, direct_dev=True)) as plant, \
            closing(Episode(plant, case, seed=0, clock="fast", control_dt=control_dt)) as episode:
        for _ in range(ticks):
            episode.tick()
        yield plant, episode


@contextmanager
def rover(case=None, seed=4):
    """The custom rover, started in this process, and its body."""
    with closing(MujocoPlant(render=False)) as plant:
        plant.reset(case or load_case(ROVER), seed)
        yield plant, plant.body("robot")


def rgb(frame: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["data"]))))


def metres(frame: dict) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["depth"]["data"])))) / 1000


def test_a_blind_courier_has_its_lidar_and_its_imu_and_no_camera():
    case = load_case(next(Path("suites/standard/cases").glob("*blind-lidar*")))
    with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
        plant.build(case, 0)
        checkpoint = np.empty(mujoco.mj_stateSize(plant.model, KEYFRAME_SPEC))
        mujoco.mj_getState(plant.model, plant.data, checkpoint, KEYFRAME_SPEC)
        plant.step(.25)
        obs = plant.observe()
        assert "camera" not in obs
        assert obs["imu"]["linear_acceleration"][2] == pytest.approx(9.81, abs=.5)
        scan = obs["scan"]
        assert .1 < scan["t"] <= obs["t"]
        assert len(scan["mm"]) == round(360 / scan["step_deg"]) == 360
        assert np.count_nonzero(scan["mm"]) > 20
        scan["mm"].clear()  # a solver's own copy
        assert len(plant.observe()["scan"]["mm"]) == 360
        plant.step(.2)
        assert plant.observe()["scan"]["t"] > scan["t"]
        plant.restore_state(checkpoint)
        assert plant.observe()["scan"]["t"] == 0
        plant.step(.25)
        assert plant.observe()["scan"]["t"] == scan["t"]


def test_a_solver_gets_the_picture_that_the_cases_camera_options_ask_for():
    with quick(load_case("suites/standard/cases/task-31-house-inspect-qa.yaml"), 3, render=True) as (plant, _):
        grey = rgb(plant.observe("robot")["camera"])
        assert grey.shape == (180, 240, 3) and grey.std() > 8
        assert np.abs(grey[..., 0].astype(float) - grey[..., 2]).mean() < 4  # but for the JPEG's rounding

    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    case.robot.options["camera"] = {"lens": "fisheye", "width": 480, "height": 360}
    with quick(case, 3, render=True) as (plant, _):
        fisheye = rgb(plant.observe("robot")["camera"])
        assert fisheye.shape == (360, 480, 3) and fisheye.std() > 20
        assert fisheye[:12, :12].mean() < 10 and fisheye[150:210, 210:270].mean() > 30  # black outside its circle

    with quick(load_case("suites/standard/cases/task-05-workshop-ft-kitting.yaml"), 3, render=True) as (plant, _):
        camera = plant.observe("robot")["camera"]
        front, wrist, depth = rgb(camera), rgb(camera["views"]["wrist"]), metres(camera)
        assert front.shape == wrist.shape == (360, 640, 3) and front.std() > 15 and wrist.std() > 10
        assert depth.shape == (360, 640) and np.median(depth) > 0.45, "something stands before the arm's front camera"


def test_a_rover_feels_what_is_near_and_steers_as_it_is_told():
    with quick(load_case(ROVER), 4, control_dt=0.05) as (plant, episode):
        obs, start = plant.observe("robot"), plant.truth().pos["robot"].copy()
        assert "gps" not in obs, "the case turns it off"
        assert {r["name"] for r in obs["proximity"]} == {"front", "front_left", "front_right", "left", "right", "rear"}
        assert obs["bumper"]["any"] is False, f"a bump on flat asphalt: {obs['bumper']}"
        plant.command({"verb": "drive_ackermann", "speed": 1.4, "steer": 0.35, "ttl_s": 2.0}, robot="robot")
        for _ in range(25):
            episode.tick()
        assert np.hypot(*(plant.truth().pos["robot"] - start)[:2]) > 0.5
        assert abs(plant.observe("robot")["pose"][3] - obs["pose"][3]) > 0.15


def test_gps_has_a_fix_under_the_sky_and_none_under_the_canopy():
    case = load_case("suites/standard/cases/task-30-trail-wilderness-sar.yaml")
    case.robot.options["sensors"] = {"gps": {"mode": "field", "denied_regions": ["canopy_zone"]}}
    with quick(case, 1) as (plant, _):
        seen = plant.observe("robot")["gps"]
        assert (seen["denied"], seen["status"]) == (False, 0) and np.isfinite([seen["lat"], seen["lon"]]).all()
        at = int(plant.adapters["robot"].view.qadr)
        plant.data.qpos[at:at + 3] = [24.8, 8.2, 0.35]  # inside it
        plant.step(0.2)  # its next fix
        seen = plant.observe("robot")["gps"]
        assert (seen["denied"], seen["status"], seen["enu_m"]) == (True, -1, None) and math.isnan(seen["lat"])


def test_a_quick_so101_grips_within_lerobots_limits_and_a_knifes_blade_slips_where_its_handle_holds():
    """LeRobot's own registers: P 16, and for the jaw half its torque, 1.625 A and a 25 % overload."""
    with quick(load_case("suites/standard/cases/task-01-desk-thin-knife-align.yaml"), 1, control_dt=0.05) as (plant, _):
        servos, model = plant.adapters["robot"].servos, plant.model
        assert servos[1].p_gain == servos[6].p_gain == 16
        assert servos[6].limits[:3] == pytest.approx((0.5, 1.625, 0.25), abs=1e-3)
        friction = {"col_blade": [], "col_handle": []}
        for pair in range(model.npair):
            names = " ".join(model.geom(int(g[pair])).name for g in (model.pair_geom1, model.pair_geom2))
            for part, found in friction.items():
                if part in names and ("fixed_jaw" in names or "moving_jaw" in names):
                    found.append(float(model.pair_friction[pair, 0]))
        assert 0 < max(friction["col_blade"]) <= 0.18 < min(friction["col_handle"])  # steel on PLA: about 0.17


def test_a_quick_g1s_fingers_press_as_a_hand_and_a_rovers_four_tyres_grip_the_road():
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(load_case("suites/standard/cases/task-11-office-adaptive-mission.yaml"), 0)
        assert 0 < plant.model.actuator("robot/left_hand_thumb_0_joint").gainprm[0] <= 25.0
    with rover() as (plant, _):
        model = plant.model
        tyres = [pair for pair in range(model.npair)
                 if any("tire_" in model.geom(int(g[pair])).name for g in (model.pair_geom1, model.pair_geom2))]
        assert len(tyres) == 4 and model.pair_friction[tyres, 0].min() >= 0.70


def test_two_rovers_keep_their_samples_across_polling_order_and_reset():
    """The same steps again, with one robot read three times a step and the other once, and with what is read
    altered."""
    roster = [
        dict(id=name, robot="tests/fixtures/robots/custom_rover", team="blue", spawn=start,
             success={"inside": {"entity": name, "region": "kitchen"}})
        for name, start in (("west", "living"), ("east", "study"))
    ]

    def trace(plant, robots, *, poll, split=False):
        case = Case.model_validate(dict(
            id="rover-sensing", engine="mujoco", world="house", say="Drive to the kitchen.", category=["go"],
            seeds={"dev": [0]}, limit_s=5, roster=robots,
            realism={"profile": "field"},
        ))
        plant.reset(case, 3)
        out = []
        for i in range(16):
            if split:
                plant.step(.02)
                plant.step(.03)
            else:
                plant.step(.05)
            if poll:
                for _ in range(3):
                    noisy = plant.observe("west")
                    noisy["pose"][0] = 1000
                    noisy["imu"]["angular_velocity"][0] = 1000
                plant.observe("east")
            if i % 3:
                continue
            row = []
            for robot in ("west", "east"):
                obs = plant.observe(robot)
                assert obs["pose"][0] < 100 and obs["imu"]["angular_velocity"][0] < 100
                row.append((obs["t"], obs["pose"].tolist(), obs["imu"], obs["gps"]))
            out.append(row)
        return out

    with closing(MujocoPlant(render=False)) as plant:
        expected = trace(plant, roster, poll=False)
        assert trace(plant, roster, poll=True) == expected
        assert trace(plant, roster[::-1], poll=True) == expected
        assert trace(plant, roster, poll=True, split=True) == expected


def test_each_sensor_samples_at_its_own_rate_whenever_it_is_read():
    case = load_case(ROVER)
    case.robot.options["sensors"].update(gps=True, lidar=True)
    with rover(case) as (plant, robot):
        first = robot.observe()
        assert len(first["scan"]["mm"]) == 360 and first["scan"]["first_deg"] == 0 and not first["scan"]["clockwise"]
        plant.step(.008)
        assert robot.observe()["imu"] == first["imu"]  # 100 Hz
        plant.step(.002)
        now = robot.observe()
        assert now["imu"] != first["imu"] and now["scan"] == first["scan"]  # 10 Hz
        plant.step(.1)
        now = robot.observe()
        assert now["scan"]["mm"] != first["scan"]["mm"] and now["scan"]["t"] > first["scan"]["t"]
        assert now["gps"] == first["gps"]  # 5 Hz
        plant.step(.09)
        assert robot.observe()["gps"] != first["gps"]


def test_a_turning_imu_gives_the_attitude_of_the_moment_it_sampled():
    """Spun clear of the floor at 5 rad/s, where 2 ms too late would put the mean off by 0.010 rad."""
    with rover() as (plant, robot):
        data, view = plant.data, robot.view
        data.qpos[view.qadr + 2] += 2
        data.qvel[view.dadr + 5] = 5
        errors = []
        for _ in range(40):
            plant.step(.01)
            x, y, z, w = robot.observe()["imu"]["orientation_xyzw"]
            errors.append(view.yaw() - np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))
        assert view.yaw() > 1.9
        assert abs(np.mean(errors)) < .002


def test_at_rest_the_specific_force_points_up_in_the_reported_attitude_then_vanishes_in_free_fall():
    """The rover's inertia axes are not its sensor's."""
    with rover() as (plant, robot):
        plant.step(.4)
        for _ in range(10):
            plant.step(.01)
            imu = robot.observe()["imu"]
            x, y, z, w = imu["orientation_xyzw"]
            up = np.array([2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)])
            np.testing.assert_allclose(imu["linear_acceleration"], 9.81 * up, atol=.25)
        plant.data.qpos[:] = plant.model.qpos_spring  # its suspension at rest, so that the chassis does not recoil
        plant.data.qvel[:] = 0
        plant.data.qpos[robot.view.qadr + 2] += 1.0
        for _ in range(8):
            plant.step(.01)
            np.testing.assert_allclose(robot.observe()["imu"]["linear_acceleration"], np.zeros(3), atol=.25)


def test_a_moving_rovers_scan_is_cast_from_where_it_is_when_it_samples():
    """Against rays of the physics' own from the same pose."""
    case = load_case(ROVER)
    case.robot.options["sensors"]["lidar"] = {"hz": 10, "num_rays": 64, "noise_std": 0.}
    with rover(case) as (plant, robot):
        model, lidar = plant.model, robot.sensors["lidar"][0]
        plant.data.qvel[:2] = (1.2, .3)
        plant.step(.1)
        ranges, low, high = robot.samples["lidar"].value
        d = mujoco.MjData(model)
        d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = plant.data.qpos, plant.data.mocap_pos, plant.data.mocap_quat
        mujoco.mj_forward(model, d)
        turn = d.xmat[lidar.body].reshape(3, 3)
        origin, group = d.xpos[lidar.body] + turn @ lidar.at, np.array([1, 1, 1, 1, 0, 0], np.uint8)
        geom, hits = np.zeros(1, np.int32), 0
        for i, measured in enumerate(ranges):
            theta = i * 2 * np.pi / len(ranges)
            ray = turn @ [np.cos(theta), np.sin(theta), 0.]
            expected = mujoco.mj_ray(model, d, origin, ray, group, 1, lidar.body, geom)
            if low < expected < high and robot.rays.solid[geom[0]]:
                hits += 1
                assert abs(measured - expected) < 1e-6, (i, measured, expected)
        assert hits > 5


@pytest.mark.skipif(not hasattr(os, "posix_fallocate"), reason="the ring needs Linux, as its robots do")
@pytest.mark.parametrize("record", [False, True])
def test_delayed_eye_and_native_ring_see_the_same_moving_scene(tmp_path, monkeypatch, record):
    """A camera with a 70 ms delay glides at 1.5 m/s past a target, and nobody reads it for two exposures: what a solver
    then gets, and what the robot's own computer gets through the ring, are the picture and the depth of one moment."""
    from rtb.kits import picture_ring as ring, ros_camera_feed as ros
    from rtb.mujoco.body import SensorGeometry
    from rtb.mujoco.eye import Eye
    from rtb.render.wire import SOCKET

    monkeypatch.delenv(SOCKET, raising=False)
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><option timestep=".020" gravity="0 0 0"/><worldbody>
      <light pos="-1 0 1" dir="1 0 -.5" castshadow="false"/>
      <geom type="box" pos="1 0 0" size=".05 .06 .08" rgba="1 0 0 1"/>
      <body pos="0 -.15 0"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    data.qvel[1] = 1.5
    mujoco.mj_forward(model, data)

    class Mount:
        camera_name, camera_latency_s = "camera", .070
        camera_housing = ()
        view = SimpleNamespace(bodies=[1], prefix="")
        camera_views = list
        observe = dict

        def view_poses(self, *, data=None):
            return []

        def optical_mounts(self, data, poses):
            return None

        def camera_frame(self, *, data=None):
            d = self.data if data is None else data
            return d.xpos[1], d.xmat[1].reshape(3, 3)

    mount = Mount()
    mount.sensor_geometry = SensorGeometry()
    mount.data = data
    plant = SimpleNamespace(model=model, data=data, adapters={"robot": mount}, body=lambda _: mount,
                            _realism=None)
    mujoco.mj_saveModel(model, str(tmp_path / "world.mjb"), None)
    monkeypatch.setattr("rtb.mujoco.eye.world_picture", lambda world, seed: tmp_path / "world.mjb")
    path = str(tmp_path / "cam" / "ring")
    crossing = ring.Crossing(path, lambda t: round(t * 1e9), .070, 10)
    pictures = ring.Pictures(crossing, ring.raw_parts("camera", 96, 96), ring.bgr8(96, 96))
    native = ros.Frames(path, 96, 96)
    cfg = dict(hz=10, width=96, height=96, fovy=60, pos=[0, 0, 0], pitch_deg=0, depth=True, tap=pictures)
    eye = Eye(plant, "robot", cfg)
    plant.eyes = {"robot": eye}
    try:
        eye.start(None, 0, tmp_path / "log" if record else None)
        assert eye.ready(.06999) is None and native.next(69_990_000) is None
        assert eye.ready(.07)["t"] == native.next(70_000_000).t == 0
        for k in range(1, 4):
            mujoco.mj_step(model, data, nstep=5)
            before = data.xpos.copy()
            eye.tick()
            np.testing.assert_array_equal(data.xpos, before)
            assert eye.camera.asked.picture(5)["t"] == k / 10
        mujoco.mj_step(model, data)
        frame = MujocoPlant.observe(plant)["camera"]
        read = native.next(320_000_000)
        assert frame["t"] == read.t == .2 and read.shown == 200_000_000
        assert native.next(320_000_000) is None
        # From pinhole geometry at the *exposure*, not the read or the last forward dynamics evaluation.
        focal = 48 / math.tan(math.pi / 6)
        u = 47.5 + focal * (-.15 + 1.5 * frame["t"]) / .95
        for seen in (rgb(frame), np.frombuffer(native.picture, np.uint8).reshape(96, 96, 3)[:, :, ::-1]):
            red = seen[:, :, 0].astype(int) - seen[:, :, 1] > 60
            assert np.nonzero(red)[1].mean() == pytest.approx(u, abs=1.)
            assert np.median(metres(frame)[red]) == pytest.approx(.95, abs=.01)
        frame["depth"]["data"] = "corrupted"
        assert mount.camera_feed(.32)["depth"]["data"] != "corrupted"
        assert mount.camera_feed(.37)["t"] == .3
    finally:
        eye.close()
        pictures.close()
        if native.ring.fd is not None:
            os.close(native.ring.fd)
