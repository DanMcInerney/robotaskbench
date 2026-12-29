"""An imported robot's ROS 2 topics (rtb/bridges/imported_ros2_wire.py), with a recorder in its node's place, and once
over ROS 2 itself."""

import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import pytest

from tests.live import living
from rtb.bridges.imported_ros2_wire import heard, imported_about, published, trial_profile
from rtb.core.case import load_case
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.robots import imported
from rtb.mujoco.robots.imported import SensorSample
from rtb.render.lens import first_picture
from rtb.render.optics import resolve_lens
from rtb.robots import imported_traits
from rtb.robots.importer import import_robot
from rtb.robots.traits import SensorTrait
from rtb.trial import trial
from tests.ros_node import episode, recorded

TWO_ARMS = "tests/fixtures/robots/two_arms"
ROVER = "tests/fixtures/robots/custom_rover"  # a robot of nobody's, on RTB's own topics
PARKING = f"{ROVER}/parking.yaml"
STILL = {"position": [0.0, 0.0, 0.0], "yaw": 0.0, "velocity": [0.0, 0.0, 0.0], "yaw_rate": 0.0}


def _case(name, robot=None):
    first = load_case(name if name == PARKING else f"suites/standard/cases/{name}.yaml").legs()[0]
    if robot:
        first.robot.name = robot
    return first.model_copy(update={"part": None, "hold_s": 0.0})


@pytest.fixture
def rover():
    """The rover in its world with every sensor RTB has, and its wire. `sense()` reads and sends once."""
    case = _case(PARKING)
    case.robot.options = {"sensors": {"gps": True, "rangefinder": {"beams": [{"name": "nose"}]}, "force_torque": True}}
    with closing(MujocoPlant(render=False)) as plant, closing(recorded()) as wire:
        plant.reset(case, 4)
        wire.attach(plant)

        def sense(**more):
            wire.send(episode({**plant.observe(), "t": plant.data.time, **more}), plant)
            return wire.node.sent

        yield SimpleNamespace(plant=plant, body=plant.body(), wire=wire, sense=sense)


def test_a_robot_bound_to_its_trial_address_keeps_the_images_message_limit():
    """A trial's profile takes the place of the image's, so what the image's limits must be in it too."""
    def read(root):
        tag = lambda name: [e.text for e in root.iter(f"{{http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles}}{name}")]
        return dict(zip(tag("name"), tag("value"), strict=True)), tag("address")

    trial, address = read(ET.fromstring(trial_profile("172.16.0.2").encode()))
    image, _ = read(ET.parse(Path(__file__).parent.parent / "docker/ros2/fastdds-world.xml").getroot())
    assert trial == image and "fastdds.max_message_size" in trial
    assert address == ["172.16.0.2"]


def test_firmware_wire_still_attaches_once_before_plant_reset():
    calls = []
    wire = SimpleNamespace(logs_commands=False, attach_after_reset=False, waiting=lambda: False,
                           attach=lambda plant, robot: calls.append((robot, tuple(plant.adapters))))
    case = load_case(PARKING)
    with closing(MujocoPlant(render=False)) as plant:
        with living(plant, case, wires={"robot": wire}, first_word_s=0):
            pass
        assert calls == [("robot", ())]
        assert "robot" in plant.adapters


def test_a_solver_reads_exactly_the_topics_its_brief_lists(rover):
    node = rover.wire.node
    rover.plant.step(0.1)
    assert set(rover.sense()) == {path for path in node.senders if not path.startswith("/camera")}  # this plant draws nothing
    listed = re.findall(r"^- `(/[^`]*)`", imported_about(ROVER, rover.body.options), re.M)
    assert sorted(listed) == sorted([*node.senders, *node.heard])


def test_disabled_sensors_cannot_publish_cached_observations():
    options = {"camera": False, "odom": False, "sensors": {"imu": False, "lidar": False}}
    obs = {"t": 0.0, "imu": {"orientation_xyzw": [0, 0, 0, 1]}, "camera": {"data": "cached"}, "joints": {"j": 0},
           "joint_vel": {"j": 0}, "odometry": STILL}
    body = SimpleNamespace(options=options, traits=imported_traits(ROVER), samples={}, sensor_mounts=dict)
    plant = SimpleNamespace(body=lambda _: body)
    with closing(recorded()) as wire:
        wire.attach(plant)
        wire.send(episode(obs), plant)
        assert set(wire.node.sent) == {"/joint_states"}
        assert not any(topic in imported_about(ROVER, options) for topic in ("/odom", "/scan", "/imu", "/camera"))


def test_odom_and_tf_carry_the_robots_own_heading_while_imu_keeps_measured_attitude(rover):
    # The IMU faces world north with a slight roll. The robot reckons it has turned 0.5 rad since it started.
    roll, compass, turned = 0.12, math.pi / 2, 0.5
    sr, cr, sy, cy = math.sin(roll / 2), math.cos(roll / 2), math.sin(compass / 2), math.cos(compass / 2)
    q = (cy * sr, sy * sr, sy * cr, cy * cr)
    imu = {"orientation_xyzw": q, "angular_velocity": [0, 0, 0], "linear_acceleration": [0, 0, 9.81]}
    rover.body.samples = {"imu": SensorSample(0, imu)}
    sent = rover.sense(imu=imu, odometry={**STILL, "position": [1.5, -0.25, 0.0], "yaw": turned})
    pose, tf = sent["/odom"][-1]["pose"]["pose"], sent["/tf"][-1]["transforms"][0]["transform"]
    assert tuple(sent["/imu"][-1]["orientation"].values()) == pytest.approx(q)
    for r in (pose["orientation"], tf["rotation"]):
        assert 2 * math.atan2(r["z"], r["w"]) == pytest.approx(turned)
        assert 2 * math.atan2(r["x"], r["w"]) == pytest.approx(roll)
    assert pose["position"] == tf["translation"] == {"x": 1.5, "y": -0.25, "z": 0.0}


def test_the_static_frames_are_where_the_rays_and_the_imu_are(rover):
    rover.plant.step(0.5)  # settled, a little tilted: the frames are in the base's own axes all the same
    frames = {tf["child_frame_id"]: tf["transform"] for tf in rover.wire.node.sent["/tf_static"][0]["transforms"]}
    lidar = rover.body.sensors["lidar"][0]
    assert list(frames["base_scan"]["translation"].values()) == pytest.approx(lidar.at)
    assert list(frames["imu_link"]["translation"].values()) == pytest.approx([0, 0, 0], abs=1e-9)
    assert abs(frames["base_scan"]["rotation"]["w"]) == pytest.approx(1)


def test_messages_become_the_robots_commands(rover):
    def twist(x=0.0, turn=0.0):
        return SimpleNamespace(linear=SimpleNamespace(x=x, y=0.0, z=0.0), angular=SimpleNamespace(z=turn))

    node, told = rover.wire.node, []
    node.hear("/cmd_vel", twist(0.4, turn=0.2))
    node.hear("/cmd_vel_stamped", SimpleNamespace(twist=twist()))
    assert rover.wire.waiting()
    rover.wire.receive(SimpleNamespace(sides={"robot": SimpleNamespace(command=told.append)}), rover.plant)
    assert told == [{"verb": "move_by_speed", "vx": 0.4, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.2, "ttl_s": 0.6}, {"verb": "stop"}]
    rover.wire.cut()
    assert not rover.wire.waiting()
    arms = {topic.path: topic.commands for topic in heard(imported_traits(TWO_ARMS))}
    half = SimpleNamespace(data=0.5)
    assert [c["arm"] for c in arms["/gripper_cmd"](half)] == ["left", "right"]
    assert arms["/right/gripper_cmd"](half) == [{"verb": "grip", "arm": "right", "amount": 0.5}]


def test_a_sides_wire_reads_and_drives_its_own_robot():
    body = SimpleNamespace(options={}, traits=imported_traits(ROVER), samples={}, sensor_mounts=dict)
    plant = SimpleNamespace(body=lambda _: body)
    ep = episode({"joints": {"test": 1.0}, "joint_vel": {"test": 0.0}, "odometry": STILL}, "b", command=Mock())
    ep.sides["a"] = None
    with closing(recorded()) as wire:
        wire.attach(plant, "b")
        wire.node.commands.put({"verb": "stop"})
        wire.receive(ep, plant)
        ep.sides["b"].command.assert_called_once()
        wire.send(ep, plant)
        assert wire.node.sent["/joint_states"]


def test_primary_camera_rate_dimensions_and_depth_match_the_brief(monkeypatch):
    traits = imported_traits(ROVER).model_copy(update={"sensors": [
        SensorTrait(name="wrist", kind="camera", hz=7, extra={"w": 80, "h": 60}),
        SensorTrait(name="front", kind="rgbd", hz=7, extra={"w": 160, "h": 120}),
    ]})
    monkeypatch.setattr(imported, "traits_for", lambda _: traits)
    adapter = imported.ImportedRobot(".")
    cfg = adapter.camera_config(None)
    assert (cfg["width"], cfg["height"], cfg["hz"], cfg["depth"]) == (160, 120, 7, True)
    assert adapter.camera_views()[0]["name"] == "wrist"

    def about(options, path):
        return next((topic.about for topic in published(traits, options) if topic.path == path), None)

    assert about({}, "/camera/image_raw/compressed").startswith("~7 Hz, JPEG, 160x120")
    options = {"camera": {"hz": 4, "width": 128}, "sensors": {"depth": False}}
    cfg = imported.ImportedRobot(".", options).camera_config(options["camera"])
    assert (cfg["width"], cfg["height"], cfg["hz"], cfg["depth"]) == (128, 120, 4, False)
    assert about(options, "/camera/image_raw/compressed").startswith("~4 Hz, JPEG, 128x120")
    assert about(options, "/camera/wrist/image_raw/compressed").startswith("~4 Hz, JPEG, 80x60")
    assert about(options, "/camera/depth/image_raw") is None


def test_ros_describes_the_lens_that_drew_the_picture(rover):
    projection, seen = first_picture(64, 48, 72, resolve_lens("fisheye", 64, 48)), rover.plant.observe()
    rover.body.options = {"camera": {"width": 64, "height": 48, "lens": "fisheye"}, "sensors": {"depth": False}}
    rover.plant.eyes = {"robot": SimpleNamespace(camera=SimpleNamespace(first=projection), close=lambda: None)}
    rover.wire.attach(rover.plant)
    frame = dict(t=.1, width=64, height=48, data="AA==", mounts={})
    rover.wire.send(episode({**seen, "t": .2, "camera": frame}), rover.plant)
    info = rover.wire.node.sent["/camera/camera_info"][0]
    assert info["distortion_model"] == "double_sphere" and info["d"] == [projection.lens.xi, projection.lens.alpha]
    assert info["k"][:3] == [projection.lens.fx, 0, projection.lens.cx]


def test_scan_keeps_the_device_clock_and_resolution_between_ros_polls():
    case = _case(PARKING)
    case.robot.options["sensors"]["lidar"] = {"hz": 5, "num_rays": 80}
    with closing(MujocoPlant(render=False)) as plant, closing(recorded()) as wire:
        plant.reset(case, 4)
        assert "~5 Hz, a 360-degree 2D LiDAR of 80 rays" in imported_about(ROVER, case.robot.options)
        wire.attach(plant)
        for i in range(2):
            plant.step(.11)
            wire.send(episode({**plant.observe(), "t": plant.data.time}), plant)
            scan = wire.node.sent["/scan"][-1]
            assert scan["header"]["stamp"] == {"sec": 0, "nanosec": i * 200_000_000}
            assert scan["scan_time"] == .2 and len(scan["ranges"]) == 80
            assert scan["ranges"] == plant.body("robot").samples["lidar"].value[0]
        assert len(wire.node.sent["/scan"]) == 2


def test_state_sensors_keep_one_acquisition_stamp_across_polls(rover):
    rover.plant.step(0.1)
    values = {name: sample.value for name, sample in rover.body.samples.items()}
    for received, acquired in ((.1, 0.), (.3, 0.), (1.15, 1.)):
        rover.body.samples = {name: SensorSample(acquired, value) for name, value in values.items()}
        sent = rover.sense(t=received)
    for path in ("/imu", "/gps/fix", "/proximity/nose", "/ft_sensor/wrench"):
        assert [message["header"]["stamp"] for message in sent[path]] == [{"sec": 0, "nanosec": 0}, {"sec": 1, "nanosec": 0}]
    assert len(sent["/bumper"]) == 2  # its message has no header


@pytest.mark.parametrize("chassis,spin", [(0., 6.), (.36, 0.)], ids=["wheelspin", "skid"])
def test_odometry_tracks_encoder_displacement_even_when_the_rigid_body_disagrees(chassis, spin, tmp_path):
    car = str(import_robot("template:microros_esp32_car", tmp_path / "car"))
    case = load_case("cases/h1-go.yaml")
    case.robot.name = car
    with closing(MujocoPlant(direct_dev=True)) as plant, \
            closing(recorded()) as wire:
        plant.build(case, 0)
        robot = plant.body()
        wheels = [name for name in robot.parts.speeds if "wheel" in name]
        assert len(wheels) == 4
        wire.attach(plant)
        for t in (0., .05, .2):  # some updates missed
            plant.data.time = t
            plant.data.qvel[robot.view.dadr] = chassis
            for wheel in wheels:
                plant.data.qvel[robot.parts.speeds[wheel]] = spin
                plant.data.qpos[robot.parts.places[wheel]] = spin * t
            mujoco.mj_forward(plant.model, plant.data)
            robot.sample_sensors(t)
            wire.send(episode({"t": t, **robot.observe()}), plant)
        odom, joints = wire.node.sent["/odom"][-1], wire.node.sent["/joint_states"][-1]
        assert [joints["velocity"][joints["name"].index(w)] for w in wheels] == [spin] * 4
        assert odom["twist"]["twist"]["linear"]["x"] == pytest.approx(.032 * spin)
        assert odom["pose"]["pose"]["position"]["x"] == pytest.approx(.032 * spin * .2, abs=1e-4)  # its heading is the IMU's, with noise


@pytest.mark.stack
def test_every_topic_of_a_robot_with_every_sensor_works_over_ros_2_itself():
    trial.build("world")
    src = Path(__file__).parent.parent
    run = subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{src}:/src:ro", "-w", "/src", "--entrypoint",
                          trial.WORLD_PYTHON, trial.IMAGES["world"], "tests/wire_over_ros.py"],
                         capture_output=True, text=True, timeout=90)
    said = json.loads(run.stdout.splitlines()[-1]) if run.stdout else run.stderr
    options = {"camera": {"depth": True}, "sensors": {"gps": True, "rangefinder": True, "force_torque": True}}
    assert said["published"] == sorted(topic.path for topic in published(imported_traits(ROVER), options))
    assert set(said["commands"]) == {"stop"} and len(said["commands"]) == 2  # /cmd_vel and /cmd_vel_stamped, all zeros
