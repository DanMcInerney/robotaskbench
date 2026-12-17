"""Imported protocols at episode startup, with ROS and LeRobot transports replaced by packet recorders."""

import json
import math
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import pytest
import zmq

from rtb.bridges.http_wire import HttpRestRobotWire
from rtb.bridges.imported_ros2_wire import ImportedRos2Wire, imported_about, imported_datasheet
from rtb.bridges.lerobot_zmq_wire import LeRobotZmqWire
from rtb.bridges.mavlink_wire import MavlinkUdpWire
from rtb.core.bridge import serve_episode
from rtb.core.case import load_case
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.robots.imported import SensorSample


def _record_ros(wire):
    # Supply even disabled publishers so the test can detect unwanted packets.
    pubs = {key: Mock() for key in ("odom", "tf", "imu", "joints", "scan", "gps", "bumper", "ft")}
    wire._msgs = {key: Mock for key in ("Odometry", "TransformStamped", "TFMessage", "Imu", "JointState",
                                        "LaserScan", "NavSatFix", "UInt8MultiArray", "WrenchStamped")}
    wire._pubs.update(pubs)
    wire._node = Mock()
    wire._start_ros = Mock()
    return pubs


def _serve(wire, name, limit_s):
    first = load_case(f"suites/standard/cases/{name}.yaml").legs()[0]
    case = first.model_copy(update={"part": None, "limit_s": limit_s, "hold_s": 0.0})
    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        serve_episode(plant, case, 0, endpoint="inproc://imported-wire", wire=wire,
                      first_request_timeout_s=1.0, linger_s=0)


def test_firmware_wire_still_attaches_once_before_plant_reset():
    calls = []
    wire = SimpleNamespace(logs_commands=False, attach=lambda plant, robot: calls.append((robot, tuple(plant.adapters))))
    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    with closing(MujocoPlant(render=False, headless_physics=True)) as plant:
        serve_episode(plant, case, 0, endpoint="inproc://before-reset", wire=wire, first_request_timeout_s=0)
        assert calls == [("robot", ())]
        assert "robot" in plant.adapters


def test_served_rover_uses_case_sensor_options():
    with closing(ImportedRos2Wire("localhost", "delivery_rover")) as wire:
        pubs = _record_ros(wire)
        wire._pending.put({"verb": "stop"})
        _serve(wire, "task-14-lot-ackermann-parking", 0.1)
        assert pubs["imu"].publish.called and pubs["bumper"].publish.called
        assert not wire._has_lidar and not wire._has_gps
        pubs["scan"].publish.assert_not_called()
        pubs["gps"].publish.assert_not_called()


def test_served_arm_without_imu_still_sends_joints_and_wrench():
    with closing(ImportedRos2Wire("localhost", "franka_panda")) as wire:
        pubs = _record_ros(wire)
        wire._pending.put({"verb": "stop"})
        _serve(wire, "task-05-workshop-ft-kitting", 0.1)
        assert pubs["joints"].publish.called and pubs["ft"].publish.called
        pubs["imu"].publish.assert_not_called()
        assert "/imu" not in imported_about("franka_panda", {})


def test_disabled_sensors_cannot_publish_cached_observations():
    options = {"camera": False, "odom": False, "sensors": {"imu": False, "lidar": False}}
    plant = SimpleNamespace(body=lambda _: SimpleNamespace(options=options))
    obs = {"imu": {"orientation_xyzw": [0, 0, 0, 1]}, "camera": {"data": "cached"}, "joints": {"j": 0}}
    ep = SimpleNamespace(sides={"robot": SimpleNamespace(obs=obs)}, t=0.0)
    with closing(ImportedRos2Wire("localhost", "delivery_rover")) as wire:
        pubs = _record_ros(wire)
        wire._pubs["cam_comp"] = Mock()
        wire.attach(plant)
        wire.send(ep, plant)
        assert pubs["joints"].publish.called
        for key in ("odom", "tf", "imu", "scan", "cam_comp"):
            wire._pubs[key].publish.assert_not_called()
        brief = imported_about("delivery_rover", options)
        assert all(topic not in brief for topic in ("/odom", "/scan", "/imu", "/camera/"))
    with closing(_lerobot()) as wire:
        wire.attach(plant)
        wire.send(ep, plant)
        assert json.loads(wire._push.send_string.call_args.args[0]) == {"t": 0, "j.pos": 0}


def _lerobot():
    with patch.object(zmq, "Context") as ctx:
        ctx.return_value.socket.side_effect = [Mock(), Mock()]
        return LeRobotZmqWire("localhost", robot_ref="aloha")


def test_served_aloha_first_packet_controls_each_gripper_in_percent():
    with closing(_lerobot()) as wire:
        packets = [b'{"left_gripper.pos":100, "right/gripper.pos":0}']
        wire._pull.poll.side_effect = lambda **_: bool(packets)
        wire._pull.recv.side_effect = lambda **_: packets.pop()
        _serve(wire, "task-06-kitchen-bimanual-cleanup", 0.45)
        sent = json.loads(wire._push.send_string.call_args.args[0])
        assert 70 < sent["left_gripper.pos"] <= 100
        assert 0 <= sent["right_gripper.pos"] < 15
        assert 70 < sent["left/left_finger.pos"] <= 100
        assert "pose" not in sent and "hands" not in sent


def test_odom_and_tf_share_spawn_frame_while_imu_keeps_measured_attitude():
    # Spawn facing world +Y with a slight roll, then turn 90 degrees left.
    roll = 0.12
    sr, cr = math.sin(roll / 2), math.cos(roll / 2)
    adapter = SimpleNamespace(options={"sensors": {"lidar": False}})
    plant = SimpleNamespace(body=lambda _: adapter)
    side = SimpleNamespace()
    ep = SimpleNamespace(sides={"a": None, "b": side}, t=0.0)
    with closing(ImportedRos2Wire("localhost", "delivery_rover")) as wire:
        pubs = _record_ros(wire)
        wire.attach(plant, "b")
        for t, yaw, speed, rate in [(0, math.pi / 2, 0, 0), (1, math.pi / 2, 1, 0), (2, math.pi, 1, math.pi / 2)]:
            sy, cy = math.sin(yaw / 2), math.cos(yaw / 2)
            q = (cy * sr, sy * sr, sy * cr, cy * cr)
            side.obs = {"t": t, "pose": [9, -2, 0, yaw],
                        "velocity": [speed * math.cos(yaw), speed * math.sin(yaw), 0],
                        "imu": {"orientation_xyzw": q, "angular_velocity": [0, 0, rate],
                                "linear_acceleration": [0, 0, 9.81]}}
            adapter.packet_samples = {"imu": SensorSample(t, side.obs["imu"])}
            wire.send(ep, plant)
            pose = pubs["odom"].publish.call_args.args[0].pose.pose
            tf = pubs["tf"].publish.call_args.args[0].transforms[0].transform
            measured = pubs["imu"].publish.call_args.args[0].orientation
            assert (measured.x, measured.y, measured.z, measured.w) == pytest.approx(q)
            for r in (pose.orientation, tf.rotation):
                assert 2 * math.atan2(r.z, r.w) == pytest.approx(yaw - math.pi / 2)
                assert 2 * math.atan2(r.x, r.w) == pytest.approx(roll)
            for p in (pose.position, tf.translation):
                assert p.x == pytest.approx(float(t >= 1), abs=0.08)
                assert p.y == pytest.approx(float(t >= 2), abs=0.08)


@pytest.mark.parametrize("protocol", ["http", "mavlink", "ros2", "lerobot"])
def test_wire_uses_its_own_side_without_single_solver_lookup(protocol, monkeypatch):
    monkeypatch.setattr(HttpRestRobotWire, "_start_http", lambda self: None)
    wire = {"http": lambda: HttpRestRobotWire("localhost"), "mavlink": lambda: MavlinkUdpWire("127.0.0.1", port=0),
            "ros2": lambda: ImportedRos2Wire("localhost", "franka_panda"), "lerobot": _lerobot}[protocol]()
    plant = SimpleNamespace(body=lambda _: SimpleNamespace(options={}))
    side = SimpleNamespace(obs={"joints": {"test": 1.0}}, command=Mock())
    ep = SimpleNamespace(sides={"a": None, "b": side}, t=0.0)
    with closing(wire):
        if protocol == "ros2":
            _record_ros(wire)
        wire.attach(plant, "b")
        if protocol == "lerobot":
            wire._pull.poll.side_effect = [True, False]
            wire._pull.recv.return_value = b'{"test.pos":90}'
        else:
            wire._pending.put({"verb": "stop"})
        wire.receive(ep, plant)
        side.command.assert_called_once()
        wire.send(ep, plant)


def test_primary_camera_rate_dimensions_and_depth_match_the_datasheet(monkeypatch):
    from rtb.bridges.imported_ros2_wire import imported_datasheet
    from rtb.core.categories import imported_traits
    from rtb.mujoco.robots import imported
    from rtb.robots.traits import SensorTrait

    traits = imported_traits("delivery_rover").model_copy(update={"sensors": [
        SensorTrait(name="wrist", kind="camera", hz=7, extra={"w": 80, "h": 60}),
        SensorTrait(name="front", kind="rgbd", hz=7, extra={"w": 160, "h": 120}),
    ]})
    monkeypatch.setattr(imported, "traits_for", lambda _: traits)
    adapter = imported.ImportedRobot(".")
    cfg = adapter.camera_config(None)
    assert (cfg["width"], cfg["height"], cfg["hz"], cfg["depth"]) == (160, 120, 7, True)
    assert adapter.camera_views()[0]["name"] == "wrist"
    assert "160x120 JPEG at ~7 Hz" in imported_datasheet(traits, {})
    options = {"camera": {"hz": 4, "width": 128}, "sensors": {"depth": False}}
    cfg = imported.ImportedRobot(".", options).camera_config(options["camera"])
    assert (cfg["width"], cfg["height"], cfg["hz"], cfg["depth"]) == (128, 120, 4, False)
    sheet = imported_datasheet(traits, options)
    assert "128x120 JPEG at ~4 Hz" in sheet and "80x60 JPEG at ~4 Hz" in sheet and "16UC1" not in sheet


def test_ros_describes_the_lens_that_drew_the_picture():
    from rtb.mujoco.camera import resolve_lens
    from rtb.mujoco.lens import first_picture

    projection = first_picture(64, 48, 72, resolve_lens("fisheye", 64, 48))
    eye = SimpleNamespace(camera=SimpleNamespace(first=projection))
    plant = SimpleNamespace(eyes={"robot": eye})
    cam = dict(t=.1, width=64, height=48, data="AA==")
    ep = SimpleNamespace(sides={"robot": SimpleNamespace(obs={"t": .2, "camera": cam})}, t=.2)
    with closing(ImportedRos2Wire("localhost")) as wire:
        wire._node = Mock()
        wire._cam_enabled = True
        wire._msgs = {kind: Mock for kind in ("CameraInfo", "CompressedImage")}
        wire._pubs = {name: Mock() for name in ("cam_comp", "cam_raw", "cam_info")}
        wire._pubs["cam_raw"].get_subscription_count.return_value = 0
        wire.send(ep, plant)
        info = wire._pubs["cam_info"].publish.call_args.args[0]
        assert info.distortion_model == "double_sphere"
        assert info.d == [projection.lens.xi, projection.lens.alpha]
        assert info.k[:3] == [projection.lens.fx, 0, projection.lens.cx]


def test_scan_keeps_the_device_clock_and_resolution_between_ros_polls():
    case = load_case("suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    case.robot.options["sensors"]["lidar"] = {"hz": 5, "num_rays": 80}
    with (closing(MujocoPlant(render=False, headless_physics=True)) as plant,
          closing(ImportedRos2Wire("localhost", "delivery_rover")) as wire):
        plant.reset(case, 4)
        sheet = imported_datasheet(plant.body().traits, case.robot.options)
        assert "80 rays" in sheet and "~5 Hz" in sheet
        assert "~5 Hz, 360-degree" in imported_about("delivery_rover", case.robot.options)
        pub = _record_ros(wire)["scan"]
        wire.attach(plant)
        for i in range(2):
            plant.step(.11)
            wire.send(SimpleNamespace(sides={"robot": SimpleNamespace(obs=plant.observe())}, t=plant.data.time), plant)
            scan = pub.publish.call_args.args[0]
            assert scan.header.stamp.nanosec == i * 200_000_000
            assert scan.scan_time == .2 and len(scan.ranges) == 80
            assert scan.ranges == plant.body("robot").scan_lidar()[0]
        assert pub.publish.call_count == 2


def test_state_sensors_keep_one_acquisition_stamp_across_polls_and_drops():
    options = {"sensors": {"rangefinder": {"beams": [{"name": "nose"}]}, "lidar": False,
                           "imu": {"hz": 1}, "gps": True, "force_torque": True}}
    adapter = SimpleNamespace(options=options)
    plant = SimpleNamespace(body=lambda _: adapter)
    packet = {"imu": {"orientation_xyzw": [0, 0, 0, 1], "angular_velocity": [0, 0, 0],
                      "linear_acceleration": [0, 0, 9.81]}, "gps": {"lat": 0, "lon": 0, "alt": 0},
              "proximity": [{"name": "nose", "range_m": 1}], "bumper": {"any": False},
              "force_torque": {"force": [0, 0, 0]}}
    ep = SimpleNamespace(sides={"robot": SimpleNamespace(obs=packet)})
    with closing(ImportedRos2Wire("localhost", "delivery_rover")) as wire:
        _record_ros(wire)
        wire._msgs["Range"] = Mock
        wire.attach(plant)
        assert wire._prox_beams == ["nose"]
        wire._pubs["prox_nose"] = Mock()
        for ep.t, received, acquired, dropped in ((.15, .1, 0., False), (.3, .3, 0., False),
                                                    (1., .3, 0., True), (1.2, 1.15, 1., False)):
            packet.update(t=received, obs_dropped=dropped)
            adapter.packet_samples = {k: SensorSample(acquired, v) for k, v in packet.items()}
            adapter.samples = {k: SensorSample(ep.t, v) for k, v in packet.items()}
            wire.send(ep, plant)
        for name in ("imu", "gps", "prox_nose", "ft", "bumper"):
            calls = wire._pubs[name].publish.call_args_list
            assert len(calls) == 2, name
            if name != "bumper":  # UInt8MultiArray has no header
                stamps = [call.args[0].header.stamp for call in calls]
                assert [(t.sec, t.nanosec) for t in stamps] == [(0, 0), (1, 0)], name


@pytest.mark.parametrize("chassis,spin", [(0., 6.), (.36, 0.)], ids=["wheelspin", "skid"])
def test_odometry_tracks_encoder_displacement_even_when_the_rigid_body_disagrees(chassis, spin):
    case = load_case("suites/standard/cases/task-09-house-two-item-tidy.yaml")
    with closing(MujocoPlant(direct_dev=True, headless_physics=True)) as plant, \
            closing(ImportedRos2Wire("localhost", "stretch3")) as wire:
        plant.build(case, 0)
        robot = plant.body()
        wheels = [name for name in robot._joint_dadr if "wheel" in name]
        assert len(wheels) == 2
        pubs = _record_ros(wire)
        wire.attach(plant, "robot")
        for t in (0., .05, .2):  # one update missed
            plant.data.qvel[robot.view.dadr] = chassis
            for wheel in wheels:
                plant.data.qvel[robot._joint_dadr[wheel]] = spin
                plant.data.qpos[robot._joint_qadr[wheel]] = spin * t
            mujoco.mj_forward(plant.model, plant.data)
            side = SimpleNamespace(obs={"t": t, **robot.observe()})
            wire.send(SimpleNamespace(t=t, sides={"robot": side}), plant)
        odom = pubs["odom"].publish.call_args.args[0]
        joints = pubs["joints"].publish.call_args.args[0]
        assert [joints.velocity[joints.name.index(w)] for w in wheels] == [spin, spin]
        assert odom.twist.twist.linear.x == pytest.approx(.0508 * spin)
        assert odom.pose.pose.position.x == pytest.approx(.0508 * spin * .2)


@pytest.mark.parametrize("enabled", [True, False])
def test_aloha_publishes_only_enabled_aligned_depth(enabled):
    from rtb.bridges.lerobot_zmq_wire import lerobot_zmq_about

    options = {"camera": {"depth": enabled}}
    plant = SimpleNamespace(body=lambda _: SimpleNamespace(options=options))
    frame = dict(data="rgb", t=.15, depth=dict(format="png16_mm", data="depth"),
                 views={"wrist_left": {"data": "left"}, "wrist_right": {"data": "right"}})
    ep = SimpleNamespace(sides={"robot": SimpleNamespace(obs={"camera": frame})}, t=.2)
    with closing(_lerobot()) as wire:
        wire.attach(plant)
        wire.send(ep, plant)
        default = json.loads(wire._push.send_string.call_args.args[0])
        assert "front_depth" not in default and default["front"] == "rgb"
        packets = [b'{"stream_depth":true}']
        wire._pull.poll.side_effect = lambda **_: bool(packets)
        wire._pull.recv.side_effect = lambda **_: packets.pop()
        wire.receive(ep, plant)
        ep.t = .25
        wire.send(ep, plant)
        sent = json.loads(wire._push.send_string.call_args.args[0])
        ep.t = .3
        wire.send(ep, plant)
        following = json.loads(wire._push.send_string.call_args.args[0])
        assert following == ({"t": .3} if enabled else {**default, "t": .3})
        packets.append(b'{"stream_depth":false}')
        wire.receive(ep, plant)
        ep.t = .35
        wire.send(ep, plant)
        assert json.loads(wire._push.send_string.call_args.args[0]) == {**default, "t": .35}
    want = {"t": .25, "front": "rgb", "wrist_left": "left", "wrist_right": "right"}
    if enabled:
        want.update(front_depth="depth", camera_t=.15)
    assert sent == want
    assert ("front_depth" in lerobot_zmq_about("aloha", options)) == enabled
