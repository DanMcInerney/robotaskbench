"""Check configured and calibrated camera rates and optics through the solver and renderer interfaces."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.pairs import case_for
from rtb.core.world import REPO

H1_GO = REPO / "cases" / "h1-go.yaml"


def _case(tmp_path: Path, robot: str, look: str | None, engine: str | None = None):
    """h1-go for `robot`, from a case file that says `look: <look>` (none: says nothing of it)."""
    text = H1_GO.read_text(encoding="utf-8")
    if engine is not None:
        text = text.replace("engine: mujoco", f"engine: {engine}")
    path = tmp_path / f"{robot}-{look}.yaml"
    path.write_text(text + ("" if look is None else f"\nlook: {look}\n"), encoding="utf-8")
    return case_for(path, robot)


def test_look_calibrated_gives_each_camera_its_products_rate_and_the_pupper_its_fisheye_said_where_the_agent_reads_it(
        tmp_path: Path) -> None:
    """Under calibrated a run's camera is drawn at its product's own rate whatever the case's `hz` (LeKiwi's 30, where h1-go asks
    5), and the Pupper's through its maker's calibration of its fisheye, which its datasheet line, its link's text, its
    trial's kind's name for its cameras and the truth's field for `in_view` (its whole circle, past 90 degrees off its axis)
    all say. Both settings are recorded. A fake run draws no camera, and refuses
    calibrated by name."""
    from rtb.core.checks.trackers import in_field
    from rtb.hosts.realtime.asks import CameraAsk
    from rtb.robots.pupper.realtime import CAMERA_LENS
    from rtb.box.task import first_task
    from rtb.mujoco.plant import MujocoPlant
    from rtb.mujoco.sight import sight_views

    def camera(case) -> tuple[dict, dict]:
        plant = MujocoPlant(render=False)
        try:
            plant.build(case, 0)
            eye = plant.eyes["robot"]
            return dict(eye.cfg), sight_views(eye.adapter, eye.cfg)["front"]
        finally:
            plant.close()

    basic, calibrated = _case(tmp_path, "pupper", None), _case(tmp_path, "pupper", "calibrated")
    assert basic.model_dump(mode="json")["look"] == "basic" and calibrated.model_dump(mode="json")["look"] == "calibrated"
    assert basic == _case(tmp_path, "pupper", "basic")  # saying basic is saying nothing
    (first, pinhole), (second, fisheye) = camera(basic), camera(calibrated)
    # h1-go is authored for a 640 x 480 TurtleBot. Pupper's ROS node reads fixed-size BGR images.
    assert [(c["width"], c["height"]) for c in (first, second)] == [(1400, 1050), (1400, 1050)]
    assert "lens" not in first and second["lens"] == asdict(CAMERA_LENS) and first["hz"] == second["hz"] == 5.0
    lekiwi = [camera(_case(tmp_path, "lekiwi", look))[0] for look in ("basic", "calibrated")]
    assert [c["hz"] for c in lekiwi] == [5, 30.0] and not any("lens" in c for c in lekiwi)
    lens_at, axes = np.array(fisheye["pose"][:3]), np.array(fisheye["pose"][3:12]).reshape(3, 3)
    for off, seen in ((100.0, True), (115.0, False)):  # degrees off the lens's axis, to its right, a metre away
        a = math.radians(off)
        point = lens_at + math.cos(a) * -axes[:, 2] + math.sin(a) * axes[:, 0]
        assert (in_field(fisheye, [point])[0] < 2.0) is seen and in_field(pinhole, [point]) == [math.inf]

    told = {look: first_task(case) for look, case in (("basic", basic), ("calibrated", calibrated))}
    assert "double_sphere" in told["calibrated"] and "drawn here through" not in told["basic"]
    assert "here drawn through that fisheye by its maker's calibration" in told["calibrated"]
    assert "a lens without distortion that sees 133 degrees high" in told["basic"]
    assert "double_sphere" not in told["basic"] and "a lens without distortion" not in told["calibrated"]
    assert CameraAsk.of(calibrated).kit == "pupper look calibrated" and CameraAsk.of(basic).kit == "pupper"
    assert CameraAsk.of(_case(tmp_path, "lekiwi", "calibrated")).hz == 30.0

    with pytest.raises(ValueError, match="look calibrated is the robots' cameras' model, and the fake engine draws no camera"):
        load_case(Path(_dump(tmp_path, _case(tmp_path, "pupper", None, engine="fake"), look="calibrated")))


def _dump(tmp_path: Path, case, look: str) -> Path:
    """`case` as a file again, with `look` said in it."""
    data = case.model_dump(mode="json")
    data["look"] = look
    path = tmp_path / "again.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_camera_at_its_products_rate_is_a_kind_of_its_own_and_one_too_slow_to_share_its_device_runs_alone(
        tmp_path: Path, keeper_here) -> None:
    """Under calibrated LeKiwi's two cameras are drawn 30 times a second where h1-go asks 5, so its trial is another kind,
    which the machine's keeper measures apart. Drawn on the CPU at 60 ms a set, the basic kind draws for 0.3 s of each
    second and two run together; the calibrated kind for 1.8 s, so one runs alone, its camera the gate's to judge
    (`camera_late`), and a second waits, told why. Until 1 December 2026 a stack whose cameras `rtb calibrate` had
    measured too slow for their rate was refused before its boot."""
    from rtb.box.share import Share
    from rtb.hosts.realtime.asks import ask_for
    from rtb.keeper import client
    from rtb.keeper.room import Use

    asks = {look: ask_for(_case(tmp_path, "lekiwi", look), "lekiwi", sealed=True,
                          share=Share(), device="cpu") for look in ("basic", "calibrated")}
    assert "at 5 Hz, by the CPU's renderer" in asks["basic"].kind and "at 30 Hz, by the CPU's renderer" in asks["calibrated"].kind
    for look, hz in (("basic", 5), ("calibrated", 30)):
        keeper_here.kinds.add(asks[look].kind, Use(world_cpus=0.5, robot_cpus=0.1, memory_gb=2.0, draw_s=hz * 0.060))
    assert client.holds(asks["basic"])["count"] == 2
    held = client.holds(asks["calibrated"])
    assert held["count"] == 1 and held["never"] is None, held
    assert "the cameras would draw for 3.60 s of each second on cpu" in held["why"], held


@pytest.mark.parametrize("name", ["pupper", "microduck", "b601", "so101", "turtlebot3"])
def test_camera_configuration_delivers_the_first_frame_to_the_robot(name, tmp_path):
    from rtb.hosts.realtime.asks import CameraAsk
    from rtb.kits import kit_module

    kit = kit_module(name).Kit({})
    kit.volume = str(tmp_path)
    option = {"width": 320, "height": 240, "hz": 5}
    cfg = kit.camera_config(option)
    try:
        asked = CameraAsk.of(case_for(H1_GO, name), option)
        assert asked.views[0] == f"{kit.camera.name} {cfg['width']} x {cfg['height']}"
        assert asked.hz == cfg["hz"]
        if name in ("so101", "turtlebot3"):  # these kits can convert smaller frames
            assert (cfg["width"], cfg["height"]) == (320, 240)
        deliver = cfg.get("tap") or cfg["raw"]
        deliver(0.05, np.zeros((cfg["height"], cfg["width"], 3), dtype=np.uint8))
        assert kit.pictures.written == 1 and kit.pictures.failed == 0, kit.pictures.error
        assert kit.camera_config(False) is None
    finally:
        kit.pictures.close()


def test_the_robots_camera_info_names_the_lens_its_pictures_were_drawn_through(tmp_path: Path) -> None:
    """The robot's own camera node (rtb/kits/ros_camera_feed.py) publishes, in camera_info, the lens the world says it
    drew the pictures through, beside the ring (the Pupper's under calibrated: the double-sphere model, D its xi and alpha),
    and with none said, the pinhole its unit names (basic's), as before."""
    from rtb.kits import picture_ring, ros_camera_feed
    from rtb.robots.pupper.realtime import CAMERA_LENS

    said = []
    for name, lens in (("basic", None), ("calibrated", CAMERA_LENS.camera_info())):
        ring = str(tmp_path / name / "pictures")
        pictures = picture_ring.Pictures(picture_ring.Crossing(ring), picture_ring.raw_parts("camera", 4, 2),
                                         picture_ring.bgr8(4, 2), lens=lens)
        frames = ros_camera_feed.Frames(ring, 4, 2, said.append)
        before = len(said)
        assert frames.next(0) is None and len(said) == before  # no ring yet: nothing found, no lens said
        pictures(0.2, np.zeros((2, 4, 3), np.uint8))
        later = 1 << 62  # on CLOCK_MONOTONIC: after it was written
        assert frames.next(later) is not None and len(said) == before + 1 and frames.next(later) is None
    assert said[0] is None and pictures.error is None
    basic, calibrated = (ros_camera_feed.lens_fields(s, 1400, 1050, 132.9) for s in said)
    assert basic["distortion_model"] == "plumb_bob" and basic["k"][0] == pytest.approx(1050 / 2 / math.tan(math.radians(66.45)))
    assert calibrated["distortion_model"] == "double_sphere" and calibrated["d"] == [-0.00092, 0.62007]
    assert calibrated["k"] == [228.81, 0.0, 680.0, 0.0, 228.81, 479.0, 0.0, 0.0, 1.0]


def test_imported_rig_capacity_tracks_exposures_and_every_view(monkeypatch):
    from rtb.core import categories
    from rtb.hosts.realtime.asks import CameraAsk
    from rtb.robots.traits import SensorTrait

    case = load_case(REPO / "suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    stock = CameraAsk.of(case)
    traits = categories.imported_traits(case.kit)
    wrist = SensorTrait(name="wrist", kind="camera", hz=10, extra={"w": 80, "h": 60})
    two = traits.model_copy(update={"sensors": [wrist, *traits.sensors]})
    monkeypatch.setattr(categories, "imported_traits", lambda name: two)
    small = CameraAsk.of(case, {"width": 320, "height": 240, "hz": 4, "depth": True})
    assert small.views == ("front 320 x 240 + depth", "wrist 80 x 60")
    assert small.hz == 4 and stock.hz == 10 and stock.views == ("front 640 x 480",)


def test_imported_camera_override_agrees_with_admission(monkeypatch):
    from rtb.core import categories
    from rtb.hosts.realtime.asks import CameraAsk

    case = load_case(REPO / "suites/standard/cases/task-14-lot-ackermann-parking.yaml")
    traits = categories.imported_traits(case.kit)
    case.robot.options["sensors"]["camera"] = False
    assert CameraAsk.of(case) is None
    assert not categories.has_camera(case, sealed=True)
    bare = traits.model_copy(update={"sensors": []})
    monkeypatch.setattr(categories, "imported_traits", lambda name: bare)
    case.robot.options["sensors"].pop("camera")
    case.robot.options["camera"] = {}
    assert categories.has_camera(case, sealed=True)
    assert CameraAsk.of(case).views == ("front 640 x 480",)


def test_disabled_camera_is_absent_from_imported_wire_descriptions():
    from rtb.bridges.http_wire import http_wire_about
    from rtb.bridges.lerobot_zmq_wire import lerobot_zmq_about
    from rtb.bridges.mavlink_wire import mavlink_about

    for brief, name, advertised in ((http_wire_about, "delivery_rover", "/camera.jpg"),
                                    (lerobot_zmq_about, "aloha", "base64 JPEG"),
                                    (mavlink_about, "scout_drone", "/snapshot.jpg")):
        assert advertised in brief(name, {})
        assert advertised not in brief(name, {"sensors": {"camera": False}})
