"""A camera behind its case's rate voids the run (`camera_late`, rtb/core/voids.py), by the camera's own count of each
second (rtb/mujoco/eye.py, rtb/render/camera.py)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.core.voids import voids_of
from rtb.hosts.realtime import JUDGED, gate
from rtb.hosts.realtime import kit as kits
from rtb.trial.classify import classify
from test_realtime_gate import READY_NS, ROBOT, report

STOPPED = {"error": "RuntimeError('the EGL context was lost')", "error_t": 6.2}


def camera(counts=None, hz=5.0, **more) -> dict:
    """The report's `camera`: nine seconds with every picture drawn, but for `counts[second] = (asked, drawn)`, or None
    for a second with no line."""
    counts = counts or {}
    seconds = [[t, *counts.get(t, (int(hz), int(hz))), 240.0 if t in counts else 12.0, 0] for t in range(9)
               if counts.get(t, 0) is not None]
    return {"hz": hz, "seconds": seconds, **more}


def ran(seen: dict, gated=True, **clock) -> dict:
    """A run's result with this camera, on the real-time host or on one with no gate."""
    plant = {"gate": gate.judge({**report(), "camera": seen}, ROBOT, READY_NS)} if gated else {}
    return {"client_connected": True, "clock": {"mode": "realtime", "lag_flagged": False, **clock},
            "plant": {**plant, "camera": seen}}


@pytest.mark.parametrize("gated", [True, False], ids=["gated", "no gate"])
@pytest.mark.parametrize("seen, voids", [
    (camera(), []),
    (camera({3: (4, 4)}), []),  # one picture missed
    (camera({3: (3, 3), 5: (2, 2)}), [("camera_late", 3.0, "drew 3 of the 5 pictures a second its case asks in the second "
                                                           "from t 3 s (3 asked of it")]),
    (camera({4: None}), [("camera_late", 4.0, "drew 0 of the 5")]),  # stuck through a second
    (camera({8: (2, 1)}), []),  # the last second, which may not be whole
    (camera({2: (24, 24)}, hz=30.0), []),
    (camera({2: (23, 23)}, hz=30.0), [("camera_late", 2.0, "drew 23 of the 30")]),
    (camera({6: (1, 0), 7: (0, 0), 8: (0, 0)}, **STOPPED), [("camera_failed", 6.2, "stopped at 6.2 s")]),
    (camera({2: (3, 3), 6: (1, 0)}, **STOPPED), [("camera_late", 2.0, "drew 3"), ("camera_failed", 6.2, "stopped at 6.2 s")]),
])
def test_a_camera_behind_its_cases_rate_or_stopped_voids_the_run_and_says_when(seen, voids, gated) -> None:
    result = ran(seen, gated)
    found = voids_of(result)
    assert [(v["failure"], v["t_s"]) for v in found] == [(name, t_s) for name, t_s, _ in voids], found
    assert all(why in v["why"] for v, (_, _, why) in zip(found, voids)), found
    record = {"problems": [], "notes": []}
    classify(record, result, "")
    assert record["valid"] is not bool(voids), record
    if voids:
        assert record["problems"][0].startswith(f"void, {voids[0][0]}: ") and voids[0][2] in record["problems"][0], record


def test_the_fast_clock_waits_for_no_picture_and_lags_behind_nothing_but_on_the_real_time_host() -> None:
    late, stopped = camera({3: (0, 0)}), camera(**STOPPED)
    for seen, gated, voids in ((late, False, []), (late, True, ["camera_late"]), (stopped, False, ["camera_failed"]),
                               (stopped, True, ["camera_failed"])):
        assert [v["failure"] for v in voids_of(ran(seen, gated, mode="fast", lag_flagged=not gated))] == voids, (seen, gated)
    lagged = {"lag_flagged": True, "max_lag_s": 1.4, "max_lag_t": 7.35}
    assert [(v["failure"], v["t_s"]) for v in voids_of(ran(camera(), gated=False, **lagged))] == [("world_lag", 7.35)]
    assert voids_of(ran(camera(), **lagged)) == [], "the gate judges the world's lag itself"


@pytest.mark.parametrize("seen, void", [(camera(), None), (camera({3: (3, 3)}), "camera_late"), (camera(**STOPPED), "camera_failed")])
def test_the_machines_keeper_is_told_of_a_run_its_camera_voided(tmp_path, seen, void) -> None:
    kit = object.__new__(type("Kit", (kits.RealtimeKit,), {"build": None}))  # only what `own_report` reads
    kit.REALTIME, kit.out, kit.pictures, kit.camera_report = ROBOT, str(tmp_path), None, lambda: seen
    kit.host, kit.clock = SimpleNamespace(report=report, t0=0), kits.Clock(READY_NS, episode=True)
    assert kit.own_report()["gate"]["void"] is None, "a camera's void is not the gate's"
    assert json.loads((tmp_path / JUDGED).read_text(encoding="utf-8"))["void"] == void


class Link:
    """A camera's part on a renderer (rtb/render/link.py) that draws nothing, each picture taking `took` s, or until
    `release` is set."""

    said, took, release = {"device": "cpu", "gl": "a stand-in"}, 0.0, None

    def draw(self, poses, cams, timing=None) -> tuple[float, list[np.ndarray]]:
        if self.release is not None:
            assert self.release.wait(5)
        time.sleep(self.took)
        return 1e3 * self.took, [np.zeros((48, 64, 3), np.uint8)]

    def close(self) -> None:
        pass


@pytest.fixture
def eye(monkeypatch):
    """A plant's eye of 5 pictures a second and its camera, on a renderer made up for the test."""
    from rtb.mujoco.eye import Eye
    from rtb.render import camera as cameras

    renderer, data = Link(), SimpleNamespace(time=0.0)
    monkeypatch.setattr(cameras, "join", lambda world, models, views: renderer)
    monkeypatch.setattr("rtb.mujoco.eye.camera_pose", lambda adapter, cfg, data=None: [0.0, 0.0, 1.0, *np.eye(3).ravel()])
    adapter = SimpleNamespace(camera_latency_s=0.0, view_poses=lambda **_: [], on_wall_clock=False,
                              optical_mounts=lambda data, poses: None, sensor_geometry=SimpleNamespace(at=lambda model, data: data))
    eye = Eye(SimpleNamespace(data=data, model=None, adapters={"robot": adapter}), "robot", {"hz": 5.0})
    eye.camera, eye.picture = cameras.Camera(Path("a-world.mjb"), [], width=64, height=48), SimpleNamespace(poses=lambda d: np.empty((0, 7)))

    def tick(t: float, drawn=True) -> None:
        data.time = t
        eye.tick()
        if drawn:
            assert eye.camera.asked.picture(5.0)["t"] == round(t, 4)

    try:
        yield eye, renderer, tick
    finally:
        eye.close()


def test_a_picture_still_being_drawn_may_yet_come_in_time_and_a_second_with_none_ends_the_run(eye) -> None:
    eye, renderer, tick = eye
    for t in (0.0, 0.2, 0.4):
        tick(t)
    renderer.release = threading.Event()
    try:
        tick(0.6, drawn=False)
        tick(1.0, drawn=False)
        assert eye.report()["seconds"][0][1:3] == [4, 3] and not eye.failed(realtime=True)
    finally:
        renderer.release.set()
    eye.camera.asked.picture(5)
    assert not voids_of(ran(eye.report(), gated=False))
    tick(3.0, drawn=False)
    assert eye.failed(realtime=True)


def test_a_camera_counts_what_was_asked_drawn_and_refused_in_each_second_and_a_slow_renderer_voids_the_run(eye) -> None:
    eye, renderer, tick = eye
    for k in range(10):
        tick(0.2 * k)
    renderer.took = 0.05  # through second 2: what is asked while it draws is refused
    tick(2.0, drawn=False)
    slow = eye.camera.asked
    tick(2.2, drawn=False)
    tick(2.4, drawn=False)
    slow.picture(5.0)
    renderer.took = 0.0
    tick(2.8)
    assert not eye.failed(realtime=True), "second 2 is not over"
    tick(3.0)
    assert eye.failed(realtime=True) and not eye.failed(realtime=False)
    eye.adapter.on_wall_clock = True
    assert eye.failed(realtime=False)
    said = eye.report()
    assert [s[:3] + s[4:] for s in said["seconds"]] == [[0, 5, 5, 0], [1, 5, 5, 0], [2, 2, 2, 2], [3, 1, 1, 0]], said
    assert said["seconds"][2][3] >= 50.0 and said["hz"] == 5.0 and said["frames"] == 13, said
    (void,) = voids_of(ran(said, gated=False))
    assert void["failure"] == "camera_late" and void["t_s"] == 2.0 and "drew 2 of the 5" in void["why"], void
