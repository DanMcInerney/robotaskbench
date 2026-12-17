"""What a stack's run tells its machine's keeper (rtb/hosts/realtime/evidence.py): from the gate's verdict on the
run, written as the kit writes it, to the word the keeper's target moves by. Verdicts are `gate.judge`'s, of made
reports. No container runs here.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from rtb.hosts.realtime import JUDGED, STACK, evidence, gate
from rtb.keeper.target import What
from test_realtime_gate import READY_NS, ROBOT, report, row

STARVED = row(12, lag=80.0, stall=60.0)  # a second the world was late in, waiting for a CPU
LATE = row(12, lag=80.0)  # and one it was late in with nothing measured that says why


@pytest.fixture
def stack(tmp_path, monkeypatch):
    """`said(*reports)`: what a stack of as many robots tells the keeper, each robot's world having judged its
    report (None: a robot whose world judged nothing)."""
    monkeypatch.setenv(STACK, "0a1b2c3d")

    def said(*reports: dict | None, faulted: bool = False, camera: dict | None = None, tag: str = "0a1b2c3d"):
        folders = [tmp_path / str(n) for n in range(len(reports))]
        for folder, seen in zip(folders, reports):
            folder.mkdir(exist_ok=True)
            evidence.opened(folder / JUDGED, SimpleNamespace(id="h1-find"))
            if seen is not None:
                evidence.judged(folder / JUDGED, gate.judge(seen, ROBOT, READY_NS), seen, READY_NS, faulted=faulted,
                                camera=camera)
        return evidence.what(tag, folders)

    return said


def test_a_run_that_counted_and_one_the_machine_voided_move_the_target_and_nothing_else_does(stack) -> None:
    """Every void counted against the machine's capacity once: nine Microduck runs whose reference held the physics'
    thread were taken for a machine that can't hold three (a DGX Spark, 29 November 2026)."""
    assert stack(report()) == (What.COUNTED, None)
    assert stack(report(STARVED))[0] is What.MACHINE  # the world waited for a CPU: measured, and the machine's
    assert stack(report(LATE))[0] is What.OTHER  # late, and nothing measured says why
    failed = {**report(), "devices_failed": {"t_s": 12.0, "why": "the devices process ended"}}
    for rtbs in (failed, report(row(13, step=-400.0))):  # RTB's own, and the machine's clock: no load's doing
        assert stack(rtbs)[0] is What.OTHER
    assert stack(report(STARVED), faulted=True)[0] is What.OTHER  # a fault of RTB's own, made on purpose
    assert stack(None)[0] is What.OTHER  # its boot failed, or its world died: nothing was judged


def test_a_match_is_one_run_and_either_sides_void_is_its_own(stack) -> None:
    """One late step makes both sides of a match late: it is one trial's end, the machine's where either side's void
    is, and counted only where both sides were judged."""
    assert stack(report(), report())[0] is What.COUNTED
    assert stack(report(), report(STARVED))[0] is What.MACHINE
    assert stack(report(STARVED), report(LATE))[0] is What.MACHINE  # the machine's first, then one unexplained
    assert stack(report(), None)[0] is What.OTHER  # one side's world said nothing


def test_a_word_of_another_stacks_is_none_of_this_ones_and_a_cameras_drawing_is_told(stack) -> None:
    """A folder used again holds an earlier stack's word, which says another id. A camera's drawing is its rate
    times its renderer's drawing of a picture at the median, each side's added: its slowest pictures are other trials'
    doing as much as its own."""
    assert stack(report(), tag="ffffffff")[0] is What.OTHER
    camera = {"hz": 15.0, "draw_ms_median": 6.0, "draw_ms_p95": 190.0, "render_ms_median": 40.0}
    assert stack(report(), camera=camera) == (What.COUNTED, pytest.approx(0.09))
    assert stack(report(), report(), camera=camera) == (What.COUNTED, pytest.approx(0.18))


def test_completion_separates_resource_samples_from_judgement(tmp_path):
    clean = {"status": "ok", "clock": {"mode": "realtime"}, "success": False,
             "plant": {"camera": {"draw_ms_median": 11.0, "hz": 10}}}
    assert evidence.completion(None, (What.COUNTED, .1)) == (What.OTHER, .1)
    assert evidence.completion({}, (What.COUNTED, .1)) == (What.OTHER, .1)
    assert evidence.completion({**clean, "stopped_t": 0}) == (What.OTHER, .11)
    assert evidence.completion({**clean, "clock": {"mode": "step_locked"}}) == (What.OTHER, .11)
    assert evidence.completion({**clean, "void": {"failure": "host_disk_short"}}) == (What.MACHINE, .11)
    assert evidence.completion({**clean, "void": {"failure": "cut_missed"}}) == (What.OTHER, .11)
    assert evidence.completion({**clean, "sides": {"a": clean, "b": clean}}) == (What.COUNTED, .22)
    assert evidence.completion(clean, (What.MACHINE, .1)) == (What.MACHINE, .11)
    for wire in ('{', '{"stack": "current", "judged": {"void": null}}',
                 '{"stack": "current", "judged": {"void": null, "cause": null, "faulted": true}}'):
        (tmp_path / JUDGED).write_text(wire)
        assert evidence.completion(clean, evidence.what("current", [tmp_path])) == (What.OTHER, .11)
    for ms in (float("inf"), float("nan"), -1, True, "bad"):
        assert evidence.drawing_s({"hz": 10, "draw_ms_median": ms}) is None


def test_fault_injected_to_calibrate_stalls_cannot_teach_the_keeper(stack):
    seen = report(STARVED)
    injected = {"gate": gate.judge(seen, ROBOT, READY_NS), "stall": {"ms": 80, "made": 1}}
    result = {"status": "ok", "clock": {"mode": "realtime"}, "plant": injected}
    assert evidence.completion(result, stack(seen, faulted=True)) == (What.OTHER, None)


def test_a_partial_multi_camera_report_cannot_erase_the_other_gate_cost():
    a = {"plant": {"camera": {"draw_ms_median": 8., "hz": 10}}}
    b = {"plant": {"camera": {"error": "connection closed"}}}
    result = {"status": "ok", "clock": {"mode": "realtime"}, "sides": {"a": a, "b": b}}
    assert evidence.completion(result, (What.CAMERA_FAILED, .22)) == (What.CAMERA_FAILED, .22)
