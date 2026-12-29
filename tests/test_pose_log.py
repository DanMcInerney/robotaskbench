"""The world's part in a trial's record (rtb/record/poses.py, rtb/record/senses.py): what is written of it, and that
nothing that goes wrong with the writing holds the world up or reaches the episode."""

import json
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcap_spec import read as read_mcap

from rtb.record import poses
from rtb.record.mcap import write_mcap
from rtb.record.poses import LINE_DT, PIPE_BUF, PoseLog, open_sink, pose_log
from rtb.record.senses import SENSES_DT, sense_log, senses_folder


def linux(test):
    """It needs Linux, not a running robot: a plain world container where this isn't (the robot says only that)."""
    return pytest.mark.linux(pytest.mark.parametrize("robot", ["microduck"])(test))


def _plant(**kw) -> SimpleNamespace:
    return SimpleNamespace(**{"engine": "mujoco", "record_dir": None, "eyes": {}, "add_spectator": lambda begin: None, **kw})


def _log(folder: Path, line, *, on_wall_clock: bool = True) -> PoseLog:
    """The poses' log, open, with `line()` for each of its lines."""
    log = PoseLog(_plant(), 0, 5.0, folder, "test", on_wall_clock)
    log.sink, log._line = open_sink(folder / poses.POSES, on_wall_clock), lambda ep: line()
    return log


def _at(k: int, dt: float = LINE_DT) -> SimpleNamespace:
    return SimpleNamespace(t=k * dt)


def _cats() -> list[int]:
    """This process's `cat`s: the writers on the far side of a pipe."""
    mine = [int(pid) for task in Path("/proc/self/task").iterdir() for pid in (task / "children").read_text().split()]
    return [pid for pid in mine if Path(f"/proc/{pid}/comm").read_text() == "cat\n"]


@linux
def test_a_disk_that_stops_never_holds_the_world_and_the_record_does_not_say_it_is_whole(robot, tmp_path, monkeypatch):
    monkeypatch.setattr(poses, "LAST_LINE_S", 0.05)
    monkeypatch.setattr(poses, "CAT_WAIT_S", 0.05)
    log = _log(tmp_path, lambda: b"x" * 999 + b"\n")
    [cat] = _cats()
    os.kill(cat, signal.SIGSTOP)
    for k in range(200):
        log.line(_at(k))
    assert 0 < log.lines < 200 and log.lines + log.dropped == 200
    assert log.worst_s < 0.25, "the world's thread waited"
    log.finish()
    assert log.failed and not _cats() and b"over" not in (tmp_path / poses.POSES).read_bytes()


@linux
def test_a_disk_that_pauses_costs_only_the_lines_that_found_no_room(robot, tmp_path):
    """The line under way is longer than the pipe, and still comes out whole."""
    row = b"x" * 200_000 + b"\n"  # a pipe takes 64 KiB
    log = _log(tmp_path, lambda: row)
    [cat] = _cats()
    os.kill(cat, signal.SIGSTOP)
    os.waitpid(cat, os.WUNTRACED)
    try:
        log.line(_at(0))
        log.line(_at(1))
    finally:
        os.kill(cat, signal.SIGCONT)
        log.finish()
    first, end = (tmp_path / poses.POSES).read_bytes().splitlines(keepends=True)
    assert first == row and (json.loads(end)["lines"], json.loads(end)["dropped"]) == (1, 1)
    assert "dropped 1 of 2" in log.failed


@linux
@pytest.mark.parametrize("ends", ["a line fails", "the episode raises", "the writer dies"])
def test_a_log_cut_short_has_no_last_line_and_leaves_no_process(robot, tmp_path, ends):
    rows = iter([b'{"t": 0.0}\n'])
    log = _log(tmp_path, lambda: next(rows))  # and no second one
    log.line(_at(0))
    if ends == "a line fails":
        log.line(_at(1))
    elif ends == "the episode raises":
        log.abandon()
    else:
        [cat] = _cats()
        os.kill(cat, signal.SIGKILL)
    log.finish()
    assert not _cats() and b"over" not in (tmp_path / poses.POSES).read_bytes()
    assert bool(log.failed) is (ends != "the episode raises")


@linux
@pytest.mark.parametrize("on_wall_clock", [True, False])
def test_a_full_disk_costs_the_record_its_poses_and_never_the_episode(robot, tmp_path, on_wall_clock):
    (tmp_path / poses.POSES).symlink_to("/dev/full")
    log = _log(tmp_path, lambda: b"x\n", on_wall_clock=on_wall_clock)
    log.line(_at(0))
    log.finish()
    assert log.failed and not _cats()


@linux
def test_the_disk_is_behind_a_pipe_whenever_the_clock_or_a_robot_is_on_the_wall(robot, tmp_path, monkeypatch):
    """A slow disk would hold the world's thread, and void the trial."""
    monkeypatch.setattr(PoseLog, "_write_scene", lambda self, case, seed: self.out_dir.mkdir(exist_ok=True))
    case = SimpleNamespace(engine="mujoco", world="house", id="test")
    for clock, on_wall_clock, piped in (("realtime", False, True), ("fast", True, True), ("fast", False, False)):
        plant = _plant(adapters={side: _kit(lambda: {}, on_wall_clock=on_wall_clock) for side in ("a", "b")})
        logs = pose_log(plant, 0, 5.0, tmp_path, "test", clock), sense_log(plant, tmp_path, clock)
        for log, files in zip(logs, (1, 2)):
            log.begin(case, 0)
            assert len(_cats()) == files * piped, (clock, on_wall_clock, log.what)
            log.finish()


def _imu() -> list[dict]:
    return [{"name": "imu", "kind": "imu", "carried_by": "", "fields": {}}]


def _kit(senses, *, on_wall_clock=False, index=_imu) -> SimpleNamespace:
    return SimpleNamespace(name="holybro_x500", on_wall_clock=on_wall_clock, senses_index=index, senses=senses)


def _sensed(folder: Path, lines: int, **kits):
    """The senses' log of a run of `lines` lines."""
    log = sense_log(_plant(adapters=kits), folder, "fast")
    log.begin(None, 0)
    for k in range(lines):
        log.line(_at(k, SENSES_DT))
    log.finish()
    return log


def _rows(folder: Path) -> list[dict]:
    return [json.loads(row) for row in (folder / "state.jsonl").read_text(encoding="utf-8").splitlines()]


def test_a_senses_line_too_long_for_a_pipe_is_dropped_whole_and_counted(tmp_path):
    lengths = iter([10, PIPE_BUF, 10])
    log = _sensed(tmp_path, 3, robot=_kit(lambda: {"imu": "x" * next(lengths)}))
    *rows, end = _rows(senses_folder(tmp_path))
    assert [row["t"] for row in rows] == [0.0, 2 * SENSES_DT]
    assert end["over"] and (end["lines"], end["dropped"]) == (2, 1) and "dropped 1 of 3" in log.failed


def test_a_kits_senses_that_fail_never_reach_the_episode(tmp_path):
    def broken():
        raise KeyError("a register the kit never filled")

    assert "a register the kit never filled" in _sensed(tmp_path / "line", 2, robot=_kit(broken)).failed
    assert "a register the kit never filled" in _sensed(tmp_path / "index", 2, robot=_kit(dict, index=broken)).failed
    assert not list((tmp_path / "index").rglob("*.json*"))


def test_each_robots_senses_are_in_its_own_folder_and_its_own_topic(tmp_path):
    log = _sensed(tmp_path, 2, a=_kit(lambda: {"imu": {"x": 1}}), b=_kit(lambda: {"imu": {"x": 2}}))
    exported = read_mcap(write_mcap(tmp_path)).messages
    assert log.failed is None
    for entity, x in (("a", 1), ("b", 2)):
        folder = senses_folder(tmp_path, entity)
        index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        assert (index["entity"], index["robot"]) == (entity, "holybro_x500")
        *rows, end = _rows(folder)
        assert end["over"] and [row["imu"]["x"] for row in rows] == [x, x]
        assert [message["value"]["x"] for _, message in exported[f"/senses/{entity}/imu"]] == [x, x]
