"""The world's part in the run's record (rtb/record/poses.py, rtb/record/senses.py), as an episode has it: a writer on a non-blocking
pipe that never holds the world's thread up, and nothing it does, nor a kit's senses that fail, reaching the episode. The
pipe's tests need Linux, where an episode on the wall clock has it: a plain world container elsewhere."""

import json
import os
import signal
from types import SimpleNamespace

import pytest

from rtb.record import poses, world
from rtb.record.poses import LINE_DT, PIPE_BUF, Open, PoseLog, Shut, _Direct, _Pipe, pose_log
from rtb.record.senses import INDEX, SENSES_DT, STATE, SenseLog


def linux(test):
    """It needs Linux, not a running robot: a plain world container where this isn't (the robot says only that)."""
    return pytest.mark.linux(pytest.mark.parametrize("robot", ["microduck"])(test))


def _plant(**kw) -> SimpleNamespace:
    """A plant as the logs reach it, keeping the spectators it is given (`MujocoPlant.add_spectator`)."""
    plant = SimpleNamespace(spectators=[], **kw)
    plant.add_spectator = plant.spectators.append
    return plant


def _log(tmp_path, wall_clock: bool) -> PoseLog:
    return PoseLog(_plant(), 0, 5.0, tmp_path, "test", on_wall_clock=wall_clock)


@linux
def test_a_full_pipe_drops_and_counts_lines_and_a_stuck_cat_is_killed_at_the_end(robot, tmp_path, monkeypatch):
    monkeypatch.setattr(poses, "LAST_LINE_S", 0.05)
    monkeypatch.setattr(poses, "CAT_WAIT_S", 0.05)
    pose = _log(tmp_path, True)
    pose.state = Open(_Pipe(tmp_path / poses.POSES))
    pose._line = lambda ep: b"x" * 999 + b"\n"
    cat = pose.state.sink.proc
    os.kill(cat.pid, signal.SIGSTOP)  # the disk has stopped: nothing empties the pipe
    for i in range(200):
        pose.line(SimpleNamespace(t=i * LINE_DT))
    assert 0 < pose.lines < 200 and pose.lines + pose.dropped == 200, (pose.lines, pose.dropped)
    assert pose.worst_s < 0.25, "the world's thread never waited for it"
    pose.finish()
    assert cat.poll() is not None and pose.state is Shut.FAILED and pose.failed


@linux
def test_a_line_that_fails_or_an_episode_that_raises_ends_the_logs_cat_with_no_last_line(robot, tmp_path):
    """A log that fails at a line, or whose episode raises before its files are saved (`Episode.close`: the log is
    abandoned), closes its sink there with no last line: the file says the run's poses did not end, and no `cat` is
    left running for the rest of the process."""
    def broken(ep):
        raise ValueError("a body the scene never had")

    for end, shut in (("a line failed", Shut.FAILED), ("the episode raised", Shut.ABANDONED)):
        pose = _log(tmp_path, True)
        pose.state = Open(_Pipe(tmp_path / end))
        cat = pose.state.sink.proc
        pose._line = lambda ep: b'{"t": 0.0}\n'
        pose.line(SimpleNamespace(t=0.0))
        if shut is Shut.FAILED:
            pose._line = broken
            pose.line(SimpleNamespace(t=LINE_DT))
        else:
            pose.abandon()
        assert cat.poll() is not None and pose.state is shut, f"{end}: its cat still runs"
        pose.finish()  # writes nothing more
        assert (tmp_path / end).read_bytes() == b'{"t": 0.0}\n', end


@linux
def test_a_dead_writer_leaves_a_failed_log_instead_of_certifying_it(robot, tmp_path):
    pose = _log(tmp_path, True)
    pose.state = Open(_Pipe(tmp_path / poses.POSES))
    pose.state.sink.proc.kill()
    pose.state.sink.proc.wait()
    pose._line = lambda ep: b'{"t": 0}\n'
    pose.line(SimpleNamespace(t=0))
    pose.finish()
    assert pose.state is Shut.FAILED and pose.failed


@linux
def test_realtime_records_survive_short_writes_and_backpressure(robot, tmp_path):
    import fcntl

    path = tmp_path / poses.POSES
    pose = _log(tmp_path, True)
    pipe = _Pipe(path)
    pose.state = Open(pipe)
    size = fcntl.fcntl(pipe.fd, fcntl.F_GETPIPE_SZ)
    os.kill(pipe.proc.pid, signal.SIGSTOP)
    os.waitpid(pipe.proc.pid, os.WUNTRACED)
    row = b"x" * (2 * size + 7) + b"\n"
    pose._line = lambda ep: row
    try:
        pose.line(SimpleNamespace(t=0))
        pose.line(SimpleNamespace(t=LINE_DT))
        assert (pose.lines, pose.dropped) == (1, 1)
    finally:
        os.kill(pipe.proc.pid, signal.SIGCONT)
        pose.finish()
    first, end = path.read_bytes().splitlines(keepends=True)
    assert first == row and json.loads(end)["dropped"] == 1
    assert pose.state is Shut.FINISHED and "dropped 1" in pose.failed


@linux
@pytest.mark.parametrize("size", [PIPE_BUF - 1, PIPE_BUF, PIPE_BUF + 1, 8192])
def test_realtime_records_are_independent_of_atomic_write_size(robot, tmp_path, size):
    pipe = _Pipe(tmp_path / "file")
    row = b"y" * (size - 1) + b"\n"
    assert pipe.write(row)
    pipe.close(b"end\n")
    assert (tmp_path / "file").read_bytes() == row + b"end\n"


@linux
def test_the_writer_is_the_pipe_when_the_episodes_clock_or_a_robot_of_its_plant_is_on_the_wall(robot, tmp_path, monkeypatch):
    """A sealed Crazyflie's episode is on the wall clock with an adapter that isn't: the pipe, by the clock. A match of
    two robots on the real-time host driven by in-process agents is on the `fast` clock with robots that pace the world
    themselves (`on_wall_clock`): the pipe, by the robots, for its poses and its scene's `wall_clock`, and for a lone
    such robot's senses. Only an episode with neither writes the file itself."""
    case = SimpleNamespace(engine="mujoco", world="house", id="test")
    # the scene's writing makes the world's record (`world/`), where the poses go
    monkeypatch.setattr(PoseLog, "_write_scene", lambda self, case, seed: self.out_dir.mkdir(exist_ok=True))
    paced = {side: SimpleNamespace(on_wall_clock=True) for side in ("a", "b")}
    stepped = {"robot": SimpleNamespace()}
    for clock, robots, writer in (("realtime", stepped, _Pipe), ("fast", stepped, _Direct), ("fast", paced, _Pipe),
                                  ("fast", {}, _Direct)):
        plant = _plant(engine="mujoco", adapters=robots)
        pose = pose_log(plant, case, 0, 5.0, tmp_path, "test", clock)
        pose.begin(case, 0)
        assert isinstance(pose.state.sink, writer) and pose.on_wall_clock is (writer is _Pipe), (clock, robots)
        pose.finish()
    kit = SimpleNamespace(name="test", on_wall_clock=True, senses=lambda: {},
                          senses_index=lambda: [{"name": "imu", "kind": "imu", "carried_by": "", "fields": {}}])
    plant = _plant(adapter=kit, adapters={"robot": kit}, camera=None, record_dir=None)
    senses = SenseLog(plant, tmp_path, on_wall_clock=False)
    senses.begin(None, 0)
    assert isinstance(senses.state.sink, _Pipe)
    senses.finish()


def test_a_log_that_fails_never_reaches_the_episode(tmp_path):
    class Broken:
        def write(self, data):
            raise OSError("the disk is gone")

        def close(self, last):
            raise OSError("the disk is gone")

    pose = _log(tmp_path, False)
    pose.state, pose._line = Open(Broken()), lambda ep: b"x\n"
    pose.finish()  # raises nothing
    assert pose.state is Shut.FAILED
    pose = _log(tmp_path, False)
    pose.state, pose._line = Open(Broken()), lambda ep: b"x\n"
    pose.line(SimpleNamespace(t=0.0))  # raises nothing, and the log stops
    assert pose.state is Shut.FAILED and pose.lines == 0


def _senses(tmp_path, senses, senses_index=lambda: [{"name": "imu", "kind": "imu", "carried_by": "", "fields": {}}]):
    """A senses log on the file itself (an episode on its own clock), for a kit giving `senses()`, begun."""
    adapter = SimpleNamespace(name="test", senses_index=senses_index, senses=senses)
    plant = _plant(adapter=adapter, camera=None, record_dir=None)
    log = SenseLog(plant, tmp_path, on_wall_clock=False)
    assert plant.spectators == [log.begin], "begun by the plant, after its scene is built"
    log.begin(None, 0)
    return log


def test_a_senses_line_too_long_for_a_pipe_is_dropped_whole_and_counted_on_the_file_too(tmp_path):
    """The page reads the newest line from the file's tail (`newest_line`): no line is longer than a pipe takes, on
    either sink, so the tail always holds a whole one."""
    big = iter([False, True, False])
    log = _senses(tmp_path, lambda: {"imu": "x" * (PIPE_BUF if next(big) else 10)})
    for i in range(3):
        log.line(SimpleNamespace(t=i * SENSES_DT))
    log.finish()
    rows = [json.loads(r) for r in (world(tmp_path) / STATE).read_text(encoding="utf-8").splitlines()]
    assert [r.get("t") for r in rows[:-1]] == [0.0, 0.4], rows
    assert rows[-1]["over"] and (rows[-1]["lines"], rows[-1]["dropped"]) == (2, 1), rows[-1]


def test_a_kits_senses_that_fail_never_reach_the_episode(tmp_path):
    def broken():
        raise KeyError("a register the kit never filled")

    log = _senses(tmp_path, broken)
    log.line(SimpleNamespace(t=0.0))  # raises nothing, and the log stops
    assert log.state is Shut.FAILED and log.lines == 0
    log.finish()

    def no_index():
        raise AttributeError("no such device")

    (tmp_path / "other").mkdir()
    log = _senses(tmp_path / "other", lambda: {}, senses_index=no_index)  # begun, raising nothing
    assert log.state is Shut.FAILED and not (world(tmp_path / "other") / INDEX).exists()


def test_per_entity_senses_record_each_robot_under_its_own_folder_and_export_to_mcap(tmp_path):
    """Multi-robot episodes record each entity's senses under `world/senses/<entity>/` (while lone `robot` stays under
    `world/senses/`), and `write_mcap` exports them under `/senses/<entity>/<stream>`."""
    from mcap_spec import read as read_mcap
    from rtb.record.mcap import write_mcap
    from rtb.record.senses import sense_log, senses_folder

    a = SimpleNamespace(name="crazyflie", senses=lambda: {"imu": {"x": 1}},
                        senses_index=lambda: [{"name": "imu", "kind": "imu", "carried_by": "", "fields": {}}])
    b = SimpleNamespace(name="crazyflie", senses=lambda: {"imu": {"x": 2}},
                        senses_index=lambda: [{"name": "imu", "kind": "imu", "carried_by": "", "fields": {}}])
    plant = _plant(engine="mujoco", adapters={"a": a, "b": b}, eyes={}, record_dir=None)
    logs = sense_log(plant, tmp_path, "fast")
    logs.begin(None, 0)
    logs.line(SimpleNamespace(t=0.0))
    logs.line(SimpleNamespace(t=SENSES_DT))
    logs.finish()
    assert logs.failed is None
    for entity, expected in (("a", 1), ("b", 2)):
        folder = senses_folder(tmp_path, entity)
        idx = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        assert idx["entity"] == entity and idx["robot"] == "crazyflie"
        rows = [json.loads(r) for r in (folder / "state.jsonl").read_text(encoding="utf-8").splitlines()]
        assert rows[-1]["over"] and [r["imu"]["x"] for r in rows[:-1]] == [expected, expected]
    mcap = write_mcap(tmp_path)
    parsed = read_mcap(mcap)
    assert {"/senses/a/imu", "/senses/b/imu"} <= set(parsed.messages)
    assert [m["value"]["x"] for _, m in parsed.messages["/senses/a/imu"]] == [1, 1]
    assert [m["value"]["x"] for _, m in parsed.messages["/senses/b/imu"]] == [2, 2]
