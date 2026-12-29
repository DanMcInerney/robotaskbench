"""What a trial keeps of its physics (rtb/record/capture.py): its checkpoints, however slow the disk, and its last
seconds' forces."""

from __future__ import annotations

import os
import shutil
import threading

import mujoco
import pytest

from rtb.record.capture import KeyframeTape, PhysicsRingBuffer, read_keyframes, read_physics_dump

BALL = "<mujoco><worldbody><body><freejoint/><geom size='0.1'/></body></worldbody></mujoco>"
MOTORS = """<mujoco><worldbody><body><joint name="joint"/><geom size=".1"/></body></worldbody><actuator>
  <motor name="limited" joint="joint" forcerange="-2 6"/><motor name="direct" joint="joint"/></actuator></mujoco>"""


def made(xml: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="a named pipe stands in for the slow disk")
def test_a_disk_that_stands_still_never_holds_the_step_and_loses_no_checkpoint(tmp_path):
    """The pipe takes 64 KB until somebody reads it."""
    model, data = made(BALL)
    disk, kept, taken = tmp_path / "disk", tmp_path / "kept", 2000
    os.mkfifo(disk)
    reader = os.open(disk, os.O_RDONLY | os.O_NONBLOCK)
    tape = KeyframeTape(disk, model)

    def steps():
        for n in range(taken):
            data.time = float(n)
            tape.capture(model, data)

    def write():
        with open(reader, "rb") as pipe, kept.open("wb") as out:
            os.set_blocking(reader, True)
            shutil.copyfileobj(pipe, out)

    stepping, writing = (threading.Thread(target=run, daemon=True) for run in (steps, write))
    stepping.start()
    stepping.join(5.0)
    held = stepping.is_alive()
    writing.start()
    stepping.join(5.0)
    tape.close()
    writing.join(5.0)
    assert not held, "the step waited for the disk"
    assert [t for t, _ in read_keyframes(kept)] == [float(n) for n in range(taken)]


def test_a_closed_tape_takes_no_more(tmp_path):
    model, data = made(BALL)
    tape = KeyframeTape(tmp_path / "tape", model)
    tape.capture(model, data)
    tape.close()
    tape.close()
    assert len(read_keyframes(tmp_path / "tape")) == 1
    with pytest.raises(RuntimeError):
        tape.capture(model, data)


def test_a_motors_first_overload_is_kept_though_the_last_seconds_push_it_out(tmp_path):
    """And a motor with no limit is never told as overloaded."""
    model, data = made(MOTORS)
    ring = PhysicsRingBuffer(model, capacity=5)
    for i in range(50):
        data.time = .05 * i
        data.ctrl[:] = (-4 if i < 3 else 1, 40)
        mujoco.mj_forward(model, data)
        ring.sample(model, data)
    rows = read_physics_dump(ring.dump(tmp_path / "physics.bin"))
    assert (rows[0]["t"], rows[-1]["t"]) == (0, 2.45) and len(rows) <= 26
    assert rows[2]["trigger"] == {"actuator": "limited", "kind": "force_limit"}
    assert rows[0]["actuators"]["limited"]["sat"] == 1. and rows[-1]["actuators"]["limited"]["limit"] == 6.
    assert all("sat" not in row["actuators"]["direct"] for row in rows)
