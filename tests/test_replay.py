"""Replays on MuJoCo: a trial's command log (`world/commands.jsonl`) reproduces its result exactly, on the platform it
ran on.

A Crazyflie reference run on h1-go is recorded here, with its robot turned from where the case file puts it, and
replayed with `ReplayAgent`: the replay takes the case as the trial had it (its `trial.json`), not the file, and runs
through Bitcraze's firmware again to the bit of its log. (LeKiwi's host runs on the real clock, rtb/hosts/realtime/,
which no replay repeats.) Any trial's folder replays so (`rtb dev replay`); a trial whose world ran in the world's
image replays there (`replay_as_run`).
"""

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from rtb.core.references.route import RouteReference  # noqa: E402
from rtb.core.runner import run_episode  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402
from rtb.testing.baselines import case_for  # noqa: E402
from rtb.testing.replay import differences, replay  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_a_crazyflie_run_replays_through_its_firmware_to_the_bit_of_its_log(tmp_path):
    """Bitcraze's firmware runs in every Crazyflie episode: a run driven in the world replays through the firmware
    again, from its commands, to the same trace and the same log of what crossed the hardware line, tick by tick
    (`log_sha16`). A replay through another build of the firmware is not exact and says so. The robot is turned from
    where the case file puts it, so the replay must take the trial's case (its `trial.json`). (A run flown over CRTP
    replays from its fw.log: tests/test_wire.py.)"""
    case = case_for(ROOT / "cases" / "h1-go.yaml", "crazyflie").model_copy(update={"limit_s": 8.0})
    case = case.model_copy(update={"robot": case.robot.model_copy(update={"yaw": case.robot.yaw + 0.5})})
    plant = MujocoPlant()
    try:
        recorded = run_episode(plant, case, 0, RouteReference(), out_dir=tmp_path)
    finally:
        plant.close()
    host = recorded["plant"]["host"]
    assert recorded["commands_sent"] > 0 and host["link"] == "world" and host["log"] == "fw.log", host
    assert (tmp_path / "robot" / "fw.log").is_file() and not host["faults"], host
    result, trace, expected = replay(tmp_path)
    assert differences(result, expected) == [] and result["plant"]["host"]["log_sha16"] == host["log_sha16"]
    assert trace == [json.loads(line) for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines()]
    other = {**expected, "plant": {"host": {**host, "program_sha16": "0" * 16}}}
    assert [d.split(":")[0] for d in differences(result, other)] == ["host program_sha16"]
