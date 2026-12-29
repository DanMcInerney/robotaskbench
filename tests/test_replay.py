"""A trial's command log (`world/commands.jsonl`) reproduces its result exactly on the platform it ran on (`rtb dev
replay`). A robot on the real-time host runs on the wall's clock, which no replay repeats."""

import json
from contextlib import closing
from pathlib import Path

from rtb.core.references.route import RouteReference
from rtb.core.runner import run_episode
from rtb.mujoco.plant import MujocoPlant
from rtb.testing.baselines import case_for
from rtb.testing.replay import differences, replay

ROOT = Path(__file__).resolve().parents[1]


def test_a_trials_folder_replays_to_the_bit_in_the_case_the_trial_had(tmp_path):
    """The robot is turned from where the case file puts it, so the replay must take the trial's own case."""
    case = case_for(ROOT / "cases" / "h1-go.yaml", "holybro_x500").model_copy(update={"limit_s": 8.0})
    case = case.model_copy(update={"robot": case.robot.model_copy(update={"yaw": case.robot.yaw + 0.5})})
    with closing(MujocoPlant()) as plant:
        recorded = run_episode(plant, case, 0, RouteReference(), out_dir=tmp_path)
    assert recorded["commands_sent"] > 0 and recorded["first_motion_t"] is not None
    result, trace, expected = replay(tmp_path)
    assert differences(result, expected) == []
    assert trace == [json.loads(line) for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines()]
