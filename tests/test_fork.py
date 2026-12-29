"""`rtb fork TRIAL@T` (rtb/record/fork.py): a trial goes on from a second of its record with another solver, and what it
had earned by then stands."""

from __future__ import annotations

import json
from contextlib import closing

import pytest
import yaml
from casefiles import ROOT
from score_checks import check_pass_score

from rtb import record
from rtb.__main__ import main
from rtb.bench.diff import diff_runs
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.core.runner import run_episode
from rtb.exits import Exit, Refused
from rtb.mujoco.plant import MujocoPlant
from rtb.record.autopsy import autopsy, render_autopsy
from rtb.record.fork import cannot_fork, fork_trial
from rtb.record.inputs import write_trial
from rtb.trial.step_locked import run_step_locked


def test_a_trial_goes_on_from_a_second_of_it_with_a_better_solver_or_a_worse(tmp_path):
    trial, still, auto = (tmp_path / name for name in ("trial", "still", "auto"))
    check_pass_score(run_step_locked("house@hall/0: go:kitchen", robot="turtlebot3", out_dir=trial))
    assert main(["fork", f"{trial}@5.0", "--solver", "still", "--out", str(still)]) == Exit.FAILED
    assert main(["fork", f"{trial}@5.0", "--solver", "auto", "--out", str(auto)]) == Exit.PASSED
    result = json.loads((auto / record.RESULT).read_text())
    assert result["fork_restored_s"] == pytest.approx(5.0, abs=0.1) and not result["leaderboard_eligible"]
    said = diff_runs(still, auto)
    assert said["score_delta"] > 0.5 and len(said["fixes"]) == 1


class Backs(DoNothing):
    """Backs off for half a second and closes each task at its limit."""

    speaks, closes = "raw", True

    def __init__(self, *commands):
        self.commands = list(commands)

    def act(self, obs, truth=None):
        sent, self.commands = self.commands, []
        return sent


def test_what_each_task_of_a_chain_had_earned_is_restored_or_the_fork_is_refused(tmp_path):
    """Before the hand-over from the first task to the second, and after it."""
    config = yaml.safe_load((ROOT / "suites/standard/cases/task-09-house-two-item-tidy.yaml").read_text())
    for task, limit_s in zip(config["tasks"], (1., 3.), strict=True):
        task.update(limit_s=limit_s, hold_s=.25)
    (tmp_path / "case.yaml").write_text(yaml.safe_dump(config))
    case, trial = load_case(tmp_path / "case.yaml"), tmp_path / "trial"
    with closing(MujocoPlant(render=False, record_dir=trial, direct_dev=True)) as plant:
        ran = run_episode(plant, case, 0, Backs({"verb": "move_by_speed", "vx": -.2, "ttl_s": .5}), out_dir=trial)
        plant.save(trial)
        write_trial(trial, case, 0, robots={"robot": case.robot.name}, players={"robot": "idle"})
    assert 2 < ran["tasks"][1]["given_t"] < 3
    for at in (2, 3):
        fork = fork_trial(trial, at, agent=Backs(), out_dir=tmp_path / str(at))
        assert fork["fork_restored_s"] == pytest.approx(at)
        assert (fork["tasks"], fork["sim_time_s"]) == (ran["tasks"], ran["sim_time_s"])
    with pytest.raises(Refused, match="output directory"):
        fork_trial(trial, 2, out_dir=trial)
    commands = record.world(trial) / "commands.jsonl"
    commands.write_text("")
    with pytest.raises(Refused, match="incomplete"):
        fork_trial(trial, 2, out_dir=tmp_path / "missing")
    commands.unlink()  # as for a robot whose own programs took its commands
    assert "`--clock step_locked`" in cannot_fork(trial) and cannot_fork(trial, 0) is None
    with pytest.raises(Refused, match="has none to replay"):
        fork_trial(trial, 2, out_dir=tmp_path / "unrecorded")
    said = render_autopsy(autopsy(trial))
    assert "checkpoints" in said and "rtb fork" not in said  # it advises none
