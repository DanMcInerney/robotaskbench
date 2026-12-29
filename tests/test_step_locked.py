"""The development clock (`rtb run --clock step_locked`, rtb/trial/step_locked.py): a trial with no Docker, whose world
waits for each answer, and whose result never counts as one on the real clock."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from casefiles import desk_task
from score_checks import check_pass_score

from rtb.__main__ import main
from rtb.core.case_arg import resolve_case
from rtb.exits import Exit, Refused
from rtb.trial.fast_batch import BatchJob, run_fast_batch
from rtb.trial.step_locked import run_step_locked


@pytest.fixture
def policy():
    """The address of a policy server that sends every robot to the dining room."""
    class Policy(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):  # noqa: N802
            assert json.loads(self.rfile.read(int(self.headers["Content-Length"])))["say"]
            body = json.dumps({"commands": [{"verb": "move_to_point", "x": 9.3, "y": 3.4}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Policy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"policy://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_a_policys_server_plays_a_trial_that_says_it_is_none_of_the_real_clocks(tmp_path, policy):
    out = tmp_path / "out"
    assert main(["run", "house@living/0: go:dining", "--robot", "turtlebot3", "--clock", "step_locked", "--solver",
                 policy, "--out", str(out)]) == Exit.PASSED
    result, trial = (json.loads((out / f"{name}.json").read_text()) for name in ("result", "trial"))
    assert result["success"] and result["unsealed"] and result["docker_required"] is False
    assert result["sim_fidelity_mode"] == "direct_dev_physics"
    for said in (result, trial["run"]):
        assert said["clock_mode"] == "step_locked" and said["leaderboard_eligible"] is False


@pytest.mark.parametrize("chain, arm, parts", [
    ("house@dining_arm: find:green_tin, place:green_tin>tray", "so101", 2),
    ("house@dining_arm: place:red_block>tray", "b601", 1), ("house@hall/0: carry:red_cup>kitchen", "lekiwi", 1)])
def test_an_arm_finds_picks_up_and_puts_down_what_a_chain_asks(chain, arm, parts):
    result = run_step_locked(chain, robot=arm, solver="auto")
    check_pass_score(result)
    assert len(result.get("tasks") or [result]) == parts


@pytest.mark.parametrize("asked, kit, why", [
    ("house@hall/0: pickup:red_cup", "turtlebot3", "arm|gripper"),
    ("house@hall/0: carry:red_cup>kitchen", "turtlebot3", "arm|gripper"),
    ("house@hall/0: place:red_cup>kitchen", "turtlebot3", "arm|gripper"),
    ("house@hall/0: go:kitchen", "so101", "base|station"),
    ("house@hall/0: go:study, pickup:red_cup", "turtlebot3", "part 2")])
def test_a_task_its_robot_can_not_attempt_is_refused_before_anything_runs(tmp_path, asked, kit, why):
    with pytest.raises(Refused, match=why):
        run_step_locked(asked, robot=kit, out_dir=tmp_path / "trial")
    assert not (tmp_path / "trial").exists()
    with pytest.raises(Refused, match=why):
        run_fast_batch([BatchJob("invalid", resolve_case(asked, robot=kit))], lambda: pytest.fail("a solver started"))


def test_a_refusal_is_json_where_json_was_asked_for(tmp_path, capsys):
    assert main(["run", str(desk_task(tmp_path)), "--robot", "turtlebot3", "--clock", "step_locked",
                 "--json"]) == Exit.NO_VERDICT
    out, err = capsys.readouterr()
    assert not out and json.loads(err)["code"] == "refused"
