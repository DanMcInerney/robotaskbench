"""A trial's world as a process of its own (`python -m rtb.trial`), of the fake plant: spoken to with `rtb-task`
(rtb/box/rtb_task.py), as a solver in its box does, and stopped by its owner's signals. test_live.py has its episode."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rtb.bench.report import measured_usd
from rtb.box.presets import CLAUDE_CODE_SCRIPT
from rtb.box.solver import run_command
from rtb.core.ending import WorldServed, read
from rtb.trial.classify import classify
from rtb.trial.play import _kept

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
TASK = ROOT / "rtb" / "box" / "rtb_task.py"
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}
WORLD = [sys.executable, "-m", "rtb.trial"]
pytestmark = pytest.mark.clock


class Served:
    """The world of a fixture's case, once it is ready. It runs in `folder`, as a socket's path is at most 108 bytes."""

    def __init__(self, folder: Path, case: str, *args: str):
        self.folder = folder
        self.proc = subprocess.Popen([*WORLD, str(FIX / f"{case}.yaml"), "--seed", "0", "--run-dir", "out", *args],
                                     cwd=folder, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def __enter__(self):
        deadline = time.monotonic() + 30
        while not (self.folder / "out" / "world" / "ready.json").exists():
            assert self.proc.poll() is None and time.monotonic() < deadline, self.proc.communicate()[0]
            time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.communicate(timeout=30)

    def result(self, wait_s: float = 60.0) -> dict:
        path, deadline = self.folder / "out" / "world" / "result.json", time.monotonic() + wait_s
        while not path.exists():
            assert time.monotonic() < deadline, "the world wrote no result"
            time.sleep(0.05)
        self.proc.wait(timeout=30)
        return json.loads(path.read_text(encoding="utf-8"))

    def task(self, *args: str, sock: str = "box/tasks") -> tuple[int, dict | None, str]:
        """`rtb-task ARGS` as a box runs it: its exit code, the answer it printed, and what it said beside."""
        ran = subprocess.run([sys.executable, str(TASK), *args], cwd=self.folder, env={**ENV, "RTB_TASKS": sock},
                             capture_output=True, text=True, timeout=30)
        return ran.returncode, json.loads(ran.stdout) if ran.stdout.strip() else None, ran.stderr


def test_a_shell_speaks_to_the_world_by_rtb_task(tmp_path):
    with Served(tmp_path, "f01", "--tasks", "robot=box/tasks", "--linger-s", "0") as world:
        assert json.loads((tmp_path / "out" / "world" / "ready.json").read_text())["tasks"] == {"robot": "box/tasks"}
        assert (tmp_path / "box" / "tasks").stat().st_mode & 0o777 == 0o666  # a solver runs as its image's own user
        code, status, _ = world.task("status")
        assert code == 0 and status["over"] is False and status["limit_s"] == 40.0
        assert world.task("task")[1]["say"] == "Go to the kitchen."
        assert world.task("usage", "usd=0.03", "turns=2") == (0, {"ok": True}, "")
        assert world.task("signal", "rate_limit", "retry_after=12", "provider=openai", "detail=429")[0] == 0
        for refused in (["usage", "usd=-1"], ["signal", "bogus_kind"], ["report", "kitchen"], ["close", "2"]):
            code, said, _ = world.task(*refused)
            assert code == 1 and said["ok"] is False and said["reason"], refused
        assert world.task("nonsense")[0] == 2
        code, _, said = world.task("status", sock="box/none")
        assert code == 2 and "no answer on box/none" in said
        assert world.task("close", "1") == (0, {"ok": True}, "")
        result = world.result()
    assert result["cost"]["usd"] == 0.03 and result["upstream_signals"][0]["retry_after_s"] == 12.0
    assert not (tmp_path / "box" / "tasks").exists() and world.proc.returncode == 0


@pytest.mark.parametrize("args, why", [
    (["--tasks", "a=box/tasks"], "each of ['robot'] is a solver's"),
    (["--tasks", "box/tasks"], "KEY=VALUE"),
    (["--tasks", "robot=box/tasks", "--wire", "robot=127.0.0.1"], "has no wire")])
def test_a_world_that_cannot_be_played_says_why_in_a_line(tmp_path, args, why):
    ran = subprocess.run([*WORLD, str(FIX / "f01.yaml"), "--seed", "0", "--run-dir", "out", *args], cwd=tmp_path,
                         env=ENV, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 2 and why in ran.stderr and "Traceback" not in ran.stderr, ran.stderr


@pytest.mark.parametrize("number, speaks", [(signal.SIGTERM, False), (signal.SIGTERM, True), (signal.SIGINT, True)])
def test_its_owners_signal_ends_a_world_with_its_result(tmp_path, number, speaks):
    with Served(tmp_path, "f02", "--tasks", "robot=box/tasks") as world:
        if speaks:
            assert world.task("task")[1]["n"] == 1
        world.proc.send_signal(number)
        result = world.result(10)
    assert (result["stopped_by"], result["client_connected"], result["client_closed_t"]) == ("owner", speaks, None)
    assert len(result["tasks"]) == 1 and read(tmp_path / "out") == WorldServed()


@pytest.mark.parametrize("fixture, ends", [("f01", "limit"), ("f01", "close"), ("v01", "limit")])
def test_a_signal_once_the_result_is_saved_changes_nothing_of_it(tmp_path, fixture, ends):
    """It ends the wait for a last word: two of them, as `docker stop` after a trial's own."""
    sides = ("a", "b") if fixture == "v01" else ("robot",)
    with Served(tmp_path, fixture, *(arg for side in sides for arg in ("--tasks", f"{side}=box/{side}")),
                "--linger-s", "900", "--limit-s", "0.5" if ends == "limit" else "3") as world:
        assert world.task("close" if ends == "close" else "status", sock=f"box/{sides[0]}")[0] == 0
        saved = tmp_path / "out" / "world" / "result.json"
        while not saved.exists():
            time.sleep(0.005)
        files = {p: p.read_bytes() for p in (tmp_path / "out").rglob("*") if p.is_file()}
        world.proc.send_signal(signal.SIGTERM)
        world.proc.send_signal(signal.SIGTERM)
        world.proc.communicate(timeout=30)
    assert {p: p.read_bytes() for p in files} == files and "stopped_by" not in json.loads(saved.read_text())


@pytest.mark.skipif(os.name != "posix", reason="the agent wrappers use a POSIX shell")
@pytest.mark.parametrize("late", [False, True])
def test_coding_agent_cost_survives_world_exit(tmp_path, late):
    """A monitor can restart the agent in the same session: each result has its own turns and tokens, and the session's
    dollars so far."""
    events = [
        {"type": "result", "session_id": "one", "num_turns": 14, "total_cost_usd": .0134455,
         "usage": {"input_tokens": 26, "cache_creation_input_tokens": 24591,
                   "cache_read_input_tokens": 317220, "output_tokens": 10705}},
        {"type": "system", "subtype": "init", "session_id": "one"},
        {"type": "result", "session_id": "one", "num_turns": 1, "total_cost_usd": .01417523,
         "usage": {"input_tokens": 2, "cache_creation_input_tokens": 1059,
                   "cache_read_input_tokens": 35973, "output_tokens": 316}},
    ]
    transcript = "starting\n" + "".join(json.dumps(row) + "\n" for row in events)
    (tmp_path / "rtb-task").symlink_to(TASK)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "RTB_TASKS": "box/tasks"}
    with Served(tmp_path, "f01", "--tasks", "robot=box/tasks", "--linger-s", "0") as world:
        assert world.task("usage", "usd=0.01")[0] == 0
        if late:
            assert world.task("close")[0] == 0
            result = world.result()
            assert world.task("status")[0] == 2
        cmd = ["sh", "-c", "claude() { cat; return 7; }\n" + CLAUDE_CODE_SCRIPT]
        ran = run_command(cmd, tmp_path, transcript, 10, env)
        if not late:
            assert world.task("close")[0] == 0
            result = world.result()
    record = {"player": "agent", "notes": [], "problems": []}
    before = {k: v for k, v in result.items() if k != "cost"}
    _kept((ran, None, 1), record, tmp_path)
    classify(record, result, ran.stdout)
    assert ran.exit_code == 7 and ran.stdout == transcript
    assert record["valid"] and {k: v for k, v in record["result"].items() if k != "cost"} == before
    assert measured_usd(record) == .01417523
    assert record["result"]["cost"] == {"source": "reported", "tokens_in": 378871, "tokens_cached_in": 353193,
                                       "tokens_out": 11021, "turns": 15, "tool_calls": None, "usd": .01417523}
