"""The task channel (rtb/core/channel.py), end to end through the world's process (`python -m rtb.trial`): a served
world of the fake plant with `--tasks`, spoken to on its Unix socket and with `rtb-task` (rtb/box/rtb_task.py), as a
solver in its box speaks to it; and the house as a side of a served world (`--house`), which the world drives itself.
Free: nothing here needs Docker."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rtb.core import channel
from rtb.core.agents import AGENTS
from rtb.core.case import load_case
from rtb.core.runner import run_match
from rtb.fake.plant import KinematicPlant

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
TASK = ROOT / "rtb" / "box" / "rtb_task.py"
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}


class Served:
    """The world (`python -m rtb.trial`) of a case in a process of its own, in `folder` (its sockets are named from there: a Unix socket's
    path is at most 108 bytes), with `args` after the case: started, and waited for until it says it is ready."""

    def __init__(self, folder: Path, case: Path, *args: str):
        self.folder = folder
        self.proc = subprocess.Popen([sys.executable, "-m", "rtb.trial", str(case), "--run-dir", "out", *args],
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


def test_a_solver_speaks_to_whoever_judges_it_on_its_task_channel_and_through_rtb_task(tmp_path):
    """The six requests of the channel reach the world and are answered by it; what a solver reports spending is its
    record's cost; advisory upstream signals are persisted in the record; and a close ends its part, as the bridge's
    own close does."""
    with Served(tmp_path, FIX / "f01.yaml", "--sealed", "--endpoint", "ipc://world/bridge", "--tasks", "box/tasks",
                "--first-request-timeout", "20", "--linger", "0") as world:
        ready = json.loads((tmp_path / "out" / "world" / "ready.json").read_text(encoding="utf-8"))
        assert ready["tasks"] == "box/tasks" and (tmp_path / "box" / "tasks").is_socket()
        assert (tmp_path / "box" / "tasks").stat().st_mode & 0o777 == 0o666  # a solver runs as its image's own user
        code, status, _ = world.task("status")  # the first word starts a clock that waits for one
        assert code == 0 and status["over"] is False and status["limit_s"] == 40.0 and "capabilities" not in status
        code, task, _ = world.task("task")
        assert code == 0 and (task["n"], task["say"], task["closed"]) == (1, "Go to the kitchen.", False)
        assert world.task("usage", "usd=0.03", "turns=2", "tokens_in=900") == (0, {"ok": True}, "")
        code, refused, _ = world.task("usage", "usd=-1")
        assert code == 1 and refused["ok"] is False and "non-negative" in refused["reason"]
        code, sig, _ = world.task("signal", "rate_limit", "retry_after=12", "provider=openai", "detail=429")
        assert code == 0 and sig["ok"] is True and sig["signal"]["kind"] == "rate_limit"
        assert sig["signal"]["retry_after_s"] == 12.0 and sig["signal"]["provider"] == "openai"
        code, bad_sig, _ = world.task("signal", "bogus_kind")
        assert code == 1 and bad_sig["ok"] is False
        code, refused, _ = world.task("report", "kitchen")  # this case asks no question
        assert code == 1 and refused["ok"] is False
        assert world.task("close", "2")[0] == 1  # another task's number closes nothing
        assert world.task("close", "1") == (0, {"ok": True}, "")
        code, late, _ = world.task("close", "1")  # its part is over: a second close is refused, saying so
        assert code == 1 and "the episode is over" in late["reason"]
        assert world.task("usage", "usd=0.07", "turns=5") == (0, {"ok": True}, "")  # what it spent, known only now
        result = world.result()
    assert result["client_closed_t"] is not None and result["client_connected"] is True
    assert {k: result["cost"][k] for k in ("usd", "turns", "tokens_in", "source")} == {
        "usd": 0.07, "turns": 5, "tokens_in": None, "source": "reported"}
    assert len(result.get("upstream_signals") or []) == 1
    assert result["upstream_signals"][0]["kind"] == "rate_limit"
    assert result["upstream_signals"][0]["retry_after_s"] == 12.0


def test_the_channel_refuses_bridge_requests(tmp_path):
    """`observe`, `command` and `hello` are the bridge's, and no solver's: the channel refuses them itself, as it does
    a line that is no request, and it closes on one that is too long. Whatever it is sent, the world goes on."""
    with Served(tmp_path, FIX / "f01.yaml", "--sealed", "--endpoint", "ipc://world/bridge", "--tasks", "box/tasks",
                "--first-request-timeout", "20", "--linger", "0") as world:
        allowed = ["status", "task", "report", "close", "usage", "signal", "radio"]
        for op in ("observe", "command", "hello", "stop"):
            code, refused, _ = world.task(json.dumps({"op": op}))
            assert code == 1 and f"`op` is one of {allowed}" in refused["reason"]
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw:
            raw.connect(str(Path("box/tasks")) if False else os.path.relpath(tmp_path / "box" / "tasks"))
            raw.settimeout(10)
            raw.sendall(b'not json\n[1]\n{"op": "status"}\n' + b"x" * (channel.MAX_LINE + 10) + b"\n")
            said = b""
            while True:  # to the channel's close of it
                more = raw.recv(65536)
                if not more:
                    break
                said += more
        lines = [json.loads(line) for line in said.decode().splitlines()]
        assert [line.get("ok") for line in lines] == [False, False, None, False] and lines[2]["over"] is False
        assert "at most" in lines[3]["reason"] and "one JSON object" in lines[0]["reason"]
        code, _, err = world.task("status", sock="box/none")
        assert code == 2 and "no answer on box/none" in err
        assert world.task("nonsense")[0] == 2 and world.task("close", "1")[0] == 0
        world.result()
    assert not (tmp_path / "box" / "tasks").exists() or world.proc.returncode is not None


def test_the_house_plays_a_side_of_a_served_world_and_a_world_it_plays_alone_waits_for_no_one(tmp_path):
    """`--house`: the world drives that side's robot itself, as an in-process run does, with no client and no endpoint
    for it. With the house on both sides the match is the one `runner.run_match` plays; a lone solver's part the house
    plays succeeds as its reference does; and against a solver on its channel the house's side goes on while the
    solver's waits."""
    case = load_case(FIX / "v01.yaml")
    played = run_match(KinematicPlant(), case, 0, AGENTS["reference"](), AGENTS["do-nothing"]())
    for name in ("both", "lone", "mixed"):
        (tmp_path / name).mkdir()
    # the three worlds at once: each runs in real time, to its own end
    with Served(tmp_path / "both", FIX / "v01.yaml", "--house", "a=reference", "--house", "b=idle", "--linger",
                "0") as both, \
            Served(tmp_path / "lone", FIX / "f01.yaml", "--house", "reference", "--linger", "0") as alone, \
            Served(tmp_path / "mixed", FIX / "v01.yaml", "--sealed", "--house", "b=reference", "--endpoint",
                   "a=ipc://world/bridge", "--tasks", "a=box/tasks", "--first-request-timeout", "20", "--linger",
                   "0") as mixed:
        ready = json.loads((tmp_path / "mixed" / "out" / "world" / "ready.json").read_text(encoding="utf-8"))
        assert ready["ready"] == {"a": "ipc://world/bridge"} and ready["tasks"] == {"a": "box/tasks"}
        assert mixed.task("status")[1]["over"] is False  # side a's solver: its first word starts the clock for both
        result, lone, met = both.result(), alone.result(), mixed.result()
    assert (result["outcome"], result["decided_by"]) == (played["outcome"], played["decided_by"]) == ("a", "first_success")
    assert {side: r["agent"] for side, r in result["sides"].items()} == {"a": "reference", "b": "do-nothing"}
    assert result["sides"]["a"]["cost"]["usd"] == 0.0  # the house spends nothing, and that is known
    assert lone["success"] and lone["agent"] == "reference"
    assert met["outcome"] == "b" and met["sides"]["b"]["agent"] == "reference"
    assert met["sides"]["a"]["client_connected"] is True and "client_connected" not in met["sides"]["b"]
    events = [json.loads(line) for line in (tmp_path / "mixed" / "out" / "events.jsonl").read_text().splitlines()]
    assert [e["state"] for e in events] == ["settling"] and events[0]["by"] == "world"  # a trial's world says so


@pytest.mark.parametrize("args, why", [
    (["--house", "robot=reference"], "serve takes one --house LEVEL"),
    (["--house", "champion"], "the house has no level"),
    (["--tasks", "a=box/tasks"], "serve takes one --tasks PATH"),
])
def test_what_serve_refuses_of_the_house_and_the_channel_it_says_in_a_line(tmp_path, args, why):
    ran = subprocess.run([sys.executable, "-m", "rtb.trial", str(FIX / "f01.yaml"), "--run-dir", "out", *args],
                         cwd=tmp_path, env=ENV, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 2 and why in ran.stderr and "Traceback" not in ran.stderr, ran.stderr


@pytest.mark.skipif(os.name != "posix", reason="the agent wrappers use a POSIX shell")
@pytest.mark.parametrize("late", [False, True])
def test_coding_agent_cost_survives_world_exit(tmp_path, late):
    """A monitor can restart the agent in the same session. Results count turns and tokens per group and dollars per session."""
    from rtb.bench.report import measured_usd
    from rtb.box.presets import CLAUDE_CODE_SCRIPT
    from rtb.box.solver import run_command
    from rtb.trial.classify import classify
    from rtb.trial.play import _kept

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
    with Served(tmp_path, FIX / "f01.yaml", "--sealed", "--endpoint", "ipc://world/bridge", "--tasks", "box/tasks",
                "--first-request-timeout", "20", "--linger", "0") as world:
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
