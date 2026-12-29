"""`rtb up FILE` in Docker (rtb/bench/up.py, rtb/trial/bed.py), as a user who tries out a control tool meets it: the
`docker run` that its ready line prints runs a small client in RTB's box image. However the episode ends, nothing of it
is left in Docker."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rtb.core.case import load_case
from rtb.core.compose import chain_id
from rtb.core.ending import ENDED, WorldServed, read
from rtb.core.pairs import case_for
from rtb.core.runner import RunVoid, refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.keeper import wire
from rtb.trial import trial as seal

pytestmark = [pytest.mark.manual, pytest.mark.stack]

REPO = Path(__file__).resolve().parents[1]
CASE = "h1-go"
ROBOT = "turtlebot3"  # with no camera drawn, so that no GPU is needed
LIMIT_S = case_for(load_case(REPO / "cases" / f"{CASE}.yaml"), ROBOT).limit()
READY_S = 900.0  # the stack's wait for room on the machine and for a renderer, and its boot
ENDS_S = 240.0  # from the client's close, or the interrupt, to the process's end
CHAIN = "house@hall/0: go:kitchen, dock"

CLIENT = r'''
import json, os, socket, subprocess
# into the living room, 1.6 m: `ros2 topic pub -t` waits until the robot is found
drove = subprocess.run(["ros2", "topic", "pub", "-t", "80", "-r", "10", "/cmd_vel", "geometry_msgs/msg/TwistStamped",
                        "{twist: {linear: {x: 0.2}}}"], env={**os.environ, "ROS_DOMAIN_ID": "30"}, capture_output=True,
                       text=True, timeout=240)
# the way out: the proxy answers, and is refused a private address (the fence, rtb/box/network.py)
with socket.create_connection(("proxy", 8888), timeout=10) as s:
    s.sendall(b"CONNECT 192.168.65.254:443 HTTP/1.1\r\nHost: 192.168.65.254:443\r\n\r\n")
    fenced = s.recv(200).decode("latin-1").splitlines()[0]
def ask(op):
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)
status, closed = ask("status"), ask("close")
print(json.dumps({"drive_rc": drove.returncode, "fenced": fenced, "status": status, "closed": closed}), flush=True)
'''
# The G1's owner's PC, on the robot's own wired network, where ROS 2 finds what Unitree's boards and camera send
LOOK = r'''
import json, os, subprocess
def ros(*args):
    return subprocess.run(["ros2", "topic", *args], capture_output=True, text=True, timeout=90).stdout
seen = ros("list", "--no-daemon", "--spin-time", "8").split()
picture = ros("echo", "--once", "/camera/camera/color/camera_info", "sensor_msgs/msg/CameraInfo", "--field", "width")
subprocess.run(["rtb-task", '{"op": "close"}'], check=True, stdout=subprocess.DEVNULL)
print(json.dumps({"host": os.environ["ROBOT_HOST"], "seen": seen, "width": picture.split()}), flush=True)
'''
# What the world says its task is, before and after the first's close
TASKS = r'''
import json, time, subprocess
def ask(op):
    return json.loads(subprocess.run(["rtb-task", op], stdout=subprocess.PIPE, text=True).stdout)
first, closed = ask("status"), ask("close")
while ask("status")["task"]["n"] == 1:  # the next is given once the claim has been judged, by the world's clock
    time.sleep(0.2)
second, last = ask("status"), ask("close")
print(json.dumps({"first": first, "closed": closed, "second": second, "last": last}), flush=True)
'''


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build(ROBOT)


class Bed:
    """`rtb up` of a bench file, `case` on `robot` at seed 0, as a subprocess, started as a script's background job is,
    with SIGINT ignored: its output as it comes, and its ready line."""
    def __init__(self, out: Path, robot: str = ROBOT, case: str = CASE, *flags: str):
        windows, bench = sys.platform == "win32", out.parent / "bed.yaml"
        bench.write_text(json.dumps({"name": "bed", "robots": [robot], "conditions": {"cameras": robot != ROBOT},
                                     "trials": [{"case": case, "seeds": [0]}]}), encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "rtb", "up", str(bench), *flags, "--out", str(out)], cwd=REPO,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            preexec_fn=None if windows else lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if windows else 0)
        self.lines: list[str] = []
        threading.Thread(target=lambda: self.lines.extend(self.proc.stdout), daemon=True).start()
        self.ready = self._wait_ready()

    def _wait_ready(self) -> dict:
        deadline = time.monotonic() + READY_S
        while time.monotonic() < deadline:
            for line in list(self.lines):
                if line.startswith('{"ready"'):
                    return json.loads(line)
            if self.proc.poll() is not None:
                break
            time.sleep(0.5)
        self.stop()
        pytest.fail("rtb up gave no ready line:\n" + "".join(self.lines)[-3000:], pytrace=False)

    def attach(self, script: str) -> dict:
        """What `script` said last, run by the printed attach command (with no terminal: a pipe)."""
        argv = shlex.split(self.ready["attach"])
        argv[argv.index("-it")] = "-i"
        tool = subprocess.run([*argv, "python3", "-"], input=script.encode(), capture_output=True, timeout=400.0)
        said = (tool.stdout[-2000:] + tool.stderr[-3000:]).decode()
        assert tool.returncode == 0, "\n".join((said, *self.lines[-20:]))
        return json.loads(tool.stdout.decode().strip().splitlines()[-1])

    def interrupt(self) -> None:
        """Ctrl-C, as a person sends it (Windows: Ctrl-Break to the process's own group, which `rtb up` takes alike)."""
        self.proc.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)

    def end(self) -> int:
        try:
            return self.proc.wait(ENDS_S)
        finally:
            self.stop()

    def stop(self) -> None:
        """A process still up is interrupted, so that it removes what it made, and only then killed."""
        if self.proc.poll() is None:
            self.interrupt()
            try:
                self.proc.wait(ENDS_S)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)], capture_output=True) \
                    if sys.platform == "win32" else self.proc.kill()

    def output(self) -> str:
        return "".join(self.lines)[-3000:]


def docker(*args: str) -> list[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8").stdout.split()


def left_in_docker(ready: dict) -> list[str]:
    """What Docker still has of the trial: whatever carries its label, or its or its stack's tag in its name."""
    tag, stack = ready["network"].rpartition("-")[2], ready["containers"]["world"].removeprefix("rtb-world-")
    left = set()
    for kind, *ls, name in (("container", "ps", "-a", "{{.Names}}"), ("network", "network", "ls", "{{.Name}}"),
                            ("volume", "volume", "ls", "{{.Name}}")):
        left |= {f"{kind} {n}" for n in docker(*ls, "--format", name) if tag in n or stack in n}
        left |= {f"{kind} {n}" for n in docker(*ls, "--filter", f"label={wire.TRIAL}={tag}", "--format", name)}
    return sorted(left)


def test_a_tool_attaches_with_the_printed_command_drives_the_robot_and_ends_with_a_close_leaving_nothing(images, tmp_path):
    """It drives over ROS 2, asks the task channel for the status, meets the fence at the proxy, and closes."""
    tries = iter(range(1, 100))

    def once():  # a run that counts, in a folder of its own
        out = tmp_path / f"try{next(tries)}"
        bed = Bed(out)
        try:
            said, code = bed.attach(CLIENT), bed.end()
        finally:
            bed.stop()
        assert (out / "world" / "result.json").exists(), bed.output()
        result = refuse_void(json.loads((out / "world" / "result.json").read_text(encoding="utf-8")))
        assert code == 0, bed.output()
        return bed, said, out, result

    try:
        bed, said, out, result = until_counted(once)
    except RunVoid as e:
        pytest.fail(f"every one of its runs was void: {json.dumps(e.voids)}", pytrace=False)
    ready = bed.ready
    assert said["drive_rc"] == 0, said
    assert said["closed"] == {"ok": True} and said["status"]["limit_s"] == LIMIT_S and not said["status"]["over"], said
    assert said["fenced"].startswith("HTTP/1.") and " 200" not in said["fenced"], said["fenced"]
    rows = [json.loads(line) for line in (out / "world" / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    start = rows[0]["pos"]["robot"][:2]
    assert max(((r["pos"]["robot"][0] - start[0]) ** 2 + (r["pos"]["robot"][1] - start[1]) ** 2) ** 0.5
               for r in rows) >= 1.0, "the robot did not drive"
    assert ready["robot"]["name"] == ROBOT and set(ready["wire"]) == {"ROS 2 (Fast DDS, domain 30)"}, ready
    assert (ready["internet"], ready["reach"], ready["proxy"]) == (True, [], "http://proxy:8888"), ready
    senses = json.loads((out / "world" / "senses" / "index.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in senses["streams"]] == ["scan", "imu", "wheels", "power"], senses
    live = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert (live["testbed"], live["scored"], live["network"], live["valid"]) == (True, False, "internet", True), live
    assert live["camera"] is False and live["result"]["testbed"] is True
    assert left_in_docker(ready) == [], left_in_docker(ready)


def test_a_tool_that_joins_the_g1s_test_bed_is_on_its_wired_network_and_leaves_nothing(images, tmp_path):
    """The G1 is reached on a cable of its own, not on the trial's network."""
    seal.build("unitree_g1")
    bed = Bed(tmp_path / "bed", "unitree_g1")
    try:
        said = bed.attach(LOOK)
        assert bed.end() == 0, bed.output()
    finally:
        bed.stop()
    assert said["host"] == bed.ready["robot"]["host"] == "192.168.123.161", (said, bed.ready)
    assert {"/lowstate", "/rt/lowstate"} & set(said["seen"]) and said["width"][0] == "640", said
    assert left_in_docker(bed.ready) == [], left_in_docker(bed.ready)


@pytest.mark.parametrize("flag, value, budgets", [("--limit-s", "73", [73, 73]), ("--time-scale", "0.5", [120, 60])])
def test_a_chain_typed_as_text_gives_its_tasks_one_after_the_other_on_a_real_stack(tmp_path, flag, value, budgets):
    """The world in the container makes the tasks from the text, with the image's own files. The run's folder has the
    chain's id and the case as it ran, for a replay."""
    out = tmp_path / "run"
    bed = Bed(out, "lekiwi", CHAIN, flag, value)
    try:
        cmd = json.loads(subprocess.run(["docker", "inspect", "-f", "{{json .Config.Cmd}}",
                                         bed.ready["containers"]["world"]], capture_output=True, text=True).stdout)
        said = bed.attach(TASKS)
        assert bed.end() == 0, bed.output()
    finally:
        bed.stop()
    assert cmd[cmd.index("rtb.trial") + 1] == CHAIN, cmd
    first, second = said["first"], said["second"]
    assert [t["limit_s"] - t["task"]["given_t"] for t in (first, second)] == pytest.approx(budgets), said
    assert (first["task"]["n"], first["task"]["say"]) == (1, "Go to the kitchen."), said
    assert said["closed"]["ok"] and said["closed"]["more"] and said["last"] == {"ok": True}, said
    assert (second["task"]["n"], second["task"]["say"]) == (
        2, "Go to the orange mat and stop on it; if you fly, land on it."), said
    result = json.loads((out / "world" / "result.json").read_text(encoding="utf-8"))
    assert result["case"] == chain_id(CHAIN) and [t["limit_s"] for t in result["tasks"]] == budgets, result
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["testbed"] is True
    assert json.loads((out / "trial.json").read_text(encoding="utf-8"))["case"]["id"] == chain_id(CHAIN)
    assert left_in_docker(bed.ready) == [], left_in_docker(bed.ready)


def test_ctrl_c_ends_the_episode_with_its_result_and_no_signal_in_its_teardown_leaves_anything(images, tmp_path):
    out = tmp_path / "interrupted"
    bed = Bed(out)  # the episode runs, with no tool
    try:
        bed.interrupt()
        while not (out / "result.json").exists() and bed.proc.poll() is None:
            time.sleep(0.01)
        time.sleep(0.1)  # its teardown is under way
        for number in (signal.SIGINT, signal.SIGTERM):
            bed.proc.send_signal(number)
            time.sleep(0.3)
        code = bed.end()
    finally:
        bed.stop()
    assert code == 0 and "interrupted: ending the episode" in bed.output(), bed.output()
    assert "the episode's teardown is under way and runs to its end first" in bed.output(), bed.output()
    assert "still on the trial's network" not in bed.output(), bed.output()
    result = json.loads((out / "world" / "result.json").read_text(encoding="utf-8"))
    assert result["client_closed_t"] is None and result["stopped_t"] < LIMIT_S, result
    assert (result["stopped_by"], result["success_basis"]) == ("owner", "owner"), result
    assert [f.name for f in out.rglob("ended*")] == [ENDED] and read(out) == WorldServed()
    said = json.loads(bed.output().strip().splitlines()[-1])
    assert (said["testbed"], said["scored"], said["valid"], said["success"]) == (True, False, True, False), said
    live = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert live["testbed"] is True and live["scored"] is False and live["result"]["testbed"] is True, live
    assert left_in_docker(bed.ready) == [], left_in_docker(bed.ready)


def test_what_a_killed_test_bed_left_running_the_machines_keeper_removes(images, tmp_path):
    """SIGKILL: nothing of the test bed's own teardown runs."""
    killed = Bed(tmp_path / "killed")
    made = left_in_docker(killed.ready)
    assert len(made) >= 6, made  # its stack, cutter, proxy, network, ...
    killed.proc.kill()
    killed.proc.wait(30)
    try:
        deadline = time.monotonic() + 120
        while left_in_docker(killed.ready) and time.monotonic() < deadline:
            time.sleep(1.0)
        assert left_in_docker(killed.ready) == [], (left_in_docker(killed.ready), killed.output())
    finally:
        for name in left_in_docker(killed.ready):
            kind, _, thing = name.partition(" ")
            docker(*({"container": ["rm", "-f"], "volume": ["volume", "rm", "-f"], "network": ["network", "rm"]}[kind]),
                   thing)
