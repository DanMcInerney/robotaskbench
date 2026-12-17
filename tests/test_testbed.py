"""`rtb up FILE` for a robot on the real-time host, end to end (rtb/bench/up.py, rtb/trial/bed.py): the test bed, as a
user trying out a control tool meets it, on the Pupper v3 (its login takes the keys). Since 27 November 2026 the Pupper has
a camera, which its link carries, and the test bed draws it. Nothing here looks at a picture, so every test bed here is
of a bench file whose `conditions` say `cameras: false`: no camera is drawn and no GPU needed.

`rtb up` is started as a subprocess, with SIGINT ignored, as a script's background job starts (a run of this file
started so sent an interrupt that did nothing, 23 November 2026, and the episode ran to its limit); its ready line is
read, and the `docker run` it prints runs a small client in RTB's box image, attached to the episode as the line
says. The client logs in to the robot with ssh, as the owner's laptop
does, and walks it; it asks the task channel for the episode's status (`rtb-task`, which RTB's box image has), and
closes. Then:
- the robot walked (the episode's trace), and the run's folder holds its senses (rtb/record) and its result;
- the episode's records say it is a test bed's and unscored (`result.json`: `testbed`, `scored: false`; the world's:
  `testbed`), and that its way out is the internet, as a solver's trial says which it was;
- the tool's way out is the proxy, up and fencing a private address;
- the run ended as a client's `close` ends it, and on Ctrl-C (a second run, with no client, interrupted as soon as its
  ready line is read) as its owner stops it, which its result says; and in both nothing is left in Docker: no container (the
  tool's included), network or volume.
"""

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
from rtb.core.ending import ENDED, WorldServed, read
from rtb.core.pairs import case_for
from rtb.core.runner import RunVoid, refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.keeper import wire
from rtb.trial import trial as seal

REPO = Path(__file__).resolve().parents[1]
CASE = "h1-go"
ROBOT = "pupper"
LIMIT_S = case_for(load_case(REPO / "cases" / f"{CASE}.yaml"), ROBOT).limit()  # the trial's own, as a run's
READY_S = 600.0  # the stack's wait for room on the machine, and its boot
ENDS_S = 240.0  # from the client's close, or the interrupt, to the process's end
WALKED_M = 1.0  # the least the body moved from where it stood, by the episode's trace

CLIENT = r'''
import json, os, socket, subprocess, subprocess
HOST = os.environ["ROBOT_HOST"]
ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", f"pi@{HOST}"]
WALK = """
source ~/.bashrc.d/ros2.sh
echo ID $(id -un)
ros2 service call /controller_manager/switch_controller controller_manager_msgs/srv/SwitchController '{activate_controllers: [neural_controller], strictness: 2}' > /dev/null
sleep 2
ros2 topic pub -t 40 -r 5 /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.45}}' > /dev/null
"""
subprocess.run([*ssh, "cat > /tmp/walk.sh"], input=WALK, text=True, check=True, timeout=60)
walked = subprocess.run([*ssh, "bash /tmp/walk.sh"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=240)
# the way out: the proxy answers, and is refused a private address (the fence, rtb/box/network.py)
with socket.create_connection(("proxy", 8888), timeout=10) as s:
    s.sendall(b"CONNECT 192.168.65.254:443 HTTP/1.1\r\nHost: 192.168.65.254:443\r\n\r\n")
    fenced = s.recv(200).decode("latin-1").splitlines()[0]
def ask(op):
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)
status, closed = ask("status"), ask("close")
print(json.dumps({"login": walked.stdout.strip(), "walk_rc": walked.returncode, "fenced": fenced, "status": status,
                  "closed": closed}), flush=True)
'''
CLOSE = 'import subprocess\nsubprocess.run(["rtb-task", \'{"op": "close"}\'], check=True)\n'  # a tool's close, alone


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", "agent", "proxy", once=run_id)
    seal.build(ROBOT, once=run_id)


def _sigint_ignored() -> None:
    """In `rtb up`'s process before its exec: SIGINT ignored, as a shell without job control starts a background job."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def bench(folder: Path) -> Path:
    """The test bed's bench file: the case on the Pupper at seed 0, its camera not drawn (the module's text)."""
    path = folder / "bed.yaml"
    path.write_text(json.dumps({"name": "bed", "robots": [ROBOT], "conditions": {"cameras": False},
                                "trials": [{"case": CASE, "seeds": [0]}]}), encoding="utf-8")
    return path


class Bed:
    """`rtb up` of the test bed's bench file as a subprocess, started as a script's background job is (the module's
    text): its output as it comes, and its ready line."""

    def __init__(self, out: Path):
        windows = sys.platform == "win32"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "rtb", "up", str(bench(out.parent)), "--out", str(out)], cwd=REPO,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONUNBUFFERED": "1"}, preexec_fn=None if windows else _sigint_ignored,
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

    def attach(self, script: str, timeout_s: float = 400.0) -> subprocess.CompletedProcess:
        """The printed attach command, with the client as its program (no terminal: a pipe)."""
        argv = shlex.split(self.ready["attach"])
        argv[argv.index("-it")] = "-i"
        return subprocess.run([*argv, "python3", "-"], input=script.encode(), capture_output=True, timeout=timeout_s)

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
    """What of the episode Docker still has: its containers (the stack's two, the proxy, the cutter, a box's name),
    its network, and the volumes of the task channel and the stack, each by its name; and whatever else carries its
    trial's label (rtb/keeper/wire.py's `TRIAL`), a tool's container among it."""
    tag = ready["network"].removeprefix("rtb-seal-")
    world, robot = ready["containers"]["world"], ready["containers"]["robot"]
    stack = world.removeprefix("rtb-world-")
    names = {world, robot, f"rtb-proxy-{tag}", f"rtb-cut-{tag}", f"rtb-agent-{tag}"}
    its = f"label={wire.TRIAL}={tag}"
    named = [*(f"container {n}" for n in docker("ps", "-a", "--format", "{{.Names}}") if n in names),
             *(f"network {n}" for n in docker("network", "ls", "--format", "{{.Name}}") if n == ready["network"]),
             *(f"volume {v}" for v in docker("volume", "ls", "-q")
               if v in (ready["tasks"]["volume"], f"rtb-rt-{stack}"))]
    labelled = [*(f"container {n}" for n in docker("ps", "-a", "--filter", its, "--format", "{{.Names}}")),
                *(f"network {n}" for n in docker("network", "ls", "--filter", its, "--format", "{{.Name}}")),
                *(f"volume {v}" for v in docker("volume", "ls", "-q", "--filter", its))]
    return sorted({*named, *labelled})


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("pupper",))
def test_a_tool_attaches_with_the_printed_command_walks_the_pupper_and_ends_with_a_close_leaving_nothing(images, tmp_path):
    tries = iter(range(1, 100))

    def once():  # a run that counts: one its host voided runs again (`until_counted`), each in a folder of its own
        out = tmp_path / f"try{next(tries)}"
        bed = Bed(out)
        try:
            tool = bed.attach(CLIENT)
            assert tool.returncode == 0, tool.stdout[-2000:].decode() + tool.stderr[-3000:].decode()
            said = json.loads(tool.stdout.decode().strip().splitlines()[-1])
            code = bed.end()
        finally:
            bed.stop()
        assert (out / "world" / "result.json").exists(), bed.output()
        # a void one: 2, and again
        result = refuse_void(json.loads((out / "world" / "result.json").read_text(encoding="utf-8")))
        assert code == 0, bed.output()  # its record counts, whatever came of its task
        return bed, said, out, result

    try:
        bed, said, out, result = until_counted(once)
    except RunVoid as e:
        pytest.fail(f"every one of its runs was void: {json.dumps(e.voids)}", pytrace=False)
    ready = bed.ready
    # the tool is the robot's owner's: logged in as pi with the keys the test bed left, and walked it
    assert said["login"] == "ID pi" and said["walk_rc"] == 0, said
    assert said["closed"] == {"ok": True} and said["status"]["limit_s"] == LIMIT_S and not said["status"]["over"], said
    assert said["fenced"].startswith("HTTP/1.") and " 200" not in said["fenced"], said["fenced"]
    rows = [json.loads(line) for line in (out / "world" / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    start = rows[0]["pos"]["robot"][:2]
    assert max(((r["pos"]["robot"][0] - start[0]) ** 2 + (r["pos"]["robot"][1] - start[1]) ** 2) ** 0.5
               for r in rows) >= WALKED_M, "the robot did not walk"
    # the ready line's own words: the robot's wire at its address, the internet's proxy
    assert ready["robot"]["name"] == ROBOT and set(ready["wire"]) == {"ssh", "Foxglove"}, ready
    assert (ready["internet"], ready["reach"], ready["proxy"]) == (True, [], "http://proxy:8888"), ready
    # the run's record kept its senses (rtb/record/senses.py)
    senses = json.loads((out / "world" / "senses" / "index.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in senses["streams"]] == ["imu", "joints"], senses
    # the records: a test bed's, unscored, whose way out is named as a solver's trial's is
    live = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert (live["testbed"], live["scored"], live["network"], live["valid"]) == (True, False, "internet", True), live
    assert live["camera"] is False  # the option reached the trial: the Pupper's camera was not drawn
    assert live["result"]["testbed"] is True
    assert left_in_docker(ready) == [], left_in_docker(ready)


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("pupper",))
def test_ctrl_c_ends_the_episode_with_its_result_and_removes_everything_of_it(images, tmp_path):
    out = tmp_path / "interrupted"
    bed = Bed(out)  # its ready line is read: the episode runs, with no tool
    try:
        bed.interrupt()
        code = bed.end()
    finally:
        bed.stop()
    assert code == 0, bed.output()
    assert "interrupted: ending the episode" in bed.output(), bed.output()
    result = json.loads((out / "world" / "result.json").read_text(encoding="utf-8"))
    assert result["client_closed_t"] is None, result  # it is no solver's close
    assert (result["stopped_by"], result["success_basis"]) == ("owner", "owner"), result
    assert result["stopped_t"] < LIMIT_S, result
    assert [f.name for f in out.rglob("ended*")] == [ENDED] and read(out) == WorldServed()  # its world, in its container
    live = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert live["testbed"] is True and live["scored"] is False and live["result"]["testbed"] is True, live
    assert left_in_docker(bed.ready) == [], left_in_docker(bed.ready)


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("pupper",))
def test_a_sigint_then_a_sigterm_in_the_teardown_of_an_episode_a_tool_ended_leave_nothing(images, tmp_path):
    """A tool's close ends the episode, not its owner; as its teardown begins (its record written), a SIGINT, as a
    caller sends on seeing the run over, and a moment later a SIGTERM: the teardown runs to its end, said first, and the
    test bed ends as it would have, with its record. On main one SIGINT there left the cutter and the proxy running on
    their network (the development machines, 23 November 2026). Until 1 December 2026 the episode ended at a limit of 15
    s that the world's own command line gave it; `rtb up` gives a trial its case's."""
    out = tmp_path / "ended"
    bed = Bed(out)
    try:
        threading.Thread(target=bed.attach, args=(CLOSE,), daemon=True).start()
        while not (out / "result.json").exists() and bed.proc.poll() is None:
            time.sleep(0.01)
        time.sleep(0.1)
        bed.proc.send_signal(signal.SIGINT)
        time.sleep(0.3)
        bed.proc.send_signal(signal.SIGTERM)
        code = bed.end()
    finally:
        bed.stop()
    assert code == 0 and "this may take up to" in bed.output(), bed.output()
    assert json.loads(bed.output().strip().splitlines()[-1])["testbed"] is True, bed.output()  # its record, printed
    assert left_in_docker(bed.ready) == [], left_in_docker(bed.ready)


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("pupper",))
def test_what_a_killed_test_bed_left_running_the_machines_keeper_removes(images, tmp_path):
    """SIGKILL: nothing of the test bed's teardown runs. Its trial's line to the machine's keeper closes with its
    process, and the keeper removes all the trial made (rtb/keeper/cleaning.py), by its label, with no other run
    needed. Until 1 December 2026 the stack ran on until the next episode's start swept it."""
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
    finally:  # each by its own name, if the keeper did not
        for name in left_in_docker(killed.ready):
            kind, _, thing = name.partition(" ")
            docker(*({"container": ["rm", "-f"], "volume": ["volume", "rm", "-f"], "network": ["network", "rm"]}[kind]),
                   thing)
