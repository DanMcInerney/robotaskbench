"""`rtb up`, the test bed of a tool, with Docker a stand-in: what its ready line tells a tool's author, how its run
ends, and that a signal leaves nothing behind. The test bed itself, end to end, is tests/test_testbed.py's."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
from pathlib import Path

import pytest
from daemon import Daemon
from keeper_standin import KeeperHere

from rtb.bench import up
from rtb.box.network import WayOut
from rtb.box.share import MOST_CPUS, MOST_MEMORY_GB
from rtb.core import lifeline
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.keeper import client
from rtb.kits.wire import CABLE_IF, kit_link, realtime
from rtb.robots import KITS
from rtb.trial import bed as testbed
from rtb.trial import boxes
from rtb.trial import trial as seal
from rtb.trial.stack import Stack

IP = "172.31.7.2"
SSH = 22  # sshd's own port, which a login's text for a solver doesn't name: `ssh rebot@$ROBOT_HOST`
ROBOTS = sorted(r for r in KITS if realtime(r) is not None)
PASSED = {"success": True, "time_to_success_s": 1.0}


def bed(robot: str, way_out: WayOut, tmp_path: Path) -> seal.Trial:
    """A test bed whose robot is up."""
    episode = seal.Trial(REPO / "cases" / "h1-go.yaml", 0, tmp_path, robot=robot, way_out=way_out,
                         players={"robot": seal.TOOL})
    episode.line = client.TrialLine(episode.tag, episode.ask())  # its trial's, as `__enter__` has it
    episode.stack = Stack(episode.computers, tmp_path, [], line=episode.line)
    episode.sides["robot"].address = IP
    episode.up = episode.running = True
    return episode


@pytest.mark.parametrize("way_out", [WayOut(), WayOut(internet=False), WayOut.of(False, ["host:8000"])],
                         ids=["internet", "none", "reach"])
def test_the_ready_line_gives_each_robots_wire_and_the_tools_container_what_a_solvers_box_has(way_out, tmp_path):
    for robot in ROBOTS:
        episode = bed(robot, way_out, tmp_path)
        ready = testbed.ready_line(episode)
        episode.line.close()  # the next robot's has the machine to itself
        link = kit_link(robot)
        text, there = link.about({}), IP if link.cable is None else link.cable.robot[0]  # on its own wire
        assert ready["robot"] == {"name": robot, "host": there}
        assert ready["wire"], robot
        for name, address in ready["wire"].items():  # "host:port", or the host alone: ROS 2's discovery has no port
            host, _, port = address.partition(":")
            assert host == there, (robot, name, address)
            assert not port or port == str(SSH) or port in re.findall(r"\d+", text), (robot, name, address)
        if robot == "turtlebot3":
            assert "domain 30" in " ".join(ready["wire"]) and "ROS_DOMAIN_ID 30" in text
        side = episode.sides["robot"]
        joins = side.network if link.cable is None else f"container:{side.plug}"
        assert ready["network"] == joins
        assert (ready["internet"], ready["reach"]) == (way_out.internet, [str(r) for r in way_out.reach])
        assert ready["containers"] == {"world": episode.stack.world_name, "robot": episode.stack.robot_name}
        assert ready["ready"] == boxes.BOX_TASKS  # the task channel, as a tool's container finds it
        assert ready["tasks"] == {"socket": boxes.BOX_TASKS, "volume": side.volume, "mount": boxes.BOX_RUN}
        assert ("proxy" in ready) == way_out.proxied  # a proxy when the box reaches anything beyond its robot

        attach = shlex.split(ready["attach"])
        assert attach[:3] == ["docker", "run", "--rm"] and attach[-1] == seal.IMAGES["agent"]
        options = dict(attach[i + 1].partition("=")[::2] for i, a in enumerate(attach) if a == "-e")
        proxied = {"HTTPS_PROXY": "http://proxy:8888", "HTTP_PROXY": "http://proxy:8888",
                   "NO_PROXY": f"{there},localhost,127.0.0.1"} if "proxy" in ready else {}
        wired = {} if link.cable is None else {"ROBOT_INTERFACE": CABLE_IF}
        assert options == {"ROBOT_HOST": there, "RTB_TASKS": boxes.BOX_TASKS, **wired, **proxied}
        assert attach[attach.index("--network") + 1] == joins
        assert f"type=volume,source={side.volume},target={boxes.BOX_RUN}" in attach
        # by its labels it is the trial's box: the keeper places it, and removes it with the episode
        assert {f"robotaskbench.trial={episode.tag}", "robotaskbench.part=box"} <= set(attach)
        assert attach[attach.index("--cpus") + 1] == f"{MOST_CPUS:g}"  # a box's cap
        assert attach[attach.index("--memory") + 1] == f"{MOST_MEMORY_GB * 1024:.0f}m"


def serve(out: Path, case: str = "tests/fixtures/c01.yaml", conditions: dict | None = None) -> int:
    """`rtb up` of a file whose one trial is the TurtleBot3 in `case`, with no internet: its code. The default case has
    its camera off, so no scene is built."""
    bench = out.parent / "bed.yaml"
    bench.write_text(json.dumps({"name": "bed", "robots": ["turtlebot3"], "trials": [{"case": case, "seeds": [0]}],
                                 **({"conditions": conditions} if conditions else {})}), encoding="utf-8")
    return up.command(bench, internet=False, out=out)


def said(capsys) -> dict:
    """The record that the test bed printed."""
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_a_world_that_stops_with_no_result_ends_the_test_bed_with_its_log_in_the_record(tmp_path, monkeypatch, capsys):
    out = tmp_path / "run"
    Daemon(monkeypatch, out, dies=True)
    monkeypatch.setattr(testbed, "RESULT_WAIT_S", 0.0)
    code, record = serve(out), said(capsys)
    assert code == 2 and not record["valid"] and record["testbed"], record
    assert record["problems"] == ["the world ended with no result: the world's last words"], record
    kept = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert kept["problems"] == record["problems"]
    assert kept["world_ended"] == {"exit_code": 1, "oom_killed": False, "told": None}, kept


@pytest.mark.parametrize(("ran", "failure"), [
    ({"plant": {"camera": {"error": "RuntimeError('the EGL context was lost')", "error_t": 4.2}}}, "camera_failed"),
    ({"plant": {"gate": {"void": None}, "camera": {"hz": 5.0, "seconds": [[0, 5, 5, 9.0, 0], [2, 5, 5, 9.0, 0]]}}},
     "camera_late"),
    ({"clock": {"mode": "realtime", "lag_flagged": True, "max_lag_t": 3.0}}, "world_lag")])
def test_a_test_beds_run_is_void_by_whatever_voids_a_scored_run(tmp_path, monkeypatch, capsys, ran, failure):
    """It is where a tool is tried before it is scored."""
    out = tmp_path / "run"
    Daemon(monkeypatch, out, result={**PASSED, **ran})
    code, record = serve(out), said(capsys)
    assert code == 2 and not record["valid"] and len(record["problems"]) == 1, record
    assert record["problems"][0].startswith("the run is void: ") and f'"{failure}"' in record["problems"][0], record


@pytest.mark.parametrize("answer", ["", "false\nError response from daemon: deadline exceeded", "False 2 false"])
def test_only_dockers_definite_word_that_the_world_stopped_ends_the_wait_for_a_result(tmp_path, monkeypatch, capsys,
                                                                                      answer):
    out = tmp_path / "run"
    monkeypatch.setattr(seal, "RESULT_LOOK_S", 0.2)
    docker = Daemon(monkeypatch, out, result=PASSED, result_s=1.0)

    def asked(*args, **how) -> str:
        served = args[0] == "inspect" and "{{.State." in args[2] and (out / "world" / seal.READY).exists()
        return answer if served else docker(*args, **how)

    monkeypatch.setattr(docker_cli, "docker", asked)
    code, record = serve(out), said(capsys)
    assert code == 0 and record["valid"] and record["success"], record


# ----------------------------------------------------------------------------------------------------------- a signal
def test_signals_in_a_teardown_cut_none_of_it_short(tmp_path, monkeypatch, capsys):
    """The episode ended by itself, and signals come in the teardown's first step and as the keeper removes the stack's
    things and then the rest. All of it goes, and the test bed ends as it would have."""
    out = tmp_path / "run"
    docker = Daemon(monkeypatch, out, result=PASSED)
    sent = []

    def interrupt(number: int) -> None:
        sent.append(number)
        os.kill(os.getpid(), number)

    monkeypatch.setattr(seal.Trial, "_end_programs", lambda self: interrupt(signal.SIGINT))
    docker.on_remove = lambda only: interrupt(signal.SIGTERM if only is None else signal.SIGINT)
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    code = serve(out)
    told = capsys.readouterr()
    record = json.loads(told.out.strip().splitlines()[-1])
    assert sent == [signal.SIGINT, signal.SIGINT, signal.SIGTERM]
    assert code == 0 and record["valid"] and record["success"], told
    assert docker.kinds == {}
    assert {name.split("-")[1] for name in docker.removed} >= {"world", "robot", "rt", "box", "seal"}
    assert "SIGINT: the episode's teardown is under way and runs to its end first" in told.err, told.err
    assert {number: signal.getsignal(number) for number in before} == before  # the owner's handlers given back
    states = [move["state"] for move in lifeline.read(out)]
    assert states == ["admitted", "booting", "running", "judged", "gone"], states


def test_an_episodes_error_is_the_one_said_though_a_signal_came_in_the_teardown_it_began(tmp_path, monkeypatch, capsys):
    def no_look(trial, names):
        raise OSError("Docker went away")

    docker = Daemon(monkeypatch, tmp_path / "run", result=PASSED)
    docker.on_remove = lambda only: os.kill(os.getpid(), signal.SIGINT)
    KeeperHere.active.disk = no_look
    with pytest.raises(RuntimeError, match="the trial's watch failed"):
        serve(tmp_path / "run")
    assert "interrupted" not in capsys.readouterr().out and docker.removed and docker.kinds == {}


def test_a_ctrl_c_as_a_failed_boot_is_removed_ends_the_test_bed_with_nothing_left(tmp_path, monkeypatch, capsys):
    """The boot is not tried again."""
    docker = Daemon(monkeypatch, tmp_path / "run", boots_failing=1)
    sent = []

    def interrupt(only) -> None:
        if only is not None and not sent:  # the failed boot's stack
            sent.append(only)
            os.kill(os.getpid(), signal.SIGINT)

    docker.on_remove = interrupt
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.6)
    code = serve(tmp_path / "run")
    assert sent and len(docker.worlds) == 1 and docker.kinds == {}
    assert code == 130
    assert capsys.readouterr().out.strip().splitlines()[-1] == "interrupted: nothing of the episode is left"


def test_a_test_bed_is_only_for_a_robot_with_a_container_of_its_own(tmp_path) -> None:
    with pytest.raises(ValueError, match="its own container"):
        seal.Trial(REPO / "cases" / "h1-go.yaml", 0, tmp_path, robot="holybro_x500", players={"robot": "tool"})
