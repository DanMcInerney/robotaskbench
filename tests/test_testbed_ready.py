"""The test bed's ready line (rtb/trial/bed.py) against what each robot's kit declares of its own wire and what a sealed
agent's container is given, with no container: the line is what a tool's author reads to attach one, so it must say what
the kit says. The ports are those the kit's text for the solver names (`kits.wire.about`), the address the robot's own, and
the attach command's settings the sealed agent's (its address, bridge, proxy and compute budget). The test bed itself, end
to end, is tests/test_testbed.py's."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from rtb.core.world import REPO
from rtb.box.network import WayOut
from rtb.hosts import docker_cli
from rtb.box.share import MOST_CPUS, MOST_MEMORY_GB
from rtb.trial.stack import Stack
from rtb.keeper import client
from rtb.kits import KITS
from rtb.kits.wire import about, realtime
from rtb.trial import bed as testbed
from rtb.trial import trial as seal

IP = "172.31.7.2"
SSH = 22  # sshd's own port, which the Pupper's text for a solver doesn't name: `ssh pi@$ROBOT_HOST`
ROBOTS = sorted(r for r in KITS if realtime(r) is not None)


def bed(robot: str, way_out: WayOut, tmp_path: Path) -> seal.Trial:
    """A test bed that has not started: its names, its robot's address and its life as the trial sets them once the
    robot is up."""
    episode = seal.Trial(REPO / "cases" / "h1-go.yaml", 0, tmp_path, robot=robot, way_out=way_out,
                         players={"robot": seal.TOOL})
    episode.line = client.TrialLine(episode.tag, episode.ask())  # its trial's, as `__enter__` has it
    episode.up = seal.Booted(Stack(episode.realtime, tmp_path, [], line=episode.line), {"robot": IP})
    episode.life.state = seal.L.Running()
    return episode


@pytest.mark.contract
@pytest.mark.parametrize("way_out", [WayOut(), WayOut(internet=False), WayOut.of(False, ["host:8000"])],
                         ids=["internet", "none", "reach"])
def test_the_ready_line_gives_each_robots_wire_as_its_kit_declares_it_and_the_tools_container_what_a_solvers_box_has(
        way_out, tmp_path):
    for robot in ROBOTS:
        episode = bed(robot, way_out, tmp_path)
        ready = testbed.ready_line(episode)
        episode.line.close()  # the next robot's has the machine to itself
        text = about(robot, {})
        assert ready["robot"] == {"name": robot, "host": IP}
        assert ready["wire"], robot  # a kit with no address to give is the line's gap (the Microduck's had none)
        for name, address in ready["wire"].items():  # "host:port", or the host alone: ROS 2's discovery has no port
            host, _, port = address.partition(":")
            assert host == IP, (robot, name, address)
            assert not port or port == str(SSH) or port in re.findall(r"\d+", text), (robot, name, address)
        if robot == "turtlebot3":
            assert "domain 30" in " ".join(ready["wire"]) and "ROS_DOMAIN_ID 30" in text
        assert ready["network"] == episode.networks["robot"]
        assert (ready["internet"], ready["reach"]) == (way_out.internet, [str(r) for r in way_out.reach])
        assert ready["containers"] == {"world": episode.stack.world_name, "robot": episode.stack.robot_name}
        assert ready["ready"] == seal.BOX_TASKS  # the task channel, as a tool's container finds it
        assert ready["tasks"] == {"socket": seal.BOX_TASKS, "volume": episode.box_volumes["robot"], "mount": seal.BOX_RUN}
        assert "watch" not in ready and "bridge" not in ready  # RTB serves no page, and no bridge, of its own
        assert ("proxy" in ready) == way_out.proxied  # a proxy when the box reaches anything beyond its robot

        attach = shlex.split(ready["attach"])
        assert attach[:3] == ["docker", "run", "--rm"] and attach[-1] == episode.images["robot"]
        options = dict(attach[i + 1].partition("=")[::2] for i, a in enumerate(attach) if a == "-e")
        proxied = {"HTTPS_PROXY": "http://proxy:8888", "HTTP_PROXY": "http://proxy:8888",
                   "NO_PROXY": f"{IP},localhost,127.0.0.1"} if "proxy" in ready else {}
        assert options == {"ROBOT_HOST": IP, "RTB_TASKS": seal.BOX_TASKS, **proxied}
        assert attach[attach.index("--network") + 1] == episode.networks["robot"]
        assert f"type=volume,source={episode.box_volumes["robot"]},target={seal.BOX_RUN}" in attach
        # it is the trial's solver's box, by its labels: how the keeper places it, and removes it with the episode
        assert {f"robotaskbench.trial={episode.tag}", "robotaskbench.part=box"} <= set(attach)
        assert attach[attach.index("--cpus") + 1] == f"{MOST_CPUS:g}"  # a box's cap
        assert attach[attach.index("--memory") + 1] == f"{MOST_MEMORY_GB * 1024:.0f}m"


REMOVED = "the keeper removed"  # in a recorded test bed's commands: (REMOVED, the trial, each name removed)


def removed(calls: list) -> set[str]:
    """Everything the test's keeper removed for a recorded test bed, by name."""
    return {name for args in calls if args[0] == REMOVED for name in args[2:]}


def recorded_test_bed(out: Path, monkeypatch, *, result: dict | None, on=None, running=None,
                      result_after_s: float = 0.3, on_remove=None) -> list:
    """`rtb up` of the TurtleBot3 (no login, and its camera off, as `serve` below runs it: the seal's `camera=False`)
    about to run with Docker a recorder, whose commands it returns: the world holds its ready line until the seal's
    mark, as the world's process (`python -m rtb.trial`) under `HOLD` does, says it is ready, and then
    writes `result` (`result_after_s` later) and runs on, lingering, or with none stops at once. `on(args)` is called with
    each command first; `running()`, if given, is Docker's answer to whether the world runs. What the test's keeper
    is asked to remove is among the commands (`REMOVED`, `removed`): everything that carries the trial's label, or
    those of them asked for by name, `on_remove(only)` called first."""
    from types import SimpleNamespace

    from keeper_standin import KeeperHere
    import json
    import threading
    import time

    from rtb.core.ending import Telling
    from rtb.hosts.realtime import AGENT_SET
    from rtb.trial import stack as container

    calls = []

    def world_starts(args: tuple) -> None:
        deadline = time.monotonic() + 20
        while not (out / AGENT_SET).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        Telling(out).ready({"ready": seal.REALTIME_ENDPOINT, "tasks": f"{seal.WORLD_BOX}/{seal.TASKS}"})
        if result is not None:
            time.sleep(result_after_s)
            (out / "world").mkdir(exist_ok=True)
            (out / "world" / "result.json").write_text(json.dumps(result), encoding="utf-8")

    def docker(*args, check=True, stderr=False, timeout=None):
        calls.append(args)
        if on is not None:
            on(args)
        if args[0] == "run" and "-d" in args and any(a.startswith("rtb-world-") for a in args[:4]):
            threading.Thread(target=world_starts, args=(args,), daemon=True).start()
        if args[0] == "run" and "-d" in args:
            return "f" * 64
        if args[:3] == ("inspect", "-f", docker_cli.STATE):  # up until it said it was ready, then gone if no result
            said = (out / "world" / seal.READY).exists()
            if running is not None and said:
                return running()
            return "false 1 false" if said and result is None else "true 0 false"
        if args[0] == "inspect" and "IPAddress" in args[2]:
            return IP
        if args[0] == "inspect" and "MacAddress" in args[2]:
            return "02:42:0a:00:00:07"
        if args[0] == "exec" and "grep" in " ".join(args):
            return f"{seal.NET_DEVICES}/eth0/address"
        if args[0] == "exec" and args[2:] == ("df", "-Pk", "/"):
            return "Filesystem 1024-blocks Used Available Capacity Mounted on\noverlay 1 1 524288000 5% /"
        if args[0] == "logs":
            return "the world's last words"
        return ""

    def keeper_removes(trial: str, only: list[str] | None) -> tuple[list[str], list[str]]:
        if on_remove is not None:
            on_remove(only)
        made = [args[args.index("--name") + 1] if args[0] == "run" else args[-1] for args in calls
                if f"robotaskbench.trial={trial}" in args and (
                    (args[0] == "run" and "--name" in args) or args[:2] in (("volume", "create"), ("network", "create")))]
        gone = [name for name in made if only is None or name in only]
        calls.append((REMOVED, trial, *gone))
        return gone, []

    KeeperHere.active.docker = SimpleNamespace(keeper_removes=keeper_removes)
    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(seal, "build", lambda *a, **k: None)
    monkeypatch.setattr(container, "_windows", lambda: False)
    return calls


def serve(out: Path, case: str = "tests/fixtures/c01.yaml", conditions: dict | None = None) -> int:
    """`rtb up` of a file whose one trial is the TurtleBot3 in `case`, with no internet: its code. The default case,
    tests/fixtures/c01.yaml, switches the camera off (a swapped-in robot keeps the option): with a camera the trial
    builds the world's render scene and probes the GPU on this host before the recorded Docker is asked anything, and
    these tests are about none of that. The case is a committed file because a trial names its case to the world's
    image, which holds the repository's files alone."""
    import json

    from rtb.bench import up

    bench = out.parent / "bed.yaml"
    bench.write_text(json.dumps({"name": "bed", "robots": ["turtlebot3"], "trials": [{"case": case, "seeds": [0]}],
                                 **({"conditions": conditions} if conditions else {})}), encoding="utf-8")
    return up.command(bench, internet=False, out=out)


def test_a_world_that_stops_with_no_result_ends_the_test_bed_with_its_log_in_the_record(tmp_path, monkeypatch, capsys):
    """The world says it is ready and then stops without writing its result. The test bed ends with an invalid record
    whose problem is the end of the world's log, and exits 2: nothing was judged (rtb/exits.py)."""
    import json

    out = tmp_path / "run"
    recorded_test_bed(out, monkeypatch, result=None)
    monkeypatch.setattr(testbed, "RESULT_WAIT_S", 0.0)
    code = serve(out)
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 2 and not record["valid"] and record["testbed"], record
    assert record["problems"] == ["the world ended with no result: the world's last words"], record
    kept = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert kept["problems"] == record["problems"]
    assert kept["world_ended"] == {"exit_code": 1, "oom_killed": False, "told": None}, kept  # it said nothing of it


@pytest.mark.parametrize(("ran", "failure"), [
    ({"plant": {"camera": {"error": "RuntimeError('the EGL context was lost')", "error_t": 4.2}}}, "camera_failed"),
    ({"plant": {"gate": {"void": None}, "camera": {"hz": 5.0, "seconds": [[0, 5, 5, 9.0, 0], [2, 5, 5, 9.0, 0]]}}},
     "camera_late"),
    ({"clock": {"mode": "realtime", "lag_flagged": True, "max_lag_t": 3.0}}, "world_lag")])
def test_a_test_beds_run_is_void_by_whatever_voids_a_scored_run(tmp_path, monkeypatch, capsys, ran, failure):
    """The test bed is where a tool is tried before it is scored: a run whose camera stopped, or fell behind, or whose
    world lagged with no gate to judge it, is invalid by name there too, and exits 2. Until 30 November 2026 the test
    bed had a rule of its own, the seal's void or the gate's, and called each of these a run that counts."""
    import json

    out = tmp_path / "run"
    recorded_test_bed(out, monkeypatch, result={"success": True, "time_to_success_s": 5.0, **ran})
    code = serve(out)
    record = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 2 and not record["valid"] and len(record["problems"]) == 1, record
    assert record["problems"][0].startswith("the run is void: ") and f'"{failure}"' in record["problems"][0], record


def test_signals_in_the_teardown_of_an_episode_that_ended_by_itself_cut_none_of_it_short(tmp_path, monkeypatch, capsys):
    """The episode ends by itself (its result in), and as the teardown has the keeper remove the stack's containers a
    SIGINT comes, as a caller's on seeing the run over, and as it removes the rest of the episode's a SIGTERM: the teardown runs every step
    to its end all the same (on main, the first left the cutter, the proxy and the network, found running for days on
    the development machines, 23 November 2026), says first how long it may take, and the test bed ends as it would have, its
    record printed, 0."""
    import json
    import os
    import signal

    out = tmp_path / "run"
    sent = []

    def on_remove(only) -> None:
        if only is not None and not sent:  # the stack's own: its world, its robot, their volumes
            sent.append(signal.SIGINT)
            os.kill(os.getpid(), signal.SIGINT)
        elif only is None and len(sent) == 1:  # the rest of the episode's: its cutter, its bridge, its network
            sent.append(signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGTERM)

    calls = recorded_test_bed(out, monkeypatch, result={"success": True, "time_to_success_s": 1.0}, on_remove=on_remove)
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    code = serve(out)
    said = capsys.readouterr()
    record = json.loads(said.out.strip().splitlines()[-1])
    assert sent == [signal.SIGINT, signal.SIGTERM]
    assert code == 0 and record["valid"] and record["success"], said
    gone = removed(calls)
    seal_tag = next(name.rsplit("-", 1)[1] for name in gone if name.startswith("rtb-seal-"))
    stack_tag = next(name.rsplit("-", 1)[1] for name in gone if name.startswith("rtb-world-"))
    assert {f"rtb-world-{stack_tag}", f"rtb-robot-{stack_tag}", f"rtb-rt-{stack_tag}", f"rtb-box-{seal_tag}",
            f"rtb-seal-{seal_tag}"} <= gone, gone
    assert "this may take up to" in said.err, said.err
    assert {number: signal.getsignal(number) for number in before} == before  # the owner's handlers given back


@pytest.mark.parametrize("answer", ["", "false\nError response from daemon: context deadline exceeded", "False 2 false"])
def test_an_inspect_that_fails_or_says_nothing_definite_does_not_end_the_wait_for_a_result(tmp_path, monkeypatch, capsys,
                                                                                         answer):
    """`Seal.result` stops waiting for a world's result only on Docker's definite word that it stopped: "false", or that
    it has no such container (test_gate_blind_spots.py's world removed under its trial). An inspect that fails (nothing
    on stdout: `_docker`'s check is off), or says anything else, is a world that runs, as it was before the wait asked
    (on the branch's first take, any such answer ended the wait, and the run had no result). The world here writes its
    result after the wait has asked twice."""
    import json

    out = tmp_path / "run"
    monkeypatch.setattr(seal, "RESULT_LOOK_S", 0.2)  # it asks every 0.2 s, not every 2
    recorded_test_bed(out, monkeypatch, result={"success": True, "time_to_success_s": 1.0}, running=lambda: answer,
                      result_after_s=1.0)
    code = serve(out)
    said = capsys.readouterr()
    record = json.loads(said.out.strip().splitlines()[-1])
    assert code == 0 and record["valid"] and record["success"], said


def test_a_signal_as_the_teardown_begins_cuts_none_of_it_short(tmp_path, monkeypatch, capsys):
    """The shield is the teardown's first statement (`Seal.__exit__`, `Stack.stop`): a SIGINT as the teardown works out
    how long it may take, its first step once the shield is up, waits for it. Before, the episode was marked left and the
    bound read before the shield: a signal there (a window 57 to 105 us wide) left everything, and the test bed exited 0
    with its record valid."""
    import json
    import os
    import signal

    out = tmp_path / "run"
    calls = recorded_test_bed(out, monkeypatch, result={"success": True, "time_to_success_s": 1.0})
    bound = seal.Trial.teardown_bound_s

    def interrupted(self) -> float:
        os.kill(os.getpid(), signal.SIGINT)
        return bound(self)

    monkeypatch.setattr(seal.Trial, "teardown_bound_s", interrupted)
    code = serve(out)
    said = capsys.readouterr()
    record = json.loads(said.out.strip().splitlines()[-1])
    assert code == 0 and record["valid"], said
    gone = {name.split("-")[1] for name in removed(calls)}  # each kind of thing the episode made
    assert {"world", "robot", "rt", "box", "seal"} <= gone, said.err


def test_an_episodes_error_is_the_one_said_though_a_signal_came_in_the_teardown_it_began(tmp_path, monkeypatch, capsys):
    """The watch over the disk fails, so the result can't be judged, and the teardown that error begins takes a SIGINT
    as it removes the seal's own containers: the test bed raises the error. On main the signal, raised at the teardown's
    end in the error's place, made it say "interrupted" and exit 130, and the error was printed by no one."""
    import os
    import signal

    out = tmp_path / "run"

    from keeper_standin import KeeperHere

    def no_look(trial, names):
        raise OSError("Docker went away")

    def on_remove(only) -> None:
        os.kill(os.getpid(), signal.SIGINT)

    calls = recorded_test_bed(out, monkeypatch, result={"success": True, "time_to_success_s": 1.0},
                              on_remove=on_remove)
    KeeperHere.active.disk = no_look
    with pytest.raises(RuntimeError, match="the trial's watch failed"):
        serve(out)
    assert "interrupted" not in capsys.readouterr().out
    assert any(name.startswith("rtb-seal-") for name in removed(calls))  # the teardown ran to its end


def test_a_ctrl_c_as_a_failed_first_boot_is_removed_ends_the_test_bed_interrupted_with_nothing_left(tmp_path, monkeypatch,
                                                                                                   capsys):
    """The first boot ends by `BootFailed` (it is to be tried again), and a SIGINT comes as its containers are removed:
    the test bed says "interrupted" and exits 130, nothing of the episode left. On the branch's first take it raised the
    `BootFailed` the boot's teardown was handling, as though an error of the episode had begun the teardown."""
    import os
    import signal

    from test_seal_verdict import _Daemon, _real_time_room

    out = tmp_path / "run"
    sent = []

    class Daemon(_Daemon):
        def keeper_removes(self, trial, only):
            if only is not None and not sent:  # the failed boot's stack, as the keeper removes its containers
                sent.append(only)
                os.kill(os.getpid(), signal.SIGINT)
            return super().keeper_removes(trial, only)

    docker = Daemon(out, boots_failing=1)
    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(seal, "build", lambda *a, **k: None)
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.6)
    _real_time_room(monkeypatch)
    code = serve(out)
    assert sent and len(docker.worlds) == 1  # the signal came in the first boot's teardown, and no boot followed
    assert code == 130 and capsys.readouterr().out.strip().splitlines()[-1] == "interrupted: nothing of the episode is left"
    assert docker.left() == {}, docker.left()


def test_a_test_bed_is_only_for_a_robot_with_a_container_of_its_own(tmp_path) -> None:
    with pytest.raises(ValueError, match="its own container"):
        seal.Trial(REPO / "cases" / "h1-go.yaml", 0, tmp_path, robot="crazyflie", players={"robot": "tool"})
