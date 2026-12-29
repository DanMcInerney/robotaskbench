"""How a trial judges what happened around it, with Docker a stand-in: the cut's delay, what its containers wrote, and a
boot or a setup that failed. A solver's own failure is scored, the machine's is a void."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from daemon import Daemon, after
from keeper_standin import KeeperHere

from rtb.box.network import WayOut
from rtb.box.share import Share
from rtb.box.solver import Solver
from rtb.core.voids import void_of
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.hosts.realtime import AGENT_SET
from rtb.hosts.realtime.asks import DISK_CAP
from rtb.hosts.room import NoAnswer
from rtb.keeper import client
from rtb.trial import trial as seal
from rtb.trial import watch as watching
from rtb.trial import wiring
from rtb.trial.classify import classify

CASE = REPO / "tests" / "fixtures" / "w01.yaml"
ROBOT, AGENT, WORLD = "rtb-robot-test", "rtb-agent-test", "rtb-world-test"
OFFLINE = WayOut(internet=False)


class _Disk:
    """The keeper's look at the trial's disk: each container's own writes (`sizes`), what is free on Docker's disk, and
    the containers whose files Docker can't count (`uncountable`). `looks` is when each began and whom it asked of, and
    `calls` are Docker's own commands."""

    def __init__(self, sizes=None, *, free: int = 500 * 2**30, uncountable=()):
        self.sizes, self.free, self.uncountable = {ROBOT: 10, AGENT: 10, **(sizes or {})}, free, set(uncountable)
        self.broken, self.calls, self.looks = False, [], []

    def __call__(self, *args, check=True, stderr=False, timeout=None):
        self.calls.append(args)
        return ""

    def look(self, trial: str, names: list[str]) -> dict:
        came = time.monotonic()
        try:
            if self.broken or WORLD in self.uncountable:  # no solver writes to the world's: the fault is Docker's
                raise RuntimeError("no container's writes were counted")
            return {"free": self.free, "sizes": {n: self.sizes[n] for n in names if n not in self.uncountable},
                    "uncounted": [n for n in names if n in self.uncountable]}
        finally:
            self.looks.append((came, tuple(names)))

    def killed(self) -> list:
        return [args[1] for args in self.calls if args[0] == "kill"]


def _watched(episode: seal.Trial, look) -> None:
    """The trial's line to the test's keeper, as `__enter__` leaves it. The trial before it has left."""
    keeper = KeeperHere.active
    for earlier in getattr(keeper, "lines", ()):
        earlier.close()
    keeper.disk = look
    episode.line = client.TrialLine(episode.tag, episode.ask())
    keeper.lines = [episode.line]


def _episode(out: Path, monkeypatch, disk: _Disk | None = None, *, cut_s: float | None = 1000.0,
             done_s: float | None = 1000.04, how: str = "down", login: str | None = None,
             drive_free: int | None = None) -> seal.Trial:
    """A LeKiwi's trial once its world has written its result: the world's mark of the cut and the cutter's word, on the
    machine's boot clock, a `login` on its robot if given, and what is free on Windows' own drive."""
    disk = disk or _Disk()
    monkeypatch.setattr(docker_cli, "docker", disk)
    monkeypatch.setattr(docker_cli, "desktop_drive_free", lambda: drive_free)
    monkeypatch.setattr(wiring, "CUT_GONE_S", 0.5)
    episode = seal.Trial(CASE, 0, out, robot="lekiwi", way_out=OFFLINE, camera=False)
    side = episode.sides["robot"]
    side.kit = replace(side.kit, login=login)
    (out / "world").mkdir(parents=True)
    episode.stack = SimpleNamespace(robot_name=ROBOT, robot_names={"robot": ROBOT}, world_name=WORLD, tag="0b0b0b0b")
    side.address, side.box, side.started = "10.0.0.7", AGENT, True
    _watched(episode, disk.look)
    (out / "world" / "result.json").write_text(json.dumps({"success": False, "client_connected": True}))
    if cut_s is not None:
        (out / "cut").write_text(f"{cut_s:.3f}\n")
    if done_s is not None:
        (out / seal.CUT_DONE).write_text(f"{done_s:.2f} {how}\n")
    episode._watch.start()
    episode.up = episode.running = True
    return episode


def _judged(episode: seal.Trial) -> dict:
    try:
        return episode.result(wait_s=0.0)
    finally:
        episode._watch.end()


def _classified(result: dict) -> dict:
    record = {"problems": [], "notes": []}
    classify(record, result, "", "")
    return record


# -------------------------------------------------------------------------------------------------------------- the cut
@pytest.mark.parametrize("cut_s, done_s, how, delay, why", [
    (1000.0, 1000.04, "down", 0.05, None),  # the cutter's clock gives hundredths: 1000.05 at the latest
    (1000.005, 1000.0, "down", 0.005, None),  # in the same hundredth, and not before the mark
    (1000.0, 1000.04, "gone", 0.05, None),  # the interface went with its container, so nothing of it is on the network
    (1000.0, 1000.0 + wiring.CUT_WAIT_S, "down", 1.01, "the cut took 1.01 s"),
    (1000.0, None, "down", None, "the cutter hadn't cut"),
    (1000.0, 1000.04, "failed", 0.05, "couldn't take the box's interface"),
])
def test_a_cut_too_slow_or_never_heard_from_voids_the_trial(tmp_path, monkeypatch, cut_s, done_s, how, delay, why):
    result = _judged(_episode(tmp_path / "run", monkeypatch, cut_s=cut_s, done_s=done_s, how=how))
    assert result["cut_delay_s"] == delay, result
    if why is None:
        assert "void" not in result and _classified(result)["valid"]
        assert json.loads((tmp_path / "run" / "machine" / "cut.json").read_text()) == {"delay_s": delay, "how": how}
    else:
        assert result["void"]["failure"] == "cut_missed" and why in result["void"]["why"], result
        assert _classified(result)["problems"] == [f"void, cut_missed: {result['void']['why']}"]


def test_a_world_that_never_marked_its_cut_is_not_judged(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="no cut marked"):
        _judged(_episode(tmp_path / "run", monkeypatch, cut_s=None, done_s=None))


def test_a_half_written_word_of_the_cutters_is_not_yet_its_word(tmp_path):
    for half in ("1000.04", "1000.04 go", ""):
        (tmp_path / "half").write_text(half)
        assert wiring.cut_done(tmp_path / "half") is None


def test_the_cut_is_of_the_agents_one_interface_on_the_robots_network(monkeypatch):
    """Found by the hardware address Docker gave it there. With none or two, no cutter is started."""
    found, mac = ["/sys/class/net/eth1/address\n"], "02:42:ac:12:00:03"
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **how: found[0] if args[0] == "exec" else f"172.18.0.3 {mac}")
    assert wiring.interface_on(AGENT, "rtb-net") == "eth1"
    for found[0] in ("", "/sys/class/net/eth0/address\n/sys/class/net/eth1/address\n", "Error: No such container: x"):
        with pytest.raises(RuntimeError, match="hasn't one interface with its address"):
            wiring.interface_on(AGENT, "rtb-net")


def test_the_cutter_waits_in_the_agents_network_before_the_world_may_be_ready(tmp_path, monkeypatch):
    docker = Daemon(monkeypatch, tmp_path)
    episode = seal.Trial(CASE, 0, tmp_path, robot="lekiwi", way_out=OFFLINE)
    episode.stack = SimpleNamespace(robot_name=ROBOT, robot_names={"robot": ROBOT}, tag="0b0b0b0b")
    _watched(episode, _Disk().look)
    episode._set_up_realtime()
    episode._watch.end()
    side = episode.sides["robot"]
    agent, cutter = docker.runs()[side.box], docker.runs()[side.cutter]
    assert after(cutter, "--network") == f"container:{side.box}" and f"{wiring.CUT_IF}=eth0" in cutter, cutter
    assert (tmp_path / AGENT_SET).exists()
    cpus = after(agent, "--cpuset-cpus")  # off the worlds' cores and those that take a GPU's interrupts
    assert not {0, 12} & {int(c) for part in cpus.split(",") for c in part.split("-")}, cpus


def test_an_unfenced_proxy_is_not_kept_for_the_next_boot(tmp_path, monkeypatch):
    """A boot tried again starts and fences the proxy again: a solver never has one that reaches the whole network."""
    Daemon(monkeypatch, tmp_path, fails=lambda args: "iptables" in args[-1])
    episode = seal.Trial(CASE, 0, tmp_path, robot="lekiwi", way_out=WayOut())
    _watched(episode, _Disk().look)
    with pytest.raises(subprocess.CalledProcessError):
        episode._start_proxies()
    docker = Daemon(monkeypatch, tmp_path)
    episode._start_proxies()
    episode._start_proxies()  # and one that is fenced is kept
    assert sum("iptables" in args[-1] for args in docker.calls) == 1


# ------------------------------------------------------------------------------------------------------------- the disk
PAST, SHORT = 1 + Share().disk_bytes, 2**30


@pytest.mark.parametrize("disk, more, failure, of, scored, why", [
    ({"sizes": {AGENT: PAST}}, {}, "disk_cap", "agent", True, "wrote 10.00 GiB of its own, past the 10 GiB it may"),
    ({"sizes": {AGENT: PAST}, "free": SHORT}, {}, "disk_cap", "agent", True, "past the 10 GiB"),
    ({"uncountable": {AGENT}}, {}, "disk_cap", "agent", True, "more files of its own than Docker could count"),
    ({"sizes": {ROBOT: DISK_CAP + 1}}, {"login": "/home/pi/.rtb-login"}, "disk_cap", "robot", True, "past the"),
    ({"uncountable": {ROBOT}}, {"login": "/home/pi/.rtb-login"}, "disk_cap", "robot", True, "more files"),
    ({"sizes": {ROBOT: DISK_CAP + 1}}, {}, "disk_cap", "robot", False, "past the"),  # its own programs wrote them
    ({"uncountable": {ROBOT}}, {}, "disk_cap", "robot", False, "more files"),
    ({"free": SHORT}, {}, "host_disk_short", None, False, ""),
    ({}, {"drive_free": SHORT}, "host_disk_short", None, False, ""),  # Windows' drive that Docker's disk grows on
])
def test_a_solver_that_fills_its_disk_fails_and_a_machine_short_of_it_voids(tmp_path, monkeypatch, disk, more,
                                                                            failure, of, scored, why):
    """The agent's writes are the solver's, and so are a robot's that a solver logs in to. The container past its cap is
    stopped."""
    docker = _Disk(**disk)
    result = _judged(_episode(tmp_path / "run", monkeypatch, docker, **more))
    record = _classified(result)
    if scored:
        (found,) = result["scored"]
        assert "void" not in result and record["valid"] and f"{failure}: {found['why']}" in record["notes"], record
    else:
        found = result["void"]
        assert result["scored"] == [] and record["problems"] == [f"void, {failure}: {found['why']}"], record
    assert (found["failure"], found.get("container")) == (failure, of) and why in found["why"], found
    assert docker.killed() == [{"robot": ROBOT}.get(of, AGENT)]


def test_a_write_at_the_trials_end_is_judged(tmp_path, monkeypatch):
    """The result waits for a look at the disk that began after it, and once returned nothing changes it."""
    monkeypatch.setattr(watching, "DISK_LOOK_S", 3600.0)  # the watch's own next look would come long after
    docker = _Disk()
    episode = _episode(tmp_path / "run", monkeypatch, docker)
    while not docker.looks:
        time.sleep(0.01)
    docker.sizes[AGENT] = PAST
    result = _judged(episode)
    assert [s["failure"] for s in result["scored"]] == ["disk_cap"] and "void" not in result
    docker.free = SHORT
    episode._watch._thread.join(10.0)
    assert not episode._watch._thread.is_alive() and episode.result(wait_s=0.0) is result and "void" not in result


@pytest.mark.parametrize("fault", [{"broken": True}, {"uncountable": {AGENT, WORLD}}])
def test_a_watch_that_failed_makes_the_trial_unjudged_and_so_a_void(tmp_path, monkeypatch, fault):
    """The world's own result is kept as it was."""
    docker = _Disk()
    episode = _episode(tmp_path / "run", monkeypatch, docker)
    while not docker.looks:
        time.sleep(0.01)
    vars(docker).update(fault)
    with pytest.raises(seal.Unjudged, match="the trial's watch failed") as failed:
        _judged(episode)
    assert failed.value.as_result()["void"]["failure"] == "unjudged" and docker.killed() == []
    assert failed.value.result == {"success": False, "client_connected": True}


def test_a_solvers_failure_found_before_the_judging_failed_still_counts():
    """A solver can't leave a failure by way of RTB's own. A void found before stands above it."""
    over, gone = {"failure": "disk_cap", "why": "past its cap"}, {"failure": "host_disk_short", "why": "Docker's disk"}

    def left(void, scored) -> tuple:
        kept = seal.Unjudged(OSError("no word from Docker"), {"success": True}, void, scored).as_result()
        return kept["success"], kept["scored"], kept.get("void", {}).get("failure")

    assert left(None, [over]) == (True, [over], None)
    assert left(gone, [over]) == (True, [over], "host_disk_short")
    assert left(None, []) == (True, [], "unjudged")


def test_a_boot_tried_again_forgets_the_void_of_the_boot_before(tmp_path, monkeypatch):
    """Else a solver is started and paid for on a run that is void already."""
    docker = _Disk(free=SHORT)
    episode = _episode(tmp_path / "run", monkeypatch, docker)
    episode._watch._thread.join(10.0)
    assert episode._watch.void["failure"] == "host_disk_short"
    episode._stop_watching()
    docker.free = 500 * 2**30
    episode._watch.start()
    result = _judged(episode)
    assert "void" not in result and result["scored"] == [], result


@pytest.mark.skipif(sys.platform != "win32", reason="Docker Desktop's disk on a drive of Windows'")
@pytest.mark.skipif(sys.platform != "win32", reason="Docker Desktop's disk on a drive of Windows'")
def test_on_windows_the_watch_reads_the_drive_docker_desktops_disk_grows_on():
    (disk,) = Path(os.environ["LOCALAPPDATA"], "Docker").rglob("docker_data.vhdx")
    assert docker_cli.desktop_drive_free() == pytest.approx(shutil.disk_usage(disk).free, abs=2**30)


# ------------------------------------------------------------------------------------------- a trial that did not start
def _world_fails(args: tuple) -> bool:
    return args[:2] == ("run", "-d") and after(args, "--name").startswith("rtb-world-")


def test_a_world_made_but_not_started_is_removed_with_the_trial(tmp_path, monkeypatch):
    docker = Daemon(monkeypatch, tmp_path / "run", fails=_world_fails)
    trial = seal.Trial(CASE, 0, tmp_path / "run", robot="holybro_x500", way_out=OFFLINE, camera=False)
    with pytest.raises(subprocess.CalledProcessError, match="127"):
        trial.__enter__()
    assert docker.worlds and docker.kinds == {} and KeeperHere.active.trials == {}
    trial.__exit__(None, None, None)  # a caller's `finally` finds it left


def test_what_the_machine_failed_in_a_trials_setup_stays_a_void_by_its_type(tmp_path, monkeypatch):
    def silent(self, side):
        raise NoAnswer("the machine's keeper didn't answer for the solver's box")

    docker = Daemon(monkeypatch, tmp_path / "run")
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.0)
    monkeypatch.setattr(seal.Trial, "_start_box", silent)
    with pytest.raises(NoAnswer, match="didn't answer for the solver's box"):
        seal.Trial(REPO / "cases" / "h1-go.yaml", 0, tmp_path / "run", robot="turtlebot3", way_out=OFFLINE,
                   camera=False).__enter__()
    assert len(docker.worlds) == 1 and docker.kinds == {}


def test_what_docker_would_not_remove_after_a_failed_boot_goes_with_the_trial(tmp_path, monkeypatch):
    docker = Daemon(monkeypatch, tmp_path / "run", boots_failing=1)
    docker.may_remove = lambda names: len(docker.worlds) > 1 or not any("-agent-" in name for name in names)
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.6)
    trial = seal.Trial(REPO / "cases" / "h1-go.yaml", 0, tmp_path / "run", robot="turtlebot3", camera=False)
    with pytest.raises(RuntimeError, match="is already in use"):  # the next boot's box: its name is still taken
        trial.__enter__()
    assert len(docker.worlds) == 2 and docker.kinds == {}, docker.kinds


# ------------------------------------------------------------------------------------------------ a solver and the host
def test_a_command_no_action_needs_cant_stall_lekiwis_host():
    """LeRobot's host parses each command on its one loop: a huge one reads as a slow loop, a void, so a solver could
    void a run at will. These are the launcher's own lines, on real sockets."""
    from rtb.robots.lekiwi.realtime import HOST_MAIN, LIMIT_COMMANDS, MAX_COMMAND_BYTES

    assert HOST_MAIN.startswith(LIMIT_COMMANDS)
    proof = LIMIT_COMMANDS + f"""
context = zmq.Context()
commands = context.socket(zmq.PULL)
commands.setsockopt(zmq.CONFLATE, 1)
port = commands.bind_to_random_port("tcp://127.0.0.1")
assert context.socket(zmq.SUB).getsockopt(zmq.MAXMSGSIZE) == -1  # the cameras' pictures are far larger
solver = zmq.Context().socket(zmq.PUSH)
solver.connect(f"tcp://127.0.0.1:{{port}}")
solver.send(b"x" * ({MAX_COMMAND_BYTES} + 1))
assert not commands.poll(500), "too large, yet it came"
solver.send(b"y" * {MAX_COMMAND_BYTES})  # after ZeroMQ connects again
assert commands.poll(30000) and commands.recv() == b"y" * {MAX_COMMAND_BYTES}
import os
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", proof], check=True, timeout=60)


def test_a_world_with_no_gate_that_lagged_is_the_machines_so_a_run_plays_it_again():
    record = _classified({"client_connected": True, "clock": {"lag_flagged": True}})
    assert not record["valid"] and "lag passed 1 s" in record["problems"][0]
    assert void_of(record["result"])["failure"] == "world_lag"
    assert _classified(record["result"])["problems"] == record["problems"]  # counted once when it is judged again


def test_a_trial_asks_for_its_robots_cameras_as_it_draws_them(tmp_path):
    for camera, drawn in ((True, "camera on lekiwi: front 640 x 480, wrist 480 x 640 at 5 Hz"),
                          ({"hz": 2}, "camera on lekiwi: front 640 x 480, wrist 480 x 640 at 2 Hz"),
                          (False, "no camera")):
        assert drawn in seal.Trial(CASE, 0, tmp_path, robot="lekiwi", camera=camera).ask().kind


@pytest.mark.host  # Docker is a stand-in
@pytest.mark.parametrize("robot", ["holybro_x500", "lekiwi"])  # off the real-time host and on it
def test_a_box_has_its_share_a_guarantee_the_keeper_counts_and_a_cap_docker_holds_it_to(tmp_path, monkeypatch, robot):
    """By default 1 CPU and 2 GiB are guaranteed, and 4 CPUs and 8 GiB are the most, with no swap beside it."""
    docker = Daemon(monkeypatch, tmp_path)
    flags = ("--cpus", "--cpu-shares", "--memory", "--memory-swap", "--memory-reservation", "--ulimit")

    def held(share: Share = Share()) -> tuple[list[str], tuple]:
        trial = seal.Trial(CASE, 0, tmp_path, robot=robot, share=share, way_out=OFFLINE, camera=False)
        trial.up, trial.sides["robot"].address = True, "10.0.0.2"
        _watched(trial, _Disk().look)
        side = trial.sides["robot"]
        trial._start_box(side)
        run = docker.runs()[side.box]
        assert "--pids-limit" in run and after(run, "--log-driver") == "none", run  # what it prints is counted nowhere
        (box,) = trial.ask().boxes
        return [after(run, flag) for flag in flags], (box.cpus, box.memory_gb, box.most_cpus, box.most_memory_gb)

    assert held() == (["4", "1024", "8192m", "8192m", "2048m", f"data={6 * 2**30}"], (1.0, 2.0, 4.0, 8.0))
    more = Share(cpus=6, memory_gb=12, disk_gb=1)  # a guarantee past the default cap raises the cap with it
    assert held(more) == (["6", "6144", "12288m", "12288m", "12288m", f"data={9 * 2**30}"], (6.0, 12.0, 6.0, 12.0))
    assert "6 CPUs and 12 GB of memory to itself." in more.told()
    assert "may use up to 4 CPUs and 8 GB" in Share().told()


@pytest.mark.parametrize("wrong, why", [
    ({"cpus": 0}, "positive number"), ({"memory_gb": -1.0}, "positive number"), ({"disk_gb": "10"}, "positive number"),
    ({"cpus": 2, "most_cpus": 1}, "no less than"), ({"gpu": "yes"}, "true or false")])
def test_a_share_that_makes_no_sense_is_refused_by_its_solvers_name(wrong, why):
    with pytest.raises(ValueError, match=f"solver mine: .*{why}"):
        Solver.of({"name": "mine", "share": wrong})
