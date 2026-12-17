"""The real-time host's containers on the machine's Docker (rtb/trial/stack.py), with no daemon touched.

- **A stack is a trial on the machine's keeper** (`Stack`): it asks for its room and then its boot's turn, makes its
  volumes and containers with its trial's labels, each on the cores its part runs on, with the trial's folder of
  measurements in its world, tells the keeper when its robots are up and what its run came to, and has the keeper
  remove what it made. A keeper in the test's own process stands in for the machine's (tests/keeper_standin.py).
- **A devices process that fails makes the run void** (`HostClient`, rtb/hosts/realtime/client.py): one that is killed, one
  that is stopped and stops answering, and the Burger's whose firmware is killed under it, in a plain world container (tests
  marked `linux`) with a thread for the launcher, since none needs a robot's programs.
- **The devices process serves with no break**: a program on a tty is answered on time across a gap in which the physics
  steps nothing, and the memory of a robot's mailboxes is the physics process's, published by it and handed out by the devices
  process, whose budget holds a flood of its socket to `SERVED_PER_MS`. The program (`PING`) ends, saying so, once its tty's
  master closes, and is killed and reaped however its test ends (`pinging`): none is left spinning on a hung-up tty.
- **A start the machine was too slow for fails the boot**: a devices process that runs still and has not said hello, and
  a launcher that never comes, each a `BootFailed`, where models that raise stay a plain error.
- **Only the Burger's world is given real-time priority** (`Realtime.devices_priority`, container.py's `realtime_args`):
  its rtprio limit in its world's `docker run`, lone or a match's, and in no other kit's, and no kit's world given any
  capability; and its devices
  process, refused that priority, ends naming it rather than run in the fair class; it takes the priority before it makes
  the firmware's child, and says in its hello what it and its children run at, read from the kernel, which the boot
  refuses by name when it is not the declaration (a child left fair, an image that says nothing).
- **The host's own comparison of an answer's time** (`Host._deliver`, rtb/hosts/realtime/world.py) with the Burger's `wait_ms`,
  on a pty and a clock the test sets.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager

import pytest

from rtb.hosts import docker_cli
from rtb.hosts.realtime import BOOTED, MACHINE, ROBOT_CPU, STACK
from rtb.trial import stack as container
from rtb.keeper import client
from rtb.kits import KITS
from rtb.robots.pupper import realtime as pupper_realtime
from rtb.kits.wire import realtime as realtime_of


def labels(args: tuple) -> dict:
    """What a `docker run` or `create` says of whose its thing is (`--label NAME=value`)."""
    return dict(b.split("=", 1) for a, b in zip(args, args[1:]) if a == "--label")


def cpus_of(args: tuple) -> set[int]:
    """The CPUs a `docker run` starts its container on (`--cpuset-cpus 5-9,15`)."""
    text = args[args.index("--cpuset-cpus") + 1]
    return {cpu for part in text.split(",") for cpu in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}


@pytest.fixture
def recorded(monkeypatch):
    """Docker a recorder that answers every command with nothing, on a Linux host: the commands asked, in order."""
    calls = []
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: calls.append(args) or "")
    monkeypatch.setattr(docker_cli, "logs", lambda name: "")
    monkeypatch.setattr(container, "_windows", lambda: False)
    return calls


def test_a_stack_is_a_trial_of_the_keepers_from_its_room_to_its_removal(tmp_path, monkeypatch, recorded, keeper_here):
    """A stack with no seal is its own trial. It asks the keeper for room, then for its boot's turn; everything it
    makes carries the keeper's label, the trial's and its part's; its world has the trial's folder of measurements
    read-only at MACHINE and its stack's id, its robot the file its cgroup is sampled into; both start on the rest
    of the machine, where a trial boots (the keeper puts the world on the worlds' cores once it is up), and nothing
    of it is on a CPU that takes a GPU's interrupts, and the robot's computer is ahead of whatever shares those
    cores with it, by four times a container's weight. The keeper hears that it is up at the world's mark of the
    boot's end, and what the run came to as it stops, and removes what it made: the stack runs no removal itself."""
    monkeypatch.setattr(container, "BOOT_LOOK_S", 0.01)
    stack = container.Stack(pupper_realtime.realtime(), tmp_path, ["-m", "rtb"])
    stack.start()
    assert keeper_here.trials == {stack.tag: "Booting"}
    made = [args for args in recorded if args[:2] in (("volume", "create"), ("run", "-d"))]
    assert [args[:2] for args in made] == [("volume", "create")] * 2 + [("run", "-d")] * 2, made  # volumes, world, robot
    for args in made:
        said = labels(args)
        assert said["robotaskbench.keeper"] == "rtb-keeper-test" and said["robotaskbench.trial"] == stack.tag, args
    world, robot = (args for args in made if args[:2] == ("run", "-d"))
    room = json.loads((tmp_path / "machine" / container.ROOM).read_text(encoding="utf-8"))
    assert world[3] == stack.world_name and labels(world)["robotaskbench.part"] == "world"
    assert cpus_of(world) == cpus_of(robot) == set(room["rest"]) and room["worlds"]
    assert robot[robot.index("--cpu-shares") + 1] == "4096" and "--cpu-shares" not in world
    assert not {0, 12} & {*room["worlds"], *room["rest"]} and set(room["interrupts"]) == {0, 12}
    assert f"{room['folder']}:{MACHINE}:ro" in world and f"{STACK}={stack.tag}" in world
    assert labels(robot) | {"robotaskbench.part": "robot",
                            "robotaskbench.sample": f"{stack.tag}/{ROBOT_CPU}"} == labels(robot)
    assert (stack.line.folder / stack.tag / ROBOT_CPU).exists() and (stack.line.folder / "host_stall.jsonl").exists()
    (tmp_path / BOOTED).write_text("1.0\n", encoding="ascii")  # the world's mark of the boot's end
    def told() -> bool:  # the keeper hears first, and then the room's record says how long the boot took
        return keeper_here.trials == {stack.tag: "Up"} and "boot_s" in json.loads(
            (tmp_path / "machine" / container.ROOM).read_text())

    for _ in range(500):
        if told():
            break
        time.sleep(0.01)
    assert told(), (keeper_here.trials, (tmp_path / "machine" / container.ROOM).read_text())
    (stack.line.folder / stack.tag / ROBOT_CPU).write_text('{"t": 1.0}\n')  # as the keeper's sampler writes it
    stack.stop()
    assert keeper_here.removed == [(stack.tag, None)] and keeper_here.trials == {}
    assert not any(args[0] == "rm" or args[:2] in (("volume", "rm"), ("network", "rm")) for args in recorded), recorded
    kept = (tmp_path / "machine" / ROBOT_CPU).read_text()
    assert kept == '{"t": 1.0}\n', "what the keeper measured is kept in the trial's record"


def test_a_seals_stack_takes_its_trials_line_and_removes_only_its_own_things(tmp_path, recorded, keeper_here):
    """A sealed episode's trial is its seal's, which holds the line: its stack asks for no room, has the keeper
    remove only what it made itself, by name, as it stops (a boot tried again goes on with the same trial), and
    leaves the trial's end to its seal."""
    robot = pupper_realtime.realtime()
    line = client.TrialLine("0c0c0c0c", container.Stack(robot, tmp_path / "x", []).ask())
    stack = container.Stack(robot, tmp_path, ["-m", "rtb"], line=line)
    stack.start()
    assert list(keeper_here.trials) == ["0c0c0c0c"] and stack.line is line
    stack.stop()
    (trial, only), = keeper_here.removed
    assert trial == "0c0c0c0c" and set(only) == {stack.world_name, stack.robot_name, stack.volume,
                                                 *stack.camera_volumes.values()}
    assert keeper_here.trials == {"0c0c0c0c": "Booting"}, "the trial is its seal's to end"
    line.close()


@pytest.mark.contract
def test_a_stack_stopped_twice_keeps_the_logs_of_its_first_stop(tmp_path, monkeypatch, keeper_here) -> None:
    """A failed `start` stops its stack, and the seal's end stops it again with its containers gone: what they said of why
    it failed stays. Removing what's left stays safe to repeat."""
    alive = [True]

    def docker(*args, **kw):
        if args[:4] == ("run", "-d", "--name", stack.robot_name):
            raise subprocess.CalledProcessError(125, ["docker", *args], stderr="the robot's image is gone")
        return "exit 1, OOMKilled false" if args[:2] == ("inspect", "-f") else ""

    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(docker_cli, "logs", lambda name: "it said why\n" if alive else "")
    monkeypatch.setattr(container, "_windows", lambda: False)
    stack = container.Stack(pupper_realtime.realtime(), tmp_path, ["-m", "rtb"])
    with pytest.raises(RuntimeError, match="the robot's stack did not start: the robot's image is gone"):
        stack.start()
    alive.clear()
    stack.stop()
    assert (tmp_path / "world" / "world.log").read_text(encoding="utf-8") == "it said why\nexit 1, OOMKilled false\n"
    assert (tmp_path / "robot" / "launcher.log").read_text(encoding="utf-8").startswith("it said why")
    assert keeper_here.removed == [(stack.tag, None)] and keeper_here.trials == {}


@pytest.mark.parametrize("admitted", [False, True])
def test_a_stack_stopped_before_it_started_keeps_no_containers_logs_and_lets_its_room_go(
        tmp_path, monkeypatch, keeper_here, admitted) -> None:
    """The seal stops a stack it recorded whose `admit` raised, or whose network failed before `start`: no container was
    made, so none has a log to keep, and a `world.log` there would hold Docker's word that the container is missing.
    The room it held is let go all the same."""
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: "Error: No such object" if args[0] == "inspect" else "")
    monkeypatch.setattr(docker_cli, "logs", lambda name: "Error response from daemon: No such container\n")
    stack = container.Stack(pupper_realtime.realtime(), tmp_path, ["-m", "rtb"])
    if admitted:
        stack.admit()
        assert keeper_here.trials == {stack.tag: "Admitted"}
    stack.stop()
    assert sorted(p.name for p in tmp_path.rglob("*.log") if p.name != "teardown.log") == []
    assert keeper_here.trials == {}


def test_a_stop_whose_step_fails_runs_the_steps_after_it_and_says_the_failure(tmp_path, recorded, keeper_here,
                                                                              capsys) -> None:
    """A teardown's steps are each run whatever the one before did (`teardown.run_step`): the keeper's removal
    failing, what was measured is kept all the same and the trial's line closed, which lets its room go, and the
    failure is said and kept in `teardown.log`."""
    def refused(trial, only):
        raise RuntimeError("the daemon went away")

    stack = container.Stack(pupper_realtime.realtime(), tmp_path, ["-m", "rtb"]).admit()
    (stack.line.folder / "host_stall.jsonl").write_text('{"t": 1.0}\n')
    keeper_here._remove = keeper_here.server.remove = refused
    stack.stop()
    assert "the daemon went away" in (tmp_path / "machine" / "teardown.log").read_text(encoding="utf-8")
    assert "the daemon went away" in capsys.readouterr().err
    assert (tmp_path / "machine" / "host_stall.jsonl").exists(), "kept though the removal failed"
    for _ in range(200):  # the keeper hears the line close
        if not keeper_here.trials:
            break
        time.sleep(0.01)
    assert keeper_here.trials == {}


def test_a_stack_admitted_to_a_folder_used_again_finds_none_of_the_earlier_runs_marks(tmp_path, recorded,
                                                                                    keeper_here) -> None:
    """`python -m rtb.trial --run-dir DIR` twice uses a folder again. Which marks are in it is where a run stands: an earlier
    run's `agent-set` had the next world skip its hold, so its ready line came while the seal was still shaping the
    link, and an earlier `cut` would have the cutter take the agent's link down as it started. A stack admitted to the
    folder now starts with none of them; a result or a judged cut's file there is not a mark, and stays."""
    marks = ["booted", "agent-set", "cut", "cut-done", "cut-a", "cut-b", "cut-done-a", "cut-done-b"]
    kept = ["machine/cut.json", "world/result.json"]
    for name in (*marks, *kept):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("an earlier run's")
    stack = container.Stack(pupper_realtime.realtime(), tmp_path, ["-m", "rtb"]).admit()
    try:
        assert not [name for name in marks if (tmp_path / name).exists()]
        assert all((tmp_path / name).exists() for name in kept)
    finally:
        stack.stop()


REALTIME_KITS = tuple(kit for kit in KITS if realtime_of(kit) is not None)  # every kit on the real-time host


def world_command(robot, tmp_path, monkeypatch, robots=("robot",)) -> tuple[str, ...]:
    """The `docker run` a stack of `robot` makes its world with (a match's with `robots` a and b), on a daemon that answers
    every command with nothing."""
    calls = []
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kwargs: calls.append(args) or "")
    monkeypatch.setattr(container, "_windows", lambda: False)
    stack = container.Stack(robot, tmp_path, ["-m", "rtb"], robots=robots).start()
    stack.stop()
    worlds = [a for a in calls if a[:2] == ("run", "-d") and a[3] == stack.world_name]
    assert len(worlds) == 1, calls
    return worlds[0]


@pytest.mark.host  # it builds each kit's declaration and reads a stand-in daemon's commands: no stack boots
@pytest.mark.parametrize("kit", REALTIME_KITS)
def test_only_the_burgers_world_is_given_real_time_priority_and_no_other_capability(kit, tmp_path, monkeypatch,
                                                                                    keeper_here) -> None:
    """The Burger's devices process and firmware child run at SCHED_FIFO (`Realtime.devices_priority`, its kit's text):
    its world's container, lone or a match's one for both sides, has an rtprio limit of that priority, which is all the
    policy needs (container.py's `realtime_args`); no kit's world has any capability added, and no other kit's an rtprio
    limit."""
    robot = realtime_of(kit)
    for robots in (("robot",), ("a", "b")):
        world = world_command(robot, tmp_path / "-".join(robots), monkeypatch, robots)
        assert not any(a == "--privileged" or a.startswith("--cap-add") for a in world), world
        added = [(a, b) for a, b in zip(world, world[1:]) if a == "--ulimit"]
        if kit == "turtlebot3":
            assert robot.devices_priority > 0
            assert added == [("--ulimit", f"rtprio={robot.devices_priority}")], world
        else:
            assert robot.devices_priority == 0 and added == [], world


# ---------------------------------------------------------------- the devices process's failure (rtb/hosts/realtime/client.py)


def linux(test):
    """It needs Linux (a memfd, a pty, SIGKILL), not a running robot: a plain world container where this isn't."""
    return pytest.mark.linux(pytest.mark.parametrize("robot", ["lekiwi"])(test))


class Devices:
    """A kit's devices process, started by a `HostClient` over `root`, with a thread playing the robot's launcher, which makes
    each tty's pty as the real one does and hands its master over, and starts nothing. `layout` and `config` are the kit's
    (its devices module's), `ttys` the robot's ports, and `fill` what its plant side writes to the tables before the process
    is made over them. One that fails to start closes what it made (the process, the tables, the launcher's thread) before
    it raises."""

    def __init__(self, root, robot, module: str, layout, config: dict, ttys: tuple[str, ...], fill=None, boxes=None):
        import threading

        from rtb.hosts.realtime.client import HostClient
        from rtb.hosts.realtime.tables import Tables

        self.robot = robot
        self.tables = Tables.create(layout)
        if fill is not None:
            fill(self.tables)
        self.client = HostClient(robot, module, self.tables, config, step_ns=2_000_000, root=str(root), boxes=boxes)
        self.slaves: dict[str, int] = {}  # each tty's slave end, which the robot's program would open
        self.stopped = threading.Event()  # the launcher's thread, still looking for the world, gives up
        self.launcher = threading.Thread(target=self._launcher, args=(str(root), ttys), daemon=True)
        self.launcher.start()
        try:
            self.client.meet(30.0)
            self.client.power_on()
        except BaseException:
            self.__exit__()
            raise
        self.t_ns = 0

    def _launcher(self, root: str, ttys: tuple[str, ...]) -> None:
        import json
        import socket

        import time

        from rtb.hosts.realtime import launcher

        end = time.monotonic() + 30.0
        while True:  # the real one's `meet`, a slice at a time, so a start that failed can stop it
            try:
                conn = launcher.meet(root, 0.1)
                break
            except SystemExit:
                if self.stopped.is_set() or time.monotonic() > end:
                    return
        self.launched = conn  # the launcher's end of its channel, which a test may shut as its going does
        conn.recv(launcher.MAX_MESSAGE)  # `prepare`
        ptys = [os.openpty() for _ in ttys]
        self.slaves.update({path: slave for path, (_, slave) in zip(ttys, ptys)})  # before the host goes on: it waits for the masters
        socket.send_fds(conn, [json.dumps({"prepared": [{"path": path} for path in ttys]}).encode()], [m for m, _ in ptys])
        for master, _ in ptys:
            os.close(master)
        while conn.recv(launcher.MAX_MESSAGE):  # the environment, the start: nothing it need answer, till the world's end closes
            pass

    def run(self, seconds: float) -> None:
        """The physics' steps for `seconds`, as the kit's `control` takes them."""
        for _ in range(round(seconds * 1e9 / self.client.step_ns)):
            self.client.advance(self.t_ns)
            self.t_ns += self.client.step_ns

    def __enter__(self) -> Devices:
        return self

    def __exit__(self, *_) -> None:
        self.stopped.set()
        self.client.close()
        self.tables.close()
        self.launcher.join(10.0)
        for slave in self.slaves.values():
            os.close(slave)


def lekiwi(root) -> Devices:
    from dataclasses import replace

    from rtb.robots.lekiwi import devices as lekiwi_devices
    from rtb.robots.lekiwi import realtime as lekiwi_realtime

    return Devices(root, replace(lekiwi_realtime.realtime(), units=(), reference_units=()), "rtb.robots.lekiwi.devices",
                   lekiwi_devices.layout(), {}, (lekiwi_realtime.BUS_PORT,))


def burger(root, priority: int = 0) -> Devices:
    """The Burger's, with the tables as its plant side leaves them before the process starts: the robot at rest. No program
    makes its loop, so the gate has none to judge. In the fair class unless `priority` (its declaration's
    `devices_priority`): this host's own hard rtprio limit is 0, so a process outside a container given one cannot take it."""
    from dataclasses import replace

    from rtb.robots.turtlebot3 import devices as td
    from rtb.robots.turtlebot3 import realtime as tr

    def fill(tables) -> None:
        td.wheels(tables)
        tables.sample(td.IMU).write(0.0, 0.0, 9.80665, 0.0, 0.0, 0.0)
        tables.sample(td.PACK).write(12.0)

    robot = replace(tr.realtime(), units=(), reference_units=(), limits=replace(tr.LIMITS, loop=None, loop_hz=0, loop_unit=None),
                    devices_priority=priority)
    return Devices(root, robot, "rtb.robots.turtlebot3.devices", td.layout(), {}, (tr.OPENCR_PORT, tr.LIDAR_PORT), fill)


def pupper(root, boxes) -> Devices:
    """The Pupper's: two mailboxes (`boxes` is the plant's side of them) and the hub, over the tables with the robot at rest.
    No program makes its loop, so the gate has none to judge."""
    from dataclasses import replace

    from rtb.robots.pupper import devices as pd
    from rtb.robots.pupper import realtime as pr

    def fill(tables) -> None:
        tables.sample(pd.IMU).write(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.80665)

    robot = replace(pr.realtime(), units=(), reference_units=(), limits=replace(pr.LIMITS, loop=None, loop_hz=0))
    return Devices(root, robot, "rtb.robots.pupper.devices", pd.layout(), {}, (), fill, boxes)


@linux
def test_a_devices_process_that_is_killed_makes_the_run_void_as_devices_failed_with_the_rows_it_had_pushed(robot, tmp_path) -> None:
    import signal

    from rtb.core.runner import RunVoid, refuse_void
    from rtb.hosts.realtime import gate

    with lekiwi(tmp_path) as devices:
        devices.run(1.3)
        healthy = devices.client.report()
        assert healthy["devices_failed"] is None and [r[0] for r in healthy["seconds"]] == [0, 1], healthy["seconds"]
        assert healthy["devices"]["cpu_s"] > 0 and gate.judge(healthy, devices.robot, 0)["void"] is None
        os.kill(devices.client.pid, signal.SIGKILL)
        devices.run(0.3)  # the episode runs on, paced
        failed = devices.client.failed
        assert failed is not None and "ended" in failed["why"] and 1.2 < failed["t_s"] < 1.6, failed
        report = devices.client.report()
        verdict = gate.judge(report, devices.robot, 0)
        assert verdict["void"]["failure"] == "devices_failed" and verdict["scored"] == [], verdict
        assert report["devices_failed"] == failed and report["seconds"][0] == healthy["seconds"][0]  # the pushed row is kept
        with pytest.raises(RunVoid, match="devices_failed"):
            refuse_void({"plant": {"gate": verdict}})


@linux
def test_a_robots_container_that_ends_in_its_run_is_void_by_when_its_launcher_went(robot, tmp_path) -> None:
    """The launcher is the container's first process, so its going is the container's end, and no unit's exit comes:
    before, the gate read nothing of it. The devices process hears its channel close, and the report says when."""
    import socket

    from rtb.hosts.realtime import gate

    with lekiwi(tmp_path) as devices:
        devices.run(1.2)
        assert devices.client.report()["launcher_gone_s"] is None
        devices.launched.shutdown(socket.SHUT_RDWR)
        devices.run(0.3)
        report = devices.client.report()
        assert report["launcher_gone"] and 1.0 <= report["launcher_gone_s"] <= report["seconds"][-1][0] + 1, report
        void = gate.judge(report, devices.robot, 0)["void"]
        assert void["failure"] == "robot_gone" and void["t_s"] == report["launcher_gone_s"], void


@linux
def test_nothing_the_launchers_socket_says_ends_the_devices_process(robot, tmp_path) -> None:
    """A login that is root can reach the launcher's end of the channel. What can't be read there, whatever the reader
    raises at it (a code past any integer, JSON nested past Python's recursion, bytes that are no text), is refused and
    counted, and the exit after it is taken. Before, the first two ended the devices process and voided the run."""
    from rtb.robots.lekiwi import devices as lekiwi_devices
    from rtb.robots.lekiwi import realtime as lekiwi_realtime

    unit = lekiwi_realtime.realtime().units[0].name
    said = [f'{{"exit": "{unit}", "code": Infinity}}'.encode(), b"[" * 100_000, b"\xff\xfe", b"7",
            b'{"exit": ["x"], "code": 1}', b'{"exit": "nobody", "code": 1}', f'{{"exit": "{unit}", "code": {{}}}}'.encode()]
    with Devices(tmp_path, lekiwi_realtime.realtime(), "rtb.robots.lekiwi.devices", lekiwi_devices.layout(), {},
                 (lekiwi_realtime.BUS_PORT,)) as devices:
        devices.run(0.1)
        for message in (*said, json.dumps({"exit": unit, "code": 3}).encode()):
            devices.launched.send(message)
        devices.run(0.2)
        report = devices.client.report()
        assert report["devices_failed"] is None, report["devices_failed"]
        assert report["refused"] == {"the launcher said what it doesn't say": len(said)}, report["refused"]
        assert report["exits"] == {unit: 3}, report["exits"]


@linux
def test_a_devices_process_that_stops_answering_is_killed_and_makes_the_run_void_as_devices_failed(robot, tmp_path,
                                                                                                    monkeypatch) -> None:
    import signal

    from rtb.hosts.realtime import client, gate

    with lekiwi(tmp_path) as devices:
        devices.run(1.3)
        monkeypatch.setattr(client, "SILENT_NS", 1_500_000_000)  # a row comes each second: the stopped one's silence shows sooner
        os.kill(devices.client.pid, signal.SIGSTOP)
        devices.run(2.0)
        failed = devices.client.failed
        assert failed is not None and "stopped answering" in failed["why"], failed
        assert devices.client._process.poll() is not None  # killed, stopped as it was
        verdict = gate.judge(devices.client.report(), devices.robot, 0)
        assert verdict["void"]["failure"] == "devices_failed" and verdict["scored"] == [], verdict


# ---------------------------------------------------------------- an answer's time, judged by the host (rtb/hosts/realtime/world.py)


class Answers:
    """A tty's link whose device answers each write of the program's `delay_ns` after it reaches the host."""

    tty = type("Tty", (), {"path": "/dev/answers"})()

    def __init__(self, delay_ns: int):
        self.delay_ns, self.queue, self.busy = delay_ns, [], 0

    def write(self, end, t_ns, data):
        self.queue.append((t_ns + self.delay_ns, b"status"))
        return []

    def due(self, end, t_ns):
        out = [a for a in self.queue if a[0] <= t_ns]
        self.queue = [a for a in self.queue if a[0] > t_ns]
        return out

    def next_ns(self, end):
        return self.queue[0][0] if self.queue else None

    def busy_ns(self, end):
        return self.busy


class Wire:
    """A host on a pty and a clock the test sets (`clock`, ns), for the Burger's `wait_ms` (32.1 ms,
    rtb/robots/turtlebot3/realtime.py): `ask` is the program's write reaching the host, `deliver` the host's pass that
    sends what is due, `s.late` the tty's answers in a row past the wait, and `host._row` the second's."""

    def __init__(self, tmp_path, monkeypatch):
        import tty

        from rtb.hosts.realtime import world
        from rtb.robots.turtlebot3 import realtime as tr

        self.world, self.clock = world, [10**12]
        monkeypatch.setattr(world.time, "monotonic_ns", lambda: self.clock[0])
        self.host = world.Host(tr.realtime(), None, root=str(tmp_path))
        self.host.t0 = self.clock[0]
        self.host._new_row(0)
        self.master, self.slave = os.openpty()
        os.set_blocking(self.master, False)
        tty.setraw(self.slave)  # the program's end reads what the host writes to the master, whole and at once
        self.s = world._Serial(Answers(0), self.master, node=0)

    def ask(self, device_ms: float = 0.0) -> None:
        self.s.link.delay_ns = round(device_ms * 1e6)
        os.write(self.slave, b"w")
        self.host._on_tty(self.s)

    def wait(self, ms: float) -> None:
        self.clock[0] += round(ms * 1e6)

    def deliver(self) -> bytes:
        self.host._deliver(self.s, self.clock[0])
        data = b""
        while chunk := _read(self.slave):
            data += chunk
        return data

    def row(self) -> tuple[int, float]:
        return self.host._row.late_run, self.host._row.answer_ns / 1e6

    def __enter__(self) -> Wire:
        return self

    def __exit__(self, *_) -> None:
        os.close(self.master)
        os.close(self.slave)


def _read(fd: int) -> bytes:
    import select

    return os.read(fd, 64) if select.select([fd], [], [], 0)[0] else b""


@linux
def test_a_ttys_refused_frames_and_its_models_own_failures_are_counted_apart(robot, tmp_path, monkeypatch) -> None:
    """A write whose frames come back refused, acted on and failed counts one refusal and one failure in the second's row
    and the gap's; a write that raises whole, and a look at what is due that raises, are failures too."""
    from rtb.hosts.links import Accepted, Failure, Refusal

    def broken(*_):
        raise IndexError("the model's own")

    with Wire(tmp_path, monkeypatch) as wire:
        host = wire.host
        host.window = wire.world.GapOpen(wire.world.Gap(0))
        wire.s.link.write = lambda *_: [Refusal("not modelled"), Accepted(), Failure(KeyError("the model's own"))]
        wire.ask()
        assert (host._row.tty_refused, host._row.tty_failed) == (1, 1)
        wire.s.link.write = wire.s.link.due = broken
        wire.ask()
        assert wire.deliver() == b""
        assert host._row_list(host._row)[10:] == [1, 0.0, 3]
        assert (host.gap_so_far()["tty_refused"], host.gap_so_far()["tty_failed"]) == (1, 3)
        assert host.refused == {"/dev/answers: refused": 1, "/dev/answers: KeyError": 1, "/dev/answers: IndexError": 2}


@linux
def test_an_answer_is_late_when_it_takes_longer_than_wait_ms_from_its_requests_arrival(robot, tmp_path, monkeypatch) -> None:
    """The host's own comparison (`_deliver`), either side of the Burger's `wait_ms`: an answer the world held 31 ms is none
    in a row, 33 ms is one, and one of 31 after it ends the run of them. The row keeps the most in a row and the longest
    answer's time."""
    with Wire(tmp_path, monkeypatch) as wire:
        for held_ms, in_a_row, row_in_a_row, row_longest_ms in ((31, 0, 0, 31.0), (33, 1, 1, 33.0), (31, 0, 1, 33.0)):
            wire.ask()
            wire.wait(held_ms)
            assert wire.deliver() == b"status"
            assert (wire.s.late, *wire.row()) == (in_a_row, row_in_a_row, row_longest_ms), held_ms


@linux
def test_an_answer_is_judged_from_the_request_it_answers_not_the_last_write_before_it(robot, tmp_path, monkeypatch) -> None:
    """The world holds the answer to A for 40 ms; the node times out at 34 and writes B at 36; A's answer goes out at 40. The
    robot saw A wait 40 ms, past 32.1, though 4 ms after B's write: A's late. B's, which the device answered 1 ms after
    reading it, goes out at once and is on time, so the run of them ends and the row keeps the one."""
    with Wire(tmp_path, monkeypatch) as wire:
        wire.ask(device_ms=1.0)  # A, read at 0: answered at 1
        wire.wait(36)
        wire.ask(device_ms=1.0)  # B, read at 36: answered at 37
        wire.wait(4)
        assert wire.deliver() == b"statusstatus"
        assert (wire.s.late, *wire.row()) == (0, 1, 40.0)  # A late (1), then B (4 ms from its read) not (0)
        assert not wire.s.owed


@linux
def test_a_write_that_wants_no_answer_does_not_age_the_next_requests(robot, tmp_path, monkeypatch) -> None:
    """A sync write's no status packet is not owed: the next request, 20 ms later and answered 1 ms after, is judged from its
    own read."""
    with Wire(tmp_path, monkeypatch) as wire:
        wire.ask(device_ms=1e9)  # a write whose device answers nothing in time
        wire.s.link.queue.clear()
        wire.wait(20)
        wire.ask(device_ms=1.0)
        wire.wait(31)  # 51 ms after the first write; the second's answer is held 30 ms, and was asked 31 ms before
        assert wire.deliver() == b"status"
        assert (wire.s.late, *wire.row()) == (0, 0, 31.0), wire.row()


@linux
def test_the_devices_own_time_is_not_the_worlds_but_a_world_that_broke_an_answer_it_could_have_made_is_late(robot, tmp_path, monkeypatch) -> None:
    """A board that takes 40 ms of its own to answer (a firmware waiting out 100 ms as a real OpenCR would, shortened) and
    whose answer the world sends the moment it is due is on time, though the robot waited past `wait_ms`: the board's
    time is the robot's own. One the board would have made in 30 ms, which the world sent at 33, is late."""
    with Wire(tmp_path, monkeypatch) as wire:
        wire.ask(device_ms=40.0)
        wire.wait(40)
        assert wire.deliver() == b"status"
        assert (wire.s.late, *wire.row()) == (0, 0, 40.0)
        wire.ask(device_ms=30.0)
        wire.wait(33)
        assert wire.deliver() == b"status"
        assert (wire.s.late, *wire.row()) == (1, 1, 40.0)


@linux
def test_a_request_read_after_the_devices_process_stalled_is_judged_from_before_the_stall(robot, tmp_path, monkeypatch) -> None:
    """The process was off its CPU from 0 to 40 ms, and the node's request, which reached the tty at 1 ms, is read at 40 and
    answered 1 ms later: the robot waited 41 ms, and the row says so. Read with no stall, the same answer is 1 ms."""
    with Wire(tmp_path, monkeypatch) as wire:
        wire.host._unseen_from = 0  # `_returns` found the interval since the return at 0 a stall
        wire.wait(40)
        wire.ask(device_ms=1.0)
        wire.wait(1)
        assert wire.deliver() == b"status"
        assert (wire.s.late, *wire.row()) == (1, 1, 41.0)
        wire.host._unseen_from = None
        wire.ask(device_ms=1.0)
        wire.wait(1)
        assert wire.deliver() == b"status"
        assert (wire.s.late, *wire.row()) == (0, 1, 41.0)


@linux
def test_a_request_that_waited_for_its_own_wire_is_judged_from_when_the_wire_was_ready_for_it(robot, tmp_path, monkeypatch) -> None:
    """The tty was held to 30 ms, its wire that far behind (world.py's `AHEAD_NS`), and the process was off its CPU from 0
    to 40 ms. Up to 30 ms the request's wait was its program's doing, so its answer, 1 ms after the read, is 11 ms and on
    time. Held to 5 ms, the rest is the world's: 36 ms, and late. A hold past the read is no negative wait."""
    with Wire(tmp_path, monkeypatch) as wire:
        for held_ms, answer_ms, in_a_row in ((30, 11.0, 0), (5, 36.0, 1), (60, 1.0, 0)):
            from_ns = wire.clock[0] - wire.host.t0
            wire.s.link.busy = from_ns + held_ms * 1_000_000 + wire.world.AHEAD_NS
            assert wire.deliver() == b""
            wire.host._unseen_from = from_ns  # `_returns` found the interval since the return there a stall
            wire.wait(40)
            wire.ask(device_ms=1.0)
            wire.wait(1)
            assert wire.deliver() == b"status"
            assert (wire.s.late, wire.row()[1]) == (in_a_row, max(answer_ms, 36.0 if held_ms == 60 else 0.0)), held_ms


@linux
def test_a_tty_that_streams_has_no_answer_to_judge(robot, tmp_path, monkeypatch) -> None:
    """The lidar's bytes (`Serial.answers` False) come when the physics has them, not when a write asks: its first packet
    after a START, however late, is no late answer."""
    with Wire(tmp_path, monkeypatch) as wire:
        wire.s.judged = False
        wire.ask(device_ms=0.0)
        wire.wait(50)
        assert wire.deliver() == b"status"
        assert (wire.s.late, *wire.row()) == (0, 0, 0.0)


@pytest.mark.linux
@pytest.mark.parametrize("robot", ["turtlebot3"])
def test_a_firmware_that_is_killed_makes_the_run_void_as_devices_failed_naming_it(robot, tmp_path) -> None:
    """The OpenCR's firmware is a child of the Burger's devices process, which ticks it on the wall: the program dying under
    it is RTB's own failure (rtb/hosts/firmware.py), which ends the process with the traceback, which the client records, and
    the gate voids the run by name."""
    import signal

    from rtb.hosts.realtime import gate

    with burger(tmp_path) as devices:
        devices.run(1.3)
        healthy = devices.client.report()
        assert healthy["devices_failed"] is None and gate.judge(healthy, devices.robot, 0)["void"] is None, healthy
        asked = devices.client.ask_kit({"report": True})
        assert asked["ticks"]["run"] > 1000 and asked["firmware"]["cpu_s"] > 0, asked
        os.kill(asked["firmware"]["pid"], signal.SIGKILL)
        devices.run(0.3)  # the episode runs on, paced
        failed = devices.client.failed
        assert failed is not None and "opencr" in failed["why"] and "firmware crashed" in failed["why"], failed
        verdict = gate.judge(devices.client.report(), devices.robot, 0)
        assert verdict["void"]["failure"] == "devices_failed" and verdict["scored"] == [], verdict


@pytest.mark.linux
@pytest.mark.parametrize("robot", ["turtlebot3"])
def test_a_burger_devices_process_the_kernel_refuses_real_time_fails_by_name_and_never_runs_fair(robot, tmp_path) -> None:
    """Its declared priority (`devices_priority`) refused, as a world with an rtprio limit of 0 is, the
    devices process ends before it makes the firmware, by an error that names the policy, the priority and what the world's
    container lacks: no run of the Burger in the fair class, which its kit's text says would void."""
    import resource

    from rtb.robots.turtlebot3 import realtime as tr

    import threading

    soft, hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    resource.setrlimit(resource.RLIMIT_RTPRIO, (0, hard))  # the process starts with this: a world given none
    before = set(threading.enumerate())
    try:
        with pytest.raises(RuntimeError) as refused:
            burger(tmp_path, priority=tr.DEVICES_PRIORITY)
    finally:
        resource.setrlimit(resource.RLIMIT_RTPRIO, (soft, hard))
    assert set(threading.enumerate()) <= before  # the launcher's thread ended, the process reaped (`Devices`)
    why = str(refused.value)
    assert f"could not take SCHED_FIFO priority {tr.DEVICES_PRIORITY}" in why and "--ulimit rtprio=" in why, why


STARTS = """
import time


class Models:
    spi, i2c, serial = {}, {}, {}

    def __init__(self, config):
        if config.get("raises"):
            raise ValueError("a model that cannot be made")
        time.sleep(config.get("make_s", 0.0))
        self.boot = {"firmware_wall_s": 1.25}

    def asked(self, what):
        return {}


def make(layout, tables, config):
    return Models(config)
"""


@pytest.mark.linux
def test_a_devices_process_slow_to_say_hello_or_a_launcher_that_does_not_come_fails_the_boot(tmp_path, monkeypatch) -> None:
    """A real devices process, of a kit made here (`STARTS`), that runs still and has not said hello in its time (its
    models take longer to make: a machine too slow or too loaded), and one whose robot's launcher never comes, fail
    the boot (`BootFailed`: a second boot, then a void and a rerun), the first saying the CPU time the process had
    used and the second what its models recorded of their making, as the Burger's do (`firmware_wall_s`). One whose
    models raise says so with its traceback and stays a plain error, which would only fail again. Until 30 November
    2026 all three were plain errors, so a slow machine's start was invalid and never run again."""
    from rtb.hosts.realtime import BootFailed, Realtime, client
    from rtb.hosts.realtime.tables import Layout, Tables

    module = tmp_path / "starts_devices.py"
    module.write_text(STARTS, encoding="utf-8")
    monkeypatch.setattr(client, "CLOSE_S", 0.2)  # the close of one still asleep in its models' making

    def meet(name: str, config: dict, hello_s: float, wait_s: float) -> BaseException:
        monkeypatch.setattr(client, "HELLO_S", hello_s)
        (tmp_path / name).mkdir()
        tables = Tables.create(Layout())
        host = client.HostClient(Realtime("world", 1, "64m", (), ()), str(module), tables, config, step_ns=2_000_000,
                                 root=str(tmp_path / name))
        try:
            with pytest.raises(RuntimeError) as failed:
                host.meet(wait_s)
            return failed.value
        finally:
            host.close()
            tables.close()
            assert host._process.poll() is not None  # ended and reaped, however its start failed

    slow = meet("slow", {"make_s": 60.0}, 0.5, 30.0)
    assert isinstance(slow, BootFailed) and slow.failure == "boot_failed", repr(slow)
    assert "didn't say hello in 0.5 s and runs still" in str(slow) and "s of CPU used" in str(slow), slow
    absent = meet("absent", {}, 30.0, 0.3)
    assert isinstance(absent, BootFailed), repr(absent)
    assert "the robot's launcher didn't come" in str(absent) and '"firmware_wall_s": 1.25' in str(absent), absent
    broken = meet("broken", {"raises": True}, 30.0, 30.0)
    assert not isinstance(broken, BootFailed), repr(broken)
    assert "ValueError: a model that cannot be made" in str(broken), broken


@pytest.mark.host  # it judges what a devices process would say: nothing is started
def test_a_boot_whose_devices_process_or_firmware_child_does_not_run_at_its_declared_policy_is_refused_by_name() -> None:
    """The client keeps the scheduling class the devices process says it and its children run at (its hello, read back from
    the kernel) and refuses a boot where that is not the robot's declaration (`Realtime.devices_priority`): a firmware's child
    left in the fair class, which a process that took its priority after making the firmware would leave, a world image
    that says nothing (older than the declaration), and a fair-class robot found real-time."""
    from dataclasses import replace

    from rtb.hosts.realtime.client import policy_refused
    from rtb.robots.turtlebot3 import realtime as tr

    burger = tr.realtime()
    fifo = ["FIFO", burger.devices_priority]
    assert policy_refused(burger, {"devices": fifo, "children": {"41": fifo}}) is None
    why = policy_refused(burger, {"devices": fifo, "children": {"41": ["fair", 0]}})
    assert why is not None and f"FIFO {burger.devices_priority}" in why and "its child 41 runs at fair 0" in why, why
    why = policy_refused(burger, {"devices": ["fair", 0], "children": {}})
    assert why is not None and "the devices process runs at fair 0" in why, why
    assert "did not say" in policy_refused(burger, None)
    fair = replace(burger, devices_priority=0)
    assert policy_refused(fair, {"devices": ["fair", 0], "children": {"41": ["fair", 0]}}) is None
    assert "its child 41 runs at FIFO" in policy_refused(fair, {"devices": ["fair", 0], "children": {"41": fifo}})


@pytest.mark.linux
def test_the_devices_process_reads_its_own_and_its_childrens_policy_from_the_kernel() -> None:
    """`policies`, what goes in the hello, is the kernel's word: this process and a child it starts, both in the fair class
    here (this host gives no rtprio), each by pid."""
    from rtb.hosts.realtime import devices

    child = subprocess.Popen(["sleep", "30"])
    try:
        got = devices.policies()
    finally:
        child.kill()
        child.wait()
    assert got["devices"] == ["fair", 0] and got["children"].get(str(child.pid)) == ["fair", 0], got


@pytest.mark.host  # it runs the devices process's start in this process, with the kernel's call and the kit stood in for
def test_the_devices_process_takes_its_priority_before_it_makes_the_kits_models_so_the_firmware_child_inherits_it(
        monkeypatch) -> None:
    """The kit's models start the firmware's child as they are made, and a child inherits its parent's class only if the parent
    had it first: so the devices process takes the declared priority after it imports the kit's module (its imports not at
    FIFO) and before it makes the models."""
    import socket
    from types import SimpleNamespace

    from rtb.hosts.realtime import devices
    from rtb.hosts.realtime.tables import Tables
    from rtb.robots.turtlebot3 import devices as td
    from rtb.robots.turtlebot3 import realtime as tr

    done = []
    monkeypatch.setattr(devices, "realtime", lambda priority: done.append(("priority", priority)))
    monkeypatch.setattr(devices, "_module", lambda name: done.append(("import", name)) or SimpleNamespace(
        make=lambda layout, tables, config: done.append(("make", name)) or SimpleNamespace()))
    monkeypatch.setattr(devices, "_serve", lambda channel, start, models, mailbox_fds: None)
    layout = td.layout()
    tables = Tables.create(layout)
    mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        mine.send(json.dumps({"start": {"robot": tr.realtime().to_json(), "layout": layout.to_json(),
                                        "module": "kit", "config": {}}}).encode())
        devices.run(theirs, tables.fd, None)
    finally:
        mine.close()
        theirs.close()
        tables.close()
    assert done == [("import", "kit"), ("priority", tr.DEVICES_PRIORITY), ("make", "kit")], done


@pytest.mark.host  # it makes declarations: nothing runs
def test_a_robot_with_a_login_may_not_declare_a_real_time_devices_process() -> None:
    """A login's ttys are served with no budget but their wires' (world.py), so at SCHED_FIFO what a login's flood of one
    costs would come before every program in the fair class: the declaration that has both is refused where it is made,
    by name, with that reason; so is a priority past SCHED_FIFO's 1 to 99."""
    from dataclasses import replace

    from rtb.robots.pupper import realtime as pr
    from rtb.robots.turtlebot3 import realtime as tr

    login = pr.realtime()  # the Pupper's, whose maker's login it keeps
    assert login.login is not None and login.devices_priority == 0
    with pytest.raises(ValueError, match=r"a robot with a login .* may not declare devices_priority 10: .*no budget"):
        replace(login, devices_priority=10)
    with pytest.raises(ValueError, match="1 to 99"):
        replace(tr.realtime(), devices_priority=100)
    assert tr.realtime().devices_priority == tr.DEVICES_PRIORITY and tr.realtime().login is None


@pytest.mark.host  # the plant and the episode stood in for: nothing runs
def test_a_reference_run_keeps_its_plants_record_counted_or_void_and_fails_loudly_when_it_cannot(tmp_path, monkeypatch) -> None:
    """`reference_run(keep=)`, the world lane's for a baseline's run: the plant's record (a real-time robot's
    `realtime.json`) is saved in `keep` whether the run counted or was void, a save that fails fails the call, and the
    plant is closed every way."""
    from rtb.core import runner
    from rtb.core.runner import RunVoid

    class Plant:
        def __init__(self, fails: bool):
            self.fails, self.saved, self.closed = fails, [], False

        def save(self, path):
            if self.fails:
                raise OSError("no room")
            self.saved.append(path)

        def close(self):
            self.closed = True

    def run(outcome, fails=False):
        plant = Plant(fails)

        def episode(*args, **kwargs):
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(runner, "run_episode", episode)
        try:
            return plant, runner.reference_run(lambda: plant, None, 0, keep=tmp_path)
        except Exception as e:  # noqa: BLE001 (the test's to look at)
            return plant, e

    plant, got = run({"seed": 0})
    assert got == {"seed": 0} and plant.saved == [tmp_path] and plant.closed
    void = RunVoid([{"failure": "answer_missed", "why": "an answer past wait_ms"}])
    plant, got = run(void)
    assert got is void and plant.saved == [tmp_path] and plant.closed
    plant, got = run({"seed": 0}, fails=True)
    assert isinstance(got, OSError) and plant.closed
    plant, got = run(void, fails=True)
    assert isinstance(got, OSError) and got.__context__ is void and plant.closed


# ---------------------------------------------------------------- served with no break, and the mailboxes (rtb/hosts/realtime/)

PING = r"""
import errno, os, select, sys, termios, time, tty
fd = int(sys.argv[1])
tty.setraw(fd)
speed = termios.tcgetattr(fd)
speed[4] = speed[5] = termios.B1000000
termios.tcsetattr(fd, termios.TCSANOW, speed)
ping = bytes([0xFF, 0xFF, 1, 2, 0x01, 0xFB])  # servo 1: STS3215's PING
sent = answered = 0
worst = 0.0
gone = False
end = time.monotonic() + float(sys.argv[2])
while not gone and time.monotonic() < end:
    t0 = time.monotonic()
    got = b""
    try:
        os.write(fd, ping)
        sent += 1
        # Its answer, waited for 0.2 s at most. A tty whose master has closed is hung up: select calls it readable at
        # once, every time, and a read gets nothing (or EIO), so an empty read ends the program as EIO does.
        while len(got) < 6 and (left := t0 + 0.2 - time.monotonic()) > 0 and select.select([fd], [], [], left)[0]:
            chunk = os.read(fd, 16)
            if not chunk:
                gone = True
                break
            got += chunk
    except OSError as e:
        if e.errno != errno.EIO:
            raise
        gone = True
    if len(got) == 6:
        answered += 1
        worst = max(worst, time.monotonic() - t0)
    time.sleep(max(0.0, 0.005 - (time.monotonic() - t0)))
print(sent, answered, worst * 1e3, flush=True)
sys.exit("ping: its tty is gone (the master's end closed)" if gone else 0)
"""


@contextmanager
def pinging(slave: int, seconds: float):
    """PING on the tty whose program's end is `slave`, for `seconds`: its process, killed and reaped when the block ends
    however it ends (an assertion that fails before the test reads its counts, a `communicate` that times out), so no
    ping outlives its test. It prints its counts as it ends, with status 0 when it pinged for all of `seconds` and 1 when
    its tty went first."""
    ping = subprocess.Popen([sys.executable, "-c", PING, str(slave), str(seconds)], pass_fds=[slave],
                            stdout=subprocess.PIPE, text=True)
    try:
        yield ping
    finally:
        ping.kill()  # nothing, once it has ended
        ping.communicate()  # reaped, and its pipe closed


@linux
def test_the_ping_program_ends_when_its_tty_goes_and_never_spins_on_it(robot) -> None:
    """PING on a bare pty pair, this test the device: the program writes its ping and waits for the answer, and the master
    closes under it, as when a failed test's devices process, which holds it, is closed. The hung-up tty reads as at its
    end at once, every time, and the program ends well within its 10 s, saying its tty went (status 1, its counts
    printed). Main's spun on it at a whole CPU until killed: one left behind by a run did so for 9.5 hours on 29 November
    2026, its test long over."""
    import select

    master, slave = os.openpty()
    with pinging(slave, 10.0) as ping:
        os.close(slave)  # the program's own copy is its end of the tty
        try:
            first = b""
            while len(first) < 6:  # its first ping: past its write, it waits for the answer
                assert select.select([master], [], [], 10.0)[0], "no ping in 10 s"
                first += os.read(master, 16)
        finally:
            os.close(master)
        try:
            out = ping.communicate(timeout=1.5)[0]
        except subprocess.TimeoutExpired:
            pytest.fail("PING still ran 1.5 s after its tty's master closed")
    sent, answered, _ = out.split()  # its counts: it ended its own way, not by a traceback
    assert ping.returncode == 1 and int(sent) >= 1 and answered == "0", (ping.returncode, out)


@contextmanager
def separate_physics(devices, ping):
    """Keep the physics thread's deliberate busy loop off the servo process's CPU within the test lane."""
    allowed = os.sched_getaffinity(0)
    if len(allowed) < 2:
        yield
        return
    servo = {max(allowed)}
    # Don't wake both ends of the tty on the same CPU if there is room
    # for three. On a smaller lane, keep the spinning physics thread alone.
    program = {max(allowed - servo)} if len(allowed) > 2 else servo
    os.sched_setaffinity(devices.client.pid, servo)
    os.sched_setaffinity(ping.pid, program)
    try:
        os.sched_setaffinity(0, allowed - servo - program)
        yield
    finally:
        os.sched_setaffinity(0, allowed)


@linux
def test_the_devices_are_served_from_power_on_to_the_end_with_no_break(robot, tmp_path) -> None:
    """A program pings a servo on LeKiwi's tty every 5 ms while the physics thread steps for half a second, stops for 0.1 s
    (the episode's making, between the boot's end and its first step: 99 ms was LeKiwi's worst) and steps for another half
    second. Every ping is answered, the longest round trip the program saw is a few ms, and the gap the host reports has its
    longest answer under 5 ms (the spec's phase 7 acceptance), with no late answer, and the gate counts the run."""
    import time

    from rtb.hosts.realtime import gate

    with (lekiwi(tmp_path) as devices, pinging(devices.slaves[devices.robot.nodes[0].path], 1.3) as ping,
          separate_physics(devices, ping)):
        devices.run(0.5)
        devices.client.open_gap()
        end = time.perf_counter() + 0.1
        while time.perf_counter() < end:  # this thread is the physics': nothing steps meanwhile
            pass
        devices.client.close_gap()
        devices.run(0.5)
        report = devices.client.report()
        out = ping.communicate(timeout=30)[0]
        assert ping.returncode == 0, out  # it pinged for all its time: its tty was there to its end
        sent, answered, worst_ms = out.split()
        gap = report["gap"]
        assert gap["to_s"] - gap["from_s"] >= 0.095, gap  # stamped as each tell is read, so a little either side of the 0.1 s held
        assert 0 < gap["answer_ms"] < 5.0 and gap["late_run"] == 0 and "lag_ms" not in gap, gap
        for row in report["seconds"]:
            assert row[9] < 5.0 and row[8] == row[10] == row[12] == 0, (
                f"second {row[0]}, worst answer {row[9]} ms, late run {row[8]}, counters {row[10:13]}")
        assert int(sent) > 150 and answered == sent and float(worst_ms) < 10.0, (sent, answered, worst_ms)
        assert gate.judge(report, devices.robot, round(gap["to_s"] * 1e9))["void"] is None, report


@linux
@pytest.mark.parametrize("stall_ms", [40, 150])
def test_a_devices_process_off_its_cpu_across_a_request_shows_in_the_row_and_the_gate_judges_it(robot, stall_ms, tmp_path) -> None:
    """The devices process is stopped (SIGSTOP) for `stall_ms` while a program pings a servo every 5 ms, as a machine that
    takes its CPU would: nothing in its own clock sees it. Its row has the longest between two looks at its fds, as long as
    the stall and no more than a few ms over; the ping that reached the tty during it is read at the end of it and answered
    at once, and is judged from before the stall: late past LeKiwi's `wait_ms` of 32 ms (`answer_missed`, void as it is the
    world's), and, past the robot's `lag_ms` of 75 ms, the run is void as `devices_late`. Outside the stall, its rows' longest
    between looks stays far under it."""
    import signal
    import threading
    import time

    from rtb.hosts.realtime import gate

    with lekiwi(tmp_path) as devices, pinging(devices.slaves[devices.robot.nodes[0].path], 3.0) as ping:
        pid = devices.client.pid

        def stall() -> None:
            time.sleep(1.3)  # in the second 1, the first the gate judges
            os.kill(pid, signal.SIGSTOP)
            time.sleep(stall_ms / 1e3)
            os.kill(pid, signal.SIGCONT)

        thread = threading.Thread(target=stall)
        thread.start()
        devices.run(2.5)
        thread.join()
        ping.communicate(timeout=30)
        report = devices.client.report()
        rows = {r[0]: r for r in report["seconds"]}
        quiet = [r[11] for t, r in rows.items() if t != 1]
        # a quiet second's longest was 9 to 27 ms on this machine, and 23 ms beside the whole suite: under the shortest stall here
        assert stall_ms <= rows[1][11] < stall_ms + 30.0 and max(quiet) < stall_ms - 5.0, (rows, quiet)
        assert rows[1][8] >= 1 and rows[1][9] >= stall_ms, rows[1]  # the answer to the ping read after it was late
        verdict = gate.judge(report, devices.robot, 0)
        assert verdict["scored"] == [] and verdict["worst"]["unread_ms"] == rows[1][11], verdict
        expected = "devices_late" if stall_ms > devices.robot.limits.lag_ms else "answer_missed"
        assert verdict["void"]["failure"] == expected, verdict


class Recording:
    """The plant's side of the Pupper's mailboxes (mailbox.py's `Boxes`): the reply it publishes carries how many times it has
    published for that mailbox, and the frames the program left are kept."""

    def __init__(self):
        self.published, self.commands = {}, []

    def publish(self, path: str, t_ns: int) -> bytes:
        import struct

        self.published[path] = self.published.get(path, 0) + 1
        return struct.pack("<I", self.published[path]) + bytes(128)

    def command(self, path: str, frame: bytes, t_ns: int) -> None:
        self.commands.append((path, bytes(frame)))


@pytest.mark.linux
@pytest.mark.parametrize("robot", ["pupper"])
def test_a_client_closed_before_its_meet_is_closed_and_lets_its_mailboxes_memfds_go(robot, tmp_path) -> None:
    """A kit whose boot ends before its devices process was started closes its client all the same: the Pupper's
    client, which made its two mailboxes' memfds as it was made, closes them, and is closed (a meet after it is
    refused). Main's `close` returned at once when new: the memfds stayed open and the client could still meet."""
    from rtb.hosts.realtime.client import HostClient
    from rtb.hosts.realtime.tables import Tables
    from rtb.robots.pupper import devices as pd
    from rtb.robots.pupper import realtime as pr

    def open_fds() -> set[str]:
        return set(os.listdir("/proc/self/fd"))

    tables = Tables.create(pd.layout())
    try:
        before = open_fds()
        client = HostClient(pr.realtime(), "rtb.robots.pupper.devices", tables, {}, step_ns=2_000_000,
                            root=str(tmp_path), boxes=Recording())
        made = open_fds() - before
        assert len(made) >= 2  # the two mailboxes' memfds (and the duplicates their maps hold)
        client.close()
        assert len(made & open_fds()) <= len(made) - 2, made & open_fds()  # both memfds closed
        with pytest.raises(RuntimeError, match=r"^HostClient\.meet: refused while CLOSED$"):
            client.meet()
    finally:
        tables.close()


@pytest.mark.linux
@pytest.mark.parametrize("robot", ["pupper"])
def test_a_meet_whose_devices_process_cannot_start_leaves_no_end_of_its_channel_open(robot, tmp_path, monkeypatch) -> None:
    """A devices process that cannot start (here no Python where the client looks for it) fails the meet, and neither
    end of the channel made for it stays open while the failure is kept: the client is still new, and closes. Main left
    both ends to the garbage collector, open for as long as anything kept the failure's traceback."""
    import sys

    from rtb.hosts.realtime.client import ClientPhase, HostClient
    from rtb.hosts.realtime.tables import Tables
    from rtb.robots.pupper import devices as pd
    from rtb.robots.pupper import realtime as pr

    tables = Tables.create(pd.layout())
    try:
        client = HostClient(pr.realtime(), "rtb.robots.pupper.devices", tables, {}, step_ns=2_000_000,
                            root=str(tmp_path), boxes=Recording())
        before = set(os.listdir("/proc/self/fd"))
        monkeypatch.setattr(sys, "executable", str(tmp_path / "no-python"))
        with pytest.raises(FileNotFoundError) as failed:
            client.meet()
        monkeypatch.undo()
        assert set(os.listdir("/proc/self/fd")) - before == set(), f"an end of the channel left open: {failed.value}"
        assert client.phase is ClientPhase.NEW
        client.close()
        assert client.phase is ClientPhase.CLOSED
    finally:
        tables.close()


FLOOD = r"""
import socket, struct, sys, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
s.connect(sys.argv[1])
s.send(struct.pack("<I", 2))  # the hub's node, by its place in the table
s.recv(64)
read = struct.pack("<BxH", 2, 1) + struct.pack("<HHH", 0x4b, 1, 4)
start = time.monotonic()
end, n = start + float(sys.argv[2]), 0
while time.monotonic() < end:
    for _ in range(16):  # sixteen asked at once, so the devices process, not this round trip, is what limits the flood
        s.send(read)
    for _ in range(16):
        s.recv(64)
    n += 16
print(n, time.monotonic() - start, flush=True)
"""


@pytest.mark.linux
@pytest.mark.parametrize("robot", ["pupper"])
def test_a_mailbox_is_published_by_the_physics_and_handed_out_by_the_devices_process(robot, tmp_path) -> None:
    """The Pupper's mailboxes are the physics process's: it publishes each reply once a step into a memfd that is sealed
    against writing and shrinking, and takes the frames a program leaves in the other. The devices process only hands both
    memfds to a program that opens the node. The program here maps what it is handed, forges a frame, and floods the hub's
    node, which the devices process serves at SERVED_PER_MS a millisecond and no faster, with the run's report whole."""
    import mmap
    import socket
    import struct
    import subprocess
    import sys

    from rtb.hosts.realtime import world
    from rtb.hosts.realtime.mailbox import MAILBOX_BYTES, MAILBOX_HEAD, SLOTS
    from rtb.robots.pupper import board as pb

    boxes = Recording()
    with pupper(tmp_path, boxes) as devices:
        devices.run(0.05)
        link = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        link.connect(str(tmp_path / "devices.sock"))
        link.send(struct.pack("<I", 0))  # board 0's node
        _, (published, commands), _, _ = socket.recv_fds(link, 64, 4)
        size = 2 * MAILBOX_BYTES
        seen = mmap.mmap(published, size, mmap.MAP_SHARED, mmap.PROT_READ)
        steps = 1 + 25  # the power-on's reply, and one at each of the 25 steps' starts
        for base in (0, MAILBOX_BYTES):  # each mailbox's published count, and in its newest slot the reply of that count
            assert struct.unpack_from("<I", seen, base)[0] == steps
            assert struct.unpack_from("<I", seen, base + MAILBOX_HEAD + (steps % SLOTS) * pb.FRAME_BYTES)[0] == steps
        assert boxes.published == {path: steps for path in pb.SPI_NODES}
        for call, args in ((os.ftruncate, (published, 0)), (os.ftruncate, (commands, 0)),
                           (mmap.mmap, (published, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE))):
            with pytest.raises(PermissionError):
                call(*args)
        mine = mmap.mmap(commands, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        frame = bytes(range(pb.FRAME_BYTES))
        seq = struct.unpack_from("<I", mine, 0)[0] + 1
        at = MAILBOX_HEAD + (seq % SLOTS) * pb.FRAME_BYTES
        mine[at:at + pb.FRAME_BYTES] = frame
        struct.pack_into("<I", mine, 0, seq)
        devices.run(0.01)
        assert boxes.commands == [(pb.SPI_NODES[0], frame)], boxes.commands
        flood = subprocess.Popen([sys.executable, "-c", FLOOD, str(tmp_path / "devices.sock"), "0.5"], stdout=subprocess.PIPE,
                                 text=True)
        devices.run(0.6)
        served, took_s = flood.communicate(timeout=30)[0].split()
        served, took_ms = int(served), float(took_s) * 1000
        report = devices.client.report()
        first = report["seconds"][0]
        assert first[3] == [1, 0] and first[7][0] == 1, first  # the client's count of the frame, by mailbox and by node
        # at most SERVED_PER_MS in each millisecond the flood lasted (and the two it began and ended in); and not much less than that
        assert 0.5 * world.SERVED_PER_MS * took_ms < served <= world.SERVED_PER_MS * (took_ms + 2), (served, took_ms)
        assert report["refused"] == {} and devices.client.failed is None, report["first_refusals"]
        assert report["mailboxes"] == list(pb.SPI_NODES)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux PTY ownership")
def test_serial_lock_follows_open_descriptions_through_fork_and_abrupt_exit(tmp_path):
    import errno
    import fcntl
    import termios
    from contextlib import closing

    from rtb.hosts.links import Tty
    from rtb.hosts.realtime.launcher import SerialOwners

    path = str(tmp_path / "port")
    flags = os.O_NOCTTY | os.O_RDWR
    with closing(Tty(path)), closing(SerialOwners(path)) as owners:
        with closing(os.fdopen(os.open(path, flags), "wb")) as peer:
            lock = os.open(path, flags)
            fcntl.ioctl(lock, termios.TIOCEXCL)
            # Two independent opens before a poll and an inherited reference to the owner.
            with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                                  pass_fds=(lock,), stdin=subprocess.PIPE) as child:
                os.close(lock)
                peer.close()
                owners.drain()
                with pytest.raises(OSError) as busy:
                    os.open(path, flags)
                assert busy.value.errno == errno.EBUSY
                child.kill()
                child.wait()
        owners.drain()
        # Orderly close and a subsequent connection on the very same terminal.
        fd = os.open(path, flags)
        fcntl.ioctl(fd, termios.TIOCEXCL)
        os.close(fd)
        owners.drain()
        os.close(os.open(path, flags))
