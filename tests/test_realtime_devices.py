"""A robot's devices on the real-time host: the process that serves them (rtb/hosts/realtime/client.py, devices.py and
world.py), and the locks of its serial ports (launcher.py)."""

from __future__ import annotations

import json
import mmap
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rtb.core.runner import RunVoid, refuse_void
from rtb.core.world import REPO
from rtb.hosts.links import Accepted, Failure, Models, Refusal
from rtb.hosts.realtime import BootFailed, I2c, Mailbox, Realtime, client, devices, gate, world
from rtb.hosts.realtime.mailbox import MAILBOX_BYTES, MAILBOX_HEAD, SLOTS
from rtb.hosts.realtime.tables import Layout, Tables
from rtb.kits.wire import realtime
from rtb.robots.lekiwi.kit import Kit as LeKiwi
from rtb.robots.turtlebot3 import devices as burgers
from rtb.robots.turtlebot3 import realtime as turtlebot3

if sys.platform != "win32":  # there these tests run in a world container, and are still collected
    import fcntl
    import resource
    import termios
    import tty

    from rtb.hosts.realtime import launcher


def linux(robot):
    """It needs Linux, not a running robot: a plain world container where this machine isn't."""
    return lambda test: pytest.mark.linux(pytest.mark.parametrize("robot", [robot])(test))


class Devices:
    """A robot's devices process, with a thread for its launcher, which hands over each tty's master and starts nothing."""

    def __init__(self, root, robot, module: str, layout, config: dict, ttys: tuple[str, ...] = (), fill=None, boxes=None):
        self.robot, self.tables, self.t_ns = robot, Tables.create(layout), 0
        if fill is not None:
            fill(self.tables)
        self.client = client.HostClient(robot, module, self.tables, config, step_ns=2_000_000, root=str(root), boxes=boxes)
        self.slaves: dict[str, int] = {}  # each tty's end that the robot's program would open
        self.stopped = threading.Event()
        self.launcher = threading.Thread(target=self._launch, args=(str(root), ttys), daemon=True)
        self.launcher.start()
        try:
            self.client.meet(30.0)
            self.client.power_on()
        except BaseException:
            self.__exit__()
            raise

    def _launch(self, root: str, ttys: tuple[str, ...]) -> None:
        while True:
            try:
                self.launched = launcher.meet(root, 0.1)
                break
            except SystemExit:
                if self.stopped.is_set():
                    return
        self.launched.recv(launcher.MAX_MESSAGE)  # `prepare`
        ptys = [os.openpty() for _ in ttys]
        self.slaves.update({path: slave for path, (_, slave) in zip(ttys, ptys)})
        prepared = json.dumps({"prepared": [{"path": path} for path in ttys]}).encode()
        socket.send_fds(self.launched, [prepared], [master for master, _ in ptys])
        for master, _ in ptys:
            os.close(master)
        while self.launched.recv(launcher.MAX_MESSAGE):  # until the world's end closes
            pass

    def run(self, seconds: float) -> dict:
        """The physics' steps for `seconds`, and the report after them."""
        for _ in range(round(seconds * 1e9 / self.client.step_ns)):
            self.client.advance(self.t_ns)
            self.t_ns += self.client.step_ns
        return self.client.report()

    def pid(self) -> int:
        return self.client._process.pid

    def __enter__(self) -> Devices:
        return self

    def __exit__(self, *_) -> None:
        self.stopped.set()
        self.client.close()
        self.tables.close()
        self.launcher.join(10.0)
        for slave in self.slaves.values():
            os.close(slave)


def lekiwi(root, units=()) -> Devices:
    kit = LeKiwi({})
    config = kit.devices_config(0)
    return Devices(root, replace(realtime("lekiwi"), units=units, reference_units=()), kit.DEVICES, kit.layout(), config,
                   (config["port"],))


def burger(root, priority: int = 0) -> Devices:
    """At rest, with no program and so no loop to judge. In the fair class unless `priority`, for this shell's rtprio limit."""
    def fill(tables) -> None:
        burgers.wheels(tables)
        tables.sample(burgers.IMU).write(0.0, 0.0, 9.80665, 0.0, 0.0, 0.0)
        tables.sample(burgers.PACK).write(12.0)

    robot = replace(turtlebot3.realtime(), units=(), reference_units=(), devices_priority=priority,
                    limits=replace(turtlebot3.LIMITS, loop=None, loop_hz=0, loop_unit=None))
    return Devices(root, robot, "rtb.robots.turtlebot3.devices", burgers.layout(),
                   {"gyro_offset": [0.0] * 3, "accel_offset": [0.0] * 3, "gyro_scale": [1.0] * 3,
                    "noise": {"bit_generator": "PCG64", "entropy": 0, "spawn_key": []}},
                   (turtlebot3.OPENCR_PORT, turtlebot3.LIDAR_PORT), fill)


# ------------------------------------------------------------------------ a devices process or a robot that fails


@pytest.mark.parametrize("how, why", [("SIGKILL", "ended"), ("SIGSTOP", "stopped answering")])
@linux("lekiwi")
def test_a_devices_process_that_fails_makes_the_run_void_and_what_it_had_said_is_kept(robot, tmp_path, monkeypatch, how, why) -> None:
    monkeypatch.setattr(client, "SILENT_NS", 1_500_000_000)  # it says a row a second
    with lekiwi(tmp_path) as served:
        healthy = served.run(1.3)
        assert healthy["devices_failed"] is None and [r["t"] for r in healthy["seconds"]] == [0, 1], healthy["seconds"]
        assert gate.judge(healthy, served.robot, 0)["void"] is None
        os.kill(served.pid(), getattr(signal, how))
        report = served.run(0.3 if how == "SIGKILL" else 2.0)
        assert why in report["devices_failed"]["why"] and report["devices_failed"]["t_s"] > 1.2, report["devices_failed"]
        assert served.client._process.poll() is not None and report["seconds"][0] == healthy["seconds"][0]
        with pytest.raises(RunVoid, match="devices_failed"):
            refuse_void({"plant": {"gate": gate.judge(report, served.robot, 0)}})


@linux("turtlebot3")
def test_a_firmware_that_is_killed_makes_the_run_void_by_its_name(robot, tmp_path) -> None:
    with burger(tmp_path) as served:
        healthy = served.run(1.3)
        assert gate.judge(healthy, served.robot, 0)["void"] is None, healthy
        asked = served.client.ask_kit({"report": True})
        assert asked["ticks"]["run"] > 1000 and asked["firmware"]["cpu_s"] > 0, asked
        os.kill(asked["firmware"]["pid"], signal.SIGKILL)
        report = served.run(0.3)
        assert "opencr" in report["devices_failed"]["why"] and "firmware crashed" in report["devices_failed"]["why"], report
        assert gate.judge(report, served.robot, 0)["void"]["failure"] == "devices_failed"


@linux("lekiwi")
def test_a_robots_container_that_ends_in_its_run_is_void_by_when_its_launcher_went(robot, tmp_path) -> None:
    with lekiwi(tmp_path) as served:
        assert served.run(1.2)["launcher_gone_s"] is None
        served.launched.shutdown(socket.SHUT_RDWR)
        report = served.run(0.3)
        assert 1.0 <= report["launcher_gone_s"] <= report["seconds"][-1]["t"] + 1, report
        void = gate.judge(report, served.robot, 0)["void"]
        assert void["failure"] == "robot_gone" and void["t_s"] == report["launcher_gone_s"], void


@linux("lekiwi")
def test_nothing_the_launchers_socket_says_ends_the_devices_process(robot, tmp_path) -> None:
    """A login that is root can reach it."""
    units = realtime("lekiwi").units
    name = units[0].name
    junk = [f'{{"exit": "{name}", "code": Infinity}}'.encode(), b"[" * 100_000, b"\xff\xfe", b"7",
            b'{"exit": ["x"], "code": 1}', b'{"exit": "nobody", "code": 1}', f'{{"exit": "{name}", "code": {{}}}}'.encode()]
    with lekiwi(tmp_path, units) as served:
        served.run(0.1)
        for message in (*junk, json.dumps({"exit": name, "code": 3}).encode()):
            served.launched.send(message)
        report = served.run(0.2)
        assert report["devices_failed"] is None and report["exits"] == {name: 3}, report
        assert report["refused"] == {"the launcher said what it doesn't say": len(junk)}, report["refused"]


STARTS = """
import time

from rtb.hosts import links


def make(layout, tables, config):
    if config.get("raises"):
        raise ValueError("a model that cannot be made")
    time.sleep(config.get("make_s", 0.0))
    models = links.Models()
    models.boot = {"firmware_wall_s": 1.25}
    return models
"""


@pytest.mark.linux
@pytest.mark.parametrize("config, hello_s, wait_s, machines, says", [
    ({"make_s": 60.0}, 0.5, 30.0, True, ("didn't say hello in 0.5 s and runs still", "s of CPU used")),
    ({}, 30.0, 0.3, True, ("the robot's launcher didn't come", '"firmware_wall_s": 1.25')),
    ({"raises": True}, 30.0, 30.0, False, ("ValueError: a model that cannot be made",))], ids=["slow", "no launcher", "broken"])
def test_a_start_the_machine_was_too_slow_for_is_tried_again_and_a_broken_one_is_not(
        tmp_path, monkeypatch, config, hello_s, wait_s, machines, says) -> None:
    module = tmp_path / "starts_devices.py"
    module.write_text(STARTS, encoding="utf-8")
    monkeypatch.setattr(client, "CLOSE_S", 0.2)
    monkeypatch.setattr(client, "HELLO_S", hello_s)
    with closing(Tables.create(Layout())) as tables:
        host = client.HostClient(Realtime("world", 1, "64m", (), ()), str(module), tables, config, step_ns=2_000_000,
                                 root=str(tmp_path))
        with closing(host), pytest.raises(RuntimeError) as failed:
            host.meet(wait_s)
        assert host._process.poll() is not None, "a process left behind"
    assert isinstance(failed.value, BootFailed) is machines and all(said in str(failed.value) for said in says), failed.value


@linux("turtlebot3")
def test_the_burgers_devices_process_never_runs_without_its_real_time_priority(robot, tmp_path) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
    resource.setrlimit(resource.RLIMIT_RTPRIO, (0, hard))  # as in a world given none
    try:
        with pytest.raises(RuntimeError, match=f"could not take SCHED_FIFO priority {turtlebot3.DEVICES_PRIORITY}.*--ulimit rtprio="):
            burger(tmp_path, turtlebot3.DEVICES_PRIORITY)
    finally:
        resource.setrlimit(resource.RLIMIT_RTPRIO, (soft, hard))


@pytest.mark.host
def test_the_priority_is_taken_before_the_kits_models_are_made_so_that_a_firmwares_process_inherits_it(monkeypatch) -> None:
    done = []
    monkeypatch.setattr(devices, "realtime", lambda priority: done.append(("priority", priority)))
    monkeypatch.setattr(devices, "module", lambda name: SimpleNamespace(make=lambda *made: done.append("made") or Models()))
    monkeypatch.setattr(devices, "_serve", lambda *args: None)
    mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with mine, theirs, closing(Tables.create(burgers.layout())) as tables:
        mine.send(json.dumps({"start": {"robot": turtlebot3.realtime().to_json(), "layout": burgers.layout().to_json(),
                                        "module": "kit", "config": {}}}).encode())
        devices.run(theirs, tables.fd, None)
    assert done == [("priority", turtlebot3.DEVICES_PRIORITY), "made"]


@pytest.mark.host
def test_a_robot_with_a_login_may_not_run_its_devices_ahead_of_the_machine() -> None:
    """Nothing bounds what a login's flood of a tty costs."""
    with pytest.raises(ValueError, match=r"a robot with a login .* may not declare devices_priority 10: .*no budget"):
        replace(realtime("so101"), devices_priority=10)
    with pytest.raises(ValueError, match="1 to 99"):
        replace(turtlebot3.realtime(), devices_priority=100)


# ------------------------------------------------------------------------ how long the world took to answer a tty


class Answers:
    """A tty's device, which answers each write `delay_ns` after it reaches the host."""

    tty = SimpleNamespace(path="/dev/answers")

    def __init__(self):
        self.delay_ns, self.queue, self.busy = 0, [], 0

    def write(self, end, t_ns, data):
        self.queue.append((t_ns + self.delay_ns, b"status"))
        return []

    def due(self, end, t_ns):
        out = [answer for answer in self.queue if answer[0] <= t_ns]
        self.queue = [answer for answer in self.queue if answer[0] > t_ns]
        return out

    def next_ns(self, end):
        return self.queue[0][0] if self.queue else None

    def busy_ns(self, end):
        return self.busy


class Wire:
    """The Burger's host, whose `wait_ms` is 32.1, on a pty and a clock of the test's."""

    def __init__(self, tmp_path, monkeypatch):
        self.now = 10**12
        monkeypatch.setattr(world.time, "monotonic_ns", lambda: self.now)
        self.host = world.Host(turtlebot3.realtime(), Models(), root=str(tmp_path))
        self.host.t0 = self.now
        self.host._row = self.host._new_row(0)
        self.master, self.slave = os.openpty()
        os.set_blocking(self.master, False)
        tty.setraw(self.slave)
        self.s = world._Serial(Answers(), self.master, node=0)
        self.link = self.s.link

    def ask(self, device_ms: float = 0.0) -> None:
        """The program's write, read by the host now, which the device answers after `device_ms`."""
        self.link.delay_ns = round(device_ms * 1e6)
        os.write(self.slave, b"w")
        self.host._on_tty(self.s)

    def wait(self, ms: float) -> None:
        self.now += round(ms * 1e6)

    def answers(self) -> int:
        """The answers that the host sends now."""
        self.host._deliver(self.s, self.now)
        data = b""
        while select.select([self.slave], [], [], 0)[0]:
            data += os.read(self.slave, 64)
        assert data == b"status" * (len(data) // 6), data
        return len(data) // 6

    def stall(self, ms: float, held_ms: float | None = None) -> None:
        """The process is off its CPU for `ms`, its tty held for the first `held_ms` by what its program had sent."""
        began = self.now - self.host.t0
        if held_ms is not None:
            self.link.busy = began + round(held_ms * 1e6) + world.AHEAD_NS
            assert self.answers() == 0
        self.host._unseen_from = began
        self.wait(ms)


def held(*each_ms):
    def script(wire) -> None:
        for ms in each_ms:
            wire.ask()
            wire.wait(ms)
            assert wire.answers() == 1
    return script


def one_after_another(wire) -> None:
    wire.ask(1.0)
    wire.wait(36)
    wire.ask(1.0)  # its program gave up on the first and asks again
    wire.wait(4)
    assert wire.answers() == 2


def unanswered_first(wire) -> None:
    wire.ask(1e9)
    wire.link.queue.clear()  # a sync write has no answer
    wire.wait(20)
    wire.ask(1.0)
    wire.wait(31)
    assert wire.answers() == 1


def device_takes(device_ms, sent_ms):
    def script(wire) -> None:
        wire.ask(device_ms)
        wire.wait(sent_ms)
        assert wire.answers() == 1
    return script


def stalled(ms, held_ms=None):
    def script(wire) -> None:
        wire.stall(ms, held_ms)
        device_takes(1.0, 1)(wire)
    return script


def streams(wire) -> None:
    wire.s.judged = False
    held(50)(wire)


@pytest.mark.parametrize("script, in_a_row, most_in_a_row, longest_ms", [
    pytest.param(held(31), 0, 0, 31.0, id="on time"),
    pytest.param(held(33), 1, 1, 33.0, id="late"),
    pytest.param(held(33, 33, 31), 0, 2, 33.0, id="on time after two late"),
    pytest.param(one_after_another, 0, 1, 40.0, id="each by the request it answers"),
    pytest.param(unanswered_first, 0, 0, 31.0, id="after a write that wants no answer"),
    pytest.param(device_takes(40.0, 40), 0, 0, 40.0, id="late by the device's own time"),
    pytest.param(device_takes(30.0, 33), 1, 1, 33.0, id="late by the world's"),
    pytest.param(stalled(40), 1, 1, 41.0, id="asked while the process was stalled"),
    pytest.param(stalled(40, held_ms=5), 1, 1, 36.0, id="its wire full for the stall's start"),
    pytest.param(stalled(40, held_ms=30), 0, 0, 11.0, id="its wire full for most of the stall"),
    pytest.param(stalled(40, held_ms=60), 0, 0, 1.0, id="its wire full past the stall"),
    pytest.param(streams, 0, 0, 0.0, id="a device that streams and answers nothing"),
])
@linux("lekiwi")
def test_an_answer_is_late_by_the_worlds_part_of_its_programs_wait(robot, tmp_path, monkeypatch, script, in_a_row, most_in_a_row,
                                                                    longest_ms) -> None:
    wire = Wire(tmp_path, monkeypatch)
    try:
        script(wire)
        assert (wire.s.late, wire.host._row.late_run, wire.host._row.answer_ns / 1e6) == (in_a_row, most_in_a_row, longest_ms)
        assert not wire.s.owed or script is streams
    finally:
        os.close(wire.master)
        os.close(wire.slave)


@linux("lekiwi")
def test_a_ttys_refused_frames_and_its_models_own_failures_are_counted_apart(robot, tmp_path, monkeypatch) -> None:
    def broken(*_):
        raise IndexError("the model's own")

    wire = Wire(tmp_path, monkeypatch)
    wire.host.open_gap()
    wire.link.write = lambda *_: [Refusal("not modelled"), Accepted(), Failure(KeyError("the model's own"))]
    wire.ask()
    wire.link.write = wire.link.due = broken
    wire.ask()
    assert wire.answers() == 0
    for said in (wire.host._row.said(), wire.host.gap_so_far()):
        assert (said["tty_refused"], said["tty_failed"]) == (1, 3), said
    assert wire.host.refused == {"/dev/answers: refused": 1, "/dev/answers: KeyError": 1, "/dev/answers: IndexError": 2}


# ------------------------------------------------------------------------ a program at a device

PING = r"""
import os, select, sys, termios, time, tty
fd, end = int(sys.argv[1]), time.monotonic() + float(sys.argv[2])
tty.setraw(fd)
speed = termios.tcgetattr(fd)
speed[4] = speed[5] = termios.B1000000
termios.tcsetattr(fd, termios.TCSANOW, speed)
sent = answered = 0
while time.monotonic() < end:
    began, got = time.monotonic(), b""
    os.write(fd, bytes([0xFF, 0xFF, 1, 2, 0x01, 0xFB]))  # servo 1: STS3215's PING
    sent += 1
    while len(got) < 6 and select.select([fd], [], [], 0.2)[0]:
        got += os.read(fd, 16) or sys.exit("its tty is gone")
    answered += len(got) == 6
    time.sleep(max(0.0, began + 0.005 - time.monotonic()))
print(sent, answered)
"""


@contextmanager
def pinging(served: Devices, seconds: float):
    """A program that pings a servo every 5 ms for `seconds`: yields a function that waits for how many it sent, and how
    many were answered."""
    slave = served.slaves[served.robot.nodes[0].path]
    with subprocess.Popen([sys.executable, "-c", PING, str(slave), str(seconds)], pass_fds=[slave], stdout=subprocess.PIPE,
                          text=True) as ping:
        try:
            yield lambda: tuple(map(int, ping.communicate(timeout=30)[0].split()))
        finally:
            ping.kill()


@linux("lekiwi")
def test_the_devices_are_served_while_the_physics_steps_nothing(robot, tmp_path) -> None:
    """The gap in which an episode is made, held to 0.1 s: a call that waited for the physics would take that long."""
    with lekiwi(tmp_path) as served, pinging(served, 1.3) as counts:
        served.run(0.5)
        served.client.open_gap()
        assert served.client.gap_so_far(), "the devices process has not read that the gap is open"
        end = time.perf_counter() + 0.1
        while time.perf_counter() < end:
            pass
        served.client.close_gap()
        report = served.run(0.5)
        sent, answered = counts()
    gap = report["gap"]
    assert gap["to_s"] - gap["from_s"] > 0.099 and 0 < gap["answer_ms"] < 50, gap
    assert sent == answered > 150, (sent, answered)
    assert gate.judge(report, served.robot, round(gap["to_s"] * 1e9))["void"] is None, report


@pytest.mark.parametrize("stall_ms, void", [(40, "answer_missed"), (150, "devices_late")])
@linux("lekiwi")
def test_a_devices_process_off_its_cpu_shows_in_its_row_and_voids_the_run(robot, tmp_path, stall_ms, void) -> None:
    with lekiwi(tmp_path) as served, pinging(served, 3.0) as counts:
        def stall() -> None:
            time.sleep(1.3)
            os.kill(served.pid(), signal.SIGSTOP)
            time.sleep(stall_ms / 1e3)
            os.kill(served.pid(), signal.SIGCONT)

        thread = threading.Thread(target=stall)
        thread.start()
        report = served.run(2.5)
        thread.join()
        counts()
    rows = {r["t"]: r for r in report["seconds"]}
    assert stall_ms <= rows[1]["unread_ms"] < stall_ms + 30.0, rows
    assert max(r["unread_ms"] for t, r in rows.items() if t != 1) < stall_ms - 5.0, rows
    assert rows[1]["late_run"] >= 1 and rows[1]["answer_ms"] >= stall_ms, rows[1]
    verdict = gate.judge(report, served.robot, 0)
    assert verdict["void"]["failure"] == void and verdict["scored"] == [], verdict


BOXES, FRAME_BYTES, CHIP = ("/dev/spidev0.0", "/dev/spidev0.1"), 132, 0x28
BOXED = Realtime("lekiwi", cpus=1, memory="1g", units=(),
                 nodes=(*(Mailbox(path, "dialout", FRAME_BYTES, 176_000, 6_000_000) for path in BOXES),
                        I2c("/dev/i2c-1", "dialout", bus_hz=100_000, nack_errno=121)))
FLOOD = rf"""
import socket, struct, sys, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
s.connect(sys.argv[1])
s.send(struct.pack("<I", 2))  # the I2C bus's node, by its place in the table
s.recv(64)
read = struct.pack("<BxH", 2, 1) + struct.pack("<HHH", {CHIP}, 1, 4)
start = time.monotonic()
n = 0
while time.monotonic() < start + 0.5:
    for _ in range(16):  # at once, so that the round trip is not what limits the flood
        s.send(read)
    for _ in range(16):
        s.recv(64)
    n += 16
print(n, 1000 * (time.monotonic() - start))
"""


class Plant:
    """The physics' side of the mailboxes: each reply says how many were published for its mailbox."""

    def __init__(self):
        self.published, self.commands = dict.fromkeys(BOXES, 0), []

    def publish(self, path: str, t_ns: int) -> bytes:
        self.published[path] += 1
        return struct.pack("<I", self.published[path]).ljust(FRAME_BYTES, b"\0")

    def command(self, path: str, frame: bytes, t_ns: int) -> None:
        self.commands.append((path, bytes(frame)))


@linux("lekiwi")
def test_a_program_reads_the_physics_mailboxes_and_can_neither_change_them_nor_flood_a_bus(robot, tmp_path) -> None:
    plant, size = Plant(), 2 * MAILBOX_BYTES
    standin = str(REPO / "tests" / "fixtures" / "realtime_standin_devices.py")
    with (Devices(tmp_path, BOXED, standin, Layout(), {"chip": CHIP, "answer": "rtb!"}, boxes=plant) as served,
          socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as link):
        served.run(0.05)
        link.connect(str(tmp_path / "devices.sock"))
        link.send(struct.pack("<I", 0))  # the first mailbox's node
        _, (published, commands), _, _ = socket.recv_fds(link, 64, 4)
        steps = 1 + 25  # one at the power-on, and one at each step
        seen = mmap.mmap(published, size, mmap.MAP_SHARED, mmap.PROT_READ)
        for base in (0, MAILBOX_BYTES):
            assert struct.unpack_from("<I", seen, base)[0] == steps
            assert struct.unpack_from("<I", seen, base + MAILBOX_HEAD + (steps % SLOTS) * FRAME_BYTES)[0] == steps
        for call, args in ((os.ftruncate, (published, 0)), (os.ftruncate, (commands, 0)),
                           (mmap.mmap, (published, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE))):
            with pytest.raises(PermissionError):
                call(*args)

        mine, frame = mmap.mmap(commands, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE), bytes(range(FRAME_BYTES))
        seq = struct.unpack_from("<I", mine, 0)[0] + 1
        at = MAILBOX_HEAD + (seq % SLOTS) * FRAME_BYTES
        mine[at:at + FRAME_BYTES] = frame
        struct.pack_into("<I", mine, 0, seq)
        served.run(0.01)
        assert plant.commands == [(BOXES[0], frame)], plant.commands

        with subprocess.Popen([sys.executable, "-c", FLOOD, str(tmp_path / "devices.sock")], stdout=subprocess.PIPE, text=True) as flood:
            report = served.run(0.6)
            answered, took_ms = map(float, flood.communicate(timeout=30)[0].split())
        assert 0.5 * world.SERVED_PER_MS * took_ms < answered <= world.SERVED_PER_MS * (took_ms + 2), (answered, took_ms)
        assert report["seconds"][0]["arrived"][:2] == [1, 0] and report["refused"] == {} and report["devices_failed"] is None, report


# ------------------------------------------------------------------------ a serial port's lock (launcher.py)

PORT = os.O_RDWR | getattr(os, "O_NOCTTY", 0)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux PTY ownership")
def test_a_serial_ports_lock_lasts_until_the_last_that_holds_it_closes_it_or_dies(tmp_path) -> None:
    from rtb.hosts.links import Tty

    path = str(tmp_path / "port")
    with closing(Tty(path)), closing(launcher.SerialOwners(path)) as owners:
        other, lock = os.open(path, PORT), os.open(path, PORT)
        fcntl.ioctl(lock, termios.TIOCEXCL)
        with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], pass_fds=(lock,), stdin=subprocess.PIPE) as child:
            os.close(lock)
            os.close(other)
            owners.drain()
            with pytest.raises(OSError, match="busy"):
                os.open(path, PORT)
            child.kill()
        for _ in range(2):  # and again on the same terminal
            owners.drain()
            lock = os.open(path, PORT)
            fcntl.ioctl(lock, termios.TIOCEXCL)
            os.close(lock)
        owners.drain()
        os.close(os.open(path, PORT))


@pytest.mark.parametrize("robot", ["b601"])  # so its stack is given it (tests/world_lane.py)
def test_a_serial_port_is_watched_when_the_machines_root_has_no_watcher_left(robot, tmp_path) -> None:
    """Root has 128 inotify instances for the whole machine, which many trials' containers take. This takes them all, for a
    moment."""
    import ctypes

    from rtb.hosts.links import Tty

    path, held, libc = str(tmp_path / "port"), [], ctypes.CDLL(None)
    with closing(Tty(path)):
        try:
            while (fd := libc.inotify_init1(0)) >= 0:
                held.append(fd)
            owners = launcher.SerialOwners(path)
        finally:
            for fd in held:
                os.close(fd)
        with closing(owners):
            assert held and os.geteuid() == 0
            lock = os.open(path, PORT)
            fcntl.ioctl(lock, termios.TIOCEXCL)
            os.close(lock)
            owners.drain()
            os.close(os.open(path, PORT))
