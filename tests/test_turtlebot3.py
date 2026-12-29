"""The TurtleBot3 Burger (rtb/robots/turtlebot3): what its servos, its lidar and its USB port hand the physics and the
programs, and, in stacks of its own, ROBOTIS's code against a late board and a late world. The real clock gives no two
runs alike, so a stack's checks are outcomes with bands, of a run that counts (`until_counted`). Its h1-go reference
(tests/test_cases.py) and its sealed ROS 2 run (tests/test_seal.py) boot and drive it."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import turtlebot3_bench
from realtime_stall import Stall
from test_kits import held_is_only_lag, left_alone, ticks

from rtb.core.runner import RunVoid, until_counted
from rtb.hosts import docker_cli
from rtb.hosts.links import PROGRAM, Refusal, Tty
from rtb.hosts.realtime.kit import Clock
from rtb.hosts.realtime.tables import DEVICES, PLANT, Tables
from rtb.kits.dynamixel import DATA_LIMIT, HEADER, READ, STATUS, SYNC_READ, WRITE, decode, packet
from rtb.kits.lds03 import COMMAND, COMMAND_NS, LDS03, N, SAMPLE_NS, START, Port, Raycaster, stream_sink
from rtb.kits.surfaces import Floors
from rtb.record.senses import hits
from rtb.robots.turtlebot3 import devices as td
from rtb.robots.turtlebot3 import kit as turtlebot3
from rtb.robots.turtlebot3 import realtime as tr
from rtb.trial import trial as seal

D2A_SYNC_READ_TIMEOUT_NS = 100_000_000  # Dynamixel2Arduino 0.6.2's default for the motor driver's sync read (master.h)
UNDER_MS, OVER_MS = 23, 33  # the `late<ms>` holds either side of `wait_ms`
EXTRA_MS = (3.5, 7.1)  # what an answer took beyond its hold: 3.81 to 5.78 ms measured
HELD_S = 0.2  # the physics thread's hold; the gate's limit is 75 ms
STAMP_LEAD_S = 0.002  # how long before its stamp in `usb()` a request may have been written: 0.1 ms measured, 1 ms on a full machine
WRITE_TIMEOUT_S = 0.03411  # DynamixelSDK 4.0.3's, for an 11-byte status
BOARD_MS = 6.1  # the board's slowest modelled answer, the velocity WRITE's status


# ---------------------------------------------------------------- its devices, with no stack


@pytest.fixture
def tables() -> tuple[Tables, Tables]:
    """The physics' side of the Burger's tables, and the devices process's."""
    memory = bytearray(td.layout().size)
    return Tables(td.layout(), memory, PLANT), Tables(td.layout(), memory, DEVICES)


def test_every_return_of_the_lidars_ring_lands_on_the_walls_it_measured_wherever_the_robot_stands():
    """The scan as a viewer draws it (rtb/record/senses.py), from the robot's pose, in a room whose walls are known."""
    kit, model, data = turtlebot3_bench.bound(relay=True)
    index = {"streams": kit.senses_index()}
    # what `start` gives it beside the robot's programs, the head measuring exactly
    kit.lidar = LDS03(Raycaster(model, data, "tb3/lidar", Floors(), kit.base_id), lambda at, packet: None)
    kit.servos = {i: SimpleNamespace(value=lambda register: 0) for i in (1, 2)}
    kit.host, kit.clock = SimpleNamespace(t0=0), Clock(0, episode=True)
    kit.lidar.command(0, START)
    x0, x1, y0, y1 = turtlebot3_bench.ROOM
    free = model.joint("tb3/base_joint").qposadr[0]
    for t_ns, (x, y, yaw) in ((300_000_000, (0.0, 0.0, 0.0)), (500_000_000, (0.7, -0.4, 0.6))):
        data.qpos[free:free + 2] = x, y
        data.qpos[free + 3:free + 7] = math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)
        mujoco.mj_forward(model, data)
        kit.lidar.measure(t_ns)
        line = kit.senses()
        newest = COMMAND_NS + (t_ns - COMMAND_NS) // (N * SAMPLE_NS) * N * SAMPLE_NS  # the newest whole ring's last sample
        assert line["scan"]["t"] == round(newest / 1e9, 3), line["scan"]["t"]
        points = hits(index, line, [x, y, 0.0, yaw])
        assert len(points) == N, "every sample is a return: the walls are within its range"
        off = max(min(abs(px - x0), abs(px - x1), abs(py - y0), abs(py - y1)) for px, py in points)
        assert off < 0.002, f"a return {off * 1000:.1f} mm off the walls (the packet's mm rounds by 0.5)"


def test_a_wheels_goal_the_firmware_wrote_is_the_physics_and_a_power_up_keeps_what_the_physics_wrote(tables):
    """Wheel 2 is in reverse Drive Mode, so the physics reads its goal with the other sign. A goal past the Velocity
    Limit of 265 is refused, and leaves the last one."""
    plant = td.wheels(tables[0])
    devices = [td.Wheel.over(tables[1].registers(td.wheel_file(i))) for i in (1, 2)]
    for servo in devices:
        assert servo.write(104, (100).to_bytes(4, "little", signed=True)) == 0  # Goal Velocity
    assert [w.goal_velocity for w in plant] == [100, -100]
    assert devices[0].write(104, (300).to_bytes(4, "little", signed=True)) == DATA_LIMIT
    assert plant[0].value("GOAL_VELOCITY") == 100
    plant[0].sense(position=5, velocity=7, load=1, voltage=120, temperature=25)
    devices[0].power_up()
    assert (plant[0].value("PRESENT_POSITION"), plant[0].value("PRESENT_VELOCITY")) == (5, 7)
    assert plant[0].value("GOAL_VELOCITY") == 0


def test_the_lidars_packets_and_commands_reach_its_driver_and_its_head_as_they_were_made(tables):
    plant_side, devices_side = tables
    port = Port(devices_side.stream(td.SCAN), devices_side.stream(td.LIDAR_COMMANDS))
    cast = lambda angles: 2.0 + 0.5 * np.sin(3 * angles)  # noqa: E731 (a room both heads see)
    made = []
    head = LDS03(cast, stream_sink(plant_side.stream(td.SCAN)))
    plain = LDS03(cast, lambda at, data: made.append((at, data)))
    assert port.command(0, bytes.fromhex("AA55F00E")) == [Refusal("the LDS-03 has no command aa55f00e")]
    assert plant_side.stream(td.LIDAR_COMMANDS).take() is None
    port.command(1_000, START)
    record = COMMAND.unpack(plant_side.stream(td.LIDAR_COMMANDS).take())
    head.command(*record)
    plain.command(1_000, START)
    for lidar in (head, plain):
        lidar.measure(400_000_000)
    assert len(made) > 10 and port.due(made[0][0] - 1) == []
    assert port.due(10**9) == made and plant_side.stream(td.SCAN).dropped == 0


def test_the_opencrs_port_closes_when_turtlebot3_node_dies_and_at_no_other_programs_end(tmp_path):
    """The board sees its host gone, as on the robot."""
    port = td.AcmPort(Tty(str(tmp_path / "ttyACM0")))
    models = SimpleNamespace(opencr=SimpleNamespace(usb=port))
    try:
        port.write(PROGRAM, 1_000, b"\xff")  # the node's first write opens it
        td.Devices.exited(models, "coin_d4_driver", 0, 2_000)
        port.requests(1, 1_000_000)
        assert port.lines.opens == 1
        td.Devices.exited(models, "turtlebot3_node", 0, 2_000_000)
        port.requests(1_000_000, 3_000_000)
        assert port.lines.opens == 0
    finally:
        port.tty.close()


def test_what_the_node_and_the_board_send_reaches_the_other_at_its_own_time_and_a_late_world_holds_one_answer(monkeypatch):
    """The board's clock leads the host's. A port's class request goes to the firmware before the bytes that arrive with it."""
    lead, at = 300_000, 400_000
    velocity = packet(200, WRITE, bytes(26))  # its address and six floats
    ping, status = packet(200, 1), packet(200, STATUS, b"\0")
    given, heard, slept, sent = [], [], [], []

    class Board:
        fw = SimpleNamespace(n=0)

        def tick(self, readings, segments):
            self.fw.n += 1
            given.extend(segments)
            answers = [(t + 1000, status) for link, t, _ in segments if link == td.LINK_USB]
            return SimpleNamespace(tick=self.fw.n - 1, dxl_power=1, usb_in=answers)

    def taken(kind, t1):
        out = [(t, data) for link, t, data in sent if link == kind]
        sent[:] = [row for row in sent if row[0] != kind]
        return out

    models = td.Devices.__new__(td.Devices)  # without its firmware
    models.opencr = td.OpenCR(Board(), lead, False)
    models.opencr.usb = SimpleNamespace(requests=lambda t0, t1: taken(td.LINK_USB_CONTROL, t1),
                                        due=lambda end, t1: taken(td.LINK_USB, t1),
                                        write=lambda end, t, data: heard.append((t, data)))
    models._readings, models._power, models.bus, models.faults = lambda: None, lambda done: None, None, []
    monkeypatch.setattr(td.time, "sleep", slept.append)

    def ticked(*rows):
        given[:], heard[:], slept[:], sent[:] = [], [], [], rows
        models.tick(models.opencr.next_ns())
        return list(given), list(heard), list(slept)

    both = (td.LINK_USB, at, ping), (td.LINK_USB_CONTROL, at, b"open")
    assert ticked(*both) == ([(td.LINK_USB_CONTROL, at + lead, b"open"), (td.LINK_USB, at + lead, ping)],
                             [(at + 1000, status)], [])
    models.asked({"fault": "late5", "t_ns": 0})
    assert [ticked((td.LINK_USB, at, data))[1:] for data in (ping, velocity, velocity)] == [
        ([(at + 1000, status)], []), ([(at + 1000, status)], [0.005]), ([(at + 1000, status)], [])]


# ---------------------------------------------------------------- its programs, each run a stack of its own


@pytest.fixture(scope="module")
def images() -> None:
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    turtlebot3.model_dir()  # the world's image takes assets/cache as it is, and its containers have no network
    seal.build("world")
    seal.build("turtlebot3")


class Run:
    """A bench run (tests/turtlebot3_bench.py): its bench.json (`r`) and its folder (`out`), its records' times in
    seconds of the episode."""

    def __init__(self, out: Path, seconds: float, fault: str):
        self.out, self.r = out, turtlebot3_bench.run(out, seconds=seconds, faults=[(fault, 2.0)])
        self.report = self.r.get("report") or {}
        self.gate = self.report.get("gate") or {}
        self.died = "turtlebot3_node" in (self.report.get("exits") or {})

    def _records(self, name: str):
        for ln in (self.out / "robot" / "turtlebot3" / name).read_text(encoding="utf-8").splitlines():
            at, way, raw = ln.split()
            yield (int(at) - self.r["episode_host_ns"]) / 1e9, way, bytes.fromhex(raw)

    def topics(self) -> dict[str, list[tuple[float, list[float]]]]:
        """What the driver heard in the episode, by kind: (t, numbers)"""
        got: dict[str, list] = {"odom": [], "battery": []}
        for ln in (self.out / "robot" / "driver.log").read_text(encoding="utf-8").splitlines():
            at, kind, *numbers = ln.split()
            if kind in got and 0 <= (t := (int(at) - self.r["episode_mono_ns"]) / 1e9) <= self.r["ended_s"]:
                got[kind].append((t, [float(x) for x in numbers]))
        return got

    def bus(self) -> list[tuple[float, str, int, int, bytes]]:
        """Every Dynamixel packet on the servos' bus: (t at its tick, "h2s" | "s2h", id, instruction, body)"""
        return [(t, way, *decode(raw)) for t, way, raw in self._records("bus.log")]

    def usb(self) -> list[tuple[float, str, int, int, bytes]]:
        """Every Dynamixel packet on the OpenCR's USB link: (t of its last segment, ">" OUT | "<" IN, id, instruction,
        body), each way's bytes joined in order"""
        bufs = {">": bytearray(), "<": bytearray()}
        rows = []
        for t, way, raw in self._records("usb.log"):
            if way not in bufs:
                continue  # cdc-acm's class requests
            buf = bufs[way]
            buf += raw
            while len(buf) >= 7:
                start = buf.find(HEADER)
                if start < 0:
                    break
                del buf[:start]
                end = 7 + int.from_bytes(buf[5:7], "little")
                if len(buf) < end:
                    break
                rows.append((t, way, *decode(bytes(buf[:end]))))
                del buf[:end]
        return rows


def bench(out: Path, seconds: float, fault: str) -> Run:
    """The bench's run with `fault` made at 2 s, again until it counts. A node that dies on a healthy host is scored, so
    that run counts."""
    tries = iter(range(1, 100))

    def once() -> Run:
        run = Run(out / f"try{next(tries)}", seconds, fault)
        if void := run.gate.get("void"):
            raise RunVoid([{**void, "worst": run.gate.get("worst"), "case": f"bench {fault}", "robot": "turtlebot3",
                            "seed": 0}])
        return run

    return until_counted(once)


def sync_reads(run: Run) -> list[tuple[float, list[int]]]:
    """Each SYNC READ the firmware sent, with the IDs whose statuses came back before its next instruction"""
    passes: list = []
    answering = False
    for t, way, i, inst, _ in run.bus():
        if way == "h2s":
            answering = inst == SYNC_READ
            if answering:
                passes.append((t, []))
        elif answering and inst == STATUS:
            passes[-1][1].append(i)
    return passes


def misread(run: Run) -> tuple | None:
    """The first state the node published that no board gave it, if any: a WRITE's status that comes after the node's
    timeout lands in its next READ, so the node publishes a pack of millions of volts and an odom that jumps. A pack
    outside 5-13 V, or an odom step over 5 cm in its 50 ms (the Burger's top speed goes 1.1 cm), is one."""
    seen = run.topics()
    for t, (volts,) in seen["battery"]:
        if not 5.0 <= volts <= 13.0:
            return t, "battery", volts
    for (_, a), (t, b) in zip(seen["odom"], seen["odom"][1:]):
        if math.dist(a, b) > 0.05:
            return t, "odom", (a, b)
    return None


def death_is_certain(run: Run) -> bool | None:
    """Whether the board's late statuses must end the node (True), cannot (False), or fall within the stamps' accuracy
    (None).

    The node asks in turn: a request clears the port, sends, and takes the first status packet to come within its
    timeout, whichever request it answers. After a late answer each status is one request late, until requests and
    replies fall into step again. A WRITE's buffer holds an 11-byte status (DynamixelSDK 4.0.3's `writeTxRx`:
    `rxpacket[11]`), so a table READ's, of 183 bytes, that comes first in a WRITE's wait smashes the stack."""
    requests = [(t, inst) for t, way, _, inst, _ in run.usb() if way == ">" and inst in (READ, WRITE)]
    statuses = [(t, len(body)) for t, way, _, inst, body in run.usb() if way == "<" and inst == STATUS]

    def ends(early_s: float) -> bool:
        for t, inst in requests:
            first = next(((at, n) for at, n in statuses if at > t - early_s), None)
            if inst == WRITE and first and first[0] - t + early_s <= WRITE_TIMEOUT_S and first[1] > 1:
                return True
        return False

    said = {ends(STAMP_LEAD_S * k / 4) for k in range(5)}
    return said.pop() if len(said) == 1 else None


def counted(run: Run) -> None:
    """The run ended as the bench asked, and counted"""
    assert run.r["status"] == "ok", (run.r["status"], run.r.get("error"), run.report.get("exits"))
    assert run.gate["void"] is None and not run.gate["scored"], run.gate
    assert not run.report.get("exits"), run.report["exits"]


@pytest.mark.manual
@pytest.mark.stack
def test_a_dropped_sync_read_status_stalls_the_firmware_100_ms_and_the_nodes_late_replies_end_it(images, tmp_path):
    """ID 2's status is dropped once. The firmware waits out its library's timeout, and ROBOTIS's node, which waits
    about 35 ms, reads the late replies out of step until one smashes its stack: the robot's own end, scored and never
    voided. Where in the node's cycle the stall falls is the wall's to say, and at a few phases (1 run in 12) it lives,
    so the run is held to the SDK's rule on the USB link's own records."""
    run = bench(tmp_path, 5.0, "drop2")
    passes = sync_reads(run)
    short = [p for p in passes if p[1] != [1, 2]]
    # the fault reaches the devices process as of a moment a step before the episode's 2 s, a few ticks more if it lagged
    first = 2.0 - (turtlebot3.STEP_NS + 3 * turtlebot3.TICK_NS) / 1e9
    assert len(short) == 1 and short[0][1] == [1] and first <= short[0][0] < 2.02, short
    on = next(t for t, way, *_ in run.bus() if way == "h2s" and t > short[0][0])  # the firmware goes on
    waited_ns = round((on - short[0][0]) * 1e9)
    assert abs(waited_ns - D2A_SYNC_READ_TIMEOUT_NS) <= turtlebot3.TICK_NS, waited_ns
    assert passes[passes.index(short[0]) + 1][1] == [1, 2]

    certain = death_is_certain(run)
    assert certain is None or run.died == certain, (certain, run.r["status"])
    if not run.died:
        return counted(run)
    assert (run.r["status"], run.r["code"]) == ("node_exited", -6), run.r  # SIGABRT, glibc's __stack_chk_fail
    assert "*** stack smashing detected ***" in (run.out / "robot" / "turtlebot3_node.log").read_text("utf-8", "replace")
    assert run.gate["void"] is None, run.gate
    assert [(s["failure"], s["why"].split()[0]) for s in run.gate["scored"]] == [("died", "turtlebot3_node")], run.gate
    last = max(t for t, way, *_ in run.usb() if way == ">")  # its last write; its exit comes once the kernel has its core
    assert short[0][0] < last <= on + 0.5, (short, on, last)


@pytest.mark.manual
@pytest.mark.stack
def test_an_answer_that_takes_longer_than_wait_ms_voids_the_run_and_no_run_that_counts_has_the_node_misread_or_die(
        images, tmp_path):
    """The gate's `wait_ms` against DynamixelSDK's packet timeout, where the margin is least: the answer to the node's
    velocity WRITE, whose timeout is its shortest (34.1 ms) and whose answer is the board's slowest. Held a few ms under
    the limit the run counts and the node reads in step; held past it, the run is void."""
    wait = tr.LIMITS.wait_ms
    assert UNDER_MS + EXTRA_MS[1] < wait < OVER_MS + EXTRA_MS[0], wait
    with ThreadPoolExecutor(2) as pool:  # two stacks at once
        under, over = pool.map(lambda ms: Run(tmp_path / f"late{ms}", 4.0, f"late{ms}"), (UNDER_MS, OVER_MS))
    for run in (under, over):
        assert any(f.startswith("held@") for f in run.report.get("faults", ())), run.report.get("faults")
        assert run.gate["void"] is not None or not (run.died or misread(run)), (run.died, misread(run), run.gate)
    assert over.gate["void"] and over.gate["void"]["failure"] == "answer_missed", over.gate
    if under.gate.get("void"):  # the machine's own: again
        under = bench(tmp_path / "again", 4.0, f"late{UNDER_MS}")
    counted(under)
    assert misread(under) is None, misread(under)


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["turtlebot3"])  # no `host` or `linux` mark: the world lane runs it, a stack of its own
def test_left_alone_it_has_not_moved_then_driven_with_its_physics_thread_held_200_ms_every_answer_is_on_time(robot):
    """One stack, one episode: the Burger left alone (test_kits.py's `left_alone`), then sent cmd_vel standing still,
    with its physics thread held 200 ms. The devices process answers from the tables, so no answer takes 5 ms more than
    the board's slowest, the node keeps its rate, and the run's only mark is the lag, which voids it."""
    still = [{"verb": "cmd_vel", "linear.x": 0.0, "angular.z": 0.0}]  # each one the node writes to the board

    def held(ep):
        kit = ep.plant.adapter
        ticks(ep, 3.0, still)
        stall = Stall(kit, HELD_S * 1000, kit.data.time)
        ticks(ep, 3.0, still)
        # 29: turtlebot3_node's writes, the least a healthy second shows
        report = held_is_only_lag(kit, stall, answer_ms=min(BOARD_MS + 5.0, tr.LIMITS.wait_ms), writes=29)
        assert report["refused"] == {}, report["first_refusals"]

    left_alone(robot, after=held, counted=False)
