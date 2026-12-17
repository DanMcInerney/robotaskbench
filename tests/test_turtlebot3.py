"""The TurtleBot3 Burger whole on the real-time host, its own code in the loop: ROBOTIS's
programs in the robot's own container, the OpenCR's firmware and the world in the world's, each test's runs a stack of
their own, a run of rtb/robots/turtlebot3/realtime.py's bench, driven through ROBOTIS's turtlebot3_node by the bench's
own rclpy node on the robot's computer (TwistStamped cmd_vel every 50 ms, from the episode's 0). The real clock gives no
two runs alike, so each check is an outcome with its band: what the robot does, and when, within what a wall clock's
spread allows.

- A fault the robot's own code ends in, at nearly every phase of the node's request cycle: ID 2's status dropped once
  from a sync read, so the firmware's loop waits out Dynamixel2Arduino's 100 ms timeout and ROBOTIS's node, whose
  DynamixelSDK waits about 35 ms, reads the late replies out of step until a table READ's status comes in a WRITE's
  wait and smashes its stack (turtlebot3_node killed by SIGABRT); at a few phases (1 run in 12) it does not, and the
  test judges which by the SDK's rule on the USB link's records (`overrun_by`). The node's end is the gate's `died`,
  scored on a healthy host: the solver's, whose DDS reaches the node with no login, and only a starved host's voids it (rtb/hosts/realtime/gate.py).
- The world's own lateness is never the solver's: an answer to the node that takes longer than `wait_ms` from its
  request's arrival voids the run (held 33 ms, inside the zone where the node misreads), and one held a few
  milliseconds under counts with the node reading in step.
- The world's physics thread held 200 ms leaves every answer on time: an episode, not a bench run, the one in which the
  Burger is left alone (tests/test_kits.py's `left_alone`), so one boot serves both.

What left the suite on 7 November to keep it within 10 minutes (each a stack of its own, or several): the boot to
ready, the sensors and the scripted drive with its clamps; the stopped heartbeat and the dropped USB link; the node
killed by its user; the stalled lidar head; ID 2 unplugged; the pack at 10.9 V; the world's thread held between the
boot's end and the episode's first step (F27); odometry's drift over three seeds; and the other holds. The
Burger's h1-go reference (tests/test_cases.py) and its sealed ROS 2 run (tests/test_seal.py) still boot and drive it.

A run the gate voids for the machine's sake (the world late, the host starved) runs again, VOID_TRIES in all
(`until_counted`): its outcome is never judged. Skipped where Docker is not running. The world's and the
robot's images are built from this checkout first, the world's with the Burger's model fetched into assets/cache before
it; `RTB_SEAL_TAG` names them apart from another checkout's.
"""

from __future__ import annotations

import math
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from rtb.core.runner import RunVoid, until_counted
from rtb.hosts import docker_cli
from rtb.robots.turtlebot3 import kit as turtlebot3
from rtb.robots.turtlebot3 import realtime as tr
from rtb.kits.dynamixel import HEADER, READ, STATUS, SYNC_READ, SYNC_WRITE, WRITE, decode
from rtb.trial import trial as seal


TORQUE_ENABLE, GOAL_VELOCITY = 64, 104  # the XL430's registers
D2A_SYNC_READ_TIMEOUT = 0.100  # Dynamixel2Arduino 0.6.2's default for the sync read the motor driver calls (master.h)
HEARTBEAT, BUTTONS, BUMPERS = 19, (26, 27), (28, 29)  # the OpenCR's control table (third_party/robotis/control_table.hpp)
DRIFT_SEEDS = (0, 1, 2)
UNDER_MS, OVER_MS = 23, 33  # the `late<ms>` holds either side of `wait_ms` (the late-answer test's text)
# what an answer took beyond its hold, from its request's arrival: 3.81, 5.78 and 5.60 ms at holds of 23, 26 and 33 with the
# devices process (the board's own time for that status is 4.5-6.1 ms), against 2.29 and 3.83 at 26 and 33 on the board that ran
# ahead in the world's thread (12 November, this machine); the bounds are a little under the least seen and 6.1 ms and a tick
EXTRA_MS = (3.5, 7.1)
HELD_S = 0.2  # the physics thread's hold: the Windows host's worst step on 5 November was about this (test_lekiwi_realtime.py's)
STAMP_LEAD_S = 0.00025  # how long before its stamp in `usb()` a request may have been written (r3 of 10 runs: 0.1 ms; the least that
# changes a surviving run's verdict: 0.5 ms, 12 November)
PACKET_TIMEOUT_S = {WRITE: 0.03411, READ: 0.03583}  # DynamixelSDK 4.0.3's, for a 11-byte status and a 183-byte one (the kit's text)
BOARD_MS = 6.1 # the board's slowest modelled answer, the velocity WRITE's status (rtb/robots/turtlebot3/realtime.py's text)
GAP_S = 0.060  # the world's thread held between the boot's end and the episode's first step, past the node's 34 ms timeout
NO_STATUS = re.compile(r"\[(\d+\.\d+)\] \[DynamixelSDKWrapper\]: Failed to \w+\[\[TxRxResult\] There is no status packet")


@pytest.fixture(scope="module")
def images() -> None:
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    turtlebot3.model_dir()  # the world's image takes assets/cache as it is, and its containers have no network
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", once=run_id)
    seal.build("turtlebot3", once=run_id)


class Run:
    """A bench run that counts: its bench.json (`r`) and its folder (`out`), its records' times in seconds of the
    episode."""

    def __init__(self, out: Path, r: dict):
        self.out, self.r = out, r
        self.report = r.get("report") or {}
        self.gate = self.report.get("gate") or {}
        self._host0, self._mono0 = r.get("episode_host_ns"), r.get("episode_mono_ns")

    def host_s(self, ns: int) -> float:
        """A time on the host's clock (the kit's records'), in seconds of the episode"""
        return (int(ns) - self._host0) / 1e9

    def truth(self) -> list[tuple[float, float, float, float]]:
        """(t, x, y, yaw) of the base every 10 ms"""
        rows = [ln.split() for ln in (self.out / "truth.log").read_text(encoding="utf-8").splitlines()]
        return [(int(t) / 1e9, float(x), float(y), float(w)) for t, x, y, w in rows]

    def topics(self) -> dict[str, list[tuple[float, list[str]]]]:
        """What the driver sent and received, by kind: (t, fields)"""
        got: dict[str, list] = {}
        for ln in (self.out / "robot" / "driver.log").read_text(encoding="utf-8").splitlines():
            t, kind, *fields = ln.split()
            if t.isdigit():
                got.setdefault(kind, []).append(((int(t) - self._mono0) / 1e9, fields))
        return got

    def bus(self) -> list[tuple[float, str, int, int, bytes]]:
        """Every Dynamixel packet on the servos' bus: (t at its tick, "h2s" | "s2h", id, instruction, body)"""
        rows = []
        for ln in (self.out / "robot" / "turtlebot3" / "bus.log").read_text(encoding="utf-8").splitlines():
            at, way, raw = ln.split()
            rows.append((self.host_s(at), way, *decode(bytes.fromhex(raw))))
        return rows

    def usb(self) -> list[tuple[float, str, int, int, bytes]]:
        """Every Dynamixel packet on the OpenCR's USB link: (t of its last segment, ">" OUT | "<" IN, id, instruction,
        body), each way's bytes joined in order"""
        bufs = {">": bytearray(), "<": bytearray()}
        rows = []
        for ln in (self.out / "robot" / "turtlebot3" / "usb.log").read_text(encoding="utf-8").splitlines():
            at, way, raw = ln.split()
            if way not in bufs:
                continue  # cdc-acm's class requests
            buf = bufs[way]
            buf += bytes.fromhex(raw)
            while len(buf) >= 7:
                start = buf.find(HEADER)
                if start < 0:
                    break
                del buf[:start]
                end = 7 + int.from_bytes(buf[5:7], "little")
                if len(buf) < end:
                    break
                rows.append((self.host_s(at), way, *decode(bytes(buf[:end]))))
                del buf[:end]
        return rows

    def log(self, unit: str) -> str:
        return (self.out / "robot" / f"{unit}.log").read_text(encoding="utf-8", errors="replace")


def bench(out: Path, plan: str, seconds: float, *faults: tuple[str, float], seed: int = 0,
          pack_v: float = turtlebot3.PACK_V, gap_s: float = 0.0) -> Run:
    """A bench run that counts, in `out`: one the gate voids for the machine's sake runs again, VOID_TRIES in all. The
    node's death on a healthy host is scored (the gate's `died`), so a run where it dies counts."""
    tries = iter(range(1, 100))

    def once() -> Run:
        where = out / f"try{next(tries)}"
        shutil.rmtree(where, ignore_errors=True)
        r = tr.run(where, plan=plan, seconds=seconds, seed=seed, pack_v=pack_v, faults=tuple(faults), gap_s=gap_s)
        run = Run(where, r)
        void = run.gate.get("void")
        if void:
            raise RunVoid([{**void, "worst": run.gate.get("worst"), "case": f"bench {plan}", "robot": "turtlebot3",
                            "seed": seed}])
        return run

    return until_counted(once)


def benches(out: Path, runs: dict[str, tuple]) -> dict[str, Run]:
    """Several bench runs at once, each in `out/<name>` (`bench`'s arguments after its folder), as the machine has room
    for their stacks (rtb/hosts/realtime/asks.py)."""
    with ThreadPoolExecutor(len(runs)) as pool:
        done = {name: pool.submit(lambda n=name, a=args: bench(out / n, *a[0], **a[1])) for name, args in runs.items()}
        return {name: f.result() for name, f in done.items()}


# ---------------------------------------------------------------- the records (times in seconds of the episode)
def pose(tr_: list, t: float) -> tuple[float, float, float]:
    """The base's (x, y, yaw) at the record nearest `t`"""
    return min(tr_, key=lambda r: abs(r[0] - t))[1:]


def speed(tr_: list, t0: float, t1: float) -> float:
    """The base's mean speed over [t0, t1], m/s"""
    (x0, y0, _), (x1, y1, _) = pose(tr_, t0), pose(tr_, t1)
    return ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / (t1 - t0)


def within(rows: list, t0: float, t1: float) -> list:
    return [r for r in rows if t0 <= r[0] <= t1]


def goals(run: Run) -> list[tuple[float, dict[int, int]]]:
    """The firmware's SYNC WRITEs of Goal Velocity: (t, {id: goal})"""
    rows = []
    for t, way, _, inst, body in run.bus():
        if way == "h2s" and inst == SYNC_WRITE and int.from_bytes(body[:2], "little") == GOAL_VELOCITY:
            data = body[4:]
            rows.append((t, {data[i]: int.from_bytes(data[i + 1:i + 5], "little", signed=True)
                             for i in range(0, len(data), 5)}))
    return rows


def table_reads(run: Run) -> list[tuple[float, int, bytes]]:
    """The node's READs of the OpenCR's control table, each with its status's data: (t, address, data)"""
    rows, asked = [], None
    for t, way, _, inst, body in run.usb():
        if way == ">" and inst == READ:
            asked = int.from_bytes(body[:2], "little")
        elif way == "<" and inst == STATUS and asked is not None:
            rows.append((t, asked, body[1:]))  # the error byte first
            asked = None
    return rows


def heartbeats(run: Run) -> list[float]:
    """When the node's WRITEs of the heartbeat reached the board"""
    return [t for t, way, _, inst, body in run.usb()
            if way == ">" and inst == WRITE and int.from_bytes(body[:2], "little") == HEARTBEAT]


def sync_reads(run: Run) -> list[tuple[float, list[int]]]:
    """Each SYNC READ the firmware sent, with the IDs whose statuses came back before its next instruction"""
    passes: list = []
    answering = False
    for t, w, i, inst, _ in run.bus():
        if w == "h2s":
            answering = inst == SYNC_READ
            if answering:
                passes.append((t, []))
        elif answering and inst == STATUS:
            passes[-1][1].append(i)
    return passes


def misread(run: Run) -> tuple | None:
    """The first state the node published in the episode that no board gave it, if any: (t, kind, fields). A WRITE's
    status that comes after the node's timeout lands in its next READ, whose control table is then the status's 11
    bytes and whatever its buffer held, so the node publishes a pack of millions of volts and integrates wheel
    positions thousands of radians off into its odom, which keeps the jump. A pack outside 5-13 V, or an odom step
    over 5 cm in its 50 ms (the Burger's top speed goes 1.1 cm), is one."""
    ended = run.r.get("ended_s") or math.inf
    seen = run.topics()
    for t, f in seen.get("battery", ()):
        if 0 <= t <= ended and not 5.0 <= float(f[0]) <= 13.0:
            return t, "battery", f
    odom = [(t, float(f[0]), float(f[1])) for t, f in seen.get("odom", ()) if 0 <= t <= ended]
    for (_, x0, y0), (t, x, y) in zip(odom, odom[1:]):
        if math.hypot(x - x0, y - y0) > 0.05:
            return t, "odom", (x0, y0, x, y)
    return None


def overrun_by(run: Run, early_s: float = 0.0) -> list[float]:
    """When the node's WRITEs take the status of a table READ, which their 11-byte status buffer (DynamixelSDK 4.0.3's
    `writeTxRx`: `rxpacket[11]`) cannot hold, so the stack check ends the node (the times of those WRITEs on the USB link).

    The node asks in turn: a request clears the port, sends, and waits for the first status packet to come, whichever
    request it answers (the OpenCR's ID is every request's), up to its packet timeout (`PACKET_TIMEOUT_S`). A status
    that comes while the node is not waiting is cleared by its next request. So when the board answers late and in
    order, each status is one request late until the node's requests and its replies fall into step again, and the
    node dies if a READ's status (183 bytes) is the first to come in a WRITE's wait. Decided from `usb()`'s records:
    each request takes the first status packet after it, if it comes within its timeout. A request is stamped in the
    tick that carries it, after the node wrote it: `early_s` is how long before its stamp the node may have written."""
    requests = [(t, inst) for t, way, _, inst, _ in run.usb() if way == ">" and inst in (READ, WRITE)]
    statuses = [(t, len(body)) for t, way, _, inst, body in run.usb() if way == "<" and inst == STATUS]
    overruns = []
    for t, inst in requests:
        first = next(((at, n) for at, n in statuses if at > t - early_s), None)
        if inst == WRITE and first and first[0] - t + early_s <= PACKET_TIMEOUT_S[WRITE] and first[1] > 1:
            overruns.append(t)
    return overruns


def death_is_certain(run: Run) -> bool | None:
    """Whether the node's requests and the board's late statuses, as `usb()` has them, end the node (True), do not (False),
    or fall within the stamps' accuracy (`STAMP_LEAD_S`: None): a status within that of a request's stamp is the one that
    request cleared from the port, or took, and the records do not tell which."""
    ends = {bool(overrun_by(run, STAMP_LEAD_S * k / 4)) for k in range(5)}
    return ends.pop() if len(ends) == 1 else None


def counted(run: Run) -> None:
    """The run ended as the bench asked, and counted"""
    assert run.r["status"] == "ok", (run.r["status"], run.r.get("error"), run.report.get("exits"))
    assert run.gate["void"] is None and not run.gate["scored"], run.gate
    assert not run.report.get("exits"), run.report["exits"]


def node_died_of_late_replies(run: Run) -> float:
    """turtlebot3_node's end when the OpenCR answers later than its DynamixelSDK (4.0.3) waits, about 35 ms: the
    firmware's loop stalls in a sync read the servos do not answer, the node's reads time out ("There is no status
    packet!"), their late replies arrive out of step, and one too long for a WRITE's status buffer smashes its stack.
    ROBOTIS's code as it is: the robot's own end, by its own stack check (SIGABRT), which the gate names `died`. When
    it died: its last write to the board. Its exit comes later, once the kernel's crash handler has its core (WSL's
    took 1.7 s), and the run ends there."""
    assert run.r["status"] == "node_exited", (run.r["status"], run.r.get("error"))
    assert run.r["code"] == -6, run.r  # SIGABRT, glibc's __stack_chk_fail
    assert "*** stack smashing detected ***" in run.log("turtlebot3_node")
    assert run.gate["void"] is None, run.gate
    assert [(s["failure"], s["why"].split()[0]) for s in run.gate["scored"]] == [("died", "turtlebot3_node")], run.gate
    last = max(t for t, way, *_ in run.usb() if way == ">")
    assert last <= run.r["ended_s"], (last, run.r["ended_s"])
    return last


# ---------------------------------------------------------------- boot, sensors and the drive
# ---------------------------------------------------------------- faults
@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="burger", robots=("turtlebot3",))
def test_a_dropped_sync_read_status_stalls_the_firmware_100_ms_and_the_nodes_late_replies_end_it(images, tmp_path):
    run = bench(tmp_path, "gate", 5.0, ("drop2", 2.0))
    passes = sync_reads(run)
    short = [p for p in passes if p[1] != [1, 2]]
    # the fault is told to the devices process between steps once the step before the episode's 2 s has run, as of a
    # moment a step (STEP_NS) before. The board is ticked on the wall, with no step of the physics' in its way, so it is
    # not behind: the first pass whose ID 2 status is withheld starts from a tick before that moment (1.9974-1.9987 s in
    # H's 5 runs, 6 November), or two more where the devices process came to the pass's ticks a little late on the wall
    # and read the fault before them (1.99682 s once in the merge suite, 12 November: 0.18 ms under one tick's bound)
    first = 2.0 - (turtlebot3.STEP_NS + 3 * turtlebot3.TICK_NS) / 1e9
    assert len(short) == 1 and short[0][1] == [1] and first <= short[0][0] < 2.02, short
    nxt = next(t for t, w, _, _, _ in run.bus() if w == "h2s" and t > short[0][0])
    # Dynamixel2Arduino waits out ID 2, then goes on, within a tick of its timeout: the bus's times are its ticks, so
    # this is counted in whole nanoseconds (on 8 November floats read a 101.000 ms wait as 1.0000000000000002 ms over)
    waited_ns = round((nxt - short[0][0]) * 1e9)
    assert abs(waited_ns - round(D2A_SYNC_READ_TIMEOUT * 1e9)) <= turtlebot3.TICK_NS, waited_ns
    assert passes[passes.index(short[0]) + 1][1] == [1, 2]
    # What the stall does to the node is decided by where in the node's request cycle it falls, which the wall gives
    # each run (12 November: 3 survivors in 36 runs). The node asks in turn (the heartbeat WRITE every 100 ms, the
    # velocity WRITE and the table READ every 50 ms), each request waiting its packet timeout (34 ms a WRITE's, 36 ms the
    # READ's) for the first status that comes, whichever request it answers: Dynamixel2Arduino answers what the stall
    # held in the order asked, so from then on each status is one request late. A WRITE's buffer holds a status of 11
    # bytes (DynamixelSDK 4.0.3's `writeTxRx`), the table READ's is 183, so a READ's status that is the first to come in
    # a WRITE's wait smashes the stack (the dying runs: the first READ's status 3 ms after the board goes on, in the wait
    # of the velocity WRITE or the heartbeat's). When the request cycle meets the late statuses so that the READ's
    # comes in a READ's own wait, as it did when the stall began right after the heartbeat WRITE's status and the
    # velocity WRITE came 27 ms into it, the requests and their statuses fall into step with nothing worse than the
    # reads that timed out, and the node lives. So the test judges the run by `overrun_by` (the SDK's rule on the
    # USB link's records): the node died where the rule says it must, lived where the rule says it must not, and
    # either way the run is the gate's to judge as the robot's own (scored, never voided).
    certain = death_is_certain(run)
    if certain is not None:
        assert (run.r["status"] == "node_exited") == certain, (certain, run.r["status"], overrun_by(run, STAMP_LEAD_S))
    if run.r["status"] == "node_exited":
        died = node_died_of_late_replies(run)
        # its last write, after the fault: before the firmware goes on (`nxt`) or after, as its reads time out and go
        # again, and the late replies then end it (2.076-2.102 s in those runs, the firmware going on at 2.097-2.099)
        assert short[0][0] < died <= nxt + 0.5, (short, nxt, died)
    else:
        counted(run)


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="burger", robots=("turtlebot3",))
def test_an_answer_that_takes_longer_than_wait_ms_voids_the_run_and_no_run_that_counts_has_the_node_misread_or_die(
        images, tmp_path):
    """The gate's `wait_ms` against DynamixelSDK's packet timeout (turtlebot3.realtime's text), where its margin is the
    least: the status of the node's velocity WRITE, whose timeout is its shortest (11 bytes: about 34.1 ms) and whose
    answer the board's own is its slowest (4.5 to 6.1 ms). The world's thread is held before that answer goes out, as a
    stalled host holds it (the kit's `late<ms>` fault), so the answer takes the hold and a few ms more from its
    request's arrival (EXTRA_MS): held a few ms under `wait_ms` and a few over it (the final review's F10). An answer
    past `wait_ms` voids the run by `answer_missed`; under it the run counts, the node lives and publishes only what
    the board gave it (`misread`); and no run where the node misreads or dies counts. When the gate measured an answer
    from its due time (`late_ms` 33), a 30 ms hold counted with the node's pack at 3.2 million volts and its odom
    1.2 km off.

    The suite holds two, on the Burger's two stacks at once: UNDER_MS, whose answer takes 28 to 30 ms, which counts,
    and OVER_MS, whose takes 37 to 40 ms, past `wait_ms` and the node's own 34.1 ms, so the "no run that misreads
    counts" assertions bite. The exact boundary is test_realtime_gate.py's; the other holds (30, 34, 36 and 40 ms)
    left the suite on 7 November with the other sweeps."""
    wait = tr.LIMITS.wait_ms
    assert UNDER_MS + EXTRA_MS[1] < wait < OVER_MS + EXTRA_MS[0], wait  # one either side of the limit
    holds = [UNDER_MS, OVER_MS]

    def once(ms: int) -> Run:
        out = tmp_path / f"late{ms}"
        r = tr.run(out, plan="cruise", seconds=4.0, faults=((f"late{ms}", 2.0),))
        return Run(out, r)

    with ThreadPoolExecutor(2) as pool:  # both at once
        runs = dict(zip(holds, pool.map(once, holds)))
    for ms, run in runs.items():
        died = "turtlebot3_node" in (run.report.get("exits") or {})
        print(f"held {ms} ms:", "died" if died else "lived", "misread", misread(run), run.gate.get("void"),
              run.gate.get("worst"))
    for ms, run in runs.items():
        assert any(f.startswith("held@") for f in run.report.get("faults", ())), (ms, run.report.get("faults"))
        died = "turtlebot3_node" in (run.report.get("exits") or {})
        assert not died or run.gate["void"] is not None, (ms, "the node died in a run that counts", run.gate)
        assert not misread(run) or run.gate["void"] is not None, (ms, "the node misread in a run that counts",
                                                                   misread(run), run.gate)
    over = runs[OVER_MS].gate["void"]
    assert over and over["failure"] == "answer_missed", (OVER_MS, runs[OVER_MS].gate)
    # the one the gate passes: rerun only for the machine's own voids
    under = runs[UNDER_MS] if not runs[UNDER_MS].gate.get("void") else bench(tmp_path / f"again{UNDER_MS}", "cruise", 4.0,
                                                                              (f"late{UNDER_MS}", 2.0))
    counted(under)
    assert misread(under) is None, (UNDER_MS, misread(under))


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.parametrize("robot", ["turtlebot3"])  # no `host` or `linux` mark: the world lane runs it, a stack of its own
def test_left_alone_it_has_not_moved_then_driven_with_its_physics_thread_held_200_ms_every_answer_is_on_time(robot):
    """One stack, one episode: the Burger left alone (tests/test_kits.py's `left_alone`: it never moves by the referee's
    gate, what is not its own is refused, and it reports no world coordinates), then sent cmd_vel every 50 ms, standing
    still, as the bench's node sends it, with its physics thread held 200 ms. The devices process ticks the board and
    serves its ttys on the wall (rtb/robots/turtlebot3/devices.py), so a physics step that stops for 200 ms makes the
    servos' Present values and the IMU's truth old and no answer late, and the node's loop keeps going: in the seconds
    around the hold no answer takes 5 ms more than the board's slowest modelled one, the node writes to the board at its
    healthy rate, nothing is refused, and the run's only mark is the lag, which the gate voids it for at the robot's
    limit and not at a looser one.

    What the bound says. A row keeps only the longest answer of its second, from its request's arrival to its first bytes'
    write, with the board's own modelled time in it (about 1.4 ms for most, 4.5 to 6.1 for the velocity WRITE's status). So
    no answer took more than 5 ms beyond the slowest modelled one (`BOARD_MS`), 11.1 ms in all, which is 21 ms inside
    `wait_ms`. It does not show that each answer was within 5 ms of its own modelled time."""
    from dataclasses import replace

    from test_kits import left_alone, ticks

    from rtb.hosts.realtime import gate
    from rtb.hosts.realtime.kit import Stall

    still = [{"verb": "cmd_vel", "linear.x": 0.0, "angular.z": 0.0}]  # each one the node writes to the board

    def held(ep):
        kit = ep.plant.adapter
        ticks(ep, 3.0, still)
        kit.stall = Stall(HELD_S * 1000, (kit.data.time,))  # held at the next step: this thread is the physics'
        ticks(ep, 3.0, still)
        (held_at, held_ms), = kit.stall.made
        assert held_at >= kit.stall.at_s[0] and held_ms >= HELD_S * 1000, kit.stall.made
        began = kit.phase.anchor_ns + round(held_at * 1e9)
        ended = began + round(held_ms * 1e6)
        report = kit.host.report()
        around = [row for row in report["seconds"] if began // 10**9 <= row[0] <= ended // 10**9 + 1]
        assert max(row[1] for row in around) >= 190.0, around  # the hold was seen, as lag
        for row in around:
            assert row[9] < BOARD_MS + 5.0 and row[9] < tr.LIMITS.wait_ms, row  # the longest answer, ms
            assert row[8] == 0 and row[10] == row[12] == 0, row  # none late, none refused, none failed
            assert row[7][0] >= 29, row  # turtlebot3_node's writes: the least a healthy second shows (rtb/robots/turtlebot3/realtime.py)
        assert kit.host.exits == {} and kit.host.failed is None and report["refused"] == {}
        assert kit.report()["stall"]["made"] == [(held_at, held_ms)]
        verdict = gate.judge(report, kit.REALTIME, kit.phase.anchor_ns)
        assert verdict["void"]["failure"] == "world_late" and verdict["scored"] == [], verdict
        assert kit.judged(replace(kit.REALTIME.limits, lag_ms=1000.0))["void"] is None  # counted, but for the hold

    left_alone(robot, after=held, counted=False)


# ---------------------------------------------------------------- odometry
def drift(run: Run) -> float:
    """How far off the truth /odom's position ends, a share of the path the base drove"""
    xy = np.array([(x, y) for _, x, y, _ in run.truth()])
    path = float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))
    odom = np.array([[float(x) for x in f[:2]] for _, f in run.topics()["odom"]])
    # the spawn faces +x, so the odometry's frame is the room's, moved to the start
    return float(np.hypot(*((odom[-1] - odom[0]) - (xy[-1] - xy[0])))) / path


