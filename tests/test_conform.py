"""`rtb dev record` and `rtb dev conform` (rtb/conform) before any robot is recorded: RTB recorded against itself.

- tests/recordings/ holds RTB's own answers to the Crazyflie's interface script (rtb/conform/scripts), recorded through
  its recorder as a real robot would be: cflib through its link-layer log. It conforms when replayed to RTB from its
  start state (tests/fixtures/c01.yaml): all of it, with the groups its script repeats compared and not left
  unchecked. To re-make it, serve RTB with the robot's wire and record its script (RTB's revision is in the
  recording's first line): the wire was at 127.0.0.12 (`python -m rtb.trial tests/fixtures/c01.yaml --robot
  crazyflie --wire 127.0.0.12 ...`, then `rtb dev record crazyflie ... -- python rtb/conform/scripts/crazyflie.py
  udp://127.0.0.12:19850`). On the GB10 both ran on its Cortex-X925 cores (`taskset -c 5-9,15-19`): unpinned, the
  paced drone's 100 ms log block reached cflib unevenly (gaps from 62 to 137 ms) in 13 takes of 15 at a load of 1 to
  2.5, and on the Cortex-A725 cores alone in the one take there; on the X925s, 98.7 to 100.8 ms in all three.
- A robot on the real-time host (LeKiwi) can't be served for a replay yet: its maker's own program answers in the
  robot's own container. Its replay's transport is tested
  against a stand-in of LeRobot's host: a hand-made recording's connect and actions reach it and its observations come
  back, and an action before the connect, or a second connect, is refused by name.
- A deliberately broken kit does not conform, and the report says how: a changed reply (a Crazyflie supervisor's
  answer with a bit of its state flipped, as another build of the firmware would send) and a missing topic (a log
  variable gone from the Crazyflie's table of contents), together in one replay, and an added delay (its link's
  echoes 15 ms late, a little over its tolerance, measured as about that; every sixth echo 150 ms late, which only the
  95th percentile shows). A check that needs no 95th percentile replays the recording's first SHORT_S seconds.
- A robot unlike RTB, made from RTB's recording as that robot would have answered the same script: a Crazyflie
  answering in 2 ms, with the radio's null acknowledgements every few milliseconds, conforms (its firmware answers
  within a tick of the radio), and one answering in 20 ms differs in its latency and nothing else. Neither stretches
  the replay beyond what the SDK waited for, and cflib's timers keep their pace.
- cflib's link-layer log leaves out the radio's null acknowledgements, is written by the first process only, and
  keeps a `sitecustomize` it shadows; a start case that does not load fails before anything is recorded.
- `rtb dev record` records through each recorder: LeKiwi's relay, a stand-in of LeRobot's host's two sockets,
  from plain sockets as LeRobot's client opens them (so no SDK binds the product's ports on every address); cflib, RTB
  from scratch (the `sdks` group), and what it recorded conforms.

Every test chooses its own loopback addresses (Windows binds any of 127/8), so they run in parallel with each other
and with tests/test_wire.py, whose wires take 127.0.41.1 and on. Those that replay to a served drone compare latencies
measured on the real clock, so they are in the `realtime` lanes, a few at once (tests/conftest.py).
"""

from __future__ import annotations

import contextlib
import json
import socket
import struct
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

import zmq  # noqa: E402

from rtb.conform.check import compare, conform  # noqa: E402
from rtb.conform.lekiwi import RECORDED_AT  # noqa: E402
from rtb.conform.protocol import pair, protocol  # noqa: E402
from rtb.conform.record import record  # noqa: E402
from rtb.conform.recording import ROBOT, SDK, Meta, Packet, Recording, Start, load  # noqa: E402
from rtb.conform.replay import anchors, replay, served  # noqa: E402
from rtb.robots.crazyflie import crtp as crazyflie_crtp  # noqa: E402
from rtb.robots.crazyflie import wire as crazyflie_wire
from rtb.robots.lekiwi.wire import CMD_PORT, OBS_PORT  # noqa: E402
from rtb.kits.wire import tolerance  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RECORDINGS = REPO / "tests" / "recordings"
START = Start("tests/fixtures/c01.yaml")
# a replay against a served drone, whose replies are timed on the real clock
timed = pytest.mark.xdist_group("realtime")
FIRST_S = {"crazyflie": 11.2}  # the connection, the parameter reads and the first supervisor reads, with the 72 pings a 95th percentile needs: the
# 72nd is at 11.03 s of the recording made on ARM64, where the firmware runs under QEMU and cflib's first ping goes at
# 3.91 s against 3.30 s on x86-64 (its tables are done at 3.44 s against 2.86 s; the memories and the parameters'
# values come between)
# Through the parameter reads and the first supervisor reads, with some 37 of cflib's pings: enough for a median (6
# replies a side) of each, and for every check but a 95th percentile (72), which only FIRST_S's cut reaches
SHORT_S = {"crazyflie": 7.0}
CHECKED = {"crazyflie": ("link", "param", "supervisor replies, median")}
RUN_ALLOWANCE = (0.25, 0.03)  # how much longer than its slower replies explain a replay may run: 0.25 s, and 3 % of
# the recorded run. Near the end of a 23-minute run at -n 16, a replay of the Crazyflie with the radio's acks ran
# 11.357 - 9.382 = 1.976 s longer against 1.723 s of slower replies: 0.26 s over a 9.4 s recording, about 2.8 %, which
# is cflib's own Python work stretched by the load, not a latency RTB adds


def _addresses(n: int) -> tuple[str, ...]:
    """Loopback addresses of this test's own: 127.0.n.1 to .6."""
    return tuple(f"127.0.{n}.{i}" for i in range(1, 7))


def _first(robot: str, seconds: dict = FIRST_S) -> Recording:
    """The robot's recording up to `seconds` (FIRST_S, or SHORT_S), cut where no request still waits for its reply."""
    rec = load(RECORDINGS / f"{robot}.jsonl")
    module = protocol(robot)
    answers = pair([module.role(p) for p in rec.packets])
    end = max(i for i, p in enumerate(rec.packets) if p.t <= seconds[robot])
    while waiting := [i for i, a in answers.items() if i <= end < a]:
        end = min(waiting) - 1
    return Recording(rec.meta, rec.packets[:end + 1])


@timed
@pytest.mark.parametrize("robot, n", [("crazyflie", 14)])
def test_rtbs_whole_recording_of_itself_conforms_with_its_repeated_groups_compared(robot, n):
    host, client = _addresses(n)[:2]
    report = conform(load(RECORDINGS / f"{robot}.jsonl"), host=host, client=client)
    assert report.ok, report.text()
    assert report.latency or report.rates, "something was compared"
    assert not [u for u in report.unchecked if any(group in u for group in CHECKED[robot])], report.text()


@pytest.mark.contract
def test_a_robot_on_the_real_time_host_is_refused_by_name_before_anything_is_served():
    with pytest.raises(ValueError, match="lekiwi runs on the real-time host"):
        with served("lekiwi", START, "127.0.30.1", 1.0):
            pass


# ---------------------------------------------------------------------------------------------------- broken kits


class _OtherBuild(crazyflie_wire.Wire):
    """A Crazyflie of another build of the firmware: its log table of contents lost its last variable (the table is
    compiled in, so the wire stands in for that build: its answer to the log table's info counts one variable fewer,
    with another CRC), and its supervisor reports its state with the lowest bit flipped. Those answers, and nothing
    else, differ."""

    def put(self, raw: bytes) -> None:
        if raw[0] >> 4 == crazyflie_crtp.LOG and raw[0] & 3 == 0 and raw[1] == crazyflie_crtp.TOC_INFO:
            count, crc = struct.unpack_from("<HI", raw, 2)
            raw = raw[:2] + struct.pack("<HI", count - 1, crc ^ 0xFFFFFFFF) + raw[8:]
        elif raw[0] >> 4 == crazyflie_crtp.SUPERVISOR and raw[0] & 3 == 0 and len(raw) > 2:
            raw = raw[:2] + bytes([raw[2] ^ 1]) + raw[3:]
        super().put(raw)


@pytest.mark.contract
def test_a_crazyflies_stream_that_starts_later_than_its_period_and_a_ms_allow_fails():
    """A log block of 100 ms: the time from its START to its first row may differ by the period, the ms between the
    kit's looks at its link and the 95th percentile's tolerance, 121 ms in all. It was let off the 50 ms tick the
    Crazyflie's link has not waited for since the firmware has answered it."""
    def made(first_row_s: float) -> list[Packet]:
        start, rows = bytes([0x5D, 3, 1, 10]), range(10)
        return [Packet(1.0, ROBOT, "crtp", data=start), Packet(1.003, SDK, "crtp", data=start + b"\0"),
                *(Packet(1.0 + first_row_s + 0.1 * k, SDK, "crtp", data=bytes([0x5E, 1, 0, 0, 0, k])) for k in rows)]

    for late, fails in ((0.115, False), (0.130, True)):
        report = compare(Recording(Meta("crazyflie", "cflib", START), made(0.1)), made(0.1 + late),
                         tolerance("crazyflie"))
        assert [m for m in report.mismatches if m.startswith("stream log block 1: began")] == report.mismatches
        assert bool(report.mismatches) == fails, report.text()


@timed
def test_a_changed_reply_and_a_missing_topic_fail_and_nothing_else_differs():
    host, client = _addresses(16)[:2]
    report = conform(_first("crazyflie", SHORT_S), host=host, client=client, wire=_OtherBuild(host))
    assert not report.ok
    changed = [m for m in report.mismatches if m.startswith("supervisor 0") and ": the robot answered " in m]
    missing = [m for m in report.mismatches if m.startswith("log 0 03")]  # the table's size and CRC
    assert changed and missing and len(changed) + len(missing) == len(report.mismatches), report.text()


class _LateEchoes(crazyflie_wire.Wire):
    """A Crazyflie whose n-th echo of the link's ping leaves `delay(n)` seconds late, each on its own (timed by
    `time.sleep`, a millisecond), and everything else at once: the link's replies are the most, 72 in the first
    seconds, enough for a 95th percentile."""

    def __init__(self, host, delay):
        super().__init__(host)
        self.delay, self.n = delay, 0

    def put(self, raw: bytes) -> None:
        if raw[0] >> 4 == crazyflie_crtp.LINK and raw[0] & 3 == 0:
            late, self.n = self.delay(self.n), self.n + 1
            if late > 0:
                threading.Thread(target=lambda: (time.sleep(late), crazyflie_wire.Wire.put(self, raw)),
                                 daemon=True).start()
                return
        super().put(raw)


@timed
def test_a_reply_a_little_later_than_the_tolerance_allows_fails_by_about_its_delay():
    host, client = _addresses(24)[:2]
    report = conform(_first("crazyflie", SHORT_S), host=host, client=client, wire=_LateEchoes(host, lambda n: 0.015))
    assert [m for m in report.mismatches if m.startswith("latency of link replies, median")], report.text()
    assert tolerance("crazyflie").median_ms < 15
    (robot_ms, *_), (rtb_ms, *_) = (report.latency["link"][who]["median"] for who in ("robot", "rtb"))
    assert 10 < rtb_ms - robot_ms < 15 + 50, report.text()  # the delay, and what a busy machine adds to a timer


@timed
def test_a_late_tail_fails_by_its_95th_percentile():
    host, client = _addresses(25)[:2]
    report = conform(_first("crazyflie"), host=host, client=client,
                     wire=_LateEchoes(host, lambda n: 0.15 if n % 6 == 5 else 0.0))
    figures = [m.split(":")[0] for m in report.mismatches]
    assert "latency of link replies, 95th percentile" in figures, report.text()
    assert "latency of link replies, median" not in figures, report.text()


# ------------------------------------------------------------------------------------------- a robot unlike RTB


def _foreign(rec: Recording, latency, acks_s: float | None = None) -> Recording:
    """The recording as a robot would have made it that answers each request `latency(role, recorded latency)`
    after it: each packet the SDK sent as long after what it followed (rtb/conform/replay.py's `anchors`), each of the
    robot's own as long after the SDK's packet before it, and, with `acks_s`, the radio's null acknowledgements
    (port 15, channel 3, every other one with an RSSI byte) that often."""
    module = protocol(rec.meta.robot)
    roles = [module.role(p) for p in rec.packets]
    answers = pair(roles)
    sent = [i for i, p in enumerate(rec.packets) if p.to == ROBOT]
    t: dict[int, float] = {}
    for i, a in zip(sent, anchors(rec, roles, answers)):
        base = 0.0
        if a.after is not None:
            j = sent[a.after]
            base = t[answers[j]] if a.reply else t[j]  # the SDK sees a reply the moment it comes
        t[i] = base + a.gap
        if i in answers:
            t[answers[i]] = t[i] + latency(roles[i], rec.packets[answers[i]].t - rec.packets[i].t)
    last = None
    for i, p in enumerate(rec.packets):
        if p.to == ROBOT:
            last = i
        elif i not in t:
            t[i] = p.t if last is None else t[last] + p.t - rec.packets[last].t
    packets = [replace(p, t=round(t[i], 4)) for i, p in enumerate(rec.packets)]
    if acks_s:
        packets += [Packet(round(k * acks_s, 4), SDK, "crtp", data=bytes([0xFF, 40]) if k % 2 else bytes([0xFF]))
                    for k in range(1, int(max(t.values()) / acks_s))]
    return Recording(rec.meta, sorted(packets, key=lambda p: p.t))


def _replayed(n: int, rec: Recording, wire=None):
    """`conform`, keeping the replay: (the report, what the replay sent and got)."""
    host, client = _addresses(n)[:2]
    with served(rec.meta.robot, rec.meta.start, host, 2 * rec.duration + 60.0, wire):
        replayed = replay(rec, host, client)
    return compare(rec, replayed, tolerance(rec.meta.robot)), replayed


def _waited_longer(rec: Recording, replayed) -> float:
    """How much longer, in all, the SDK waited for the replies it waited for in the replay than in the recording."""
    module = protocol(rec.meta.robot)
    roles = [module.role(p) for p in rec.packets]
    plan = [a for a in anchors(rec, roles, pair(roles)) if a.reply]
    sides = {"robot": (rec.packets, [i for i, p in enumerate(rec.packets) if p.to == ROBOT]),
             "rtb": (replayed.packets, replayed.sent)}
    waits = {}
    for who, (packets, sent) in sides.items():
        answers = pair([module.role(p) for p in packets])
        waits[who] = [packets[answers[sent[a.after]]].t - packets[sent[a.after]].t
                      if sent[a.after] in answers else 0.0 for a in plan]
    return sum(max(0.0, b - a) for a, b in zip(waits["robot"], waits["rtb"]))


@pytest.mark.contract
def test_a_replay_waits_for_the_last_reply_of_a_thread_that_ends_after_the_timers():
    """cflib's pings keep the recording's pace and its requests wait for their answers, so against a slow robot the
    last request goes after the last ping, which the recording sent last. A robot that answers each request 0.6 s
    late answers them all: none is missed for going after the pings were done (30 November: on a busy machine the
    replay closed its socket as soon as it had sent the Crazyflie's last request)."""
    ask, answer, ping = bytes([0x9C, 0x0C]), bytes([0x9C, 0x8C, 0x0E, 0x02]), bytes([0xFC, 0x00])
    packets = []
    for k in range(3):
        packets += [Packet(0.1 * k, ROBOT, "crtp", data=ask), Packet(0.1 * k + 0.002, SDK, "crtp", data=answer)]
    for k in range(4):
        t = 0.05 + 0.1 * k
        packets += [Packet(t, ROBOT, "crtp", data=ping + bytes([k])),
                    Packet(t + 0.002, SDK, "crtp", data=ping + bytes([k]))]
    rec = Recording(Meta("crazyflie", "cflib", START), sorted(packets, key=lambda p: p.t))
    host, client = _addresses(37)[:2]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as robot:
        robot.bind((host, crazyflie_wire.PORT))

        def answers():
            for _ in range(7):
                data, addr = robot.recvfrom(64)
                late, reply = (0.6, answer) if data == ask else (0.0, data)
                threading.Timer(late, robot.sendto, (reply, addr)).start()

        threading.Thread(target=answers, daemon=True).start()
        replayed = replay(rec, host, client)
    module = protocol("crazyflie")
    assert replayed.sent[-1] < max(replayed.sent), "the last ping went before the last request"
    answered = pair([module.role(p) for p in replayed.packets])
    assert [n for n in replayed.sent if n not in answered] == []


@timed
@pytest.mark.parametrize("reply_s, n", [(0.002, 28), (0.020, 29)])
def test_a_crazyflie_with_the_radios_acks_conforms_at_a_radios_latency_and_differs_in_latency_alone_when_slower(
        reply_s, n):
    """Bitcraze's firmware answers within a tick of the radio, so a drone answering in 2 ms conforms; one answering
    in 20 ms differs in its latency and nothing else. The radio's acknowledgements are ignored either way."""
    rec = _foreign(_first("crazyflie", SHORT_S), lambda role, was: reply_s, acks_s=0.004)
    assert sum(p.data[0] == 0xFF for p in rec.packets) > 1000
    report, replayed = _replayed(n, rec)
    if reply_s < 0.005:
        assert report.ok, report.text()
    else:
        assert report.mismatches and all(m.startswith("latency of ") for m in report.mismatches), report.text()
        assert "latency of link replies, median" in [m.split(":")[0] for m in report.mismatches], report.text()
    fixed_s, share = RUN_ALLOWANCE
    longer_s = report.durations["rtb"] - report.durations["robot"]
    assert longer_s < _waited_longer(rec, replayed) + fixed_s + share * report.durations["robot"], report.text()
    module = protocol("crazyflie")
    sent = [p for p in rec.packets if p.to == ROBOT]
    pings = [k for k, p in enumerate(sent) if module.role(p).thread == "ping"]
    for a, b in pairwise(pings):  # cflib's 10 Hz ping keeps its pace, whatever the replies
        recorded = sent[b].t - sent[a].t
        replayed_gap = replayed.packets[replayed.sent[b]].t - replayed.packets[replayed.sent[a]].t
        assert abs(replayed_gap - recorded) < 0.05, (a, recorded, replayed_gap)


# -------------------------------------------------------------------------------------------- the recorder itself


HOOKED = textwrap.dedent("""
    import subprocess, sys
    import cflib.crtp
    from cflib.crtp.crtpstack import CRTPPacket
    from cflib.crtp.exceptions import WrongUriType

    class Radio:  # hands packets up as cflib's radio driver does: every acknowledgement with a payload, nulls too
        def connect(self, uri, statistics, error):
            if not uri.startswith("fake://"):
                raise WrongUriType()
            self.queue = []
        def send_packet(self, pk):
            self.queue += [CRTPPacket(0xF3, [40]), CRTPPacket(pk.header, pk.data), CRTPPacket(0xF3)]
        def receive_packet(self, wait=0):
            return self.queue.pop(0) if self.queue else None
        def close(self):
            pass

    cflib.crtp.CLASSES.insert(0, Radio)
    link = cflib.crtp.get_link_driver("fake://0")
    link.send_packet(CRTPPacket(0xF0, b"ping"))  # the link's echo
    assert sum(link.receive_packet() is not None for _ in range(4)) == 3  # cflib still gets the acks
    subprocess.run([sys.executable, "-c", "import cflib.crtp"], check=True)  # a child, with the hook loaded too
""")

SHADOWED = textwrap.dedent("""
    import os
    with open(os.environ["SHADOWED_RAN"], "a") as f:
        f.write(f"{os.getpid()} ")
""")


def test_cflibs_log_leaves_out_the_radios_acks_and_keeps_a_shadowed_sitecustomize(tmp_path, monkeypatch):
    pytest.importorskip("cflib")
    shadowed = tmp_path / "site"
    shadowed.mkdir()
    (shadowed / "sitecustomize.py").write_text(SHADOWED)
    monkeypatch.setenv("PYTHONPATH", str(shadowed))
    monkeypatch.setenv("SHADOWED_RAN", str(tmp_path / "ran.txt"))
    out = tmp_path / "crazyflie.jsonl"
    code, _ = record("crazyflie", out, START, [sys.executable, "-c", HOOKED])
    assert code == 0
    rec = load(out)  # the echo both ways, and nothing of the radio's; the child neither logged nor truncated it
    assert [(p.to, p.data.hex()) for p in rec.packets] == [(ROBOT, "fc70696e67"), (SDK, "fc70696e67")], rec.packets
    assert len((tmp_path / "ran.txt").read_text().split()) == 2  # the shadowed sitecustomize ran in both


def test_a_crazyflie_replays_transport_that_cannot_bind_its_client_closes_its_socket(monkeypatch):
    """A replay's client address that isn't this machine's fails the transport's making with the bind's own error,
    and its socket is closed there, since no one holds a transport that was never made: main left it open for as
    long as the failure's traceback was kept."""
    import socket

    from rtb.conform import crazyflie

    made = []

    class Kept(socket.socket):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(crazyflie.socket, "socket", Kept)
    with pytest.raises(OSError):
        crazyflie.Transport("127.0.0.1", "192.0.2.1", time.monotonic, lambda packet: None)  # TEST-NET-1: no one's
    assert len(made) == 1 and made[0].fileno() == -1, made


def test_a_start_case_that_does_not_load_fails_before_anything_is_recorded(tmp_path):
    out = tmp_path / "lekiwi.jsonl"
    with pytest.raises(FileNotFoundError):
        record("lekiwi", out, Start("tests/fixtures/no-such-case.yaml"), [sys.executable, "-c", "pass"],
               robot_host="127.0.29.1", listen="127.0.29.2")
    assert not out.exists()


# ------------------------------------------------------------------------------------------- recorded from scratch


LEKIWI_WAIT = 15  # observations LEKIWI waits for before each action, about 0.5 s at 30 Hz
LEKIWI = textwrap.dedent("""
    import json, os, sys, zmq
    wait = int(sys.argv[1])  # LEKIWI_WAIT
    host = os.environ["ROBOT_HOST"]
    context = zmq.Context()
    actions = context.socket(zmq.PUSH)  # as LeRobot's LeKiwiClient opens them
    actions.connect(f"tcp://{host}:5555")
    actions.setsockopt(zmq.CONFLATE, 1)
    observations = context.socket(zmq.PULL)
    observations.connect(f"tcp://{host}:5556")
    observations.setsockopt(zmq.RCVHWM, 2)
    observations.setsockopt(zmq.RCVTIMEO, 10000)
    still = {"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    for action in (None, {**still, "arm_gripper.pos": 20.0}, "not json", {**still, "x.vel": 0.1}, still, None):
        for _ in range(wait):
            observations.recv_multipart()
        if action is not None:
            actions.send_string(action if isinstance(action, str) else json.dumps(action))
    actions.close(linger=1000)
    observations.close(linger=0)
    context.term()
""")

CRAZYFLIE = textwrap.dedent("""
    import sys
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    cflib.crtp.init_drivers()
    with SyncCrazyflie(sys.argv[1], cf=Crazyflie(rw_cache=None)) as scf:
        scf.wait_for_params()
        print(scf.cf.param.get_value("commander.enHighLevel"), flush=True)
        # Join the SDK ping thread before the last synchronous exchange. Otherwise
        # the recorder can close between a final link request and its echo.
        scf.cf.link_statistics.stop()
        print(scf.cf.supervisor.read_bitfield(), flush=True)
""")


def _record(robot: str, out: Path, command: list[str], *relay: str) -> list[str]:
    """`rtb dev record` from its command line; the recording's lines."""
    done = subprocess.run([sys.executable, "-m", "rtb", "dev", "record", robot, "--out", str(out), "--case", START.case,
                           *relay, "--sdk", "a test client", "--", *command],
                          cwd=REPO, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert json.loads(done.stdout.splitlines()[-1])["command_exit"] == 0
    return out.read_text(encoding="utf-8").splitlines()


def _lekiwi_host(at: str, stop: threading.Event, ready: threading.Event) -> None:
    """A stand-in of LeRobot's LeKiwi host's two sockets at `at` (rtb/robots/lekiwi/wire.py): its PULL on 5555
    (CONFLATE) takes each action and drops it, and its PUSH on 5556 (a send high-water mark of 2) sends an observation's
    header each 1/30 s, with no camera."""
    context = zmq.Context()
    actions, observations = context.socket(zmq.PULL), context.socket(zmq.PUSH)
    actions.setsockopt(zmq.CONFLATE, 1)
    observations.setsockopt(zmq.SNDHWM, 2)
    state = {"_cams": [], **{f"arm_{j}.pos": 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                                                            "wrist_roll", "gripper")},
             "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    try:
        actions.bind(f"tcp://{at}:{CMD_PORT}")
        observations.bind(f"tcp://{at}:{OBS_PORT}")
        ready.set()
        while not stop.wait(1 / 30):
            with contextlib.suppress(zmq.Again):
                actions.recv(zmq.NOBLOCK)
            with contextlib.suppress(zmq.Again):
                observations.send_multipart([json.dumps(state).encode()], flags=zmq.NOBLOCK)
    finally:
        actions.close(linger=0)
        observations.close(linger=0)
        context.term()


def test_the_lekiwi_relay_records_what_crosses_it_both_ways(tmp_path):
    _, wire, listen = _addresses(22)[:3]
    out = tmp_path / "lekiwi.jsonl"
    stop, ready = threading.Event(), threading.Event()
    host = threading.Thread(target=_lekiwi_host, args=(wire, stop, ready), daemon=True)
    host.start()
    assert ready.wait(10)
    try:
        _record("lekiwi", out, [sys.executable, "-c", LEKIWI, str(LEKIWI_WAIT)], "--robot-host", wire, "--listen",
                listen)
    finally:
        stop.set()
        host.join(timeout=10)
    rec = load(out)
    assert rec.meta.robot == "lekiwi" and rec.meta.sdk == "a test client" and rec.meta.rtb
    assert rec.meta.relay == {"robot_host": wire, "listen": listen}
    sent = [(p.ch, p.text) for p in rec.packets if p.to == ROBOT]
    assert sent[0] == ("connect", None) and [ch for ch, _ in sent[1:]] == ["actions"] * 4
    assert sent[2] == ("actions", "not json")
    assert sum(p.ch == "observations" for p in rec.packets) >= 6 * LEKIWI_WAIT  # the client's six waits


def _lekiwi_recording(*sent: tuple[float, str]) -> Recording:
    """A hand-made LeKiwi recording: the SDK's packets (`connect` or `actions`) at their times, and the host's
    observations at 30 Hz to 0.4 s."""
    meta = Meta("lekiwi", RECORDED_AT, START)
    obs = [Packet(k / 30, SDK, "observations", '{"x.vel": 0.0}') for k in range(13)]
    packets = [Packet(t, ROBOT, ch, None if ch == "connect" else '{"x.vel": 0.0}') for t, ch in sent]
    return Recording(meta, tuple(sorted(obs + packets, key=lambda p: p.t)))


@contextlib.contextmanager
def _lekiwi_at(at: str):
    stop, ready = threading.Event(), threading.Event()
    host = threading.Thread(target=_lekiwi_host, args=(at, stop, ready), daemon=True)
    host.start()
    assert ready.wait(10)
    try:
        yield
    finally:
        stop.set()
        host.join(timeout=10)


def test_a_lekiwi_recording_replays_its_actions_and_takes_the_hosts_observations():
    """LeKiwi's replay transport, as `rtb dev conform` would drive it: the SDK's connect and actions go to the host, and
    the host's observations come back."""
    host, client = _addresses(26)[:2]
    with _lekiwi_at(host):
        got = replay(_lekiwi_recording((0.0, "connect"), (0.1, "actions"), (0.2, "actions")), host, client)
    assert [got.packets[n].ch for n in got.sent] == ["connect", "actions", "actions"]
    assert sum(p.ch == "observations" and p.to == SDK for p in got.packets) >= 5


@pytest.mark.parametrize("sent, state, n", [(((0.0, "actions"), (0.1, "connect")), "Unconnected", 27),
                                            (((0.0, "connect"), (0.1, "connect")), "Connected", 31)])
def test_a_lekiwi_recording_out_of_turn_is_refused_by_name(sent, state, n):
    """A hand-made recording whose SDK sends an action before it connects, or connects twice, is refused in the one
    wording (rtb/moves.py), not an unnamed error or a second socket pair over the first."""
    host, client = _addresses(n)[:2]
    refusal = f"^LeKiwi's replay transport.send: refused while {state}$"
    with _lekiwi_at(host), pytest.raises(RuntimeError, match=refusal):
        replay(_lekiwi_recording(*sent), host, client)


@pytest.mark.parametrize("host", ["not a host", "tcp://127.0.0.1"])
def test_a_lekiwi_replay_whose_connect_zmq_refuses_raises_its_error_and_ends(host):
    """A host zmq cannot connect to (a typo, a scheme pasted in): the replay raises zmq's error at the connect and ends.
    On the branch's first take the sockets made before the failed connect were held by no state, so the replay's close
    closed neither and waited on them for good in `zmq.Context.term`."""
    import zmq

    done: list[BaseException] = []

    def run() -> None:
        try:
            replay(_lekiwi_recording((0.0, "connect"), (0.1, "actions")), host, "127.0.0.1")
        except BaseException as error:  # noqa: BLE001  the replay's own, looked at below
            done.append(error)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "the replay did not end"
    assert len(done) == 1 and isinstance(done[0], zmq.ZMQError), done


@timed
def test_cflibs_link_is_logged_and_the_recording_conforms(tmp_path):
    pytest.importorskip("cflib")
    _, wire, _, _, host, client = _addresses(23)
    out = tmp_path / "crazyflie.jsonl"
    with served("crazyflie", START, wire, 120.0):
        _record("crazyflie", out, [sys.executable, "-c", CRAZYFLIE, f"udp://{wire}:19850"])
    rec = load(out)
    assert rec.packets[0].to == ROBOT and rec.packets[0].data[0] >> 4 == crazyflie_crtp.LINK  # cflib opens the link
    module = protocol("crazyflie")
    roles = [module.role(p) for p in rec.packets]
    groups = {r.group for r in roles if r.kind == "request"}
    assert {"link", "param", "log", "supervisor"} <= groups, groups
    pings = [i for i, role in enumerate(roles) if role.thread == "ping"]
    assert pings and max(pings) < max(i for i, role in enumerate(roles) if role.group == "supervisor")
    assert set(pings) <= pair(roles).keys()
    report = conform(rec, host=host, client=client)
    assert report.ok, report.text()
