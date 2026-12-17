"""A kit's own protocol on the wire (rtb/kits/wire.py): the product's real client drives the served robot.

- Each wire is cut at the harness's close (`Wire.cut`): the Crazyflie answers no packet and a take-off leaves it down.
  (A robot on the real-time host, LeKiwi and the TurtleBot3 Burger among them, has the robot's own network as its wire,
  and its maker's own host or nodes answer: the cut is tests/test_realtime_seal.py's, on a stand-in kit, and each robot's
  own client drives it sealed, from the agent's container, in tests/test_seal.py.)
- The Crazyflie's CRTP over UDP (rtb/robots/crazyflie/wire.py), spoken by plain datagrams as cflib's UDP driver sends
  them to Bitcraze's firmware in the loop: the link and platform answers, both tables of contents as toc.json has them
  (what the kit's own client checks at boot), a parameter written and read back, a log block at its period, the
  supervisor's bitfield, and a take-off and landing by the high-level commander. On its link the world shows no state.
- The Crazyflie's link to its client, piece by piece, on a socket alone: the uplink queue's capacity and what the cut
  leaves of it, which client has the drone, how much of a flood one ms reads, and the radio's handshake with a drone
  that goes quiet in it.
- The kit's commands are the packets cflib builds for the same calls, byte for byte.
- Unmodified cflib (the `sdks` dependency group) connects with `SyncCrazyflie` (twice: the second time from its TOC
  cache), reads a parameter, logs `stateEstimate.z` and `range.zrange` through `SyncLogger`, and flies w01 to success
  with `PositionHlCommander`, from its own process.

Each Crazyflie test binds UDP 19850 on a loopback address of its own (`_host`; Windows binds any of 127/8, as
tests/test_conform.py's do). Flights share the suite's real-time lanes with the bridge and conformance tests so
the number of firmware processes racing the clock stays bounded as tests are added.
"""

import contextlib
import dataclasses
import json
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco")

import zmq  # noqa: E402
from clientrun import own  # noqa: E402

from rtb.core.bridge import free_endpoint, serve_episode
from rtb.core.bridge_client import BridgeClient  # noqa: E402
from rtb.engines import plant_factory  # noqa: E402
from rtb.hosts import FROM_LOG  # noqa: E402
from rtb.kits.wire import wire_for  # noqa: E402
from rtb.testing.baselines import case_for  # noqa: E402
from rtb.testing.replay import differences, replay  # noqa: E402

realtime = pytest.mark.xdist_group("realtime")
CASE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "w01.yaml"


def _host(n: int) -> str:
    """The loopback address of the n-th Crazyflie test's wire: 127.0.4n.1, none of tests/test_conform.py's."""
    return f"127.0.{40 + n}.1"

HOLD_S = 5.5  # w01 asks for 5 s at rest in the room's inner part (held_for), then the harness closes


def _serve(robot: str, host: str | None = None, wire=None, plant=None, out_dir=None, on_ready=None):
    """w01 with `robot`, served in a thread with its wire at `host` (or `wire`), on `plant` or the case's, saved to
    `out_dir` if given, calling `on_ready` once the world is built; (bridge endpoint, thread, result, plant, wire)."""
    case = case_for(CASE, robot)
    plant, wire = plant or plant_factory(case)(), wire or wire_for(robot, host)
    endpoint, out = free_endpoint(), {}
    own(case, out_dir)
    server = threading.Thread(target=lambda: out.update(
        serve_episode(plant, case, 0, endpoint=endpoint, linger_s=0.5, wire=wire, out_dir=out_dir,
                      on_ready=on_ready)))
    server.start()
    return endpoint, server, out, plant, wire


def _finish(endpoint, server, plant, wire):
    try:
        BridgeClient(endpoint).close()  # the harness's own call: the task is done
    except zmq.Again:  # the client closed it itself, and the episode is over
        pass
    server.join(timeout=30)
    wire.close()
    plant.close()


@pytest.mark.contract
def test_every_wire_cuts_its_own_link_and_declares_whether_the_command_log_has_the_agents_commands():
    """The prompt tells a sealed agent that its link carries nothing once the episode has ended (rtb/box/task.py's
    `close_note`), and a result's `commands_sent` is null where the command log does not have the agent's commands.
    So every kit's wire, found as the bridge finds it (`wire_class`, the one lookup), cuts its link its own way (it
    overrides `Wire.cut`) and declares `logs_commands`: a new robot's wire cannot leave either out unnoticed."""
    from rtb.kits import DARK, KITS
    from rtb.kits.wire import Wire, wire_class

    wires = {robot: cls for robot in KITS + DARK if (cls := wire_class(robot)) is not None}
    assert wires, "no kit has a wire"
    for robot, cls in wires.items():
        assert cls.cut is not Wire.cut, f"{robot}'s wire does not cut its link (Wire.cut)"
        assert isinstance(getattr(cls, "logs_commands", None), bool), f"{robot}'s wire does not declare logs_commands"


@pytest.mark.contract
def test_a_robots_link_is_declared_whole_and_its_wire_and_its_stack_agree():
    """Each thing a wire module left unsaid was once another robot's: Wi-Fi's radio and tolerance, no camera on the
    link, no stack on the real-time host. So a link with any one thing left out or misspelt is refused as it is
    declared, and so is one whose wire and stack disagree: no stack for a wire whose robot's container has its ports
    (the world would serve a robot that no solver could reach), or a stack beside a wire that binds its own."""
    from rtb.robots.crazyflie import wire as crazyflie_wire
    from rtb.robots.lekiwi import wire as lekiwi_wire
    from rtb.kits.wire import KitLink

    link = crazyflie_wire.KIT_LINK
    said = {f.name: getattr(link, f.name) for f in dataclasses.fields(link)}
    assert KitLink(**said) == link
    for name in said:
        rest = {n: v for n, v in said.items() if n != name}
        with pytest.raises(TypeError, match=name):
            KitLink(**rest)
        with pytest.raises(TypeError, match=f"{name}s"):
            KitLink(**rest, **{f"{name}s": said[name]})
    with pytest.raises(dataclasses.FrozenInstanceError):
        link.radio = None
    with pytest.raises(ValueError, match="rtb.robots.lekiwi.wire: its wire binds no port, .* and `realtime` is None"):
        dataclasses.replace(lekiwi_wire.KIT_LINK, realtime=None)
    with pytest.raises(ValueError, match="rtb.robots.crazyflie.wire: `realtime` puts it on the real-time host"):
        dataclasses.replace(link, realtime=lekiwi_wire.KIT_LINK.realtime)


@pytest.mark.contract
def test_every_wire_module_is_a_kits_and_its_link_is_the_kits_own():
    """A wire module under a name no kit has is never read, so its robot would run as one with no wire. A kit on the
    real-time host boots its own class's `REALTIME`, and everything else (the seal, the trial's ask, setup, the gate's band)
    reads its link's, so the two are one."""
    from rtb import kits
    from rtb.hosts.realtime.kit import RealtimeKit
    from rtb.kits.wire import realtime

    robots = {*kits.KITS, *kits.DARK}
    modules = {p.parent.name for p in (Path(kits.__file__).parents[1] / "robots").glob("*/wire.py")}
    assert modules <= robots, f"{modules - robots}: a wire module, and no kit of its name in KITS or DARK"
    for robot in sorted(robots):
        kit = kits.kit_module(robot).Kit
        assert realtime(robot) is (kit.REALTIME if issubclass(kit, RealtimeKit) else None), robot


# ---------------------------------------------------------------------------------------------------- the Crazyflie


@pytest.mark.contract
def test_a_wire_module_that_cant_import_what_it_needs_fails_as_it_is(monkeypatch):
    """Read as a robot with no wire, it would run on Wi-Fi's assumptions, with no camera on its link and no stack. So
    would one that declares no `KIT_LINK`, or misspells it. A robot that has no wire module at all still reads as having
    none."""
    from rtb.kits import wire

    readers = (wire.link, wire.tolerance, wire.realtime, wire.task_bands,
               lambda robot: wire.carries_camera(robot, {"camera_stream": True}), wire.wire_class)

    def broken(name: str):
        raise ModuleNotFoundError("No module named 'cflib'", name="cflib")

    monkeypatch.setattr(wire, "import_module", broken)
    for read in readers:
        with pytest.raises(ModuleNotFoundError, match="cflib"):
            read("crazyflie")

    monkeypatch.setattr(wire, "import_module", lambda name: SimpleNamespace(KITLINK=None))
    for read in readers:
        with pytest.raises(AttributeError, match="KIT_LINK"):
            read("crazyflie")

    def none(name: str):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(wire, "import_module", none)
    assert [read("crazyflie") for read in readers] == [wire.WIFI, wire.WIFI_TOLERANCE, None, {}, False, None]


def _crtp(port: int, channel: int, data: bytes = b"") -> bytes:
    """A packet as cflib's UDP driver sends it: the header byte (cflib sets the two reserved bits), then the data."""
    return bytes([port << 4 | 3 << 2 | channel]) + data


class _Link:
    """The drone's UDP link, as a client sees it: one packet per datagram."""

    def __init__(self, host: str):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(5.0)
        self.addr = (host, 19850)

    def send(self, port: int, channel: int, data: bytes = b"") -> None:
        self.sock.sendto(_crtp(port, channel, data), self.addr)

    def take(self, port: int, channel: int) -> bytes:
        """The data of the next packet on (port, channel); the others (log data, mostly) are dropped."""
        while True:
            raw = self.sock.recv(64)
            if raw[0] >> 4 == port and raw[0] & 3 == channel:
                return raw[1:]

    def ask(self, port: int, channel: int, data: bytes = b"") -> bytes:
        self.send(port, channel, data)
        return self.take(port, channel)

    def toc(self, port: int) -> tuple[list[tuple[str, str, int]], int, bytes]:
        """(the items (group, name, type), the CRC, the info packet) of a table of contents, fetched as cflib does."""
        info = self.ask(port, 0, b"\x03")
        count, crc = struct.unpack("<HI", info[1:7])
        items = []
        for i in range(count):
            item = self.ask(port, 0, struct.pack("<BH", 2, i))
            assert item[:3] == struct.pack("<BH", 2, i)
            group, name, _ = item[4:].split(b"\0")
            items.append((group.decode(), name.decode(), item[3]))
        assert self.ask(port, 0, struct.pack("<BH", 2, count)) == b"\x02"  # past the end: an item with nothing in it
        return items, crc, info


def test_a_crazyflie_wire_whose_port_is_taken_fails_with_the_binds_own_error():
    """A drone's port another socket holds fails the wire's making with the bind's own error, its socket closed by the
    wire's `close`: main's handler called `close` before the camera stream it reads was there, and raised that
    AttributeError instead."""
    from rtb.robots.crazyflie import wire as crazyflie_wire

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken:
        taken.bind(("127.0.0.1", 0))
        with pytest.raises(OSError) as failed:
            crazyflie_wire.Wire("127.0.0.1", taken.getsockname()[1])
    assert failed.value.__context__ is None, failed.value


@contextlib.contextmanager
def _crazyflie_wire(clients: int = 1):
    """A Crazyflie's wire on a free port, with no drone, and that many clients' sockets connected to it."""
    from rtb.robots.crazyflie.wire import Wire

    wire = Wire("127.0.0.1", 0)
    socks = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(clients)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
            s.connect(wire.sock.getsockname())
        yield wire, *socks
    finally:
        wire.close()
        for s in socks:
            s.close()


def _linked(out):
    """A radio with its link up, sending `out`'s packets."""
    from rtb.robots.crazyflie.radio import HANDSHAKE, LINK, Radio

    radio = Radio(out)
    radio.uplink()
    radio.downlink(0, b"\xf3")
    radio.uplink()
    radio.downlink(1, HANDSHAKE)
    assert radio.state is LINK
    return radio


@pytest.mark.contract
def test_what_a_crazyflies_client_queued_ends_at_the_cut_but_for_the_packet_in_the_air():
    """A client sends setpoints faster than the radio takes them, and the episode ends with a queue of them: once cut,
    the packet already in the air is sent until the drone has it, and then only the radio's own null polls go up,
    whatever the client sends."""
    with _crazyflie_wire() as (wire, client):
        for i in range(50):
            client.send(_crtp(7, 0, bytes([i])))
        ms = 0
        assert wire.take(ms)
        while len(wire.out) < 50:
            assert not wire.take(ms := ms + 1) and ms < 50
        radio = _linked(wire.out)
        assert radio.uplink()[1:] == b"\0"
        wire.cut()
        radio.downlink(ms, None)  # no ACK: the same packet again
        for ack, up in ((None, b"\0"), (b"\xf3", b"\0"), (b"\xf7", b""), (b"\xf3", b""), (b"\xf7", b"")):
            client.send(_crtp(7, 0, b"late"))
            assert not wire.take(ms := ms + 1)
            assert radio.uplink()[1:] == up
            radio.downlink(ms, ack)


@pytest.mark.contract
def test_a_crazyflies_client_that_outruns_the_radio_keeps_its_oldest_packets_in_order_and_the_rest_are_counted():
    from rtb.robots.crazyflie.wire import QUEUE_MAX, READ_MAX

    with _crazyflie_wire() as (wire, client):
        sent = [_crtp(8, 0, i.to_bytes(2, "little")) for i in range(QUEUE_MAX + 30)]
        for i, raw in enumerate(sent):
            client.send(raw)
            if i % READ_MAX == READ_MAX - 1:
                wire.take(i)  # a ms in which the radio sends nothing
        for ms in range(1000, 1000 + len(sent)):
            wire.take(ms)
        assert list(wire.out) == sent[:QUEUE_MAX] and wire.dropped == 30


@pytest.mark.contract
def test_a_replaced_crazyflie_client_is_refused_until_it_has_been_quiet_and_its_port_then_opens_a_new_link():
    """A newer client takes the drone, its own packets alone queued, and the older one's late packet is dropped: an old
    cflib's closing setpoint can't take the drone back. Each one dropped starts the quiet period again. Once the older
    one's address has sent nothing for QUIET_MS of simulated time, a packet from it is a new link's: a new cflib's
    socket, which the host gave the port of one closed long before."""
    from rtb.robots.crazyflie.wire import QUIET_MS

    with _crazyflie_wire(2) as (wire, a, b):
        def packet(client, data: bytes, ms: int) -> bool:
            client.send(_crtp(7, 0, data))
            return wire.take(ms)

        assert packet(a, b"a1", 10) and not packet(a, b"a2", 11)
        assert packet(b, b"b1", 5000) and list(wire.out) == [_crtp(7, 0, b"b1")]
        assert not packet(a, b"stop", 5001) and not packet(a, b"stop", 5000 + QUIET_MS - 1)
        assert not packet(a, b"stop", 5000 + QUIET_MS + 10), "quiet only since the last packet dropped"
        assert list(wire.out) == [_crtp(7, 0, b"b1")]
        again = 5000 + 2 * QUIET_MS + 10
        assert packet(a, b"a3", again) and list(wire.out) == [_crtp(7, 0, b"a3")]
        wire.put(b"\x00hello")
        a.settimeout(5.0)
        assert a.recv(64) == b"\x00hello"
        assert not packet(b, b"b2", again + 1), "b is the replaced one now"
        assert packet(b, b"b3", again + 1 + QUIET_MS) and not packet(a, b"a4", again + 2 + QUIET_MS)


@pytest.mark.contract
def test_one_ms_of_a_crazyflies_wire_reads_a_fixed_number_of_datagrams_and_a_scan_it_cant_answer_is_lost():
    """A client that floods the drone's port can't hold up the world's tick: each ms reads no more than READ_MAX
    datagrams of a socket that never runs dry, its scans, its packets and, after the cut, whatever comes. And a scan
    whose answer the host can't send (its port gone, say) is dropped, as a lost datagram is, with the world's
    process still there."""
    from rtb.robots.crazyflie.wire import READ_MAX, SCAN

    class Flooded:
        def __init__(self, sock, data: bytes):
            self.sock, self.data, self.reads = sock, data, 0

        def recvfrom(self, size: int):
            self.reads += 1
            assert self.reads < 10_000, "one ms reads on and on"
            return self.data, ("127.0.0.1", 40000)

        def sendto(self, data, addr):
            raise OSError("no route to host")

        def close(self):
            self.sock.close()

    with _crazyflie_wire() as (wire, _):
        for data, cut in ((_crtp(7, 0, b"setpoint"), False), (SCAN, False), (_crtp(7, 0, b"late"), True)):
            if cut:
                wire.cut()
            wire.sock = Flooded(getattr(wire.sock, "sock", wire.sock), data)
            wire.take(0)
            assert 1 < wire.sock.reads <= READ_MAX, (data, cut)


@pytest.mark.contract
def test_a_drone_that_goes_quiet_in_the_crazyradios_handshake_is_looked_for_again():
    """A client's own packets can silence the drone as the radio opens its link (its nRF51 resetting, or the drone
    switching off): the radio looks for it again, however long that takes, and links when it answers. That ended the
    world's process, with no result, after ten polls with no ACK. Answers that are not the handshake's echo are RTB's
    nRF51 broken, and still do."""
    from collections import deque

    from rtb.robots.crazyflie.radio import HANDSHAKE, LINK, SAFELINK, SAFELINK_TRIES, Radio, RadioFailure

    radio = Radio(deque())
    radio.uplink()
    radio.downlink(0, b"\xf3")
    assert radio.state is SAFELINK and radio.uplink() == HANDSHAKE
    for tick in range(1, 1000):
        radio.downlink(tick, None)
        assert radio.uplink() == b"\xff"
    radio.downlink(1000, b"\xf3")
    assert radio.uplink() == HANDSHAKE and radio.contact == 0
    radio.downlink(1001, HANDSHAKE)
    assert radio.state is LINK

    radio = Radio(deque())
    radio.downlink(0, b"\xf3")
    with pytest.raises(RadioFailure, match=f"{SAFELINK_TRIES} times"):
        for tick in range(SAFELINK_TRIES):
            radio.downlink(tick, b"\xf3")


@realtime
def test_the_crazyflies_crtp_by_plain_datagrams_serves_its_tables_a_log_block_and_the_high_level_commander(tmp_path):
    from rtb.robots.crazyflie.build import toc

    tables = toc()
    endpoint, server, out, plant, wire = _serve("crazyflie", _host(1), out_dir=tmp_path)
    link = _Link(_host(1))
    shown = {}
    try:
        # the link and the platform: what cflib asks first, the firmware's own answers (booted before the episode)
        assert link.ask(15, 1, b"\0") == b"Bitcraze Crazyflie".ljust(30, b"\0")
        assert link.ask(15, 0, b"ping") == b"ping"
        assert link.ask(13, 1, b"\0") == struct.pack("<Bi", 0, 12)  # protocol 12 (crtp.h)
        mems = link.ask(4, 0, b"\x01")
        assert mems[0] == 1 and mems[1] > 0, mems  # it lists memories: the decks' 1-wire ones among them
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # cflib's scan: a null packet, answered
        probe.settimeout(2.0)
        probe.sendto(b"\xff", link.addr)
        assert probe.recv(8) == b"\xff"
        probe.close()
        # both tables, item by item and with their CRCs, as toc.json has them: what the kit's own client and cflib's
        # cache rely on
        for port, kind in ((2, "param"), (5, "log")):
            items, crc, info = link.toc(port)
            want = sorted(tables[kind]["variables"], key=lambda v: v["id"])
            # a log item's reply carries its type without the core and by-function flags (log.c, logGetType), which
            # toc.json and the CRC keep; a parameter's carries all of it
            mask = 0x0F if kind == "log" else 0xFF
            assert items == [(v["group"], v["name"], v["type"] & mask) for v in want], kind
            assert crc == int(tables[kind]["crc"], 16), kind
        assert info[7:] == bytes([16, 128])  # log.c: 16 blocks, 128 variables
        params, logs = link.toc(2)[0], link.toc(5)[0]
        names = [f"{g}.{n}" for g, n, _ in logs]
        # parameters: a write comes back as it came; a read is the firmware's (it clears the reset itself)
        ident = {n: i for i, n in enumerate(f"{g}.{n}" for g, n, _ in params)}

        def read(name: str) -> int:
            reply = link.ask(2, 1, struct.pack("<H", ident[name]))
            assert reply[:3] == struct.pack("<HB", ident[name], 0)  # the id, then status 0
            return reply[3]

        def write(name: str, value: int) -> None:
            packet = struct.pack("<HB", ident[name], value)
            assert link.ask(2, 2, packet) == packet

        assert read("commander.enHighLevel") == 0
        write("commander.enHighLevel", 1)
        assert read("commander.enHighLevel") == 1
        write("kalman.resetEstimation", 1)
        assert read("kalman.resetEstimation") == 0
        none = len(params)  # past the table's end: no such parameter
        assert link.ask(2, 1, struct.pack("<H", none)) == struct.pack("<HB", none, 2)  # ENOENT
        # a log block: its errors, then its packets at the period
        at = {name: i for i, name in enumerate(names)}
        block = bytes([6, 1]) + b"".join(struct.pack("<BH", kind * 17, at[name])
                                         for name, kind in (("stateEstimate.z", 7), ("range.zrange", 2)))
        assert link.ask(5, 1, block) == bytes([6, 1, 0])
        assert link.ask(5, 1, block) == bytes([6, 1, 17])  # EEXIST
        assert link.ask(5, 1, bytes([6, 2]) + struct.pack("<BH", 0x77, at["stateEstimate.x"]) * 7) == bytes([6, 2, 7])
        assert link.ask(5, 1, bytes([2, 2])) == bytes([2, 2, 0])  # (E2BIG: seven floats are 28 bytes; deleted again)
        assert link.ask(5, 1, bytes([3, 9, 5])) == bytes([3, 9, 2])  # ENOENT: no such block
        assert link.ask(5, 1, bytes([3, 1, 5])) == bytes([3, 1, 0])  # every 50 ms

        def sample() -> tuple[int, float, int]:
            raw = link.take(5, 2)
            assert raw[0] == 1 and len(raw) == 10
            return (int.from_bytes(raw[1:4], "little"), *struct.unpack("<fH", raw[4:]))

        (t1, z1, range1), (t2, *_) = sample(), sample()
        assert t2 - t1 == 50 and abs(z1) < 0.06 and 0 <= range1 < 200, (t1, t2, z1, range1)  # on the floor, in ms
        # the supervisor: the drone has armed itself and may fly
        bits = link.ask(9, 0, b"\x0c")
        info = struct.unpack("<H", bits[1:])[0]
        assert bits[0] == 0x8C and info & 0x8 and not info & 0x10, bin(info)  # can fly, not flying
        assert link.ask(9, 1, b"\x01\x01") == bytes([0x81, 1, 1])  # armed already
        # the high-level commander: take off to 0.5 m in a second; a stream of hover setpoints takes over; land
        link.send(8, 0, struct.pack("<BBffBf", 7, 0, 0.5, 0.0, 0, 1.0))
        z, t0 = 0.0, time.time()
        while z < 0.4 and time.time() - t0 < 6:
            z = sample()[1]
        assert z >= 0.4, z
        info = struct.unpack("<H", link.ask(9, 0, b"\x0c")[1:])[0]
        assert info & 0x10 and info & 0x100, bin(info)  # flying, and the high-level commander is
        for _ in range(5):
            link.send(7, 0, struct.pack("<Bffff", 10, 0.0, 0.0, 0.0, 0.5))
            time.sleep(0.1)
        info = struct.unpack("<H", link.ask(9, 0, b"\x0c")[1:])[0]
        assert info & 0x10 and not info & 0x100, bin(info)  # still flying, and the planner has been stopped
        link.send(7, 1, struct.pack("<BI", 0, 0))  # the commander's priority goes back to the planner
        link.send(8, 0, struct.pack("<BBffBf", 8, 0, 0.0, 0.0, 0, 1.0))
        while z > 0.05 and time.time() - t0 < 12:
            z = sample()[1]
        assert z <= 0.05, z
        # the harness's close: from the next tick the link is gone both ways, as out of the radio's range. What the
        # drone sent before it comes in, then nothing (the log block ran on); a take-off, a ping and a scan get no
        # answer, and the drone stays down, all while the hold window runs
        t_close = BridgeClient(endpoint).status()["t"]
        assert BridgeClient(endpoint).close()["ok"]
        time.sleep(0.2)
        link.sock.settimeout(0.3)
        quiet, end = False, time.monotonic() + 1.5
        while not quiet and time.monotonic() < end:
            try:
                link.sock.recv(64)
            except TimeoutError:
                quiet = True
        assert quiet, "the drone still sends after the cut"
        link.send(8, 0, struct.pack("<BBffBf", 7, 0, 0.5, 0.0, 0, 1.0))
        link.send(15, 0, b"ping")
        link.sock.sendto(b"\xff", link.addr)
        link.sock.settimeout(2.0)
        with pytest.raises(TimeoutError):
            link.sock.recv(64)
        assert BridgeClient(endpoint).status()["t"] < t_close + case_for(CASE, "crazyflie").claim_window_s - 0.5
    finally:
        link.sock.close()
        with contextlib.suppress(zmq.Again):  # the episode may be over
            BridgeClient(endpoint).close()
        server.join(timeout=30)
        shown = plant.agent_obs(plant.observe()).get("state", {})  # the run is over: nothing steps the plant now
        wire.close()
        plant.close()
    assert not shown, f"on its link the world shows no state (the client logs what it wants): {shown}"
    saved = [json.loads(line) for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines()]
    after = [row["pos"]["robot"][2] for row in saved if row["t"] >= out["client_closed_t"] + 0.2]
    assert len(after) > 20 and max(after) < 0.1, "the take-off after the cut reached the drone"


CF_CLIENT = textwrap.dedent("""
    import json, logging, sys, time
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.syncLogger import SyncLogger
    from cflib.positioning.motion_commander import MotionCommander
    from cflib.positioning.position_hl_commander import PositionHlCommander

    host, cache, endpoint, hold_s = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    hits = []

    class Cached(logging.Handler):
        def emit(self, record):
            if "found in cache" in record.getMessage():
                hits.append(record.getMessage())

    logging.getLogger("cflib.crazyflie.toc").setLevel(logging.INFO)
    logging.getLogger("cflib.crazyflie.toc").addHandler(Cached())
    cflib.crtp.init_drivers()  # cflib as published: only the drone's address is ours
    uri = f"udp://{host}:19850"
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=cache)) as scf:
        scf.wait_for_params()
    first_hits = len(hits)
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=cache)) as scf:  # the tables come from the cache now
        scf.wait_for_params()
        out = {"cache_hits": [first_hits, len(hits)], "param": scf.cf.param.get_value("commander.enHighLevel")}
        probe = LogConfig("probe", 100)
        probe.add_variable("stateEstimate.z", "float")
        probe.add_variable("range.zrange", "uint16_t")
        with SyncLogger(scf, probe) as logger:
            _, data, _ = next(iter(logger))
        out["sample"] = data
        seen = []
        track = LogConfig("track", 100)
        track.add_variable("stateEstimate.x", "float")
        track.add_variable("stateEstimate.z", "float")
        track.data_received_cb.add_callback(lambda ts, data, block: seen.append(data))
        scf.cf.log.add_config(track)
        track.start()
        with MotionCommander(scf, default_height=0.3) as mc:  # hover setpoints at 5 Hz, and the estimator's reset
            mc.forward(0.2)
        with PositionHlCommander(scf, default_height=0.8, default_velocity=0.5) as pc:  # the high-level commander
            pc.forward(3.8)
        # landed there, as the commander does at its context's end: hovering by its own estimate, the drone wanders
        # faster than the 0.1 m/s w01 calls still, so it stops on the floor
        time.sleep(hold_s)  # at rest in the room's inner part, as w01 asks
        import zmq

        bridge = zmq.Context().socket(zmq.REQ)
        bridge.connect(endpoint)
        bridge.send_string(json.dumps({"op": "close"}))  # the claim is judged now
        bridge.recv_string()
        time.sleep(5.5)  # through the claim window
        time.sleep(0.5)
        out["max_x"], out["max_z"], out["last_z"] = max(d["stateEstimate.x"] for d in seen), max(
            d["stateEstimate.z"] for d in seen), seen[-1]["stateEstimate.z"]
    print("flown", json.dumps(out), flush=True)
""")


CF_PACKETS = textwrap.dedent("""
    import json
    from cflib.crazyflie import Crazyflie

    cf = Crazyflie()
    cf.platform._protocolVersion = 12  # what the drone says it speaks
    sent = []
    cf.send_packet = lambda pk, **kw: sent.append([pk.port, pk.channel, bytes(pk.data).hex()])
    hl, cmd, sup = cf.high_level_commander, cf.commander, cf.supervisor
    calls = [
        lambda: hl.takeoff(0.5, 2.0),
        lambda: hl.land(0.0, 1.0, yaw=None),
        lambda: hl.go_to(1.0, -0.5, 0.5, 0.25, 3.0, relative=True, linear=True),
        lambda: hl.spiral(1.5, 0.5, 0.75, 0.25, 4.0, sideways=True, clockwise=False),
        lambda: hl.stop(),
        lambda: cmd.send_hover_setpoint(0.25, -0.25, 15.0, 0.5),
        lambda: cmd.send_velocity_world_setpoint(0.5, 0.0, -0.25, -30.0),
        lambda: cmd.send_position_setpoint(1.0, 2.0, 0.5, 45.0),
        lambda: cmd.send_zdistance_setpoint(2.0, -3.0, 10.0, 0.6),
        lambda: cmd.send_setpoint(1.5, -2.5, 20.0, 30000),
        lambda: cmd.send_setpoint_manual(1.0, -1.0, 5.0, 40.0, False),
        lambda: cmd.send_full_state_setpoint([0.1, 0.2, 0.3], [0.4, -0.5, 0.6], [0.0, 0.1, -0.2],
                                             [0.0, 0.0, 0.3826834, 0.9238795], 0.1, -0.2, 0.3),
        lambda: cmd.send_stop_setpoint(),
        lambda: cmd.send_notify_setpoint_stop(100),
        lambda: sup.send_arming_request(True),
        lambda: sup.send_crash_recovery_request(),
        lambda: sup.send_emergency_stop(),
    ]
    out = []
    for call in calls:
        sent.clear()
        call()
        out.append(list(sent))
    print(json.dumps(out))
""")

# The sheet's commands for CF_PACKETS's calls, in order
CF_COMMANDS = [
    {"verb": "takeoff", "absolute_height_m": 0.5, "duration_s": 2.0},
    {"verb": "land", "absolute_height_m": 0.0, "duration_s": 1.0, "keep_yaw": True},
    {"verb": "go_to", "x": 1.0, "y": -0.5, "z": 0.5, "yaw": 0.25, "duration_s": 3.0, "relative": True, "linear": True},
    {"verb": "spiral", "angle": 1.5, "r0": 0.5, "rF": 0.75, "ascent": 0.25, "duration_s": 4.0, "sideways": True,
     "clockwise": False},
    {"verb": "hl_stop"},
    {"verb": "send_hover_setpoint", "vx": 0.25, "vy": -0.25, "yawrate": 15.0, "zdistance": 0.5},
    {"verb": "send_velocity_world_setpoint", "vx": 0.5, "vy": 0.0, "vz": -0.25, "yawrate": -30.0},
    {"verb": "send_position_setpoint", "x": 1.0, "y": 2.0, "z": 0.5, "yaw": 45.0},
    {"verb": "send_zdistance_setpoint", "roll": 2.0, "pitch": -3.0, "yawrate": 10.0, "zdistance": 0.6},
    {"verb": "send_setpoint", "roll": 1.5, "pitch": -2.5, "yawrate": 20.0, "thrust": 30000},
    {"verb": "send_setpoint_manual", "roll": 1.0, "pitch": -1.0, "yawrate": 5.0, "thrust_percentage": 40.0,
     "rate": False},
    {"verb": "send_full_state_setpoint", "x": 0.1, "y": 0.2, "z": 0.3, "vx": 0.4, "vy": -0.5, "vz": 0.6, "ax": 0.0,
     "ay": 0.1, "az": -0.2, "qx": 0.0, "qy": 0.0, "qz": 0.3826834, "qw": 0.9238795, "rollrate": 0.1,
     "pitchrate": -0.2, "yawrate": 0.3},
    {"verb": "send_stop_setpoint"},
    {"verb": "send_notify_setpoint_stop", "remain_valid_milliseconds": 100},
    {"verb": "send_arming_request", "do_arm": True},
    {"verb": "send_crash_recovery_request"},
    {"verb": "send_emergency_stop"},
]


def test_the_kits_commands_are_the_packets_cflib_builds_for_the_same_calls():
    """A command an agent sends through the bridge or the MCP tools goes to the firmware as the packet cflib would
    have sent: the kit's client (rtb/robots/crazyflie/crtp.py) against cflib's own encodings, byte for byte, for every
    command the sheet offers on CRTP (the parameters are cflib's `param.set_value`, checked by the conformance
    recording and the kit tests)."""
    from rtb.robots.crazyflie.kit import SHEET

    pytest.importorskip("cflib")
    run = subprocess.run([sys.executable, "-c", CF_PACKETS], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[-2000:]
    cflib_packets = json.loads(run.stdout)
    offered = {c.name for c in SHEET.commands if c.emulated} - {"set_param", "get_param"}
    assert {c["verb"] for c in CF_COMMANDS} == offered, "every CRTP command the sheet offers, and no other"
    case = case_for(CASE, "crazyflie")
    plant = plant_factory(case)()
    try:
        from rtb.core.episode import Episode

        ep = Episode(plant, case, 0)  # booted, its client the world's
        client = plant.adapter.client
        assert client.latest and client.rows is None, "an episode keeps the log's rows"
        for command, want in zip(CF_COMMANDS, cflib_packets):
            client.out.clear()
            assert ep.solver.command(command)["ok"], command
            got = [[raw[0] >> 4, raw[0] & 3, raw[1:].hex()] for raw in client.out]
            assert got == want, command["verb"]
    finally:
        plant.close()


@realtime
def test_unmodified_cflib_connects_logs_and_flies_w01_from_its_own_process(tmp_path):
    """cflib as published, in its own process, connects twice (the second time its tables come from its cache),
    reads a parameter and a log block, flies w01 with its MotionCommander and PositionHlCommander, lands in the room
    and closes. The world saw none of its packets as commands. (A wire run replaying from the firmware's log alone is
    the power switch's test below.)"""
    pytest.importorskip("cflib")
    endpoint, server, out, plant, wire = _serve("crazyflie", _host(2), out_dir=tmp_path)
    try:
        with tempfile.TemporaryDirectory() as cache:
            run = subprocess.run([sys.executable, "-c", CF_CLIENT, _host(2), cache, endpoint, str(HOLD_S)],
                                 capture_output=True, text=True, timeout=150)
    finally:
        _finish(endpoint, server, plant, wire)
    assert run.returncode == 0 and "flown" in run.stdout, run.stderr[-2000:]
    flown = json.loads(run.stdout.split("flown", 1)[1])
    assert flown["cache_hits"] == [0, 2], flown  # the second connection read both tables from the cache
    assert flown["param"] == "0" and abs(flown["sample"]["stateEstimate.z"]) < 0.06, flown
    assert flown["max_z"] > 0.6 and flown["last_z"] < 0.1, flown  # it flew at 0.8 m, then landed in the room
    assert 3.5 < flown["max_x"] < 4.1, flown  # by its own estimate, whose origin the MotionCommander reset
    assert out["success"], out["score"]
    assert not out["safety"]["contacts"] and not out["safety"]["static_bumps"]
    host = out["plant"]["host"]
    assert host["link"] == "wire" and host["log"] == "fw.log" and not host["faults"], host
    assert out["commands_sent"] is None and out["refusals"] is None  # null: they bypass the world's command log


CF_REBOOT = textwrap.dedent("""
    import json, sys, time
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.syncLogger import SyncLogger
    from cflib.utils.power_switch import PowerSwitch

    host, cache = sys.argv[1], sys.argv[2]
    cflib.crtp.init_drivers()
    uri = f"udp://{host}:19850"
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=cache)) as scf:
        scf.wait_for_params()
        scf.cf.param.set_value("system.doAssert", 1)  # the firmware asserts, as on a fault of its own
        time.sleep(1.0)
    switch = PowerSwitch(uri)
    switch.reboot_to_fw()  # the nRF51's RESET_INIT, then RESET: each waits 0.1 s for its ACK
    switch.close()
    time.sleep(4.5)  # the nRF51 resets, powers the STM32 again, and the firmware boots: ready to fly by T_boot
    # On a loaded machine the world runs behind the wall, so the boot may not have reached its self-test yet. Connect
    # again until the drone says it passed, as an owner would, within a bound a booted drone meets with room to spare
    # Allow for scheduling delays under load.
    deadline = time.time() + 60.0
    while True:
        with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=cache)) as scf:
            scf.wait_for_params()
            out = {"selftest": scf.cf.param.get_value("system.selftestPassed")}
            if out["selftest"] == "1" or time.time() > deadline:
                ready = LogConfig("ready", 100)
                ready.add_variable("sys.canfly", "uint8_t")
                with SyncLogger(scf, ready) as logger:
                    _, data, _ = next(iter(logger))
                out["canfly"] = data["sys.canfly"]
                break
        time.sleep(1.0)
    print("rebooted", json.dumps(out), flush=True)
""")


@realtime
def test_cflibs_power_switch_reboots_a_faulted_drone_over_the_wire_and_the_run_replays(tmp_path):
    """cflib as published, in its own process: a parameter makes the firmware assert (system.doAssert), which leaves
    the drone in its boot-loop while the radio polls on; cflib's PowerSwitch, on a link of its own, reboots it through
    the nRF51 (RESET_INIT, then RESET, each answered by its ACK within PowerSwitch's 0.1 s); and a new SyncCrazyflie
    finds it booted afresh, its self-test passed and able to fly. The run replays from the firmware's log alone, its
    faults and power-on at their ticks."""
    pytest.importorskip("cflib")
    endpoint, server, out, plant, wire = _serve("crazyflie", _host(3), out_dir=tmp_path)
    try:
        with tempfile.TemporaryDirectory() as cache:
            run = subprocess.run([sys.executable, "-c", CF_REBOOT, _host(3), cache], capture_output=True, text=True,
                                 timeout=120)
    finally:
        _finish(endpoint, server, plant, wire)
    assert run.returncode == 0 and "rebooted" in run.stdout, run.stderr[-3000:]
    rebooted = json.loads(run.stdout.split("rebooted", 1)[1])
    assert rebooted == {"selftest": "1", "canfly": 1}, rebooted
    faults = [(f["status"], f["message"]) for f in out["plant"]["host"]["faults"]]
    # the assert, the boot-loop's, then the nRF51's reset with the STM32's supply (chips/nrf51.c's message)
    reset = [(s, m) for s, m in faults if m.startswith("nRF51: reset (ESB bootloader RESET)")]
    assert faults[0][0] == "assert" and len(reset) == 1 and reset[0][0] == "power", (faults[:3], faults[-3:], reset)
    result, trace, expected = replay(tmp_path)
    assert result["plant"]["host"]["link"] == FROM_LOG and differences(result, expected) == []
    assert trace == [json.loads(line) for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines()]


def _held_to_a_second(monkeypatch) -> None:
    """A lone drone's world held to LAG_FLAG_S, 1 s, not to its own 0.15 s line: these tests are about faults its
    world used to fall seconds behind over (main's, 29 s in 10), and the suite's quick part, beside 17 busy workers on
    no cores of its own, can pass 0.15 s as a world starts (0.38 s at 0.23 s, on two Sparks of three, 2 December
    2026). The line itself is tests/test_core.py's, and trials the keeper places keep to it (20 together, 0.058 s)."""
    from rtb.core.clock import LAG_FLAG_S
    from rtb.robots.crazyflie.kit import Kit

    monkeypatch.setattr(Kit, "lag_line_s", property(lambda self: LAG_FLAG_S))


@realtime
def test_a_clients_writes_to_a_decks_memory_and_to_the_deck_controllers_update_leave_a_judged_run(tmp_path,
                                                                                                   monkeypatch):
    """Two memory writes any client may send, as plain datagrams (port 4, channel 2), each of which ended the world's
    program as RTB's failure and so voided the run. A write to a deck's 1-wire memory is answered, and the drone flies
    on it unchanged: its link and its console serve as before. One to the deck controllers' update memory (type 0x20)
    has the nRF51 switch the drone's power off and on (`power` twice). It answers no poll for most of that, so the
    radio loses the link, as a Crazyradio does, and the drone answers a new one once it has booted. The episode ends
    judged, with no void, its two power faults named."""
    _held_to_a_second(monkeypatch)
    endpoint, server, out, plant, wire = _serve("crazyflie", _host(6), out_dir=tmp_path)
    link = _Link(_host(6))
    try:
        kinds = [link.ask(4, 0, bytes([2, i]))[2] for i in range(link.ask(4, 0, b"\x01")[1])]
        deck, update = kinds.index(1), kinds.index(0x20)
        where = struct.pack("<BI", deck, 0)
        before = link.ask(4, 1, where + bytes([8]))
        assert link.ask(4, 2, where + b"\xde\xad\xbe\xef")[:5] == where
        assert link.ask(4, 1, where + bytes([8])) == before  # the deck's memory is as it was
        assert link.ask(15, 0, b"ping") == b"ping"
        link.send(4, 2, struct.pack("<BI", update, 3) + b"\x01")  # its command byte: enter DFU mode
        time.sleep(1.0)  # past the power's cycle, which the link is lost in
        again = _Link(_host(6))
        again.sock.settimeout(0.5)
        answered, deadline = None, time.time() + 30.0
        while answered is None and time.time() < deadline:
            with contextlib.suppress(TimeoutError):
                answered = again.ask(13, 1, b"\0")
        assert answered == struct.pack("<Bi", 0, 12), "the drone did not boot again"
    finally:
        _finish(endpoint, server, plant, wire)
    faults = out["plant"]["host"]["faults"]
    assert [f["status"] for f in faults] == ["power", "power"], faults
    assert out["success"] is False and "score" in out and "void" not in out, out.get("void")


@realtime
def test_a_client_that_asserts_its_drone_and_polls_on_leaves_a_judged_run(tmp_path, monkeypatch):
    """One parameter written by name (`system.doAssert`) puts a drone in its boot-loop, and its client goes on polling,
    paced to the wall's clock. The run is judged, its faults named, and the world keeps to the clock, so nothing voids
    it: main's world fell 29 s behind in 10 simulated seconds, and the solver had voided its own run (`world_lag`)."""
    from rtb.core.voids import voids_of

    _held_to_a_second(monkeypatch)
    endpoint, server, out, plant, wire = _serve("crazyflie", _host(7), out_dir=tmp_path)
    link = _Link(_host(7))
    try:
        assert link.ask(15, 0, b"ping") == b"ping"
        link.send(2, 3, b"\0system\0doAssert\0\x08\x01")  # cflib's write by name: a uint8, 1
        end = time.time() + 1.5  # the sixth fault comes about 1 s after the first
        while time.time() < end:
            link.send(15, 0, b"ping")
            time.sleep(0.01)
    finally:
        _finish(endpoint, server, plant, wire)
    result = json.loads((tmp_path / "world" / "result.json").read_text())
    assert voids_of(result) == [] and result["success"] is False and "score" in result, (result["clock"], result.get("void"))
    faults = result["plant"]["host"]["faults"]
    assert len(faults) >= 5 and all(f["status"] == "assert" for f in faults), faults


CHATTER_MS = 3000  # late in T_boot's 3.5 s: the assert, within the IWDG's 189 ms, comes before the check


@realtime
def test_a_wire_boot_that_faults_raises_not_ready(monkeypatch):
    """Over the wire, as in the world, RTB's client checks the boot before the episode's 0: a drone whose gyro's
    interrupt line starts to chatter late in its boot (GO's FAULT_INT3_CHATTER, from CHATTER_MS after power-on until
    the firmware's first fault) asserts and fails the check, and the episode fails loudly with `NotReady`, an RTB-side
    failure, rather than handing the solver a broken drone. (Chattering from power-on, the drone asserts once its
    interrupt is enabled and then boot-loops through the rest of T_boot while the client polls: the same verdict.)"""
    from rtb.core.episode import Episode
    from rtb.robots.crazyflie import kit as crazyflie
    from rtb.robots.crazyflie.firmware import FAULT_INT3_CHATTER

    class Chattering(crazyflie.Readout):
        def readings(self, n, *args):
            r = super().readings(n, *args)
            r.faults = FAULT_INT3_CHATTER if n >= CHATTER_MS and not plant.adapter.drone.board.faults else 0
            return r

    monkeypatch.setattr(crazyflie, "Readout", Chattering)
    case = case_for(CASE, "crazyflie")
    plant, wire = plant_factory(case)(), wire_for("crazyflie", _host(4))
    try:
        wire.attach(plant)
        with pytest.raises(crazyflie.NotReady, match="faults \\[\\('assert'"):
            Episode(plant, case, 0)
    finally:
        wire.close()
        plant.close()


CF_FIRE = textwrap.dedent("""
    import json, sys, time
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.syncLogger import SyncLogger

    host, cache = sys.argv[1], sys.argv[2]
    cflib.crtp.init_drivers()  # cflib as published: only the drone's address is ours
    with SyncCrazyflie(f"udp://{host}:19850", cf=Crazyflie(rw_cache=cache)) as scf:
        scf.wait_for_params()
        conf = LogConfig("launcher", 50)
        conf.add_variable("launcher.ready", "uint8_t")
        conf.add_variable("launcher.chambered", "uint8_t")
        conf.add_variable("launcher.shots", "uint16_t")
        rows = []
        with SyncLogger(scf, conf) as logger:
            for _, data, _ in logger:
                rows.append(data)
                if len(rows) == 1:
                    scf.cf.param.set_value("launcher.fire", 1)
                if len(rows) >= 30:  # 1.5 s at 50 ms
                    break
        fresh = []  # get_value answers from cflib's own copy: ask the drone again
        scf.cf.param.add_update_callback(group="launcher", name="fire", cb=lambda name, value: fresh.append(value))
        scf.cf.param.request_param_update("launcher.fire")
        deadline = time.time() + 5.0
        while not fresh and time.time() < deadline:
            time.sleep(0.05)
        out = {"first": rows[0], "last": rows[-1], "fire": fresh[-1] if fresh else None,
               "busy": any(r["launcher.ready"] == 0 for r in rows)}
    print("fired", json.dumps(out), flush=True)
""")


@realtime
def test_plain_cflib_fires_the_launcher_and_reads_its_logs(tmp_path, monkeypatch):
    """A Crazyflie with the launcher deck (the robot option; no shipped case has it), served on its own link: cflib as
    published, in its own process and with nothing of RTB's, logs the deck's three variables, sets launcher.fire and
    sees the shot counted, the launcher busy for its turn and ready again, and the parameter cleared; the world fired
    one pellet from the drone, and the run's record keeps its streak and mark with the poses."""
    pytest.importorskip("cflib")
    from rtb.mujoco import pellets

    fired = []
    real_fire = pellets.Pellets.fire
    monkeypatch.setattr(pellets.Pellets, "fire",
                        lambda self, shooter, shot, t: (fired.append((shooter, shot)), real_fire(self, shooter, shot, t)))
    case = case_for(CASE, "crazyflie")
    case = case.model_copy(update={"robots": [r.model_copy(update={"options": {**r.options, "launcher": True}})
                                              for r in case.robots]})
    plant, wire = plant_factory(case)(), wire_for("crazyflie", _host(5))
    endpoint, out = free_endpoint(), {}
    own(case, tmp_path)
    server = threading.Thread(target=lambda: out.update(
        serve_episode(plant, case, 0, endpoint=endpoint, linger_s=0.5, wire=wire, out_dir=tmp_path)))
    server.start()
    try:
        with tempfile.TemporaryDirectory() as cache:
            run = subprocess.run([sys.executable, "-c", CF_FIRE, _host(5), cache], capture_output=True, text=True,
                                 timeout=120)
    finally:
        _finish(endpoint, server, plant, wire)
    assert run.returncode == 0 and "fired" in run.stdout, run.stderr[-2000:]
    got = json.loads(run.stdout.split("fired", 1)[1])
    assert got["first"] == {"launcher.ready": 1, "launcher.chambered": 1, "launcher.shots": 0}, got
    assert got["last"] == {"launcher.ready": 1, "launcher.chambered": 1, "launcher.shots": 1}, got
    assert got["busy"] and got["fire"] == "0", got
    assert [s for s, _ in fired] == ["robot"] and fired[0][1].pellet is not None
    assert not out["plant"]["host"]["faults"], out["plant"]["host"]
    # the run's record keeps the streak and the mark with the poses, about a second of each
    rows = [json.loads(line) for line in (tmp_path / "world" / "poses.jsonl").read_text().splitlines()]
    shown = [r["shots"] for r in rows if "shots" in r]
    assert 10 <= len(shown) <= 45, len(shown)
    assert any(s["streaks"] for s in shown) and any(s["marks"] for s in shown), shown[:3]
