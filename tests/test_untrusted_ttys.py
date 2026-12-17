"""What a tty carries is untrusted input (rtb/hosts/links.py's text), on every serial port a kit's device model serves: the
B601's CAN bridge (rtb/kits/damiao.py), which a solver with a login writes itself, and the Microduck's Dynamixel bus, LeKiwi's
STS3215 bus and the TurtleBot3's lidar, which their makers' programs write.

- **One result a frame, in order:** a frame the model refuses is a `Refusal`; the frames on both sides of it, in the same
  write, are acted on and answered.
- **No bytes fail a model:** frames whose every field but their framing is drawn at random, and plain random bytes, in
  random pieces, raise nothing and make no `Failure`, which would void a run as the world's own (the gate's
  `tty_failed`). A good frame after all of them is served.
- **No flood gets ahead of the wire:** the real-time host's own loop (`Host.serve`) reads a tty no faster than the wire
  behind it carries the bytes, good or junk, past `AHEAD_NS` and one read, so what a device holds is bounded however
  long a program floods it, and it reads on as the wire drains, which never goes idle. The traffic is made here, the
  clock is the test's, and everything checked is a count: nothing depends on the machine's speed. Before this held (30
  November 2026), the B601's queue grew by some 15,000 answers a second, and each of the devices process's looks cost
  more than the last, until it was late enough to void the run.
- **A look at a bus costs what is due**, not what waits, which is copied by none.
"""

import ctypes
import gc
import json
import os
import select
import socket
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.hosts.links import DEVICE, PROGRAM, Accepted, Failure, PtyLink, Refusal, Tty, UsbCdcLink, usb_ns, wire_ns
from rtb.robots.b601 import devices as bd
from rtb.kits import damiao as dm
from rtb.kits import dynamixel as dx
from rtb.kits import lds03, sts3215
from rtb.robots.b601.body import MOTORS
from rtb.robots.microduck.devices import ImuBoard, Servo

FRAMES = 3_000  # each port's frames drawn at random


MS = 1_000_000


def _at(baud: int):
    return SimpleNamespace(tty=SimpleNamespace(termios2=lambda: (0, baud)))


class B601:
    good = dm.encode_tx(dm.BROADCAST, bytes([1, 0, dm.REQUEST, 0, 0, 0, 0, 0]))
    bad = (dm.encode_tx(dm.BROADCAST, bytes([1, 0, dm.READ, 0, 0, 0, 0, 0])),  # a register no world models
           dm.encode_tx(0x001, bytes(4)))  # a frame too short for a motor
    wire_ns = staticmethod(usb_ns)  # the least time its wire takes to carry so many bytes

    def __init__(self):
        self.device = dm.Bridge([dm.Motor(i + 1, i + 0x11, MOTORS[n]) for i, n in enumerate(bd.NAMES)])

    def frame(self, rng) -> bytes:
        motor = int(rng.integers(0, 9))
        can_id = int(rng.choice([motor, 0x100 + motor, 0x200 + motor, 0x300 + motor, dm.BROADCAST]))
        data = bytearray(rng.bytes(8))
        if rng.random() < 0.3:
            data[:7] = b"\xff" * 7
            data[7] = int(rng.integers(0xF8, 0x100))
        elif can_id == dm.BROADCAST:
            kinds, rids = [dm.READ, dm.WRITE, dm.REQUEST, dm.STORE, 0x99], [*dm.REGISTERS, 0, 255]
            data[:4] = bytes([motor, 0, int(rng.choice(kinds)), int(rng.choice(rids))])
            if rng.random() < 0.5:
                data[4:] = rng.choice([1, 2, 3, 4, 0x7F800000, 0x7FC00000, 0x7F7FFFFF, 1]).astype("<u4").tobytes()
        raw = bytearray(dm.encode_tx(can_id, bytes(data[:rng.choice([8, 8, 8, int(rng.integers(0, 9))])])))
        if rng.random() < 0.1:
            raw[int(rng.integers(3, dm.TX_LEN))] = int(rng.integers(0, 256))
        return bytes(raw)

    def answers(self) -> int:
        return len(self.device.due(1 << 62))


class Microduck:
    good = dx.packet(20, dx.PING)
    bad = (dx.packet(20, 0x92),  # BULK READ: not modelled
           dx.packet(20, dx.READ, b"\x00"),  # no length
           dx.packet(200, dx.WRITE, b"\x7c\x00\x01"),  # the IMU board's closed firmware
           dx.packet(20, dx.PING)[:-1] + b"\x00",  # a bad CRC
           b"\x00\x17\xff\xfd")  # no packet
    wire_ns = staticmethod(lambda n: wire_ns(n, 1_000_000))

    def __init__(self):
        bus = dx.DynamixelBus([ImuBoard(), Servo(20, BAUD_RATE=3), Servo(21, BAUD_RATE=3)], 1_000_000)
        bus.powered = True
        self.device = dx.TtyBus(bus)
        self.device.port = _at(1_000_000)

    def frame(self, rng) -> bytes:
        inst = int(rng.choice([*dx.NAMES, *dx.NAMES, 0x04, 0x92, 0x55]))
        body = bytearray(rng.bytes(int(rng.integers(0, 14))))
        if len(body) >= 4 and rng.random() < 0.7:
            body[1], body[2], body[3] = 0, int(rng.integers(0, 6)), 0
        raw = bytearray(dx.packet(int(rng.choice([20, 21, 200, 3, dx.BROADCAST])), inst, bytes(body)))
        if rng.random() < 0.1:
            raw[int(rng.integers(7, len(raw)))] ^= 0xFF
        return bytes(raw)

    def answers(self) -> int:
        return len(self.device.due(1 << 62))


class LeKiwi:
    @staticmethod
    def packet(servo: int, inst: int, params: bytes = b"") -> bytes:
        body = bytes([servo, len(params) + 2, inst]) + params
        return b"\xff\xff" + body + bytes([sts3215.checksum(body)])

    good = packet(1, sts3215.PING)
    bad = (packet(1, 0x05),  # ACTION: not modelled
           packet(1, sts3215.READ),  # no address
           packet(1, sts3215.READ, bytes([100, 200])),  # past the registers
           packet(sts3215.BROADCAST, sts3215.SYNC_WRITE, bytes([42, 2, 1, 0])),  # half a slice
           packet(1, sts3215.PING)[:-1] + b"\x00")  # a bad checksum
    wire_ns = staticmethod(lambda n: wire_ns(n, sts3215.BAUD))

    def __init__(self):
        self.device = sts3215.TtyBus(sts3215.Bus([sts3215.Servo(i, 0, 0, 4095) for i in (1, 2)]))
        self.device.port = _at(sts3215.BAUD)

    def frame(self, rng) -> bytes:
        inst = int(rng.choice([sts3215.PING, sts3215.READ, sts3215.WRITE, sts3215.SYNC_READ, sts3215.SYNC_WRITE, 0x05]))
        raw = bytearray(self.packet(int(rng.choice([1, 2, 9, sts3215.BROADCAST])), inst,
                                    rng.bytes(int(rng.integers(0, 12)))))
        if rng.random() < 0.1:
            raw[-1] ^= 0xFF
        return bytes(raw)

    def answers(self) -> int:
        return len(self.device.due(1 << 62))


class Lidar:
    good = lds03.START
    bad = (bytes.fromhex("AA55F00E"), b"\x00\x01", lds03.STOP[:2])
    wire_ns = staticmethod(lambda n: wire_ns(n, lds03.BAUD))

    def __init__(self):
        self.put = []
        self.device = lds03.Port(SimpleNamespace(take=lambda: None),
                                 SimpleNamespace(put=lambda record: self.put.append(record) or True))

    def frame(self, rng) -> bytes:
        return bytes([rng.choice([lds03.START, lds03.STOP, rng.bytes(4)])][0])[:int(rng.integers(1, 5))]

    def answers(self) -> int:  # it answers nothing: the commands the head was given
        put, self.put = self.put, []
        return len(put)


PORTS = pytest.mark.parametrize("port", [B601, Microduck, LeKiwi, Lidar])


@pytest.mark.contract
@PORTS
def test_a_refused_frame_is_its_own_result_and_loses_none_on_either_side_of_it(port):
    for bad in port.bad:
        p = port()
        results = p.device.command(0, port.good + bad + port.good)
        assert [type(r) for r in results] == [Accepted, Refusal, Accepted], (bad.hex(), results)
        assert p.answers() == 2, bad.hex()


@pytest.mark.contract
@PORTS
def test_no_bytes_fail_a_model_or_raise(port):
    p, rng = port(), np.random.default_rng(7)
    sent = b"".join(p.frame(rng) if rng.random() < 0.95 else rng.bytes(int(rng.integers(1, 8))) for _ in range(FRAMES))
    at, seen = 0, {Accepted: 0, Refusal: 0}
    while at < len(sent):
        piece = int(rng.integers(1, 200))
        for result in p.device.command(at * 1_000_000, sent[at:at + piece]):
            assert not isinstance(result, Failure), repr(result.error)
            seen[type(result)] += 1
        at += piece
    assert min(seen.values()) > FRAMES / 20, seen  # many of each
    p.answers()
    settled = [p.device.command((at + k) * 10**9, port.good) for k in range(20)]  # past a frame still unfinished
    assert settled[-1] == [Accepted()] and p.answers() > 0


# ---------------------------------------------------------------- a flood of a tty, through the real-time host's own loop


def linux(test):
    """It needs Linux (`ppoll` and a pty), not a running robot: a plain world container where this isn't."""
    return pytest.mark.linux(pytest.mark.parametrize("robot", ["lekiwi"])(test))


class Loop:
    """The real-time host's loop (`Host.serve`) over one tty and its link, on a clock the test keeps, with a program at
    the tty's other end, which writes `stream` over and over, all the pty takes, until `stop_ns`, and reads all it is
    sent. A pass takes `PASS_NS` of the clock, and its `ppoll`'s wait too where nothing is ready. `each(t_ns)` checks
    every pass, and the loop ends at `end_ns`. The kernel hands a pty's bytes over in its own time, which counts for
    nothing here: a `ppoll` that looks at the tty waits for what the program has written, and the program for what the
    host has."""

    PASS_NS = 100_000

    def __init__(self, tmp_path, monkeypatch, link):
        from rtb.hosts.realtime import world
        from rtb.robots.b601 import realtime as b601_realtime

        self.world, self.clock = world, 10**12
        monkeypatch.setattr(world.time, "monotonic_ns", lambda: self.clock)
        self.tty = Tty(str(tmp_path / "tty"))
        os.set_blocking(self.tty.master, False)
        os.set_blocking(self.tty.slave, False)
        self.link = link(self.tty)
        self.sent = self.taken = 0  # the program's bytes, and those of them the link has had
        self.given, self.back = 0, bytearray()  # the link's for the program, how many, and those it has read
        self.held = 0  # passes that looked at every fd but the tty's
        write, due = self.link.write, self.link.due

        def counted_write(end, t_ns, data):
            self.taken += len(data)
            return write(end, t_ns, data)

        def counted_due(end, t_ns):
            out = due(end, t_ns)
            self.given += sum(len(data) for _, data in out) if end == PROGRAM else 0
            return out

        self.link.write, self.link.due = counted_write, counted_due
        self.host = host = world.Host(b601_realtime.realtime(), SimpleNamespace(), root=str(tmp_path))
        self.real_ppoll, host._ppoll = host._ppoll, self._ppoll
        host._prctl = lambda *_: 0  # this process keeps its own timer slack
        host._serials = [world._Serial(self.link, self.tty.master, 0)]
        self.launcher, host._control = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        host._listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        host._listener.bind(str(tmp_path / "devices"))
        host._listener.listen(1)
        host.phase = world.HostPhase.MET
        host.power_on()
        self.client, self.channel = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)

    def run(self, stream: bytes, *, stop_ns: int, end_ns: int, each) -> None:
        self.stream, self.stop_ns, self.end_ns, self.each = stream, stop_ns, end_ns, each
        self.host.serve(self.channel, lambda message: None)

    def write(self, data: bytes) -> int:
        try:
            n = os.write(self.tty.slave, data)
        except BlockingIOError:  # the pty is full: the program waits
            return 0
        self.sent += n
        return n

    def _program(self, t_ns: int) -> None:
        while len(self.back) < self.given:
            assert select.select([self.tty.slave], [], [], 5)[0], "the host gave the program fewer bytes than it had due"
            self.back += os.read(self.tty.slave, 1 << 16)
        while t_ns < self.stop_ns and self.write(self.stream[self.sent % len(self.stream):]):
            pass

    def _ppoll(self, fds, n: int, ts, mask) -> int:
        t_ns = self.clock - self.host.t0
        self._program(t_ns)
        self.each(t_ns)
        if t_ns >= self.end_ns:
            self.client.send(json.dumps({"tell": "close"}).encode())
        looked_at = any(fds[i].fd == self.tty.master for i in range(n))
        self.held += not looked_at
        real = self.world.Timespec(5 if looked_at and self.sent > self.taken else 0, 0)
        ready = self.real_ppoll(fds, n, ctypes.byref(real), mask)
        wait = ts._obj
        self.clock += self.PASS_NS + (0 if ready else wait.tv_sec * 10**9 + wait.tv_nsec)
        return ready

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        for s in (self.launcher, self.host._control, self.host._listener, self.client, self.channel):
            s.close()
        self.tty.close()
        gc.unfreeze()  # `power_on`'s freeze


class OpenCR:
    """The Burger's board's USB port, whose firmware takes what has reached it at every pass."""

    good = bytes(64)
    wire_ns = staticmethod(usb_ns)

    def link(self, tty):
        self.usb = UsbCdcLink(tty)
        return self.usb

    def taken(self, t_ns: int) -> None:
        self.usb.due(DEVICE, t_ns)


@linux
@pytest.mark.parametrize("port, what", [
    *((port, what) for port in (B601, Microduck, LeKiwi, Lidar, OpenCR) for what in ("good", "junk")),
    (Microduck, "baud"), (LeKiwi, "baud")])
def test_a_flood_of_a_tty_is_read_no_faster_than_its_wire_carries_it_and_the_wire_never_idles(
        robot, port, what, tmp_path, monkeypatch) -> None:
    """Every tty a kit's devices serve, flooded for a second of its clock with one good frame over and over, with random
    bytes no device acts on, or at a baud its bus refuses whole: what the host has read takes the wire no longer than the
    time gone, `AHEAD_NS` and the one read past it; and from the first read on the wire always has something to carry."""
    p = port()
    if what == "baud":
        p.device.port = _at(9_600)
    stream = np.random.default_rng(11).bytes(1 << 16) if what == "junk" else port.good * 4096
    with Loop(tmp_path, monkeypatch, getattr(p, "link", None) or (lambda tty: PtyLink(p.device, tty))) as loop:
        ahead = loop.world.AHEAD_NS + port.wire_ns(loop.world.READ_TTY)

        def each(t_ns: int) -> None:
            getattr(p, "taken", lambda t_ns: None)(t_ns)
            assert port.wire_ns(loop.taken) <= t_ns + ahead, (t_ns, loop.taken)
            assert not loop.taken or loop.link.busy_ns(PROGRAM) > t_ns, (t_ns, loop.taken)

        loop.run(stream, stop_ns=10**10, end_ns=1000 * MS, each=each)
        assert loop.held and loop.taken > loop.world.READ_TTY
        assert not [why for why in loop.host.refused if "refused" not in why], loop.host.refused


@linux
def test_a_flood_of_requests_leaves_the_b601s_bridge_a_bounded_queue_and_every_request_its_answer(
        robot, tmp_path, monkeypatch) -> None:
    """Three seconds of feedback requests as fast as a program can write them: the bridge never has more of its answers
    still to give than `AHEAD_NS` of the bus and one read ask for. Once the flood has ended every request has had its
    answer, and the next has its own within 2 ms of the clock."""
    p, at_once = B601(), dm.can_ns(0x555, b"\x55" * 8)  # a frame with the fewest bits
    with Loop(tmp_path, monkeypatch, lambda tty: PtyLink(p.device, tty)) as loop:
        most = loop.world.AHEAD_NS // (2 * at_once + dm.REPLY_NS) + loop.world.READ_TTY // dm.TX_LEN + 2
        asked: list[int] = []  # when the one request after the flood was written, and each pass until its answer came

        def each(t_ns: int) -> None:
            answers = len(loop.back) // dm.RX_LEN
            assert p.device.frames - answers <= most, (t_ns, p.device.frames, answers)
            if not asked and t_ns >= 3400 * MS:
                assert answers == p.device.frames == loop.sent // dm.TX_LEN > 3000 * MS // (4 * at_once)
                loop.write(p.good[loop.sent % dm.TX_LEN:])  # the flood may have ended inside this frame
                asked.append(t_ns)
            elif asked and len(loop.back) * dm.TX_LEN < loop.sent * dm.RX_LEN:
                asked.append(t_ns)

        loop.run(p.good * 1024, stop_ns=3000 * MS, end_ns=3420 * MS, each=each)
        assert len(loop.back) * dm.TX_LEN == loop.sent * dm.RX_LEN and asked[-1] - asked[0] < 2 * MS, asked
        assert loop.held and not loop.host.refused, loop.host.refused


# ---------------------------------------------------------------- what a look costs


@pytest.mark.contract
@pytest.mark.parametrize("port", [B601, Microduck, LeKiwi])
def test_a_look_at_a_bus_copies_none_of_the_answers_that_wait(port):
    """With 2,000 answers waiting, a look with none due and one with one due allocate less than 2,000 pointers take:
    nothing that waits is copied."""
    p = port()
    p.device.command(0, port.good * 2000)
    first = p.device.next_ns()
    tracemalloc.start()
    try:
        costs = []
        for t_ns, due in ((first - 1, 0), (first, 1)):
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            assert len(p.device.due(t_ns)) == due
            costs.append(tracemalloc.get_traced_memory()[1] - before)
    finally:
        tracemalloc.stop()
    assert max(costs) < 2000 * ctypes.sizeof(ctypes.c_void_p) // 4, costs
    assert p.answers() == 1999
