"""The tables between the world's two processes (rtb/hosts/realtime/tables.py), opened
by two processes over one memfd, as the physics process and the devices process open them: the plant side here, the devices
side in a child interpreter that `Tables.open`s the descriptor it inherits.

- A `Sample` read while the other process writes it, over and over, is never torn: its writer only ever writes a struct
  whose fields are all one number, so a copy with two numbers in it is torn. The writer rests 10 µs between writes
  (`SAMPLE_REST_S`): with none, a copy of the 4 KiB is longer than the gap between two writes, so whole copies came only
  when the machine took the writer off its CPU, and under the suite's load there were too few of them (13 values seen in
  a second on a DGX Spark, 13 November 2026). Resting, nearly every write is read whole, and reads still land in writes.
- A `Stream` with no room drops a record and counts it, and the reader gets exactly the records whose `put` said True, in
  their order, across the ring's wrap.
- A register file read while the other side writes it is copied whole: its writer only ever fills the span with one byte.
- A reader at SCHED_FIFO that preempts the fair-class writer inside its group, both on one CPU, gives the writer the CPU
  back while it waits, and reads the whole group a few ms later, not about a second later, torn or whole (the Burger's
  devices process and its physics); in the world container, given the Burger's world's rtprio limit, where this has none.

Each hammer runs about a second; the reads must also have seen the writer move, so the race was real.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import time

import pytest

from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Sample, Stream, Tables

pytestmark = pytest.mark.contract

HAMMER_S = 1.0
SAMPLE_REST_S = 1e-5  # the sample's writer's rest between writes (the child's)
FIELDS = 512  # a Sample of 4 KiB: a copy long enough for a write to land in its middle
PREEMPT_WORK_S = 0.005  # the writer's CPU still to do in its group when the reader preempts it
LAYOUT = Layout(Registers("servo", 128), Sample("truth", f"<{FIELDS}Q", writer=DEVICES), Stream("packets", 4096, writer=PLANT))

CHILD = r"""
import json, sys, time
from rtb.hosts.realtime.tables import DEVICES, Layout, Tables
layout, fd, what, seconds = Layout.from_json(json.loads(sys.argv[1])), int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
tables = Tables.open(layout, fd, DEVICES)
end = time.monotonic() + seconds
if what == "sample":
    truth, n, fields = tables.sample("truth"), 0, layout["truth"].fmt[1:-1]
    while time.monotonic() < end:
        n += 1
        truth.write(*[n] * int(fields))
        rest = time.perf_counter() + 1e-5  # SAMPLE_REST_S
        while time.perf_counter() < rest:
            pass
    print(n)
elif what == "registers":
    servo, n = tables.registers("servo"), 0
    while time.monotonic() < end:
        n += 1
        servo[0:128] = bytes([n % 256]) * 128
    print(n)
elif what == "group":
    servo, n = tables.registers("servo"), 0
    while time.monotonic() < end:
        n += 1
        with servo.group():  # two writes, one group: the other side sees both or neither
            servo[0:64] = bytes([n % 256]) * 64
            servo[64:128] = bytes([n % 256]) * 64
    print(n)
else:
    packets, got = tables.stream("packets"), []
    while True:
        record = packets.take()
        if record == b"END":
            break
        if record is not None:
            got.append(record.hex())
    print(json.dumps(got))
"""


PREEMPTED = r"""
import json, os, sys, time
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Tables
priority, work_s = int(sys.argv[1]), float(sys.argv[2])
layout = Layout(Registers("servo", 128))
tables = Tables.create(layout, PLANT)
cpu = max(os.sched_getaffinity(0))
os.sched_setaffinity(0, {cpu})  # both processes on one CPU: the writer cannot be moved off the reader's
plant = tables.registers("servo")


def attempt(value: bytes) -> dict:
    wake_r, wake_w = os.pipe()
    out_r, out_w = os.pipe()
    pid = os.fork()
    if pid == 0:  # the devices side, at SCHED_FIFO as the Burger's devices process is
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))
        servo = Tables.open(layout, tables.fd, DEVICES).registers("servo")
        servo[0:128]
        os.write(out_w, b"r")
        os.read(wake_r, 1)  # woken by the writer from inside its group: it preempts it here
        began = time.perf_counter()
        got = servo[0:128]
        os.write(out_w, json.dumps({"began": began, "read_s": time.perf_counter() - began, "got": got.hex()}).encode())
        os._exit(0)
    os.read(out_r, 1)
    time.sleep(0.05)  # the reader is blocked on the pipe
    with plant.group():
        plant[0:64] = value[:64]
        os.write(wake_w, b"w")
        worked = time.thread_time() + work_s  # this much of the CPU, however long the reader keeps it
        while time.thread_time() < worked:
            pass
        plant[64:128] = value[64:]
    left = time.perf_counter()
    os.waitpid(pid, 0)
    got = json.loads(os.read(out_r, 1 << 16))
    for fd in (wake_r, wake_w, out_r, out_w):
        os.close(fd)
    return {**got, "inside": got["began"] < left, "want": value.hex(), "cpu": cpu}


for n in range(1, 4):  # a read that began after the group ended was never a preemption: again, 3 tries in all
    got = attempt(bytes([n]) * 128)
    if got["inside"]:
        break
print(json.dumps({**got, "tries": n}))
"""


def linux(test):
    """It needs Linux (a memfd), not a running robot: a plain world container where this isn't."""
    return pytest.mark.linux(pytest.mark.parametrize("robot", ["lekiwi"])(test))


def _child(tables: Tables, what: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", CHILD, json.dumps(LAYOUT.to_json()), str(tables.fd), what,
                             str(HAMMER_S)], pass_fds=(tables.fd,), stdout=subprocess.PIPE, text=True)


@linux
def test_a_sample_read_while_the_other_process_writes_it_is_never_torn(robot):
    tables = Tables.create(LAYOUT, PLANT)
    truth = tables.sample("truth")
    child = _child(tables, "sample")
    torn = reads = 0
    seen = set()
    while child.poll() is None:
        got = truth.read()
        reads += 1
        torn += len(set(got)) != 1
        seen.add(got[0])
    written = int(child.stdout.read())
    assert torn == 0, f"{torn} of {reads} reads torn"
    assert len(seen) > 100 and written > 1000, (len(seen), written)  # the writer moved under the reads
    with pytest.raises(PermissionError):
        truth.write(*[0] * FIELDS)  # one writer: the devices side


@linux
def test_a_register_file_read_across_the_other_sides_write_is_copied_whole(robot):
    tables = Tables.create(LAYOUT, PLANT)
    servo = tables.registers("servo")
    child = _child(tables, "registers")
    torn = reads = 0
    seen = set()
    while child.poll() is None:
        got = servo[0:128]
        reads += 1
        torn += len(set(got)) != 1
        seen.add(got[0])
    assert torn == 0, f"{torn} of {reads} reads torn"
    assert len(seen) > 100 and int(child.stdout.read()) > 1000, len(seen)  # the writer moved under the reads


@linux
def test_several_writes_in_one_group_are_copied_whole_by_the_other_side(robot):
    tables = Tables.create(LAYOUT, PLANT)
    servo = tables.registers("servo")
    child = _child(tables, "group")
    torn = reads = 0
    seen = set()
    while child.poll() is None:
        got = servo[0:128]
        reads += 1
        torn += len(set(got)) != 1  # half of the group's writes is two numbers
        seen.add(got[0])
    assert torn == 0, f"{torn} of {reads} reads torn"
    assert len(seen) > 100 and int(child.stdout.read()) > 1000, len(seen)


@pytest.mark.linux  # SCHED_FIFO needs Linux and an rtprio limit: the Burger's world container's where this has none
@pytest.mark.parametrize("robot", ["turtlebot3"])
def test_a_real_time_reader_that_preempts_the_fair_writer_inside_its_group_gives_it_the_cpu_back_and_reads_it_whole(
        robot, tmp_path):
    """The Burger's devices process runs at SCHED_FIFO (`Realtime.devices_priority`) and the physics in the fair class. Woken
    on the CPU where the physics is inside a servo's group, it preempts it mid-write and finds its generation odd; its wait
    must give the CPU back, or the physics cannot end the group until the kernel moves it (70 to 340 ms seen on the DGX
    Sparks, the run void `world_late`) or `STUCK_S` passes. Here both are held to one CPU, so the writer is never moved:
    the read waits only for the writer's last 5 ms of work, and has all of the group. On main's code it took about a
    second, either torn (half the group, after `STUCK_S`) or whole (the kernel's fair-class reserve let the writer end
    its group just before or after 1 s): either fails the time.
    A read that began after the group ended preempted nothing (seen once on main's code, the read right after one that
    had held the CPU for about a second): it is tried again, 3 tries in all, and fails if none began inside the group.
    The rtprio limit is the Burger's world's (container.py's `realtime_args`): where this process has none (a host's
    shell), the two run in a plain world container given it, with no capability."""
    import resource

    from rtb.trial.stack import realtime_args
    from rtb.robots.turtlebot3 import realtime as tr

    burger = tr.realtime()
    args = ["-c", PREEMPTED, str(burger.devices_priority), str(PREEMPT_WORK_S)]
    if resource.getrlimit(resource.RLIMIT_RTPRIO)[0] >= burger.devices_priority:
        run = subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=60)
    else:
        from rtb.hosts import docker_cli
        from rtb.hosts.realtime import lane

        assert docker_cli.docker_ready(), ("this test runs a process at SCHED_FIFO, which this shell's rtprio limit "
                                           "refuses, and Docker, whose world container is given one, is not running")
        run = lane.run(lane.image(()), args, tmp_path, tests=False, docker_args=realtime_args(burger), timeout_s=300.0)
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(run.stdout.splitlines()[-1])
    value, want = bytes.fromhex(got["got"]), bytes.fromhex(got["want"])
    torn = "whole" if value == want else f"torn: {sum(a == b for a, b in zip(value, want))} of its 128 bytes written"
    said = f"read in {got['read_s'] * 1e3:.1f} ms on CPU {got['cpu']}, {torn}, try {got['tries']}"
    assert got["inside"], f"the reader never began inside the writer's group in {got['tries']} tries: {said}"
    assert got["read_s"] < 0.2 and value == want, said


def test_a_write_that_raises_leaves_its_generation_even_so_the_other_side_still_reads():
    """A store past the file's end raises, in a group of its own or in one the caller made; either way the generation, the
    file's first two words (the plant's, then the devices'), is even after, or the other side would wait on it for good."""
    memory = bytearray(LAYOUT.size)
    mine = Tables(LAYOUT, memory, PLANT).registers("servo")
    theirs = Tables(LAYOUT, memory, DEVICES).registers("servo")
    with pytest.raises(ValueError):
        mine[0:129] = bytes(129)
    with pytest.raises(ValueError), mine.group():
        mine[0:129] = bytes(129)
    plant, devices = struct.unpack_from("<II", memory, 0)
    assert plant % 2 == 0 and devices % 2 == 0, (plant, devices)
    mine[0:4] = b"abcd"
    assert theirs[0:4] == b"abcd"


def test_a_full_stream_drops_the_record_and_counts_it():
    memory = bytearray(LAYOUT.size)
    packets = Tables(LAYOUT, memory, PLANT).stream("packets")
    record = bytes(range(100))  # 104 bytes in the ring with its length: 39 fit in 4096
    puts = [packets.put(record) for _ in range(41)]
    assert puts == [True] * 39 + [False] * 2 and packets.dropped == 2
    reader = Tables(LAYOUT, memory, DEVICES).stream("packets")
    assert reader.take() == record and packets.put(record) and packets.dropped == 2  # room again for one


@linux
def test_a_stream_reader_in_the_other_process_gets_every_record_put_in_order_and_the_rest_are_counted(robot):
    tables = Tables.create(LAYOUT, PLANT)
    packets = tables.stream("packets")
    child = _child(tables, "stream")
    kept, refused, n = [], 0, 0
    end = time.monotonic() + HAMMER_S  # the reader starts a while into it: a full ring first, then a drained one
    while time.monotonic() < end:
        n += 1
        record = n.to_bytes(4, "little") * (1 + n % 50)  # 4 to 200 bytes: the ring wraps at every length
        if packets.put(record):
            kept.append(record.hex())
        else:
            refused += 1
    while not packets.put(b"END"):
        refused += 1
    got = json.loads(child.communicate(timeout=30)[0])
    assert got == kept and packets.dropped == refused
    assert refused > 0 and len(kept) > 1000, (refused, len(kept))  # both happened: a full ring, and a drained one


def test_two_sides_inside_a_group_and_reading_do_not_wait_on_each_other(monkeypatch):
    """The physics senses a step inside a group while the devices process checks a servo's write inside one, and each reads
    the file: the devices side copies at once, since the plant's group cannot end while the plant waits for the devices'.
    A reader that waits naps once it has looked a while: here its nap fails the test, and no time passes for it to give
    its writer up for dead."""
    from types import SimpleNamespace

    from rtb.hosts.realtime import tables
    from rtb.hosts.realtime.tables import RegisterFile

    def nap(s: float) -> None:
        pytest.fail("the devices side waited for the plant's group")

    monkeypatch.setattr(tables, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=nap))
    body, gens = memoryview(bytearray(16)), memoryview(bytearray(8)).cast("I")
    plant, devices = RegisterFile(body, gens, 0), RegisterFile(body, gens, 1)
    with plant.group(), devices.group():
        assert devices[0:16] == bytes(16)
    assert plant[0:16] == devices[0:16] == bytes(16) and list(gens) == [2, 2]


def test_the_fence_is_a_memory_barrier_where_the_machine_reorders_and_nothing_where_it_does_not():
    """Between a record and its counter (rtb/hosts/fence.py): x86-64 keeps its stores' and its loads' order, so the fence
    is nothing there; ARM64 reorders them, so it is libatomic's full fence there, and it runs."""
    import platform

    from rtb.hosts import fence

    loaded = fence._load()
    assert (loaded is fence._nothing) == (platform.machine().lower() in fence.TSO)
    loaded()
    fence.fence()
