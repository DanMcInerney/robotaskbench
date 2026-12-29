"""The tables between the world's two processes (rtb/hosts/realtime/tables.py), each opened by two processes over one memfd as
the physics and the devices process open them: here the plant's side, and the devices' in a child."""

from __future__ import annotations

import json
import platform
import struct
import subprocess
import sys
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from rtb.hosts import fence
from rtb.hosts.realtime import tables as module
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, RegisterFile, Registers, Sample, Stream, Tables

HAMMER_S = 1.0
FIELDS = 512  # a sample of 4 KiB: long enough for a write to land in the middle of a copy
LAYOUT = Layout(Registers("servo", 128), Sample("truth", f"<{FIELDS}Q", writer=DEVICES), Stream("packets", 4096, writer=PLANT))

CHILD = rf"""
import json, sys, time
from rtb.hosts.realtime.tables import DEVICES, Layout, Tables
layout, fd, what, n = Layout.from_json(json.loads(sys.argv[1])), int(sys.argv[2]), sys.argv[3], 0
tables = Tables.open(layout, fd, DEVICES)
servo, truth, packets = tables.registers("servo"), tables.sample("truth"), tables.stream("packets")
end = time.monotonic() + {HAMMER_S}
while what != "stream" and time.monotonic() < end:
    n += 1
    if what == "sample":
        truth.write(*[n] * {FIELDS})
        rest = time.perf_counter() + 1e-5  # or a copy is longer than the gap between two writes, and none is whole
        while time.perf_counter() < rest:
            pass
    elif what == "registers":
        servo[0:128] = bytes([n % 256]) * 128
    else:
        with servo.group():
            servo[0:64] = bytes([n % 256]) * 64
            servo[64:128] = bytes([n % 256]) * 64
got = []
while what == "stream" and (record := packets.take()) != b"END":
    if record is not None:
        got.append(record.hex())
print(json.dumps(got or n))
"""


def linux(robot):
    """It needs Linux, not a running robot: a plain world container where this machine isn't."""
    return lambda test: pytest.mark.linux(pytest.mark.parametrize("robot", [robot])(test))


def child(tables: Tables, what: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", CHILD, json.dumps(LAYOUT.to_json()), str(tables.fd), what],
                            pass_fds=(tables.fd,), stdout=subprocess.PIPE, text=True)


@pytest.mark.parametrize("what", ["sample", "registers", "group"])
@linux("lekiwi")
def test_what_is_read_while_the_other_process_writes_it_is_never_torn(robot, what) -> None:
    """The writer only ever writes one number all over, so a copy with two in it is torn."""
    with closing(Tables.create(LAYOUT, PLANT)) as tables, child(tables, what) as writer:
        truth, servo = tables.sample("truth"), tables.registers("servo")
        torn, seen = 0, set()
        while writer.poll() is None:
            got = truth.read() if what == "sample" else servo[0:128]
            torn += len(set(got)) != 1
            seen.add(got[0])
        assert torn == 0
        assert len(seen) > 100 and json.loads(writer.stdout.read()) > 1000, "the writer hardly moved under the reads"
        with pytest.raises(PermissionError):
            truth.write(*[0] * FIELDS)  # the devices' to write


@linux("lekiwi")
def test_a_samples_first_reader_waits_for_a_value_half_written_and_a_later_one_takes_the_last(robot) -> None:
    layout = Layout(Sample("truth", "<2d", writer=PLANT))
    with closing(Tables.create(layout, PLANT)) as plant:
        truth, theirs = plant.sample("truth"), Tables.open(layout, plant.fd, DEVICES).sample("truth")
        truth.write(1.0, 2.0)
        truth._seq[0] += 1  # inside a write
        end = threading.Timer(0.05, lambda: truth._seq.__setitem__(0, truth._seq[0] + 1))
        end.start()
        assert theirs.read() == (1.0, 2.0)
        truth._seq[0] += 1  # inside the next
        assert theirs.read() == (1.0, 2.0)
        end.join()


PREEMPTED = r"""
import json, os, sys, time
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Tables
layout = Layout(Registers("servo", 128))
tables = Tables.create(layout, PLANT)
os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})  # both on one CPU: the writer cannot be moved off the reader's
plant = tables.registers("servo")
for n in range(1, 4):  # a read that began after the group's end preempted nothing: again
    wake_r, wake_w = os.pipe()
    out_r, out_w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(int(sys.argv[1])))
        servo = Tables.open(layout, tables.fd, DEVICES).registers("servo")
        servo[0:128]
        os.write(out_w, b"r")
        os.read(wake_r, 1)
        began = time.perf_counter()
        got = servo[0:128]
        os.write(out_w, json.dumps([began, time.perf_counter() - began, got == bytes([n]) * 128]).encode())
        os._exit(0)
    os.read(out_r, 1)
    time.sleep(0.05)  # the reader waits on its pipe
    with plant.group():
        plant[0:64] = bytes([n]) * 64
        os.write(wake_w, b"w")  # the reader preempts it here
        worked = time.thread_time() + 0.005
        while time.thread_time() < worked:
            pass
        plant[64:128] = bytes([n]) * 64
    left = time.perf_counter()
    os.waitpid(pid, 0)
    began, read_s, whole = json.loads(os.read(out_r, 1 << 16))
    if began < left:
        break
print(json.dumps({"inside": began < left, "read_s": read_s, "whole": whole}))
"""


@linux("turtlebot3")
def test_a_real_time_reader_gives_the_writer_it_preempted_the_cpu_back_and_reads_it_whole(robot, tmp_path) -> None:
    """The Burger's devices process, at SCHED_FIFO, may preempt the physics inside a group. One that spun would hold the CPU
    from the writer it waits for, until the kernel moves the writer or lets it in: up to a second. Where this shell may not
    take that priority, both run in a plain container that may."""
    import resource

    from rtb.hosts import docker_cli
    from rtb.robots.turtlebot3.realtime import DEVICES_PRIORITY
    from rtb.trial import lane

    args = ["-c", PREEMPTED, str(DEVICES_PRIORITY)]
    if resource.getrlimit(resource.RLIMIT_RTPRIO)[0] >= DEVICES_PRIORITY:
        run = subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=60)
    else:
        assert docker_cli.docker_ready(), "this shell may not take a real-time priority, and Docker is not running"
        run = lane.run(lane.image(()), args, tmp_path, tests=False, docker_args=["--ulimit", f"rtprio={DEVICES_PRIORITY}"],
                       timeout_s=300.0)
    assert run.returncode == 0, run.stderr[-3000:]
    got = json.loads(run.stdout.splitlines()[-1])
    assert got["inside"] and got["whole"] and got["read_s"] < 0.2, got


def test_a_write_that_raises_leaves_the_file_readable_by_the_other_side() -> None:
    memory = bytearray(LAYOUT.size)
    mine, theirs = (Tables(LAYOUT, memory, side).registers("servo") for side in (PLANT, DEVICES))
    with pytest.raises(ValueError):
        mine[0:129] = bytes(129)
    with pytest.raises(ValueError), mine.group():
        mine[0:129] = bytes(129)
    assert all(generation % 2 == 0 for generation in struct.unpack_from("<II", memory, 0)), "its reader would wait for good"
    mine[0:4] = b"abcd"
    assert theirs[0:4] == b"abcd"


def test_two_sides_inside_a_group_and_reading_do_not_wait_on_each_other(monkeypatch) -> None:
    """The physics senses a step inside one while the devices process checks a servo's write inside another."""
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda s: pytest.fail("one waited")))
    body, generations = memoryview(bytearray(16)), memoryview(bytearray(8)).cast("I")
    plant, devices = RegisterFile(body, generations, 0), RegisterFile(body, generations, 1)
    with plant.group(), devices.group():
        assert devices[0:16] == bytes(16)
    assert plant[0:16] == devices[0:16] == bytes(16)


def test_a_full_stream_drops_the_record_and_counts_it() -> None:
    memory = bytearray(LAYOUT.size)
    packets, reader = (Tables(LAYOUT, memory, side).stream("packets") for side in (PLANT, DEVICES))
    record = bytes(range(100))  # 104 bytes in the ring with its length: 39 fit in 4096
    assert [packets.put(record) for _ in range(41)] == [True] * 39 + [False] * 2 and packets.dropped == 2
    assert reader.take() == record and packets.put(record) and packets.dropped == 2


@linux("lekiwi")
def test_a_streams_reader_gets_every_record_put_in_order_and_the_rest_are_counted(robot) -> None:
    with closing(Tables.create(LAYOUT, PLANT)) as tables, child(tables, "stream") as reader:
        packets = tables.stream("packets")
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
        assert json.loads(reader.communicate(timeout=30)[0]) == kept and packets.dropped == refused
        assert refused > 0 and len(kept) > 1000, (refused, len(kept))


def test_the_fence_is_a_barrier_where_the_machine_reorders_its_stores() -> None:
    """ARM64 does, and x86-64 does not."""
    assert (fence._load() is fence._nothing) == (platform.machine().lower() in fence.TSO)
    fence.fence()
