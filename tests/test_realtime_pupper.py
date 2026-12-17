"""The Pupper's real-time stack: the images, the scripts a login runs, which
tests/test_pupper_login.py, tests/test_pupper_board.py and tests/test_bno08x.py import, and one stack of its own, the physics
thread held.

The stacks of the walk on the real clock, a login finding the robot's buses, a tty's exchanges and a reference run's units
left the suite on 7 November to keep it within 10 minutes. What a login as `pi` or as root cannot do to the world is
tests/test_pupper_login.py's, inside its one stack's episode.

- The devices process answers the hub whatever the physics thread does: an unsealed episode whose physics thread is held 200 ms
  while the Pupper walks has its hub read at its rate throughout and the maker's own log's IMU measurement age as it was,
  the boards' frames back at their rate after it, and the Pupper walking on; the run's only mark but the boards' short count
  in the hold's second (their frames are counted at the steps) is its lag.
"""

from __future__ import annotations

import json
import os
import re
import subprocess

import pytest

from rtb.hosts import docker_cli
from rtb.hosts.realtime import Unit
from rtb.robots.pupper import board as pupper_board
from rtb.trial import trial as seal


SPEED_BAND = (0.340, 0.365)  # m/s, around the lockstep run's 0.352 in this window, with room for the wall clock's spread
Z_MIN, TILT_MAX = 0.13, 20.0  # standing, about 0.17; 0.145 at the least quiet; a fall is under 0.12
BOARD_HZ = (440, 540)  # the maker's loop's 520 Hz, by the world's count: 499 at a VM load of 25 to 45, still walking
IMU_AGE_P50_MS = 20.0  # the maker's own log's: 5 to 8 quiet or loaded. Its tail is the gate's to judge (H2), not this test's


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    pupper_board.model_dir()  # the world's image holds the model only if it ran first
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", once=run_id)
    seal.build("pupper", once=run_id)


LOGIN = r"""
cat > /tmp/static.c <<'EOF'
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
int main(void) { int fd = open("/dev/spidev0.0", O_RDWR); printf("%d %d\n", fd, errno); return 0; }
EOF
gcc -static -o /tmp/static /tmp/static.c && echo STATIC $(/tmp/static)
ls -l /dev/spidev0.0 /dev/spidev0.1 /dev/i2c-1
nproc
python3 -I - <<'EOF'
import errno, fcntl, json, os, stat, struct
said = {}


def error_of(call, *args):
    try:
        call(*args)
    except OSError as e:
        return e.errno
    return 0


I2C_SLAVE, SPI_RD_MODE, SPI_RD_HZ, SPI_RD_BITS = 0x0703, 0x80016b01, 0x80046b04, 0x80016b03
i2c = os.open("/dev/i2c-1", os.O_RDWR)
fcntl.ioctl(i2c, I2C_SLAVE, 0x4b)
said["i2c_read"] = len(os.read(i2c, 4))
said["i2c_pread"] = len(os.pread(i2c, 4, 0))
said["i2c_readv"] = os.readv(i2c, [bytearray(2), bytearray(2)])
fcntl.ioctl(i2c, I2C_SLAVE, 0x48)  # no chip there, as on the robot here: the ADC is left out
said["i2c_nack"] = error_of(os.read, i2c, 4)
said["i2c_unknown_ioctl"] = error_of(fcntl.ioctl, i2c, 0x0720, 0)
said["i2c_dup"] = error_of(os.read, os.dup(i2c), 4)
os.close(i2c)
spi = os.open("/dev/spidev0.0", os.O_RDWR)
said["spi_mode"] = fcntl.ioctl(spi, SPI_RD_MODE, b"\0")[0]
said["spi_bits"] = fcntl.ioctl(spi, SPI_RD_BITS, b"\0")[0]
said["spi_hz"] = struct.unpack("I", fcntl.ioctl(spi, SPI_RD_HZ, bytes(4)))[0]
said["spi_read"] = error_of(os.read, spi, 4)
SHORT = (0x40206b00, struct.pack("<QQIIHBBBBBB I", 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0))
said["spi_short"] = error_of(fcntl.ioctl, spi, SHORT[0], SHORT[1])
said["cpus"] = [os.cpu_count(), len(os.sched_getaffinity(0))]
print("LOGIN " + json.dumps(said), flush=True)
EOF
"""

HOSTILE = r"""
python3 -I - <<'EOF'
import errno, fcntl, json, math, mmap, os, socket, struct, time
said = {}
SOCK = "/run/rtb/devices.sock"
I2C, SPI = 2, 0  # their places in the table
# all that's on the volume, and what of it this account can write: nothing a word in it could stop the world with
said["volume"] = {p: os.access(p, os.W_OK) for d, dirs, files in os.walk("/run/rtb") for p in (os.path.join(d, n) for n in dirs + files)}


def conn(node=None):
    while True:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        s.settimeout(2.0)
        try:
            s.connect(SOCK)
            break
        except BlockingIOError:  # the listener's queue is full, of this script's own connections
            s.close()
            time.sleep(0.01)
    if node is not None:
        s.send(struct.pack("<I", node))
    return s


def error_of(call, *args):
    try:
        call(*args)
    except OSError as e:
        return e.errno
    return 0


# what isn't a message
for first in (b"", b"x", struct.pack("<I", 999), struct.pack("<Q", 1), bytes(4096)):
    s = conn()
    s.send(first)
    s.close()
# records no maker's code sends, on a real connection: each answered, or the connection dropped
i2c = conn(I2C)
i2c.recv(64)
bad = 0
for record in (b"\x02", b"\x07\x00\x01\x00", struct.pack("<BxH", 2, 65535), struct.pack("<BxH", 2, 1) + struct.pack("<HHH", 0x4b, 1, 65535),
               struct.pack("<BxH", 2, 1) + struct.pack("<HHH", 0x4b, 0, 4) + b"\xff\xff\xff\xff", struct.pack("<BxH", 2, 2) + struct.pack("<HHH", 0x4b, 1, 4) * 2,
               struct.pack("<BxH", 2, 1) + struct.pack("<HHH", 0x4b, 0xffff, 4), os.urandom(24000)):
    i2c.send(record)
    answer = i2c.recv(30000)
    bad += struct.unpack_from("<i", answer, 8)[0] < 0
said["bad_answered"] = bad
assert bad == 8, bad
# a mailbox's memory, by hand: nothing about it can be cut short or written that the world publishes
spi = conn(SPI)
_, (publish, commands), _, _ = socket.recv_fds(spi, 64, 4)
said["truncate_published"] = error_of(os.ftruncate, publish, 0)
said["truncate_commands"] = error_of(os.ftruncate, commands, 0)
said["write_published"] = error_of(os.pwrite, publish, b"x", 0)
said["map_published"] = error_of(mmap.mmap, publish, 8192, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
said["unseal"] = error_of(fcntl.fcntl, commands, 1033, 0)  # F_ADD_SEALS
reopen = os.open(f"/proc/self/fd/{publish}", os.O_RDWR) if os.getuid() == 0 else None
if reopen is not None:
    said["write_published_reopened"] = error_of(os.pwrite, reopen, b"x", 0)
# forged commands: the counter by hand, and frames the world can't act on, a good checksum on some
slots = mmap.mmap(commands, 8192, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)


def swap16(data):
    out = bytearray(len(data))
    out[0::2], out[1::2] = data[1::2], data[0::2]
    return bytes(out)


def frame(*words):
    body = struct.pack("<30f2i", *words)
    x = 0
    for (w,) in struct.iter_unpack("<I", body):
        x ^= w
    return swap16(body + struct.pack("<I", x))


floats = [0.0] * 30
for i in range(200):
    seq = struct.unpack_from("<I", slots, 0)[0] + 1
    kind = i % 4
    data = {0: frame(*[math.nan] * 30, 0, 0), 1: frame(*floats, 7, 7), 2: os.urandom(132), 3: frame(*[math.inf] * 30, 1, 1)}[kind]
    slots[64 + (seq % 4) * 132:64 + (seq % 4) * 132 + 132] = data
    struct.pack_into("<I", slots, 0, seq if i % 10 else seq + 1000000)
    time.sleep(0.002)
# a client that asks and never reads, until it's dropped
greedy = conn(I2C)
greedy.recv(64)
greedy.settimeout(0.2)
asked = 0
try:
    for asked in range(20000):
        greedy.send(struct.pack("<BxH", 2, 1) + struct.pack("<HHH", 0x4b, 1, 4))
except OSError as e:
    said["greedy"] = [asked, e.errno]
# past the cap on opens
many = []
try:
    for _ in range(200):
        many.append(conn(I2C))
except OSError as e:
    said["opens_error"] = e.errno
for s in many:
    s.close()
time.sleep(1.0)  # the world counts them closed in its own time
# a flood of proper reads, for 5 s
flood = conn(I2C)
flood.recv(64)
end, n = time.monotonic() + 5.0, 0
while time.monotonic() < end:
    flood.send(struct.pack("<BxH", 2, 1) + struct.pack("<HHH", 0x4b, 1, 4))
    flood.recv(64)
    n += 1
said["flood_served"] = n
print("HOSTILE " + json.dumps(said), flush=True)
EOF
"""


# What an unsealed run adds, its relay: a unit in the robot's container, at a socket the kit in the world could reach
ECHO = """
import os, socket
s = socket.socket(socket.AF_UNIX)
s.bind("/run/rtb/reference/pilot.sock")
s.listen(1)
while True:
    c, _ = s.accept()
    c.send(c.recv(64))
    c.close()
"""
REFERENCE_UNITS = (Unit("reference-pilot-link", ("python3", "-I", "-c", ECHO), "pi"),)
NO_REFERENCE = """
echo NO-REFERENCE $(pgrep -c -f reference/pilot.sock) $(ls /run/rtb | grep -c reference)
"""
ASK_REFERENCE = """
python3 -I - <<'EOF'
import socket
s = socket.socket(socket.AF_UNIX)
s.settimeout(10.0)
for _ in range(100):
    try:
        s.connect("/run/rtb/reference/pilot.sock")
        break
    except OSError:
        import time
        time.sleep(0.1)
s.send(b"walk")
print("REFERENCE", s.recv(64).decode(), flush=True)
EOF
"""


def _line(run: subprocess.CompletedProcess, head: str) -> dict:
    found = [line for line in run.stdout.splitlines() if line.startswith(head + " ")]
    assert found, run.stdout + run.stderr
    return json.loads(found[0][len(head) + 1:])


HELD_S = 0.2  # the physics thread's hold: the Windows host's worst step on 5 November was about this, and the gate's limit is 75 ms
HUB = 2  # the hub's node, by its place in the robot's nodes (rtb/robots/pupper/realtime.py's NODES)
WALKED_M = 0.5  # in the 4 s after the hold, at the 0.45 m/s asked: the Pupper walks 0.35 m/s
# the maker's controller manager logs, at each policy step, how old the IMU's newest measurement was
POLICY_AGE = re.compile(rb"IMU measurement age: ([\d.]+) ms")
# Where in a second of the host's clock the hold comes. The report's rows are that clock's seconds, and the steps that make
# up the hold count the frames the boards left meanwhile in the rows of their own moments: a hold late in a second leaves
# the next row short by the lag still to make up at its start, though no frame is lost (12 November 2026: rows of 610,
# 430 and 520 frames, 1560 in all, the lag 172 ms into the second after the hold, under the loop's 450). Early in a
# second the steps have the rest of it to make the hold up, and each row is whole. The test waits for that before the
# first command, not after the walk, so the hold still comes WALK_S after the policy came on: held at other moments of
# its gait the Pupper fell, in 4 runs of 16 where the hold came up to a second later (z 0.07 m, the world on time
# but for the hold).
HOLD_INTO_NS = 50_000_000
WALK_S = 10.0  # from the first command to the hold


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.parametrize("robot", ["pupper"])  # no `host` or `linux` mark: the world lane runs it, a stack of its own
def test_a_physics_thread_held_200_ms_leaves_the_hub_answered_and_the_pupper_walking(robot):
    """The hub is the devices process's, so a physics step that stops for 200 ms mid-walk makes its reports old and no read
    late: in the seconds around the hold the maker's driver reads it as often as before, the IMU measurement age in the
    maker's own log stays under 25 ms, the boards' frames are counted at their rate in the second of the hold and the one
    after it (the steps after the hold find all the frames the program left), and the Pupper walks on. The run's mark is the
    lag, which the gate voids it for at the robot's limit and not at a looser one."""
    from dataclasses import replace

    import numpy as np
    from test_kits import house_case, ticks

    from rtb.core.episode import Episode
    from rtb.hosts.realtime import gate
    from rtb.hosts.realtime.kit import Stall
    from rtb.robots.pupper.realtime import LIMITS
    from rtb.kits.wire import relayed
    from rtb.mujoco.plant import MujocoPlant

    plant = MujocoPlant()
    try:
        ep = Episode(plant, relayed(house_case("pupper")), 0)
        kit = ep.plant.adapter
        walk = lambda: [{"verb": "cmd_vel", "linear.x": 0.45, "linear.y": 0.0, "angular.z": 0.0}]  # noqa: E731 (resent every tick)
        ticks(ep, 0.1)  # the episode's clock is set at its first step
        walk_ends_ns = kit.phase.anchor_ns + round((kit.data.time + WALK_S) * 1e9)
        ticks(ep, (HOLD_INTO_NS - walk_ends_ns) % 10**9 / 1e9)  # no command yet: under a second, for the hold's place in one
        ticks(ep, WALK_S, walk)  # the policy comes on at the first command; the Pupper stands, then walks
        ages_before = len(POLICY_AGE.findall(kit.host.log("ros2_control_node-2")))
        kit.stall = Stall(HELD_S * 1000, (kit.data.time,))  # held at the next step: this thread is the physics', nothing steps meanwhile
        at = kit.pupper.data.qpos[kit.pupper.free:kit.pupper.free + 2].copy()
        ticks(ep, 4.0, walk)
        (held_at, held_ms), = kit.stall.made
        assert held_at >= kit.stall.at_s[0] and held_ms >= HELD_S * 1000, kit.stall.made
        began = kit.phase.anchor_ns + round(held_at * 1e9)
        ended = began + round(held_ms * 1e6)
        report = kit.host.report()
        quiet = [r for r in report["seconds"] if began // 10**9 - 5 <= r[0] < began // 10**9 - 1]
        around = [r for r in report["seconds"] if began // 10**9 <= r[0] <= ended // 10**9 + 1]
        assert max(r[1] for r in around) >= 190.0, around  # the hold was seen, as lag
        rate = float(np.median([r[7][HUB] for r in quiet]))
        for r in around:
            assert r[7][HUB] >= 0.95 * rate, (r, quiet)  # the hub was read as often as before: the driver never waited
            assert r[8] == 0 and r[10] == r[12] == 0, r  # no tty here: none refused, none failed
        # the boards' frames come at their rate whatever the physics does, so the steps after the hold find all they left: no
        # frame lost to the hold, and no second of them under the loop's limit
        frames = float(np.median([r[7][0] for r in quiet]))
        assert sum(r[7][0] for r in around) >= 0.98 * frames * len(around) and min(r[7][0] for r in around) >= LIMITS.loop_hz, around
        ages = [float(a) for a in POLICY_AGE.findall(kit.host.log("ros2_control_node-2"))[ages_before:]]
        assert len(ages) > 100 and max(ages) < 25.0, (len(ages), max(ages))
        ended_early = {name: code for name, code in kit.host.exits.items() if code or not name.startswith("spawner-")}
        assert ended_early == {} and kit.host.failed is None and report["refused"] == {}, (ended_early, report["first_refusals"])
        assert kit.pupper.data.qpos[kit.pupper.free + 2] > Z_MIN
        assert np.linalg.norm(kit.pupper.data.qpos[kit.pupper.free:kit.pupper.free + 2] - at) >= WALKED_M
        verdict = gate.judge(report, kit.REALTIME, kit.phase.anchor_ns)
        assert verdict["void"]["failure"] == "world_late" and verdict["scored"] == [], verdict  # the slow loop is not the solver's
        # judged from the report taken as the steps stopped: the boards' frames are counted at the steps, so a later report's
        # seconds have none
        loose = gate.judge(report, replace(kit.REALTIME, limits=replace(kit.REALTIME.limits, lag_ms=1000.0)), kit.phase.anchor_ns)
        assert loose["void"] is None and loose["scored"] == [], loose
        assert kit.report()["stall"]["made"] == [(held_at, held_ms)]
    finally:
        plant.close()
