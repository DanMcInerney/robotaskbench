"""The BNO08x model (rtb/kits/bno08x.py): the hub's own rules by raw transactions, with literal expected bytes.

The Pupper's real driver reads the model on the real-time host (tests/test_realtime_pupper.py).

The Pi 5's bus's zero-length rule and NACKs, through `I2cLink` (rtb/hosts/links.py) with the row `PI5_I2C_1`, with the
wire's times: the hub's own bus link.

The hub's own rules, by raw transactions, with literal expected bytes:
  - the boot's 94 ms;
  - the phase;
  - one report a packet, in order;
  - the 16-packet queue losing the oldest, with the sequence gaps, read whole or in part;
  - a header-only read consuming nothing;
  - the game rotation vector's heading reference;
  - a reset or an interval of 0 ending a feature's reports;
  - a reset starting every sequence number again, and a second Set Feature keeping the game heading's reference;
  - zeros past a packet's end, and the gyroscope's and the accelerometer's clips;
  - the loud refusals;
  - the log of what it ignores;
  - the seeded errors' sizes and dynamics.
"""

from __future__ import annotations

import math
import struct

import pytest

from rtb.hosts.links import I2cLink, I2cMessage, Tty
from rtb.kits import bno08x
from rtb.kits.bno08x import ADVERTISEMENT, GYROSCOPE, ROTATION_VECTOR, Bno08x, Truth

MS = 1_000_000
G = 9.80665


# --------------------------------------------------------------------------------------------- quaternions, truth
def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def axis_angle(axis, angle):
    s = math.sin(angle / 2)
    return (math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s)


def to_frame(q, v):
    """World vector `v` in the frame whose world orientation is `q`."""
    w, x, y, z = qmul(qmul((q[0], -q[1], -q[2], -q[3]), (0.0, *v)), q)
    return (x, y, z)


def canonical_ijkr(q):
    """(w, x, y, z) as the hub sends it: (i, j, k, real), real part not negative."""
    s = -1.0 if q[0] < 0 else 1.0
    return tuple(s * c for c in (q[1], q[2], q[3], q[0]))


_n = math.sqrt(14.0)
AXIS = (1 / _n, -2 / _n, 3 / _n)  # in the chip's frame
ALPHA = 2.0  # rad/s²: the chip spins up about AXIS, so its orientation and rate change at every report


def spinning(q0):
    """The physics at a chip that starts at `q0` (w, x, y, z) and spins up about its own AXIS at ALPHA: its
    orientation, its rate in its frame (consistent with the orientation), and gravity's reaction in its frame."""
    def sense(t_ns: int) -> Truth:
        t = t_ns / 1e9
        q = qmul(q0, axis_angle(AXIS, ALPHA * t * t / 2))
        return Truth(q, tuple(ALPHA * t * a for a in AXIS), to_frame(q, (0.0, 0.0, G)))
    return sense


Q_LSB, GYRO_LSB = 2.0 ** -14, 2.0 ** -9
FLOAT_SLACK = 1e-6  # what a driver's single-precision value and its printing may add


def assert_quaternion(quat_ijkr, q):
    want, got = canonical_ijkr(q), tuple(quat_ijkr)
    assert all(abs(a - b) <= Q_LSB / 2 + FLOAT_SLACK for a, b in zip(got, want)), (got, want)


def assert_rate(gyro, rate):
    assert all(abs(a - b) <= GYRO_LSB / 2 + FLOAT_SLACK for a, b in zip(gyro, rate)), (gyro, rate)


def grid_due(reset_ns: int, t_ns: int, interval_ns: int) -> int:
    """The latest point of the reset's grid at or before `t_ns`."""
    return reset_ns + (t_ns - reset_ns) // interval_ns * interval_ns


# ---------------------------------------------------------------------------------------------- the hub's rules
def still(t_ns: int) -> Truth:
    return Truth((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, G))


def packet(hub: Bno08x, t_ns: int, cargo: bytes, channel: int = bno08x.CONTROL, seq: int = 0) -> list[bytes]:
    data = struct.pack("<HBB", len(cargo) + 4, channel, seq) + cargo
    return hub.transaction(t_ns, [I2cMessage(0x4A, False, len(data), data)])


def read(hub: Bno08x, t_ns: int, n: int) -> bytes:
    (data,) = hub.transaction(t_ns, [I2cMessage(0x4A, True, n, b"")])
    return data


def drain(hub: Bno08x, t_ns: int, most: int | None = None) -> list[tuple[int, bytes]]:
    """Every queued packet, or the first `most`, read whole as Adafruit's driver reads it: (channel, cargo) each."""
    out = []
    while most is None or len(out) < most:
        assert len(out) < 64, "64 packets at one instant: the drain never ends"  # a fault fails, never hangs
        header = read(hub, t_ns, 4)
        n = struct.unpack("<H", header[:2])[0] & 0x7FFF
        if not n:
            break
        assert n > 4, header.hex()  # a packet carries cargo
        assert read(hub, t_ns, 4) == header  # a header-only read consumes nothing
        whole = read(hub, t_ns, n)
        assert whole[:4] == header
        out.append((header[2], whole[4:]))
    return out


def set_feature(rid: int, interval_us: int, batch_us: int = 0, flags: int = 0) -> bytes:
    return struct.pack("<BBBHIII", 0xFD, rid, flags, 0, interval_us, batch_us, 0)


def booted(sense=still, noise=None) -> Bno08x:
    """A hub powered on at 0, its boot's three packets read at 100 ms."""
    hub = Bno08x(sense, noise)
    assert [c for c, _ in drain(hub, 100 * MS)] == [0, 1, 2]
    return hub


# Each report's packet as the hub sends it, still and level: FB, a base delta of 0, the report's ID, its sequence,
# status 3 and delay 0, then its data. The rotation vector is the identity (real 1.0 at Q14) and its accuracy 2.0° at
# Q12.
def rv_still(seq: int) -> bytes:
    return bytes.fromhex("fb00000000" + f"05{seq:02x}0300" + "0000000000000040" + "8f00")


def gyro_still(seq: int) -> bytes:
    return bytes.fromhex("fb00000000" + f"02{seq:02x}0300" + "000000000000")


@pytest.mark.contract
def test_the_hub_boots_for_94_ms_after_a_reset_and_then_queues_its_advertisement_reset_complete_and_initialize():
    hub = Bno08x(still)
    assert read(hub, 93_999_999, 4) == bytes(4)  # booting since power-on: the null header
    assert read(hub, 94 * MS, 4) == struct.pack("<HBB", 4 + len(ADVERTISEMENT), 0, 0)
    assert [(c, cargo) for c, cargo in drain(hub, 94 * MS)] == [
        (0, ADVERTISEMENT), (1, b"\x01"), (2, bytes.fromhex("f1008400000001000000000000000000"))]
    packet(hub, 200 * MS, b"\x01", channel=bno08x.EXECUTABLE)  # the host's reset
    assert hub.reset_ns == 200 * MS
    with pytest.raises(NotImplementedError, match="while the hub boots"):
        packet(hub, 250 * MS, b"\xF9\x00")  # a Product ID Request 50 ms into the boot
    packet(hub, 260 * MS, b"\x01", channel=bno08x.EXECUTABLE, seq=1)  # a reset during the boot starts it again
    assert drain(hub, 353_999_999) == []
    assert [c for c, _ in drain(hub, 354 * MS)] == [0, 1, 2]


@pytest.mark.contract
def test_reports_fall_on_the_resets_grid_one_a_packet_and_a_full_queue_loses_the_oldest_with_a_sequence_gap():
    hub = Bno08x(still)
    packet(hub, 1 * MS, b"\x01", channel=bno08x.EXECUTABLE)
    boot = drain(hub, 96 * MS)
    assert [c for c, _ in boot] == [0, 1, 2] and boot[0][1] == ADVERTISEMENT and boot[1][1] == b"\x01"
    assert boot[2][1][:3] == bytes([0xF1, 0, 0x84])
    # set 97.3 ms and 99.3 ms after the reset, at 10 ms: both first report at reset + 100 ms, the rotation vector first
    packet(hub, 98_300_000, set_feature(ROTATION_VECTOR, 10_000))
    packet(hub, 100_300_000, set_feature(GYROSCOPE, 10_000))
    assert [cargo[:2] for _, cargo in drain(hub, 100_500_000)] == [bytes([0xFC, 5]), bytes([0xFC, 2])]
    assert drain(hub, 100_999_999) == []
    assert drain(hub, 101 * MS) == [(3, rv_still(0)), (3, gyro_still(0))]

    # both at 2,500 µs, then nothing read for 1 s: the newest 16 are left, and the sequence numbers show the gap
    packet(hub, 102 * MS, set_feature(ROTATION_VECTOR, 2_500))
    packet(hub, 102 * MS, set_feature(GYROSCOPE, 2_500))
    drain(hub, 102 * MS)
    left = drain(hub, 1102 * MS)
    # 400 each fell due, at 103.5 ms to 1101 ms (the reset's grid at 1 ms), and the last 8 of each are left
    assert len(left) == 16 and hub.dropped == 784
    assert left == [(3, f(seq)) for seq in range(137, 145) for f in (rv_still, gyro_still)]  # 393 to 400, mod 256


@pytest.mark.contract
def test_a_host_that_reads_part_of_the_queue_loses_the_oldest_of_what_is_left_and_sees_the_drops_as_gaps():
    """Both reports at 10 ms from 100 ms, so 110 ms on.
    - At 185 ms, 16 are queued (110 to 180 ms) and the host reads 5.
    - At 255 ms, 14 more (190 to 250 ms) meet the 11 left: the oldest 9 go, the newest 16 stay.
    - At 455 ms, 40 more (260 to 450 ms) meet an empty queue: the first 24 of them go."""
    hub = booted()
    packet(hub, 100 * MS, set_feature(ROTATION_VECTOR, 10_000))
    packet(hub, 100 * MS, set_feature(GYROSCOPE, 10_000))
    drain(hub, 100 * MS)
    assert drain(hub, 185 * MS, most=5) == [(3, rv_still(0)), (3, gyro_still(0)), (3, rv_still(1)), (3, gyro_still(1)),
                                            (3, rv_still(2))]
    assert hub.dropped == 0
    left = drain(hub, 255 * MS)
    assert left == [(3, f(seq)) for seq in range(7, 15) for f in (rv_still, gyro_still)]
    assert hub.dropped == 9  # the rotation vector's 3 to 6 and the gyroscope's 2 to 6: the gaps the host sees
    left = drain(hub, 455 * MS)
    assert left == [(3, f(seq)) for seq in range(27, 35) for f in (rv_still, gyro_still)]
    assert hub.dropped == 33  # and 15 to 26 of each


def turning(t_ns: int) -> Truth:
    """Tilted 0.5 rad about x, heading 1 rad at 100 ms and turning at 1 rad/s about the world's z."""
    q = qmul(axis_angle((0.0, 0.0, 1.0), 1.0 + (t_ns - 100 * MS) / 1e9), axis_angle((1.0, 0.0, 0.0), 0.5))
    return Truth(q, (0.0, 0.0, 0.0), (0.0, 0.0, G))


@pytest.mark.contract
def test_the_game_rotation_vector_read_at_once_has_the_heading_of_its_set_feature_taken_off():
    """Turned on at 100 ms, when the heading is 1 rad: at 110 ms and 120 ms it reads the turn since then, 0.01 rad and
    0.02 rad about z, after the 0.5 rad tilt (i, j, k, real at Q14)."""
    hub = booted(turning)
    packet(hub, 100 * MS, set_feature(bno08x.GAME_ROTATION_VECTOR, 10_000))
    assert drain(hub, 100 * MS) == [(2, bytes.fromhex("fc08000000102700000000000000000000"))]
    first, = drain(hub, 110 * MS)
    assert first[1][:9] == bytes.fromhex("fb00000000" "08000300")
    assert struct.unpack("<4h", first[1][9:]) == (4053, 20, 79, 15874)
    second, = drain(hub, 120 * MS)
    assert struct.unpack("<4h", second[1][9:]) == (4053, 41, 159, 15874)


@pytest.mark.contract
def test_a_reset_or_an_interval_of_0_stops_a_features_reports():
    hub = booted()
    packet(hub, 100 * MS, set_feature(ROTATION_VECTOR, 10_000))
    assert drain(hub, 100 * MS) == [(2, bytes.fromhex("fc05000000102700000000000000000000"))]
    packet(hub, 105 * MS, b"\x01", channel=bno08x.EXECUTABLE)
    assert [c for c, _ in drain(hub, 199 * MS)] == [0, 1, 2]
    assert drain(hub, 400 * MS) == [] and hub.dropped == 0

    hub = booted()
    packet(hub, 100 * MS, set_feature(ROTATION_VECTOR, 10_000))
    packet(hub, 105 * MS, set_feature(ROTATION_VECTOR, 0))
    assert drain(hub, 400 * MS) == [(2, bytes.fromhex("fc05000000102700000000000000000000")),
                                    (2, bytes.fromhex("fc05000000000000000000000000000000"))]
    assert drain(hub, 500 * MS) == [] and hub.dropped == 0


@pytest.mark.contract
def test_a_reset_starts_every_channels_and_every_reports_sequence_numbers_again():
    """Unreset they would go on: 1 on channel 0, 2 on channel 3 and 2 for the report."""
    hub = booted()
    packet(hub, 100 * MS, set_feature(ROTATION_VECTOR, 10_000))
    assert [c for c, _ in drain(hub, 125 * MS)] == [2, 3, 3]
    packet(hub, 130 * MS, b"\x01", channel=bno08x.EXECUTABLE)
    assert read(hub, 230 * MS, 4)[2:] == bytes([0, 0])  # the advertisement
    assert [c for c, _ in drain(hub, 230 * MS)] == [0, 1, 2]
    packet(hub, 230 * MS, set_feature(ROTATION_VECTOR, 10_000))
    assert [c for c, _ in drain(hub, 230 * MS)] == [2]
    assert read(hub, 240 * MS, 4)[2:] == bytes([3, 0])  # the first report, on the new reset's grid
    assert drain(hub, 240 * MS) == [(3, rv_still(0))]


@pytest.mark.contract
def test_a_second_set_feature_keeps_the_game_rotation_vectors_heading_reference():
    """At 110 ms it reads the turn since the first Set Feature at 100 ms, as above, not since the second at 105 ms."""
    hub = booted(turning)
    packet(hub, 100 * MS, set_feature(bno08x.GAME_ROTATION_VECTOR, 10_000))
    packet(hub, 105 * MS, set_feature(bno08x.GAME_ROTATION_VECTOR, 10_000))
    channel, cargo = drain(hub, 110 * MS)[-1]
    assert channel == bno08x.INPUT and struct.unpack("<4h", cargo[9:]) == (4053, 20, 79, 15874)


@pytest.mark.contract
def test_a_read_past_a_packets_end_is_zeros():
    """The SHTP manual's §2.3.1: a 23-byte packet in a 32-byte read."""
    hub = booted()
    packet(hub, 100 * MS, set_feature(ROTATION_VECTOR, 10_000))
    drain(hub, 100 * MS)
    assert read(hub, 110 * MS, 32)[4:] == rv_still(0) + bytes(9)


@pytest.mark.contract
def test_the_gyroscope_clips_at_2000_degrees_a_second_and_the_accelerometer_at_8_g():
    """The datasheet's §6.6: 34.90659 rad/s is 17872 at Q9, and 78.4532 m/s² is 20084 at Q8."""
    hub = booted(lambda t_ns: Truth((1.0, 0.0, 0.0, 0.0), (100.0, -100.0, 1.0), (200.0, -200.0, 1.0)))
    packet(hub, 100 * MS, set_feature(GYROSCOPE, 10_000))
    packet(hub, 100 * MS, set_feature(bno08x.ACCELEROMETER, 10_000))
    reports = drain(hub, 110 * MS)[2:]
    assert [(cargo[5], struct.unpack("<3h", cargo[9:])) for _, cargo in reports] == [
        (GYROSCOPE, (17872, -17872, 512)), (bno08x.ACCELEROMETER, (20084, -20084, 256))]


@pytest.mark.contract
def test_the_hub_answers_its_requests_ignores_the_rest_by_name_and_refuses_what_is_not_modelled_loudly():
    hub = Bno08x(still)
    assert hub.transaction(0, [I2cMessage(0x4A, False, 0, b"")]) == []  # the address phase alone: acknowledged
    assert read(hub, 1000, 1) == b"\x00"  # booting: the null header's first byte
    assert read(hub, 100 * MS, 1) == struct.pack("<H", 4 + len(ADVERTISEMENT))[:1]  # booted: the advertisement's
    packet(hub, 100 * MS, b"\xF9\x00")
    product = [cargo for c, cargo in drain(hub, 101 * MS) if cargo[0] == 0xF8]
    assert product == [bytes.fromhex("f8010302" "98a49800" "d5010000" "0d00" "0000")]  # power-on; 10003608, 469
    packet(hub, 200 * MS, b"\x01", channel=bno08x.EXECUTABLE, seq=1)
    assert hub.reset_ns == 200 * MS
    packet(hub, 300 * MS, b"\xF9\x00")
    assert [cargo[1] for _, cargo in drain(hub, 301 * MS) if cargo[0] == 0xF8] == [2]  # the host's reset

    packet(hub, 400 * MS, bytes([0xF2, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0]))  # Command Request: tare
    packet(hub, 400 * MS, b"\x02", channel=bno08x.EXECUTABLE)
    packet(hub, 400 * MS, b"\x00", channel=bno08x.COMMAND)
    assert hub.ignored == [(400 * MS, "control: Command Request (tare)"), (400 * MS, "executable: on"),
                           (400 * MS, "command: 00")]
    assert drain(hub, 401 * MS) == []

    t = 500 * MS
    with pytest.raises(NotImplementedError, match="repeated starts"):
        hub.transaction(t, [I2cMessage(0x4A, False, 1, b"\x00"), I2cMessage(0x4A, True, 4, b"")])
    for bad, why in ((b"\x05\x00\x01", "shorter than an SHTP header"), (b"\x09\x00\x02\x00\xF9\x00", "header for 9"),
                     (b"\x05\x00\x07\x00\x01", "channel 7")):
        with pytest.raises(ValueError, match=why):
            hub.transaction(t, [I2cMessage(0x4A, False, len(bad), bad)])
    with pytest.raises(ValueError, match="Set Feature of 5 bytes"):
        packet(hub, t, bytes([0xFD, 5, 0, 0, 0]))
    for cargo, why in ((set_feature(0x03, 10_000), "report 0x03"), (set_feature(5, 10_000, batch_us=100), "batch"),
                       (set_feature(5, 10_000, flags=2), "flags 0x02"), (set_feature(2, 1_000), "faster than")):
        with pytest.raises(NotImplementedError, match=why):
            packet(hub, t, cargo)


@pytest.mark.contract
def test_a_seeded_hubs_errors_are_its_streams_and_their_sizes_are_the_modules_figures():
    """Still and level:
    - the gyroscope's and the accelerometer's report-to-report noise are GYRO_NOISE and ACCEL_NOISE (with the Q point's
      rounding);
    - the rotation vector's error across instances has ROTATION_ERROR as its RMS, and is the world's: the same seed
      gives the same error turned the other way up;
    - a seed's bytes are the same every run while another seed's differ."""
    import numpy as np

    def run(seed: int, seconds: int = 20) -> tuple[bytes, list[bytes]]:
        hub = booted(noise=np.random.default_rng(seed))
        for rid in (ROTATION_VECTOR, GYROSCOPE, bno08x.ACCELEROMETER):
            packet(hub, 100 * MS, set_feature(rid, 10_000))
        drain(hub, 100 * MS)
        cargos = [cargo for t in range(105 * MS, seconds * 1000 * MS, 10 * MS) for _, cargo in drain(hub, t)]
        return b"".join(cargos), cargos

    stream, cargos = run(7)
    assert run(7)[0] == stream and run(8)[0] != stream
    gyro = np.array([struct.unpack("<3h", c[9:15]) for c in cargos if c[5] == GYROSCOPE]) * 2.0 ** -9
    accel = np.array([struct.unpack("<3h", c[9:15]) for c in cargos if c[5] == bno08x.ACCELEROMETER]) * 2.0 ** -8
    for values, sd, lsb in ((gyro, bno08x.GYRO_NOISE, 2.0 ** -9), (accel, bno08x.ACCEL_NOISE, 2.0 ** -8)):
        jitter = np.diff(values, axis=0).std(axis=0) / math.sqrt(2)
        expected = math.sqrt(sd ** 2 + lsb ** 2 / 12)
        assert np.all(np.abs(jitter / expected - 1) < 0.2), (jitter, expected)
    assert np.allclose(accel.mean(axis=0), (0, 0, G), atol=5 * bno08x.ACCEL_OFFSET)

    def rotation_vector(seed: int, q) -> tuple[float, float, float, float]:
        """The first report, of a hub at `q` (w, x, y, z), as (w, x, y, z)."""
        hub = booted(lambda t_ns: Truth(q, (0.0, 0.0, 0.0), (0.0, 0.0, G)), np.random.default_rng(seed))
        packet(hub, 100 * MS, set_feature(ROTATION_VECTOR, 10_000))
        drain(hub, 100 * MS)
        (_, cargo), = drain(hub, 110 * MS)
        i, j, k, real = (v * 2.0 ** -14 for v in struct.unpack("<4h", cargo[9:17]))
        return (real, i, j, k)

    angles = []
    upside_down = axis_angle((1.0, 0.0, 0.0), math.pi)
    for seed in range(300):
        error = rotation_vector(seed, (1.0, 0.0, 0.0, 0.0))
        angles.append(2 * math.acos(min(1.0, error[0])))
        if seed < 20:  # measured upside down, the error is the same rotation of the world
            turned = qmul(rotation_vector(seed, upside_down), (upside_down[0], *(-c for c in upside_down[1:])))
            assert all(abs(a - b) <= 2.0 ** -14 for a, b in zip(canonical_ijkr(turned), canonical_ijkr(error)))
    rms = math.sqrt(sum(a * a for a in angles) / len(angles))
    assert abs(rms / bno08x.ROTATION_ERROR - 1) < 0.15, math.degrees(rms)


@pytest.mark.contract
def test_a_seeded_game_rotation_vector_drifts_in_heading_at_its_instances_rate_and_its_tilt_error_wanders():
    """Still and level, turned on at 100 ms at 100 ms intervals, read at 200 ms and 60.1 s:
    - its heading at 60.1 s is the instance's drift over 60 s. Seed 7's twelfth normal draw is 0.356887 (the draw
      order in the module), so 0.5°/min × 0.356887 = 0.178444°, within the Q14 step's 0.01°;
    - across 100 seeds the heading's RMS after 60 s is the 0.5° of GAME_HEADING_DRIFT;
    - the tilt error's RMS is GAME_TILT_ERROR, and over 60 s (six of its 10 s time constants) it has wandered to a
      fresh draw, so its change's RMS is √2 times that."""
    import numpy as np

    def run(seed: int) -> tuple[tuple, tuple]:
        hub = booted(noise=np.random.default_rng(seed))
        packet(hub, 100 * MS, set_feature(bno08x.GAME_ROTATION_VECTOR, 100_000))
        drain(hub, 100 * MS)
        (_, first), = drain(hub, 200 * MS)
        *_, (_, last) = drain(hub, 60_100 * MS)
        return tuple(struct.unpack("<4h", c[9:17]) for c in (first, last))

    def heading_deg(ijkr) -> float:
        return math.degrees(2 * math.atan2(ijkr[2], ijkr[3]))

    def tilt(ijkr) -> tuple[float, float]:
        return (2 * ijkr[0] * 2.0 ** -14, 2 * ijkr[1] * 2.0 ** -14)

    _, last = run(7)
    assert abs(heading_deg(last) - 0.178444) < 0.01, heading_deg(last)
    headings, tilts, changes = [], [], []
    for seed in range(100):
        first, last = run(seed)
        headings.append(heading_deg(last))
        tilts.append(math.hypot(*tilt(first)))
        changes.append(math.hypot(*(a - b for a, b in zip(tilt(last), tilt(first)))))
    rms = lambda xs: math.sqrt(sum(x * x for x in xs) / len(xs))  # noqa: E731
    assert abs(rms(headings) / 0.5 - 1) < 0.25, rms(headings)
    assert abs(rms(tilts) / bno08x.GAME_TILT_ERROR - 1) < 0.25, rms(tilts)
    assert abs(rms(changes) / (math.sqrt(2) * bno08x.GAME_TILT_ERROR) - 1) < 0.25, rms(changes)



# ----------------------------------------------------------------------- the Pi 5's bus: zero-length rule and NACKs
EREMOTEIO = 121  # <asm-generic/errno.h>, Linux's number
I2C_M_RD = 1  # <linux/i2c.h>


class NoTty(Tty):
    """A bus link's `tty`: only its path, as the real-time host gives one (rtb/hosts/realtime/world.py)."""

    def __init__(self, path: str):
        self.path = path


class Chip:
    """A device that hears the messages it is given and answers with zeros, or NACKs."""

    def __init__(self, nack: bool = False):
        self.nack, self.heard = nack, []

    def transaction(self, t_ns: int, messages: list[I2cMessage]):
        self.heard.append((t_ns, messages))
        return None if self.nack else [bytes(m.length) for m in messages if m.read]


def i2c_link(row: dict, address: int, chip: Chip) -> I2cLink:
    return I2cLink({address: chip}, NoTty(row["path"]), **{k: v for k, v in row.items() if k != "path"})


def record(addr: int, flags: int, data: bytes = b"", length: int | None = None) -> bytes:
    """One message as rtdev.c writes an I2C transaction: kind 2, one message, then its address, flags and length (u16s), and
    a write's bytes."""
    n = len(data) if length is None else length
    return struct.pack("<BBH", 2, 0, 1) + struct.pack("<HHH", addr, flags, n) + (b"" if flags & I2C_M_RD else data)


def answered(link: I2cLink, x) -> tuple[int, bytes]:
    """The link's answer to `x`: its result (0, or -errno) and the bytes for the program's reads."""
    payload = link.answer(x)
    return struct.unpack("<i", payload[:4])[0], payload[4:]


@pytest.mark.contract
def test_the_pi_5s_bus_sends_a_zero_length_write_as_the_address_phase_alone_and_acks_or_nacks_it():
    """RP1's DesignWare: the address phase alone goes out and the chip's ACK is the answer, 11
    bit-times of 10,000 ns at 100 kHz (a start, the address byte's 9, a stop). An address no chip answers, and a chip that
    NACKs its own address, are EREMOTEIO at the same 11. A real write moves as I2C does: a start, the address and two
    bytes at 9 bit-times each, a stop, 29 bit-times of 10,000 ns, the model running at the transaction's end."""
    ack = Chip()
    link = i2c_link(bno08x.PI5_I2C_1, bno08x.PUPPER_ADDRESS, ack)
    t = 5 * MS
    probe = link.transfer(t, record(0x4B, 0, length=0))
    assert probe.done_ns == t + 110_000 and answered(link, probe) == (0, b"")
    assert [(at, [(m.addr, m.read, m.length) for m in ms]) for at, ms in ack.heard] == [(t + 110_000, [(0x4B, False, 0)])]
    gone = link.transfer(t + MS, record(0x4C, 0, length=0))
    assert gone.done_ns == t + MS + 110_000 and answered(link, gone) == (-EREMOTEIO, b"")
    assert len(ack.heard) == 1  # the model never heard the address it does not own
    deaf = Chip(nack=True)
    link = i2c_link(bno08x.PI5_I2C_1, bno08x.PUPPER_ADDRESS, deaf)
    nacked = link.transfer(t, record(0x4B, 0, length=0))
    assert nacked.done_ns == t + 110_000 and answered(link, nacked) == (-EREMOTEIO, b"")
    assert [at for at, _ in deaf.heard] == [t + 110_000]
    chip = Chip()
    link = i2c_link(bno08x.PI5_I2C_1, bno08x.PUPPER_ADDRESS, chip)
    wrote = link.transfer(t, record(0x4B, 0, b"\x01\x02"))
    assert wrote.done_ns == t + 29 * 10_000 and answered(link, wrote) == (0, b"")
    assert [at for at, _ in chip.heard] == [t + 29 * 10_000]

@pytest.mark.contract
def test_the_puppers_hub_ticked_on_the_wall_queues_each_report_when_it_falls_due_from_the_truth_the_plant_wrote():
    """The Pupper's hub is the devices process's (rtb/robots/pupper/devices.py): the plant writes the IMU's truth to the tables'
    `imu` once a step, and the process's tick queues each report as it falls due, sampled from the newest truth then, and
    puts the newest data of each in `hub` for the kit's senses. The expected values are the truth the test wrote, in the
    hub's own Q points, and the grid of the reset's 10 ms: a report due at 130 ms is the truth of 125 ms and not of the
    step before, the tick's return is the next due, and a write the hub ignores shows in the sample's count."""
    from rtb.hosts.realtime.tables import DEVICES, PLANT, Tables
    from rtb.robots.pupper import devices as pd

    layout = pd.layout()
    buffer = bytearray(layout.size)
    plant, theirs = Tables(layout, buffer, PLANT), Tables(layout, buffer, DEVICES)
    devices = pd.Devices(theirs, None)
    q0, rate0 = axis_angle(AXIS, 0.3), (0.1, -0.2, 0.3)
    plant.sample(pd.IMU).write(*q0, *rate0, 0.0, 0.0, G)
    packet(devices.hub, 100 * MS, set_feature(ROTATION_VECTOR, 10_000))
    packet(devices.hub, 100 * MS, set_feature(GYROSCOPE, 10_000))
    assert devices.tick(105 * MS) == 110 * MS  # nothing is due: the next is the grid's 110
    assert pd.reported(plant.sample(pd.HUB).read()) == {}
    assert devices.tick(125 * MS) == 130 * MS
    got = pd.reported(plant.sample(pd.HUB).read())
    assert set(got) == {ROTATION_VECTOR, GYROSCOPE}
    assert_quaternion(bno08x.report_values(ROTATION_VECTOR, got[ROTATION_VECTOR]), q0)
    assert_rate(bno08x.report_values(GYROSCOPE, got[GYROSCOPE]), rate0)
    q1, rate1 = axis_angle(AXIS, 0.9), (-0.4, 0.5, 0.6)
    plant.sample(pd.IMU).write(*q1, *rate1, 0.0, 0.0, G)  # the step after: the reports due at 130 are from it
    assert devices.tick(131 * MS) == 140 * MS
    got = pd.reported(plant.sample(pd.HUB).read())
    assert_quaternion(bno08x.report_values(ROTATION_VECTOR, got[ROTATION_VECTOR]), q1)
    assert_rate(bno08x.report_values(GYROSCOPE, got[GYROSCOPE]), rate1)
    *_, dropped, ignored = plant.sample(pd.HUB).read()
    assert (dropped, ignored) == (0, 0)
    packet(devices.hub, 132 * MS, b"x", channel=bno08x.COMMAND)  # a write the hub keeps by name and does not act on
    devices.tick(133 * MS)
    *_, dropped, ignored = plant.sample(pd.HUB).read()
    assert (dropped, ignored) == (0, 1)
    assert [t for t, _ in devices.hub.ignored] == [132 * MS]
