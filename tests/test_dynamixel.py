"""The Dynamixel protocol 2.0 emulator (rtb/kits/dynamixel.py, its X-series models in rtb/kits/xseries.py) against
what crosses to the programs on its bus:

- **the codec:** packets the makers' own encoders built (the protocol page's examples; turtlebot3_node's packets to
  the OpenCR in the clock probe's bus log, and the stuffed statuses its DynamixelSDK accepted there) decode and
  re-encode to the same bytes;
- **the bus's time:** a SYNC READ's statuses arrive stamped at their last bytes, the first after its servo's Return
  Delay, the second back to back; a FAST SYNC READ's waits only for its first device's delay;
- **the instructions the Microduck's `robotd` adds** (PR X1): FAST SYNC READ as one status never stuffed, cut short at a
  silent device; REBOOT's status, then power-up and 500 ms deaf;
- **the X series' rules:** the XL330's supply shutting it down until a REBOOT, the wheels' physics taking the turns off
  at each of the servo's turn resets;
- **the XL430-W250 as the firmware sees it:** an over-limit Goal Velocity is refused with Data Limit error 6 and the
  old goal kept, Drive Mode's reverse bit flips the signs, the EEPROM locks under torque, power resets the RAM (Goal
  PWM to the PWM Limit), a reserved address answers Access error 7 with no data;
- **the control tables:** the OpenCR sketch's items against turtlebot3_node's, and each model's map against
  Dynamixel2Arduino 0.6.2's rows and DynamixelSDK 4.0.3's `.model` tables (third_party/robotis/, read by
  tests/robotis_tables.py).
"""

import math
from pathlib import Path

import pytest

from rtb.hosts.links import Refused
from rtb.kits import dynamixel as dx
from rtb.kits.dynamixel import BROADCAST, FAST_SYNC_READ, PING, REBOOT, SYNC_READ, SYNC_WRITE, WRITE
from rtb.robots.turtlebot3.firmware import burger
from rtb.kits.xl430 import XL430
from rtb.kits.xseries import INPUT_VOLTAGE_ERROR, XL330M288, XL430W250

from robotis_tables import d2a_rows, d2a_tables_for, firmware_items, node_items, sdk_items, sdk_models

pytestmark = pytest.mark.contract

ROBOTIS = Path(__file__).resolve().parents[1] / "third_party" / "robotis"

# The protocol 2.0 page's examples (each CRC checks, so a byte recalled wrong would fail): PING, READ of Present
# Position, WRITE of Goal Position, SYNC READ of IDs 1 and 2 and the second's status, SYNC WRITE; and REBOOT and FAST SYNC READ.
PROTOCOL_PAGE = [  # header, ID, LEN, INST, body, CRC
    "fffffd00 01 0300 01 194e",
    "fffffd00 01 0700 55 00 060426 655d",
    "fffffd00 01 0700 02 84000400 1d15",
    "fffffd00 01 0800 55 00 a6000000 8cc0",
    "fffffd00 01 0900 03 7400 00020000 ca89",
    "fffffd00 01 0400 55 00 a10c",
    "fffffd00 fe 0900 82 84000400 0102 cefa",
    "fffffd00 02 0800 55 00 1f080000 babe",
    "fffffd00 fe 1100 83 74000400 0196000000 02aa000000 8287",
    "fffffd00 01 0300 08 2f4e",
    "fffffd00 fe 0a00 8a 84000400 030704 20f2",
]
# FAST SYNC READ's example status (the page, as the research note read it): Present Position of IDs 3, 7 and 4, one
# packet, a block a device.
FAST_STATUS = "fffffd00 fe 1900 55 0003a6000000 8408 00071f080000 16ca 0004ff030000 d19e"

# turtlebot3_node 2.3.7's packets to the OpenCR (ID 200) in the clock probe's bus log (scratch/clock-probe/b7/tb3-1):
# READ of the model number, the IMU's recalibration, the block READ of 10-181, heartbeats (FD, FE and FF among them),
# cmd_vel; and a status the probe's stand-in sent whose body holds FF FF FD (stuffed), which the node's DynamixelSDK
# accepted: its reads went on at their 50 ms cadence with no error.
PROBE = [
    "fffffd00c807000200000200bfc3", "fffffd00c80600033b000117a5", "fffffd00c80700020a00ac00b62f",
    "fffffd00c80600031300fd3fa5", "fffffd00c80600031300fe35a5", "fffffd00c80600031300ff3025",
    "fffffd00c81d000396000000000000000000000000000000000000000000320000000fc8",
    "fffffd00c81d00039600fbffffff0000000000000000000000000000000014000000ea2d",
    "fffffd00c8b1005500f023000080618c00002900000000000000000000000000000000000000000000ba040000102700000000000000"
    "00000000010000000000000000000000000000000000000000c3f51c410000000000000000000000000000803f00000000000000000000"
    "0000000000000000000000000000000000007e0000007e00000068eefffffdfdfbffff0000000000000a0000000000000000000000000000"
    "0000000000000000000000000000000000b780",
]


def _write(dev_id: int, addr: int, value: int, n: int = 4) -> bytes:
    return dx.packet(dev_id, WRITE, addr.to_bytes(2, "little") + value.to_bytes(n, "little", signed=True))


def _read(dev_id: int, addr: int, n: int) -> bytes:
    return dx.packet(dev_id, dx.READ, addr.to_bytes(2, "little") + n.to_bytes(2, "little"))


def _sync_read(addr: int, n: int, ids=(1, 2)) -> bytes:
    """The SYNC READ Dynamixel2Arduino builds (`Master::syncRead`)."""
    return dx.packet(BROADCAST, SYNC_READ, addr.to_bytes(2, "little") + n.to_bytes(2, "little") + bytes(ids))


def _sync_write(addr: int, n: int, values: dict[int, int]) -> bytes:
    body = b"".join(bytes([i]) + v.to_bytes(n, "little", signed=True) for i, v in values.items())
    return dx.packet(BROADCAST, SYNC_WRITE, addr.to_bytes(2, "little") + n.to_bytes(2, "little") + body)


def _error(reply: bytes) -> int:
    return dx.decode(reply)[2][0]


def test_makers_packets_decode_and_encode_to_the_same_bytes():
    for hexed in PROTOCOL_PAGE + PROBE:
        raw = bytes.fromhex(hexed.replace(" ", ""))
        dev_id, inst, body = dx.decode(raw)
        assert dx.packet(dev_id, inst, body) == raw, hexed


def test_stuffing_is_counted_in_the_length_and_undone_both_ways_and_a_bad_crc_raises():
    params = bytes([0x74, 0x00]) + b"\xff\xff\xfd\x01" + b"\xff\xff\xfd"
    raw = dx.packet(1, WRITE, params)
    assert raw.count(b"\xff\xff\xfd\xfd") == 2 and int.from_bytes(raw[5:7], "little") == 1 + len(params) + 2 + 2
    assert dx.decode(raw) == (1, WRITE, params)
    with pytest.raises(ValueError, match="bad CRC"):
        dx.decode(raw[:-1] + bytes([raw[-1] ^ 1]))


def test_a_sync_reads_statuses_arrive_at_their_last_bytes_the_second_back_to_back():
    """§3.3's figures: at 1 Mbaud the 16-byte instruction takes 160 µs, ID 1's status leaves after its Return Delay
    (250, 500 µs) and takes 150 µs, ID 2's follows at once: 810 and 960 µs after the TX began. A status a fault
    withholds takes no time, so ID 2's then follows the instruction by its own Return Delay. An instruction split over
    two feeds ends at its last byte, in the second."""
    seen = []
    bus = burger()
    bus.log = lambda way, packet: seen.append((way, packet))
    left, right = bus.devices
    left.sense(1000, 50, 10, 120, 35)
    right.sense(1000, 50, 10, 120, 35)
    tau = 5_000_000
    answers = bus.feed(tau, _sync_read(132, 4))
    assert [t - tau for t, _ in answers] == [810_000, 960_000]
    assert [dx.decode(r)[0] for _, r in answers] == [1, 2]
    assert [int.from_bytes(dx.decode(r)[2][1:], "little", signed=True) for _, r in answers] == [1000, -1000]
    assert [w for w, _ in seen] == ["h2s", "s2h", "s2h"] and seen[1][1] == answers[0][1]

    bus.drop.add((SYNC_READ, 1, bus.seen[(SYNC_READ, 1)] + 1))
    (t, reply), = bus.feed(tau, _sync_read(132, 4))
    assert t - tau == 810_000 and dx.decode(reply)[0] == 2

    inst = _sync_read(126, 2)
    assert bus.feed(tau, inst[:10]) == []
    later = tau + 300_000
    rest = bus.feed(later, inst[10:])  # its last 6 bytes take 60 µs, the Return Delay 500, each 13-byte status 130
    assert [t - later for t, _ in rest] == [60_000 + 500_000 + 130_000, 60_000 + 500_000 + 260_000]

    n = bus.seen[(SYNC_READ, 2)]
    bus.corrupt.add((SYNC_READ, 2, n + 1))
    with pytest.raises(ValueError, match="bad CRC"):
        dx.decode(bus.feed(tau, _sync_read(132, 4))[1][1])


def test_an_over_limit_goal_velocity_is_refused_with_error_6_and_the_old_goal_kept():
    """Velocity Limit is the factory 265 (§3.4): a WRITE of 265 is taken; 266 and -266 get Data Limit error 6 and the
    goal stays. The firmware's top speed, 0.2108 m/s, makes `control_motors` send 266 in a SYNC WRITE, which gets no
    status: the wheels keep their last goal, and the firmware is never told (the design's §11 item 12)."""
    bus = burger()
    left, right = bus.devices
    ok, = bus.feed(0, _write(1, 104, 265))
    assert _error(ok[1]) == 0 and left.goal_velocity == 265
    for goal in (266, -266):
        refused, = bus.feed(0, _write(1, 104, goal))
        assert _error(refused[1]) == dx.DATA_LIMIT and left.goal_velocity == 265
    assert bus.feed(0, _sync_write(104, 4, {1: 100, 2: -100})) == []
    assert (left.goal_velocity, right.goal_velocity) == (100, 100)  # ID 2 reversed: -100 in its register is +100
    top = int(0.2108 * 1263.632956882)  # turtlebot3_motor_driver.cpp's VELOCITY_CONSTANT_VALUE, cast as int32_t
    assert top == 266 and bus.feed(0, _sync_write(104, 4, {1: top, 2: -top})) == []
    assert (left.goal_velocity, right.goal_velocity) == (100, 100)


def test_drive_mode_1_flips_the_signs_between_the_registers_and_the_physics():
    """ID 2 is mounted mirrored and set to reverse (Drive Mode 1), so equal goals in the physics' frame drive both
    wheels the same way: its goal, position, velocity and load read with the opposite sign of ID 1's."""
    bus = burger()
    left, right = bus.devices
    for d in (left, right):
        d.sense(-4096 * 3, 120, -25, 120, 35)
    for addr, n in ((132, 4), (128, 4), (126, 2)):
        a, b = (int.from_bytes(dx.decode(r)[2][1:], "little", signed=True) for _, r in bus.feed(0, _sync_read(addr, n)))
        assert a == -b != 0, (addr, a, b)
    bus.feed(0, _sync_write(104, 4, {1: 50, 2: -50}))
    assert left.goal_velocity == right.goal_velocity == 50 and (left.sign, right.sign) == (1, -1)


def test_the_eeprom_locks_under_torque_power_resets_the_ram_and_the_status_level_decides_what_answers():
    """Power-up sets the RAM to its initial values, and Goal PWM to the servo's own PWM Limit (assumed). PING answers
    whatever the Status Return Level (the protocol page); reads get a status at 1 and 2, writes at 2 only."""
    bus = burger()
    left = bus.devices[0]
    assert left.goal_pwm == 885 and XL430W250(3, PWM_LIMIT=600).goal_pwm == 600
    bus.powered = False
    assert bus.feed(0, dx.packet(1, PING)) == []
    bus.powered = True
    (_, pong), = bus.feed(0, dx.packet(1, PING))
    assert dx.decode(pong)[2] == bytes([0, 0x24, 0x04, 46])  # no error, model 1060, firmware 46
    bus.feed(0, _sync_write(64, 1, {1: 1, 2: 1}))
    assert left.torque
    (_, locked), = bus.feed(0, _write(1, 9, 0, n=1))
    assert _error(locked) == dx.ACCESS and left.return_delay_ns == 500_000
    bus.feed(0, _write(1, 64, 0, n=1))
    (_, taken), = bus.feed(0, _write(1, 9, 10, n=1))
    assert _error(taken) == 0 and left.return_delay_ns == 20_000
    bus.feed(0, _write(1, 104, 200))
    bus.feed(0, _write(1, 100, 300, n=2))
    bus.feed(0, _write(1, 64, 1, n=1))
    assert left.goal_pwm == 300
    bus.powered = False
    bus.powered = True
    assert not left.torque and left.goal_velocity == 0 and left.return_delay_ns == 20_000 and left.mode == 1
    assert left.goal_pwm == 885

    (_, short), = bus.feed(0, _write(1, 104, 7, n=2))
    (_, ro), = bus.feed(0, _write(1, 132, 7))
    assert (_error(short), _error(ro)) == (dx.DATA_LENGTH, dx.ACCESS)
    for level, reads, writes in ((2, 1, 1), (1, 1, 0), (0, 0, 0)):
        bus.feed(0, _write(1, 68, level, n=1))
        led = level % 2
        answers = [len(bus.feed(0, p)) for p in (dx.packet(1, PING), _read(1, 65, 1), _write(1, 65, led, n=1))]
        assert answers == [1, reads, writes] and left.value("LED") == led, level
    assert bus.feed(0, dx.packet(3, PING)) == []  # no servo 3


def test_a_reserved_address_answers_access_error_7_with_no_data_read_or_written():
    """The protocol page's error 7: a READ or WRITE that touches an address no item holds, a gap in the table or past
    its end, is refused with Access error; an error status carries no data, and the write writes nothing. Items in a
    row with no gap between them are one write."""
    bus = burger()
    left = bus.devices[0]
    for addr, n in ((66, 2), (65, 2), (86, 2), (100, 4), (140, 10), (148, 2), (662, 4), (1000, 1)):
        (_, reply), = bus.feed(0, _read(1, addr, n))
        assert dx.decode(reply)[2] == bytes([dx.ACCESS]), (addr, n)
    assert [dx.decode(r)[2] for _, r in bus.feed(0, _sync_read(100, 8))] == [bytes([dx.ACCESS])] * 2
    goal = (50).to_bytes(4, "little")
    for addr, data in ((65, b"\x01\x00\x00"), (66, b"\x01"), (102, bytes(2) + goal), (148, b"\x01")):
        (_, reply), = bus.feed(0, dx.packet(1, WRITE, addr.to_bytes(2, "little") + data))
        assert _error(reply) == dx.ACCESS, addr
    assert left.value("LED") == 0 and left.goal_velocity == 0
    (_, ok), = bus.feed(0, dx.packet(1, WRITE, bytes([104, 0]) + goal + (7).to_bytes(4, "little")))
    assert _error(ok) == 0 and (left.goal_velocity, left.profile_acceleration) == (50, 7)


def test_what_the_emulator_does_not_model_is_refused_by_name():
    bus = burger()
    for inst, name in ((0x04, "REG WRITE"), (0x10, "CLEAR"), (0x92, "BULK READ"), (0x93, "BULK WRITE"),
                       (0x9A, "FAST BULK READ")):
        with pytest.raises(Refused, match=name):
            bus.feed(0, dx.packet(1, inst, bytes(4)))
    for inst, name in ((PING, "broadcast PING"), (REBOOT, "broadcast REBOOT")):
        with pytest.raises(Refused, match=name):
            bus.feed(0, dx.packet(BROADCAST, inst))
    for addr, n in ((168, 2), (250, 4), (600, 1), (146, 30)):  # the indirect area, even past a reserved gap
        with pytest.raises(Refused, match="Indirect Address and Data .* not modelled"):
            bus.feed(0, _read(1, addr, n))
    with pytest.raises(Refused, match="not modelled"):
        bus.feed(0, dx.packet(1, WRITE, bytes([168, 0, 224, 0])))
    with pytest.raises(ValueError, match="not a packet"):
        bus.feed(0, b"\x00" + dx.packet(1, PING))


# ------------------------------------------------------------------- the instructions PR X1 adds, and their models
def _bus(*devices) -> dx.DynamixelBus:
    """`devices` (each made at Baud Rate 3) on a bus at 1 Mbaud, powered (so their RAM is at its initial values)."""
    bus = dx.DynamixelBus(list(devices), baud=1_000_000)
    bus.powered = True
    return bus


def _fast_sync_read(addr: int, n: int, ids) -> bytes:
    return dx.packet(BROADCAST, FAST_SYNC_READ, addr.to_bytes(2, "little") + n.to_bytes(2, "little") + bytes(ids))


def _blocks(raw: bytes, n: int) -> list[tuple[int, int, int, bool]]:
    """A FAST SYNC READ status read as rustypot 1.8.0 reads one (`v2.rs`): after the 8-byte header, a block of `ERR ID
    DATA CRC` a device, each CRC over the packet up to it. (error, id, value, whether its CRC checks) a block."""
    assert raw[:5] == dx.HEADER + bytes([BROADCAST]) and raw[7] == dx.STATUS
    out, at = [], 8
    while at < len(raw):
        crc_at = at + 2 + n
        out.append((raw[at], raw[at + 1], int.from_bytes(raw[at + 2:crc_at], "little", signed=True),
                    dx.crc16(raw[:crc_at]) == int.from_bytes(raw[crc_at:crc_at + 2], "little")))
        at = crc_at + 2
    return out


def test_a_fast_sync_read_is_one_status_never_stuffed_cut_short_at_a_silent_device():
    """The page's FAST SYNC READ of Present Position from IDs 3, 7 and 4 is answered with its example status, one
    packet stamped at its last byte: 170 µs of instruction, the first device's 500 µs Return Delay, 32 bytes. Data
    holding FF FF FD goes as it is. A silent device (missing, Status Return Level 0, its block withheld) cuts the packet
    after the block before it, whose LEN still counts every ID listed; a silent first device sends nothing. A corrupted block fails its own CRC only: the next one's runs over the bytes as
    sent. Each block's error carries its own device's alert bit."""
    servos = {i: XL330M288(i, BAUD_RATE=3) for i in (3, 7, 4)}
    bus = _bus(*servos.values())
    for i, position in ((3, 166), (7, 2079), (4, 1023)):
        servos[i].set("PRESENT_POSITION", position)
    status = bytes.fromhex(FAST_STATUS.replace(" ", ""))
    page = bytes.fromhex(PROTOCOL_PAGE[10].replace(" ", ""))
    assert bus.feed(0, page) == [(990_000, status)]
    assert dx.fast_sync_status([(0, i, servos[i].read(132, 4)[1]) for i in (3, 7, 4)], 3, lambda i, b: b) == status

    run = b"\xff\xff\xfd\x7f"
    servos[7].set("PRESENT_POSITION", int.from_bytes(run, "little", signed=True))
    (_, raw), = bus.feed(0, page)
    assert run in raw and b"\xff\xff\xfd\xfd" not in raw and int.from_bytes(raw[5:7], "little") == len(raw) - 7
    assert all(ok for *_, ok in _blocks(raw, 4))
    servos[7].set("PRESENT_POSITION", 2079)

    servos[4].set("STATUS_RETURN_LEVEL", 0)
    for ids, sent in (((3, 9, 4), [3]), ((3, 7, 4), [3, 7]), ((9, 3), []), ((4, 3), [])):
        answers = bus.feed(0, _fast_sync_read(132, 4, ids))
        assert [i for _, raw in answers for _, i, _, _ in _blocks(raw, 4)] == sent, ids
        if answers:
            (t, raw), = answers
            assert int.from_bytes(raw[5:7], "little") == 1 + len(ids) * 8 and t == 170_000 + 500_000 + len(raw) * 10_000
    servos[4].set("STATUS_RETURN_LEVEL", 2)

    bus.corrupt.add((FAST_SYNC_READ, 7, bus.seen[(FAST_SYNC_READ, 7)] + 1))
    (_, raw), = bus.feed(0, page)
    assert [(i, v, ok) for _, i, v, ok in _blocks(raw, 4)] == [(3, 166, True), (7, 2079, False), (4, 1023, True)]
    bus.drop.add((FAST_SYNC_READ, 7, bus.seen[(FAST_SYNC_READ, 7)] + 1))
    (_, raw), = bus.feed(0, page)
    assert [i for _, i, _, _ in _blocks(raw, 4)] == [3]

    servos[7].supply(74)  # outside the XL330's limits: its Input Voltage Error latches
    (_, raw), = bus.feed(0, page)
    assert [(e, i, ok) for e, i, _, ok in _blocks(raw, 4)] == [(0, 3, True), (dx.ALERT, 7, True), (0, 4, True)]

    with pytest.raises(Refused, match="refuses with error 7"):
        bus.feed(0, _fast_sync_read(148, 2, (3, 7)))
    with pytest.raises(ValueError, match="not the broadcast ID"):
        bus.feed(0, dx.packet(3, FAST_SYNC_READ, bytes.fromhex("8400040003")))


def test_a_fast_sync_read_waits_only_for_the_first_listed_devices_return_delay():
    """The page's FAST SYNC READ with ID 3 at Return Delay 0, ID 7 at 200 µs and ID 4 at the factory 500 µs: the one
    status leaves after ID 3's delay alone (170 µs of instruction, 320 of status); with 7 listed first, after 7's; with
    4 first, after 4's."""
    bus = _bus(*(XL330M288(i, BAUD_RATE=3, RETURN_DELAY_TIME=rdt) for i, rdt in ((3, 0), (7, 100), (4, 250))))
    page = bytes.fromhex(PROTOCOL_PAGE[10].replace(" ", ""))
    assert [t for t, _ in bus.feed(0, page)] == [490_000]
    for ids, delay_ns in (((7, 3, 4), 200_000), ((4, 3, 7), 500_000)):
        assert [t for t, _ in bus.feed(0, _fast_sync_read(132, 4, ids))] == [170_000 + delay_ns + 320_000], ids


def test_reboot_answers_then_powers_up_and_hears_nothing_for_500_ms():
    """REBOOT's status (the page's) goes first: 100 µs of instruction, 500 µs of Return Delay, 110 µs of status. Then
    the servo is as at power-up (torque off, the RAM at its initial values, the EEPROM kept, a turn reset) and hears
    nothing, unicast or broadcast, until 500 ms after its status's last byte (assumed: robotd's REBOOT_SETTLE); with
    no status, 500 ms after the instruction's end; or until the bus's power comes on again, after which it hears at
    once (the module's text)."""
    servo, other = XL330M288(1, BAUD_RATE=3), XL330M288(2, BAUD_RATE=3)
    bus = _bus(servo, other)
    bus.feed(0, _sync_write(64, 1, {1: 1, 2: 1}))
    bus.feed(0, _write(1, 65, 1, n=1))
    resets = servo.turn_resets
    page = [bytes.fromhex(h.replace(" ", "")) for h in (PROTOCOL_PAGE[9], PROTOCOL_PAGE[5])]
    assert bus.feed(0, page[0]) == [(710_000, page[1])]
    assert (servo.torque, servo.value("LED"), servo.turn_resets) == (False, 0, resets + 1)
    assert servo.baud == 1_000_000 and other.torque
    back = 710_000 + dx.REBOOT_NS
    ping = dx.packet(1, PING)  # 10 bytes: it ends 100 µs after it begins
    assert bus.feed(back - 100_001, ping) == []
    bus.feed(back - 200_001, _sync_write(64, 1, {1: 1, 2: 0}))  # 18 bytes, ending 20 µs before
    bus.feed(back - 200_001, dx.packet(BROADCAST, WRITE, bytes([65, 0, 1])))  # 13 bytes
    assert (servo.torque, servo.value("LED"), other.torque, other.value("LED")) == (False, 0, False, 1)
    assert len(bus.feed(back - 100_000, ping)) == 1

    servo.set("STATUS_RETURN_LEVEL", 1)
    later = 10**9
    assert bus.feed(later, page[0]) == [] and servo.value("STATUS_RETURN_LEVEL") == 2  # RAM: its initial value
    back = later + 100_000 + dx.REBOOT_NS
    assert bus.feed(back - 100_001, ping) == [] and len(bus.feed(back - 100_000, ping)) == 1

    bus.feed(2 * later, page[0])  # a REBOOT, then the bus's power cycled within its 500 ms: a power-up hears at once
    bus.powered = False
    bus.powered = True
    assert len(bus.feed(2 * later + 1_000_000, ping)) == 1
    with pytest.raises(ValueError, match="REBOOT with parameters"):
        bus.feed(back, dx.packet(1, REBOOT, b"\x00"))


def test_the_wheels_physics_takes_the_turns_off_at_each_of_the_servos_turn_resets():
    """The XL430's physics (rtb/kits/xl430.py) writes Present Position multi-turn, less the whole turns the joint had
    at the servo's last turn reset: at power-up and a REBOOT the register comes within one turn of the joint's angle
    and counts on from there; without power nothing resets."""
    servo, wheel = XL430W250(1, BAUD_RATE=3), XL430(1)
    bus = _bus(servo)

    def present(turns: float, powered: bool = True) -> int:
        wheel.sense(servo, turns * 2 * math.pi, 0.0, 12.0, powered)
        return servo.value("PRESENT_POSITION")

    assert (present(2.25), present(5.25)) == (1024, 13312)
    bus.feed(10**9, dx.packet(1, REBOOT))
    assert (present(7.75), present(8.5)) == (3072, 6144)
    bus.powered = False
    assert present(9.75, powered=False) == 11264
    bus.powered = True
    assert present(9.75) == 3072


def test_the_xl330s_supply_outside_its_limits_shuts_it_down_until_a_reboot():
    """The XL330-M288's Min and Max Voltage Limits are 3.5 and 7.0 V, and its Shutdown (53) holds the Input Voltage
    bit: a supply outside them latches the Input Voltage Error in Hardware Error Status (every status's alert bit) and
    takes the torque off, and a Torque Enable write cannot bring it back, though the supply returns, until a REBOOT or
    power-up. With the bit out of Shutdown nothing happens (robotd's code over the e-Manual's text). The XL430's
    factory Shutdown (52) leaves the bit out: the Burger's wheels never shut down on their supply."""
    servo = XL330M288(1, BAUD_RATE=3)
    bus = _bus(servo, XL330M288(2, BAUD_RATE=3, SHUTDOWN=52))
    loose = bus.devices[1]
    assert (servo.value("MIN_VOLTAGE_LIMIT"), servo.value("MAX_VOLTAGE_LIMIT"), servo.value("SHUTDOWN")) == (35, 70, 53)
    now = 0
    for volts in (74, 30):
        now += 10**9
        bus.feed(now, _sync_write(64, 1, {1: 1, 2: 1}))
        servo.supply(50)
        loose.supply(volts)
        assert servo.torque and loose.torque and loose.value("HARDWARE_ERROR_STATUS") == 0
        servo.supply(volts)
        assert not servo.torque and servo.value("HARDWARE_ERROR_STATUS") == INPUT_VOLTAGE_ERROR
        servo.supply(50)
        (_, pong), = bus.feed(now, dx.packet(1, PING))
        (_, reply), = bus.feed(now, _write(1, 64, 1, n=1))
        assert (_error(pong), _error(reply), servo.torque) == (dx.ALERT, dx.ALERT, False)
        if volts == 74:
            bus.feed(now, dx.packet(1, REBOOT))
        else:
            bus.powered = False
            bus.powered = True
        assert servo.value("HARDWARE_ERROR_STATUS") == 0
        servo.supply(50)
        (_, reply), = bus.feed(now + 600_000_000, _write(1, 64, 1, n=1))
        assert _error(reply) == 0 and servo.torque
    wheels = burger()
    for volts in (0, 200):
        for wheel in wheels.devices:
            wheel.set("TORQUE_ENABLE", 1)
            wheel.sense(0, 0, 0, volts, 30)
            assert wheel.torque and wheel.value("HARDWARE_ERROR_STATUS") == 0


MODELS = [  # (class, model number, address 126, DynamixelSDK's table, Dynamixel2Arduino's model, ours only)
    (XL330M288, 1200, "PRESENT_CURRENT", "xl330_m288_fw52.model", "XL330_M288", {"PWM_SLOPE"}),
    (XL430W250, 1060, "PRESENT_LOAD", "xl430_w250.model", "XL430_W250", set()),
]


@pytest.mark.parametrize("cls, number, at_126, _sdk, _d2a, _ours", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_each_model_pings_its_number_and_holds_its_own_item_at_126(cls, number, at_126, _sdk, _d2a, _ours):
    """PING answers the model number (Dynamixel2Arduino's `actuator.h`, DynamixelSDK's `dynamixel.model`) and firmware
    46 (assumed); 126 is Present Current on the X330s, Present Load on the 430s; Goal Current, where there is one,
    starts at the Current Limit (assumed)."""
    bus = _bus(cls(1, BAUD_RATE=3))
    (_, pong), = bus.feed(0, dx.packet(1, PING))
    assert dx.decode(pong)[2] == bytes([0]) + number.to_bytes(2, "little") + bytes([46])
    servo = bus.devices[0]
    assert {item.addr: item.name for item in cls.TABLE}[126] == at_126
    if at_126 == "PRESENT_CURRENT":
        assert servo.value("GOAL_CURRENT") == servo.value("CURRENT_LIMIT") > 0
    else:
        assert "GOAL_CURRENT" not in servo.ITEMS and "CURRENT_LIMIT" not in servo.ITEMS


# -------------------------------------------------------------------------------------------- the control tables
def _sources():
    def read(name):
        return (ROBOTIS / name).read_text(encoding="utf-8")
    return read("turtlebot3.cpp"), read("control_table.hpp"), read("actuator.cpp")


def test_the_parser_reads_hand_picked_entries_of_each_form():
    sketch, node, d2a = _sources()
    fw, nd = firmware_items(sketch), node_items(node)
    assert len(fw) == 51 and len(nd) == 52
    assert fw["ADDR_CMD_VEL_LINEAR_X"] == (150, 4) and fw["ADDR_ILLUMINATION"] == (30, 2)
    assert fw["ADDR_HEARTBEAT"] == (19, 1) and fw["ADDR_PRESENT_CURRENT_L"] == (120, 4)
    assert nd["heartbeat"] == (19, 1) and nd["cmd_velocity_angular_z"] == (170, 4) and nd["micros"] == (14, 4)
    assert d2a_tables_for(d2a, "XL430_W250") == ("control_table_2_0", "xc430_xl430_control_table")
    rows = d2a_rows(d2a, "control_table_2_0")
    assert len(rows) == 48 and rows["GOAL_VELOCITY"] == (104, 4) and rows["PRESENT_TEMPERATURE"] == (146, 1)
    assert d2a_rows(d2a, "xc430_xl430_control_table") == {"PRESENT_LOAD": (126, 2)}
    assert d2a_tables_for(d2a, "XL330_M288") == ("control_table_2_0", "xmh430_xl330_control_table")
    models = sdk_models((ROBOTIS / "dynamixel.model").read_text(encoding="utf-8"))
    assert len(models) == 60 and models[1060] == "xl430_w250.model" and models[1200] == "xl330_m288.model"
    sdk = sdk_items((ROBOTIS / "xl330_m288_fw52.model").read_text(encoding="utf-8"))
    assert len(sdk) == 58 and sdk["Secondary(Shadow) ID"] == (12, 1) and sdk["PWM Slope"] == (62, 1)
    assert sdk["Indirect Data 1"] == (208, 1) and sdk["Present Current"] == (126, 2)


def test_the_opencr_sketchs_items_are_where_turtlebot3_node_reads_them():
    """By address and size, every item of the node's table against the items the Burger's sketch registers, with the
    differences declared. It reads the vendored copies (third_party/robotis/, at the pins its README names), so it
    checks those pins' sources, not what the images build: a new pin is checked once its copy replaces the old one
    (the design's §9, T3 and T4a)."""
    sketch, node, _ = _sources()
    fw = {addr: (name, size) for name, (addr, size) in firmware_items(sketch).items()}
    nd = {addr: (name, size) for name, (addr, size) in node_items(node).items()}
    # Dynamixel2Arduino's Slave serves 0 (model number), 6 (firmware version) and 7 (ID) itself; nothing serves 8
    # (baud_rate), which the node never reads
    assert {a: nd[a][0] for a in nd.keys() - fw.keys()} == {0: "model_number", 6: "firmware_version", 7: "id",
                                                            8: "baud_rate"}
    assert {a: fw[a][0] for a in fw.keys() - nd.keys()} == {15: "ADDR_CONNECT_ROS2", 16: "ADDR_CONNECT_MANIP",
                                                            148: "ADDR_MOTOR_CONNECT"}
    # the node's micros (14, 4 bytes) lies over the sketch's debug-mode and connection flags and is never used; its
    # illumination reads 4 bytes of the sketch's uint16_t
    assert {a: (fw[a], nd[a]) for a in fw.keys() & nd.keys() if fw[a][1] != nd[a][1]} == {
        14: (("ADDR_DEBUG_MODE", 1), ("micros", 4)), 30: (("ADDR_ILLUMINATION", 2), ("illumination", 4))}


@pytest.mark.parametrize("cls, _number, _126, _sdk, d2a_model, ours_only", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_each_models_map_is_dynamixel2arduinos(cls, _number, _126, _sdk, d2a_model, ours_only):
    """Every row Dynamixel2Arduino 0.6.2 has for the model is in its table at its address and size, but Bus Watchdog,
    1 byte in the e-Manual's table and 2 in the library's (no program here touches it). The e-Manual's Startup
    Configuration and Backup Ready, and the X330s' PWM Slope, are RTB's only."""
    _, _, d2a = _sources()
    common, model = d2a_tables_for(d2a, d2a_model)
    theirs = {**d2a_rows(d2a, common), **d2a_rows(d2a, model)}
    ours = {item.name: (item.addr, item.size) for item in cls.TABLE}
    assert theirs.keys() - ours.keys() == set()
    assert ours.keys() - theirs.keys() == {"STARTUP_CONFIGURATION", "BACKUP_READY"} | ours_only
    assert {k: (theirs[k], ours[k]) for k in theirs if theirs[k] != ours[k]} == {"BUS_WATCHDOG": ((98, 2), (98, 1))}


SDK_NAMES = {"Secondary(Shadow) ID": "SECONDARY_ID", "Protocol Type": "PROTOCOL_VERSION"}  # the rest: upper, "_"


@pytest.mark.parametrize("cls, number, _126, sdk_table, _d2a, _ours", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_each_models_map_is_dynamixel_sdks(cls, number, _126, sdk_table, _d2a, _ours):
    """DynamixelSDK 4.0.3 gives the model number this model's table (`dynamixel.model`), and every item of that table
    but the indirect ones is in ours at its address and size, under its name; the e-Manual's Startup Configuration and
    Backup Ready are RTB's only. The indirect items all lie in `NOT_MODELLED`, whose first area ends where Indirect
    Data 1 says (a byte of data for each two of address) and each area starts at one of them. The X330s, at firmware
    46, are read against the `_fw52` tables: 20 indirect entries."""
    models = sdk_models((ROBOTIS / "dynamixel.model").read_text(encoding="utf-8"))
    assert models[number] == sdk_table.replace("_fw52", "")
    theirs = sdk_items((ROBOTIS / sdk_table).read_text(encoding="utf-8"))
    indirect = {name: span for name, span in theirs.items() if name.startswith("Indirect")}
    named = {SDK_NAMES.get(name, name.upper().replace(" ", "_")): span for name, span in theirs.items()
             if name not in indirect}
    ours = {item.name: (item.addr, item.size) for item in cls.TABLE}
    assert named.keys() - ours.keys() == set()
    assert ours.keys() - named.keys() == {"STARTUP_CONFIGURATION", "BACKUP_READY"}
    assert {k: (named[k], ours[k]) for k in named if named[k] != ours[k]} == {}
    areas = [(first, end) for first, end, _ in cls.NOT_MODELLED]
    assert all(any(first <= a and a + n <= end for first, end in areas) for a, n in indirect.values()), indirect
    address, data = indirect["Indirect Address 1"][0], indirect["Indirect Data 1"][0]
    assert areas[0] == (address, data + (data - address) // 2)
    assert {first for first, _ in areas} <= {a for name, (a, _) in indirect.items() if "Address" in name}
