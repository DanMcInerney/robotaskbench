"""The Dynamixel protocol 2.0 bus (rtb/kits/dynamixel.py) and its X-series servos' registers (rtb/kits/xseries.py),
from the bytes that programs put on it. The expected bytes, times and tables are ROBOTIS's: its protocol page, packets
its own software built, and DynamixelSDK 4.0.3's tables (third_party/robotis/). Whole servos under the maker's client
are tests/test_xservo.py's."""

import math
import re
from pathlib import Path

import pytest

from rtb.hosts.links import Refused
from rtb.kits import dynamixel as dx
from rtb.kits.dynamixel import BROADCAST, FAST_SYNC_READ, PING, REBOOT, SYNC_READ, SYNC_WRITE, WRITE
from rtb.robots.turtlebot3.firmware import burger
from rtb.kits.xl430 import XL430
from rtb.kits.xseries import (INPUT_VOLTAGE_ERROR, XC430W240, XL330M288, XL430W250, XL430W250Full, XM430W350,
                              XM540W270)


ROBOTIS = Path(__file__).resolve().parents[1] / "third_party" / "robotis"

# The protocol 2.0 page's examples: PING, READ of Present Position, WRITE of Goal Position, SYNC READ of IDs 1 and 2 and
# the second's status, SYNC WRITE, REBOOT and FAST SYNC READ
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
# FAST SYNC READ's example status: Present Position of IDs 3, 7 and 4, one packet, a block a device
FAST_STATUS = "fffffd00 fe 1900 55 0003a6000000 8408 00071f080000 16ca 0004ff030000 d19e"

# turtlebot3_node 2.3.7's packets to the OpenCR, and a status with FF FF FD in its body that its DynamixelSDK accepted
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


def test_a_sync_reads_statuses_arrive_at_their_last_bytes_the_second_back_to_back():
    """At 1 Mbaud: 160 µs of instruction, ID 1's Return Delay (250, 500 µs) and 150 µs of status, then ID 2's at once. A
    status a fault withholds takes no time. An instruction split over two feeds ends at its last byte."""
    bus = burger()
    left, right = bus.devices
    left.sense(1000, 50, 10, 120, 35)
    right.sense(1000, 50, 10, 120, 35)
    tau = 5_000_000
    answers = bus.feed(tau, _sync_read(132, 4))
    assert [t - tau for t, _ in answers] == [810_000, 960_000]
    assert [dx.decode(r)[0] for _, r in answers] == [1, 2]
    assert [int.from_bytes(dx.decode(r)[2][1:], "little", signed=True) for _, r in answers] == [1000, -1000]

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
    """The factory's Velocity Limit is 265. The Burger's firmware asks for 266 at its top speed, in a SYNC WRITE, which
    gets no status: the wheels keep their last goal and the firmware is never told."""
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


def test_the_eeprom_locks_under_torque_power_resets_the_ram_and_the_status_level_decides_what_answers():
    """PING answers whatever the Status Return Level; reads get a status at 1 and 2, writes at 2 only."""
    bus = burger()
    left = bus.devices[0]

    def written(addr: int, value: int, n: int = 4) -> int:
        (_, reply), = bus.feed(0, _write(1, addr, value, n=n))
        return _error(reply)

    bus.powered = False
    assert bus.feed(0, dx.packet(1, PING)) == []
    bus.powered = True
    bus.feed(0, _sync_write(64, 1, {1: 1, 2: 1}))
    assert left.torque and written(9, 0, n=1) == dx.ACCESS and left.return_delay_ns == 500_000
    assert written(64, 0, n=1) == written(9, 10, n=1) == written(104, 200) == written(100, 300, n=2) == 0
    assert written(64, 1, n=1) == 0 and (left.value("GOAL_PWM"), left.goal_velocity) == (300, 200)
    bus.powered = False
    bus.powered = True
    assert not left.torque and (left.goal_velocity, left.value("GOAL_PWM")) == (0, 885)  # the PWM Limit's
    assert left.return_delay_ns == 20_000 and left.value("OPERATING_MODE") == 1

    assert (written(104, 7, n=2), written(132, 7)) == (dx.DATA_LENGTH, dx.ACCESS)
    for level, reads, writes in ((2, 1, 1), (1, 1, 0), (0, 0, 0)):
        bus.feed(0, _write(1, 68, level, n=1))
        led = level % 2
        answers = [len(bus.feed(0, p)) for p in (dx.packet(1, PING), _read(1, 65, 1), _write(1, 65, led, n=1))]
        assert answers == [1, reads, writes] and left.value("LED") == led, level
    assert bus.feed(0, dx.packet(3, PING)) == []  # no servo 3


def test_a_reserved_address_answers_access_error_7_with_no_data_read_or_written():
    """Also past the table's end. Items in a row with no gap between them are one write."""
    bus, goal = burger(), (50).to_bytes(4, "little")
    left = bus.devices[0]
    for addr, n in ((66, 2), (65, 2), (100, 4), (662, 4), (1000, 1)):
        (_, reply), = bus.feed(0, _read(1, addr, n))
        assert dx.decode(reply)[2] == bytes([dx.ACCESS]), (addr, n)
    for addr, data, error in ((65, b"\x01\x00\x00", dx.ACCESS), (102, bytes(2) + goal, dx.ACCESS),
                              (104, goal + (7).to_bytes(4, "little"), 0)):
        (_, reply), = bus.feed(0, dx.packet(1, WRITE, addr.to_bytes(2, "little") + data))
        assert _error(reply) == error and left.goal_velocity == (0 if error else 50), addr
    assert left.value("LED") == 0 and left.value("PROFILE_ACCELERATION") == 7


def test_what_the_emulator_does_not_model_is_refused_by_name():
    bus = burger()
    for dev_id, inst, name in ((1, 0x04, "REG WRITE"), (1, 0x10, "CLEAR"), (1, 0x92, "BULK READ"),
                               (1, 0x93, "BULK WRITE"), (1, 0x9A, "FAST BULK READ"),
                               (BROADCAST, PING, "broadcast PING"), (BROADCAST, REBOOT, "broadcast REBOOT")):
        with pytest.raises(Refused, match=name):
            bus.feed(0, dx.packet(dev_id, inst))
    for indirect in (_read(1, 168, 2), _read(1, 146, 30), dx.packet(1, WRITE, bytes([168, 0, 224, 0]))):
        with pytest.raises(Refused, match="Indirect Address and Data .* not modelled"):
            bus.feed(0, indirect)


def _bus(*devices) -> dx.DynamixelBus:
    """`devices` (each made at Baud Rate 3) on a bus at 1 Mbaud, powered (so their RAM is at its initial values)."""
    bus = dx.DynamixelBus(list(devices), baud=1_000_000)
    bus.powered = True
    return bus


def _fast_sync_read(addr: int, n: int, ids) -> bytes:
    return dx.packet(BROADCAST, FAST_SYNC_READ, addr.to_bytes(2, "little") + n.to_bytes(2, "little") + bytes(ids))


def _blocks(raw: bytes, n: int) -> list[tuple[int, int, int, bool]]:
    """A FAST SYNC READ status read as rustypot 1.8.0 reads one: after the 8-byte header, a block of `ERR ID DATA CRC` a
    device, each CRC over the packet up to it. (error, id, value, whether its CRC checks) a block."""
    assert raw[:5] == dx.HEADER + bytes([BROADCAST]) and raw[7] == dx.STATUS
    out, at = [], 8
    while at < len(raw):
        crc_at = at + 2 + n
        out.append((raw[at], raw[at + 1], int.from_bytes(raw[at + 2:crc_at], "little", signed=True),
                    dx.crc16(raw[:crc_at]) == int.from_bytes(raw[crc_at:crc_at + 2], "little")))
        at = crc_at + 2
    return out


def test_a_fast_sync_read_is_one_status_never_stuffed_cut_short_at_a_silent_device():
    """One packet stamped at its last byte: 170 µs of instruction, the first device's 500 µs Return Delay, 32 bytes. A
    silent device cuts it after the block before it, though LEN still counts every ID listed; a silent first device
    sends nothing (inferred). A corrupted block fails its own CRC only. Each block's error has its device's alert
    bit."""
    servos = {i: XL330M288(i, BAUD_RATE=3) for i in (3, 7, 4)}
    servos[7].set("RETURN_DELAY_TIME", 0)  # not the first listed: it changes nothing
    bus = _bus(*servos.values())
    for i, position in ((3, 166), (7, 2079), (4, 1023)):
        servos[i].set("PRESENT_POSITION", position)
    status = bytes.fromhex(FAST_STATUS.replace(" ", ""))
    page = bytes.fromhex(PROTOCOL_PAGE[10].replace(" ", ""))
    assert bus.feed(0, page) == [(990_000, status)]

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


def test_reboot_answers_then_powers_up_and_hears_nothing_for_500_ms():
    """The status goes first. Then the servo is as at power-up, and deaf until 500 ms after its status's last byte
    (assumed: robotd's REBOOT_SETTLE), or after the instruction's end with no status, or until power comes on again."""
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
    """Present Position is multi-turn, less the whole turns the joint had at power-up or the last REBOOT."""
    servo, wheel = XL430W250(1, BAUD_RATE=3), XL430(1, 0.001)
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


@pytest.mark.parametrize("volts, again", [(74, "a REBOOT"), (30, "power")])
def test_the_xl330s_supply_outside_its_limits_shuts_it_down_until_a_reboot(volts, again):
    """Its limits are 3.5 and 7.0 V, and its Shutdown (53) holds the Input Voltage bit: it latches its error and takes
    the torque off until a REBOOT or power-up. Without that bit, as the XL430's factory 52, nothing happens."""
    servo, loose = XL330M288(1, BAUD_RATE=3), XL330M288(2, BAUD_RATE=3, SHUTDOWN=52)
    bus = _bus(servo, loose)
    bus.feed(0, _sync_write(64, 1, {1: 1, 2: 1}))
    for each in (servo, loose):
        each.supply(50)
        assert each.torque
        each.supply(volts)
        each.supply(50)
    assert loose.torque and loose.value("HARDWARE_ERROR_STATUS") == 0
    assert not servo.torque and servo.value("HARDWARE_ERROR_STATUS") == INPUT_VOLTAGE_ERROR
    for asked in (dx.packet(1, PING), _write(1, 64, 1, n=1)):
        (_, reply), = bus.feed(0, asked)
        assert _error(reply) == dx.ALERT and not servo.torque
    if again == "power":
        bus.powered = False
        bus.powered = True
    else:
        bus.feed(0, dx.packet(1, REBOOT))
    (_, reply), = bus.feed(600_000_000, _write(1, 64, 1, n=1))
    assert _error(reply) == 0 and servo.torque


MODELS = [  # (class, model number, the item at address 126, DynamixelSDK's table)
    (XL330M288, 1200, "PRESENT_CURRENT", "xl330_m288_fw52.model"),
    (XL430W250, 1060, "PRESENT_LOAD", "xl430_w250.model"),
    (XL430W250Full, 1060, "PRESENT_LOAD", "xl430_w250.model"),
    (XC430W240, 1080, "PRESENT_LOAD", "xc430_w240.model"),
    (XM430W350, 1020, "PRESENT_CURRENT", "xm430_w350.model"),
    (XM540W270, 1120, "PRESENT_CURRENT", "xm540_w270.model"),
]


@pytest.mark.parametrize("cls, number, at_126, table", MODELS, ids=[m[0].__name__ for m in MODELS])
def test_each_models_number_and_registers_are_dynamixel_sdks(cls, number, at_126, table):
    """Every item of the maker's table is in ours at its address and size, but the indirect ones, which are refused by
    name. The e-Manual's Startup Configuration and Backup Ready are ours only. Firmware 46 is assumed."""
    (_, pong), = _bus(cls(1, BAUD_RATE=3)).feed(0, dx.packet(1, PING))
    assert dx.decode(pong)[2] == bytes([0]) + number.to_bytes(2, "little") + bytes([46])
    assert re.search(rf"^{number}\t{table.replace('_fw52', '')}\r?$", (ROBOTIS / "dynamixel.model").read_text(), re.M)
    rows = re.findall(r"^(\d+)\t(\d+)\t([^\t\r\n]+)", (ROBOTIS / table).read_text(encoding="utf-8"), re.M)
    theirs = {name: (int(addr), int(size)) for addr, size, name in rows}
    indirect = [theirs.pop(name) for name in list(theirs) if name.startswith("Indirect")]
    names = {"Secondary(Shadow) ID": "SECONDARY_ID", "Protocol Type": "PROTOCOL_VERSION"}
    named = {names.get(name, name.upper().replace(" ", "_")): at for name, at in theirs.items()}
    ours = {item.name: (item.addr, item.size) for item in cls.TABLE if not item.name.startswith("INDIRECT")}
    assert len(named) > 45 and ours == {**named, **{k: ours[k] for k in ("STARTUP_CONFIGURATION", "BACKUP_READY")}}
    assert {addr: name for name, (addr, _) in ours.items()}[126] == at_126
    assert all(any(first <= a and a + n <= end for first, end, _ in cls.NOT_MODELLED) for a, n in indirect)
