"""The Damiao bus the reBot B601-DM's follower drives (rtb/kits/damiao.py), and the devices process's side of it
(rtb/robots/b601/devices.py), against what motorbridge 0.5.6, the wheel LeRobot 0.7.0's `rebot` extra installs, sends:

- **motorbridge's own bytes:** what it wrote to the bridge's tty driving the follower's sequence on LeRobot's DM profile are `encode_tx`'s bytes for
  the same frames, and replayed into a bridge they leave each motor as the follower set it: the six joints in MIT with
  the profile's targets and gains (kd as motorbridge sends it, at most 5), the gripper in FORCE_POS at 900 degrees a
  second with 7 % of the 4310's torque; every frame answered but the three ensure_mode sends the gripper in modes not
  its own;
- **a motor's rules:** a frame of another mode ignored and unanswered; the registers the world models read and written,
  any other refused by name; the zero set only while the motor is disabled;
- **the bridge:** bytes before a frame's head skipped, a frame split across writes joined, its other commands refused;
  each answer stamped after its request's USB transfer, its bits on the bus at 1 Mbit/s (CRC-15/CAN's check value,
  the stuff bits counted), the motor's reply time, and the answer's bits and transfer back, a second frame waiting for
  the bus;
- **the devices process:** each motor's command whole in its register file of the tables, where the plant reads it,
  the plant's angle in every answer, and the bus's sample saying which motors are enabled and which have acted on a
  command of their mode since (`held`, which the kit's `booted` reads).
"""

import math
import struct
from dataclasses import astuple
from pathlib import Path

import pytest

from rtb.hosts.links import Accepted, Refusal, Refused, usb_ns
from rtb.hosts.realtime.tables import DEVICES, PLANT, Tables
from rtb.robots.b601 import devices as bd
from rtb.kits import damiao as dm
from rtb.robots.b601.body import KD, KD_MAX, KP, MOTORS
from rtb.robots.b601.motors import Law

pytestmark = pytest.mark.contract

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "motorbridge_b601.txt"
GOALS = (0.3, -0.5, -0.4, 0.2, 0.1, -0.1)  # the probe's targets for the six joints, rad (the fixture's text)
SPECIAL = b"\xff" * 7


def recorded() -> list[tuple[int, bytes]]:
    """motorbridge's reads of the tty: (ns, bytes)."""
    rows = [line.split() for line in FIXTURE.read_text().splitlines() if line and not line.startswith("#")]
    return [(int(t), bytes.fromhex(h)) for t, h in rows]


def arm() -> list[dm.Motor]:
    """The B601's seven motors, as LeRobot's DM profile adds them: ids 1-7, each answering on id + 0x10."""
    return [dm.Motor(i + 1, i + 0x11, MOTORS[n]) for i, n in enumerate(bd.NAMES)]


def sense(m: dm.Motor, p: float, v: float = 0.0, t: float = 0.0) -> None:
    """The plant's angle, speed and torque for motor `m`, raw (the zero not taken off)."""
    m.mem[dm.SENSED_AT:dm.SENSED_AT + dm.SENSED.size] = dm.SENSED.pack(p, v, t)


def register(motor_id: int, kind: int, rid: int, value: bytes = bytes(4)) -> bytes:
    return bytes([motor_id & 0xFF, motor_id >> 8, kind, rid]) + value


def test_motorbridges_own_bytes_are_ours_and_leave_each_motor_as_the_follower_set_it():
    frames = []
    for _, chunk in recorded():
        assert len(chunk) % dm.TX_LEN == 0
        for k in range(0, len(chunk), dm.TX_LEN):
            raw = chunk[k:k + dm.TX_LEN]
            fields = dm._TX.unpack(raw)
            can_id, dlc, data = fields[4], fields[6], fields[9][:fields[6]]
            assert dm.encode_tx(can_id, data) == raw, raw.hex()  # motorbridge's encoder's bytes, every one
            frames.append((can_id, data))
    motors, log = arm(), []
    bridge = dm.Bridge(motors, log=lambda way, t, can_id, data: log.append((way, can_id, bytes(data))))
    for t, chunk in recorded():
        bridge.command(t, chunk)
    answers = bridge.due(1 << 62)
    assert bridge.frames == len(frames) == 78 and len(answers) == 75
    asked = [(i, d) for (way, i, d), after in zip(log, log[1:] + [("h2m", 0, b"")]) if way == "h2m" and after[0] == "h2m"]
    assert asked == [(0x207, bytes(8)), (0x107, bytes(8)), (0x307, bytes(8))]  # ensure_mode's zeros for the gripper
    for (way, can_id, data), (_, raw) in zip([e for e in log if e[0] == "m2h"], answers):
        assert dm.decode_rx(raw) == (can_id, data)
    for i, (name, m) in enumerate(zip(bd.NAMES, motors)):
        s = m.state
        assert not s.enabled, name  # the last disable_all
        if name == "gripper":  # the MIT zero before its switch, FORCE_POS's zero after, and the three cycles
            assert (s.mode, s.count) == (dm.FORCE_POS, 5)
            assert s.force_pos == pytest.approx((-2.0, 15.70, 0.07 * dm.MAPPINGS["4310"][2]))
            continue
        pmax, vmax, tmax = dm.MAPPINGS[MOTORS[name]]
        p, v, kp, kd, t = s.mit
        assert (s.mode, s.count) == (dm.MIT, 3), name
        assert p == pytest.approx(GOALS[i], abs=2 * pmax / 65535)
        assert kp == pytest.approx(KP[name], abs=500 / 4095) and kd == pytest.approx(min(KD[name], KD_MAX), abs=5 / 4095)
        assert v == pytest.approx(0.0, abs=2 * vmax / 4095) and t == pytest.approx(0.0, abs=2 * tmax / 4095)
        mit = [d for c, d in frames if c == i + 1 and d[:7] != SPECIAL]  # its MIT frames, not enable or disable
        assert s.mit == pytest.approx(dm.decode_mit(mit[-1], pmax, vmax, tmax), rel=1e-6)  # its last, in f32


def test_a_motor_obeys_its_own_modes_frames_and_answers_each_with_its_feedback():
    m = dm.Motor(4, 0x14, "4310")
    mapping = dm.MAPPINGS["4310"]
    sense(m, 0.5, -1.0, 0.25)
    idbits, status, p, v, t = dm.decode_feedback(m.handle(4, SPECIAL + bytes([dm.ENABLE])), *mapping)
    assert (idbits, status) == (4, dm.ENABLED) and m.state.enabled
    assert (p, v, t) == pytest.approx((0.5, -1.0, 0.25), abs=2 * 30.0 / 4095)
    assert m.handle(0x104, struct.pack("<ff", 1.0, 2.0)) is None  # POS_VEL while in MIT: ignored, unanswered
    assert m.state.count == 0 and m.state.pos_vel == (0.0, 0.0)
    assert m.handle(4, dm.encode_mit(0.4, 0.0, 8.0, 1.0, 0.0, *mapping)) is not None and m.state.count == 1
    write = register(4, dm.WRITE, 10, struct.pack("<I", dm.POS_VEL))
    assert m.handle(dm.BROADCAST, write) == write and m.state.mode == dm.POS_VEL  # the write's answer: the value it took
    assert m.handle(4, dm.encode_mit(0.1, 0.0, 8.0, 1.0, 0.0, *mapping)) is None and m.state.count == 1
    assert m.handle(0x104, struct.pack("<ff", 1.0, 2.0)) is not None
    assert (m.state.pos_vel, m.state.count) == ((1.0, 2.0), 2)
    assert dm.Command.unpack(bytes(m.mem)) == m.state  # whole in the motor's file, where the plant reads it
    assert dm.decode_feedback(m.handle(4, SPECIAL + bytes([dm.DISABLE])), *mapping)[1] == dm.DISABLED
    assert m.handle(dm.BROADCAST, register(4, dm.REQUEST, 0))[0] == 0x04  # a feedback request, disabled: status 0


def test_the_registers_the_world_models_answer_and_any_other_is_refused_by_name():
    m = dm.Motor(2, 0x12, "4340P")
    sense(m, 0.75)
    value = lambda rid, kind="<I": struct.unpack(kind, m.handle(dm.BROADCAST, register(2, dm.READ, rid))[4:])[0]  # noqa: E731
    assert (value(7), value(8), value(9), value(10)) == (0x12, 2, 0, dm.MIT)
    assert (value(21, "<f"), value(22, "<f"), value(23, "<f")) == (12.5, 10.0, 28.0)
    assert value(80, "<f") == pytest.approx(0.75) and value(81, "<f") == pytest.approx(0.75)
    assert m.handle(dm.BROADCAST, register(2, dm.WRITE, 9, struct.pack("<I", 0))) is not None  # no timeout: modelled
    assert m.handle(dm.BROADCAST, bytes([2, 0, dm.STORE, 1, 0, 0, 0, 0])) is None  # nothing to keep
    pmax = register(2, dm.WRITE, 21, struct.pack("<f", 6.25))
    assert m.handle(dm.BROADCAST, pmax) == pmax and m.pmax == 6.25
    m.handle(2, dm.encode_mit(3.0, 0.0, 10.0, 1.0, 0.0, 6.25, 10.0, 28.0))  # decoded on the mapping now held
    assert m.state.mit[0] == pytest.approx(3.0, abs=2 * 12.5 / 65535)
    for frame, why in ((register(2, dm.READ, 0), "register 0 is not modelled"),
                       (register(2, dm.WRITE, 7, struct.pack("<I", 0x40)), "a write of register 7 .MST_ID."),
                       (register(2, dm.WRITE, 9, struct.pack("<I", 1000)), "TIMEOUT 1000"),
                       (register(2, dm.WRITE, 10, struct.pack("<I", 5)), "CTRL_MODE 5"),
                       (register(2, dm.WRITE, 23, struct.pack("<f", 0.0)), "register 23 set to 0.0"),
                       (register(2, dm.WRITE, 21, struct.pack("<f", math.nan)), "register 21 set to nan"),
                       (register(2, dm.WRITE, 22, struct.pack("<f", math.inf)), "register 22 set to inf"),
                       (register(2, dm.WRITE, 23, struct.pack("<f", 2e6)), "register 23 set to 2000000.0: .* at most 1e.06"),
                       (bytes([2, 0, 0x99, 0, 0, 0, 0, 0]), "kind 0x99, not modelled")):
        with pytest.raises(Refused, match=why):
            m.handle(dm.BROADCAST, frame)
    with pytest.raises(Refused, match="a frame of 4 bytes"):
        m.handle(2, b"\x00" * 4)


BAD = (math.nan, math.inf, -math.inf, 2e6, -3e38)


@pytest.mark.parametrize("mode, frames", [
    (dm.POS_VEL, [(0x101, struct.pack("<ff", p, v)) for x in BAD for p, v in ((x, 1.0), (1.0, x))]),
    (dm.VEL, [(0x201, struct.pack("<fI", x, 0)) for x in BAD]),
    (dm.FORCE_POS, [(0x301, struct.pack("<fHH", x, 100, 100)) for x in BAD])])
def test_a_number_no_motor_can_act_on_leaves_it_on_its_last_good_command_and_is_counted(mode, frames):
    """Each bad frame after a good one: the motor answers, its command and count stay as they were, and its law's torque
    is finite; then a good one moves it. Before, one NaN left the law's goal NaN until the motor was disabled."""
    good = {dm.POS_VEL: lambda x: (0x101, struct.pack("<ff", x, 2.0)), dm.VEL: lambda x: (0x201, struct.pack("<fI", x, 0)),
            dm.FORCE_POS: lambda x: (0x301, struct.pack("<fHH", x, 200, 5_000))}[mode]
    m, law = dm.Motor(1, 0x11, MOTORS[bd.NAMES[0]]), Law(bd.NAMES[0])
    m.handle(dm.BROADCAST, register(1, dm.WRITE, 10, struct.pack("<I", mode)))
    m.handle(1, SPECIAL + bytes([dm.ENABLE]))
    m.handle(*good(0.5))
    before = m.state
    for k, frame in enumerate(frames):
        assert m.handle(*frame) is not None and m.state == before and m.bad_commands == k + 1, frame
        torque = law.torque(dm.Command.unpack(bytes(m.mem)), 0.0, 0.0, 0.002)
        assert all(map(math.isfinite, astuple(torque))), (frame, torque)
    m.handle(*good(-0.5))
    goals = [law.torque(m.state, 0.0, 0.0, 0.002).ctrl for _ in range(20)]
    assert m.state.count == before.count + 1 and goals == sorted(goals, reverse=True) and goals[-1] < goals[0]


@pytest.mark.parametrize("between", [
    [(1, SPECIAL + bytes([dm.DISABLE])), (1, SPECIAL + bytes([dm.ENABLE]))],
    [(dm.BROADCAST, register(1, dm.WRITE, 10, struct.pack("<I", mode))) for mode in (dm.MIT, dm.POS_VEL)]],
    ids=["disabled and enabled", "another mode and back"])
def test_a_motors_own_loop_starts_again_from_its_angle_however_quickly_it_was_off_or_in_another_mode(between):
    """Both frames come between two physics steps, so each step reads the motor enabled in POS_VEL on the same command;
    what tells them apart is the state's epoch. Before, the goal ran on from where it had been. An enable of the enabled
    motor, and a write of the mode it is in, change nothing."""
    m, law = dm.Motor(1, 0x11, MOTORS[bd.NAMES[0]]), Law(bd.NAMES[0])
    m.handle(dm.BROADCAST, register(1, dm.WRITE, 10, struct.pack("<I", dm.POS_VEL)))
    m.handle(1, SPECIAL + bytes([dm.ENABLE]))
    m.handle(0x101, struct.pack("<ff", 1.0, 0.5))
    step = lambda: law.torque(dm.Command.unpack(bytes(m.mem)), 0.0, 0.0, 0.002).ctrl  # noqa: E731
    goals = [step() for _ in range(100)]  # the goal runs ahead of an angle that stays at 0
    assert goals[-1] == pytest.approx(0.1)
    m.handle(1, SPECIAL + bytes([dm.ENABLE]))
    m.handle(dm.BROADCAST, register(1, dm.WRITE, 10, struct.pack("<I", dm.POS_VEL)))
    assert step() == pytest.approx(0.101) and m.state.phase == dm.Following(dm.POS_VEL)
    for frame in between:
        m.handle(*frame)
    assert step() == pytest.approx(0.001) and m.state.phase == dm.Enabled(dm.POS_VEL)
    assert step() == pytest.approx(0.002)  # and it runs on from there


def test_the_zero_is_set_only_while_the_motor_is_disabled():
    m = dm.Motor(1, 0x11, "4340P")
    mapping = dm.MAPPINGS["4340P"]
    sense(m, 0.3)
    m.handle(1, SPECIAL + bytes([dm.ZERO]))
    assert m.zero == pytest.approx(0.3) and m.feedback()[0] == pytest.approx(0.0)
    m.handle(1, dm.encode_mit(0.1, 0.0, 45.0, 5.0, 0.0, *mapping))
    assert m.state.mit[0] == pytest.approx(0.4, abs=2 * 12.5 / 65535)  # the plant's goal is the raw angle
    m.handle(1, SPECIAL + bytes([dm.ENABLE]))
    sense(m, 0.5)
    m.handle(1, SPECIAL + bytes([dm.ZERO]))  # enabled: not taken
    assert m.zero == pytest.approx(0.3) and m.feedback()[0] == pytest.approx(0.2)
    assert dm.decode_feedback(m._status(), *mapping)[2] == pytest.approx(0.2, abs=2 * 12.5 / 65535)


def test_the_bridge_skips_bytes_before_a_head_joins_split_writes_and_refuses_what_it_does_not_model():
    bridge = dm.Bridge(arm())
    request = [dm.encode_tx(dm.BROADCAST, register(i, dm.REQUEST, 0)) for i in (1, 2, 3)]
    first = b"\x00\x55\xaa" + request[0]  # junk, with a head's first two bytes, before the head
    bridge.command(1_000, first[:5])
    bridge.command(2_000, first[5:7])  # the head split across writes
    bridge.command(3_000, first[7:])
    bridge.command(4_000, b"\x00" * 9 + b"\x55\xaa")  # no head in sight but its first two bytes, kept
    bridge.command(5_000, request[1][2:] + request[2])
    got = [dm.decode_rx(raw)[0] for _, raw in bridge.due(1 << 62)]
    assert bridge.frames == 3 and got == [0x11, 0x12, 0x13]
    frame = bytearray(request[0])
    for at, value, why in ((3, 0x04, "command 0x04 is not modelled"), (4, 2, "2 sends"), (12, 1, "id type 1"),
                           (17, 1, "frame type 1"), (18, 9, "length 9")):
        bad = bytearray(frame)
        bad[at] = value
        (refused,) = dm.Bridge(arm()).command(0, bytes(bad))
        assert why in refused.why


def test_a_disable_behind_a_refused_frame_in_one_write_still_disables_the_motor():
    motors = arm()
    bridge = dm.Bridge(motors)
    bridge.command(0, dm.encode_tx(3, SPECIAL + bytes([dm.ENABLE])))
    assert motors[2].state.enabled
    read = dm.encode_tx(dm.BROADCAST, register(3, dm.READ, 0))  # a register the world doesn't model
    assert bridge.command(1_000, read + dm.encode_tx(3, SPECIAL + bytes([dm.DISABLE]))) == [
        Refusal("motor 3: register 0 is not modelled (the module's text)"), Accepted()]
    assert not motors[2].state.enabled


def test_a_frames_bits_on_the_bus_count_its_crc_and_its_stuffing():
    nine = [(byte >> i) & 1 for byte in b"123456789" for i in range(7, -1, -1)]
    assert dm.crc15(nine) == 0x059E  # CRC-15/CAN's check value (the CRC catalogue's)
    # an empty frame on id 0: 44 bits, its first 34 all 0 (SOF, id, control, a CRC of 0) needing a stuff bit after each
    # five alike, six in all, and the 3-bit intermission
    assert dm.can_bits(0, b"") == 44 + 6 + 3
    for can_id, data in ((0x7FF, b"\xff" * 8), (0x1, bytes.fromhex("83117ff170fff7ff")), (0x11, bytes(8))):
        bits = dm.can_bits(can_id, data)
        assert 111 <= bits <= 111 + 24  # 108 bits and the intermission, and at most 24 stuff bits for eight bytes
        assert dm.can_ns(can_id, data) == bits * 1000  # at 1 Mbit/s


def test_an_answer_waits_for_its_frames_transfer_its_bits_on_the_bus_and_the_motors_reply():
    bridge = dm.Bridge(arm())
    ask = [register(1, dm.REQUEST, 0), register(2, dm.REQUEST, 0)]
    t0 = 1_000_000
    bridge.command(t0, dm.encode_tx(dm.BROADCAST, ask[0]) + dm.encode_tx(dm.BROADCAST, ask[1]))
    assert usb_ns(dm.TX_LEN) == 30_000 and usb_ns(dm.RX_LEN) == 20_667  # 12 Mbit/s and 10 us a packet (links.py)
    reply = [dm.encode_feedback(i, dm.DISABLED, 0.0, 0.0, 0.0, *dm.MAPPINGS["4340P"]) for i in (1, 2)]
    on_bus = t0 + 30_000 + dm.can_ns(dm.BROADCAST, ask[0])
    answered = on_bus + dm.REPLY_NS + dm.can_ns(0x11, reply[0])
    first = answered + 20_667
    # the second frame is through USB long before the bus is free of the first's answer, and waits for it
    second = answered + dm.can_ns(dm.BROADCAST, ask[1]) + dm.REPLY_NS + dm.can_ns(0x12, reply[1]) + 20_667
    assert bridge.next_ns() == first
    assert bridge.due(first - 1) == []
    assert [at for at, _ in bridge.due(first)] == [first] and bridge.next_ns() == second
    assert [dm.decode_rx(raw) for _, raw in bridge.due(second)] == [(0x12, reply[1])] and bridge.next_ns() is None


def test_the_devices_side_writes_each_command_whole_for_the_plant_and_marks_the_motors_held(tmp_path):
    layout = bd.layout()
    memory = bytearray(layout.size)
    devices = bd.Devices(Tables(layout, memory, DEVICES), records=True)
    plant = Tables(layout, memory, PLANT)
    files = {n: plant.registers(bd.motor_file(n)) for n in bd.NAMES}
    files["elbow_flex"][dm.SENSED_AT:dm.SENSED_AT + dm.SENSED.size] = dm.SENSED.pack(-0.25, 0.0, 0.0)
    clock = [0]

    def send(can_id: int, data: bytes) -> list[tuple[int, bytes]]:
        clock[0] += 1_000_000
        devices.bridge.command(clock[0], dm.encode_tx(can_id, data))
        return [dm.decode_rx(raw) for _, raw in devices.bridge.due(clock[0] + 999_999)]

    bus = plant.sample(bd.BUS)
    for i in range(1, 8):
        send(i, SPECIAL + bytes([dm.ENABLE]))
    assert bus.read() == (7, bd.ALL, 0, 0)  # enabled, and none has a command of its own yet
    for i, name in enumerate(bd.NAMES[:6]):
        send(i + 1, dm.encode_mit(0.1 * i, 0.0, KP[name], 1.0, 0.0, *dm.MAPPINGS[MOTORS[name]]))
    assert bus.read() == (13, bd.ALL, bd.ALL & ~(1 << 6), 0)  # the gripper, still in MIT, has none
    send(dm.BROADCAST, register(7, dm.WRITE, 10, struct.pack("<I", dm.FORCE_POS)))
    send(0x307, struct.pack("<fHH", -1.0, 1570, 700))
    assert bus.read() == (15, bd.ALL, bd.ALL, 0)
    send(0x307, struct.pack("<fHH", math.nan, 1570, 700))
    assert bus.read() == (16, bd.ALL, bd.ALL, 1)  # no motor can act on it: counted, for the kit's report
    for name in bd.NAMES:  # what the plant acts on: each command, whole
        assert dm.Command.unpack(files[name][0:dm.COMMAND.size]) == devices.motors[name].state
    assert dm.Command.unpack(files["gripper"][0:dm.COMMAND.size]).force_pos == pytest.approx((-1.0, 15.7, 0.7))
    ((can_id, data),) = send(dm.BROADCAST, register(3, dm.REQUEST, 0))
    assert can_id == 0x13 and dm.decode_feedback(data, *dm.MAPPINGS["4340P"])[2] == pytest.approx(-0.25, abs=4e-4)
    send(2, SPECIAL + bytes([dm.DISABLE]))
    assert bus.read() == (18, bd.ALL & ~0b10, bd.ALL & ~0b10, 1)  # disabled: neither enabled nor held
    assert devices.asked({"bus_log": str(tmp_path / "bus.log")}) == {"lines": 36}
    first = (tmp_path / "bus.log").read_text().splitlines()[0].split()
    assert first[1:] == ["h2m", "0x1", (SPECIAL + bytes([dm.ENABLE])).hex()]
