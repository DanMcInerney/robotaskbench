"""The Pupper v3's control boards, motors and body (rtb/robots/pupper/board.py).

- **The frame and the motors' law** (`contract`), against literal words worked by hand from `rt_spi.h` and `rt_spi.cpp`:
  the byte swap, the signs, the checksums, a bad command dropped, the reply from the state before the incoming command,
  the refusals by name.
- **The body** (`contract`, MuJoCo): the maker's model as the design runs it, the mount through the host's own correction,
  each motor on its own joint.
- **The camera** (`contract`; §7): a site on the body that weighs nothing, the sheet's camera against camera_ros's own
  parameters and the fisheye's focal length, RTB's node in `camera_node`'s place in the boot, started with the sheet's
  camera from the file the image holds, and the link's word of it. Its pictures in
  a stack are tests/test_pupper_login.py's camera episode.

The maker's driver (the pin's `rt_spi.cpp` and `rt_bno055.cpp`, unmodified) runs against these boards on the real-time
host (tests/test_realtime_pupper.py).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest

from rtb.hosts.links import SpiSettings, SpiTransfer
from rtb.robots.pupper import board as pupper_board
from rtb.robots.pupper.board import Board, Motor, Pupper, boards

REPO = Path(__file__).resolve().parents[1]
SETTINGS = SpiSettings(0, 8, 6_000_000)  # what rt_spi.cpp sets
MS = 1_000_000
G = 9.80665


# --------------------------------------------------------------------------------------------- the wire, by hand
def wire(*words: int) -> bytes:
    """32-bit words as the wire carries them: little-endian in the host's struct, then each 16-bit half's bytes swapped,
    so 0xAABBCCDD goes out CC DD AA BB."""
    return b"".join(bytes(((w >> 8) & 255, w & 255, (w >> 24) & 255, (w >> 16) & 255)) for w in words)


def command(*words: int, checksum: int | None = None) -> bytes:
    """A frame: the 32 words, and the XOR of them unless a wrong one is planted."""
    assert len(words) == 32
    total = 0
    for w in words:
        total ^= w
    return wire(*words, total if checksum is None else checksum)


# IEEE 754 single precision, by hand
ONE, HALF, QUARTER, EIGHTH, SIXTEENTH = 0x3F800000, 0x3F000000, 0x3E800000, 0x3E000000, 0x3D800000
THREE_QUARTERS, TWO, THREE, FOUR, FIVE, SEVEN = 0x3F400000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40E00000
NEGATIVE = 0x80000000  # the sign bit


def neg(word: int) -> int:
    return word ^ NEGATIVE


# Leg 0 and leg 1 of each row: abad, hip, knee
GAINS_AND_TARGETS = (
    HALF, neg(HALF), ONE, neg(ONE), TWO, neg(TWO),  # q_des
    QUARTER, neg(QUARTER), HALF, neg(HALF), ONE, neg(ONE),  # qd_des
    FIVE, SEVEN, TWO, THREE, HALF, QUARTER,  # kp
    QUARTER, HALF, ONE, EIGHTH, SIXTEENTH, THREE_QUARTERS,  # kd
    HALF, neg(HALF), QUARTER, neg(QUARTER), ONE, neg(ONE))  # tau_ff
ENABLED = (1, 1)
FRAME = command(*GAINS_AND_TARGETS, *ENABLED)
# The joints: θ0 0.25 each, θ 0.1 and θ̇ -0.2, and with the wire's signs undone (τ = kp (θ0 - q_des - θ) + kd (-qd_des - θ̇)
# - tau_ff, clipped at 3):
# leg 0 abad: 5 (0.25 - 0.5 - 0.1) + 0.25 (-0.25 + 0.2) - 0.5 = -2.2625
# leg 1 abad: 7 (0.25 + 0.5 - 0.1) + 0.5 (0.25 + 0.2) + 0.5 = 5.275, clipped
# leg 0 hip: 2 (0.25 - 1 - 0.1) + 1 (-0.5 + 0.2) - 0.25 = -2.25
# leg 1 hip: 3 (0.25 + 1 - 0.1) + 0.125 (0.5 + 0.2) + 0.25 = 3.7875, clipped
# leg 0 knee: 0.5 (0.25 - 2 - 0.1) + 0.0625 (-1 + 0.2) - 1 = -1.975
# leg 1 knee: 0.25 (0.25 + 2 - 0.1) + 0.75 (1 + 0.2) + 1 = 2.4375
TORQUES = {"leg_front_l_1": -2.2625, "leg_front_r_1": 3.0, "leg_front_l_2": -2.25, "leg_front_r_2": 3.0,
           "leg_front_l_3": -1.975, "leg_front_r_3": 2.4375}
STILL = {j: (0.1, -0.2) for j in TORQUES}


def still(joint: str) -> tuple[float, float]:
    return STILL[joint]


def board0(state=still, theta0: float = 0.25) -> Board:
    board = boards(state)[0]
    for leg in board.motors:
        for m in leg:
            m.theta0 = theta0
    return board


def frame(data: bytes, **fields) -> list[SpiTransfer]:
    return [SpiTransfer(**{"tx": data, "has_tx": True, "wants_rx": True, "speed_hz": 0, "bits_per_word": 8,
                           "delay_usecs": 0, "cs_change": 0, "word_delay_usecs": 0, **fields})]


def torques(board: Board) -> dict[str, float]:
    return {m.joint: m.torque(*STILL[m.joint]) for leg in board.motors for m in leg}


# --------------------------------------------------------------------------------------------- the frame
@pytest.mark.contract
def test_a_word_goes_on_the_wire_as_the_makers_flip_of_each_16_bit_half():
    """The hand-worked helper itself, on rt_spi.cpp's own rule: `(w >> 8) + ((w & 0xff) << 8)` on each uint16 of the little
    -endian struct. -0.1f is 0xBDCCCCCD."""
    assert wire(0xBDCCCCCD).hex() == "cccdbdcc"
    assert pupper_board.swap16(struct.pack("<f", -0.1)) == wire(0xBDCCCCCD)


@pytest.mark.contract
def test_the_boards_carry_the_legs_of_their_can_channels_as_abad_hip_knee():
    """components.xacro: `can_channel` 1 is front left, 2 front right, 3 back left, 4 back right; the host's index is the
    channel less 1 and each board carries two."""
    b0, b1 = boards(still)
    assert [[m.joint for m in leg] for leg in b0.motors] == [
        ["leg_front_l_1", "leg_front_l_2", "leg_front_l_3"], ["leg_front_r_1", "leg_front_r_2", "leg_front_r_3"]]
    assert [[m.joint for m in leg] for leg in b1.motors] == [
        ["leg_back_l_1", "leg_back_l_2", "leg_back_l_3"], ["leg_back_r_1", "leg_back_r_2", "leg_back_r_3"]]


@pytest.mark.contract
def test_a_command_is_undone_from_the_wires_signs_into_the_trainings_law_clipped_at_3_nm():
    board = board0()
    board.message(5 * MS, SETTINGS, frame(FRAME))
    board.apply(5 * MS)
    assert torques(board) == pytest.approx(TORQUES, abs=1e-6)


@pytest.mark.contract
def test_the_reply_is_the_motors_state_on_the_wires_signs_in_60_bytes_with_flags_0_and_a_good_checksum():
    """θ0 0.25. Position -(θ - θ0) and velocity -θ̇, abad, hip, knee, leg 0 then leg 1; XOR by hand: 0x80800000."""
    state = {"leg_front_l_1": (1.25, -0.5), "leg_front_r_1": (0.75, 0.25), "leg_front_l_2": (-0.75, 2.0),
             "leg_front_r_2": (0.5, -1.0), "leg_front_l_3": (2.25, -0.25), "leg_front_r_3": (0.0, 0.5)}
    board = board0(state.__getitem__)
    (rx,) = board.message(5 * MS, SETTINGS, frame(FRAME))
    assert rx.hex() == ("0000bf80" "0000bf00" "00003f80" "0000be80" "0000c000" "00003e80"  # q
                        "00003f00" "0000be80" "0000c000" "00003f80" "00003e80" "0000bf00"  # qd
                        "00000000" "00000000" "00008080") + "00" * 72


@pytest.mark.contract
def test_a_command_is_in_force_from_the_transfers_end_and_the_reply_built_before_it_applies():
    """The reply at 5 ms is the state with the old command in force, and a substep before the frame's end still runs on
    the old command."""
    board = board0()
    assert not any(torques(board).values())
    board.message(5 * MS, SETTINGS, frame(FRAME))
    assert not any(torques(board).values()), "in force before a substep reached it"
    board.apply(5 * MS - 1)
    assert not any(torques(board).values()), "in force before the transfer's end"
    board.apply(5 * MS)
    assert torques(board) == pytest.approx(TORQUES, abs=1e-6)


@pytest.mark.contract
def test_a_bad_checksum_is_dropped_the_last_good_command_holds_and_the_reply_still_goes_out():
    board = board0()
    board.message(5 * MS, SETTINGS, frame(FRAME))
    board.apply(5 * MS)
    other = (0,) * 30 + (0, 0)
    (rx,) = board.message(7 * MS, SETTINGS, frame(command(*other, checksum=1)))
    board.apply(7 * MS)
    assert board.bad_checksums == 1 and len(board.frames) == 2
    assert torques(board) == pytest.approx(TORQUES, abs=1e-6)
    assert rx[:4] == wire(0x3E19999A), "the reply's first word: -(0.1 - 0.25) is 0.15, 0x3E19999A"
    # silence: nothing arrives, and the last command holds
    board.apply(900 * MS)
    assert torques(board) == pytest.approx(TORQUES, abs=1e-6)


@pytest.mark.contract
def test_power_on_is_no_torque_flags_are_per_leg_and_flags_0_takes_the_torque_off_again():
    board = board0()
    board.message(5 * MS, SETTINGS, frame(command(*GAINS_AND_TARGETS, 1, 0)))
    board.apply(5 * MS)
    got = torques(board)
    assert got["leg_front_l_1"] == pytest.approx(TORQUES["leg_front_l_1"], abs=1e-6)
    assert got["leg_front_r_1"] == got["leg_front_r_2"] == got["leg_front_r_3"] == 0.0
    board.message(7 * MS, SETTINGS, frame(command(*GAINS_AND_TARGETS, 0, 0)))
    board.apply(7 * MS)
    assert not any(torques(board).values())


@pytest.mark.contract
def test_the_law_clips_at_3_nm_either_way():
    for theta, omega, clipped in [(-100.0, 0.0, 3.0), (100.0, 0.0, -3.0), (0.0, -100.0, 3.0), (0.0, 100.0, -3.0)]:
        assert Motor("j", enabled=True, kp=5.0, kd=0.25).torque(theta, omega) == clipped, (theta, omega)


@pytest.mark.contract
def test_a_command_that_is_not_a_number_ends_the_episode_by_name_where_mujoco_would_quietly_reset():
    for field in ["q_des", "qd_des", "kp", "kd", "tau_ff"]:
        m = Motor("leg_front_l_1", enabled=True, **{"kp": 5.0, "kd": 0.25, field: math.nan})
        with pytest.raises(ValueError, match="leg_front_l_1: a torque of nan"):
            m.torque(0.0, 0.0)


@pytest.mark.contract
def test_a_motors_command_that_is_no_number_leaves_it_on_its_last_good_one_counted_and_the_others_take_theirs():
    for row, name in enumerate(["q_des", "qd_des", "kp", "kd", "tau_ff"]):
        board = board0()
        board.message(5 * MS, SETTINGS, frame(FRAME))
        board.apply(5 * MS)
        words = list(GAINS_AND_TARGETS)
        words[row * 6] = 0x7FC00000  # a quiet NaN, in leg 0's abad
        words[29] = neg(HALF)  # leg 1's knee, a new tau_ff: 0.25 (0.25 + 2 - 0.1) + 0.75 (1 + 0.2) + 0.5 = 1.9375
        board.message(7 * MS, SETTINGS, frame(command(*words, *ENABLED)))
        board.apply(7 * MS)
        assert board.bad_commands == 1 and board.bad_checksums == 0, name
        assert torques(board) == pytest.approx({**TORQUES, "leg_front_r_3": 1.9375}, abs=1e-6), name


@pytest.mark.contract
@pytest.mark.parametrize("settings, transfers, words", [
    (SpiSettings(1, 8, 6_000_000), frame(FRAME), "SPI mode 1"),
    (SpiSettings(8, 8, 6_000_000), frame(FRAME), "SPI mode 8"),  # SPI_LSB_FIRST
    (SpiSettings(0, 16, 6_000_000), frame(FRAME), "16-bit words"),
    (SETTINGS, frame(FRAME) * 2, "a message of 2 transfers"),
    (SETTINGS, frame(FRAME[:130]), "a transfer of 130 bytes"),
    (SETTINGS, frame(FRAME, bits_per_word=16), "a transfer of 16-bit words"),
    (SETTINGS, frame(FRAME, cs_change=1), "cs_change 1"),
    (SETTINGS, frame(FRAME, speed_hz=1_000_000), "at 1000000 Hz"),
    (SETTINGS, frame(FRAME, delay_usecs=5), "delay_usecs 5"),
    (SETTINGS, frame(FRAME, word_delay_usecs=5), "word_delay_usecs 5"),
    (SETTINGS, frame(FRAME, has_tx=False), "has_tx False"),
    (SETTINGS, frame(FRAME, wants_rx=False), "wants_rx False"),
    (SpiSettings(0, 8, 8_000_000), frame(FRAME), "at 8000000 Hz"),
    (SETTINGS, frame(command(*GAINS_AND_TARGETS, 3, 1)), "leg 0: flags 0x3"),
    (SETTINGS, frame(command(*GAINS_AND_TARGETS, 1, 2)), "leg 1: flags 0x2"),
])
def test_what_no_maker_code_sends_is_refused_by_name(settings, transfers, words):
    board = board0()
    with pytest.raises(NotImplementedError, match=f"board 0.*{words}"):
        board.message(5 * MS, settings, transfers)


@pytest.mark.contract
def test_a_speed_of_0_on_the_transfer_is_the_devices_as_the_maker_sends_it():
    assert board0().message(5 * MS, SETTINGS, frame(FRAME))


@pytest.mark.contract
def test_two_chip_selects_in_flight_at_once_end_the_episode_by_name_and_one_after_the_other_do_not():
    b0, b1 = (b for b in boards(lambda joint: (0.0, 0.0)))
    b0.message(5 * MS, SETTINGS, frame(FRAME))
    b1.message(5 * MS + 186_000, SETTINGS, frame(FRAME))  # as rt_spi.cpp's loop: board 1 begins as board 0 ends
    with pytest.raises(NotImplementedError, match="two chip selects were in flight at once"):
        b0.message(5 * MS + 186_000 + 185_999, SETTINGS, frame(FRAME))


@pytest.mark.contract
def test_the_kits_frame_time_is_what_the_link_charges():
    """132 bytes at 6 MHz and a transfer's 10 µs: the check above is against the link's own rule."""
    assert pupper_board.FRAME_NS == 186_000
    from rtb.hosts.links import SPI_TRANSFER_NS
    assert -(-132 * 8 * 1_000_000_000 // 6_000_000) + SPI_TRANSFER_NS == pupper_board.FRAME_NS


# --------------------------------------------------------------------------------------------- the body
@pytest.fixture(scope="module")
def pupper() -> Pupper:
    return Pupper()


def qmul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def conj(q):
    return (q[0], -q[1], -q[2], -q[3])


def rotate(q, v):
    """v in the frame q rotates into."""
    return qmul(qmul(q, (0.0, *v)), conj(q))[1:]


Q_OFF = (math.cos(-2.35619 / 2), 0.0, math.sin(-2.35619 / 2), 0.0)  # tf2's setRPY(0, -2.35619, 0)


def same_rotation(a, b, tol=1e-9) -> bool:
    return abs(abs(sum(x * y for x, y in zip(a, b))) - 1.0) < tol


@pytest.mark.contract
def test_the_model_is_the_makers_with_the_trainings_joints_and_rtbs_substep(pupper):
    """Figures measured from the maker's two models then: 12 hinges limited at the URDF's ranges,
    3.170 kg, armature 0.0016, damping 0.01, frictionloss 0.125; the file's elliptic cone and impratio 100."""
    m = pupper.model
    assert sum(m.body_mass) == pytest.approx(3.170, abs=1e-6)
    assert m.opt.timestep == 0.0005 and m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and m.opt.impratio == 100.0
    assert m.nu == 12 and all(m.actuator_forcerange[a].tolist() == [-3.0, 3.0] for a in range(m.nu))
    for name in {x.joint for x in pupper.motors}:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        d = m.jnt_dofadr[jid]
        assert (m.dof_armature[d], m.dof_damping[d], m.dof_frictionloss[d]) == (0.0016, 0.01, 0.125), name
        assert m.jnt_limited[jid], name
    r1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "leg_front_r_1")
    assert m.jnt_range[r1].tolist() == [-1.22, 2.51]


@pytest.mark.contract
def test_the_model_here_is_the_robots_pin():
    pins = (REPO / "docker" / "pupper" / "pins.txt").read_text(encoding="utf-8").splitlines()
    (row,) = [line.split() for line in pins if line.startswith("monorepo ")]
    assert pupper_board.MODEL_COMMIT == row[2], "docker/pupper/pins.txt's monorepo row moved: bring the model to it"


@pytest.mark.contract
def test_power_on_settles_unpowered_and_each_motor_reads_zero_there_from_its_resting_pose():
    """§3.3. The keyframe holds every joint at 0 at z 0.28: it falls, the knees fold, and the wire reads 0 at the resting
    pose. Nothing is enabled, so 100 ms more changes the pose only as settling does."""
    p = Pupper()
    assert p.data.qpos[2] < 0.15, "it did not fall from the keyframe's 0.28 m"
    assert max(abs(m.theta0) for m in p.motors) > 0.3, "every joint still at the keyframe's 0"
    for board in p.boards:
        (rx,) = board.message(board.index * pupper_board.FRAME_NS, SETTINGS, frame(bytes(132)))
        words = struct.unpack("<15I", pupper_board.swap16(rx[:60]))
        floats = struct.unpack("<12f", struct.pack("<12I", *words[:12]))
        assert max(abs(v) for v in floats[:6]) < 1e-6, floats
        assert max(abs(v) for v in floats[6:]) < 0.05, floats
    assert all(a == 0.0 for a in p.data.ctrl)


@pytest.mark.contract
def test_through_the_hosts_own_correction_the_controllers_see_the_bodys_orientation_rate_and_gravity():
    """The hardware interface reads `q_chip ⊗ q_off⁻¹`, `R(q_off) ω_chip` and `R(q_off) a_chip` (read). So with the body at
    an orientation and a spin the test plants, those of the chip's `Truth` are what the plant says, and at rest the chip
    feels gravity's reaction, 1 g up the world's z, which in the chip's axes at the resting pose is (6.94, 0, -6.94)."""
    p = Pupper()
    q_rest = p.sense(0)
    tilt_free = rotate(conj(tuple(p.data.qpos[3:7])), (0.0, 0.0, G))
    assert rotate(conj(Q_OFF), tilt_free) == pytest.approx(q_rest.specific_force, abs=0.2)
    assert q_rest.specific_force == pytest.approx((6.93, 0.0, -6.93), abs=0.1)
    assert same_rotation(qmul(q_rest.orientation, conj(Q_OFF)), tuple(p.data.qpos[3:7]))

    planted = (0.8, 0.2, -0.4, math.sqrt(1.0 - 0.64 - 0.04 - 0.16))
    p.data.qpos[3:7] = planted
    p.data.qvel[3:6] = (0.3, -0.5, 0.7)  # a free joint's angular velocity is in its body's frame
    mujoco.mj_forward(p.model, p.data)
    t = p._sensed()
    assert same_rotation(qmul(t.orientation, conj(Q_OFF)), planted)
    assert rotate(Q_OFF, t.rate) == pytest.approx((0.3, -0.5, 0.7), abs=1e-9)


@pytest.mark.contract
def test_the_hubs_sense_is_each_steps_start_the_same_whenever_asked_and_refuses_what_it_does_not_hold():
    p = Pupper(t0_ns=7 * MS)
    start = p.sense(7 * MS)
    assert p.sense(7 * MS + 999_999) == start
    with pytest.raises(RuntimeError, match="the hub asked for its sensors at 8000000 ns"):
        p.sense(8 * MS)
    with pytest.raises(RuntimeError, match="the hub asked for its sensors"):
        p.sense(7 * MS - 1)
    p.data.qvel[3] = 1.0  # a spin about x, so every step's truth differs
    held = {}
    for k in range(1100):
        t = (7 + k) * MS
        p.advance(t)
        qpos, qvel = p.data.qpos.copy(), p.data.qvel.copy()
        held[t + MS] = p.sense(t + MS + 500_000)
        assert same_rotation(qmul(held[t + MS].orientation, conj(Q_OFF)), tuple(qpos[3:7])), k
        assert rotate(Q_OFF, held[t + MS].rate) == pytest.approx(tuple(qvel[3:6]), abs=1e-9), k
        if k >= 200:
            assert p.sense(t + MS - 160 * MS) == held[t + MS - 160 * MS], "the hub's oldest asks: 16 reports back"
    assert p.sense(7 * MS + 1100 * MS) == held[7 * MS + 1100 * MS]
    oldest = 7 * MS + 1100 * MS - 999 * MS
    assert p.sense(oldest) == held[oldest]
    with pytest.raises(RuntimeError, match="the hub asked for its sensors"):
        p.sense(oldest - MS)


@pytest.mark.contract
@pytest.mark.parametrize("board, leg, kind", [(b, leg, k) for b in (0, 1) for leg in (0, 1) for k in (0, 1, 2)])
def test_a_command_moves_its_own_joint_and_the_wires_sign_is_the_joints_negated(board, leg, kind):
    """A frame commanding only this motor 0.2 rad from its zero, the way its range has room (the wire's q_des -0.2 going up),
    with the robot falling freely, so no weight is on the leg: 300 ms later, 6 of the gains' time constants (kd / kp), its
    own joint has gone there, short by at most what the joint's friction holds against the gain (0.125 / 5 rad), and the
    board reports it, negated. No other motor of the board has any torque."""
    p = Pupper()
    p.data.qpos[2] = 2.0
    b = p.boards[board]
    m = b.motors[leg][kind]
    joint = mujoco.mj_name2id(p.model, mujoco.mjtObj.mjOBJ_JOINT, m.joint)
    low, high = p.model.jnt_range[joint]
    up = 1.0 if high - m.theta0 > m.theta0 - low else -1.0  # the way it has room
    words = [0] * 32
    at = kind * 2 + leg
    words[at] = struct.unpack("<I", struct.pack("<f", -0.2 * up))[0]
    words[12 + at] = FIVE
    words[18 + at] = QUARTER
    words[30], words[31] = 1, 1
    t = 0
    b.message(t, SETTINGS, frame(command(*words)))
    for _ in range(300):
        p.advance(t)
        t += MS
    theta, _ = p.joint(m.joint)
    assert 0.2 - 0.025 - 0.005 < (theta - m.theta0) * up < 0.2 + 0.005, m.joint
    (rx,) = b.message(t, SETTINGS, frame(command(*words)))
    reported = struct.unpack("<12f", pupper_board.swap16(rx[:48]))
    assert reported[at] == pytest.approx(-(theta - m.theta0), abs=1e-6)
    for other in b.motors[leg] + b.motors[1 - leg]:
        if other is not m:
            assert other.torque(*p.joint(other.joint)) == pytest.approx(0.0, abs=1e-9), other.joint


@pytest.mark.contract
def test_a_command_arriving_in_a_steps_second_half_waits_for_the_next_steps_first_substep():
    """The clock's turns over [t, t + 1 ms) come before that step's physics: it must not act before it arrived."""
    words = [0] * 32
    words[12] = FIVE  # leg 0's abad, its gain alone
    words[0] = struct.unpack("<I", struct.pack("<f", -0.5))[0]
    words[30] = 1
    active = lambda p: p.data.ctrl[p._drive[0][3]] != 0.0  # noqa: E731
    p = Pupper()
    p.boards[0].message(400_000, SETTINGS, frame(command(*words)))
    p.advance(0)
    assert active(p), "at 0.4 ms: the step's second substep, at 0.5 ms, runs on it"
    p = Pupper()
    p.boards[0].message(700_000, SETTINGS, frame(command(*words)))
    p.advance(0)
    assert not active(p), "at 0.7 ms: both substeps of the step began before it arrived"
    p.advance(MS)
    assert active(p)


@pytest.mark.contract
def test_two_robots_powered_on_alike_run_alike():
    a, b = Pupper(), Pupper()
    for p in (a, b):
        p.boards[0].message(0, SETTINGS, frame(FRAME))
        for k in range(50):
            p.advance(k * MS)
    assert a.data.qpos.tolist() == b.data.qpos.tolist() and a.sense(50 * MS) == b.sense(50 * MS)


@pytest.mark.contract
def test_the_hub_draws_its_errors_from_the_robots_stream():
    stream = np.random.default_rng(3)
    assert Pupper(noise=stream).hub.noise is stream and Pupper().hub.noise is None


# --------------------------------------------------------------------------------------------- the body in a case
class PacedHost:
    """The kit's host, with no wall to wait on: an episode's steps run at once."""

    t0 = 0

    def advance(self, t_ns: int) -> None:
        pass


@pytest.mark.contract
@pytest.mark.parametrize("at_s", [0.0, 100.0, 168.0, 900.0])
def test_the_hubs_truth_is_written_each_millisecond_however_long_the_episode(at_s):
    """MuJoCo's clock is a float sum of the 0.5 ms substeps, which is half a nanosecond short of a whole millisecond from
    167.293 s on. Before, the truth was written where that clock, rounded, was a whole millisecond, so it was never
    written again until 1,123 s, and the hub's reports were fresh noise on one old sample (the architecture review of
    30 November 2026). The spin is set before each substep here, and what the hub is given is the spin at each even
    one, at the episode's start and from where that sum has drifted."""
    from rtb.hosts.realtime.kit import Episode
    from rtb.robots.pupper import kit as pupper
    from rtb.robots.pupper import devices as pd

    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    kit = pupper.Kit()
    kit.build(spec, "robot/", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    kit.bind(model, data, "robot/", np.random.default_rng(0))
    try:
        step = round(at_s * 2000)
        data.time = float(np.add.accumulate(np.full(step + 1, model.opt.timestep))[-2]) if step else 0.0
        kit.phase = Episode(PacedHost(), 5_000_000_000)
        rates = []
        for k in range(6):
            data.qvel[3:6] = 0.0, 0.0, 1.0 + k  # the trunk's spin, upright on the floor
            kit.control(float(data.time))
            *_, wx, _, wz, _, _, _ = kit.tables.sample(pd.IMU).read()
            rates.append(math.hypot(wx, wz))
            data.time += model.opt.timestep
        assert rates == pytest.approx([1.0, 1.0, 3.0, 3.0, 5.0, 5.0], abs=0.1), rates
    finally:
        kit.phase = type(kit).phase
        kit.close()


# --------------------------------------------------------------------------------------------- the camera
# What the robot's camera is: the maker's own calibration's focal length, in pixels
FISHEYE_FOCAL_PX = 228.81
FRONT_FACE_X = 0.151  # the body mesh's foremost point in base_link's frame, measured below


def launch_camera() -> dict:
    """camera_ros's parameters, as the maker's launch gives them (the checked-in launch table's)."""
    import json

    import yaml

    launch = REPO / "docker" / "pupper" / "launch"
    table = json.loads((launch / "launch.json").read_text(encoding="utf-8"))
    row = next(p for p in table["processes"] if p["name"] == "camera_node-14")
    params = yaml.safe_load((launch / "params" / Path(row["cmd"][-1]).name).read_text(encoding="utf-8"))
    return params["camera"]["ros__parameters"]


@pytest.mark.contract
def test_the_camera_is_a_site_just_ahead_of_the_bodys_front_face_and_weighs_nothing():
    from rtb.robots.pupper import realtime as pr

    scene, maker = pr.body().compile(), pupper_board.body_spec().compile()
    assert np.array_equal(scene.body_mass, maker.body_mass) and np.array_equal(scene.body_inertia, maker.body_inertia)
    assert scene.nsite == maker.nsite + 1 and scene.ngeom == maker.ngeom - 2  # the site more; the maker's floor's two geoms less
    site, base = scene.site("camera"), scene.body("base_link")
    assert site.bodyid[0] == base.id
    assert np.allclose(site.quat, (1, 0, 0, 0))  # the body's axes: x forward, z up
    fronts = []
    for g in range(scene.ngeom):
        if scene.geom_bodyid[g] == base.id and scene.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            m = scene.geom_dataid[g]
            vertices = scene.mesh_vert[scene.mesh_vertadr[m]:scene.mesh_vertadr[m] + scene.mesh_vertnum[m]]
            turn = np.zeros(9)
            mujoco.mju_quat2Mat(turn, scene.geom_quat[g])
            fronts.append(float((vertices @ turn.reshape(3, 3).T + scene.geom_pos[g])[:, 0].max()))
    assert abs(max(fronts) - FRONT_FACE_X) < 0.001, fronts
    assert 0.0 < site.pos[0] - max(fronts) <= 0.01 and site.pos[1] == 0.0, site.pos  # ahead of the face, on the centre line


@pytest.mark.contract
def test_the_sheets_camera_is_camera_ros_picture_through_a_pinhole_with_the_fisheyes_scale_at_its_centre():
    from rtb.robots.pupper.kit import SHEET
    from rtb.kits.ros_camera_feed import intrinsics

    camera, = SHEET.cameras
    real = launch_camera()
    low, high = real["FrameDurationLimits"]  # microseconds a frame
    assert low == high and (camera.width, camera.height, camera.hz) == (real["width"], real["height"], 1e6 / low)
    assert (camera.width, camera.height, camera.hz) == (1400, 1050, 5.0)
    assert camera.stamped and camera.link == "base_link"
    k, _ = intrinsics(camera.width, camera.height, camera.fovy_deg)
    assert abs(k[0] - FISHEYE_FOCAL_PX) < 0.6 and abs(k[4] - FISHEYE_FOCAL_PX) < 0.6, k  # to the field's tenth of a degree


@pytest.mark.contract
def test_rtbs_camera_node_boots_in_camera_nodes_place_with_the_sheets_camera_from_the_file_the_image_holds():
    import json

    from rtb.hosts.realtime import ROOT
    from rtb.robots.pupper import realtime as pr
    from rtb.kits import ros_camera_feed
    from rtb.robots.pupper.kit import SHEET

    rows = [p["name"] for p in json.loads(pr.TABLE.read_text(encoding="utf-8"))["processes"]]
    at = rows.index("camera_node-14")
    units = pr.realtime().units
    names = [u.name for u in units]
    assert "camera_node-14" not in names  # camera_ros's own isn't in the image
    assert names[names.index("camera") - 1:names.index("camera") + 2] == [rows[at - 1], "camera", rows[at + 1]], names
    unit = units[names.index("camera")]
    assert unit.user == "pi" and not unit.ends and unit.argv[0] == "python3"
    args = ros_camera_feed.arguments(list(unit.argv[2:]))
    camera, = SHEET.cameras
    assert (args.width, args.height, args.fovy_deg) == (camera.width, camera.height, camera.fovy_deg)
    assert args.looks_hz >= 10 * camera.hz  # a picture waits a tenth of its period at most to be published
    assert (args.namespace, args.frame_id) == ("/camera", "camera") and args.ring.startswith(f"{ROOT}/")
    # the image holds the node, and the ring's reader beside it, where the unit runs it from
    # (RTB's own files are the tree's layer on the image's base, as the robot's manifest names them)
    from rtb.install.images import robot_files

    files, folder = robot_files("pupper"), Path(unit.argv[1]).parent
    assert (unit.argv[1], "rtb/kits/ros_camera_feed.py") in files
    assert (str(folder / "picture_ring.py"), "rtb/kits/picture_ring.py") in files


@pytest.mark.contract
def test_the_link_carries_the_camera_and_tells_a_solver_how_to_read_it():
    from rtb.kits import wire
    from rtb.robots.pupper import wire as pupper_wire

    assert wire.carries_camera("pupper", {})
    about = wire.about("pupper", {})
    assert "no camera" not in about
    for told in ("/camera/image_raw/compressed", "/camera/camera_info", "1400 x 1050", "5 pictures a second",
                 pupper_wire.CAMERA_SNAPSHOT, "Foxglove"):
        assert told in about, told
    assert pupper_wire.CAMERA_SNAPSHOT.startswith("ssh pi@$ROBOT_HOST ") and pupper_wire.CAMERA_SNAPSHOT.endswith("> frame.jpg")


@pytest.mark.contract
def test_with_the_camera_switched_off_the_link_gives_no_way_to_read_it():
    from rtb.kits import wire
    from rtb.robots.pupper import wire as pupper_wire

    on, off = wire.about("pupper", {}), wire.about("pupper", {"camera": False})
    assert on == pupper_wire.ABOUT == wire.about("pupper", {"camera": {"hz": 5}})
    assert pupper_wire.CAMERA_SNAPSHOT not in off and "pictures a second" not in off and "switched off" in off
    assert "ssh pi@$ROBOT_HOST" in off and "/cmd_vel" in off  # the rest of the link, as it was
