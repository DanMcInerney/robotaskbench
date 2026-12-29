"""The Microduck's VL53L8CX (rtb/kits/vl53l8cx.py), read as the maker's driver, `tofd`, reads it, where no run of `tofd`
reaches. tests/test_realtime_microduck.py boots `tofd` itself and has it ranging."""

from __future__ import annotations

import struct
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Sample, Tables
from rtb.kits.surfaces import Floors
from rtb.kits.vl53l8cx import (
    CHECKSUM,
    DSS_CONFIG,
    FOOTER,
    FRAME,
    FRAME_BYTES,
    FREQ_HZ,
    GO,
    RANGING,
    REBOOTED,
    START_AT,
    START_CMD,
    UI_END,
    UI_STATUS,
    UPLOADS,
    VL53L8CX,
    ZONE_CONFIG,
    Caster,
    RayFrames,
    swap_words,
)
from rtb.robots.microduck import body as microduck_body

PERIOD_NS = round(1e9 / 15)
SPI = SimpleNamespace(mode=0, bits_per_word=8)
EMPTY = SimpleNamespace(read=lambda: (1 << 62, *[0] * 64, *[255] * 64))  # the physics' newest frame: nothing in sight
UNHEARD = SimpleNamespace(write=lambda t0_ns, period_ns: None)


def access(chip: VL53L8CX, tx: bytes, t_ns: int = 0) -> bytes:
    return chip.message(t_ns, SPI, [SimpleNamespace(tx=tx, bits_per_word=8)])[0]


def write(chip: VL53L8CX, bank: int, addr: int, data: bytes, t_ns: int = 0) -> None:
    access(chip, bytes([0xFF, 0xFF, bank]), t_ns)
    access(chip, bytes([0x80 | addr >> 8, addr & 0xFF]) + data, t_ns)


def read(chip: VL53L8CX, bank: int, addr: int, n: int, t_ns: int = 0) -> bytes:
    access(chip, bytes([0xFF, 0xFF, bank]), t_ns)
    return access(chip, bytes([addr >> 8, addr & 0xFF]) + bytes(n), t_ns)[2:]


def dci_write(chip: VL53L8CX, idx: int, value: bytes, t_ns: int = 0) -> None:
    """`vl53l8cx_dci_write_data`'s command, ending at the UI area's end: the index, the 12-bit size, data, footer."""
    n = len(value)
    command = (bytes([idx >> 8, idx & 0xFF, n >> 4, (n & 0xF) << 4]) + value + FOOTER
               + bytes([0x05, 0x01, (n + 8) >> 8, (n + 8) & 0xFF]))
    write(chip, 2, UI_END - len(command) + 1, command, t_ns)


def boot(chip: VL53L8CX, t_ns: int = 0) -> None:
    """The writes of `vl53l8cx_init` that the chip answers, and what the driver polls for after each."""
    for (bank, addr, value), (at_bank, at, want) in ((REBOOTED, (0, 0x06, b"\x01")), (UPLOADS, (1, 0x21, b"\x04")),
                                                     (GO, (0, 0x06, b"\x80\x01"))):
        write(chip, bank, addr, bytes([value]), t_ns)
        assert read(chip, at_bank, at, len(want), t_ns) == want
    assert read(chip, 2, START_AT, 4, t_ns) == CHECKSUM


def start(chip: VL53L8CX, t_ns: int = 0) -> None:
    dci_write(chip, FREQ_HZ, swap_words(bytes([0, 15, 0, 0])), t_ns)
    write(chip, 2, START_AT, START_CMD, t_ns)


def ranging_chip(casts=EMPTY, ranging=UNHEARD) -> VL53L8CX:
    """Booted, and ranging at 15 Hz since t = 0."""
    chip = VL53L8CX(casts, ranging)
    boot(chip)
    start(chip)
    return chip


def test_the_sensor_looks_out_of_the_ducks_face_and_sees_its_left_on_the_left():
    import mujoco

    microduck_body.model_dir()

    def seen(*box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # each zone's mm and status, and where the sensor is
        spec = microduck_body.duck_spec()
        for half_size, pos in box:
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half_size, pos=pos)
        m = spec.compile()
        d = mujoco.MjData(m)
        d.qpos[[m.joint(n).qposadr[0] for n in microduck_body.JOINT_NAMES]] = microduck_body.REST_POSITION
        mujoco.mj_forward(m, d)
        return *RayFrames(m, d, m.site("tof").id, np.random.default_rng(0), Floors())(), d.site_xpos[m.site("tof").id]

    *_, eye = seen()
    # half a metre along the world's +x, the way the duck walks, on its left (+y), its middle at the sensor's height
    dist, status, _ = seen(((0.005, 0.4, 0.3), eye + (0.5, 0.4, 0.0)))
    lit = np.flatnonzero(status == 5)
    assert lit.size and dist[lit].min() > 450
    rows, columns = np.divmod(lit, 8)
    assert (rows.min(), columns.min()) == (0, 0) and rows.max() < 5 and columns.max() < 4, ("not the top left", lit)
    _, status, _ = seen(((1.0, 1.0, 0.005), eye + (0.0, 0.0, 0.5)))  # straight above it
    assert (status == 255).all()


def test_the_frame_count_skips_the_drivers_not_ready_and_starts_again_with_each_ranging():
    """`start_ranging` takes any count but 255 as a new frame, so an old one would reach `tofd` as new."""
    chip = ranging_chip()
    count = lambda t_ns: read(chip, 2, 0x0000, 4, t_ns)[0]
    assert count(PERIOD_NS - 1) == 255, "a frame before the first is due"
    assert [count(k * PERIOD_NS) for k in range(1, 258)] == [*range(255), 0, 1]
    end = 257 * PERIOD_NS
    write(chip, 0, 0x15, b"\x16", end)
    write(chip, 0, 0x14, b"\x01", end)
    assert read(chip, 0, 0x06, 2, end) == b"\x80\x84" and count(2 * end) == 1, "stopped: the count stays"
    boot(chip, 2 * end)
    start(chip, 2 * end)
    assert (count(2 * end + PERIOD_NS - 1), count(2 * end + PERIOD_NS)) == (255, 0)


def test_a_command_reads_busy_for_1_ms_and_an_mcu_that_has_not_booted_answers_none():
    chip = VL53L8CX(EMPTY, UNHEARD)
    dci_write(chip, FREQ_HZ, bytes(4))
    assert read(chip, 2, UI_STATUS, 4, 1 << 40) == bytes(4)
    boot(chip)
    for t_ns in (0, 5_000_000):
        dci_write(chip, FREQ_HZ, bytes(4), t_ns)
        assert read(chip, 2, UI_STATUS, 4, t_ns + 999_999) == bytes(4), t_ns
        assert read(chip, 2, UI_STATUS, 4, t_ns + 1_000_000) == bytes([0, 3, 0, 0]), t_ns


def test_a_setting_reads_back_and_one_tofd_never_makes_refuses_by_name():
    chip = VL53L8CX(EMPTY, UNHEARD)
    boot(chip)
    for idx, value in ((ZONE_CONFIG, bytes(range(8))), (DSS_CONFIG, bytes(range(16)))):
        dci_write(chip, idx, value)
        asked = bytes([idx >> 8, idx & 0xFF, 0, 0]) + FOOTER + bytes([0x00, 0x02, 0x00, 0x08])
        write(chip, 2, UI_END - len(asked) + 1, asked)
        assert read(chip, 2, 0x2C04 + 4, len(value)) == value
    # the ranging mode (autonomous), the integration time, the motion indicator, the detection thresholds, sharpening
    for idx in (0xAD30, 0x545C, 0xBFAC, 0xBE0C, 0xAED8):
        with pytest.raises(NotImplementedError, match=f"0x{idx:04X}"):
            dci_write(chip, idx, bytes(4))


def test_a_frame_reaches_the_chip_once_the_physics_has_cast_it_and_none_is_cast_unless_it_ranges():
    """The chip in the devices process and its optics in the physics', over the tables they share. A frame that is due
    and not cast yet is "not ready"."""
    layout = Layout(Sample("frame", FRAME, PLANT), Sample("ranging", RANGING, DEVICES))
    memory, cast = bytearray(layout.size), []
    plant, devices = Tables(layout, memory, PLANT), Tables(layout, memory, DEVICES)

    def optics() -> tuple[np.ndarray, np.ndarray]:
        cast.append(1)
        return np.full(64, len(cast) + 0.25), np.full(64, 5, np.uint8)  # mm: the tables carry a quarter

    caster = Caster(optics, plant.sample("ranging"), plant.sample("frame"))
    caster.cast(10 * PERIOD_NS)
    assert not cast, "the chip has not said that it ranges"
    chip = ranging_chip(devices.sample("frame"), devices.sample("ranging"))
    count = lambda t_ns: read(chip, 2, 0x0000, 4, t_ns)[0]
    caster.cast(PERIOD_NS - 1)
    assert not cast and count(PERIOD_NS) == 255
    for later in (1, 2):
        caster.cast(PERIOD_NS + later)
    frame = swap_words(read(chip, 2, 0x0000, FRAME_BYTES, PERIOD_NS + 3))
    assert len(cast) == 1 and frame[3] == 0 and frame[-9] == 5
    assert struct.unpack_from("<64h", frame, 16 + 32) == (5,) * 64  # quarters of a mm
    assert count(2 * PERIOD_NS) == 0
    caster.cast(2 * PERIOD_NS)
    assert count(2 * PERIOD_NS) == 1
    write(chip, 0, 0x14, b"\x01", 3 * PERIOD_NS)
    caster.cast(10 * PERIOD_NS)
    assert len(cast) == 2
