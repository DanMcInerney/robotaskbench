"""The Microduck's ToF sensor's model (rtb/kits/vl53l8cx.py), each a contract the
maker's driver, `tofd`, relies on or that no run of it reaches:

- in the world's frame the sensor looks out of the duck's face: a box ahead at head height lights the frame's top left
  when it is on the duck's left, and a box straight above the head lights nothing;
- a driver that skips one of `init`'s writes, or gets one wrong, does not get past that block;
- the frame count's wrap, the stop, and a command's busy time, which `tofd`'s 6 s and its polling do not reach;
- what the model does not model refuses by name.

`tofd` itself, on the chip through the device layer, is the real-time host's: tests/test_realtime_microduck.py boots it
and has it ranging.
"""

from __future__ import annotations

import hashlib
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Sample, Tables
from rtb.kits import vl53l8cx
from rtb.robots.microduck import body as microduck_body
from rtb.kits.vl53l8cx import (
    BOOT,
    DISTANCE_IDX,
    FIRMWARE_BANKS,
    FIRMWARE_SIZE,
    FOOTER,
    FRAME,
    FREQ_HZ,
    OUTPUT_ENABLES,
    OUTPUT_LIST,
    RANGING,
    START_AT,
    START_CMD,
    TARGET_STATUS_IDX,
    UI_END,
    UI_STATUS,
    VL53L8CX,
    ZONE_CONFIG,
    Caster,
    RayFrames,
    SampledFrames,
    swap_words,
)

PERIOD_NS = round(1e9 / 15)
FRAME_BYTES = 16 + 4 + 2 * 64 + 4 + 64 + 8  # `start`'s frame: header, distance and status blocks, footer


SPI = SimpleNamespace(mode=0, bits_per_word=8)


def no_scene(due_ns: int) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(64), np.full(64, 255, np.uint8)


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


STAND_IN = bytes(range(256)) * (FIRMWARE_SIZE // 256)  # for ST's blob, which the repository does not hold


def boot(chip: VL53L8CX, firmware: bytes = STAND_IN) -> None:
    """`vl53l8cx_init`'s writes and its upload, the go last; the chip takes the stand-in for the pinned blob."""
    for bank, addr, value in BOOT[0] + BOOT[1]:
        write(chip, bank, addr, bytes([value]))
    for bank, offset in FIRMWARE_BANKS.items():
        write(chip, bank, 0, firmware[offset:offset + 0x8000])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vl53l8cx, "FIRMWARE_SHA256", hashlib.sha256(STAND_IN).hexdigest())
        for bank, addr, value in BOOT[2]:
            write(chip, bank, addr, bytes([value]))


def start(chip: VL53L8CX, t_ns: int = 0) -> None:
    """The fewest DCI writes for ranging at 15 Hz: 8 x 8, the distance and target status blocks alone; then the start."""
    dci_write(chip, ZONE_CONFIG, swap_words(bytes([8, 8, 8, 8])), t_ns)
    dci_write(chip, FREQ_HZ, swap_words(bytes([0, 15, 0, 0])), t_ns)
    dci_write(chip, OUTPUT_LIST, swap_words(struct.pack("<2I", DISTANCE_IDX << 16 | 2, TARGET_STATUS_IDX << 16 | 1)), t_ns)
    dci_write(chip, OUTPUT_ENABLES, swap_words(struct.pack("<4I", 0b11, 0, 0, 0)), t_ns)
    write(chip, 2, START_AT, START_CMD, t_ns)


def ranging_chip(frames=no_scene, on_ranging=None) -> VL53L8CX:
    """Booted, and ranging since t = 0 (`start`)."""
    chip = VL53L8CX(frames, on_ranging)
    boot(chip)
    start(chip)
    return chip


def test_in_the_worlds_frame_the_sensor_looks_out_of_the_ducks_face_not_out_of_the_top_of_its_head():
    import mujoco

    microduck_body.model_dir()

    def posed(spec):
        m = spec.compile()
        d = mujoco.MjData(m)
        d.qpos[[m.joint(n).qposadr[0] for n in microduck_body.JOINT_NAMES]] = microduck_body.REST_POSITION
        mujoco.mj_forward(m, d)
        return m, d

    def seen(half_size: tuple, off_the_sensor: tuple) -> tuple[np.ndarray, np.ndarray]:  # both in the world's axes
        m, d = posed(microduck_body.duck_spec())
        spec = microduck_body.duck_spec()
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half_size,
                                pos=d.site_xpos[m.site("tof").id] + np.array(off_the_sensor))
        m, d = posed(spec)
        site = m.site("tof").id
        return RayFrames(m, d, site, np.random.default_rng(0))(0)

    # 50 cm along the world's +x, the way the duck walks, its middle at the sensor's height, on the duck's left (+y)
    dist, status = seen((0.005, 0.4, 0.3), (0.5, 0.4, 0.0))
    lit = np.flatnonzero(status == 5)
    assert lit.size, "a box ahead of the duck's face lights no zone"
    assert dist[lit].min() > 450, dist[lit].min()
    assert {int(z) // 8 for z in lit} <= set(range(5)) and 0 in {int(z) // 8 for z in lit}, ("the top rows", lit)
    assert {int(z) % 8 for z in lit} <= set(range(4)) and 0 in {int(z) % 8 for z in lit}, ("the left columns", lit)

    # 50 cm straight above the sensor, a metre to each side
    _, status = seen((1.0, 1.0, 0.005), (0.0, 0.0, 0.5))
    assert (status == 255).all(), f"{int((status == 5).sum())} zones light on a box straight above the head"


def test_a_driver_that_skips_or_gets_wrong_one_of_inits_writes_does_not_get_past_that_block():
    def answered(chip: VL53L8CX, block: int) -> bool:
        # the polls after blocks 0 and 1 are vl53l8cx_init's. After block 2, 0x06's bit 7 is the
        # model's mark of the go, not ST's poll, which also stops on bit 0, which block 0 leaves set, and never fails
        # on a timeout: on the real ULD a skipped write of block 2 passes that poll, and what catches it is the
        # checksum, which reads 0 without the go (status 5, as the flipped firmware's test reads from the driver)
        bank, addr, want = [(0, 0x06, 0x01), (1, 0x21, 0x04), (0, 0x06, 0x80)][block]
        return read(chip, bank, addr, 1)[0] & want == want

    def boot(chip: VL53L8CX, writes) -> None:
        for bank, addr, value in writes:
            write(chip, bank, addr, bytes([value]))

    assert len(BOOT) == 3
    for block, writes in enumerate(BOOT):
        whole = VL53L8CX(no_scene)
        for earlier in BOOT[:block + 1]:
            boot(whole, earlier)
        assert answered(whole, block), f"block {block} whole"
        for i, (bank, addr, value) in enumerate(writes):
            for instead in ((), ((bank, addr, value ^ 0xFF),)):
                if instead and (bank, addr) == (0, 0x09):
                    continue  # a wrong power mode refuses by name (the test below)
                chip = VL53L8CX(no_scene)
                for earlier in BOOT[:block]:
                    boot(chip, earlier)
                boot(chip, writes[:i] + instead + writes[i + 1:])
                assert not answered(chip, block), f"block {block}, write {i} replaced by {instead}"
                assert read(chip, 2, START_AT, 4) == bytes(4), "a checksum with no go"


def test_the_frame_count_starts_at_0_a_period_after_the_start_and_skips_255_the_drivers_not_ready():
    chip = ranging_chip()
    assert read(chip, 2, 0x0000, 4, PERIOD_NS - 1)[0] == 255, "a frame before the first is due"
    counts = [read(chip, 2, 0x0000, 4, k * PERIOD_NS)[0] for k in range(1, 258)]
    assert counts == [*range(255), 0, 1]


def test_a_read_after_the_stop_changes_no_count():
    chip = ranging_chip()
    assert read(chip, 2, 0x0000, 4, PERIOD_NS)[0] == 0
    write(chip, 0, 0x15, b"\x16", PERIOD_NS)
    write(chip, 0, 0x14, b"\x01", PERIOD_NS)
    assert read(chip, 2, 0x0000, 4, 10 * PERIOD_NS)[0] == 0 and len(chip.log) == 1, chip.log


def test_a_boot_ranges_once_and_only_on_the_pinned_firmware():
    """`start_ranging` sets the ULD's count to 255 and takes any other as a new frame, so a start
    after a stop that kept the last count would hand `tofd` the old frame as new: the model refuses a second start in
    one boot by name, and `init` again ranges afresh. A start the ULD's checksum would have stopped refuses too."""
    chip = ranging_chip()
    with pytest.raises(NotImplementedError, match="before the first"):
        read(chip, 2, 0x0000, FRAME_BYTES, PERIOD_NS - 1)
    assert read(chip, 2, 0x0000, 4, 3 * PERIOD_NS)[0] == 0
    assert len(read(chip, 2, 0x0000, FRAME_BYTES, 3 * PERIOD_NS)) == FRAME_BYTES
    write(chip, 0, 0x15, b"\x16", 4 * PERIOD_NS)
    write(chip, 0, 0x14, b"\x01", 4 * PERIOD_NS)
    with pytest.raises(NotImplementedError, match="no `init`"):
        write(chip, 2, START_AT, START_CMD, 5 * PERIOD_NS)
    boot(chip)
    start(chip, 6 * PERIOD_NS)
    assert read(chip, 2, 0x0000, 4, 7 * PERIOD_NS - 1)[0] == 255, "before the new ranging's first frame"
    assert read(chip, 2, 0x0000, 4, 7 * PERIOD_NS)[0] == 0

    for firmware in (None, STAND_IN[::-1]):  # no init at all; an upload whose checksum reads 0
        chip = VL53L8CX(no_scene)
        if firmware is not None:
            boot(chip, firmware)
            assert read(chip, 2, START_AT, 4) == bytes(4)
        state = "POWERED" if firmware is None else "BOOT_FAILED"
        with pytest.raises(RuntimeError, match=f"^VL53L8CX.message: refused while {state}$"):
            start(chip)  # its settings first, which only a booted MCU takes
        with pytest.raises(RuntimeError, match=f"^VL53L8CX.message: refused while {state}$"):
            write(chip, 2, START_AT, START_CMD)


def test_a_command_reads_busy_for_1_ms_and_the_next_command_reads_busy_again():
    chip = VL53L8CX(no_scene)
    boot(chip)  # the MCU's firmware takes the commands
    for t_ns in (0, 5_000_000):
        dci_write(chip, FREQ_HZ, bytes(4), t_ns)
        assert read(chip, 2, UI_STATUS, 4, t_ns + 999_999) == bytes(4), t_ns
        assert read(chip, 2, UI_STATUS, 4, t_ns + 1_000_000) == bytes([0, 3, 0, 0]), t_ns


def test_a_dci_write_or_a_power_mode_tofds_path_never_makes_refuses_by_name():
    chip = VL53L8CX(no_scene)
    boot(chip)  # the MCU's firmware takes the commands
    # the ranging mode (autonomous), the integration time, the motion indicator, the detection thresholds, sharpening
    for idx in (0xAD30, 0x545C, 0xBFAC, 0xBE0C, 0xAED8):
        with pytest.raises(NotImplementedError, match=f"0x{idx:04X}"):
            dci_write(chip, idx, bytes(4))
    for value in set(range(256)) - {0x04, 0x05}:  # 0x02 is ST's sleep, in both of its low-power modes
        with pytest.raises(NotImplementedError, match="0x09"):
            write(chip, 0, 0x09, bytes([value]))

    # the eight tofd's path writes: the pipe control, single range, DSS, zone configuration, frequency and the outputs
    for idx in (0xDB80, 0xD964, 0xAD38, 0x5450, 0x5458, 0xD968, 0xD970, 0xD980):
        dci_write(chip, idx, bytes(4))
    for value in (0x04, 0x05):  # init and stop_ranging's wake-up; start_ranging's
        write(chip, 0, 0x09, bytes([value]))
    write(chip, 1, 0x09, b"\x02")  # another bank's 0x09 is no power mode

    booted = VL53L8CX(no_scene)
    for bank, addr, value in BOOT[0]:
        write(booted, bank, addr, bytes([value]))
    assert read(booted, 0, 0x09, 1) == b"\x04", "vl53l8cx_get_power_mode's read of the first block's write"


def test_a_frame_the_physics_casts_reaches_the_chip_through_the_tables_when_it_is_there_and_not_before():
    """The chip in the devices process and its optics in the physics', over the tables: before the physics has cast a frame
    that is due, a read gives "not ready" (the count stays) and refuses nothing; once the physics has cast it, the read gives it,
    once, with the count; the chip's stop is told to the physics, which casts no more."""
    layout = Layout(Sample("frame", FRAME, PLANT), Sample("ranging", RANGING, DEVICES))
    memory = bytearray(layout.size)
    plant, devices = Tables(layout, memory, PLANT), Tables(layout, memory, DEVICES)
    asked = []

    def optics(due_ns: int) -> tuple[np.ndarray, np.ndarray]:
        asked.append(due_ns)
        distance = np.zeros(64)
        distance[0] = len(asked) + 0.25  # in mm: a quarter, which the tables carry
        return distance, np.full(64, 5, np.uint8)

    caster = Caster(optics, plant.sample("ranging"), plant.sample("frame"))
    caster.cast(10 * PERIOD_NS)
    assert asked == [] and caster.starts == 0, "the chip has not said it ranges (the tables' zeros)"
    chip = ranging_chip(SampledFrames(devices.sample("frame")), devices.sample("ranging").write)
    assert plant.sample("ranging").read() == (0, PERIOD_NS), "ranging since t = 0, at 15 Hz"
    assert read(chip, 2, 0x0000, 4, PERIOD_NS)[0] == 255 and chip.log == [], "due, and not cast yet: not ready"
    caster.cast(PERIOD_NS - 1)
    assert asked == [], "the first frame is due one period after the start"
    caster.cast(PERIOD_NS + 1)
    caster.cast(PERIOD_NS + 2)
    assert asked == [PERIOD_NS] and caster.starts == 1 and caster.cast_n == 1, "one cast and one draw a frame"
    assert read(chip, 2, 0x0000, 4, PERIOD_NS + 3)[0] == 0
    due, count, quarters, status = chip.log[-1]
    assert (due, count, quarters[0], status[0]) == (PERIOD_NS, 0, 5, 5) and caster.newest == (quarters, status)
    assert read(chip, 2, 0x0000, 4, 2 * PERIOD_NS)[0] == 0, "the next frame is due, and not cast yet: the count stays"
    caster.cast(2 * PERIOD_NS)
    assert read(chip, 2, 0x0000, 4, 2 * PERIOD_NS)[0] == 1 and chip.log[-1][2][0] == 9

    write(chip, 0, 0x15, b"\x16", 3 * PERIOD_NS)
    write(chip, 0, 0x14, b"\x01", 3 * PERIOD_NS)
    assert plant.sample("ranging").read() == (-1, 0)
    caster.cast(10 * PERIOD_NS)
    assert len(asked) == 2 and caster.starts == 1
