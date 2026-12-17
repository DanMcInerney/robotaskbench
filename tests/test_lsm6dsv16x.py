"""The LSM6DSV16X's registers and FIFO as `robotd` drives them (rtb/kits/lsm6dsv16x.py), what no run of `robotd` reaches: the bring-up here is `robotd/src/head_imu.rs`'s at `daemon-v0.18.3`, in its
order, and the records are decoded by its figures, written out here. tests/test_realtime_microduck.py runs the real
program.
"""

from __future__ import annotations

import math
import struct

import mujoco
import numpy as np
import pytest

from rtb.hosts.links import I2cMessage
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Sample, Stream, Tables
from rtb.kits.lsm6dsv16x import FED, FIFO_STATE, LSM6DSV16X, FedLSM6DSV16X, Sampler, SiteImu

ADDR = 0x6A
FIFO_STATUS1, FIFO_DATA_OUT_TAG, WHO_AM_I, CTRL3, OUT_TEMP_L = 0x1B, 0x78, 0x0F, 0x12, 0x20
CONFIG = ((0x12, 0x44), (0x15, 0x02), (0x17, 0x41), (0x18, 0x08), (0x10, 0x06), (0x11, 0x06), (0x09, 0x55),
          (0x0A, 0x06))
FUNC_CFG_ACCESS, SFLP_ODR, EMB_FUNC_EN_A, EMB_FUNC_FIFO_EN_A, EMB_FUNC_INIT_A = 0x01, 0x5E, 0x04, 0x44, 0x66
GYRO_RAD_PER_LSB, ACCEL_MS2_PER_LSB = 0.0175 * math.pi / 180, 0.000122 * 9.80665
TAG_GYRO, TAG_ACCEL, TAG_GAME = 0x01, 0x02, 0x13


class Planted:
    """A source that counts what it is asked: gyro x and accelerometer x carry the sample's number, or `over_range`
    counts that are past 16 bits each way."""

    def __init__(self, over_range=False):
        self.n, self.restarts, self.over_range = 0, 0, over_range

    def rate(self):
        self.n += 1
        if self.over_range:
            return np.array([40000, -40000, 3]) * GYRO_RAD_PER_LSB
        return np.array([self.n * GYRO_RAD_PER_LSB, -2 * GYRO_RAD_PER_LSB, 3 * GYRO_RAD_PER_LSB])

    def force(self):
        if self.over_range:
            return np.array([40000, -40000, -5]) * ACCEL_MS2_PER_LSB
        return np.array([self.n * ACCEL_MS2_PER_LSB, 8000 * ACCEL_MS2_PER_LSB, -5 * ACCEL_MS2_PER_LSB])

    def game(self):
        return np.array([-0.5, 0.5, -0.5, 0.5])  # binary16's exactly; w < 0: the chip's is the other sign

    def restart(self):
        self.restarts += 1


def write(chip, t_ns, reg, value):
    assert chip.transaction(t_ns, [I2cMessage(ADDR, False, 2, bytes([reg, value]))]) == []


def read(chip, t_ns, reg, n=1):
    assert chip.transaction(t_ns, [I2cMessage(ADDR, False, 1, bytes([reg]))]) == []
    return chip.transaction(t_ns, [I2cMessage(ADDR, True, n, b"")])[0]


def bring_up(chip, t_ns=0):
    """`Chip::bring_up`, with `odr & !mask | 60 Hz` and each `set_bits` as it reads and writes."""
    write(chip, t_ns, CTRL3, 0x01)
    assert read(chip, t_ns, CTRL3)[0] & 0x01 == 0
    write(chip, t_ns, CTRL3, 0x80 | 0x44)
    for reg, value in CONFIG:
        write(chip, t_ns, reg, value)
    for reg, value in CONFIG:
        assert read(chip, t_ns, reg)[0] == value, hex(reg)
    write(chip, t_ns, FUNC_CFG_ACCESS, 0x80)
    odr = read(chip, t_ns, SFLP_ODR)[0]
    assert odr & 0b0011_1000 == 0b011 << 3, "its default, 120 Hz"
    write(chip, t_ns, SFLP_ODR, (odr & ~0b0011_1000) | 0b010 << 3)
    for reg in (EMB_FUNC_EN_A, EMB_FUNC_FIFO_EN_A, EMB_FUNC_INIT_A):
        write(chip, t_ns, reg, read(chip, t_ns, reg)[0] | 0x02)
    write(chip, t_ns, FUNC_CFG_ACCESS, 0x00)


def level(chip, t_ns):
    low, high = read(chip, t_ns, FIFO_STATUS1, 2)
    return low | (high & 0x01) << 8


def test_after_robotds_bring_up_the_fifo_fills_at_60_hz_with_a_gyro_an_accelerometer_and_a_game_record_each():
    source = Planted()
    chip = LSM6DSV16X(source)
    assert read(chip, 0, WHO_AM_I)[0] == 0x70
    bring_up(chip, 1_000_000)
    assert source.restarts == 1, "EMB_FUNC_INIT_A's bit restarts the fusion"
    assert level(chip, 1_000_000 + 1_000_000_000 // 60 - 1) == 0, "the first sample is one period after the FIFO starts"
    t = 1_000_000 + 1_000_000_000
    assert level(chip, t) == 3 * 60

    burst = read(chip, t, FIFO_DATA_OUT_TAG, 7 * 12)  # one read, the address wrapping from 0x7E to 0x78
    records = [burst[i:i + 7] for i in range(0, len(burst), 7)]
    assert [r[0] >> 3 for r in records] == [TAG_GYRO, TAG_ACCEL, TAG_GAME] * 4
    assert [r[0] & 0b111 for r in records] == [c << 1 for c in (0, 1, 2, 3) for _ in range(3)], "TAG_CNT, each sample's"
    for k, (g, a, q) in enumerate(zip(records[0::3], records[1::3], records[2::3]), start=1):
        assert struct.unpack("<3h", g[1:]) == (k, -2, 3)
        assert struct.unpack("<3h", a[1:]) == (k, 8000, -5)
        assert struct.unpack("<3e", q[1:]) == (-0.5, 0.5, -0.5), "x, y and z of the quaternion with w >= 0"
    assert level(chip, t) == 3 * 56, "a record leaves as its tag is read"
    assert struct.unpack("<h", read(chip, t, OUT_TEMP_L, 2))[0] == 0, "25 °C"


@pytest.mark.parametrize("skipped", [SFLP_ODR, EMB_FUNC_EN_A, EMB_FUNC_FIFO_EN_A])
def test_the_game_vector_is_batched_only_once_its_rate_and_both_enables_are_set(skipped):
    chip = LSM6DSV16X(Planted())
    for reg, value in CONFIG[4:]:  # CTRL1 and CTRL2's rates, then the FIFO's batching and its start
        write(chip, 0, reg, value)
    write(chip, 0, FUNC_CFG_ACCESS, 0x80)
    for reg, value in ((SFLP_ODR, 0b010 << 3), (EMB_FUNC_EN_A, 0x02), (EMB_FUNC_FIFO_EN_A, 0x02)):
        if reg != skipped:
            write(chip, 0, reg, value)
    write(chip, 0, FUNC_CFG_ACCESS, 0x00)
    t = 1_000_000_000 // 60
    assert level(chip, t) == 2, "the gyro's and the accelerometer's alone"


def test_the_fifos_level_takes_two_registers_and_its_oldest_records_go_at_256():
    # at its 256 records only FIFO_STATUS2's bit says so (AN5763: the read at full assumed; the module's text)
    chip = LSM6DSV16X(Planted())
    bring_up(chip)
    assert level(chip, 1_400_000_000) == 252
    t = 2 * 1_000_000_000  # 120 samples: 360 records
    assert level(chip, t) == 256
    # 104 records went: 34 samples', and the 35th's gyro and accelerometer, which leaves its game vector at the front
    assert read(chip, t, FIFO_DATA_OUT_TAG, 7)[0] >> 3 == TAG_GAME
    assert level(chip, t) == 255
    second = read(chip, t, FIFO_DATA_OUT_TAG, 7)
    assert second[0] >> 3 == TAG_GYRO and struct.unpack("<h", second[1:3])[0] == 36


def test_a_rate_or_a_force_past_full_scale_reads_the_chips_16_bit_limit():
    chip = LSM6DSV16X(Planted(over_range=True))
    bring_up(chip)
    t = 1_000_000_000 // 60 + 1
    gyro, accel = read(chip, t, FIFO_DATA_OUT_TAG, 7), read(chip, t, FIFO_DATA_OUT_TAG, 7)
    assert struct.unpack("<3h", gyro[1:]) == (32767, -32768, 3)
    assert struct.unpack("<3h", accel[1:]) == (32767, -32768, -5)


def test_a_chip_no_driver_has_started_samples_nothing_and_a_reset_stops_one_that_has():
    source = Planted()
    chip = LSM6DSV16X(source)
    chip.catch_up(10_000_000_000)
    assert read(chip, 10_000_000_000, FIFO_STATUS1, 2) == b"\x00\x00" and source.n == 0
    bring_up(chip, 10_000_000_000)
    assert level(chip, 11_000_000_000) == 180 and source.n == 60
    write(chip, 11_000_000_000, CTRL3, 0x01)
    assert read(chip, 12_000_000_000, CTRL3)[0] == 0x04, "its reset value: IF_INC"
    assert level(chip, 12_000_000_000) == 0 and source.n == 60


@pytest.mark.parametrize("reg, value", [(0x09, 0x66), (0x0A, 0x01), (0x10, 0x07), (0x15, 0x03), (0x14, 0x00)])
def test_a_write_robotds_bring_up_does_not_make_refuses_by_name(reg, value):
    with pytest.raises(ValueError, match=f"0x{value:02x} to register 0x{reg:02x}"):
        write(LSM6DSV16X(Planted()), 0, reg, value)


def test_an_embedded_write_or_a_read_it_does_not_make_refuses_by_name():
    chip = LSM6DSV16X(Planted())
    with pytest.raises(RuntimeError, match="power-down"):  # a FIFO started before CTRL1 and CTRL2 set the sensors' rates
        write(chip, 0, 0x0A, 0x06)
    with pytest.raises(ValueError, match="a read of register 0x1d"):
        read(chip, 0, 0x1D)
    write(chip, 0, FUNC_CFG_ACCESS, 0x80)
    with pytest.raises(ValueError, match="0x18 to embedded register 0x5e"):
        write(chip, 0, SFLP_ODR, 0x18)  # 120 Hz
    with pytest.raises(ValueError, match="a read of embedded register 0x0f"):
        read(chip, 0, WHO_AM_I)


SCENE = """<mujoco><worldbody><body name="b" pos="0 0 1"><freejoint/><geom size="0.05" mass="1"/><site name="s"/></body>
</worldbody><sensor><gyro name="g" site="s"/><accelerometer name="a" site="s"/></sensor></mujoco>"""


def test_a_sites_samples_carry_the_datasheets_noise_over_half_the_rate_and_the_game_rotation_the_starts_heading():
    model = mujoco.MjModel.from_xml_string(SCENE)
    data = mujoco.MjData(model)
    yaw = math.radians(50.0)
    data.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    data.qvel[3:6] = (0.1, -0.2, 0.3)
    mujoco.mj_forward(model, data)
    imu = SiteImu(model, data, "s", "g", "a", 120.0, np.random.default_rng(1))
    gyro = np.array([imu.rate() for _ in range(20_000)])
    force = np.array([imu.force() for _ in range(20_000)])
    assert np.allclose(gyro.mean(0), data.sensordata[:3], atol=0.0001)
    assert np.allclose(force.mean(0), data.sensordata[3:6], atol=0.001)
    assert abs(gyro.std(0).mean() - math.radians(0.022)) < 0.02 * math.radians(0.022)  # 22 mdps (§5.2)
    assert abs(force.std(0).mean() - 0.00046 * 9.80665) < 0.02 * 0.00046 * 9.80665  # 0.46 mg

    assert np.allclose(imu.game(), (1, 0, 0, 0), atol=1e-12), "the fusion's start is its reference's heading"
    turn = math.radians(20.0)
    data.qpos[3:7] = (math.cos((yaw + turn) / 2), 0.0, 0.0, math.sin((yaw + turn) / 2))
    mujoco.mj_forward(model, data)
    assert np.allclose(imu.game(), (math.cos(turn / 2), 0, 0, math.sin(turn / 2)), atol=1e-12)
    imu.restart()
    assert np.allclose(imu.game(), (1, 0, 0, 0), atol=1e-12)


def two_sides():
    """The head chip's tables over one buffer, a `Tables` view for each side as the physics process and the devices process hold
    them: (the physics' `Sampler` over a `Planted` source, the devices' chip, the source)."""
    layout = Layout(Sample("fifo", FIFO_STATE, DEVICES), Stream("samples", 8192, PLANT))
    memory = bytearray(layout.size)
    plant, devices = Tables(layout, memory, PLANT), Tables(layout, memory, DEVICES)
    source = Planted()
    return (Sampler(source, plant.sample("fifo"), plant.stream("samples")),
            FedLSM6DSV16X(devices.sample("fifo"), devices.stream("samples")), source)


def test_a_chip_fed_by_the_physics_through_the_tables_gives_robotd_the_direct_chips_fifo():
    """The chip in the devices process and its source in the physics', over the tables: after robotd's bring-up the FIFO fills
    as the direct chip's does (the first test's records, at the first step past each sample's due time), a record from before
    a reset is dropped, a reset stops the physics sampling, and a chip no driver has started is sampled for nothing."""
    sampler, chip, source = two_sides()
    sampler.catch_up(10_000_000_000)
    assert source.n == 0 and read(chip, 10_000_000_000, FIFO_STATUS1, 2) == b"\x00\x00", "no driver has started the FIFO"
    t0 = 20_000_000_000
    bring_up(chip, t0)
    sampler.catch_up(t0 + 1_000_000_000 // 60 - 1)
    assert level(chip, t0 + 1_000_000_000 // 60 - 1) == 0, "the first sample is one period after the FIFO starts"
    t = t0 + 1_000_000_000
    sampler.catch_up(t)
    assert source.restarts == 1, "EMB_FUNC_INIT_A's bit restarts the fusion, told to the source"
    assert level(chip, t) == 3 * 60

    burst = read(chip, t, FIFO_DATA_OUT_TAG, 7 * 12)
    records = [burst[i:i + 7] for i in range(0, len(burst), 7)]
    assert [r[0] >> 3 for r in records] == [TAG_GYRO, TAG_ACCEL, TAG_GAME] * 4
    assert [r[0] & 0b111 for r in records] == [c << 1 for c in (0, 1, 2, 3) for _ in range(3)], "TAG_CNT, each sample's"
    for k, (g, a, q) in enumerate(zip(records[0::3], records[1::3], records[2::3]), start=1):
        assert struct.unpack("<3h", g[1:]) == (k, -2, 3)
        assert struct.unpack("<3h", a[1:]) == (k, 8000, -5)
        assert struct.unpack("<3e", q[1:]) == (-0.5, 0.5, -0.5)
    assert sampler.newest[TAG_GYRO] == struct.pack("<3h", 60, -2, 3), "the physics' newest, as senses() reads it"

    write(chip, t, CTRL3, 0x01)
    n = source.n
    sampler.catch_up(t + 2_000_000_000)
    assert source.n == n and level(chip, t + 2_000_000_000) == 0, "a reset FIFO is sampled for nothing"
    later = t + 2_000_000_000
    stale = FED.pack(later - 1, sampler.started, bytes(6), bytes(6), bytes(6))  # taken before the physics saw the reset
    bring_up(chip, later)
    sampler.out.put(stale)
    assert level(chip, later + 1) == 0, "a record from before the FIFO started again is dropped"
    sampler.catch_up(later + 1_000_000_000 // 60)
    first = read(chip, later + 1_000_000_000 // 60, FIFO_DATA_OUT_TAG, 7)
    assert first[0] >> 3 == TAG_GYRO and first[0] & 0b111 == 0, "the count starts again with the FIFO"