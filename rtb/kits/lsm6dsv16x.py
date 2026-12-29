"""ST's LSM6DSV16X, twice on the Microduck: the head's chip behind an `I2cLink` (`LSM6DSV16X`), and the samples of the
body's `imu_to_dxl` board (`SiteImu`), which `robotd` reads over the servo bus. The registers hold what `robotd` does
(`robotd/src/head_imu.rs` at daemon-v0.18.3), and the rest is refused by name. "Web" is a source read second-hand, as
AN5763 is.

The chip answers in the devices process, and the physics samples it (`Sampler`), through the tables: a late step makes
the samples late, never a transaction.

Not modelled: the accelerometer's LPF2, which `robotd` sets to 6 Hz and ST gives no shape for. With it a walking head's
force would peak at about 24 m/s², not 32.6, with a third of the noise (a one-pole filter's estimate).
"""

from __future__ import annotations

import math
import struct
from collections import deque

import numpy as np

WHO_AM_I_VALUE = 0x70
FUNC_CFG_ACCESS, FIFO_CTRL3, FIFO_CTRL4, WHO_AM_I = 0x01, 0x09, 0x0A, 0x0F
CTRL1, CTRL2, CTRL3, CTRL6, CTRL8, CTRL9 = 0x10, 0x11, 0x12, 0x15, 0x17, 0x18
FIFO_STATUS1, FIFO_STATUS2, OUT_TEMP_L, OUT_TEMP_H, FIFO_DATA_OUT_TAG = 0x1B, 0x1C, 0x20, 0x21, 0x78
EMB_FUNC_EN_A, EMB_FUNC_FIFO_EN_A, SFLP_ODR, EMB_FUNC_INIT_A = 0x04, 0x44, 0x5E, 0x66

EMBEDDED_BANK = 0x80
CTRL3_BOOT, CTRL3_IF_INC, CTRL3_SW_RESET = 0x80, 0x04, 0x01
BATCH_60HZ = 0x55  # FIFO_CTRL3: the gyro's rate in the high nibble, the accelerometer's in the low
FIFO_CONTINUOUS = 0x06
SFLP_GAME, SFLP_ODR_MASK, SFLP_ODR_60HZ, SFLP_ODR_RESET = 0x02, 0b0011_1000, 0b010 << 3, 0b011 << 3

MAIN_WRITES = {  # robotd's bring-up, in its order
    CTRL3: (CTRL3_SW_RESET, CTRL3_BOOT | 0x44, 0x44),
    CTRL6: (0x02,),  # ±500 dps
    CTRL8: (0x41,),  # ±4 g, LPF2 at ODR/20 (not modelled)
    CTRL9: (0x08,),  # LPF2_XL_EN (not modelled)
    CTRL1: (0x06,),  # 120 Hz
    CTRL2: (0x06,),  # 120 Hz
    FIFO_CTRL3: (BATCH_60HZ,),
    FIFO_CTRL4: (FIFO_CONTINUOUS,),
    FUNC_CFG_ACCESS: (EMBEDDED_BANK, 0x00),
}
EMBEDDED_WRITES = {
    SFLP_ODR: (SFLP_ODR_60HZ,),
    EMB_FUNC_EN_A: (SFLP_GAME,),
    EMB_FUNC_FIFO_EN_A: (SFLP_GAME,),
    EMB_FUNC_INIT_A: (SFLP_GAME,),
}
READS = frozenset({WHO_AM_I, CTRL1, CTRL2, CTRL3, CTRL6, CTRL8, CTRL9, FIFO_CTRL3, FIFO_CTRL4, FIFO_STATUS1,
                   FIFO_STATUS2, OUT_TEMP_L, OUT_TEMP_H})

ODR_HZ = 120  # CTRL1's and CTRL2's, as `robotd` writes them
GYRO_UNIT = math.radians(0.0175)  # rad/s a count: ±500 dps at 17.5 mdps
ACCEL_UNIT = 0.000122 * 9.80665  # m/s² a count: ±4 g at 0.122 mg (robotd's ACCEL_MS2_PER_LSB)
GYRO_DENSITY = math.radians(0.0028)  # rad/s/√Hz: 2.8 mdps/√Hz in high-performance mode (web)
ACCEL_DENSITY = 60e-6 * 9.80665  # m/s²/√Hz: 60 µg/√Hz (web)
SAMPLE_HZ = 60
TAG_GYRO, TAG_ACCEL, TAG_GAME = 0x01, 0x02, 0x13
RECORD = 7
FIFO_WORDS = 256  # AN5763 Rev 2, and ST's driver's 9-bit level; `robotd`'s comment says 512
FIFO_STATE = "<qII"  # in the tables: the FIFO's start ns (-1: stopped), its starts and resets, the fusion's restarts
FED = struct.Struct("<qI6s6s6s")  # a sample in the tables: due ns, its FIFO start, gyro, accelerometer, game


def int16_bytes(values: np.ndarray, unit: float) -> bytes:
    """Three axes in counts of `unit`, saturating."""
    return np.clip(np.round(np.asarray(values) / unit), -32768, 32767).astype("<i2").tobytes()


def game_bytes(quat: np.ndarray) -> bytes:
    """x, y and z as the SFLP gives them: binary16, of the sign of the quaternion with w >= 0."""
    q = np.asarray(quat, float)
    return (-q if q[0] < 0 else q)[1:].astype("<f2").tobytes()


def from_counts(data: bytes, unit: float) -> list[float]:
    return [v * unit for v in struct.unpack("<3h", data)]


def from_game(data: bytes) -> list[float]:
    return [float(v) for v in struct.unpack("<3e", data)]


class SiteImu:
    """What the chip measures at an MJCF site whose axes are its own, from MuJoCo's sensors. The noise is white over
    half the output rate. The fusion's heading creeps as ST gives it for hard motion, which a walk is (DS13510, table 1).
    Assumed: no offsets, and a fusion with no tilt, lag or noise."""

    DRIFT = math.radians(5.9) / 300  # rad/s

    def __init__(self, model, data, site: str, gyro: str, accel: str, odr_hz: float, rng: np.random.Generator):
        from rtb.mujoco.robots.senses import Fusion  # not at the top: the devices process imports the chip without MuJoCo

        self.data, self.rng = data, rng
        self.site = model.site(site).id
        self.gyro, self.accel = int(model.sensor(gyro).adr[0]), int(model.sensor(accel).adr[0])
        self.gyro_sigma = GYRO_DENSITY * math.sqrt(odr_hz / 2)
        self.accel_sigma = ACCEL_DENSITY * math.sqrt(odr_hz / 2)
        self.fusion = Fusion(rng.spawn(1)[0], self.DRIFT)

    def rate(self) -> np.ndarray:
        """Angular velocity, rad/s, in the chip's axes."""
        d = self.data.sensordata[self.gyro:self.gyro + 3]
        return d + self.gyro_sigma * self.rng.standard_normal(3)

    def force(self) -> np.ndarray:
        """Specific force, m/s² in the chip's axes: +1 g up at rest."""
        d = self.data.sensordata[self.accel:self.accel + 3]
        return d + self.accel_sigma * self.rng.standard_normal(3)

    def restart(self) -> None:
        """The fusion starts again: its reference has +z up and the next sample's heading, as with no magnetometer."""
        self.fusion.restart()

    def game(self) -> np.ndarray:
        """The chip's orientation in the fusion's reference, (w, x, y, z)."""
        return self.fusion(self.data.site_xmat[self.site], self.data.time)


class LSM6DSV16X:
    """The chip, an `I2cDevice`: `ring` brings the physics' samples, `state` tells the physics when to start.
    FUNC_CFG_ACCESS 0x80 switches registers 0x02 and up to the embedded-function bank. A FIFO record is a tag
    (TAG_SENSOR in bits 7:3, TAG_CNT in bits 2:1) and six bytes, in `robotd`'s order: gyro, accelerometer, game vector.

    Assumed: OUT_TEMP's 25 °C, an empty FIFO read as zeros, the oldest records lost when it is full, the first sample
    one period after the start, TAG_CNT from 0, and no time taken by a reset or reboot."""

    def __init__(self, state, ring):
        self.state, self.ring = state, ring
        self.starts = self.restarts = 0  # of the FIFO, its resets too, and of the fusion
        self._reset()

    def _reset(self) -> None:
        self.main, self.embedded = bytearray(256), bytearray(256)
        self.main[WHO_AM_I], self.main[CTRL3] = WHO_AM_I_VALUE, CTRL3_IF_INC
        self.embedded[SFLP_ODR] = SFLP_ODR_RESET
        self.pointer = 0
        self.fifo: deque[bytes] = deque(maxlen=FIFO_WORDS)
        self.record = bytes(RECORD)  # the one being read
        self._start(-1)

    def _start(self, t0_ns: int) -> None:
        """The FIFO's samples run from here, or stop (-1)."""
        self.t0, self.samples = t0_ns, 0
        self.starts += 1
        self._say()

    def _say(self) -> None:
        self.state.write(self.t0, self.starts, self.restarts)

    def catch_up(self) -> None:
        """The ring's samples, but for those from before the FIFO's last start or reset."""
        while (record := self.ring.take()) is not None:
            _, start, gyro, accel, game = FED.unpack(record)
            if start != self.starts:
                continue
            count = (self.samples & 3) << 1  # TAG_CNT
            self.samples += 1
            if self.main[FIFO_CTRL3] == BATCH_60HZ:
                self.fifo.append(bytes([TAG_GYRO << 3 | count]) + gyro)
                self.fifo.append(bytes([TAG_ACCEL << 3 | count]) + accel)
            if self._batches_game():
                self.fifo.append(bytes([TAG_GAME << 3 | count]) + game)

    def _batches_game(self) -> bool:
        e = self.embedded
        return bool(e[EMB_FUNC_EN_A] & e[EMB_FUNC_FIFO_EN_A] & SFLP_GAME and e[SFLP_ODR] & SFLP_ODR_MASK == SFLP_ODR_60HZ)

    def transaction(self, t_ns: int, messages) -> list[bytes]:
        self.catch_up()
        out = []
        for m in messages:
            if m.read:
                out.append(bytes(self._next_byte() for _ in range(m.length)))
            elif m.data:
                self.pointer = m.data[0]
                for value in m.data[1:]:
                    self._set(t_ns, value)
        return out

    def _bank_is_embedded(self) -> bool:
        return self.main[FUNC_CFG_ACCESS] == EMBEDDED_BANK and self.pointer != FUNC_CFG_ACCESS

    def _set(self, t_ns: int, value: int) -> None:
        reg = self.pointer
        embedded = self._bank_is_embedded()
        if value not in (EMBEDDED_WRITES if embedded else MAIN_WRITES).get(reg, ()):
            raise ValueError(f"LSM6DSV16X: a write of 0x{value:02x} to {'embedded ' if embedded else ''}register "
                             f"0x{reg:02x}, which robotd's bring-up does not make: not modelled")
        self.pointer = reg + 1
        if embedded:
            if reg == EMB_FUNC_INIT_A:
                self.restarts += 1  # its bit clears itself
                self._say()
            else:
                self.embedded[reg] = value
        elif reg == CTRL3 and value == CTRL3_SW_RESET:
            self._reset()
        else:
            self.main[reg] = value & ~CTRL3_BOOT if reg == CTRL3 else value
            if reg == FIFO_CTRL4:
                self._start(t_ns)

    def _next_byte(self) -> int:
        reg = self.pointer
        if self._bank_is_embedded():
            if reg not in EMBEDDED_WRITES:
                raise ValueError(f"LSM6DSV16X: a read of embedded register 0x{reg:02x}: not modelled")
            self.pointer = reg + 1
            return self.embedded[reg]
        if FIFO_DATA_OUT_TAG <= reg < FIFO_DATA_OUT_TAG + RECORD:
            if reg == FIFO_DATA_OUT_TAG:
                self.record = self.fifo.popleft() if self.fifo else bytes(RECORD)
            at = reg - FIFO_DATA_OUT_TAG
            self.pointer = FIFO_DATA_OUT_TAG if at == RECORD - 1 else reg + 1
            return self.record[at]
        if reg not in READS:
            raise ValueError(f"LSM6DSV16X: a read of register 0x{reg:02x}: not modelled")
        self.pointer = reg + 1
        if reg == FIFO_STATUS1:
            return len(self.fifo) & 0xFF
        if reg == FIFO_STATUS2:
            return len(self.fifo) >> 8
        return self.main[reg]


class Sampler:
    """The head chip's samples in the physics process: each due 60 Hz sample since the FIFO started goes to `out`."""

    def __init__(self, source: SiteImu, state, out):
        self.source, self.state, self.out = source, state, out
        self.started = self.restarts = self.samples = 0
        self.newest: dict[int, bytes] = {}

    def catch_up(self, t_ns: int) -> None:
        t0, started, restarts = self.state.read()
        if started != self.started:  # its samples count from 0
            self.started, self.samples = started, 0
        if restarts != self.restarts:
            self.restarts = restarts
            self.source.restart()
        if t0 < 0:
            return
        source = self.source
        while (due := t0 + (self.samples + 1) * 1_000_000_000 // SAMPLE_HZ) <= t_ns:
            self.samples += 1
            gyro = int16_bytes(source.rate(), GYRO_UNIT)
            accel = int16_bytes(source.force(), ACCEL_UNIT)
            game = game_bytes(source.game())
            self.out.put(FED.pack(due, started, gyro, accel, game))
            self.newest = {TAG_GYRO: gyro, TAG_ACCEL: accel, TAG_GAME: game}
