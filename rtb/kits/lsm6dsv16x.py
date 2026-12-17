"""ST's LSM6DSV16X, one model used twice on the Microduck: the head's chip
behind an `I2cLink` (`LSM6DSV16X`), and the sample source of the body's `imu_to_dxl` board, the same chip behind
firmware `robotd` reads over the servo bus (`SiteImu`, rtb/robots/microduck/devices.py's `ImuBoard`).

**What the chip measures** (`SiteImu`): an MJCF site whose axes are the chip's, and MuJoCo's gyro and accelerometer
sensors on it, as the physics' last forward left them, so a sample at a step's time is that state's (at most two
steps, 10 ms, old). Rate and specific force get white noise at the datasheet's densities, 2.8 mdps/√Hz and 60 µg/√Hz in
high-performance mode (stated, web: secondary sources; ST's table was not retrieved), over a bandwidth of half the
output rate: σ ≈ 22 mdps and 0.46 mg at 120 Hz (derived). Offsets are zero (assumed: the datasheet's table was not
retrieved; a research question). The SFLP's game rotation is the site's orientation with the heading it had when the
fusion started taken out, so its reference has +z up and the start's heading, as a 6-axis fusion gives without a
magnetometer (assumed: no yaw drift and no fusion lag, which ST does not publish), noiseless but for binary16's
rounding.

**The accelerometer's LPF2 is not modelled: an open item.** `robotd` sets it at ODR/20, 6 Hz here (CTRL8, CTRL9), and
AN5763 §3.6 draws it ahead of the FIFO (web; moderately sure, the figure's text was garbled), so the real chip's FIFO
holds filtered acceleration where this one holds raw. ST gives no shape or group delay, only the 99 % settling of 21
samples (AN5763 Table 17), and no filter is invented. Its effect, the review's estimate with a one-pole 6 Hz filter that
is not ST's: a walking head's force peaks at 32.6 m/s² and deviates 6.0 RMS here, about 24.0 and 4.4 through it, and the
noise is about 0.15 mg rather than 0.46 (derived).

**The registers** (`LSM6DSV16X`; read: `robotd/src/head_imu.rs` at `daemon-v0.18.3`). A write sets the pointer and the
registers from it; a read reads from the pointer. What `robotd` does is what the model holds, and anything else refuses
by name rather than answering a figure nobody chose: the writes in `MAIN_WRITES` and `EMBEDDED_WRITES`, the reads in
`READS`. FUNC_CFG_ACCESS 0x80 switches the 0x02 and above to the embedded-function bank. The pointer always advances
(CTRL3's IF_INC: its reset value and in every value `robotd` writes), and FIFO_DATA_OUT_TAG's window wraps from 0x7E
to 0x78, a record leaving the FIFO as its tag is read; a read past the FIFO's end reads zeros (assumed; `robotd` reads
only what FIFO_STATUS1 and 2 say). Register reset values are zero but WHO_AM_I's 0x70, CTRL3's IF_INC and SFLP_ODR's
120 Hz (read: `robotd`'s comment and ST's driver header's field; its reserved bits zero, assumed, which `robotd` keeps
and nothing reads). A software reset clears the file, the FIFO and the clock at once (ST: within 150 µs, and its bit
clears itself: AN5763, web), and the reboot's bit clears itself; the 30 ms ST requires after it (web), which `robotd`
waits, is not checked. OUT_TEMP reads 25 °C (assumed).

**The FIFO** fills from FIFO_CTRL4's write of continuous mode, the first sample one period after it (assumed: ST gives
how many first samples to discard, not when they come, and none of that is modelled: at 120 Hz in high-performance
mode, 1 accelerometer sample with LPF2 and HP off and 21 at ODR/20, 3 gyro samples and a 70 ms wait leaving power-down:
AN5763, web), at the batch rates the registers set: 60 Hz for the gyro and accelerometer (FIFO_CTRL3 0x55), and for the
game vector (SFLP_ODR's 60 Hz) once EMB_FUNC_EN_A and EMB_FUNC_FIFO_EN_A enable it. Each sample is a tag byte
(TAG_SENSOR in bits 7:3, TAG_CNT in bits 2:1 stepping each sample, bit 0 unused: ST's driver header, and `robotd`
reads only the first; TAG_CNT's start at 0 is assumed) and six data bytes, gyro (0x01), then accelerometer (0x02), then
game vector (0x13), the order `robotd`'s decoder takes (read; ST does not state the order within a sample). It holds
256 records (AN5763 Rev 2, web: 256 words of 7 bytes, FIFO_FULL_IA as the next write sets DIFF_FIFO_8; ST's driver's
nine-bit level agrees, though `robotd`'s comment says 512 and the feature list 4.5 KB). At 256 the oldest go, and
FIFO_STATUS reads 256 (assumed). The kit calls `catch_up` every physics step, and each transaction
does, so each sample comes from the physics at its time and not at the 15 Hz of `robotd`'s reads; nothing is sampled
until a driver has started the FIFO, so a chip nobody reads costs nothing. EMB_FUNC_INIT_A's bit restarts the fusion.

**The chip and its source in two processes**: the registers and the FIFO answer `robotd` from the devices process, whatever the
physics is doing, and the samples need the physics. So the chip tells the tables when its FIFO starts and when the fusion
restarts (`FIFO_STATE`), the physics' `Sampler` takes each 60 Hz sample on that grid at the first step at or after it is due
and puts it in a stream (`FED`), and the chip turns each record into the FIFO's by its own registers. A step that is late
makes the samples late and the FIFO short, which `robotd` reads off FIFO_STATUS, and never makes a transaction late.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

WHO_AM_I_VALUE = 0x70
FUNC_CFG_ACCESS, FIFO_CTRL3, FIFO_CTRL4, WHO_AM_I = 0x01, 0x09, 0x0A, 0x0F
CTRL1, CTRL2, CTRL3, CTRL6, CTRL8, CTRL9 = 0x10, 0x11, 0x12, 0x15, 0x17, 0x18
FIFO_STATUS1, FIFO_STATUS2, OUT_TEMP_L, OUT_TEMP_H, FIFO_DATA_OUT_TAG = 0x1B, 0x1C, 0x20, 0x21, 0x78
EMB_FUNC_EN_A, EMB_FUNC_FIFO_EN_A, SFLP_ODR, EMB_FUNC_INIT_A = 0x04, 0x44, 0x5E, 0x66

EMBEDDED_BANK = 0x80
CTRL3_BOOT, CTRL3_IF_INC, CTRL3_SW_RESET = 0x80, 0x04, 0x01
BATCH_60HZ = 0x55  # FIFO_CTRL3: the gyro's rate in its high nibble, the accelerometer's in its low
FIFO_CONTINUOUS = 0x06
SFLP_GAME, SFLP_ODR_MASK, SFLP_ODR_60HZ, SFLP_ODR_RESET = 0x02, 0b0011_1000, 0b010 << 3, 0b011 << 3

MAIN_WRITES = {  # robotd's bring-up, in its order (the module's text)
    CTRL3: (CTRL3_SW_RESET, CTRL3_BOOT | 0x44, 0x44),
    CTRL6: (0x02,),  # ±500 dps
    CTRL8: (0x41,),  # ±4 g, LPF2 at ODR/20 (not modelled: the module's text)
    CTRL9: (0x08,),  # LPF2_XL_EN (the same)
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

ODR_HZ = 120  # CTRL1's and CTRL2's rate, what `robotd` writes: the head chip's noise bandwidth is half of it
GYRO_UNIT = math.radians(0.0175)  # rad/s a count: ±500 dps at 17.5 mdps
ACCEL_UNIT = 0.000122 * 9.80665  # m/s² a count: ±4 g at 0.122 mg (robotd's ACCEL_MS2_PER_LSB)
GYRO_DENSITY = math.radians(0.0028)  # rad/s/√Hz
ACCEL_DENSITY = 60e-6 * 9.80665  # m/s²/√Hz
SAMPLE_HZ = 60
TAG_GYRO, TAG_ACCEL, TAG_GAME = 0x01, 0x02, 0x13
RECORD = 7
FIFO_WORDS = 256
FIFO_STATE = "<qII"  # the FIFO in the tables: its start ns (-1: stopped), FIFO starts and resets so far, fusion restarts so far
FED = struct.Struct("<qI6s6s6s")  # a sample in the tables: due ns, the FIFO start it belongs to, gyro, accelerometer, game


def int16_bytes(values: np.ndarray, unit: float) -> bytes:
    """Three axes in the chip's counts of `unit`, little-endian, saturating at its 16 bits."""
    return np.clip(np.round(np.asarray(values) / unit), -32768, 32767).astype("<i2").tobytes()


def game_bytes(quat: np.ndarray) -> bytes:
    """A game rotation's x, y and z as the SFLP gives them: binary16, of the sign of the quaternion with w >= 0."""
    q = np.asarray(quat, float)
    return (-q if q[0] < 0 else q)[1:].astype("<f2").tobytes()


def from_counts(data: bytes, unit: float) -> list[float]:
    """Three axes as `int16_bytes` wrote them, back in `unit`'s physical units."""
    return [v * unit for v in struct.unpack("<3h", data)]


def from_game(data: bytes) -> list[float]:
    """A game rotation's x, y and z as `game_bytes` wrote them."""
    return [float(v) for v in struct.unpack("<3e", data)]


class SiteImu:
    """What the chip measures at an MJCF site (the module's text): `gyro` and `accel` are its sensors' names, `odr_hz`
    its output rate, `rng` its noise."""

    def __init__(self, model, data, site: str, gyro: str, accel: str, odr_hz: float, rng: np.random.Generator):
        import mujoco  # not at the module's top: the devices process imports the chip, and MuJoCo is the physics'

        self._mujoco = mujoco
        self.data, self.rng = data, rng
        self.site = model.site(site).id
        self.gyro, self.accel = int(model.sensor(gyro).adr[0]), int(model.sensor(accel).adr[0])
        self.gyro_sigma = GYRO_DENSITY * math.sqrt(odr_hz / 2)
        self.accel_sigma = ACCEL_DENSITY * math.sqrt(odr_hz / 2)
        self.heading: np.ndarray | None = None  # the start's heading, as a quaternion that takes it out

    def rate(self) -> np.ndarray:
        """Angular velocity, rad/s, in the chip's axes."""
        d = self.data.sensordata[self.gyro:self.gyro + 3]
        return d + self.gyro_sigma * self.rng.standard_normal(3)

    def force(self) -> np.ndarray:
        """Specific force, m/s², in the chip's axes (+1 g up at rest)."""
        d = self.data.sensordata[self.accel:self.accel + 3]
        return d + self.accel_sigma * self.rng.standard_normal(3)

    def restart(self) -> None:
        """The fusion starts again: the next game rotation's heading is its reference's."""
        self.heading = None

    def game(self) -> np.ndarray:
        """The chip's orientation in the fusion's reference, (w, x, y, z)."""
        q = np.zeros(4)
        self._mujoco.mju_mat2Quat(q, self.data.site_xmat[self.site])
        if self.heading is None:
            yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            self.heading = np.array([math.cos(yaw / 2), 0.0, 0.0, -math.sin(yaw / 2)])
        game = np.zeros(4)
        self._mujoco.mju_mulQuat(game, self.heading, q)
        return game


class Fifo(Enum):
    BYPASS = auto()  # FIFO_CTRL4's mode 0, as at reset: nothing is batched


@dataclass(frozen=True)
class Continuous:
    t0: int  # when FIFO_CTRL4's write of continuous mode came: the samples' grid starts there


class LSM6DSV16X:
    """The chip behind an `I2cLink` (the module's text), an `I2cDevice`. `source` is what it measures. Its FIFO is in
    BYPASS from a reset, and `Continuous` from FIFO_CTRL4's write of continuous mode, which a write again starts afresh
    (a new grid) and a reset ends; the FIFO starts only with both sensors running (CTRL1 and CTRL2 not in power-down)."""

    def __init__(self, source: SiteImu):
        self.source = source
        self.newest: dict[int, bytes] = {}  # each stream's newest sample, by tag, as its FIFO record carries it
        self._reset()

    def _reset(self) -> None:
        self.main, self.embedded = bytearray(256), bytearray(256)
        self.main[WHO_AM_I], self.main[CTRL3] = WHO_AM_I_VALUE, CTRL3_IF_INC
        self.embedded[SFLP_ODR] = SFLP_ODR_RESET
        self.pointer = 0
        self.fifo: deque[bytes] = deque(maxlen=FIFO_WORDS)
        self.record = bytes(RECORD)  # the one being read out of FIFO_DATA_OUT_TAG's window
        self._fifo_to(Fifo.BYPASS)

    def _fifo_to(self, mode: Fifo | Continuous) -> None:
        self.fifo_mode = mode
        self.samples = 0  # since the FIFO started
        self._fifo_changed()

    def _fifo_changed(self) -> None:
        """The FIFO has been reset or started: a subclass that samples elsewhere says so (`FedLSM6DSV16X`)."""

    # ---------------------------------------------------------------- the FIFO
    def catch_up(self, t_ns: int) -> None:
        """Every sample due by `t_ns`, into the FIFO (the module's text)."""
        mode = self.fifo_mode
        if mode is Fifo.BYPASS:
            return
        while mode.t0 + (self.samples + 1) * 1_000_000_000 // SAMPLE_HZ <= t_ns:
            self.samples += 1
            self._sample()

    def _sample(self) -> None:
        """One sample of each stream the registers batch."""
        s = self.source
        count = (self.samples - 1 & 3) << 1  # TAG_CNT
        if self.main[FIFO_CTRL3] == BATCH_60HZ:
            self._record(TAG_GYRO, count, int16_bytes(s.rate(), GYRO_UNIT))
            self._record(TAG_ACCEL, count, int16_bytes(s.force(), ACCEL_UNIT))
        if self._batches_game():
            self._record(TAG_GAME, count, game_bytes(s.game()))

    def _batches_game(self) -> bool:
        e = self.embedded
        return bool(e[EMB_FUNC_EN_A] & e[EMB_FUNC_FIFO_EN_A] & SFLP_GAME and e[SFLP_ODR] & SFLP_ODR_MASK == SFLP_ODR_60HZ)

    def _record(self, tag: int, count: int, data: bytes) -> None:
        self.fifo.append(bytes([tag << 3 | count]) + data)
        self.newest[tag] = data

    # ---------------------------------------------------------------- the bus
    def transaction(self, t_ns: int, messages) -> list[bytes]:
        self.catch_up(t_ns)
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
                self.source.restart()  # its bit clears itself
            else:
                self.embedded[reg] = value
        elif reg == CTRL3 and value == CTRL3_SW_RESET:
            self._reset()
        elif reg == FIFO_CTRL4 and not (self.main[CTRL1] and self.main[CTRL2]):
            raise RuntimeError("LSM6DSV16X: the FIFO started with the accelerometer or the gyro in power-down (CTRL1 "
                             f"0x{self.main[CTRL1]:02x}, CTRL2 0x{self.main[CTRL2]:02x}), before robotd's bring-up "
                             "sets their rates: not modelled")
        else:
            self.main[reg] = value & ~CTRL3_BOOT if reg == CTRL3 else value
            if reg == FIFO_CTRL4:
                self._fifo_to(Continuous(t_ns))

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
    """The head chip's source in the physics process: `catch_up(t_ns)`, at each physics step with its time on the host's clock,
    samples `source` (a `SiteImu`) at each 60 Hz sample that has fallen due since the FIFO started, as `FedLSM6DSV16X` told the
    tables (`FIFO_STATE`), and puts it in `out` (a stream of `FED` records) for the chip to turn into its FIFO's. A sample is
    taken at the first step at or after its due time: 5 ms late at the most, and later when a step is. The draws are the
    direct chip's, a rate and then a force a sample, and a restart of the fusion is the source's before the next sample.
    `newest` is the last sample's three streams by tag, as a FIFO record carries them."""

    def __init__(self, source: SiteImu, state, out):
        self.source, self.state, self.out = source, state, out
        self.started = self.restarts = self.samples = 0
        self.newest: dict[int, bytes] = {}

    def catch_up(self, t_ns: int) -> None:
        t0, started, restarts = self.state.read()
        if started != self.started:  # the FIFO was reset or started: its samples count from 0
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


class FedLSM6DSV16X(LSM6DSV16X):
    """The chip in the devices process, whose samples come from the physics' `Sampler` through the tables (the module's text):
    the registers and the FIFO's rules are `LSM6DSV16X`'s, and what the chip measures is not asked of the physics at a
    transaction but taken from `ring`, as the physics gave it. `state` (`FIFO_STATE`) tells the physics when the FIFO starts
    and when the fusion restarts. A transaction takes what the ring holds first, as the direct chip catches up first, so the
    FIFO is as full as the physics has made it."""

    def __init__(self, state, ring):
        self.state, self.ring = state, ring
        self.starts = self.restarts = 0
        super().__init__(source=self)

    def restart(self) -> None:
        """The chip's `source` is itself: EMB_FUNC_INIT_A's bit, which the physics' source takes."""
        self.restarts += 1
        self._say()

    def _fifo_changed(self) -> None:
        self.starts += 1
        self._say()

    def _say(self) -> None:
        mode = self.fifo_mode
        self.state.write(-1 if mode is Fifo.BYPASS else mode.t0, self.starts, self.restarts)

    def catch_up(self, t_ns: int) -> None:
        """Every sample the physics has put in the ring, into the FIFO. One from before the FIFO's last reset or start, or taken
        for a FIFO not started, is dropped."""
        while (record := self.ring.take()) is not None:
            _, start, gyro, accel, game = FED.unpack(record)
            if start != self.starts or self.fifo_mode is Fifo.BYPASS:
                continue
            self.samples += 1
            count = (self.samples - 1 & 3) << 1  # TAG_CNT
            if self.main[FIFO_CTRL3] == BATCH_60HZ:
                self._record(TAG_GYRO, count, gyro)
                self._record(TAG_ACCEL, count, accel)
            if self._batches_game():
                self._record(TAG_GAME, count, game)
