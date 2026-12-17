"""The BNO08x sensor hub (CEVA's SH-2 firmware on the BNO080/085/086), as its drivers speak to it: SHTP over I2C.

This is the fleet's one model. The Pupper v3 carries it, at 0x4B on the Pi 5's
`/dev/i2c-1`; `rt_bno055.cpp` reads it. A kit makes the hub's link from the row here, its bus's adapter as
`I2cLink`'s parameters (a device of its own may share the bus): `I2cLink({PUPPER_ADDRESS: hub}, **PI5_I2C_1)`. Each kit
gives its instance the physics at the IMU's site (`sense`, under the contract in `Bno08x`'s text) and, for an episode,
the hub's seeded stream (`noise`).

The model was written against two drivers: the Pupper's and ToddlerBot's (Adafruit's CircuitPython driver,
`adafruit-circuitpython-bno08x` 1.2.10). ToddlerBot was dropped on 5 November, so only the Pupper's is a caller, and the
text below still names both.

**The device interface**: `transaction(t_ns, messages)`.
- `t_ns` is the transfer's end (done_ns); the world runs the model then.
- `messages` are one transaction's messages to this address. The model reads three attributes of each: `read` (a
  bool), `length` (bytes) and `data` (a write's bytes).
- It returns one `bytes` per read message, each exactly its length, so `[]` for a write.
- It never NACKs: the hub always acknowledges its own address, booting or not (assumed; research question 21).
- A zero-length write is the address phase alone: acknowledged, and nothing is written.
- SHTP has no repeated start (the datasheet's §1.2.2 and the SHTP reference manual 1000-3535 §3.2: each transfer ends
  with a STOP), so a transaction of more than one message raises `NotImplementedError` by name. Neither driver sends
  one.

**The boot.** After a reset the hub initialises for 90 ms and configures itself for 4 ms (stated: the datasheet's
§6.5.3, t1 typical and t2 maximum). Until reset + 94 ms nothing is queued, so reads find the null header (assumed).
Then it queues, in order: the advertisement on channel 0, "reset complete" (`01`) on channel 1, and the unsolicited
Initialize response (`F1`, command 0x84) on channel 2 (stated: the datasheet's §5.2.1; the SH-2 manual's §6.4.4.2).
Power-on, at t = 0 when the model is made, starts the same boot. Both drivers wait longer: Adafruit's 0.5 s after
each reset, the Pupper's 200 ms.

**Writes.** Each write is one SHTP packet: `len_lo len_hi channel seq cargo` (read: both drivers).
- `01` on channel 1 (executable) is a **reset**, at any time. It clears everything, notes the reset's time and boots.
- `F9` on channel 2 is a **Product ID Request**, answered with one `F8` (`PRODUCT_ID`).
- `FD` on channel 2 is a **Set Feature**. The feature runs at the interval asked for (bytes 5 to 8, µs), on the reset's
  grid (below), and `FC` (Get Feature Response) echoes the request's fields. An interval of 0 turns the feature off.
- Anything else on a known channel is kept in `ignored`, by name, and not answered (the design's §4.2).
- A malformed write raises `ValueError` by name: shorter than a header, a header whose length is not the write's, a
  channel above 5, or a Set Feature that is not 17 bytes.
- Any write but a reset during the boot raises `NotImplementedError`: what a booting hub does with one is unknown
  (research question 21), and neither driver sends one.

**Reads.** A read of n bytes always starts with a 4-byte header for the packet being delivered. The header carries the
cargo still to send plus 4, with bit 15 (continuation) set once any cargo has gone (assumed; research question 2). The
read then carries up to n - 4 bytes of cargo, and delivery advances by what it carried. Past the packet's end it is
zeros (stated: the SHTP manual's §2.3.1).
- So a read of 4 or fewer bytes moves nothing on. Adafruit's driver reads a header, the header again, then the whole
  packet. It doesn't mask bit 15 and works on real robots, so a header-only read can't set it on the next (inferred).
  The Pupper's reads a header, then 28-byte chunks behind a fresh header each.
- The channel's sequence number goes on a packet when its delivery starts.
- **With nothing to send**, a read is the null header and zeros, which both drivers read as "no data". That is the
  BNO086's way, a zero-length packet (stated: the datasheet's §1.2.2; the SHTP manual's §2.3.1). A polled BNO085
  instead holds the bus, stretching the clock until it has data (stated: the datasheet's §1.2.2). The stretch is not
  modelled (X2a's call, 4 November). Both drivers end a drain only on a null header, so a stretch that lasted until the
  next report would never let `quaternion` or `sample()` return, and both robots work (inferred): a real hub must end
  it, and how is research question 2. The null header is the known difference, in a read's time alone. Modelling a
  stretch would be `I2cLink`'s, which fixes a transfer's end before the model runs.

**The reports**:
- **Phase.** Reports fall due on a grid counted from the last reset (the origin assumed; research question 20). A
  feature set at time t with interval T first reports at `reset + ((t - reset) // T + 1) * T`, and every T after that.
  The grid is measured from the Pupper's bags, whose two Set Features 2.0 ms apart report in the same samples; CEVA's
  manuals are silent.
- **One report a packet**, on channel 3: `FB` with a 4-byte base delta of 0 (100 µs units; the 0 assumed, research
  question 20), then the report: its ID, sequence, status (accuracy 3, assumed, research question 20; delay 0) and
  data. Reports due at one instant queue rotation vector, game rotation vector, gyroscope, accelerometer (assumed;
  research question 20).
  - SH-2 allows several input reports behind one `FB` in a packet (stated: the SH-2 manual's §7). The model keeps one
    a packet, as the design inferred: the Pupper's driver reads only the first report after each `FB`, Adafruit's
    keeps one of each kind a packet, and both work on real robots at these rates (inferred).
- **When.** `advance(t_ns)` queues every report due by `t_ns`, sampled from `sense` at its due time. Each transaction does it
  first. A hub that keeps the wall's time (the Pupper's, in the devices process) also does it when the next is due
  (`next_ns`), so a report is sampled when it falls due and not when a host happens to read.
- **The queue** holds 16 input packets (`MAX_INPUT_PACKETS`, assumed; research question 17). Past that the oldest are
  lost, queued ones before new ones, and are never sampled. Each lost report still spends its feature's sequence
  number, so the host sees the gap (stated: the SH-2 manual's §6.5.1). `dropped` counts them. A sleeping host's
  buffer overwrites the oldest (stated: the SH-2 manual's §5.4.3); for an awake host that doesn't read, no source
  says.

**The data** (`REPORTS`, read: SH-2's reference manual through both drivers' parsers):

| ID | Report | Payload | Q point |
| --- | --- | --- | --- |
| 0x05 | rotation vector | i, j, k, real (int16) and an accuracy estimate | Q14; accuracy Q12 rad |
| 0x08 | game rotation vector | i, j, k, real | Q14 |
| 0x02 | calibrated gyroscope | x, y, z, rad/s | Q9 |
| 0x01 | accelerometer | x, y, z, m/s², gravity's reaction included | Q8 |

The Pupper reads 0x05 and 0x02. ToddlerBot's pin read the same two and its main branch 0x08, which
nothing reads now.

**From the physics**. `sense(t_ns)` gives a `Truth` at the IMU's site, whose
frame is the chip's. Each kit's site carries the mount: the Pupper's `q_off` (ToddlerBot's was `zero_rot`).
- The rotation vector's frame is the world's, taken as x east, y north and z up (assumed; research question 22). RTB
  puts magnetic north along the world's +Y (assumed), so the rotation vector is the site's world orientation.
- The game rotation vector has no heading reference (stated: the datasheet's §2.2.2). Its heading is zeroed at the
  Set Feature that turns it on, by the orientation's twist about z then (assumed: no source says where; research
  question 22). Its drift counts from there.
- Quaternions go out with real ≥ 0 (assumed).

**The hub's errors** (RTB's convention for IMUs, as in the TurtleBot3's and the Crazyflie's) are drawn from `noise`, the
instance's seeded stream. With `noise` None, a bench's hub measures exactly. CEVA's datasheet (BNO08X 1000-3927 v1.17
§6.7, figure 6-14) states the fusion's accuracies, simulated over 210 devices:
- the rotation vector, 2.0° static and 3.5° dynamic;
- the game rotation vector off heading, 1.5° static and 2.5° dynamic;
- 0.5°/min of heading drift for the geomagnetic rotation vector, not the rotation vector.

It gives no noise density and no bias stability; it defers to the raw part, Bosch's BMF055 (gyroscope noise
0.014°/s/√Hz, accelerometer 150 µg/√Hz, neither with a bias stability; research question 9). So each figure below is
assumed within them:
- **Gyroscope**: an offset per axis, which is what the hub's dynamic calibration leaves; a slow walk of it; white noise
  each report.
- **Rotation vector**: a world-frame error rotation that wanders slowly. A Gauss-Markov process on each axis has an
  RMS rotation of the stated 2.0° static error.
- **Game rotation vector**: the same on its two tilt axes, at the stated 1.5°, plus a heading drift at a rate per
  instance. The datasheet states no drift for it; the 0.5°/min used is the geomagnetic rotation vector's figure
  (assumed; research question 22).
- **Accelerometer**: an offset and white noise.
- **Clipping**: the gyroscope clips at its ±2000°/s and the accelerometer at its ±8 g (stated: the datasheet's §6.6).
- **Draw order**: the instance's errors are drawn when it is made, then each sampled report's in the reports' order.
  So a seed's bytes are the same every run.

**Not modelled** (each a gap, not a claim):
- the fusion's latency (3.7 ms at 200 Hz, stated); the design samples each report at its due time;
- error that grows with motion (the dynamic accuracies);
- the hub's freedom to run a rate between 0.9 and 2.1 times the one asked (stated: the datasheet's §6.9);
- clock stretching (above, X2a's call);
- the wake and gyro-integrated channels, batching, change sensitivity, commands (tare, calibration, DCD), FRS;
- more than one Product ID record: CEVA's sh2 host expects four, one a subsystem (read: its sh2.c, through the web
  research);
- every sensor but these four.

**Model assumptions**
1. The model's side of §3.5 is the message (`read`, `length`, `data`) and `transaction`. The model imports
   nothing from the links.
2. What no source settles and no caller exercises raises instead of guessing, as rtb/kits/dynamixel.py does:
   - a Set Feature for a report not in `REPORTS`;
   - nonzero feature flags or batch interval;
   - an interval shorter than the datasheet's fastest rate (`Report.min_interval_us`);
   - a write other than a reset while the hub boots.

   The design's "logged and ignored" covers the rest.
3. The errors live here, so each robot's hub has the same ones: the Pupper's design points here for them.
4. The accelerometer is modelled though neither driver enables it, since the hub has it and a solver's own code may.
5. The advertisement's layout and values are assumed (`advertisement`): no source gives a captured one (research
   question 2).
6. The Product ID response's reset cause is 1 (power-on reset) after power-on and 2 (internal system reset) after the
   host's reset. The codes are SH-2's (stated: its manual's §6.3.2: 0 not applicable, 1 power-on, 2 internal system,
   3 watchdog, 4 external, 5 other); which one a host's reset gives is assumed.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, NamedTuple

from ..moves import no_move

if TYPE_CHECKING:
    import numpy as np

# The bus the hub sits on: its adapter's `I2cLink` parameters. The errno is Linux's number (Windows' `errno` has no
# EREMOTEIO). No source gives the controller a chunk size that costs time, so `chunk_bytes` is None.
EREMOTEIO = 121
PUPPER_ADDRESS = 0x4B
# The Pi 5's /dev/i2c-1 at 100 kHz, RP1's DesignWare: a zero-length write goes out as the address
# phase alone, and a NACK is EREMOTEIO
PI5_I2C_1 = {"path": "/dev/i2c-1", "bus_hz": 100_000, "nack_errno": EREMOTEIO, "chunk_bytes": None}

# SHTP's channels, as SH-2's advertisement names them (read: the SH-2 SHTP manual 1000-3600 §2.3; both drivers' numbers)
COMMAND, EXECUTABLE, CONTROL, INPUT, WAKE, GYRO_RV = range(6)
CHANNELS = ("command", "executable", "control", "inputNormal", "inputWake", "inputGyroRv")
HEADER = struct.Struct("<HBB")  # length (bit 15: continuation), channel, sequence
CONTINUATION = 0x8000

# The control channel's reports (read: SH-2's reference manual through both drivers)
COMMAND_RESPONSE, PRODUCT_ID_RESPONSE, PRODUCT_ID_REQUEST = 0xF1, 0xF8, 0xF9
BASE_TIMESTAMP, TIMESTAMP_REBASE = 0xFB, 0xFA
GET_FEATURE_RESPONSE, SET_FEATURE = 0xFC, 0xFD
FEATURE = struct.Struct("<BBBHIII")  # ID, feature, flags, change sensitivity, interval µs, batch interval µs, config
CONTROL_NAMES = {0xF2: "Command Request", 0xF4: "FRS Read Request", 0xF6: "FRS Write Data", 0xF7: "FRS Write Request",
                 0xFE: "Get Feature Request"}
COMMAND_NAMES = {1: "errors", 2: "counter", 3: "tare", 4: "initialize", 6: "save DCD", 7: "ME calibration",
                 9: "periodic DCD save", 10: "oscillator", 11: "clear DCD"}  # read: rt_bno055.h's list
EXECUTABLE_NAMES = {1: "reset", 2: "on", 3: "sleep"}
RESET_COMMAND = b"\x01"
RESET_COMPLETE = b"\x01"
# The Product ID response's reset cause (stated: SH-2's codes, its manual's §6.3.2): power-on reset, and internal system
# reset for the host's (assumed)
POWER_ON, HOST_RESET = 1, 2
# The unsolicited Initialize response after a reset: F1, its sequence, command 0x84 (initialize, unsolicited), command
# and response sequences, status 0 (success), subsystem 1, the rest zero (assumed: what probe P3's model answered)
INITIALIZE_RESPONSE = bytes([COMMAND_RESPONSE, 0, 0x84, 0, 0, 0, 1]) + bytes(9)
# The Product ID response: software version 3.2.13, part number 10003608, build 469 (assumed: what P3's model answered;
# research question 2 asks for a real BNO085's; the web research found only an unverified 3.2.13, part 10004148)
SW_VERSION, PART_NUMBER, BUILD = (3, 2, 13), 10003608, 469
PRODUCT_ID = struct.Struct("<BBBBIIHH")  # ID, reset cause, major, minor, part number, build, patch, reserved
MAX_INPUT_PACKETS = 16  # input packets the hub holds for a host that does not read (assumed; research question 17)
STATUS = 3  # each report's status byte: accuracy 3 (high; assumed, research question 20), delay's top bits 0
BOOT_NS = 94_000_000  # reset to the advertisement: 90 ms initialisation, 4 ms configuration (stated: datasheet §6.5.3)


class Report(NamedTuple):
    name: str
    length: int  # bytes, its ID included
    q: int  # the data's Q point
    min_interval_us: int  # the datasheet's fastest rate


ROTATION_VECTOR, GAME_ROTATION_VECTOR, GYROSCOPE, ACCELEROMETER = 0x05, 0x08, 0x02, 0x01
# In the order reports due at one instant queue (assumed)
REPORTS = {
    ROTATION_VECTOR: Report("rotation vector", 14, 14, 2_500),  # 400 Hz
    GAME_ROTATION_VECTOR: Report("game rotation vector", 12, 14, 2_500),  # 400 Hz
    GYROSCOPE: Report("calibrated gyroscope", 10, 9, 2_500),  # 400 Hz
    ACCELEROMETER: Report("accelerometer", 10, 8, 2_000),  # 500 Hz
}
ACCURACY_Q = 12  # the rotation vector's accuracy estimate, radians

DEG = math.pi / 180.0
# The hub's errors. Each is assumed within CEVA's stated accuracies (BNO08X datasheet v1.17, figure 6-14: rotation vector
# 2.0° static and 3.5° dynamic; game rotation vector 1.5° and 2.5° off heading; geomagnetic rotation vector 0.5°/min of
# heading drift; accelerometer 0.35 m/s² and gyroscope 3.1°/s dynamic, the table's columns read through garbled text,
# inferred). Its noise and bias are the raw BMF055's, which states no bias stability (research question 9).
ROTATION_ERROR = 2.0 * DEG  # rad, the rotation vector's static error (stated), taken as its RMS
GAME_TILT_ERROR = 1.5 * DEG  # rad, the game rotation vector's static error off heading (stated), as its RMS
# rad/s, sd of the game rotation vector's heading drift rate per instance (assumed: none is stated for it; this is the
# geomagnetic rotation vector's 0.5°/min; research question 22)
GAME_HEADING_DRIFT = 0.5 * DEG / 60.0
ERROR_TAU_S = 10.0  # how slowly the fusion's error wanders (assumed)
GYRO_NOISE = 0.1 * DEG  # rad/s, white, each report (assumed)
GYRO_OFFSET = 0.1 * DEG  # rad/s, sd of each axis's offset after the hub's dynamic calibration (assumed)
GYRO_WALK = 0.01 * DEG  # rad/s per root second, the offset's walk (assumed: the TurtleBot3's)
GYRO_RANGE = 2000.0 * DEG  # rad/s (stated: 16-bit, ±2000°/s)
ACCEL_NOISE = 0.04  # m/s², white, each report (assumed: about one LSB of a 12-bit part at ±8 g)
ACCEL_OFFSET = 0.1  # m/s², sd of each axis's offset (assumed)
ACCEL_RANGE = 8.0 * 9.80665  # m/s² (stated: ±8 g)


class Truth(NamedTuple):
    """What the hub's sensors feel at an instant, at the IMU's site, whose frame is the chip's:
    - `orientation` is the site's in the world, (w, x, y, z) as MuJoCo orders it. The world is x east, y north (RTB's
      +Y, assumed) and z up;
    - `rate` is its angular velocity in rad/s, in its own frame;
    - `specific_force` is what its accelerometer reads, m/s² with gravity's reaction, in its own frame."""
    orientation: tuple[float, float, float, float]
    rate: tuple[float, float, float]
    specific_force: tuple[float, float, float]


def _tlv(tag: int, value: bytes) -> bytes:
    return bytes([tag, len(value)]) + value


def advertisement() -> bytes:
    """The SHTP advertisement the hub sends on channel 0 after each reset: about 276 bytes on a real hub (read: a
    third-party readme, through the web research). Its layout and values are assumed, since no source gives captured
    bytes (research question 2). The tags follow the SHTP manual's list (1000-3535 §5.2-5.3): 1 GUID, 2-5 the maximum
    cargo-plus-header and transfer, write then read, 6 a normal channel, 8 an application's name, 9 a channel's name.
    The last, 0x81, lists the reports' lengths (assumed). The maximum lengths are the spike's. Neither driver reads any
    of it."""
    u16, u32 = struct.Struct("<H").pack, struct.Struct("<I").pack

    def name(text: str) -> bytes:
        return text.encode() + b"\0"

    out = _tlv(1, u32(0)) + _tlv(2, u16(256)) + _tlv(3, u16(384)) + _tlv(4, u16(256)) + _tlv(5, u16(384))
    out += _tlv(8, name("SHTP")) + _tlv(6, bytes([COMMAND])) + _tlv(9, name("command"))
    out += _tlv(1, u32(1)) + _tlv(8, name("executable")) + _tlv(6, bytes([EXECUTABLE])) + _tlv(9, name("device"))
    out += _tlv(1, u32(2)) + _tlv(8, name("sensorhub"))
    for channel in (CONTROL, INPUT, WAKE, GYRO_RV):
        out += _tlv(6, bytes([channel])) + _tlv(9, name(CHANNELS[channel]))
    lengths = {COMMAND_RESPONSE: 16, PRODUCT_ID_RESPONSE: 16, GET_FEATURE_RESPONSE: 17, BASE_TIMESTAMP: 5,
               TIMESTAMP_REBASE: 5} | {rid: r.length for rid, r in REPORTS.items()}
    return out + _tlv(0x81, b"".join(bytes([rid, n]) for rid, n in sorted(lengths.items())))


ADVERTISEMENT = advertisement()


def report_values(rid: int, data: bytes) -> list[float]:
    """A report's data back in its units, at its Q point (`REPORTS`): a rotation's i, j, k and real part, or three
    axes."""
    n = 4 if rid in (ROTATION_VECTOR, GAME_ROTATION_VECTOR) else 3
    return [v / (1 << REPORTS[rid].q) for v in struct.unpack_from(f"<{n}h", data)]


def _q(value: float, point: int) -> int:
    return max(-32768, min(32767, round(value * (1 << point))))


def _mul(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float, float]:
    """The quaternion product a b, each (w, x, y, z)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw)


def _exp(v: Sequence[float]) -> tuple[float, float, float, float]:
    """The rotation by the rotation vector `v` (rad), as a quaternion (w, x, y, z)."""
    angle = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    s = 0.5 if angle < 1e-12 else math.sin(angle / 2) / angle
    return (math.cos(angle / 2), v[0] * s, v[1] * s, v[2] * s)


def _heading(q: Sequence[float]) -> float:
    """The angle of the orientation (w, x, y, z)'s twist about the world's z."""
    return 2.0 * math.atan2(q[3], q[0])


def _clip(v: float, bound: float) -> float:
    return max(-bound, min(bound, v))


class _Wander:
    """A Gauss-Markov error on some axes, stationary at `sd` each, with time constant ERROR_TAU_S. It is drawn at its
    stationary spread when made and stepped exactly over each interval it is sampled at."""

    def __init__(self, rng: np.random.Generator | None, sd: float, axes: int):
        self.rng, self.sd, self.t_ns = rng, sd, 0
        self.value = [0.0] * axes if rng is None else [sd * float(z) for z in rng.standard_normal(axes)]

    def at(self, t_ns: int) -> list[float]:
        if self.rng is not None:
            a = math.exp(-(t_ns - self.t_ns) / 1e9 / ERROR_TAU_S)
            k = self.sd * math.sqrt(1.0 - a * a)
            self.value = [a * v + k * float(z) for v, z in zip(self.value, self.rng.standard_normal(len(self.value)))]
        self.t_ns = t_ns
        return self.value


class Hub(Enum):
    BOOTING = auto()  # from a reset (or power-on) until reset + BOOT_NS
    BOOTED = auto()  # the boot's three packets queued: it takes writes and reports


_NEXT: dict[Hub, frozenset[Hub]] = {
    Hub.BOOTING: frozenset({Hub.BOOTING, Hub.BOOTED}),  # a reset in the boot starts it again
    Hub.BOOTED: frozenset({Hub.BOOTING}),
}


@dataclass(slots=True)
class Delivery:
    """The packet a read is carrying: its channel, its sequence number and its cargo, `offset` bytes of it sent. One is
    made for each packet, as main's list was, and `offset` moves in place: a read of the header alone, the driver's
    usual first, makes nothing (the delivery path runs inside a device call)."""

    channel: int
    seq: int
    cargo: bytes
    offset: int = 0


class Bno08x:
    """One BNO08x on an I2C link (see the module's text). `noise` is its seeded stream, and None measures exactly.
    The `hub` is BOOTING from a reset, power-on's included, and BOOTED from the first `advance` at or after the boot's end;
    a reset at any time makes it BOOTING again. Each move is `_to`'s, by its table (`_NEXT`). While it is BOOTED, reads
    take the queue's packets one `delivery` at a time.
    `ignored` holds each write it did not act on, as (t_ns, what); `dropped` counts input reports lost to a full queue
    since power-on.

    `sense(t_ns) -> Truth` is the physics at its site. The hub asks it, at a transaction ending at `t_ns`, only for
    instants in (t_ns - 16 T_min, t_ns], T_min being the shortest interval enabled since the previous transaction:
    a report is sampled at its due time, and past the 16-packet queue the oldest are never sampled. The game rotation
    vector's Set Feature also asks for `t_ns` itself, for its heading reference. The instants it asks for never
    decrease, but one may be asked again (a report due at a Set Feature's own instant), so `sense` must be pure: the
    same instant gives the same `Truth`."""

    def __init__(self, sense: Callable[[int], Truth], noise: np.random.Generator | None = None):
        self.sense = sense
        self.noise = noise
        self.ignored: list[tuple[int, str]] = []
        self.dropped = 0
        self.newest: dict[int, bytes] = {}  # each report's newest data, by report ID, as its packet carries it
        # the instance's errors, drawn in this order (none without a stream)
        rng = noise
        self.gyro_offset = [0.0] * 3 if rng is None else [GYRO_OFFSET * float(z) for z in rng.standard_normal(3)]
        self.accel_offset = [0.0] * 3 if rng is None else [ACCEL_OFFSET * float(z) for z in rng.standard_normal(3)]
        self.rotation_error = _Wander(rng, ROTATION_ERROR / math.sqrt(3.0), 3)
        self.game_tilt = _Wander(rng, GAME_TILT_ERROR / math.sqrt(2.0), 2)
        self.game_drift = 0.0 if rng is None else GAME_HEADING_DRIFT * float(rng.standard_normal())
        self.gyro_walk_ns = 0
        self.hub = Hub.BOOTING  # power-on, whose reset follows
        self._reset(0, POWER_ON)

    # ---------------------------------------------------------------------------------------- the host's transfers
    def transaction(self, t_ns: int, messages: Sequence[Any]) -> list[bytes]:
        """One I2C transaction to the hub, at its end: one `bytes` per read message. Each message's
        `read`, `length` and `data` are all the model reads of it."""
        if len(messages) != 1:
            raise NotImplementedError(f"BNO08x: a transaction of {len(messages)} messages, with repeated starts: SHTP "
                                      "has none (its manual's §3.2), so the hub's answer is not modelled")
        (message,) = messages
        self.advance(t_ns)
        if message.read:
            return [self._read(message.length)]
        if message.length:
            self._write(t_ns, bytes(message.data))
        return []

    def _write(self, t_ns: int, data: bytes) -> None:
        if len(data) < HEADER.size:
            raise ValueError(f"BNO08x: a write of {len(data)} bytes is shorter than an SHTP header: {data.hex()}")
        word, channel, _ = HEADER.unpack_from(data)
        if word & CONTINUATION:
            raise NotImplementedError(f"BNO08x: a continued write ({data[:4].hex()}): not modelled")
        if word != len(data):
            raise ValueError(f"BNO08x: an SHTP header for {word} bytes on a write of {len(data)}: {data.hex()}")
        if channel >= len(CHANNELS):
            raise ValueError(f"BNO08x: a write on channel {channel}; the hub's channels are 0-{len(CHANNELS) - 1}")
        cargo = data[HEADER.size:]
        if channel == EXECUTABLE and cargo == RESET_COMMAND:
            self._reset(t_ns, HOST_RESET)
        elif self.hub is Hub.BOOTING:
            raise NotImplementedError(f"BNO08x: a write on channel {channel} ({self._name(channel, cargo)}) "
                                      f"{(t_ns - self.reset_ns) / 1e6:.3f} ms after the reset, while the hub boots (it "
                                      f"answers from {BOOT_NS / 1e6:g} ms): not modelled")
        elif channel == CONTROL and cargo[:1] == bytes([PRODUCT_ID_REQUEST]):
            major, minor, patch = SW_VERSION
            self._queue(CONTROL, PRODUCT_ID.pack(PRODUCT_ID_RESPONSE, self.reset_cause, major, minor, PART_NUMBER,
                                                 BUILD, patch, 0))
        elif channel == CONTROL and cargo[:1] == bytes([SET_FEATURE]):
            self._set_feature(t_ns, cargo)
        else:
            self.ignored.append((t_ns, self._name(channel, cargo)))

    def _set_feature(self, t_ns: int, cargo: bytes) -> None:
        if len(cargo) != FEATURE.size:
            raise ValueError(f"BNO08x: a Set Feature of {len(cargo)} bytes; it has {FEATURE.size}: {cargo.hex()}")
        _, rid, flags, sensitivity, interval_us, batch_us, config = FEATURE.unpack(cargo)
        report = REPORTS.get(rid)
        if report is None:
            raise NotImplementedError(f"BNO08x: Set Feature for report 0x{rid:02x}: not modelled (the model has "
                                      + ", ".join(f"0x{r:02x} {REPORTS[r].name}" for r in REPORTS) + ")")
        if flags or batch_us:
            raise NotImplementedError(f"BNO08x: Set Feature for the {report.name} with flags 0x{flags:02x} and batch "
                                      f"interval {batch_us} µs: only both 0 are modelled")
        if 0 < interval_us < report.min_interval_us:
            raise NotImplementedError(f"BNO08x: the {report.name} at {interval_us} µs, faster than the hub's "
                                      f"{report.min_interval_us} µs: which rate a real hub runs is not modelled")
        if interval_us:
            if rid == GAME_ROTATION_VECTOR and rid not in self.features:
                # its heading reference: the orientation's when it is turned on (assumed; research question 22)
                self.game_ref_ns, self.game_heading = t_ns, _heading(self.sense(t_ns).orientation)
            interval = interval_us * 1000  # its first report: the reset's grid's first point after now
            self.features[rid] = [interval, self.reset_ns + ((t_ns - self.reset_ns) // interval + 1) * interval]
        else:
            self.features.pop(rid, None)
        self._queue(CONTROL, FEATURE.pack(GET_FEATURE_RESPONSE, rid, flags, sensitivity, interval_us, batch_us,
                                          config))

    def _read(self, n: int) -> bytes:
        if n == 0:
            return b""  # the address phase alone
        if self.delivery is None and self.out:
            channel, cargo = self.out.popleft()
            self.delivery = Delivery(channel, self.sent_seq[channel], cargo)
            self.sent_seq[channel] = (self.sent_seq[channel] + 1) & 0xFF
        d = self.delivery
        if d is None:
            return bytes(n)
        offset = d.offset
        left = len(d.cargo) - offset
        header = HEADER.pack((left + HEADER.size) | (CONTINUATION if offset else 0), d.channel, d.seq)
        take = min(max(n - HEADER.size, 0), left)
        if take == left:
            self.delivery = None
        else:
            d.offset = offset + take
        return (header + d.cargo[offset:offset + take]).ljust(n, b"\0")[:n]

    # ------------------------------------------------------------------------------------------- the hub's own time
    def _reset(self, t_ns: int, cause: int) -> None:
        self.reset_ns = t_ns  # the reports' grid starts here (assumed; research question 20)
        self.reset_cause = cause
        self._to(Hub.BOOTING)
        self.sent_seq = [0] * len(CHANNELS)
        self.out: deque[tuple[int, bytes]] = deque()  # (channel, cargo), waiting to be read
        self.delivery: Delivery | None = None  # the packet being read, if any
        self.features: dict[int, list[int]] = {}  # report ID -> [interval ns, next due ns]
        self.report_seq: dict[int, int] = {}
        # the game rotation vector's heading reference: when it was turned on, and the heading then
        self.game_ref_ns, self.game_heading = t_ns, 0.0

    def _to(self, new: Hub) -> None:
        if new not in _NEXT[self.hub]:
            raise no_move("Bno08x.hub", self.hub, new)
        self.hub = new

    def _queue(self, channel: int, cargo: bytes) -> None:
        self.out.append((channel, cargo))

    def next_ns(self) -> int | None:
        """When `advance` next has something to do: the boot's end while it boots, else the first report due, else None."""
        if self.hub is Hub.BOOTING:
            return self.reset_ns + BOOT_NS
        return min((f[1] for f in self.features.values()), default=None)

    def advance(self, t_ns: int) -> None:
        """Queue the boot's packets once it is over, and every report due by `t_ns`, one packet each, the oldest lost
        past the queue's depth."""
        if self.hub is Hub.BOOTING:
            if t_ns < self.reset_ns + BOOT_NS:
                return
            self._to(Hub.BOOTED)
            self._queue(COMMAND, ADVERTISEMENT)
            self._queue(EXECUTABLE, RESET_COMPLETE)
            self._queue(CONTROL, INITIALIZE_RESPONSE)
        due = []
        while self.features:
            at = min(f[1] for f in self.features.values())
            if at > t_ns:
                break
            for rid in REPORTS:
                f = self.features.get(rid)
                if f is not None and f[1] == at:
                    due.append((at, rid))
                    f[1] += f[0]
        if not due:
            return
        queued = [i for i, (channel, _) in enumerate(self.out) if channel == INPUT]
        excess = len(queued) + len(due) - MAX_INPUT_PACKETS
        if excess > 0:
            old = min(excess, len(queued))
            for i in reversed(queued[:old]):
                del self.out[i]
            for _, rid in due[:excess - old]:
                self._next_seq(rid)  # spent: the host sees the gap
            due = due[excess - old:]
            self.dropped += excess
        sampled_at, truth = None, None
        for at, rid in due:
            if at != sampled_at:
                sampled_at, truth = at, self.sense(at)
            data = self.newest[rid] = self._data(at, rid, truth)
            report = bytes([rid, self._next_seq(rid), STATUS, 0]) + data
            self._queue(INPUT, bytes([BASE_TIMESTAMP]) + bytes(4) + report)

    def _next_seq(self, rid: int) -> int:
        seq = self.report_seq[rid] = (self.report_seq.get(rid, -1) + 1) & 0xFF
        return seq

    # ------------------------------------------------------------------------------------------------- the data
    def _data(self, t_ns: int, rid: int, truth: Truth) -> bytes:
        rng = self.noise
        if rid == ROTATION_VECTOR:
            q = _mul(_exp(self.rotation_error.at(t_ns)), truth.orientation)
            return self._quaternion(q) + struct.pack("<h", _q(ROTATION_ERROR, ACCURACY_Q))
        if rid == GAME_ROTATION_VECTOR:
            drift = self.game_drift * (t_ns - self.game_ref_ns) / 1e9
            tilt_x, tilt_y = self.game_tilt.at(t_ns)
            error = _mul(_exp((tilt_x, tilt_y, 0.0)), _exp((0.0, 0.0, drift - self.game_heading)))
            return self._quaternion(_mul(error, truth.orientation))
        if rid == GYROSCOPE:
            rate = list(truth.rate)
            if rng is not None:
                dt = (t_ns - self.gyro_walk_ns) / 1e9
                walk, white = rng.standard_normal(3), rng.standard_normal(3)
                self.gyro_offset = [b + GYRO_WALK * math.sqrt(dt) * float(z) for b, z in zip(self.gyro_offset, walk)]
                rate = [r + b + GYRO_NOISE * float(z) for r, b, z in zip(rate, self.gyro_offset, white)]
            self.gyro_walk_ns = t_ns
            return struct.pack("<3h", *(_q(_clip(r, GYRO_RANGE), REPORTS[rid].q) for r in rate))
        force = list(truth.specific_force)
        if rng is not None:
            force = [f + b + ACCEL_NOISE * float(z) for f, b, z in zip(force, self.accel_offset,
                                                                         rng.standard_normal(3))]
        return struct.pack("<3h", *(_q(_clip(f, ACCEL_RANGE), REPORTS[rid].q) for f in force))

    @staticmethod
    def _quaternion(q: Sequence[float]) -> bytes:
        """(w, x, y, z) as SH-2 sends it: i, j, k, real at Q14, real part not negative, normalised."""
        norm = math.sqrt(sum(c * c for c in q))
        sign = -1.0 if q[0] < 0 else 1.0
        w, x, y, z = (sign * c / norm for c in q)
        return struct.pack("<4h", *(_q(c, 14) for c in (x, y, z, w)))

    @staticmethod
    def _name(channel: int, cargo: bytes) -> str:
        """A write the model does not act on, named for its log."""
        where = CHANNELS[channel]
        if not cargo:
            return f"{where}: an empty packet"
        if channel == EXECUTABLE:
            return f"{where}: {EXECUTABLE_NAMES.get(cargo[0], f'command {cargo[0]}')}"
        if channel == CONTROL:
            name = CONTROL_NAMES.get(cargo[0], f"report 0x{cargo[0]:02x}")
            if cargo[0] == 0xF2 and len(cargo) > 2:
                name += f" ({COMMAND_NAMES.get(cargo[2], f'command {cargo[2]}')})"
            return f"{where}: {name}"
        return f"{where}: {cargo.hex()}"
