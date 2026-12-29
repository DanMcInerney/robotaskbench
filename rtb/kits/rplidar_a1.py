"""Slamtec's RPLidar A1M8, the Stretch 3's, as Slamtec's own driver reads it: the head, `RPLidarA1`, and the tty's side,
`Port`.

The protocol is Slamtec's "Interface Protocol and Application Notes" for the S and A series. The `Boost` mode's 8,000
samples a second come as "ultra capsules", 32 groups of three samples in 32 bits: a distance of 12 bits and two of 10
from their neighbours. The other forms, too slow for that rate, are not modelled.

The head measures by triangulation: its beam leaves `BESIDE_M` beside the axis and `TURNED` from it, which the driver
undoes sample by sample. So rays go from the axis to where the driver will put the samples, and each sample takes the
ray nearest its own beam.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable

import numpy as np

from ..hosts.links import Accepted, Arrivals, Refusal, Taken, wire_ns
from .rplidar import answer, requests
from .stream_port import STAMP, StreamPort

BAUD = 115_200
SAMPLES_HZ, TURN_HZ = 8_000, 5.5  # the A1's usual turn, clockwise
GROUPS = 32
CAPSULE = 3 * GROUPS  # samples
CAPSULE_BYTES = 4 + 4 * GROUPS
SAMPLE_NS = 1_000_000_000 // SAMPLES_HZ
STEP = 2.0 * math.pi * TURN_HZ / SAMPLES_HZ  # rad a sample
RANGE_M = (0.15, 12.0)
SIGMA, SIGMA_LEAST_M = 0.005, 0.0005  # the A1's stated 1 %, taken as two standard deviations
BESIDE_M, TURNED = 0.02401, math.radians(8.0)  # from the driver's own correction
START, STOP = b"\x01", b"\x00"  # the port's orders to the head, after `STAMP`

# a 12-bit distance: (code, least mm, level), from each value up in steps of 2 ** level
SCALES = ((3328, 1 << 14, 4), (1792, 1 << 12, 3), (1280, 1 << 11, 2), (512, 1 << 9, 1), (0, 0, 0))
NONE = 0x1FF  # a difference that says no return


def scaled(mm: int) -> tuple[int, int, int]:
    """A distance's 12 bits, their level, and the distance they say."""
    for code, least, level in SCALES:
        if mm >= least:
            up = (mm - least) >> level
            return code + up, level, least + (up << level)
    raise ValueError(mm)


def capsule(start_q6: int, first: bool, mms: list[int], after: int) -> bytes:
    """A capsule: its first sample's angle (1/64 degree, clockwise), whether it begins a scan, its 96 distances in mm
    (0: no return), and the next capsule's first."""
    words = []
    majors = [scaled(mm) for mm in (*mms[::3], after)]
    for g in range(GROUPS):
        (code, level, base), (_, level2, base2) = majors[g], majors[g + 1]
        if not base and base2:
            base, level = base2, level2
        near = []
        for mm, to, by in ((mms[3 * g + 1], base, level), (mms[3 * g + 2], base2, level2)):
            off = (mm - to) >> by if mm else NONE
            near.append((off if -511 <= off < NONE else NONE) & 0x3FF)
        words.append(near[1] << 22 | near[0] << 12 | code)
    body = struct.pack(f"<H{GROUPS}I", start_q6 | first << 15, *words)
    check = 0
    for b in body:
        check ^= b
    return bytes([0xA0 | check & 0xF, 0x50 | check >> 4]) + body


class RPLidarA1:
    """The head. `cast(angles)` gives metres at angles clockwise of its frame's x, half a turn from the driver's zero.
    `sink(arrival, bytes)` takes each capsule."""

    def __init__(self, cast: Callable[[np.ndarray], np.ndarray], sink: Callable[[int, bytes], None],
                 noise: np.random.Generator | None = None):
        self.cast, self.sink, self.noise = cast, sink, noise
        self.since: int | None = None  # when it began to scan
        self.sent = 0
        self.free = 0
        self.held: tuple[int, list[int]] | None = None  # goes once the next capsule's first is known

    def command(self, t_ns: int, what: bytes) -> None:
        self.since = t_ns if what == START else None
        self.sent, self.held = 0, None

    def measure(self, t_ns: int) -> None:
        """Every capsule whose last sample has fallen by `t_ns`, measured from the pose now."""
        while self.since is not None and self.since + (self.sent + 1) * CAPSULE * SAMPLE_NS <= t_ns:
            start = self.sent * CAPSULE * STEP
            mms = self._samples(start % (2.0 * math.pi))
            if self.held is not None:
                angle, before = self.held
                data = capsule(angle, self.sent == 1, before, mms[0])
                self.free = max(self.free, self.since + (self.sent + 1) * CAPSULE * SAMPLE_NS) + wire_ns(len(data), BAUD)
                self.sink(self.free, data)
            self.held = int(math.degrees(start) * 64.0) % (360 * 64), mms
            self.sent += 1

    def _samples(self, start: float) -> list[int]:
        beams = start + STEP * np.arange(CAPSULE)
        ahead = math.ceil((TURNED + 0.2) / STEP)  # the driver puts a sample up to 8 degrees behind its beam
        seen = start + STEP * np.arange(-ahead, CAPSULE + ahead)
        far = self.cast(seen + math.pi)
        beam_of = seen + TURNED - np.arcsin(np.minimum(BESIDE_M / np.maximum(far, BESIDE_M), 1.0))
        nearest = np.abs(beam_of[None, :] - beams[:, None]).argmin(axis=1)
        far = far[nearest]
        if self.noise is not None:
            far = far + self.noise.standard_normal(CAPSULE) * np.maximum(SIGMA * np.where(np.isfinite(far), far, 0.0), SIGMA_LEAST_M)
        lo, hi = RANGE_M
        return [round(r * 1000) if lo <= r <= hi else 0 for r in far.tolist()]


MODES = (("Standard", 500, 0x81), ("Express", 250, 0x82), ("Boost", 125, 0x84), ("Sensitivity", 125, 0x84), ("Stability", 200, 0x84))
MODEL, FIRMWARE, HARDWARE = 24, (1, 29), 7  # an A1M8's
SERIAL = bytes.fromhex("52544221") * 4


class Port(StreamPort):
    def __init__(self, capsules, orders):
        super().__init__(capsules)
        self._orders = orders
        self._rx = bytearray()
        self._free = 0  # when the wire has carried the answers
        self._scanning = False

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + wire_ns(len(data), BAUD)
        self._rx += data
        return [self._request(whole[1], whole[3:-1]) if whole[0] == 0xA5 else Refusal(f"no request: {whole.hex()}")
                for whole in requests(self._rx)]

    def _request(self, code: int, payload: bytes) -> Taken:
        if code == 0x25:  # stop
            self._scan(False)
        elif code == 0x50:
            self._say(answer(4, struct.pack("<4B", MODEL, FIRMWARE[1], FIRMWARE[0], HARDWARE) + SERIAL))
        elif code == 0x52:
            self._say(answer(6, struct.pack("<BH", 0, 0)))
        elif code == 0x59:
            self._say(answer(0x15, struct.pack("<2H", MODES[0][1], MODES[1][1])))
        elif code == 0x84:
            return self._configured(payload)
        elif code == 0x82 and payload and payload[0] < len(MODES) and MODES[payload[0]][2] == 0x84:
            self._say(answer(0x84, b"", repeats=True, size=CAPSULE_BYTES))
            self._scan(True)
        elif code not in (0x40, 0xF0, 0xFF):  # a reset, the motor's speed and its board: no answer
            return Refusal(f"the A1 has no request {code:#x} {payload.hex()} here")
        return Accepted()

    def _configured(self, payload: bytes) -> Taken:
        """A setting (request 0x84): the scan modes."""
        kind = int.from_bytes(payload[:4], "little")
        mode = int.from_bytes(payload[4:6], "little") if len(payload) >= 6 else 0
        name, us, form = MODES[mode] if mode < len(MODES) else MODES[0]
        said = {0x70: struct.pack("<H", len(MODES)), 0x71: struct.pack("<I", us << 8), 0x74: struct.pack("<I", int(RANGE_M[1]) << 8),
                0x75: bytes([form]), 0x7C: struct.pack("<H", 3), 0x7F: name.encode() + b"\0"}.get(kind)
        if said is None:
            return Refusal(f"the A1 has no setting {kind:#x} here")
        self._say(answer(0x20, struct.pack("<I", kind) + said))
        return Accepted()

    def _say(self, frame: bytes) -> None:
        self._free = max(self._free, self._read) + wire_ns(len(frame), BAUD)
        self._due.put(self._free, frame)

    def _scan(self, on: bool) -> None:
        self._take()
        waiting, self._due = self._due.due(math.inf), Arrivals()
        for at, data in waiting:
            if len(data) != CAPSULE_BYTES:  # an answer
                self._due.put(at, data)
        self._scanning = on
        self._orders.put(STAMP.pack(self._read) + (START if on else STOP))

    def _keep(self, at: int, data: bytes) -> None:
        if self._scanning:
            super()._keep(max(at, self._free), data)
