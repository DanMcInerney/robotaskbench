"""u-blox's ZED-F9P GNSS receiver on its own USB port, as ROS's `ublox_gps` 2.3.0 reads it unmodified, with
`config_on_startup: false`: the receiver already solves five times a second, as its owner saved in it.

It speaks UBX (the F9 interface description, protocol 27.31) and sends one message, UBX-NAV-PVT, once asked (CFG-MSG).
It refuses every other setting (ACK-NAK), which a real one would take. NMEA is off. A fix's error drifts over a minute
or so, with a little noise from fix to fix (`SKIES`: RTB's). Fixes carry the wall's time, which is the robot's clock.
"""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from ..hosts.links import Accepted, Refusal, Taken, usb_ns
from .stream_port import STAMP, StreamPort

HZ = 5
PERIOD_NS = 1_000_000_000 // HZ
LATE_NS = 80_000_000  # from a fix's instant to its last byte at the driver (assumed)
ORIGIN = (39.1031, -84.5120, 150.0)  # latitude, longitude and height (m) of every world's (0, 0, 0)
METRES_A_DEGREE = 111_320.0
_PVT = (0x01, 0x07)
_VERSION = b"".join(text.ljust(size, b"\0") for text, size in (
    (b"EXT CORE 1.00 (94e56e)", 30), (b"00190000", 10), (b"ROM BASE 0x118B2060", 30), (b"FWVER=HPG 1.32", 30),
    (b"PROTVER=27.31", 30), (b"MOD=ZED-F9P", 30), (b"GPS;GLO;GAL;BDS", 30), (b"QZSS", 30)))


@dataclass(frozen=True)
class Sky:
    """How good the fixes are: one standard deviation of the drift, east and north, and its time constant, one of the
    noise, and NAV-PVT's satellites and flags (1 a fix, 2 corrected, 0x80 the carrier's phase solved)."""

    drift_m: float
    lasts_s: float
    noise_m: float
    satellites: int
    flags: int


SKIES = {"rtk": Sky(0.01, 60.0, 0.004, 24, 0x83), "field": Sky(0.6, 60.0, 0.03, 22, 0x01),
         "urban_canyon": Sky(2.0, 40.0, 0.15, 11, 0x01)}
UP = 1.6  # a height's error, as a multiple of the place's


def message(kind: tuple[int, int], payload: bytes) -> bytes:
    body = struct.pack("<BBH", *kind, len(payload)) + payload
    a = b = 0
    for byte in body:
        a = (a + byte) & 0xFF
        b = (b + a) & 0xFF
    return b"\xb5\x62" + body + bytes([a, b])


def fix(utc_ns: int, sky: Sky, enu: np.ndarray | None, velocity: np.ndarray, error_m: float) -> bytes:
    """UBX-NAV-PVT at the Unix time `utc_ns`: a 3D fix at `enu` (metres east, north and up of ORIGIN), or none."""
    second, nanosecond = divmod(utc_ns, 1_000_000_000)
    now = datetime.fromtimestamp(second, UTC)
    week_ms = (now.isoweekday() % 7 * 86_400 + now.hour * 3600 + now.minute * 60 + now.second) * 1000 + nanosecond // 1_000_000
    lat, lon, up = ORIGIN
    where = (0, 0, 0) if enu is None else (
        round((lon + enu[0] / (METRES_A_DEGREE * math.cos(math.radians(lat)))) * 1e7),
        round((lat + enu[1] / METRES_A_DEGREE) * 1e7), round((up + enu[2]) * 1000))
    east, north, rise = velocity if enu is not None else (0.0, 0.0, 0.0)
    speed, course = math.hypot(east, north), math.degrees(math.atan2(east, north)) % 360
    off = 0xFFFFFFFF if enu is None else round(error_m * 1000)
    return message(_PVT, struct.pack(
        "<IHBBBBBBIiBBBBiiiiIIiiiiiIIHHIiHH", week_ms, now.year, now.month, now.day, now.hour, now.minute, now.second,
        0x37, 30, nanosecond, 0 if enu is None else 3, 0 if enu is None else sky.flags, 0xE0, 0 if enu is None else sky.satellites,
        *where, where[2], off, off if enu is None else round(off * UP), round(north * 1000), round(east * 1000), round(-rise * 1000),
        round(speed * 1000), round(course * 1e5), 80, 500_000, 9999 if enu is None else 150, 0, 0, 0, 0, 0))


class Port(StreamPort):
    """The tty's side. It hears no more until it has answered."""

    def __init__(self, fixes):
        super().__init__(fixes)
        self._every = self._count = 0  # every nth fix is sent, 0 for none
        self._rx = bytearray()

    def _say(self, data: bytes) -> None:
        self._read += usb_ns(len(data))
        self._due.put(self._read, data)

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + usb_ns(len(data))
        self._rx += data
        rx, results = self._rx, []
        while len(rx) >= 2:
            start = rx.find(b"\xb5\x62")
            if start:
                skip = len(rx) - (rx[-1] == 0xB5) if start < 0 else start
                results.append(Refusal(f"the receiver has no command {bytes(rx[:min(skip, 16)]).hex()}"))
                del rx[:skip]
                continue
            if len(rx) < 6 or len(rx) < (size := struct.unpack_from("<H", rx, 4)[0] + 8):
                break
            whole = bytes(rx[:size])
            del rx[:size]
            kind = whole[2], whole[3]
            if message(kind, whole[6:-2]) != whole:
                results.append(Refusal("a message's checksum is wrong"))
                continue
            if kind == (0x0A, 0x04):
                self._say(message(kind, _VERSION))
            elif kind[0] == 0x06:
                rate = kind == (0x06, 0x01) and size == 11 and whole[6:8] == bytes(_PVT)
                if rate:
                    self._every, self._count = whole[8], 0
                self._say(message((0x05, int(rate or kind == (0x06, 0x02))), bytes(kind)))
            results.append(Accepted())
        return results

    def _keep(self, at: int, data: bytes) -> None:
        self._count += 1
        if self._every and self._count % self._every == 0:
            super()._keep(at, data)


class ZedF9P:
    """The receiver and its antenna. `covered(antenna)` is the share of the sky over a point that is hidden."""

    DENIED = 0.95  # no fix from this share covered

    def __init__(self, mode: str, packets, covered: Callable[[np.ndarray], float], rng: np.random.Generator):
        if mode not in SKIES:
            raise ValueError(f"no GPS setting {mode!r}: one of {', '.join(SKIES)}")
        self.sky, self.packets, self.covered, self.rng = SKIES[mode], packets, covered, rng
        self.drift = rng.standard_normal(3)  # in standard deviations: it is off already as it starts
        self.count = -1
        self.newest: tuple[float, float, float] | None = None  # latitude, longitude and height

    def measure(self, t_ns: int, antenna: np.ndarray, velocity: np.ndarray) -> None:
        if (count := t_ns // PERIOD_NS) == self.count:
            return
        self.count = count
        keeps = math.exp(-1 / (HZ * self.sky.lasts_s))
        self.drift = keeps * self.drift + math.sqrt(1 - keeps * keeps) * self.rng.standard_normal(3)
        hidden = self.covered(antenna)
        worse = 1 + hidden
        enu = None
        if hidden < self.DENIED:
            each = np.array([1.0, 1.0, UP])
            enu = antenna + (self.drift * self.sky.drift_m * worse + self.rng.standard_normal(3) * self.sky.noise_m) * each
            lat, lon, up = ORIGIN
            self.newest = (lat + enu[1] / METRES_A_DEGREE, lon + enu[0] / (METRES_A_DEGREE * math.cos(math.radians(lat))), up + enu[2])
        else:
            self.newest = None
        self.packets.put(STAMP.pack(t_ns + LATE_NS) + fix(time.time_ns(), self.sky, enu, velocity + self.rng.standard_normal(3) * 0.05,
                                                        self.sky.drift_m * worse * math.sqrt(2)))
