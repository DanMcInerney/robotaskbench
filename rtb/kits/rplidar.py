"""Slamtec's RPLIDAR A3, as ROS's `rplidar_ros` 2.1.0 (Slamtec's SDK 1.12.0) reads it unmodified: the head, `A3`, and
the tty's side, `Port`.

It speaks Slamtec's "RPLIDAR interface protocol" in the driver's `Standard` mode, whose 16-bit distances (1/4 mm) end at
16 m. Angles are in 1/64 degrees, clockwise from above. The A3's figures are its datasheet's, from memory. The driver
cannot run Slamtec's time-of-flight heads (the S1 and after): its `startMotor` never returns for them.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Iterator

import numpy as np

from ..hosts.links import Accepted, Refusal, Taken, wire_ns
from .lds03 import Raycaster
from .stream_port import STAMP, StreamPort
from .surfaces import Reach

BAUD = 256_000
HZ, TURN = 10, 400  # turns a second, and samples a turn
SAMPLES = 16  # measured and sent together: 4 ms of them
SAMPLE_NS = 1_000_000_000 // (HZ * TURN)
RANGE_M = (0.2, 16.0)  # in this mode
ACCURACY = ((3.0, 5.0), (0.01, 0.02, 0.025))  # a share of the range: up to 3 m, up to 5 m, beyond
# 10 m on a black target (0.1) lies on nearly the same curve. The same reach in daylight is assumed.
REACH = Reach(reflectance=0.9, dark_m=25.0, bright_m=25.0)
BRIDGE_NS = 1_000_000  # the USB serial bridge's latency (assumed)

_STOP, _SCAN, _RESET, _INFO, _HEALTH, _CONF, _BOARD = 0x25, 0x20, 0x40, 0x50, 0x52, 0x84, 0xFF
# model A3M1, firmware 1.29, hardware 6, and RTB's serial number
_ABOUT = bytes([0x31, 29, 1, 6]) + bytes.fromhex("52544200000000000000000000000001")
_CONFIGURATION = {  # what 0x84 asks: how many modes and which is usual, then the one mode's own
    0x70: struct.pack("<H", 1), 0x7C: struct.pack("<H", 0),
    0x71: struct.pack("<I", round(256e6 / (HZ * TURN))), 0x74: struct.pack("<I", round(256 * RANGE_M[1])),
    0x75: b"\x81", 0x7F: b"Standard\0"}
QUALITY = 47  # of a return (assumed), the driver's intensity
SPIN, REST = b"\x01", b"\x00"  # the port's words to the head


class Seen(Raycaster):
    """What answers the head from a site's plane, clockwise from its +x."""

    reach, far_m = REACH, RANGE_M[1] * 1.1


def answer(kind: int, data: bytes, repeats: bool = False, size: int | None = None) -> bytes:
    return b"\xa5\x5a" + struct.pack("<IB", (len(data) if size is None else size) | (repeats << 30), kind) + data


def samples(first: int, ranges_m: np.ndarray) -> bytes:
    """The turn's samples from its `first` on, at `ranges_m` metres, inf for no return."""
    at = np.arange(first, first + len(ranges_m))
    seen = np.isfinite(ranges_m)
    out = np.empty(len(at), dtype=[("quality", "u1"), ("angle", "<u2"), ("distance", "<u2")])
    out["quality"] = np.where(seen, QUALITY << 2, 0) | np.where(at == 0, 0b01, 0b10)
    out["angle"] = np.round(at * (360 * 64 / TURN)).astype(int) << 1 | 1
    out["distance"] = np.round(np.where(seen, ranges_m, 0.0) * 4000)
    return out.tobytes()


def requests(rx: bytearray) -> Iterator[bytes]:
    """Slamtec's whole requests at the front of `rx`, taken off it, and the bytes between them that begin none."""
    while rx:
        size = 2
        if rx[0] != 0xA5:
            size = rx.find(0xA5) if 0xA5 in rx else len(rx)
        elif len(rx) > 1 and rx[1] & 0x80:  # with a payload
            size = rx[2] + 4 if len(rx) > 2 else 4
        if len(rx) < size:
            return
        whole = bytes(rx[:size])
        del rx[:size]
        yield whole


class Port(StreamPort):
    """It answers the driver itself, tells the head over `commands` to scan or rest, and passes on the samples while it
    scans."""

    def __init__(self, packets, commands):
        super().__init__(packets)
        self._commands = commands
        self._rx = bytearray()
        self._now = 0  # when the wire has carried the answers
        self._scanning = False

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + wire_ns(len(data), BAUD)
        self._now = self._read + BRIDGE_NS
        self._rx += data
        results: list[Taken] = []
        for whole in requests(self._rx):
            if whole[0] != 0xA5:
                results.append(Refusal(f"the RPLIDAR has no request {whole[:16].hex()}"))
            elif len(whole) > 2 and np.bitwise_xor.reduce(np.frombuffer(whole, np.uint8)):
                results.append(Refusal("a request's checksum is wrong"))
            else:
                self._request(whole[1], whole[3:-1])
                results.append(Accepted())
        self._read = self._now - BRIDGE_NS  # it hears no more until it has answered
        return results

    def _say(self, data: bytes) -> None:
        self._now += wire_ns(len(data), BAUD)
        self._due.put(self._now + BRIDGE_NS, data)

    def _spin(self, on: bool) -> None:
        self._scanning = on
        if not self._commands.put(SPIN if on else REST):
            raise RuntimeError("the head's commands have no room: the physics has taken none for seconds")

    def _request(self, command: int, payload: bytes) -> None:
        if command in (_STOP, _RESET):
            self._spin(False)
        elif command == _INFO:
            self._say(answer(0x04, _ABOUT))
        elif command == _HEALTH:
            self._say(answer(0x06, bytes(3)))
        elif command == _BOARD:
            self._say(answer(0xFF, struct.pack("<I", 1)))
        elif command == _CONF and len(payload) >= 4 and (value := _CONFIGURATION.get(kind := payload[0])) is not None:
            self._say(answer(0x20, struct.pack("<I", kind) + value))
        elif command == _SCAN:
            self._say(answer(0x81, b"", repeats=True, size=5))
            self._spin(True)
        # a motor speed gets no answer and changes nothing (RTB's), and a request it doesn't have gets none

    def _keep(self, at: int, data: bytes) -> None:
        if self._scanning:
            super()._keep(at, data)


class A3:
    """The head. `cast(angles)` gives metres at angles in radians clockwise from its zero, inf for no return. Each lot
    of samples is cast from where the head is when `measure` finds it due."""

    def __init__(self, cast: Callable[[np.ndarray], np.ndarray], packets, commands, noise: np.random.Generator):
        self.cast, self.packets, self.commands, self.noise = cast, packets, commands, noise
        self.since: int | None = None  # when it began to scan
        self.measured = 0  # lots of samples since then
        self.newest: tuple[int, np.ndarray] | None = None  # the last whole turn, and when it ended
        self._turn = np.full(TURN, np.inf)

    def measure(self, t_ns: int) -> None:
        while (word := self.commands.take()) is not None:
            self.since, self.measured = (t_ns if word == SPIN else None), 0
        while self.since is not None and (last := self.since + (self.measured + 1) * SAMPLES * SAMPLE_NS) <= t_ns:
            first = self.measured * SAMPLES % TURN
            ranges = self.cast((first + np.arange(SAMPLES)) * (2 * np.pi / TURN))
            off = np.choose(np.searchsorted(ACCURACY[0], ranges), ACCURACY[1]) / 2  # two standard deviations: assumed
            ranges = ranges + self.noise.standard_normal(SAMPLES) * np.where(np.isfinite(ranges), ranges, 0) * off
            ranges = np.where((ranges >= RANGE_M[0]) & (ranges <= RANGE_M[1]), ranges, np.inf)
            self._turn[first:first + SAMPLES] = ranges
            if first + SAMPLES == TURN:
                self.newest = last, self._turn.copy()
            data = samples(first, ranges)
            self.packets.put(STAMP.pack(last + wire_ns(len(data), BAUD) + BRIDGE_NS) + data)
            self.measured += 1
