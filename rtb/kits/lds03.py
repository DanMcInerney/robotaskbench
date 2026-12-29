"""The LDS-03 (Coin D4), the TurtleBot3 Burger's lidar, as `coin_d4_driver` 1.0.1 (79d1833) reads it unmodified: the
head, `LDS03`, and the tty's side, `Port`.

The packet (the driver's `lidar_data_processor.cpp`, version 4, intensity on), little-endian: `AA 55 | CT | LSN | FSA |
LSA | CS | LSN x 3 bytes`. CT's bit 0 marks a ring's start packet, its bits 7..1 are the scan frequency in 0.1 Hz. FSA
and LSA are the first and last sample's angles, `(degrees x 64) << 1 | 1`. A sample is `quality[5:0] << 2 | exp`,
`distance[5:0] << 2 | quality[7:6]`, `distance >> 6`, in mm.

Derived: a start packet carries one sample, since the driver takes each of its samples for a ring's first, and sample j
is measured at (j + 1) x 360/N degrees clockwise of `base_scan`'s +x, where alone the driver's scan is right.
"""

from __future__ import annotations

import struct
from collections import deque
from collections.abc import Callable

import numpy as np

from ..hosts.links import Refusal, Taken, taken, wire_ns
from .stream_port import STAMP, StreamPort
from .surfaces import Floors, Reach, Returns

BAUD = 230_400  # the driver's, which opens the port, though the e-Manual states 115200 for the head
HZ_X10 = 100  # CT's units: 10.0 Hz
PER_PACKET = 25  # assumed, as is PACKETS: a field report gives 25 a packet and 16-17 packets a turn at 10.03 Hz
PACKETS = 16
N = 1 + PACKETS * PER_PACKET  # samples in a ring, the start packet's one included
SAMPLE_NS = 100_000_000 // N
QUALITY = 200  # in range (assumed): above the driver's 65, under which it drops a near return
RANGE_M = (0.05, 12.0)  # outside it a sample is distance 0 (ROBOTIS's e-Manual, appendix_lds_03)
# the range error's sd, under NEAR_M and from it: the e-Manual's ±10 mm and ±20 mm, taken as two of them (assumed)
NEAR_M = 1.0
SIGMA_M = (0.005, 0.010)
BRIDGE_NS = 1_000_000  # the USB serial bridge's latency (assumed)
START = bytes.fromhex("AA55F00F")  # the driver's lidar_information.hpp
STOP = bytes.fromhex("AA55F50A")
COMMAND_NS = BRIDGE_NS + wire_ns(4, BAUD)  # a command's way to the head
STEP_DEG = 360.0 / N


def angle_field(deg_cw: float) -> int:
    """FSA or LSA for a sample at `deg_cw` degrees clockwise."""
    return ((int(round(deg_cw * 64)) % (360 * 64)) << 1) | 1


def sample(mm: int, quality: int) -> bytes:
    return bytes([((quality & 0x3F) << 2), ((mm & 0x3F) << 2) | (quality >> 6), mm >> 6])


def packet(ct: int, angles_cw: list[float], mms: list[int]) -> bytes:
    """CT, and each sample's angle (degrees clockwise) and distance (mm, 0 for no return)."""
    body = b"".join(sample(mm, QUALITY if mm else 0) for mm in mms)
    fsa, lsa = angle_field(angles_cw[0]), angle_field(angles_cw[-1])
    cs = 0x55AA ^ fsa ^ (ct | len(mms) << 8) ^ lsa
    for i in range(0, len(body), 3):
        cs ^= body[i] ^ (body[i + 1] | body[i + 2] << 8)
    return struct.pack("<HBBHHH", 0x55AA, ct, len(mms), fsa, lsa, cs) + body


def ring() -> list[tuple[int, list[int]]]:
    """A ring's packets: (CT, the sample indices it carries)."""
    out = [((HZ_X10 << 1) | 1, [0])]
    for p in range(PACKETS):
        out.append((0, list(range(1 + p * PER_PACKET, 1 + (p + 1) * PER_PACKET))))
    return out


RING = ring()


def millimetres(ranges_m: np.ndarray) -> list[int]:
    """A packet's distances: 0 outside the head's range, or for no hit (inf)."""
    lo, hi = RANGE_M
    return [int(round(r * 1000)) if lo <= r <= hi else 0 for r in ranges_m.tolist()]


# The e-Manual states 12 m, and resistance to 60,000 lux, more than any of RTB's light. White at 0.8 is assumed.
REACH = Reach(reflectance=0.8, dark_m=RANGE_M[1], bright_m=RANGE_M[1])


class Raycaster:
    """Ranges (m) from a MuJoCo site, in its xy plane, at angles clockwise of its +x (rad), from its pose now. A return
    weaker than the head reports is inf. The head doesn't see `exclude_body`, the robot's."""

    reach, far_m = REACH, RANGE_M[1] * 2

    def __init__(self, model, data, site: str, floors: Floors, exclude_body: int = -1):
        self.data, self.site = data, model.site(site).id
        self.returns = Returns(model, data, floors, self.reach, exclude_body)

    def __call__(self, angles_cw: np.ndarray) -> np.ndarray:
        local = np.stack([np.cos(-angles_cw), np.sin(-angles_cw), np.zeros(len(angles_cw))], axis=1)
        vec = local @ self.data.site_xmat[self.site].reshape(3, 3).T
        dist, share = self.returns(self.data.site_xpos[self.site].copy(), vec, self.far_m)
        return np.where(share >= 1.0, dist, np.inf)


COMMAND = struct.Struct("<q4s")  # a command on the port's stream: the ns the driver wrote it, then its bytes


def stream_sink(packets) -> Callable[[int, bytes], None]:
    """A stream with no room drops the packet, as a USB bridge's overrun would, and counts it (`packets.dropped`)."""
    return lambda at, data: packets.put(STAMP.pack(at) + data)


class LDS03:
    """A ring of 401 samples every 0.1 s from the start command to the stop. `sink(arrival ns, bytes)` gets each packet
    as its last byte reaches the driver's tty. `ring` is the newest whole ring: its last sample's ns, and its mm."""

    def __init__(self, cast: Callable[[np.ndarray], np.ndarray], sink: Callable[[int, bytes], None],
                 noise: np.random.Generator | None = None):
        self.cast = cast
        self.sink = sink
        self.noise = noise  # None measures exactly
        self.since: int | None = None  # when it began to spin, None at rest
        self.measured = 0  # packets measured since it began
        self.wire_free = 0  # when the line is next idle
        self.pending: deque[tuple[int, bytes]] = deque()  # commands on their way: (arrival, command)
        self.log: list[tuple[int, str, object]] = []
        self.ring: tuple[int, list[int]] | None = None
        self._filling = [0] * N  # the ring being measured

    def command(self, t_ns: int, cmd: bytes) -> None:
        self.log.append((t_ns, "command", cmd.hex()))
        self.pending.append((t_ns + COMMAND_NS, cmd))

    def _last_sample_ns(self) -> int:
        r, p = divmod(self.measured, len(RING))
        return self.since + (r * N + RING[p][1][-1] + 1) * SAMPLE_NS

    def measure(self, t_ns: int) -> None:
        """All that has happened by `t_ns`, from the pose now. Of two at one time, a packet comes before a
        command."""
        never = t_ns + 1
        while True:
            sampled = never if self.since is None else self._last_sample_ns()
            command = self.pending[0][0] if self.pending else never
            now = min(sampled, command)
            if now > t_ns:
                return
            if now == sampled:
                self._packet(now)
            elif self.pending.popleft()[1] == STOP:
                self.since = None
            elif self.since is None:
                self.since, self.measured = now, 0

    def _packet(self, last: int) -> None:
        ct, js = RING[self.measured % len(RING)]
        angles = [(j + 1) * STEP_DEG for j in js]
        ranges = self.cast(np.radians(angles))
        if self.noise is not None:  # one draw a sample, hit or not, so a seed's packets are the same every run
            ranges = ranges + self.noise.standard_normal(len(ranges)) * np.where(ranges < NEAR_M, *SIGMA_M)
        mms = millimetres(ranges)
        self._filling[js[0]:js[-1] + 1] = mms
        if js[-1] == N - 1:
            self.ring = (last, list(self._filling))
        data = packet(ct, angles, mms)
        start = max(last, self.wire_free)
        self.wire_free = start + wire_ns(len(data), BAUD)
        self.sink(self.wire_free + BRIDGE_NS, data)
        self.log.append((self.wire_free + BRIDGE_NS, "packets", 1))
        self.measured += 1


class Port(StreamPort):
    def __init__(self, packets, commands):
        super().__init__(packets)
        self._commands = commands
        self._rx = bytearray()

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + wire_ns(len(data), BAUD)
        self._rx += data
        results: list[Taken] = []
        while self._rx:
            if skip := _begins(self._rx):
                results.append(Refusal(f"the LDS-03 has no command {bytes(self._rx[:skip]).hex()}"))
                del self._rx[:skip]
            elif len(self._rx) < 4:
                break
            else:
                results.append(taken(self._put, t_ns, bytes(self._rx[:4])))
                del self._rx[:4]
        return results

    def _put(self, t_ns: int, cmd: bytes) -> None:
        if not self._commands.put(COMMAND.pack(t_ns, cmd)):
            raise RuntimeError("the head's commands have no room: the physics has taken none for seconds")


def _begins(rx: bytearray) -> int:
    """Where in `rx` a command may begin, or its end."""
    return next((i for i in range(len(rx)) if any(cmd.startswith(rx[i:i + 4]) for cmd in (START, STOP))), len(rx))
