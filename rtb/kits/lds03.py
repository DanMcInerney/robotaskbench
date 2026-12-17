"""The LDS-03 (Coin D4), the TurtleBot3 Burger's lidar since 2025, as its driver reads it: the packet codec and the
device behind its tty. The driver, `coin_d4_driver` 1.0.1 (79d1833), runs
unmodified in the robot's container and reads this device through a `PtyLink` (rtb/hosts/links.py) at `/dev/tb3_lidar`.
Its specification is the probe's (spikes/tb3-lds03/lds03.py, measured against the driver: P5). The device is in two halves,
since the head needs the physics and the tty must answer whatever the physics is doing: the head, `LDS03`, in the physics process, and the tty's side, `Port`, in the devices process.

**The packet** (read: the driver's `lidar_data_processor.cpp`, `wait_package`; version 4, intensity on, 230,400 8N1):
`AA 55 | CT | LSN | FSA | LSA | CS | LSN x 3 bytes`, little-endian 16-bit fields.
- CT bit 0 marks a ring's start packet; its bits 7..1 are the scan frequency in 0.1 Hz (100 at 10 Hz).
- FSA and LSA are the first and last sample's angles, `(degrees x 64) << 1 | 1`; the driver requires the check bit.
- A sample is `quality[5:0] << 2 | exp`, `distance[5:0] << 2 | quality[7:6]`, `distance >> 6`, distance in mm.
- CS is the driver's 16-bit XOR: `0x55AA ^ FSA ^ (CT | LSN << 8) ^ LSA ^` each sample's `b0 ^ (b1 | b2 << 8)`.
- A ring-start packet carries one sample (derived: the driver flags each sample of a ring-start packet as a ring's
  first, and a ring of one sample publishes nothing). A ring is that one and 16 packets of 25: 401 samples at 10 Hz
  (assumed; 25 a packet and 16-17 packets a revolution at 10.03 Hz are the field report's).

**The commands.** `AA 55 F0 0F` starts the stream, `AA 55 F5 0A` stops it. Any other byte string is the driver's
fault, and refused (`Commands`). A command acts when it reaches the head: through the USB serial bridge
(`BRIDGE_NS`), then its four bytes on the wire.

**Rotation and zero**: sample `j` of a ring is measured at
`(j + 1) x 360/N` degrees clockwise of `base_scan`'s +x, the one arrangement in which the pinned driver's scan is right
in `base_scan`.

**The model** (`LDS03`). The kit calls `measure(t)` after each physics step: every packet whose last sample falls by
t is ray-cast then, all its samples from the pose at t (batched per packet: `Raycaster`, MuJoCo's `mj_multiRay` from
the lidar's site), and given to the `sink` with its last byte's arrival: its transmission starts once its last sample is
measured and the line is free, takes its wire time (`links.wire_ns`), and the USB serial bridge adds `BRIDGE_NS` (assumed
1 ms; which bridge the LDS-03 uses is research question 2). A packet is delivered whole at that time (the design's
decision 12), by the `Port`, from the stream the sink fills, and the driver's commands go the other way on a stream of
the `Port`'s, which the kit hands the head's `command` before each `measure`. Each distance is the ray's plus the head's range error (`SIGMA_M`), drawn from `noise` (the episode's
seeded stream: one draw a sample, in measuring order, hit or not, so a seed's packets are the same every run; none
for a bench, which measures exactly), then rounded to the packet's mm. Out of range (`RANGE_M`, the e-Manual's
0.05 to 12 m) is distance 0 and quality 0, which the driver publishes as no return; in range, quality 200 (assumed).
`stall(t)` stops the head at t without a command, as a stalled head would; a start command restarts it, alone or after
a stop (the driver's restart: stop, then start). One stall is to come at a time: a second before the first has fallen
refuses by name.

**Under physics calibrated** the kit casts with `Returning` in place of `Raycaster` (rtb/kits/surfaces.py's `Returns`): the
rays pass through glass met askew, and a sample whose return is weaker than the head reports (`REACH`) has none, so a
dark surface, or one met at a graze, is seen nearer than a white one. The packets, the timing and the noise are basic's.
"""

from __future__ import annotations

import struct
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

from ..hosts.links import Refusal, Refused, Taken, taken, wire_ns
from ..moves import no_move, refused
from .surfaces import Floors, Reach, Returns

# The line's baud is the pinned driver's, since the driver is what opens the port, though ROBOTIS's e-Manual states the head's USART as 115200 8N1 (the page
# `RANGE_M` cites): the device runs at the baud the driver set, and 230400 times its bytes on the wire
BAUD = 230_400
HZ_X10 = 100  # 10.0 Hz, in CT's 0.1 Hz units
PER_PACKET = 25
PACKETS = 16
N = 1 + PACKETS * PER_PACKET  # samples in a ring, the ring-start packet's one included: 401
SAMPLE_NS = 100_000_000 // N  # 249,376 ns: 401 samples in 0.1 s (rounded down; the ring is 99.999 ms)
QUALITY = 200  # in range (assumed): well above the driver's 65, so no sample is dropped as a near, weak return
# What the head measures, outside which a sample is distance 0: the distance range ROBOTIS's e-Manual states
# (TurtleBot3, "LDS-03", Measurement Performance Specifications, emanual.robotis.com/docs/en/platform/turtlebot3/
# appendix_lds_03/, read 4 November)
RANGE_M = (0.05, 12.0)
# The range error's standard deviation, under NEAR_M and from it. ROBOTIS's e-Manual (TurtleBot3, "LDS-03", read 4
# November) gives the distance accuracy as ±10 mm from 0.05 to 1 m and ±20 mm beyond; RTB takes each as two standard
# deviations of a normal error (assumed)
NEAR_M = 1.0
SIGMA_M = (0.005, 0.010)
BRIDGE_NS = 1_000_000  # the USB serial bridge's latency (assumed)
START = bytes.fromhex("AA55F00F")  # lidar_information.hpp: start_lidar
STOP = bytes.fromhex("AA55F50A")  # end_lidar
COMMAND_NS = BRIDGE_NS + wire_ns(4, BAUD)  # a command's way to the head: 1,173,612 ns
STEP_DEG = 360.0 / N


def angle_field(deg_cw: float) -> int:
    """FSA or LSA for a sample at `deg_cw` degrees clockwise: (degrees x 64) << 1, with the check bit."""
    return ((int(round(deg_cw * 64)) % (360 * 64)) << 1) | 1


def sample(mm: int, quality: int) -> bytes:
    return bytes([((quality & 0x3F) << 2), ((mm & 0x3F) << 2) | (quality >> 6), mm >> 6])


def packet(ct: int, angles_cw: list[float], mms: list[int]) -> bytes:
    """One packet: CT, and each sample's angle (degrees clockwise) and distance (mm, 0 for no return)."""
    body = b"".join(sample(mm, QUALITY if mm else 0) for mm in mms)
    fsa, lsa = angle_field(angles_cw[0]), angle_field(angles_cw[-1])
    cs = 0x55AA ^ fsa ^ (ct | len(mms) << 8) ^ lsa
    for i in range(0, len(body), 3):
        cs ^= body[i] ^ (body[i + 1] | body[i + 2] << 8)
    return struct.pack("<HBBHHH", 0x55AA, ct, len(mms), fsa, lsa, cs) + body


def ring() -> list[tuple[int, list[int]]]:
    """A ring's packets: (CT, the ring's sample indices it carries)."""
    out = [((HZ_X10 << 1) | 1, [0])]
    for p in range(PACKETS):
        out.append((0, list(range(1 + p * PER_PACKET, 1 + (p + 1) * PER_PACKET))))
    return out


RING = ring()


def millimetres(ranges_m: np.ndarray) -> list[int]:
    """Ranges to the packet's distances: mm, rounded; 0 outside the head's range (and for no hit, inf)."""
    lo, hi = RANGE_M
    return [int(round(r * 1000)) if lo <= r <= hi else 0 for r in ranges_m.tolist()]


class Raycaster:
    """Ranges from a MuJoCo site, in its xy plane, as the head sees them under physics basic: `cast(angles)` takes angles
    clockwise of the site's +x (radians) and returns metres to the first geom (inf where none is within the head's
    range), from the site's pose in `data` now. `exclude_body`: the robot's own body, which the head does not see."""

    def __init__(self, model, data, site: str, exclude_body: int = -1):
        import mujoco

        self.mujoco, self.model, self.data = mujoco, model, data
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        if self.site < 0:
            raise ValueError(f"the model has no site {site!r}")
        self.exclude = exclude_body

    def rays(self, angles_cw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The head's centre and each angle's unit direction, in the world, from the site's pose now."""
        n = len(angles_cw)
        local = np.stack([np.cos(-angles_cw), np.sin(-angles_cw), np.zeros(n)], axis=1)
        return self.data.site_xpos[self.site].copy(), local @ self.data.site_xmat[self.site].reshape(3, 3).T

    def __call__(self, angles_cw: np.ndarray) -> np.ndarray:
        origin, vec = self.rays(angles_cw)
        n = len(vec)
        dist = np.empty(n)
        geom = np.empty(n, dtype=np.int32)
        self.mujoco.mj_multiRay(self.model, self.data, origin, vec.ravel(), None, 1, self.exclude, geom, dist, None, n,
                                RANGE_M[1] * 2)
        return np.where(geom >= 0, dist, np.inf)


# The head's reach for `Returning` (rtb/kits/surfaces.py's `Reach`). ROBOTIS's e-Manual (TurtleBot3, "LDS-03", read 29
# November) states 0.05 to 12 m for no target and an ambient light resistance of 60,000 lux, with a 905 nm VCSEL, and
# nothing of glass, dark surfaces or sunlight. RTB takes the 12 m for a white target (0.8, the convention of such sheets:
# assumed) and the head's full reach in any of RTB's light, which the 60,000 lux covers (assumed)
REACH = Reach(reflectance=0.8, dark_m=RANGE_M[1], bright_m=RANGE_M[1])


class Returning(Raycaster):
    """Ranges as the head sees them under physics calibrated (rtb/kits/surfaces.py's `Returns`, the head's `REACH`): through
    glass met askew, and none where the return is weaker than the head reports, so a dark surface is seen nearer than a
    white one (a black one, 0.04, within 2.7 m). The same call as `Raycaster`'s. `floors`: the world's floors by place,
    which a tilted head's ray may meet."""

    def __init__(self, model, data, site: str, floors: Floors, exclude_body: int = -1):
        super().__init__(model, data, site, exclude_body)
        self.returns = Returns(model, data, floors, REACH, exclude_body)

    def __call__(self, angles_cw: np.ndarray) -> np.ndarray:
        dist, share = self.returns(*self.rays(angles_cw), RANGE_M[1] * 2)
        return np.where(share >= 1.0, dist, np.inf)


STAMP = struct.Struct("<q")  # a packet's record on the port's stream: the ns it reaches the driver, then its bytes
_PREFIXES = {cmd[:n] for cmd in (START, STOP) for n in range(1, 5)}  # what the start of a command may be
COMMAND = struct.Struct("<q4s")  # a command's: the ns the driver wrote it, then its four bytes


def stream_sink(packets) -> Callable[[int, bytes], None]:
    """The head's `sink` onto the `Port`'s stream of packets (a tables' `StreamRing`, written by the physics process). A ring
    with no room drops the packet, as a USB bridge's overrun would, and counts it (`packets.dropped`)."""
    return lambda at, data: packets.put(STAMP.pack(at) + data)


class Commands:
    """The driver's bytes as the head's commands, four bytes each. `feed` gives each command its data completes, in order,
    to `act`, and returns each one's result (links.py's `Taken`): bytes that are no command are one refusal, skipped to
    the next that may begin one."""

    def __init__(self, act: Callable[..., None]):
        self._act = act
        self._rx = bytearray()

    def feed(self, t_ns: int, data: bytes) -> list[Taken]:
        self._rx += data
        results: list[Taken] = []
        while self._rx:
            if skip := _begins(self._rx):
                results.append(Refusal(f"the LDS-03 has no command {bytes(self._rx[:skip]).hex()}"))
                del self._rx[:skip]
            elif len(self._rx) < 4:
                break
            else:
                results.append(taken(self._act, t_ns, bytes(self._rx[:4])))
                del self._rx[:4]
        return results


def _begins(rx: bytearray) -> int:
    """Where in `rx` a command may begin: the first place its bytes agree with one as far as they go, or its end."""
    return next((i for i in range(len(rx)) if bytes(rx[i:i + 4]) in _PREFIXES), len(rx))


class Head(Enum):
    STOPPED = auto()


@dataclass(frozen=True)
class Spinning:
    since: int  # when the start command reached it


@dataclass(frozen=True)
class Stalled:
    since: int  # the start it was spinning on


@dataclass(frozen=True)
class StallComing:
    """A `stall` not yet fallen: the head stalls at `at_ns`, if it is spinning then."""

    at_ns: int


_NEXT: dict[Head | type, frozenset[Head | type]] = {
    Head.STOPPED: frozenset({Spinning}),
    Spinning: frozenset({Head.STOPPED, Stalled}),
    Stalled: frozenset({Head.STOPPED, Spinning}),
}


class LDS03:
    """The head: STOPPED until the start command reaches it, then `Spinning`, a ring of 401 samples every 0.1 s, until the
    stop command does. At a `stall`'s time a spinning head is `Stalled`, silent, until a start command restarts it or a
    stop stops it; a start that reaches a spinning head changes nothing, and a stall of a stopped one is nothing. A stall
    is to come (`StallComing`) from its `stall` until its time, and a second `stall` meanwhile is refused, naming it. `cast`
    measures (a `Raycaster`); each packet, measured, goes to `sink(arrival ns, bytes)`, which carries it to the driver's tty
    (`Port`). `log` holds each command as the driver wrote it, (t, "command", hex), and each packet's arrival, (t,
    "packets", 1); `ring` the newest whole ring's distances as its packets carry them, in sample order, with its last
    sample's time."""

    def __init__(self, cast: Callable[[np.ndarray], np.ndarray], sink: Callable[[int, bytes], None],
                 noise: np.random.Generator | None = None):
        self.cast = cast
        self.sink = sink
        self._stall: StallComing | None = None  # a stall to come (`stall`)
        self.noise = noise  # the range error's stream; None measures exactly
        self.head: Head | Spinning | Stalled = Head.STOPPED
        self.measured = 0  # packets measured since the start command
        self.wire_free = 0  # when the TX line is next idle
        self.pending: deque[tuple[int, bytes]] = deque()  # commands on their way to the head: (arrival, command)
        self.log: list[tuple[int, str, object]] = []
        self.ring: tuple[int, list[int]] | None = None  # the newest whole ring: (its last sample's ns, its 401 mm)
        self._filling = [0] * N  # the ring being measured

    # ---- what the driver writes
    def command(self, t_ns: int, cmd: bytes) -> None:
        """A command, whole, that the driver wrote at `t_ns`."""
        if cmd not in (START, STOP):
            raise Refused(f"the LDS-03 has no command {cmd.hex()}")
        self.log.append((t_ns, "command", cmd.hex()))
        self.pending.append((t_ns + COMMAND_NS, cmd))

    def stall(self, t_ns: int) -> None:
        """The head stalls at `t_ns` (the kit's `stall` fault), if it is spinning then; refused while one is to come."""
        if self._stall is not None:
            raise refused("LDS03", "stall", self._stall)
        self._stall = StallComing(t_ns)

    def _to(self, new: Head | Spinning | Stalled) -> None:
        def kind(head):
            return head if isinstance(head, Head) else type(head)

        if kind(new) not in _NEXT[kind(self.head)]:
            raise no_move("LDS03", self.head, new)
        self.head = new

    def _arrive(self, t_ns: int, cmd: bytes) -> None:
        if cmd == START:
            if not isinstance(self.head, Spinning):
                self._to(Spinning(t_ns))
                self.measured = 0
        elif self.head is not Head.STOPPED:
            self._to(Head.STOPPED)

    def _stalls(self) -> None:
        self._stall = None
        if isinstance(self.head, Spinning):
            self._to(Stalled(self.head.since))

    # ---- what the head measures, after each physics step
    def _last_sample_ns(self, since: int, k: int) -> int:
        r, p = divmod(k, len(RING))
        return since + (r * N + RING[p][1][-1] + 1) * SAMPLE_NS

    def measure(self, t_ns: int) -> None:
        """By `t_ns`, in time order: each command that reaches the head, a stall, and each packet whose last sample falls,
        measured from the pose now and queued (at one instant a stall comes first, then a packet, then a command)."""
        while True:
            cmd_at = self.pending[0][0] if self.pending and self.pending[0][0] <= t_ns else None
            head, last = self.head, None
            if type(head) is Spinning:
                last = self._last_sample_ns(head.since, self.measured)
                if last > t_ns:
                    last = None
            stall = self._stall
            if (stall is not None and stall.at_ns <= t_ns and (last is None or stall.at_ns <= last)
                    and (cmd_at is None or stall.at_ns <= cmd_at)):
                self._stalls()
            elif last is not None and (cmd_at is None or last <= cmd_at):
                self._packet(last)
            elif cmd_at is not None:
                self._arrive(*self.pending.popleft())
            else:
                return

    def _packet(self, last: int) -> None:
        ct, js = RING[self.measured % len(RING)]
        angles = [(j + 1) * STEP_DEG for j in js]
        ranges = self.cast(np.radians(angles))
        if self.noise is not None:  # one draw a sample, every packet (an inf, no hit, stays inf)
            ranges = ranges + self.noise.standard_normal(len(ranges)) * np.where(ranges < NEAR_M, *SIGMA_M)
        mms = millimetres(ranges)
        self._filling[js[0]:js[-1] + 1] = mms
        if js[-1] == N - 1:  # the ring is whole: the record's copy (rtb/record/senses.py)
            self.ring = (last, list(self._filling))
        data = packet(ct, angles, mms)
        start = max(last, self.wire_free)
        self.wire_free = start + wire_ns(len(data), BAUD)
        self.sink(self.wire_free + BRIDGE_NS, data)
        self.log.append((self.wire_free + BRIDGE_NS, "packets", 1))
        self.measured += 1


class Port:
    """What the driver's tty reads and writes, in the devices process (rtb/hosts/realtime/devices.py), a `links.PtyLink` device
    over two of the tables' streams (rtb/hosts/realtime/tables.py): the head's packets, which it gives the driver at the
    stamps they came with (`STAMP`), and the driver's commands, which it puts for the head (`COMMAND`) once it has checked
    them, as the head would. The packets stream has no descriptor to wait on, so the host looks at it at each of its passes."""

    def __init__(self, packets, commands):
        self._packets, self._commands = packets, commands
        self._rx = Commands(self._put)
        self._due: deque[tuple[int, bytes]] = deque()
        self._read = 0  # when the wire has carried every byte the driver wrote

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + wire_ns(len(data), BAUD)
        return self._rx.feed(t_ns, data)

    def _put(self, t_ns: int, cmd: bytes) -> None:
        if not self._commands.put(COMMAND.pack(t_ns, cmd)):
            raise RuntimeError("the head's commands have no room: the physics has taken none for seconds")

    def _take(self) -> None:
        while (record := self._packets.take()) is not None:
            self._due.append((STAMP.unpack_from(record)[0], record[STAMP.size:]))

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        self._take()
        out = []
        while self._due and self._due[0][0] <= t_ns:
            out.append(self._due.popleft())
        return out

    def next_ns(self) -> int | None:
        self._take()
        return self._due[0][0] if self._due else None

    def busy_ns(self) -> int:
        return self._read
