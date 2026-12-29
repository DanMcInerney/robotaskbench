"""ST's VL53L8CX 8 x 8 time-of-flight sensor on SPI, as ST's Ultra Lite Driver (ULD) in the Microduck's `tofd` drives it
(`tof/vendor/vl53l8cx/` at daemon-v0.18.3, from which all here is read unless marked), and its optics as ray-casts.

A transfer is a 16-bit big-endian index, bit 15 set for a write, then the data. A one-byte write at 0x7FFF selects the
bank. Commands end at the end of bank 2's UI area, `00 00 00 0F` and a type last. Modelled is what `tofd` does: 8 x 8
zones, distance and target status alone, and `init` before each ranging.

The chip answers in the devices process, and the physics' `Caster` casts its frames, through the tables. Until a frame
is there the chip reads "not ready": a slow step makes a late frame, never a wrong one.
"""

from __future__ import annotations

import math
import struct

import numpy as np

from .surfaces import Floors, Reach, Returns

CHECKSUM = bytes([0x28, 0xC6, 0xAD, 0xAC])  # the firmware's, which the ULD looks for
FIRMWARE_BANKS = (0x09, 0x0A, 0x0B)
BANK_SELECT = 0x7FFF
IDS = (0xF0, 0x0C)  # bank 0's 0x0000 and 0x0001: device and revision
UI_STATUS, UI_START, UI_END = 0x2C00, 0x2C04, 0x2FFF
START_CMD, START_AT = bytes([0x00, 0x03, 0x00, 0x00]), 0x2FFC
FOOTER = bytes([0x00, 0x00, 0x00, 0x0F])
XTALK_BYTES = 776  # the crosstalk record, sent as a DCI write is
COMMAND_NS = 1_000_000  # a command's processing (assumed)
FRAME_SIZE_IDX, LASER_SAFETY_IDX, ZONE_CONFIG, FREQ_HZ = 0x5440, 0xE0C4, 0x5450, 0x5458
OUTPUT_CONFIG, OUTPUT_ENABLES, OUTPUT_LIST = 0xD968, 0xD970, 0xD980
PIPE_CONTROL, SINGLE_RANGE, DSS_CONFIG = 0xDB80, 0xD964, 0xAD38
DCI_WRITES = frozenset({PIPE_CONTROL, SINGLE_RANGE, DSS_CONFIG, ZONE_CONFIG, FREQ_HZ, OUTPUT_CONFIG, OUTPUT_ENABLES,
                        OUTPUT_LIST})  # what `tofd` writes. Any other is refused, for nothing here would obey it
# `init`'s writes, (bank, address, value), that end its reboot, open the firmware's banks and start the MCU; and the one
# with which `stop_ranging` stops it
REBOOTED, UPLOADS, GO, STOP = (0, 0x0A, 0x01), (1, 0x06, 0x01), (0, 0x0B, 0x01), (0, 0x14, 0x01)
# a frame's blocks, each its header and data: the start, the metadata (25 degrees C: assumed), the common data, 64
# distances in quarter mm and 64 statuses
BLOCKS = struct.Struct("<II8xb3xI4xI64hI64B")
START_BH, METADATA_BH, COMMONDATA_BH, DISTANCE_BH, STATUS_BH = 0x0D, 0x54B400C0, 0x54C00040, 0xDF440402, 0xE0840401
SILICON_C = 25
FRAME_BYTES = 16 + BLOCKS.size + 8
NOT_READY = 255  # as a frame's count, and a zone's status with no target
VALID = 5

SPI_PATH = "/dev/spidev3.0"  # the beta's only ToF link (read)
SPI_DT_HZ = 8_000_000  # the beta's device tree for its node, spidev's speed after the last close (read)
FRAME = "<q64h64B"  # in the tables: due ns, 64 distances in quarter mm, 64 statuses
RANGING = "<qq"  # in the tables: start ns, period ns (0: not ranging)


def swap_words(b: bytes) -> bytes:
    """The ULD's `SwapBuffer`."""
    return b"".join(b[i:i + 4][::-1] for i in range(0, len(b), 4))


def frame_bytes(count: int, quarters, statuses) -> bytes:
    """A frame as the chip sends it."""
    blocks = BLOCKS.pack(START_BH, METADATA_BH, SILICON_C, COMMONDATA_BH, DISTANCE_BH, *quarters, STATUS_BH, *statuses)
    return swap_words(bytes([0x10, 0x05, 0x05, count, 0, 0, 0, 0, 0, count]).ljust(16, b"\0") + blocks
                      + bytes([0, 0, 0, 0, 0, count, 0, 0]))


class VL53L8CX:
    """The chip, a `links.SpiDevice`. `casts` is the physics' newest frame in the tables, and `ranging` tells the
    physics when to cast. The chip keeps its power across a driver's life."""

    def __init__(self, casts, ranging):
        self.casts, self.ranging = casts, ranging
        self.bank = 0
        self.mem = {bank: bytearray(0x8000) for bank in (0, 1, 2)}
        self.mem[0][0:2] = bytes(IDS)
        self._reboot()

    def _reboot(self) -> None:
        """What the MCU had is gone."""
        self.mem[2] = bytearray(0x8000)
        self.booted = False
        self.dci = {FRAME_SIZE_IDX: swap_words(struct.pack("<8xHxx", FRAME_BYTES)), LASER_SAFETY_IDX: bytes(8)}
        self.done_ns, self.done = 0, bytes(4)  # UI_CMD_STATUS, and from when it says so
        self.count, self.frame = NOT_READY, b""
        self._range(-1, 0)

    def _range(self, t0_ns: int, period_ns: int) -> None:
        self.due_ns, self.period = t0_ns + period_ns, period_ns  # the first frame a period after the start (assumed)
        self.ranging.write(t0_ns, period_ns)

    def message(self, t_ns, settings, transfers):
        out = []
        for x in transfers:
            index = x.tx[0] << 8 | x.tx[1]
            addr, data = index & 0x7FFF, bytes(x.tx[2:])
            if index & 0x8000:
                self._write(t_ns, addr, data)
                out.append(bytes(len(x.tx)))
            else:
                out.append((bytes(2) + self._read(t_ns, addr, len(data))).ljust(len(x.tx), b"\0"))
        return out

    def _write(self, t_ns: int, addr: int, data: bytes) -> None:
        if addr == BANK_SELECT:
            self.bank = data[0]
        elif self.bank not in FIRMWARE_BANKS:
            self.mem[self.bank][addr:addr + len(data)] = data
            if len(data) == 1:
                self._step((self.bank, addr, data[0]))
            if self.bank == 2 and self.booted and addr + len(data) - 1 == UI_END:
                self._command(t_ns, data)

    def _step(self, step: tuple[int, int, int]) -> None:
        """The answers `init` and `stop_ranging` poll for. The MCU boots at once (assumed: ST gives no time)."""
        if step == REBOOTED:
            self._reboot()
            self.mem[0][0x06] = 0x01
        elif step == UPLOADS:
            self.mem[1][0x21] = 0x04
        elif step == GO:
            self.booted = True
            self.mem[0][0x06:0x08] = b"\x80\x01"
            self.mem[2][START_AT:START_AT + 4] = CHECKSUM
        elif step == STOP:
            self._range(-1, 0)
            self.mem[0][0x06:0x08] = b"\x80\x84"

    def _command(self, t_ns: int, data: bytes) -> None:
        kind, done = data[-4:-2], bytes([0, 3, 0, 0])
        idx, size = data[0] << 8 | data[1], data[2] << 4 | data[3] >> 4  # of a DCI command
        if kind == b"\x00\x03":
            self.count = NOT_READY
            self._range(t_ns, round(1e9 / swap_words(self.dci[FREQ_HZ])[1]))
        elif kind == b"\x02\x02":  # the NVM read: the unit's offset calibration, zeros (assumed)
            self.mem[2][UI_START:UI_START + 492] = bytes(492)
            done = bytes([2, 0, 0, 0])
        elif kind == b"\x00\x01":  # the default configuration: records of a DCI index, a size and data
            while len(data) >= 4:
                idx, size = data[0] << 8 | data[1], data[2] << 4 | data[3] >> 4
                self.dci.setdefault(idx, data[4:4 + size])
                data = data[4 + size:]
        elif kind == b"\x05\x01" and idx in DCI_WRITES:
            self.dci[idx] = data[4:4 + size]
        elif kind == b"\x05\x01" and len(data) != XTALK_BYTES:
            raise NotImplementedError(f"VL53L8CX: a DCI write of 0x{idx:04X}, which tofd never makes: not modelled")
        elif kind == b"\x00\x02":  # a DCI read
            answer = data[:4] + self.dci[idx] + FOOTER + bytes([0x00, 0x02, 0x00, 0x08])
            self.mem[2][UI_START:UI_START + len(answer)] = answer
        self.done_ns, self.done = t_ns + COMMAND_NS, done

    def _look(self, t_ns: int) -> None:
        """Takes the newest frame due by now, once the physics has cast it."""
        if not self.period or t_ns < self.due_ns:
            return
        due = t_ns - (t_ns - self.due_ns) % self.period
        stamp, *cast = self.casts.read()
        if stamp < due:
            return
        self.due_ns = due + self.period
        self.count = 0 if self.count == NOT_READY else (self.count + 1) % NOT_READY  # so it goes round (assumed)
        self.frame = frame_bytes(self.count, cast[:64], cast[64:])

    def _read(self, t_ns: int, addr: int, n: int) -> bytes:
        if addr == BANK_SELECT:
            return bytes([self.bank])
        if self.bank == 2 and addr == 0x0000:
            self._look(t_ns)
            return bytes([self.count, 0x05, 0x05, 0x10]) if n == 4 else self.frame
        if self.bank == 2 and addr == UI_STATUS:
            return self.done if t_ns >= self.done_ns else bytes(4)
        return bytes(self.mem[self.bank][addr:addr + n])


class Caster:
    """The optics in the physics process: one cast and one draw of noise for each due frame."""

    def __init__(self, frames, ranging, frame):
        self.frames, self.ranging, self.frame = frames, ranging, frame  # `frames()` gives distances (mm) and statuses
        self.stamp = -1  # the last frame's due ns
        self.cast_n = self.starts = 0
        self.began: int | None = None  # the start last seen
        self.newest: tuple[list[int], list[int]] | None = None

    def cast(self, t_ns: int) -> None:
        t0, period = self.ranging.read()
        if not period:
            self.began = None
            return
        if t0 != self.began:
            self.starts += 1
            self.began = t0
        due = t_ns - (t_ns - t0) % period  # as the chip reckons it
        if due <= max(t0, self.stamp):
            return
        dist, status = self.frames()
        self.newest = np.round(dist * 4).astype("<i2").tolist(), status.tolist()
        self.frame.write(due, *self.newest[0], *self.newest[1])
        self.stamp, self.cast_n = due, self.cast_n + 1


# DS14161's Table 17: 8 x 8 at 15 Hz on a white target, in the dark and at 5 klux. White as ST's 88 % is assumed.
REACH = Reach(reflectance=0.88, dark_m=4.0, bright_m=1.55)
GROUP_MM = (40.0, 0.01)  # rays within 40 mm and 1 % of each other see one target


class RayFrames:
    """8 x 8 zones over the datasheet's 45 x 45 degree field, 3 x 3 rays a zone from the MJCF's `tof` site (+x the
    boresight, +y left, +z up). The maker's conventions (`kinematics/src/tof.rs` at daemon-v0.18.3, `microduck_rl`'s
    `sim/tof.py`): zone `8 r + c` is row r from the top, column c from the sensor's left, and the rays are a grid of
    elevation and azimuth. Whether the real module's mounting gives that order is open.

    A zone reports the target that returns it the most light. Assumed from the maker's simulation: noise of max(4 mm,
    1.85 %), status 5 within 4 m, and 255 with distance 0 for none."""

    ZONES, SUB, FIELD_DEG, RANGE_MM = 8, 3, 45.0, 4000.0

    def __init__(self, model, data, site: int, rng: np.random.Generator, floors: Floors):
        self.data, self.site, self.rng = data, site, rng
        self.returns = Returns(model, data, floors, REACH)
        zone = math.radians(self.FIELD_DEG) / self.ZONES
        steps = (np.arange(self.ZONES * self.SUB) + 0.5) * zone / self.SUB - math.radians(self.FIELD_DEG) / 2
        e, a = np.meshgrid(-steps, -steps, indexing="ij")  # row-major from the top-left
        v = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)  # +x forward, +y left, +z up
        self.local = v.reshape(-1, 3)
        n = self.ZONES * self.SUB
        rows, cols = np.divmod(np.arange(n * n), n)
        self.zone_of = (rows // self.SUB) * self.ZONES + cols // self.SUB
        self.zone_rays = [np.nonzero(self.zone_of == z)[0] for z in range(self.ZONES * self.ZONES)]

    def __call__(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        vec = self.local @ d.site_xmat[self.site].reshape(3, 3).T
        dist, status = np.zeros(64), np.full(64, NOT_READY, np.uint8)
        for z, m in enumerate(self._zones(d.site_xpos[self.site].copy(), vec)):
            if m is None:
                continue
            m += self.rng.normal(0.0, max(4.0, 0.0185 * m))
            dist[z], status[z] = max(0.0, round(m * 4) / 4), VALID
        return dist, status

    def _zones(self, origin: np.ndarray, vec: np.ndarray) -> list[float | None]:
        """Each zone's distance in mm before its noise."""
        dist, share = self.returns(origin, vec, self.RANGE_MM / 1000 * 2)
        mm = dist * 1000.0
        out: list[float | None] = []
        answered = (share > 0.0) & (mm <= self.RANGE_MM)
        for rays in self.zone_rays:
            rays = rays[answered[rays]]
            best, light = None, 0.0
            for group in _groups(rays[np.argsort(mm[rays])], mm):
                if (s := float(share[group].sum())) > light:
                    best, light = group, s
            if best is None or light / self.SUB**2 < 1.0:
                out.append(None)
            else:
                out.append(float(np.sum(share[best] * mm[best]) / light))
        return out


def _groups(rays: np.ndarray, mm: np.ndarray) -> list[np.ndarray]:
    """Rays in order of distance, in runs whose neighbours agree within `GROUP_MM`."""
    out: list[list[int]] = []
    for i in rays.tolist():
        if out and mm[i] - mm[out[-1][-1]] <= GROUP_MM[0] + GROUP_MM[1] * mm[i]:
            out[-1].append(i)
        else:
            out.append([i])
    return [np.array(g) for g in out]
