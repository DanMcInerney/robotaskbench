"""ST's VL53L8CX 8 x 8 time-of-flight sensor behind an `SpiLink`: the chip at the registers ST's Ultra Lite Driver drives, which the Microduck's `tofd` links (its probe, then
`vl53l8cx_init`, `set_resolution(8X8)`, `set_ranging_frequency_hz(15)`, `start_ranging`, `check_data_ready`,
`get_ranging_data` and `stop_ranging`), and its optics as ray-casts of the MuJoCo world (`RayFrames`). Read from the
ULD at the tag `tofd` vendors (`tof/vendor/vl53l8cx/vl53l8cx_api.c`, `vl53l8cx_api.h`, `vl53l8cx_buffers.h`) unless
marked.

**The wire** (`tof/vendor/platform.c`): each access is one transfer, a 16-bit big-endian index whose bit 15 is set for
a write, then the data; a read's bytes come back after the two index bytes. Mode 0 and 8-bit words only.

**The registers** (`VL53L8CX`): six banks, selected by a one-byte write that *starts* at 0x7FFF (a firmware chunk that
ends on 0x7FFF is data); bank 0's 0x0000 and 0x0001 read 0xF0 and 0x0C, the IDs. `init`'s writes are matched in order
against `BOOT` (an ordered subsequence: a driver that skips a step does not get past that block): its first block
makes bank 0's 0x06 read 0x01; bank 1's 0x06 <- 0x01 makes bank 1's 0x21 read 0x04; the go (bank 0's 0x0C <- 0x00,
0x0B <- 0x01) after the firmware banks makes 0x06 read 0x80 and 0x07 read 0x01, the MCU booted at that instant
(assumed: ST gives no boot time). A skipped step of the first two blocks leaves `init`'s next poll unanswered. A
skipped step of the third does not: ST's poll for the MCU's boot also stops on 0x06's bit 0, which the first block
leaves set, so what catches it is the checksum, which reads 0 with no go (`VL53L8CX_STATUS_FW_CHECKSUM_FAIL`). The
firmware (banks
0x09 to 0x0B, 86,016 bytes) is checked by its SHA-256 against the pinned ULD's blob: bank 2's 0x2FFC then reads the
MCU's checksum 0x28c6adac, or 0 for any other upload, as ST's method of computing it is not published. The chip stays
powered across a driver's life: `init`'s first write starts the sequence again, whatever state a dead driver left (a
restarted `tofd` runs `init` on it, or `tofd` after it loses the sensor), and its first block ends what the MCU had
(`_reboot`: the firmware, the DCI store, the ranging).

**Commands** land in the UI area (bank 2, 0x2C04 to 0x2FFF), each known by the footer at the end of its write,
`00 00 00 0F` and a type: `02 02` the NVM read (`NVM`, zero offsets: assumed, each real unit's differs), `03 01` the
offset upload, `00 01` the default configuration, `05 01` a DCI write (and the 776-byte crosstalk record), `00 02` a
DCI read. `00 03 00 00` at 0x2FFC starts ranging. `UI_CMD_STATUS` (0x2C00) reads busy until `COMMAND_NS` after the
command (assumed), then byte 0 is 2 for the NVM read and byte 1 is 3 for the rest.

**The DCI store**, by index, in the chip's byte order (the ULD swaps each 32-bit word on both sides): the default
configuration's records, read as a DCI read asks for them (`_default`: the blob's records from its start, each a
16-bit index, a 12-bit size and its data; RTB reads them only as far as the index asked for, since past 0x5478 its
layout is not understood: decided, D3a), then the ULD's DCI writes, of the eight indexes `tofd`'s path writes
(`DCI_WRITES`). Two reads are the firmware's answers: 0x5440 gives
the frame size at its offset 8, and 0xE0C4 the laser-safety flag at byte 6 (0, safe).

**Ranging**: at the start the frame's layout comes from the output list and its enables as the firmware builds it
(`_layout`: the ULD's own arithmetic, 252 bytes for `tofd`'s outputs); frames fall due every 1/frequency, the first
one period after the start (assumed: ST gives no figure); at the first read after one is due, the frame source gives
its distances and statuses (`RayFrames`, stamped
at the due time). The header reads `[count, 0x05, 0x05, 0x10]`, the count 0 for the first frame and one more a frame,
skipping 255 (assumed); before the first, 255 (not ready). `stop_ranging`'s 0x15 <- 0x16 and 0x14 <- 0x01 stop it:
0x06 reads 0x80 and 0x07 0x84, and the count stays the last frame's. A boot ranges once: a start before the MCU has
booted on the pinned firmware is the driver's fault (the ULD stops at the checksum), and a second start in one boot
refuses by name, since what the count reads after it is not written down (the ULD's `start_ranging` sets its own to
255, so a count kept from the last ranging would read as a new frame). A read of a whole frame before the first refuses
too: `tofd` reads one only once `check_data_ready` says it is there.

**The chip and its optics in two processes** (rtb/robots/microduck/devices.py): the chip answers `tofd` from the devices process, whatever the physics is doing, and the optics need the physics.
So the chip tells the tables when it ranges (`on_ranging`: the start and the period, -1 and 0 when it stops or reboots),
the physics' `Caster` ray-casts each frame at the first step at or after its due time and puts it in the tables, and the
chip's `SampledFrames` gives it to the first read after it is due and there. Until it is there the chip reads "not
ready", as before the first frame: a ray-cast that waits on a slow step is a frame that comes late, and never an answer.

**Under physics calibrated** the optics are `ReturnFrames` (rtb/kits/surfaces.py's `Returns`): the rays pass through glass met
askew, and a zone reports its strongest target, as ST's default target order does, when it returns the zone light
enough for the sensor's reach in the world's light (`REACH`), where basic's is the median of the zone's rays within 4 m.

**Not modelled** (each refuses by name): I2C, the motion indicator and every output but the start, metadata, common
data, distance and target status blocks, 4 x 4 frames, detection thresholds, autonomous mode, the integration time
and the low-power modes. A DCI write outside `DCI_WRITES` refuses, and bank 0's 0x09 takes only `POWER_VALUES`.
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Callable

import numpy as np

from ..moves import no_move, refused
from .surfaces import Floors, Reach, Returns

FIRMWARE_SHA256 = "be6b5eeda86a0040b11d12eb824c9587f3feac41caa6c48f1d65c207c216c4e5"  # VL53L8CX_FIRMWARE (measured)
FIRMWARE_BANKS = {0x09: 0x0000, 0x0A: 0x8000, 0x0B: 0x10000}  # each bank's offset in the blob
FIRMWARE_SIZE = 0x15000
CHECKSUM = bytes([0x28, 0xC6, 0xAD, 0xAC])  # 0x28c6adac as the ULD reads it, before its swap
BANKS = (0x00, 0x01, 0x02, 0x09, 0x0A, 0x0B)
BANK_SELECT = 0x7FFF
IDS = (0xF0, 0x0C)  # bank 0's 0x0000 and 0x0001: device and revision
UI_STATUS, UI_START, UI_END = 0x2C00, 0x2C04, 0x2FFF
START_CMD, START_AT = bytes([0x00, 0x03, 0x00, 0x00]), 0x2FFC
FOOTER = bytes([0x00, 0x00, 0x00, 0x0F])
NVM = bytes(492)  # VL53L8CX_NVM_DATA_SIZE, the unit's offset calibration (assumed: zeros)
COMMAND_NS = 1_000_000  # a command's processing (assumed)
FRAME_SIZE_IDX, LASER_SAFETY_IDX = 0x5440, 0xE0C4
ZONE_CONFIG, FREQ_HZ = 0x5450, 0x5458
OUTPUT_CONFIG, OUTPUT_ENABLES, OUTPUT_LIST = 0xD968, 0xD970, 0xD980
PIPE_CONTROL, SINGLE_RANGE, DSS_CONFIG = 0xDB80, 0xD964, 0xAD38
DCI_WRITES = frozenset({PIPE_CONTROL, SINGLE_RANGE, DSS_CONFIG, ZONE_CONFIG, FREQ_HZ, OUTPUT_CONFIG, OUTPUT_ENABLES,
                        OUTPUT_LIST})  # the indexes tofd's path writes (measured); no other is modelled
POWER_MODE = 0x09  # bank 0's
POWER_VALUES = (0x04, 0x05)  # init's and stop_ranging's wake-up, and start_ranging's; ST's low-power modes write 0x02
START_IDX, METADATA_IDX, COMMONDATA_IDX, DISTANCE_IDX, TARGET_STATUS_IDX = 0x0000, 0x54B4, 0x54C0, 0xDF44, 0xE084
SILICON_C = 25  # the metadata's silicon temperature (assumed)
NO_TARGET = 255
VALID = 5

# vl53l8cx_init's writes in order, (bank, address, value): its first block, then the second poll's step, then the
# blocks before and after the firmware upload, ending with the go
BOOT = (
    ((0, 0x09, 0x04), (0, 0x0F, 0x40), (0, 0x0A, 0x03), (0, 0x0C, 0x01), (0, 0x0101, 0x00), (0, 0x0102, 0x00),
     (0, 0x010A, 0x01), (0, 0x4002, 0x01), (0, 0x4002, 0x00), (0, 0x010A, 0x03), (0, 0x0103, 0x01), (0, 0x0C, 0x00),
     (0, 0x0F, 0x43), (0, 0x0F, 0x40), (0, 0x0A, 0x01)),
    ((0, 0x0E, 0x01), (1, 0x06, 0x01)),
    ((0, 0x0C, 0x01), (0, 0x0101, 0x00), (0, 0x0102, 0x00), (0, 0x010A, 0x01), (0, 0x4002, 0x01), (0, 0x4002, 0x00),
     (0, 0x010A, 0x03), (0, 0x0103, 0x01), (0, 0x400F, 0x00), (0, 0x021A, 0x43), (0, 0x021A, 0x03), (0, 0x021A, 0x01),
     (0, 0x021A, 0x00), (0, 0x0219, 0x00), (0, 0x021B, 0x00), (1, 0x20, 0x07), (1, 0x20, 0x06), (1, 0x06, 0x03),
     (0, 0x0C, 0x01), (0, 0x0114, 0x00), (0, 0x0115, 0x00), (0, 0x0116, 0x42), (0, 0x0117, 0x00), (0, 0x0B, 0x00),
     (0, 0x0C, 0x00), (0, 0x0B, 0x01)),
)

# due ns -> (64 distances in mm, 64 statuses), or None while the frame is not there yet: the chip reads "not ready" and asks again
Frames = Callable[[int], tuple[np.ndarray, np.ndarray] | None]
OnRanging = Callable[[int, int], None]  # (ranging's start ns, its period ns), or (-1, 0) when it is not ranging
SPI_PATH = "/dev/spidev3.0"  # the beta's only ToF link
SPI_DT_HZ = 8_000_000  # the beta's device tree for its node, spidev's speed after the last close (§3.5, read)
FRAME = "<q64h64B"  # a frame in the tables: its due ns, 64 distances in quarter mm, 64 statuses
RANGING = "<qq"  # ranging in the tables: its start ns (-1: not ranging), its period ns


def swap_words(b: bytes) -> bytes:
    """Each 32-bit word's bytes reversed (the ULD's `SwapBuffer`)."""
    if len(b) % 4:
        raise ValueError(f"{len(b)} bytes are not whole 32-bit words")
    return b"".join(b[i:i + 4][::-1] for i in range(0, len(b), 4))


class Mcu(Enum):
    """The chip's MCU while it is not ranging (`VL53L8CX`'s text)."""

    POWERED = auto()  # as at power-on: no `init` has woken it
    WOKEN = auto()  # `init`'s first block done: what the MCU had is gone
    UPLOADING = auto()  # its second block done: the firmware banks take the upload
    BOOTED = auto()  # the go, on the pinned firmware: the checksum reads 0x28c6adac
    BOOT_FAILED = auto()  # the go, on anything else: the checksum reads 0


@dataclass(frozen=True)
class Ranging:
    """Ranging since `t0`, a frame every `period` ns, each `size` bytes of `blocks` (`VL53L8CX._layout`): `taken` frames so
    far, the next no earlier than `next_k` periods in, and `frame` the newest one's bytes as the chip sends them."""

    t0: int
    period: int
    size: int
    blocks: tuple[tuple[int, int, int, int], ...]
    taken: int = 0
    next_k: int = 0
    frame: bytes = b""

    @property
    def count(self) -> int:
        """The header's count: 255 (not ready) before the first frame, then 0 to 254 and round again."""
        return (self.taken - 1) % 255 if self.taken else NO_TARGET


@dataclass(frozen=True)
class Stopped:
    """Stopped by `stop_ranging`: the header keeps the last frame's `count`."""

    count: int


Phase = Mcu | Ranging | Stopped


def _kind(phase: Phase) -> Mcu | type:
    return phase if isinstance(phase, Mcu) else type(phase)


_NEXT: dict[Mcu | type, frozenset[Mcu | type]] = {
    Mcu.POWERED: frozenset({Mcu.WOKEN}),
    Mcu.WOKEN: frozenset({Mcu.WOKEN, Mcu.UPLOADING}),
    Mcu.UPLOADING: frozenset({Mcu.WOKEN, Mcu.BOOTED, Mcu.BOOT_FAILED}),
    Mcu.BOOTED: frozenset({Mcu.WOKEN, Ranging}),
    Mcu.BOOT_FAILED: frozenset({Mcu.WOKEN}),
    Ranging: frozenset({Mcu.WOKEN, Ranging, Stopped}),
    Stopped: frozenset({Mcu.WOKEN, Stopped}),
}


class VL53L8CX:
    """The chip (the module's text), an `SpiDevice`. `frames` gives a due frame's distances and statuses, or None while it is
    not there yet (`SampledFrames`). `on_ranging` is told when ranging starts and when it stops, so the optics' side knows the
    frames' grid (`Caster`).

    Its `phase`: POWERED until `init`'s first block wakes the MCU, WOKEN (as any later first block does, from any phase);
    `init`'s second block makes it UPLOADING, and the go BOOTED or BOOT_FAILED by the checksum. From BOOTED the start
    command makes it `Ranging`, each frame taken a new `Ranging`, and the stop `Stopped`. A stop in any other phase
    answers its polls and changes no phase. The MCU's firmware takes the UI commands, the start among them, so one before
    the go booted it (POWERED, WOKEN, UPLOADING, BOOT_FAILED) is refused by name, as the `message` that carried it: the
    ULD sends its first, the NVM read, only after the boot's poll and the checksum (`vl53l8cx_init`)."""

    def __init__(self, frames: Frames, on_ranging: OnRanging | None = None):
        self.frames, self.on_ranging = frames, on_ranging
        self.bank = 0
        self.step = (0, 0)  # how far a run of `init`'s writes has got: BOOT's block and the next write in it
        self.log: list[tuple[int, int, list[int], list[int]]] = []  # each frame: due ns, count, quarter mm, status
        self.phase: Phase = Mcu.POWERED
        self._reboot()

    def _to(self, new: Phase) -> None:
        if _kind(new) not in _NEXT[_kind(self.phase)]:
            raise no_move("VL53L8CX", self.phase, new)
        self.phase = new

    def _ranging(self, t0_ns: int, period_ns: int) -> None:
        if self.on_ranging is not None:
            self.on_ranging(t0_ns, period_ns)

    def _reboot(self) -> None:
        """What the MCU had, gone: the firmware, the DCI store, the command's status (the module's text)."""
        self.mem = {b: bytearray(0x8000) for b in (0, 1, 2)}
        self.mem[0][0:2] = bytes(IDS)
        self.firmware = bytearray(FIRMWARE_SIZE)
        self.uploaded = 0
        self.dci: dict[int, bytes] = {}  # chip order
        self.config: bytes | None = None  # the default configuration's records
        self.status = (0, bytes(4))  # (ready ns, UI_CMD_STATUS once ready)
        self._ranging(-1, 0)

    # ---------------------------------------------------------------- the wire
    def message(self, t_ns, settings, transfers):
        if settings.mode & 3 or (settings.bits_per_word or 8) != 8:
            raise NotImplementedError(f"VL53L8CX: SPI mode {settings.mode}, {settings.bits_per_word}-bit words: the "
                                      "ULD's platform uses mode 0 and 8-bit words, and nothing else is modelled")
        out = []
        for x in transfers:
            if len(x.tx) < 2 or (x.bits_per_word or 8) != 8:
                raise NotImplementedError(f"VL53L8CX: a transfer of {len(x.tx)} bytes with no index")
            index = x.tx[0] << 8 | x.tx[1]
            addr, data = index & 0x7FFF, bytes(x.tx[2:])
            if index & 0x8000:
                self._write(t_ns, addr, data)
                out.append(bytes(len(x.tx)))
            else:
                out.append(bytes(2) + self._read(t_ns, addr, len(data)))
        return out

    # ---------------------------------------------------------------- writes
    def _write(self, t_ns: int, addr: int, data: bytes) -> None:
        if addr == BANK_SELECT and len(data) == 1:
            if data[0] not in BANKS:
                raise NotImplementedError(f"VL53L8CX: bank 0x{data[0]:02X}, which the ULD never selects")
            self.bank = data[0]
            return
        if self.bank in FIRMWARE_BANKS:
            at = FIRMWARE_BANKS[self.bank] + addr
            if at + len(data) > FIRMWARE_SIZE:
                raise RuntimeError(f"VL53L8CX: a firmware write past the blob's {FIRMWARE_SIZE} bytes")
            self.firmware[at:at + len(data)] = data
            self.uploaded += len(data)
            return
        if addr + len(data) > 0x8000:
            raise RuntimeError(f"VL53L8CX: a write of {len(data)} bytes at 0x{addr:04X} runs past its bank")
        if self.bank == 0 and addr == POWER_MODE and len(data) == 1 and data[0] not in POWER_VALUES:
            raise NotImplementedError(f"VL53L8CX: bank 0's 0x{POWER_MODE:02X} <- 0x{data[0]:02X}: the low-power modes "
                                      "are not modelled")
        self.mem[self.bank][addr:addr + len(data)] = data
        if len(data) == 1:
            self._boot(addr, data[0])
            if self.bank == 0:
                self._stop(addr, data[0])
        if self.bank == 2 and addr >= UI_START and addr + len(data) - 1 <= UI_END:
            self._command(t_ns, addr, data)

    def _boot(self, addr: int, value: int) -> None:
        if (self.bank, addr, value) == BOOT[0][0]:
            self.step = (0, 0)
        block, i = self.step
        if block >= len(BOOT) or BOOT[block][i] != (self.bank, addr, value):
            return
        i += 1
        if i < len(BOOT[block]):
            self.step = (block, i)
            return
        self.step = (block + 1, 0)
        if block == 0:
            self._reboot()
            self._to(Mcu.WOKEN)
            self.mem[0][0x06], self.mem[0][POWER_MODE] = 0x01, 0x04  # its poll's answer; its first write, now wiped
        elif block == 1:
            self._to(Mcu.UPLOADING)
            self.mem[1][0x21] = 0x04
        else:  # the go: the MCU boots at once (assumed) on what it was given
            ok = self.uploaded == FIRMWARE_SIZE and hashlib.sha256(self.firmware).hexdigest() == FIRMWARE_SHA256
            self._to(Mcu.BOOTED if ok else Mcu.BOOT_FAILED)
            self.mem[0][0x06], self.mem[0][0x07] = 0x80, 0x01
            self.mem[2][START_AT:START_AT + 4] = CHECKSUM if ok else bytes(4)

    def _stop(self, addr: int, value: int) -> None:
        if addr == 0x14 and value == 0x01 and self.mem[0][0x15] == 0x16:
            if isinstance(self.phase, (Ranging, Stopped)):
                self._to(Stopped(self.phase.count))
            self._ranging(-1, 0)
            self.mem[0][0x06], self.mem[0][0x07] = 0x80, 0x84

    def _command(self, t_ns: int, addr: int, data: bytes) -> None:
        if addr == START_AT and data == START_CMD:
            self._start(t_ns)
            return
        if isinstance(self.phase, Mcu) and self.phase is not Mcu.BOOTED:
            raise refused("VL53L8CX", "message", self.phase)
        if len(data) < 8 or data[-8:-4] != FOOTER:
            return  # data that a later command's footer will close
        kind = data[-4:-2]
        done = bytes([0, 3, 0, 0])
        if kind == b"\x02\x02":  # the NVM read
            self.mem[2][UI_START:UI_START + len(NVM)] = NVM
            done = bytes([2, 0, 0, 0])
        elif kind == b"\x03\x01":  # the offset upload
            pass
        elif kind == b"\x00\x01":  # the default configuration
            self.config = data[:-8]
        elif kind == b"\x05\x01":  # a DCI write, or the crosstalk record
            idx, size = data[0] << 8 | data[1], data[2] << 4 | data[3] >> 4
            if 4 + size + 8 == len(data):
                if idx not in DCI_WRITES:
                    raise NotImplementedError(f"VL53L8CX: a DCI write of 0x{idx:04X}, which tofd's path never makes "
                                              "and the model does not model")
                self.dci[idx] = data[4:4 + size]
            elif len(data) != 776:
                raise NotImplementedError(f"VL53L8CX: a 05 01 command of {len(data)} bytes, neither a DCI write nor "
                                          "the crosstalk record")
        elif kind == b"\x00\x02":  # a DCI read
            idx, size = data[0] << 8 | data[1], data[2] << 4 | data[3] >> 4
            answer = data[:4] + self._dci(idx, size) + FOOTER + bytes([0x00, 0x02, 0x00, 0x08])
            self.mem[2][UI_START:UI_START + len(answer)] = answer
        else:
            raise NotImplementedError(f"VL53L8CX: a UI command of type {kind.hex()}, which the ULD never sends")
        self.status = (t_ns + COMMAND_NS, done)

    # ---------------------------------------------------------------- the DCI store
    def _dci(self, idx: int, size: int) -> bytes:
        if idx == FRAME_SIZE_IDX:
            host = bytearray(size)
            host[8:10] = struct.pack("<H", self._layout()[0])
            return swap_words(bytes(host))
        if idx == LASER_SAFETY_IDX:
            return bytes(size)
        value = self.dci.get(idx)
        if value is None:
            value = self._default(idx)
        if len(value) != size:
            raise RuntimeError(f"VL53L8CX: a DCI read of 0x{idx:04X}, {size} bytes, of a value of {len(value)}")
        return value

    def _default(self, idx: int) -> bytes:
        """`idx`'s record in the default configuration, read from its start (the module's text)."""
        if self.config is None:
            raise RuntimeError(f"VL53L8CX: a DCI read of 0x{idx:04X} before the default configuration")
        pos, blob = 0, self.config
        while pos + 4 <= len(blob):
            at, size = blob[pos] << 8 | blob[pos + 1], blob[pos + 2] << 4 | blob[pos + 3] >> 4
            if at == idx:
                return bytes(blob[pos + 4:pos + 4 + size])
            pos += 4 + size
        raise NotImplementedError(f"VL53L8CX: DCI 0x{idx:04X} is in no record RTB reads of the default configuration")

    def _host(self, idx: int) -> bytes:
        return swap_words(self.dci[idx] if idx in self.dci else self._default(idx))

    def _layout(self) -> tuple[int, list[tuple[int, int, int, int]]]:
        """The frame's size and its blocks, (index, type, size, data bytes), as the firmware builds them from the
        output list and its enables (the ULD's arithmetic in `start_ranging`)."""
        zone = self._host(ZONE_CONFIG)
        resolution = zone[0] * zone[1]
        if resolution != 64:
            raise NotImplementedError(f"VL53L8CX: {zone[0]} x {zone[1]} zones: only 8 x 8 is modelled")
        words = struct.unpack(f"<{len(self.dci[OUTPUT_LIST]) // 4}I", self._host(OUTPUT_LIST))
        enables = struct.unpack("<4I", self._host(OUTPUT_ENABLES))
        size, blocks = 0, []
        for i, bh in enumerate(words):
            if bh == 0 or not enables[i // 32] >> (i % 32) & 1:
                continue
            kind, n, idx = bh & 0xF, bh >> 4 & 0xFFF, bh >> 16
            if 1 <= kind < 0x0D:
                n = resolution  # one target a zone
                msize = kind * n
            else:
                msize = n
            if idx not in (START_IDX, METADATA_IDX, COMMONDATA_IDX, DISTANCE_IDX, TARGET_STATUS_IDX):
                raise NotImplementedError(f"VL53L8CX: output block 0x{idx:04X}, which tofd's build disables")
            blocks.append((idx, kind, n, msize))
            size += msize + 4
        return size + 24, blocks

    # ---------------------------------------------------------------- ranging
    def _start(self, t_ns: int) -> None:
        if isinstance(self.phase, (Ranging, Stopped)):
            raise NotImplementedError(f"VL53L8CX: a start while {self.phase}, with no `init` since the last: what the "
                                      "frame count reads then is not written down, so a boot ranges once")
        if self.phase is not Mcu.BOOTED:  # the ULD stops at the checksum: an MCU not booted on the pinned firmware
            raise refused("VL53L8CX", "message", self.phase)
        hz = self._host(FREQ_HZ)[1]
        if not hz:
            raise RuntimeError("VL53L8CX: ranging started at 0 Hz")
        size, blocks = self._layout()
        ranging = Ranging(t_ns, round(1e9 / hz), size, tuple(blocks))
        self._to(ranging)
        self._ranging(t_ns, ranging.period)
        self.status = (t_ns + COMMAND_NS, bytes([0, 3, 0, 0]))

    def _due(self, t_ns: int) -> None:
        r = self.phase
        if not isinstance(r, Ranging):
            return
        k = (t_ns - r.t0) // r.period - 1  # the first frame is due one period after the start (assumed)
        if k < r.next_k:
            return
        due = r.t0 + (k + 1) * r.period
        got = self.frames(due)
        if got is None:  # not there yet: the count stays, and the next read asks again
            return
        dist, status = got
        count = r.taken % 255
        host = bytearray([0x10, 0x05, 0x05, count]) + bytes(4) + bytes([0, count]) + bytes(6)
        for idx, kind, n, msize in r.blocks:
            host += struct.pack("<I", idx << 16 | n << 4 | kind)
            if idx == METADATA_IDX:
                host += bytes(8) + struct.pack("<b", SILICON_C) + bytes(msize - 9)
            elif idx == DISTANCE_IDX:
                quarters = np.round(np.asarray(dist) * 4).astype("<i2")
                host += quarters.tobytes()
            elif idx == TARGET_STATUS_IDX:
                host += np.asarray(status, dtype=np.uint8).tobytes()
            else:
                host += bytes(msize)
        host += bytes(4) + bytes([0, count, 0, 0])
        if len(host) != r.size:
            raise RuntimeError(f"VL53L8CX: a frame of {len(host)} bytes, not the layout's {r.size}")
        self._to(replace(r, taken=r.taken + 1, next_k=k + 1, frame=swap_words(bytes(host))))
        self.log.append((due, count, [int(q) for q in quarters], [int(s) for s in status]))

    # ---------------------------------------------------------------- reads
    def _read(self, t_ns: int, addr: int, n: int) -> bytes:
        if addr == BANK_SELECT and n == 1:
            return bytes([self.bank])
        if self.bank in FIRMWARE_BANKS:
            raise NotImplementedError("VL53L8CX: a read of a firmware bank, which the ULD never makes")
        if self.bank == 2:
            if addr == 0x0000:
                self._due(t_ns)
                phase = self.phase
                if n == 4:
                    count = phase.count if isinstance(phase, (Ranging, Stopped)) else NO_TARGET
                    return bytes([count, 0x05, 0x05, 0x10])
                if isinstance(phase, Ranging) and n == phase.size:
                    if not phase.taken:
                        raise NotImplementedError("VL53L8CX: a read of a whole frame before the first: what the chip "
                                                  "sends then is not modelled, and `tofd` reads one only once it is "
                                                  "there")
                    return phase.frame
            if addr == UI_STATUS and n == 4:
                ready, value = self.status
                return value if t_ns >= ready else bytes(4)
        if addr + n > 0x8000:
            raise RuntimeError(f"VL53L8CX: a read of {n} bytes at 0x{addr:04X} runs past its bank")
        return bytes(self.mem[self.bank][addr:addr + n])


class SampledFrames:
    """The chip's `frames` in the devices process: the frame the physics' `Caster` put in the tables (`FRAME`), once it is the
    one that is due or a later one, and None until then."""

    def __init__(self, sample):
        self.sample = sample

    def __call__(self, due_ns: int) -> tuple[np.ndarray, np.ndarray] | None:
        stamp, *values = self.sample.read()
        if stamp < due_ns:
            return None
        return np.array(values[:64]) / 4.0, np.array(values[64:], np.uint8)  # the chip rounds to quarters again, exactly


class Caster:
    """The optics' side of the tables, in the physics process: `cast(t_ns)`, at each physics step with its time on the host's
    clock, ray-casts the frame that has fallen due on the grid the chip said it ranges on (`RANGING`) and puts it in the tables
    (`FRAME`). One cast and one draw of the noise a frame, as the chip asked for them at its reads; the frame is cast at the
    first step at or after its due time, 5 ms late at the most. `cast_n` counts them, `starts` the chip's ranging starts seen,
    and `newest` is the last frame as (quarter mm, statuses)."""

    def __init__(self, frames: Frames, ranging, frame):
        self.frames, self.ranging, self.frame = frames, ranging, frame
        self.stamp = -1  # the last frame's due ns
        self.cast_n = self.starts = 0
        self.began: int | None = None  # the start last seen
        self.newest: tuple[list[int], list[int]] | None = None

    def cast(self, t_ns: int) -> None:
        t0, period = self.ranging.read()
        if t0 < 0 or period <= 0:  # not ranging (or the tables' zeros, before the chip has said)
            self.began = None
            return
        if t0 != self.began:
            self.starts += 1
            self.began = t0
        k = (t_ns - t0) // period - 1  # the chip's own arithmetic (`VL53L8CX._due`)
        if k < 0:
            return
        due = t0 + (k + 1) * period
        if due <= self.stamp:
            return
        dist, status = self.frames(due)
        quarters, status = np.round(dist * 4).astype("<i2").tolist(), np.asarray(status).tolist()
        self.frame.write(due, *quarters, *status)
        self.stamp, self.cast_n = due, self.cast_n + 1
        self.newest = (quarters, status)


class RayFrames:
    """The VL53L8CX's optics: 8 x 8 zones of 5.625 degrees over the datasheet's 45 x 45 degree
    field, 3 x 3 rays a zone from the MJCF's `tof` site. The sensor's frame is +x forward, the boresight, +y left and +z
    up, and zone `8 r + c` is row `r` from the top and column `c` from the sensor's left: the maker's stated convention
    (`kinematics/src/tof.rs` at daemon-v0.18.3, `src/mjlab_microduck/sim/tof.py` at `microduck_rl` `bae39f5`), and the
    pinned MJCF agrees (measured: +x is the only one of the site's axes that leaves the head's shell). The rays are the
    maker's too: on its grid of elevation and azimuth, `[cos e cos a, cos e sin a, sin e]`, not a tangent plane's, which
    differs by 1.07 degrees at the corners (derived), and meeting anything in the scene, the robot's own body included
    ("Self-hits are reported, not filtered"), since none of its body is in the field standing or walking. How the real module's lens and mounting give that order is open. A zone's distance is the median of its hits with Gaussian noise of max(4 mm, 1.85 %), in
    quarter millimetres; a hit within 4 m is status 5 and none 255 with distance 0 (assumed from the maker's simulation;
    research question 8)."""

    ZONES, SUB, FIELD_DEG, RANGE_MM = 8, 3, 45.0, 4000.0

    def __init__(self, model, data, site: int, rng: np.random.Generator):
        import mujoco

        self.mujoco, self.model, self.data, self.site = mujoco, model, data, site
        self.rng = rng
        zone = math.radians(self.FIELD_DEG) / self.ZONES
        steps = (np.arange(self.ZONES * self.SUB) + 0.5) * zone / self.SUB - math.radians(self.FIELD_DEG) / 2
        e, a = np.meshgrid(-steps, -steps, indexing="ij")  # row-major from the top-left
        v = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)  # +x forward, +y left, +z up
        self.local = v.reshape(-1, 3)
        n = self.ZONES * self.SUB
        rows, cols = np.divmod(np.arange(n * n), n)
        self.zone_of = (rows // self.SUB) * self.ZONES + cols // self.SUB
        self.zone_rays = [np.nonzero(self.zone_of == z)[0] for z in range(self.ZONES * self.ZONES)]  # each zone's rays
        self.geom = np.zeros(n * n, np.int32)
        self.dist = np.zeros(n * n)

    def __call__(self, t_ns: int) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        vec = self.local @ d.site_xmat[self.site].reshape(3, 3).T
        dist, status = np.zeros(64), np.full(64, NO_TARGET, np.uint8)
        for z, m in enumerate(self._zones(d.site_xpos[self.site].copy(), vec)):
            if m is None:
                continue
            m += self.rng.normal(0.0, max(4.0, 0.0185 * m))
            dist[z], status[z] = max(0.0, round(m * 4) / 4), VALID
        return dist, status

    def _zones(self, origin: np.ndarray, vec: np.ndarray) -> list[float | None]:
        """Each zone's distance in mm before its noise, None for no target: the median of its hits, within range."""
        self.mujoco.mj_multiRay(self.model, self.data, origin, vec.ravel(), None, 1, -1, self.geom, self.dist, None,
                                len(vec), self.RANGE_MM / 1000 * 2)
        mm = np.where(self.geom >= 0, self.dist * 1000.0, np.inf)
        out: list[float | None] = []
        for rays in self.zone_rays:
            hits = mm[rays]
            hits = hits[np.isfinite(hits)]
            m = float(np.median(hits)) if hits.size else math.inf
            out.append(m if m <= self.RANGE_MM else None)
        return out


# The sensor's reach for `ReturnFrames` (rtb/kits/surfaces.py's `Reach`): DS14161's Table 17 at 8 x 8 and 15 Hz on a
# white target, 4,000 mm in the dark and 1,550 mm at 5 klux; ST's white is 88 % (assumed:
# the note reads "white")
REACH = Reach(reflectance=0.88, dark_m=4.0, bright_m=1.55)
GROUP_MM = (40.0, 0.01)  # rays within 40 mm and 1 % of each other are one target's (the Crazyflie's rangers' grouping)


class ReturnFrames(RayFrames):
    """The optics under physics calibrated (rtb/kits/surfaces.py's `Returns`, the sensor's `REACH`): the rays pass through
    glass met askew, and a zone reports the target that returns it the most light, the rays that agree on its distance
    together, when that light over the zone reaches the weakest the sensor reports in the world's light: a target
    filling the zone is seen as far as the datasheet's figure for its reflectance, a dark one nearer, and less far in
    daylight. Its distance is the signal-weighted mean of those rays'. `floors`: the world's floors by place."""

    def __init__(self, model, data, site: int, rng: np.random.Generator, floors: Floors):
        super().__init__(model, data, site, rng)
        self.returns = Returns(model, data, floors, REACH)
        self.per_zone = self.SUB * self.SUB

    def _zones(self, origin: np.ndarray, vec: np.ndarray) -> list[float | None]:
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
            if best is None or light / self.per_zone < 1.0:
                out.append(None)
            else:
                out.append(float(np.sum(share[best] * mm[best]) / light))
        return out


def _groups(rays: np.ndarray, mm: np.ndarray) -> list[np.ndarray]:
    """Rays in order of distance, in runs whose neighbours agree within `GROUP_MM`: each run one target's."""
    out: list[list[int]] = []
    for i in rays.tolist():
        if out and mm[i] - mm[out[-1][-1]] <= GROUP_MM[0] + GROUP_MM[1] * mm[i]:
            out[-1].append(i)
        else:
            out.append([i])
    return [np.array(g) for g in out]
