"""What every emulated servo bus shares, whatever its protocol: a servo's register file, the faults a test names, and
the packet log's hook. Feetech's STS3215 bus (rtb/kits/sts3215.py, LeKiwi) and the Dynamixel protocol 2.0 bus
(rtb/kits/dynamixel.py, the TurtleBot3's XL430s) build on it; their codecs stay apart, because the program reading each
sees a different header, check, sign rule and instruction set.

Only what both buses use lives here (moved from sts3215.py with no change in behaviour). Each bus keeps its own:
- the wire's timing, which is the links' (`rtb.hosts.links.wire_ns`) and a device's own return delay, so a bus that
  models it (Dynamixel's) owns it, and LeKiwi's, which answers at once, has none;
- the EEPROM's rules: Feetech's Lock is stored with no effect, and the X series' torque lock is dynamixel.py's.
"""

from __future__ import annotations

from contextlib import nullcontext


class Registers:
    """A servo's register file, `mem` (a bytearray the servo sets up, or the tables' `RegisterFile` over memory the world's two
    processes share: rtb/hosts/realtime/tables.py), read and written as little-endian words. Both
    protocols are little-endian; Dynamixel's signed items are two's complement (`signed=True`), Feetech's are sign and
    magnitude, which sts3215.py encodes itself."""

    mem: bytearray

    def group(self):
        """The writes made inside it are one group to the other side of the tables, which sees all of them or none (tables.py's
        `RegisterFile.group`); a plain bytearray's have no other side."""
        return self.mem.group() if hasattr(self.mem, "group") else nullcontext()

    def get(self, addr: int, n: int, signed: bool = False) -> int:
        return int.from_bytes(self.mem[addr:addr + n], "little", signed=signed)

    def put(self, addr: int, n: int, value: int, signed: bool = False) -> None:
        self.mem[addr:addr + n] = value.to_bytes(n, "little", signed=signed)


class Faults:
    """Faults injected by name, never at a guessed rate: `drop` withholds the status of an (instruction, servo,
    occurrence), and `corrupt` spoils its check, the packet's last byte (Feetech's checksum, Dynamixel's CRC's high
    byte). `seen` counts the statuses asked for so far, by (instruction, servo), so a test names the next ones from it.
    Every status a bus builds passes through `faulted`. A bus is a `Faults`, so a test names them on the bus itself
    (`bus.drop`, `bus.corrupt`, `bus.seen`)."""

    def __init__(self):
        self.drop: set[tuple[int, int, int]] = set()
        self.corrupt: set[tuple[int, int, int]] = set()
        self.seen: dict[tuple[int, int], int] = {}

    def faulted(self, inst: int, servo_id: int, packet: bytes) -> bytes | None:
        """The status as it reaches the host: None when this occurrence is dropped, spoiled when it is corrupted."""
        key = (inst, servo_id)
        self.seen[key] = n = self.seen.get(key, 0) + 1
        if (inst, servo_id, n) in self.drop:
            return None
        if (inst, servo_id, n) in self.corrupt:
            return packet[:-1] + bytes([packet[-1] ^ 0xFF])
        return packet


def no_log(direction: str, packet: bytes) -> None:
    """The packet log's hook when a bus is given none. A bus calls its hook with every packet both ways, as
    ("h2s" | "s2h", packet): host to servo, and servo to host."""
