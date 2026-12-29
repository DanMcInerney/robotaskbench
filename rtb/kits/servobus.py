"""What the servo buses share (Feetech's, sts3215.py, and the Dynamixel protocol 2.0's, dynamixel.py): a servo's
register file, faults a test names, the packet log's hook, and the bus behind a tty."""

from __future__ import annotations

from contextlib import nullcontext

from ..hosts.links import Arrivals, PtyLink, Refusal, Taken, wire_ns


class Registers:
    """A servo's register file, little-endian: `mem` is a bytearray, or the tables' `RegisterFile`, which the world's
    processes share. `signed` is Dynamixel's two's complement. Feetech's sign and magnitude is sts3215.py's."""

    mem: bytearray

    def group(self):
        """The other process sees all of the writes made inside it, or none."""
        return self.mem.group() if hasattr(self.mem, "group") else nullcontext()

    def get(self, addr: int, n: int, signed: bool = False) -> int:
        return int.from_bytes(self.mem[addr:addr + n], "little", signed=signed)

    def put(self, addr: int, n: int, value: int, signed: bool = False) -> None:
        self.mem[addr:addr + n] = value.to_bytes(n, "little", signed=signed)


class Faults:
    """Faults by name, never at a guessed rate: `drop` withholds the status of an (instruction, servo, occurrence),
    `corrupt` spoils its last byte, the check's. `seen` counts statuses by (instruction, servo)."""

    def __init__(self):
        self.drop: set[tuple[int, int, int]] = set()
        self.corrupt: set[tuple[int, int, int]] = set()
        self.seen: dict[tuple[int, int], int] = {}

    def faulted(self, inst: int, servo_id: int, packet: bytes) -> bytes | None:
        """The status as it reaches the host, None where it is dropped."""
        key = (inst, servo_id)
        self.seen[key] = n = self.seen.get(key, 0) + 1
        if (inst, servo_id, n) in self.drop:
            return None
        if (inst, servo_id, n) in self.corrupt:
            return packet[:-1] + bytes([packet[-1] ^ 0xFF])
        return packet


def no_log(direction: str, packet: bytes) -> None:
    """A bus's log hook, called with every packet: "h2s" from the host, "s2h" from a servo."""


class TtyBus:
    """A bus behind a Linux program's tty (rtb/hosts/links.py's `PtyLink`), half duplex. `bus.take(start_ns, data)`
    gives the statuses, each stamped at its last byte's arrival, and a result a packet. Bytes at another baud are
    refused: what a servo makes of them is not modelled. `waits`: the program's next bytes go out after the statuses it
    asked for."""

    def __init__(self, bus, waits: bool = False):
        self.bus, self.waits = bus, waits
        self.t_ns = 0  # when the bytes being taken reached the tty: a log's time
        self._free = 0  # when the program's last bytes have gone out
        self._read = 0  # the same, with the refused bytes counted
        self._last = 0  # when the last status arrives
        self._statuses = Arrivals()  # in any order: a servo slow to answer, a faster one after it
        self.due, self.next_ns = self._statuses.due, self._statuses.next_ns

    def link(self, tty) -> PtyLink:
        self.port = PtyLink(self, tty)
        return self.port

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self.t_ns = t_ns
        sending = wire_ns(len(data), self.bus.baud)
        self._read = max(t_ns, self._read) + sending
        baud = self.port.tty.termios2()[1]
        if baud != self.bus.baud:
            return [Refusal(f"the program sent {len(data)} bytes at {baud} baud on a bus at {self.bus.baud}: what the "
                            "servos make of them is not modelled")]
        start = max(t_ns, self._free, self._last if self.waits else 0)
        self._free = start + sending
        statuses, results = self.bus.take(start, data)
        for at, packet in statuses:
            self._statuses.put(at, packet)
            self._last = max(self._last, at)
        return results

    def busy_ns(self) -> int:
        return max(self._read, self._free, self._last)
