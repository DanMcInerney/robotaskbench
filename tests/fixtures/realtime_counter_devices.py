"""The counter-echo stand-in's device side (tests/fixtures/realtime_counter.py), in the devices process: the chip at 0x28 on
`/dev/i2c-1` echoes the write of a transaction in its read, and holds the process for `stall_s` once, at its `stall_at`th
transaction, as a world does that is away for that long: nothing is polled, nothing answered. The kit names this file by its
path, since a fixture is not in the package (devices.py loads it so)."""

from __future__ import annotations

import time

from rtb.hosts.realtime.tables import Layout, Tables


class CounterChip:
    def __init__(self, stall_at: int, stall_s: float):
        self.seen, self.stall_at, self.stall_s = 0, stall_at, stall_s

    def transaction(self, t_ns, messages):
        self.seen += 1
        if self.seen == self.stall_at:
            time.sleep(self.stall_s)
        sent = b"".join(m.data for m in messages if not m.read)
        return [sent[:m.length] for m in messages if m.read]


class Devices:
    spi: dict = {}
    serial: dict = {}

    def __init__(self, chip: int, stall_at: int, stall_s: float):
        self.i2c = {"/dev/i2c-1": {chip: CounterChip(stall_at, stall_s)}}

    def asked(self, what: dict) -> dict:
        raise ValueError(f"the stand-in is asked nothing, not {sorted(what)}")


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(config["chip"], config["stall_at"], config["stall_s"])
