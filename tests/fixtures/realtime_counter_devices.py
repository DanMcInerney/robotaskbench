"""The device side of tests/fixtures/realtime_counter.py: a chip whose read answers what the same transaction wrote, and which
holds the devices process for `stall_s` at its `stall_at`th transaction."""

from __future__ import annotations

import time

from rtb.hosts.links import Models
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


class Devices(Models):
    def __init__(self, chip: int, stall_at: int, stall_s: float):
        self.i2c = {"/dev/i2c-1": {chip: CounterChip(stall_at, stall_s)}}


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(config["chip"], config["stall_at"], config["stall_s"])
