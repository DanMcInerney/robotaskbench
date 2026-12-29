"""The device side of tests/fixtures/realtime_standin.py: a chip on `/dev/i2c-1` that answers what the kit's
`devices_config` says."""

from __future__ import annotations

from rtb.hosts.links import Models
from rtb.hosts.realtime.tables import Layout, Tables


class Chip:
    def __init__(self, answer: bytes):
        self.answer = answer

    def transaction(self, t_ns, messages):
        return [self.answer[:m.length] for m in messages if m.read]


class Devices(Models):
    def __init__(self, chip: int, answer: bytes):
        self.i2c = {"/dev/i2c-1": {chip: Chip(answer)}}


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(config["chip"], config["answer"].encode())
