"""The stand-in kit's device side (tests/fixtures/realtime_standin.py), in the devices process: a chip at 0x28 on `/dev/i2c-1`
that answers `rtb!` (the chip's address and answer are the kit's devices_config). The kit names this file by its path, since a fixture is not in the package (devices.py loads it so)."""

from __future__ import annotations

from rtb.hosts.realtime.tables import Layout, Tables


class Chip:
    def __init__(self, answer: bytes):
        self.answer = answer

    def transaction(self, t_ns, messages):
        return [self.answer[:m.length] for m in messages if m.read]


class Devices:
    spi: dict = {}
    serial: dict = {}

    def __init__(self, chip: int, answer: bytes):
        self.i2c = {"/dev/i2c-1": {chip: Chip(answer)}}

    def asked(self, what: dict) -> dict:
        raise ValueError(f"the stand-in is asked nothing, not {sorted(what)}")


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(config["chip"], config["answer"].encode())
