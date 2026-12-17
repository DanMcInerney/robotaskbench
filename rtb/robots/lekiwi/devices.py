"""LeKiwi's device side, in the devices process (rtb/hosts/realtime/devices.py):
the nine STS3215s' bus that LeRobot's host reads over its tty, answered from the tables' register files, which the
kit's plant side (rtb/robots/lekiwi/kit.py) keeps up to date. The bus and what it shares with the kit are
rtb/kits/sts3215_devices.py's, as the SO-101's are.
"""

from __future__ import annotations

from rtb.hosts.realtime.tables import Layout, Tables
from rtb.kits import sts3215_devices as sd
from rtb.kits.sts3215_devices import BUS, servo_file  # noqa: F401 (the kit's names for them)

from . import realtime as lr

SERVOS = tuple(range(1, 10))  # LeKiwi's motor ids: the arm's six, then the wheels' (kit.py's WHEEL_IDS)


def layout() -> Layout:
    return sd.layout(SERVOS)


def make(layout: Layout, tables: Tables, config: dict) -> sd.Devices:
    """The devices process's models (devices.py), over its side of the tables."""
    return sd.Devices(tables, bool(config.get("records")), SERVOS, lr.BUS_PORT, "LeKiwi")
