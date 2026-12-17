"""The SO-101's device side, in the devices process (rtb/hosts/realtime/devices.py): its six STS3215s' bus, which LeRobot's follower reads over the PC's tty, answered from the tables' register files
that the kit's plant side (rtb/robots/so101/kit.py) keeps up to date. The bus and what it shares with the kit are
rtb/kits/sts3215_devices.py's, as LeKiwi's are.
"""

from __future__ import annotations

from rtb.hosts.realtime.tables import Layout, Tables
from rtb.kits import sts3215_devices as sd
from rtb.kits.sts3215_devices import BUS, servo_file  # noqa: F401 (the kit's names for them)

from . import realtime as sr

SERVOS = tuple(range(1, 7))  # the follower's motor ids: its joints', shoulder pan to wrist roll, then the gripper's


def layout() -> Layout:
    return sd.layout(SERVOS)


def make(layout: Layout, tables: Tables, config: dict) -> sd.Devices:
    """The devices process's models (devices.py), over its side of the tables."""
    return sd.Devices(tables, bool(config.get("records")), SERVOS, sr.BUS_PORT, "The SO-101")
