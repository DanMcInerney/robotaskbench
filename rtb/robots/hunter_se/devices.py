"""The Hunter SE's RPLIDAR and ZED-F9P in the devices process, each behind its own USB port."""

from __future__ import annotations

from rtb.hosts.links import Models, PtyLink
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Stream, Tables
from rtb.kits import rplidar, ublox

LIDAR_PORT, GNSS_PORT = "/dev/ttyUSB0", "/dev/ttyACM0"  # the two drivers' own defaults
SCAN, LIDAR_COMMANDS, FIXES = "scan", "lidar_commands", "fixes"


def layout() -> Layout:
    """Seconds of each: 250 lots of about 90 bytes from the lidar a second, and 5 fixes of about 110."""
    return Layout(Stream(SCAN, 1 << 16, PLANT), Stream(LIDAR_COMMANDS, 256, DEVICES), Stream(FIXES, 1 << 12, PLANT))


class Devices(Models):
    def __init__(self, tables: Tables):
        lidar = rplidar.Port(tables.stream(SCAN), tables.stream(LIDAR_COMMANDS))
        gnss = ublox.Port(tables.stream(FIXES))
        self.serial = {LIDAR_PORT: lambda tty: PtyLink(lidar, tty), GNSS_PORT: lambda tty: PtyLink(gnss, tty)}


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(tables)
