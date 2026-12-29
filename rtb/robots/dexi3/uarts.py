"""The flight controller's side of the two serial ports between PX4 and the drone's Raspberry Pi: a socket for each
carries its bytes between the physics process, which has PX4, and the devices process, which has the Pi's ttys.

The power monitor reports on the MAVLink port too, so what the Pi sends there goes in message by message, and what would
restart PX4 or reach its simulated sensors is refused (rtb/bridges/px4_wire.py). The other port is PX4's DDS client's.
"""

from __future__ import annotations

import shutil
import socket
import tempfile
from pathlib import Path

from pymavlink.dialects.v20 import common as mav

from rtb.bridges.px4_wire import Telem, denied, drained, permitted, written

MAVLINK, DDS = "/dev/ttyAMA0", "/dev/ttyAMA3"  # the Pi's ends, as DroneBlocks' start-up opens them
KEPT = 8192  # bytes toward PX4 kept for a port it hasn't read, as many as a serial driver's buffer: past it they are lost


def name(port: str) -> str:
    return port.rsplit("/", 1)[-1]


class Uarts:
    """PX4's link (`Px4Quad.link`). PX4 powers up alone, until the devices process has `met`."""

    def __init__(self):
        self.folder = Path(tempfile.mkdtemp(prefix="rtb-dexi3-"))
        self.waiting = {port: socket.socket(socket.AF_UNIX) for port in (MAVLINK, DDS)}
        for port, listener in self.waiting.items():
            listener.bind(str(self.folder / name(port)))
            listener.listen(1)
            listener.settimeout(10)
        self.wires: dict[str, socket.socket] = {}
        self.telem, self.parser = Telem(), mav.MAVLink(None)
        self.parser.robust_parsing = True
        self.to_dds = bytearray()
        self.lost = 0  # bytes of either way with no room for them

    def met(self) -> None:
        for port, listener in self.waiting.items():
            self.wires[port] = listener.accept()[0]
            self.wires[port].setblocking(False)

    def start(self, adapter, delay_ms) -> None:
        """Nothing: the radio's delay is the network's, on the Pi's far side."""

    def pump(self, fc, t, charge=None, cells=3) -> None:
        if charge is not None:
            self.telem.battery(charge, cells)
        for msg in self.parser.parse_buffer(self._heard(MAVLINK)) or ():
            if not permitted(msg):
                self._say(MAVLINK, denied(msg) or b"")
            elif self.telem.room:
                self.telem.out.extend(msg.get_msgbuf())
            else:
                self.lost += len(msg.get_msgbuf())
        written(fc.serial, self.telem.out)
        self._say(MAVLINK, drained(fc.serial))
        heard = self._heard(DDS)
        room = KEPT - len(self.to_dds)
        self.lost += max(0, len(heard) - room)
        self.to_dds += heard[:room]
        written(fc.dds, self.to_dds)
        self._say(DDS, drained(fc.dds))

    def _heard(self, port: str) -> bytes:
        try:
            return self.wires[port].recv(65536) if self.wires else b""
        except BlockingIOError:
            return b""

    def _say(self, port: str, data: bytes) -> None:
        if data and self.wires:
            try:
                self.lost += len(data) - self.wires[port].send(data)
            except BlockingIOError:
                self.lost += len(data)

    def close(self) -> None:
        for s in (*self.waiting.values(), *self.wires.values()):
            s.close()
        shutil.rmtree(self.folder, ignore_errors=True)
