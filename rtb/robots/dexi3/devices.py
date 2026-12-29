"""The Raspberry Pi's two serial ports, in the devices process: a byte to or from PX4 takes its wire's time."""

from __future__ import annotations

import socket
from pathlib import Path

from rtb.hosts.links import Accepted, Arrivals, Models, PtyLink, wire_ns
from rtb.hosts.realtime.tables import Layout, Tables

from .uarts import name

LOOK_NS = 2_000_000  # between two looks at what PX4 has sent, which it sends at each 4 ms tick
QUEUED_NS = 100_000_000  # what PX4 sends past this much of the wire's time is lost, as when a port's buffer is full


class Uart:
    """One port, 8N1 at `baud`, with PX4 at the far end of `far`."""

    def __init__(self, far: socket.socket, baud: int):
        self.far, self.baud = far, baud
        self.to_pi, self.to_px4 = Arrivals(), Arrivals()
        self.pi_done = self.px4_done = 0  # when the wire is done with what each side has sent

    def command(self, t_ns: int, data: bytes) -> list[Accepted]:
        self.pi_done = max(self.pi_done, t_ns) + wire_ns(len(data), self.baud)
        self.to_px4.put(self.pi_done, data)
        return [Accepted()]

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        return self.to_pi.due(t_ns)

    def next_ns(self) -> int | None:
        return self.to_pi.next_ns()

    def busy_ns(self) -> int:
        return self.pi_done

    def look(self, now_ns: int) -> None:
        try:
            for _, data in self.to_px4.due(now_ns):
                self.far.sendall(data)
            data = self.far.recv(65536, socket.MSG_DONTWAIT)
        except (BlockingIOError, BrokenPipeError, ConnectionResetError):  # nothing yet, or PX4 has gone, which its host judges
            return
        if data and self.px4_done < now_ns + QUEUED_NS:
            self.px4_done = max(self.px4_done, now_ns) + wire_ns(len(data), self.baud)
            self.to_pi.put(self.px4_done, data)


class Devices(Models):
    def __init__(self, folder: str, bauds: dict[str, int]):
        self.uarts = []
        self.serial = {}
        for port, baud in bauds.items():
            far = socket.socket(socket.AF_UNIX)
            far.connect(str(Path(folder, name(port))))
            uart = Uart(far, baud)
            self.uarts.append(uart)
            self.serial[port] = lambda tty, uart=uart: PtyLink(uart, tty)

    def tick(self, now_ns: int) -> int:
        for uart in self.uarts:
            uart.look(now_ns)
        return now_ns + LOOK_NS


def make(layout: Layout, tables: Tables, config: dict) -> Devices:
    return Devices(**config)
