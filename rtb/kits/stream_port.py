"""The tty's side of a sensor that streams: in the devices process, so an answer never waits for the physics. Its head,
in the physics process, hands it each record stamped with the ns it reaches the driver."""

from __future__ import annotations

import struct

from ..hosts.links import Arrivals

STAMP = struct.Struct("<q")


class StreamPort:
    """A `links.PtyLink` device over the head's stream `records`. The kind of port adds `command`."""

    def __init__(self, records):
        self._records = records
        self._due = Arrivals()  # an answer comes before a record that is still on its way
        self._read = 0  # when the wire has carried all that the driver wrote

    def _keep(self, at: int, data: bytes) -> None:
        self._due.put(at, data)

    def _take(self) -> None:
        while (record := self._records.take()) is not None:
            self._keep(STAMP.unpack_from(record)[0], record[STAMP.size:])

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        self._take()
        return self._due.due(t_ns)

    def next_ns(self) -> int | None:
        self._take()
        return self._due.next_ns()

    def busy_ns(self) -> int:
        return self._read
