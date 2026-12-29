"""RTB's stand-in for the Python package `aioserial`, which neither Ubuntu nor ROS packages: the two calls stretch_body's
transport awaits on a pyserial port. The package runs each in a thread of its own; here they run where they are awaited,
since the transport reads only bytes that have come and a board's frame fits the port's buffer."""

import serial


class AioSerial(serial.Serial):
    async def read_async(self, size: int = 1) -> bytes:
        return self.read(size)

    async def write_async(self, data) -> int:
        return self.write(data)
