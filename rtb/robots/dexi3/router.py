"""RTB's stand-in for the drone's mavlink-router, by DroneBlocks' main.conf: what PX4 says goes to the newest program
heard on each UDP port, and what a program says goes to PX4. Two programs on one port take turns, as there.

    python3 router.py /dev/ttyAMA0 14550 14540
"""

import os
import select
import socket
import sys
import tty


def messages(buffer: bytearray):
    """The whole MAVLink messages at the head of `buffer`, which they leave: version 1 or 2, by their lengths."""
    while len(buffer) >= 3:
        if buffer[0] == 0xFD:
            length = 12 + buffer[1] + (13 if buffer[2] & 1 else 0)
        elif buffer[0] == 0xFE:
            length = 8 + buffer[1]
        else:
            del buffer[0]
            continue
        if len(buffer) < length:
            return
        yield bytes(buffer[:length])
        del buffer[:length]


def main(device: str, ports: list[str]) -> None:
    uart = os.open(device, os.O_RDWR | os.O_NOCTTY)
    tty.setraw(uart)
    servers, peers, heard = [], {}, bytearray()
    for port in ports:
        servers.append(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        servers[-1].bind(("0.0.0.0", int(port)))
    print("routing", device, "to UDP", *ports, flush=True)
    while True:
        for ready in select.select([uart, *servers], [], [])[0]:
            if ready != uart:
                data, peers[ready] = ready.recvfrom(65535)
                os.write(uart, data)
                continue
            heard += os.read(uart, 4096)
            for message in messages(heard):
                for server, peer in peers.items():
                    try:
                        server.sendto(message, peer)
                    except OSError:  # its program has gone: the next one heard takes its place
                        pass


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
