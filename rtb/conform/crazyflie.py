"""The Crazyflie's link for `rtb dev record` and `rtb dev conform`: Bitcraze's CRTP (its facts are in
rtb/robots/crazyflie/wire.py).

**Recorded** at cflib's link layer, in the SDK's own process (rtb/conform/crtp_hook.py): a real drone's link is the
Crazyradio over USB, where no relay can sit. `rtb dev record crazyflie -- COMMAND` runs the command (a Python script using
cflib, with the drone's URI: `radio://0/80/2M/E7E7E7E7E7` for a real one, `udp://HOST:19850` for RTB's wire) with the
hook loaded, and keeps every packet cflib sent and took, header included. Channel: `crtp` (each packet's bytes).

**Replayed** over UDP to RTB's wire, one packet to a datagram, as cflib's UDP driver sends them; what comes back is
taken as cflib takes it (`CRTPPacket` sets the header's two reserved bits). Each packet goes on its own cflib thread
(`thread`: the link's pings and a commander's setpoints keep their timers) once what it waited for has come
(`awaited`). The radio's null and RSSI acknowledgements (port 15, channel 3), which the hook leaves out, are ignored if
a recording has them.

**Compared:** a reply is matched to the oldest open request on its port and channel that it begins like, as cflib's
expected replies match them: the link's echo by its whole payload (cflib's 10 Hz ping), a table of contents' info and
items by their command and index, a parameter's read and write by its id, a log block's control command by its
command and block, a memory read or write by its id and address, the supervisor's answer by its command (with the top
bit the answer sets). Its bytes must match exactly: table entries, CRCs, errno codes, values. Setpoints (ports 3, 6, 7
and 8) are answered by nothing; anything else the drone sends unasked (the console, the high-level commander's
answers) counts as a reply to no request. Log data (port 5, channel 2) are streams, one per block, compared by rate and
length. The latency groups are the ports.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import socket
import subprocess
import tempfile
import threading
from pathlib import Path

from ..robots.crazyflie.crtp import GENERIC, HL, LINK, LOG, MEM, PARAM, PLATFORM, RESET, SUPERVISOR, TOC_INFO
from ..robots.crazyflie.wire import PORT
from .protocol import Role
from .recording import ROBOT, SDK, Packet, Writer

RECORDED_AT = "cflib's link layer (any URI), logged in the SDK's process"
STEP_S = 0.001  # the kit reads the wire and its radio sends at every simulated ms (rtb/robots/crazyflie/wire.py)
NAMES = {0: "console", PARAM: "param", 3: "commander", MEM: "mem", LOG: "log", 6: "localization", GENERIC: "generic",
         HL: "high-level", SUPERVISOR: "supervisor", PLATFORM: "platform", LINK: "link"}
RESERVED = 0x0C  # the header's two bits cflib sets on every packet
NULL_CHANNEL = 3  # port 15's channel 3: the radio's null packets, and the RSSI its acknowledgements carry


def prefix(port: int, channel: int, data: bytes) -> int | None:
    """How many bytes of a request its reply begins with, after the header, as cflib's expected replies match them;
    None for a packet the firmware answers with nothing. The same count holds for the reply."""
    if port == LINK:
        return {0: len(data), 1: 0}.get(channel)
    if port == PLATFORM:
        return 1
    if port in (PARAM, LOG) and channel == 0:  # tables of contents: info (1 byte), or item (command, 2-byte index)
        return 1 if data[:1] == bytes([TOC_INFO]) else 3
    if port == PARAM:
        return {1: 2, 2: 2, 3: 1}.get(channel)
    if port == LOG and channel == 1:  # log control: command and block, but reset has no block
        return 1 if data[:1] == bytes([RESET]) else 2
    if port == MEM:  # info: the number (1 byte) or a memory's details (2); read and write: id and address
        return {0: 1 if data[:1] == b"\x01" else 2, 1: 5, 2: 5}.get(channel)
    if port == SUPERVISOR:
        return 1
    return None


def _key(port: int, channel: int, data: bytes, n: int) -> str:
    head = bytes([data[0] & 0x7F]) + data[1:n] if port == SUPERVISOR and n else data[:n]  # the answer's top bit
    return f"{NAMES.get(port, port)} {channel}: {head.hex()}"


def thread(port: int, channel: int) -> str:
    """cflib's timeline that sends a packet: its link's ping timer (the echo, 10 times a second), the setpoint thread
    of a commander (MotionCommander's, every 0.2 s), or the program's own."""
    if port == LINK and channel == 0:
        return "ping"
    return "setpoints" if port in (3, GENERIC) else "main"


def awaited(port: int, channel: int) -> bool:
    """Whether cflib waits for the answer before it goes on: the connection's steps, the tables of contents, parameter
    reads and writes, log control, memory and the supervisor's state, but not its ping, nor an arming or a crash
    recovery request (sent, never waited for)."""
    return not (port == LINK and channel == 0) and not (port == SUPERVISOR and channel == 1)


def role(p: Packet) -> Role:
    if p.ch != "crtp":
        raise ValueError(f"the Crazyflie has no channel {p.ch!r}")
    port, channel, data = p.data[0] >> 4, p.data[0] & 3, p.data[1:]
    if port == LINK and channel == NULL_CHANNEL:  # a radio's acknowledgement, null or with its RSSI: the link's own
        return Role("ignore")
    n = prefix(port, channel, data)
    if p.to == ROBOT:
        if n is None:
            return Role("send", thread=thread(port, channel))
        return Role("request", _key(port, channel, data, n), group=NAMES.get(port, str(port)),
                    label=f"{NAMES.get(port, port)} {channel} {data.hex()}", awaited=awaited(port, channel),
                    thread=thread(port, channel))
    if port == LOG and channel == 2:
        return Role("stream", f"log block {data[0]}", form=f"{len(data)} bytes")
    return Role("reply", _key(port, channel, data, n or 0), form=data.hex())


def run(command: list[str], out: Writer) -> int:
    """Run the command with the hook loaded, and keep what it logged; the command's exit code."""
    with tempfile.TemporaryDirectory() as hook:
        shutil.copyfile(Path(__file__).with_name("crtp_hook.py"), Path(hook) / "sitecustomize.py")
        log = Path(hook) / "crtp.jsonl"
        path = os.pathsep.join(p for p in (hook, os.environ.get("PYTHONPATH")) if p)
        env = {**os.environ, "PYTHONPATH": path, "RTB_RECORD_CRTP": str(log)}
        code = subprocess.run(command, env=env, check=False).returncode
        if not log.exists():
            raise RuntimeError("the command logged no CRTP: it must be Python with cflib, opening a link")
        for line in log.read_text(encoding="utf-8").splitlines():
            out.add_packet(Packet.parse(json.loads(line)))
    return code


class Transport:
    """cflib's UDP driver for a replay: each packet a datagram from `client` to the wire at `host`, and each datagram
    back passed to `received` stamped by `clock`, as cflib takes it."""

    def __init__(self, host: str, client: str, clock, received):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:  # closed here if the transport is never made: no one holds one to close
            self.sock.bind((client, 0))
            self.sock.connect((host, PORT))
            self.clock, self.received = clock, received
            self.stopping = threading.Event()
            self.thread = threading.Thread(target=self._listen, daemon=True)
            self.thread.start()
        except BaseException:
            self.sock.close()
            raise

    def _listen(self) -> None:
        while not self.stopping.is_set():
            if select.select([self.sock], [], [], 0.05)[0]:
                try:
                    raw = self.sock.recv(64)
                except ConnectionResetError:  # Windows: the wire's port is not open (yet, or any more)
                    continue
                self.received(Packet(self.clock(), SDK, "crtp", data=bytes([raw[0] | RESERVED]) + raw[1:]))

    def send(self, p: Packet) -> None:
        self.sock.send(p.data)

    def close(self) -> None:
        self.stopping.set()
        self.thread.join(timeout=5)
        self.sock.close()
