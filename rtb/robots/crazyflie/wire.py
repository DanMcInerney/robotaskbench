"""The Crazyflie's CRTP on the wire, over UDP, so an unmodified cflib (`udp://HOST:19850`) flies it.

CRTP is Bitcraze's radio protocol (rtb/robots/crazyflie/crtp.py has its constants and encodings). cflib's UDP driver
(0.1.32 on; `cflib/crtp/udpdriver.py`) sends each packet as one datagram of the header and up to 30 bytes of data, with
no checksum and no handshake, to the drone's UDP 19850 (the first of the ten ports its scan tries), and takes each
datagram that comes back as one packet (an empty one it drops). It sends nothing of its own: no poll, no keepalive,
nothing when it connects or closes.

The wire is only the drone's port. What answers is the drone's own firmware, Bitcraze's 2026.08 in the loop
(rtb/robots/crazyflie/kit.py), behind its nRF51 (chips/nrf51.c): each datagram becomes a packet the world's Crazyradio
sends up in its next ESB transaction (one a 1 ms tick, rtb/robots/crazyflie/radio.py), and what comes down goes back to
the client: the STM32's packets, the nRF51's own replies, and, for each packet the client sent, its ACK's null when the
ACK carried nothing else (rtb/robots/crazyflie/radio.py's "Down"). So the tables of contents, parameters, log blocks,
the console, the commanders and the supervisor are the firmware's, with its timing, and so is the nRF51's bootloader
service: cflib's `PowerSwitch` over `udp://` sends `FF FE <command>` as a packet like any other, and each command's
answer is its ACK (RESET_INIT's reply, `FF FE FF` and the nRF51's device address, comes in a later one), as on the
radio.

**The scan.** cflib's scan sends the single byte `FF` and takes any answer as a drone: the wire answers it with `FF`
itself and makes no link of it, whatever the drone is doing (CrazySim's relay does the same).

**Links.** A cflib link is a socket: the wire knows its client by the address its datagrams come from. The drone's link
is closed until a client's first datagram; a datagram from another address opens a new link (`take` says so: the kit
makes it, a new safelink handshake, as cflib's radio driver makes one when its client connects), the old client's
packets not yet sent dropped with its link. The address it replaced is refused: its datagrams are dropped, so a link
left open (a closing setpoint from a superseded cflib) cannot take the drone from the newer one (two cflib links to one
drone over one Crazyradio would collide on the air). It is refused until QUIET_MS have passed in which it sent
nothing, each datagram dropped starting them again: UDP cannot tell a late packet on an old socket from a new socket
that was given the old one's port, and an old socket that has been quiet that long is taken for closed. (So one that
was not, and sends then, opens a link.) What the wire cannot see is a client closing: UDP's close sends nothing, so
the radio polls on for it until another client comes (or the drone has been silent for LOST_AFTER polls, as in a
reboot: rtb/robots/crazyflie/radio.py), where a real Crazyradio falls silent when cflib closes. While a client is on the wire, the world's own client sends nothing: a
Crazyradio serves one host.

**A client that sends faster than the radio.** The radio takes one packet a simulated ms (`out`, its queue). cflib's
radio driver holds one, and a sender that finds it there waits, up to 2 s, after which the driver drops the packet and
closes the link (`RadioDriver.send_packet`). UDP cannot make a sender wait, so, declared, the wire holds what comes
faster, up to QUEUE_MAX packets, and drops what comes while it is full: a burst of that many all goes up in its order,
and while the link is up a client that floods flies on commands no more than QUEUE_MAX ms old, with gaps, and is not
told (the run's result counts them: `plant.host.uplinks_dropped`). A link opened while the drone is silent (it boots)
keeps its first QUEUE_MAX packets, however long that takes, and sends them up once it is heard: a client that waits for
its first answer gets it. A link that has died (LOST_AFTER polls in a row with no ACK, as cflib's radio driver gives
one up) sends nothing more: what its client still sends fills the queue and is then dropped and counted too, and only a
datagram from another address opens a link. Each simulated ms reads at most READ_MAX datagrams, whoever sent them and
after the cut too, so no client sets how long the world's tick takes; the host's socket buffer holds the rest, and
drops what it has no room for.

`take`, `out` and `put` are the kit's (rtb/robots/crazyflie/kit.py reads the socket every simulated ms, paced to the
wall clock), so this wire's `receive` and `send`, which the serve loop calls between control ticks, carry nothing.

**Two drones** (a match's sides, `a` and `b`) each have a wire of their own, attached to their side (`attach`'s
`robot`). Sealed, each is at the world's own address on its side's network, on the usual 19850 (`wire.match_wires`);
unsealed, on one host, each takes a port of its own (`port_of`):
a lone drone's and side a's 19850, side b's 19851, the first two of the ten ports cflib's scan tries, and its camera
stream as far past 19860 (`stream_port`: b's 19861). Nothing but the port keeps one side's client off the other's
drone or pictures there: any process on the machine can reach either.

**The end.** Once the episode has ended (`cut`), what waits for the radio is dropped, every datagram is read and
dropped and nothing goes back, no ACK either, as for a drone out of the radio's range: the kit's radio polls on with
nothing to send, as it does for a client gone quiet, so the firmware's own watchdogs act on the silence. Only the
packet already in the air is sent until the drone has it, as the radio sends any.

**The camera stream** (`CAMERA_STREAM`, on unless a case's robot options turn it or the camera off): the WiFi camera
deck's pictures on RTB's own MJPEG stream at the drone's address (rtb/robots/crazyflie/stream.py says why it is RTB's,
and how it goes). The kit opens it at its start (`open_stream`), and the wire cuts and closes it with the radio. The
seal lays it a link of its own (`CAMERA_LINK`): the Crazyradio's 2 Mbit/s carries no picture stream.
"""

from __future__ import annotations

import select
import socket
from collections import deque

from rtb.core.case import SIDES
from rtb.kits.wire import WIFI, CameraStream, KitLink, Link, Tolerance
from rtb.kits.wire import Wire as _Wire

from .crtp import NULL
from .stream import PORT as CAMERA_PORT
from .stream import Stream

PORT = 19850
PACKET_MAX = 31  # a header and 30 bytes of data
SCAN = bytes([NULL])  # cflib's scan probe (udpdriver.py's scan_interface)
# "A client that sends faster than the radio" (the module's text). cflib never has a burst of its own in flight (each
# table item, parameter and memory chunk waits for its answer), so the queue is for a client's own, and for what came
# while the world was late: a tenth of a second of the radio's packets, RTB's choice, little enough that a flood's
# commands are still nearly fresh while the link is up.
QUEUE_MAX = 100
READ_MAX = 16  # datagrams a simulated ms, RTB's choice: the radio's one, and room for scans and a refused client's
# How long a replaced address must send nothing to be taken for closed (in simulated ms, "Links"), RTB's choice: a
# connected cflib pings the drone every 0.1 s (0.1.34's link_statistics.py), so a hundred pings have not come.
QUIET_MS = 10_000


def port_of(robot: str = "robot") -> int:
    """The drone's UDP port on a host it shares with no other (a lone solver's, `robot`), or, unsealed on one host, a
    match's side's (the module's text)."""
    return PORT + (SIDES.index(robot) if robot in SIDES else 0)

ABOUT = ("The drone is on your network at the address in the environment variable ROBOT_HOST, speaking Bitcraze's "
         "CRTP over UDP on port 19850, one packet to a datagram. cflib is installed: `cflib.crtp.init_drivers()`, "
         "then `SyncCrazyflie(f\"udp://{os.environ['ROBOT_HOST']}:19850\")`. It is a Crazyflie 2.1+ with a Flow deck "
         "v2 and a Multi-ranger deck, running Bitcraze's firmware release 2026.08, booted and ready to fly when the "
         "episode starts.")


# The Crazyradio's link, RTB's assumption: about a millisecond each way, and no loss the client sees, since the radio
# resends a packet until the Crazyflie acknowledges it (its losses arrive as delay), at the radio's 2 Mbit/s. What is
# measured (read, 3 November): the radio's own hop takes about 1 ms at 2 Mbit/s without resends (Bitcraze, 2015,
# forum.bitcraze.io/viewtopic.php?t=1708), and cflib's echo round trip natively 3.0 ms for 4 bytes and 4.8 for 28,
# 15 to 40 in a virtual machine (t=4691; 3 ms in Crazyswarm2's comCheck, IMRCLab/crazyswarm2 issue 392). RTB's
# firmware answers a ping in about 3 ms at the median before this link is laid, so a sealed run's
# round trip is about 5 ms, at the native range's slow end (inferred, not measured).
RADIO = Link(delay_ms=1.0, jitter_ms=0.5, loss_pct=0.0, rate_mbit=2.0)
# How near the wire must come to a recording of the real drone (`rtb dev conform`), RTB's assumption: the radio is quicker
# and steadier than Wi-Fi, so its replies' latency is held closer than a Wi-Fi robot's (`wire.WIFI_TOLERANCE`): 10 ms
# on the median and 20 ms on the 95th percentile, ten and twenty of the radio's delays each way.
TOLERANCE = Tolerance(median_ms=10.0, p95_ms=20.0, rate_pct=10.0)
# The camera stream's link, the deck's WiFi: a Qualcomm QCC748M, "1x1 2.4 GHz 802.11b/g/n/ax (Wi-Fi 6), HT20/HT40,
# MCS9" (Qualcomm's key features, docs.qualcomm.com 80-WL748-1, read 21 November 2026; Bitcraze's announcement says
# 2.4 GHz Wi-Fi 6). One stream at HE-MCS 9 in 20 MHz carries 114.7 Mbit/s on the air with the 0.8 us guard interval
# (IEEE 802.11ax's rate table). What a 1x1 IoT module delivers to an application is a fraction of that, and Qualcomm
# publishes no throughput: RTB takes 20 Mbit/s (est.), which carries the deck's 640 x 360 at 60 pictures a second while
# each is under about 40 kB. Its delay, jitter and loss are a good indoor Wi-Fi link's (`WIFI`, RTB's assumption).
CAMERA_LINK = Link(delay_ms=WIFI.delay_ms, jitter_ms=WIFI.jitter_ms, loss_pct=WIFI.loss_pct, rate_mbit=20.0)
CAMERA_STREAM = CameraStream(
    option="camera_stream", port=CAMERA_PORT, link=CAMERA_LINK,
    about=f"The WiFi camera deck's pictures come over HTTP from the drone's address, port {CAMERA_PORT}: `GET /stream` "
          "answers an MJPEG stream (multipart/x-mixed-replace, one JPEG a part, 640 x 360, the newest picture each "
          "time, with no time on it), which OpenCV reads: "
          f"`cv2.VideoCapture(f\"http://{{os.environ['ROBOT_HOST']}}:{CAMERA_PORT}/stream\")`. The stream is RTB's "
          "own: Bitcraze has not published the deck's.")


class Wire(_Wire):
    """The drone's UDP port at `host`, `port` (see the module's text)."""

    logs_commands = False  # cflib's packets reach the firmware itself (its uplink is in fw.log)

    def __init__(self, host: str = "127.0.0.1", port: int = PORT):
        super().__init__(host)
        self.port = port
        self.client: tuple[str, int] | None = None  # the link's client: the drone's packets go back there
        # the addresses a newer client replaced, each with the ms it was replaced in, or last heard in since
        self.replaced: dict[tuple[str, int], int] = {}
        self.out: deque[bytes] = deque()  # the client's packets for the radio, oldest first (`take`)
        self.dropped = 0  # the client's packets that came while `out` was full
        self.stream: Stream | None = None  # the camera stream, once the kit opens it (`open_stream`)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:  # `close` closes it, with all it reads already there
            self.sock.bind((host, port))
            self.sock.setblocking(False)
        except BaseException:
            self.close()
            raise

    def attach(self, plant, robot: str = "robot") -> None:
        """The kit of the drone `robot` takes the wire's packets and gives it the drone's (`take`, `out`, `put`)."""
        plant.add_link(robot, self)

    def waiting(self) -> bool:
        return bool(select.select([self.sock], [], [], 0)[0])

    def cut(self) -> None:
        """The client's packets still waiting for the radio are dropped, and from now on `take` drops every datagram, a
        scan's too, so `out` stays empty, and `put` sends nothing back, no ACK either. The camera stream goes quiet
        too."""
        super().cut()
        self.out.clear()
        if self.stream is not None:
            self.stream.cut()

    @property
    def stream_port(self) -> int:
        """The camera stream's port: `CAMERA_PORT`, or, for a side's drone that took a port of its own on a shared host
        (`port_of`), as far past it as the radio's is past `PORT` (side b's 19861)."""
        return CAMERA_PORT + self.port - PORT

    def open_stream(self) -> Stream:
        """The camera stream at the drone's address (`CAMERA_STREAM`), in a run that draws the camera: the kit's to feed."""
        self.stream = Stream(self.host, self.stream_port)
        return self.stream

    def take(self, ms: int) -> bool:
        """In simulated ms `ms`: up to READ_MAX of the datagrams waiting, oldest first, the client's CRTP packets to
        `out` while it has room, a scan answered. True if a new client's opened its link, `out` then its own alone (the
        kit opens the radio's link anew). Once cut, every datagram is dropped, a scan too."""
        opened = False
        for _ in range(READ_MAX):
            try:
                data, addr = self.sock.recvfrom(2048)
            except BlockingIOError:
                break
            except ConnectionResetError:  # Windows: an earlier reply's port was closed
                continue
            if not data or self.is_cut:
                continue
            if data == SCAN:
                self._send(SCAN, addr)
                continue
            if addr != self.client:
                if self._refused(addr, ms):
                    continue
                if self.client is not None:
                    self.replaced[self.client] = ms
                self.client, opened = addr, True
                self.out.clear()
            if len(self.out) < QUEUE_MAX:
                self.out.append(data[:PACKET_MAX])
            else:
                self.dropped += 1
        return opened

    def _refused(self, addr: tuple[str, int], ms: int) -> bool:
        """Whether `addr` was replaced, with no quiet QUIET_MS since: its datagram now starts them again."""
        heard = self.replaced.pop(addr, None)
        if heard is None or ms - heard >= QUIET_MS:
            return False
        self.replaced[addr] = ms
        return True

    def _send(self, raw: bytes, addr: tuple[str, int]) -> None:
        try:
            self.sock.sendto(raw, addr)
        except OSError:  # the address is gone, or the host has no room for it: lost, as any datagram may be
            pass

    def put(self, raw: bytes) -> None:
        """A packet the drone sent down, to the client; none once cut (no ACK either)."""
        if self.client is not None and not self.is_cut:
            self._send(raw, self.client)

    def receive(self, ep, plant) -> None:
        """Nothing: the kit reads the socket every simulated ms."""

    def send(self, ep, plant) -> None:
        """Nothing: the drone's packets go out as they come down."""

    def address(self) -> dict:
        stream = {} if self.stream is None else {"camera stream": f"http://{self.host}:{self.stream_port}/stream"}
        return {"cflib uri": f"udp://{self.host}:{self.port}", **stream}

    def close(self) -> None:
        self.sock.close()
        if self.stream is not None:
            self.stream.close()


KIT_LINK = KitLink(wire=Wire, about=lambda options, look: ABOUT, realtime=None, radio=RADIO, camera_on_link=False,
                   camera_stream=CAMERA_STREAM, tolerance=TOLERANCE, task_bands_s={}, port_of=port_of)
