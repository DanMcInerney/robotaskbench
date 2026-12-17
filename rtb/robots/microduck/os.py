"""The Microduck's operating system's stand-in: what systemd and the
board's kernel give the daemons on the robot, the world's, beside the kit. On the real-time host
(rtb/robots/microduck/kit.py) the units and the system bus are taken from here.

**The units**: each with its `ExecStart` argv and its `Environment`, and
whether RTB runs it. All start at the robot's power-on, in the units' order. systemd's sandboxing and its restarts are
not reproduced.
Until its PR lands a unit is listed and not run (`runs` False): the voice bank needs exec (D5a: `robotd` greets through
`aplay` once a bank exists). `mediad`'s argv has the one stated change, `--sim-camera` (§6.1;
rtb/robots/microduck/camera.py is what it reads).

**`mediad` starts last, with no delay of RTB's, and its producer had no name.** Its unit is `After=configd.service
updaterd.service`, `updaterd`'s is `After=network-online.target`, and with `Type=exec` a unit counts as started once its
exec is done. RTB's launcher starts the units one after another, each once the exec before it is done
(rtb/hosts/realtime/launcher.py's `start`), but has no network to wait for, which on a robot holds `updaterd`, and so
`mediad`, back. Nothing waits for `configd`'s socket. `mediad` asks `configd` for the robot's name once, at its start,
and a socket not there yet means a producer with no name until its next restart (read: `mediad/src/producer.rs`). In
h1-go's reference run of 30 November `mediad` asked 48 ms before `configd` had made its socket, and produced as
`unknown`: one run, and under another load the order may differ. A delay that never reached the launcher was said here
to keep the name. Nothing RTB's client does needs it: it takes the producer by its id. Whether to keep the name, and by
what rule, is open.

**The system bus** (`SystemBus`; §1.2, §8.4): what `configd` asks of systemd and logind (zbus, `Connection::system()`).
The class is the bus's peers and calls; the real-time host's `RealtimeBus` (rtb/robots/microduck/devices.py) gives it a
socket and accepts the connections. The wire is jeepney's. Of the bus's own calls it speaks `Hello`, the one a session
asks, and it owns two names: `org.freedesktop.systemd1`, whose `LoadUnit` and `Properties.Get` of `ActiveState` and
`SubState` answer for the nine units `configd` watches (`MANAGED`) with what runs here, and `org.freedesktop.login1`,
whose `Reboot` and `PowerOff` it refuses with `NotSupported` until D5a models them (`POWER`). NetworkManager and BlueZ
are absent, as on a board without them: a call to any other name gets the bus's `ServiceUnknown`, which `net.status`
answers with (measured). A call the stand-in does not model on a name it owns ends the run by name.

**The CPUs**: `CPUS` 4, the RK3566's four Cortex-A55 cores (the
maker's own fixture of a beta's `/proc/cpuinfo` ends at `processor : 3`, read: `robotd-params/src/serial.rs`'s tests).
On the real-time host the robot's container shows the host's CPUs.
"""

from __future__ import annotations

import socket
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

from .camera import PORT as CAMERA_PORT

BIN = Path("/opt/robot/daemon/current/bin")  # every unit's ExecStart directory
CPUS = 4  # the RK3566's cores (the module's text)
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
BUS_SOCKET = Path("/run/dbus/system_bus_socket")
MANAGED = ("updaterd", "robotd", "configd", "btd", "padd", "netpadd", "mediad", "tofd", "nfcd")  # configd/src/units.rs
UNIT_PATH = "/org/freedesktop/systemd1/unit/"
# the names the stand-in owns and the unique names their owners have on the bus, as a message's sender must be
OWNERS = {"org.freedesktop.systemd1": ":1.0", "org.freedesktop.login1": ":1.1"}
POWER = ("Reboot", "PowerOff", "RebootWithFlags", "PowerOffWithFlags")  # logind's, refused (`SystemBus._logind`)


@dataclass(frozen=True)
class UnitSpec:
    """One unit: its program, argv and environment as its unit file gives them, and whether RTB runs it yet (the
    module's text)."""

    name: str
    argv: tuple[str, ...]
    env: tuple[tuple[str, str], ...]
    runs: bool


UNITS = (  # In start order (the units' After= and Before=)
    UnitSpec("configd", (str(BIN / "configd"), "--allow-user", "btd,nfcd"), (("RUST_LOG", "info"),), True),
    UnitSpec("updaterd", (str(BIN / "updaterd"), "--config", "/etc/robot/updater.toml", "--socket",
                          "/run/updaterd.sock"), (("RUST_LOG", "info"),), True),
    UnitSpec("voice-bank", (str(BIN / "sounds"), "ensure-bank", "--dir", "/var/lib/robot/sounds"), (), False),
    UnitSpec("robotd", (str(BIN / "robotd"), "--socket", "/run/robotd.sock"), (("RUST_LOG", "info"),), True),
    UnitSpec("tofd", (str(BIN / "tofd"),), (("RUST_LOG", "info"),), True),
    UnitSpec("mediad", (str(BIN / "mediad"), "--sim-camera", f"127.0.0.1:{CAMERA_PORT}"),
             (("GST_PLUGIN_PATH", "/usr/local/lib/gstreamer-1.0"), ("RUST_LOG", "info"),
              ("LD_PRELOAD", "/opt/rtb/microduck/dtls_p256.so")), True),
)


# ---------------------------------------------------------------- the system bus
class _BusError(Exception):
    """A D-Bus error reply: its name and its message."""

    def __init__(self, name: str, text: str):
        super().__init__(text)
        self.name, self.text = name, text


class Sasl(Enum):
    """Where a peer's SASL exchange is: the D-Bus specification's server states, after the NUL byte it begins with."""

    WAITING_FOR_NUL = auto()
    WAITING_FOR_AUTH = auto()
    WAITING_FOR_DATA = auto()
    WAITING_FOR_BEGIN = auto()
    AUTHENTICATED = auto()  # BEGIN came: what follows is messages


GUID = "72746220737973746d20627573000000"  # the server's GUID in SASL's OK: any 32 hex digits, the same every run
_OK = f"OK {GUID}\r\n".encode()
# (state, the client's line) -> (the answer, the next state); any other pair ends the connection by name
_SASL: dict[tuple[Sasl, str | None], tuple[bytes, Sasl]] = {
    (Sasl.WAITING_FOR_AUTH, "AUTH EXTERNAL <identity>"): (_OK, Sasl.WAITING_FOR_BEGIN),
    (Sasl.WAITING_FOR_AUTH, "AUTH EXTERNAL"): (b"DATA\r\n", Sasl.WAITING_FOR_DATA),
    (Sasl.WAITING_FOR_DATA, "DATA"): (_OK, Sasl.WAITING_FOR_BEGIN),
    (Sasl.WAITING_FOR_BEGIN, "NEGOTIATE_UNIX_FD"): (b"AGREE_UNIX_FD\r\n", Sasl.WAITING_FOR_BEGIN),
    (Sasl.WAITING_FOR_BEGIN, "BEGIN"): (b"", Sasl.AUTHENTICATED),
}


def _sasl_line(words: list[bytes]) -> str | None:
    """A client's auth line as `_SASL` names it, or None for one the stand-in does not speak."""
    if words[:2] == [b"AUTH", b"EXTERNAL"]:
        return {2: "AUTH EXTERNAL", 3: "AUTH EXTERNAL <identity>"}.get(len(words))
    if words[:1] == [b"DATA"]:
        return "DATA"
    if words in ([b"NEGOTIATE_UNIX_FD"], [b"BEGIN"]):
        return words[0].decode()
    return None


class _BusPeer:
    """One connection to the bus: its SASL exchange (`sasl`, which `SystemBus._sasl` moves on), then its messages."""

    def __init__(self, sock: socket.socket, participant: int, unique: str):
        from jeepney.low_level import Parser

        self.sock, self.participant, self.unique = sock, participant, unique
        self.lines = b""  # the SASL exchange's bytes, until BEGIN
        self.sasl = Sasl.WAITING_FOR_NUL
        self.parser = Parser()
        self.out = b""


class SystemBus:
    """The system bus's stand-in (the module's text). `units`: the kit's, by which systemd's name answers; `group`, whose
    `participants` name the peers a call was asked by; `peers`, `listener`, `serial`, `asked`, `calls` and `connections`
    are the subclass's to make."""

    # ---------------------------------------------------------------- what the peers are sent
    def feed(self, tau: int) -> list[int]:
        named = []
        for peer in list(self.peers):
            if peer.out:
                try:
                    peer.out = peer.out[peer.sock.send(peer.out):]
                except BlockingIOError:
                    continue
                except OSError:
                    self._gone(peer)
                    continue
                named.append(peer.participant)
        return named

    # ---------------------------------------------------------------- the connections
    def _gone(self, peer: _BusPeer) -> None:
        peer.sock.close()
        self.peers.remove(peer)

    def _read(self, peer: _BusPeer) -> None:
        while True:
            try:
                data = peer.sock.recv(65536)
            except BlockingIOError:
                return
            except OSError:
                data = b""
            if not data:
                self._gone(peer)
                return
            if peer.sasl is not Sasl.AUTHENTICATED:
                data = self._sasl(peer, data)
            if peer.sasl is Sasl.AUTHENTICATED and data:
                for message in peer.parser.feed(data):
                    self._call(peer, message)

    def _sasl(self, peer: _BusPeer, data: bytes) -> bytes:
        """The client's auth lines (a NUL first, then CRLF lines; zbus may send them all at once), answered as
        dbus-daemon answers them, in the order the specification's server states take them (`_SASL`); what follows
        BEGIN is messages."""
        peer.lines += data
        if peer.sasl is Sasl.WAITING_FOR_NUL:
            if peer.lines[:1] != b"\0":
                raise RuntimeError(f"a system bus client began with {peer.lines[:16]!r}, not the NUL byte")
            peer.lines, peer.sasl = peer.lines[1:], Sasl.WAITING_FOR_AUTH
        while b"\r\n" in peer.lines:
            line, peer.lines = peer.lines.split(b"\r\n", 1)
            move = _SASL.get((peer.sasl, _sasl_line(line.split())))
            if move is None:
                raise RuntimeError(f"the system bus's stand-in does not speak this auth line in {peer.sasl.name}: "
                                   f"{line!r}")
            answer, peer.sasl = move
            peer.out += answer
            if peer.sasl is Sasl.AUTHENTICATED:
                rest, peer.lines = peer.lines, b""
                return rest
        return b""

    # ---------------------------------------------------------------- the calls
    def _call(self, peer: _BusPeer, message) -> None:
        from jeepney import HeaderFields, MessageFlag, MessageType, new_error, new_method_return

        if message.header.message_type != MessageType.method_call:
            return
        self.calls += 1
        fields = message.header.fields
        destination = fields.get(HeaderFields.destination)
        call = (fields.get(HeaderFields.path), fields.get(HeaderFields.interface), fields.get(HeaderFields.member),
                message.body)
        self.asked.append(f"{self.group.participants[peer.participant].name} {destination} {call}")
        owner = {"org.freedesktop.DBus": self._bus, "org.freedesktop.systemd1": self._systemd,
                 "org.freedesktop.login1": self._logind}.get(destination)
        try:
            if owner is None:
                raise _BusError("org.freedesktop.DBus.Error.ServiceUnknown",
                                f"The name {destination} was not provided by any .service files")
            reply = new_method_return(message, *owner(peer, *call))
        except _BusError as e:
            reply = new_error(message, e.name, "s", (e.text,))
        if MessageFlag.no_reply_expected & message.header.flags:
            return
        reply.header.fields[HeaderFields.sender] = OWNERS.get(destination, "org.freedesktop.DBus")
        reply.header.fields[HeaderFields.destination] = peer.unique
        peer.out += reply.serialise(serial=next(self.serial))

    def _bus(self, peer: _BusPeer, path: str, interface: str, member: str, body: tuple) -> tuple:
        if member == "Hello":
            return "s", (peer.unique,)
        raise RuntimeError(f"the system bus's stand-in does not model the bus's {interface}.{member} {list(body)}")

    def _systemd(self, peer: _BusPeer, path: str, interface: str, member: str, body: tuple) -> tuple:
        if member == "LoadUnit" and body[0].removesuffix(".service") in MANAGED:
            return "o", (f"{UNIT_PATH}{body[0].removesuffix('.service')}_2eservice",)
        if (interface == "org.freedesktop.DBus.Properties" and member == "Get"
                and body[1] in ("ActiveState", "SubState")):
            unit = self.units.get(path.removeprefix(UNIT_PATH).removesuffix("_2eservice"))
            state = unit.state() if unit is not None else ("inactive", "dead")
            return "v", (("s", state[body[1] == "SubState"]),)
        raise RuntimeError(f"the system bus's stand-in does not model systemd's {interface}.{member} {list(body)}")

    def _logind(self, peer: _BusPeer, path: str, interface: str, member: str, body: tuple) -> tuple:
        """A reboot or a power-off is refused with an error, as logind refuses what it can't do: no reboot is modelled
        (D5a's), and a call the stand-in can't answer drops its peer, `configd`'s connection, which a solver's
        `system.reboot` or `robot.shutdown` must not be able to do."""
        if member in POWER:
            raise _BusError("org.freedesktop.DBus.Error.NotSupported", f"{member} is not supported on this machine")
        raise RuntimeError(f"logind's {interface}.{member} {list(body)} was called: the stand-in models only {POWER}")
