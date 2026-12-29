"""The Microduck's operating system's stand-in: the units its daemons run as, and the system bus that `configd` asks.

The bus owns two names: org.freedesktop.systemd1, which answers for `MANAGED`, and org.freedesktop.login1, which refuses
a reboot or power-off (`POWER`). NetworkManager and BlueZ are absent, as on a board without them."""

from __future__ import annotations

import itertools
import socket
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .feed import PORT as CAMERA_PORT

BIN = Path("/opt/robot/daemon/current/bin")  # every unit's ExecStart directory
CPUS = 4  # the RK3566's Cortex-A55 cores
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
BUS_SOCKET = Path("/run/dbus/system_bus_socket")
MANAGED = ("updaterd", "robotd", "configd", "btd", "padd", "netpadd", "mediad", "tofd", "nfcd")  # configd/src/units.rs
UNIT_PATH = "/org/freedesktop/systemd1/unit/"
# the names the stand-in owns, and their owners' unique names, which a message's sender must be
OWNERS = {"org.freedesktop.systemd1": ":1.0", "org.freedesktop.login1": ":1.1"}
POWER = ("Reboot", "PowerOff", "RebootWithFlags", "PowerOffWithFlags")  # logind's, refused


@dataclass(frozen=True)
class UnitSpec:
    """As its unit file gives it, and whether RTB runs it."""

    name: str
    argv: tuple[str, ...]
    env: tuple[tuple[str, str], ...]
    runs: bool


# From the tag's `*/systemd/*.service` and the image's `microduck-voice-bank.service`, in start order. RTB's one change
# is mediad's `--sim-camera`. The voice bank isn't built, so the robot has no voice
UNITS = (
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


class _BusError(Exception):
    """A D-Bus error reply: its name and its message."""

    def __init__(self, name: str, text: str):
        super().__init__(text)
        self.name, self.text = name, text


GUID = "72746220737973746d20627573000000"  # the server's GUID in SASL's OK: any 32 hex digits, the same every run
_OK = f"OK {GUID}\r\n".encode()


class _BusPeer:
    def __init__(self, sock: socket.socket, unique: str):
        from jeepney.low_level import Parser

        self.sock, self.unique = sock, unique
        self.lines = b""  # the SASL exchange's bytes, until BEGIN
        self.known = self.begun = False  # its identity taken; BEGIN come, so what follows is messages
        self.parser = Parser()
        self.out = b""


class SystemBus:
    """The bus on a socket in the volume. The robot's container is hostile input: a call the stand-in can't parse or
    answer closes that peer, and the process goes on. `exits` gives each ended unit's exit code, by name."""

    def __init__(self, path: Path, units: Iterable[str], exits: dict[str, int]):
        self.units, self.exits = frozenset(units), exits
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(str(path))
        path.chmod(0o666)
        self.listener.listen(64)
        self.listener.setblocking(False)
        self.path = path
        self.peers: list[_BusPeer] = []
        self.connections = self.dropped = self.logind = 0
        self.serial = itertools.count(1)

    def turn(self) -> None:
        for peer in list(self.peers):
            try:
                self._read(peer)
                if peer.out:
                    peer.out = peer.out[peer.sock.send(peer.out):]
            except BlockingIOError:
                pass
            except OSError:
                self._gone(peer)
            except Exception:
                self.dropped += 1
                self._gone(peer)
        while True:
            try:
                sock, _ = self.listener.accept()
            except OSError:  # none is waiting, or it left as it was taken
                return
            sock.setblocking(False)
            self.connections += 1
            self.peers.append(_BusPeer(sock, f":1.{self.connections + len(OWNERS) - 1}"))

    def close(self) -> None:
        for peer in self.peers:
            peer.sock.close()
        self.listener.close()
        self.path.unlink(missing_ok=True)

    def _gone(self, peer: _BusPeer) -> None:
        peer.sock.close()
        self.peers.remove(peer)

    def _read(self, peer: _BusPeer) -> None:
        while True:
            try:
                data = peer.sock.recv(65536)
            except BlockingIOError:
                return
            if not data:
                raise ConnectionResetError
            if not peer.begun:
                data = self._sasl(peer, data)
            if data:
                for message in peer.parser.feed(data):
                    self._call(peer, message)

    def _sasl(self, peer: _BusPeer, data: bytes) -> bytes:
        """Answers the auth lines (a NUL byte before the first), which zbus may send all at once. Returns what follows
        BEGIN: messages."""
        peer.lines += data
        while b"\r\n" in peer.lines:
            line, peer.lines = peer.lines.split(b"\r\n", 1)
            match line.lstrip(b"\0").split():
                case [b"AUTH", b"EXTERNAL"]:
                    peer.out += b"DATA\r\n"
                case [b"AUTH", b"EXTERNAL", _] | [b"DATA", *_]:
                    peer.known, peer.out = True, peer.out + _OK
                case [b"NEGOTIATE_UNIX_FD"] if peer.known:
                    peer.out += b"AGREE_UNIX_FD\r\n"
                case [b"BEGIN"] if peer.known:
                    peer.begun = True
                    return peer.lines
                case _:
                    raise RuntimeError(f"the system bus's stand-in does not speak this auth line: {line!r}")
        return b""

    def _call(self, peer: _BusPeer, message) -> None:
        from jeepney import HeaderFields, MessageFlag, MessageType, new_error, new_method_return

        if message.header.message_type != MessageType.method_call:
            return
        fields = message.header.fields
        destination = fields.get(HeaderFields.destination)
        call = (fields.get(HeaderFields.path), fields.get(HeaderFields.interface), fields.get(HeaderFields.member),
                message.body)
        self.logind += destination == "org.freedesktop.login1"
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
            unit = path.removeprefix(UNIT_PATH).removesuffix("_2eservice")
            code = self.exits.get(unit, "running") if unit in self.units else 0
            state = {"running": ("active", "running"), 0: ("inactive", "dead")}.get(code, ("failed", "failed"))
            return "v", (("s", state[body[1] == "SubState"]),)
        raise RuntimeError(f"the system bus's stand-in does not model systemd's {interface}.{member} {list(body)}")

    def _logind(self, peer: _BusPeer, path: str, interface: str, member: str, body: tuple) -> tuple:
        """Refuses with an error, as logind does. Without an answer `configd` would lose its connection, which a
        solver's `system.reboot` must not be able to cause."""
        if member in POWER:
            raise _BusError("org.freedesktop.DBus.Error.NotSupported", f"{member} is not supported on this machine")
        raise RuntimeError(f"logind's {interface}.{member} {list(body)} was called: the stand-in models only {POWER}")
