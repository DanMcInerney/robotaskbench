"""The world's end of RTB's relay on a real-time robot's computer (`Relay`), which a real-time kit sends its reference's
lines through on an unsealed run (kit.py's `RealtimeKit` makes, flushes, reports and closes it); and `JsonLines`, the
kits whose lines are `send_action`'s arguments and the state, as JSON."""

from __future__ import annotations

import json
import socket
from dataclasses import dataclass

from ...kits.base import refuse


@dataclass(frozen=True)
class Unlinked:
    """No link to the relay: none made yet, or the last one went."""


@dataclass(frozen=True)
class Linked:
    """A link to the relay, on its socket."""

    sock: socket.socket


UNLINKED = Unlinked()


class Relay:
    """The world's end of RTB's relay on the robot's computer, on an unsealed run (`relay`): the kit's lines to its socket in
    the robot's volume, never blocking the step, and on a relay that answers, what it sends back. Its `link` is unlinked
    until a send or a take reaches the relay (`_link_up`), then linked on its socket until the link goes or the kit closes
    it (`_unlink`): those two are its moves. A line the socket hasn't taken yet goes at the next `send` or `flush` (the kit
    flushes each step); a link that goes loses what it held, counted in `lost`, and that send's answer says so; a send
    the relay can't take is counted there too, and the next send links again. `sent` counts the lines given to a link."""

    def __init__(self, path: str):
        self.path = path
        self.link: Unlinked | Linked = UNLINKED
        self.out = bytearray()
        self.sent = self.lost = 0

    def reach(self) -> str | None:
        """Why a line can't reach the relay (that line counted lost), or None with the link made: a sender that numbers
        its lines asks before it draws the next number."""
        if why := self._link_up():
            self.lost += 1
        return why

    def _link_up(self) -> str | None:
        if isinstance(self.link, Linked):
            return None
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(self.path)
        except OSError as e:
            sock.close()
            return f"RTB's relay on the robot isn't listening ({e})"
        sock.setblocking(False)
        self.link = Linked(sock)
        return None

    def send(self, line: bytes) -> str | None:
        """Why the line can't go or went nowhere, or None once it's on its way."""
        if why := self.reach():
            return why
        self.out += line
        self.sent += 1
        return self.flush()

    def flush(self) -> str | None:
        """What the socket will take of the held lines now; why they were lost, if the link went."""
        link = self.link
        if not self.out or isinstance(link, Unlinked):
            return None
        try:
            del self.out[:link.sock.send(self.out)]
        except BlockingIOError:
            return None
        except OSError as e:
            self.lost += 1
            self.out.clear()
            self._unlink()
            return f"RTB's relay on the robot dropped its link ({e}): the line was lost"
        return None

    def take(self) -> bytes:
        """What the relay has sent since the last take: nothing while it can't be reached."""
        if self._link_up():
            return b""
        sock = self.link.sock
        got = bytearray()
        while True:
            try:
                chunk = sock.recv(65536)
            except BlockingIOError:
                return bytes(got)
            if not chunk:  # the relay has closed its end
                return bytes(got)
            got += chunk

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}

    def close(self) -> None:
        self._unlink()

    def _unlink(self) -> None:
        if isinstance(self.link, Linked):
            self.link.sock.close()
            self.link = UNLINKED


class JsonLines:
    """A real-time kit whose relay takes `send_action`'s arguments as one JSON line and gives back each of the robot's
    states as one (LeKiwi's, the B601's and the SO-101's): the arguments given, each a float, the others left out, as
    the robot's own client sends them; and the newest state line, as `observe_state`. A sealed run has no relay: there
    `send_action` is refused, `SEALED` saying what its solver does instead, and the state is nothing, since the solver's
    own program reads it. Before `RealtimeKit` in a kit's bases, so its `bind` starts each episode's lines afresh."""

    SEALED: str

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self._from_relay, self._state = b"", {}

    def on_send_action(self, args, t):
        if not self.options.get("relay"):
            return refuse(f"send_action goes through RTB's relay on an unsealed run only: {self.SEALED}")
        why = self.relay.send((json.dumps({k: float(v) for k, v in args.items() if v is not None}) + "\n").encode())
        return refuse(why) if why else None

    def observe_state(self):
        if self.options.get("relay"):
            self._from_relay += self.relay.take()  # nothing while the relay isn't listening yet
        if b"\n" in self._from_relay:
            *lines, self._from_relay = self._from_relay.split(b"\n")
            self._state = json.loads(lines[-1])
        return dict(self._state)
