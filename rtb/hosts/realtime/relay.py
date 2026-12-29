"""The world's end of RTB's relay on a real-time robot's computer, through which an unsealed run's reference sends its
lines (`Relay`), and `JsonLines`, for the kits whose lines are JSON."""

from __future__ import annotations

import json
import socket


class Relay:
    """The kit's lines to the relay's socket in the robot's volume, never blocking the step, and what it sends back. A
    line the socket hasn't taken goes at the next `send` or `flush`. A link that goes loses what it held."""

    def __init__(self, path: str):
        self.path = path
        self.sock: socket.socket | None = None  # the link: None until it is made, and again once it went
        self.out = bytearray()
        self.sent = self.lost = 0

    def reach(self) -> str | None:
        """Why a line can't reach the relay, and it is counted lost; None with the link made."""
        if why := self._link_up():
            self.lost += 1
        return why

    def _link_up(self) -> str | None:
        if self.sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(self.path)
            except OSError as e:
                sock.close()
                return f"RTB's relay on the robot isn't listening ({e})"
            sock.setblocking(False)
            self.sock = sock
        return None

    def send(self, line: bytes) -> str | None:
        """Why the line can't go or went nowhere, or None once it's on its way."""
        if why := self.reach():
            return why
        self.out += line
        self.sent += 1
        return self.flush()

    def flush(self) -> str | None:
        if not self.out:
            return None
        try:
            del self.out[:self.sock.send(self.out)]
        except BlockingIOError:
            return None
        except OSError as e:
            self.lost += 1
            self.out.clear()
            self.close()
            return f"RTB's relay on the robot dropped its link ({e}): the line was lost"
        return None

    def take(self) -> bytes:
        """What the relay has sent since the last take: nothing while it can't be reached."""
        if self._link_up():
            return b""
        got = bytearray()
        while True:
            try:
                chunk = self.sock.recv(65536)
            except BlockingIOError:
                return bytes(got)
            if not chunk:  # the relay has closed its end
                return bytes(got)
            got += chunk

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class JsonLines:
    """A real-time kit whose relay takes `send_action`'s arguments as a JSON line and gives back each of the robot's
    states as one. It comes before `RealtimeKit` in a kit's bases, so that `bind` starts each episode's lines afresh."""

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self._from_relay, self._state = b"", {}

    def on_send_action(self, args, t):
        return self.relayed(json.dumps({k: float(v) for k, v in args.items() if v is not None}).encode() + b"\n")

    def observe_state(self):
        if self.options.get("relay"):
            self._from_relay += self.relay.take()  # nothing while the relay isn't listening yet
        if b"\n" in self._from_relay:
            *lines, self._from_relay = self._from_relay.split(b"\n")
            self._state = json.loads(lines[-1])
        return dict(self._state)
