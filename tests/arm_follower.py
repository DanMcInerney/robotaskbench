"""RTB's relay on an arm's PC (rtb/kits/lerobot_relay.py) and its robot's boot, played in this process: what
b601_follower.py and so101_follower.py share. Each has a `Follower`, LeRobot's own in little, over these."""

import json
import math

from rtb.hosts.realtime.tables import DEVICES, Tables
from rtb.kits.lerobot_relay import PERIOD_S


class Relayed:
    """The kit's `relay`: `send` takes its action lines and `take` gives back the state lines, as on a run. A subclass
    has LeRobot's `connect`, `send_action` and `get_observation`."""

    def __init__(self, kit):
        self.tables = Tables(kit.tables.layout, kit.tables._buffer, DEVICES)  # the devices process's side of the same memory
        self.t_ns = 0
        self.pending: dict = {}  # the actions since the last pass, folded in order
        self.out = b""  # the state lines the kit hasn't taken
        self.due_s = 0.0
        self.sent = self.lost = 0
        self.connected = False

    def boot(self) -> None:
        self.connect()
        self.connected = True
        self.send_action(self.get_observation())  # the relay's first hold

    def tick(self, t: float) -> None:
        """Once a period, the actions since the last pass as one, then a state line."""
        self.t_ns = max(self.t_ns, round(t * 1e9))
        if not self.connected or t < self.due_s - 1e-9:
            return
        self.due_s += PERIOD_S * max(1, math.floor((t - self.due_s) / PERIOD_S) + 1)
        if self.pending:
            self.send_action(self.pending)
            self.pending = {}
        self.out += (json.dumps({k: float(v) for k, v in self.get_observation().items()}) + "\n").encode()

    def send(self, line: bytes) -> None:
        self.pending.update(json.loads(line))
        self.sent += 1

    def take(self) -> bytes:
        out, self.out = self.out, b""
        return out

    def flush(self) -> None:
        pass

    close = flush

    def report(self) -> dict:
        return {"sent": self.sent, "lost": self.lost}


class Held:
    """An arm's kit with its `follower` in place of a robot's boot, and no host."""

    follower: Relayed | None = None

    def __init__(self, options: dict | None = None):
        super().__init__({**(options or {}), "relay": True})

    def ring_pictures(self, crossing):
        return None  # no PC here: the plant's frames are the camera's

    def control(self, t: float) -> None:
        self.sense_body()
        if self.follower is not None:
            self.follower.tick(t)
        self.step_body(None)
