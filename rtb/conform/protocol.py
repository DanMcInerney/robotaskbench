"""What each packet of a robot's link is, to `rtb dev record` and `rtb dev conform`, and which reply answers which request.

Each robot has a module in rtb/conform (`rtb/robots/lekiwi/kit.py`, `rtb/robots/crazyflie/kit.py`) with:
- `role(packet)`: the packet's `Role`;
- `STEP_S`: how often RTB serves the robot's link, which what it sends waits for;
- `RECORDED_AT`, and `relay` or `run`: how it is recorded (rtb/conform/record.py); `Transport`: how it is replayed
  (rtb/conform/replay.py);
- optionally `effects(packets)`: what each command did to the robot's reported state, where the link answers commands
  with nothing else (LeKiwi).

A reply answers the oldest open request with its key, as cflib matches its expected replies, and the SDK sees it the
moment it comes (a reply wakes cflib's waiting thread at once).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class Role:
    """What a packet is to the replay and the comparison. `kind`:
    - "request": the SDK expects an answer; `key` matches it to its reply, `group` names its kind for the latency,
      and `awaited` says that the SDK waits for the answer before it sends more on its `thread`; `label` names it in
      the report;
    - "send": the SDK expects none (a setpoint, an action, a connection);
    - "reply": an answer, with the `key` of the request it answers and the `form` that must match;
    - "stream": a packet of the robot's own stream `key`, with the `form` that must match;
    - "ignore": a packet of the link itself, not the robot's (a radio's empty acknowledgement).
    `thread` names the SDK's timeline that sends a request or a send: what an SDK sends from a timer (cflib's pings,
    its setpoints) follows the timer, not the answers its other threads wait for; the rest is "main", whose packets
    a stream's start is timed from."""

    kind: str
    key: str = ""
    form: str = ""
    group: str = ""
    label: str = ""
    awaited: bool = False
    thread: str = "main"


def protocol(robot: str):
    """The robot's module in rtb/conform."""
    try:
        return import_module(f"rtb.conform.{robot}")
    except ModuleNotFoundError as e:
        if e.name != f"rtb.conform.{robot}":
            raise
        raise ValueError(f"no recorder for {robot!r}: rtb/conform has lekiwi and crazyflie") from None


class Pairer:
    """Matches replies to requests as packets arrive: `add` returns the request a reply answers (the oldest open one
    with its key), or None."""

    def __init__(self):
        self.open: dict[str, list[int]] = {}
        self.answers: dict[int, int] = {}  # request index: its reply's index

    def add(self, i: int, role: Role) -> int | None:
        if role.kind == "request":
            self.open.setdefault(role.key, []).append(i)
        elif role.kind == "reply" and self.open.get(role.key):
            request = self.open[role.key].pop(0)
            self.answers[request] = i
            return request
        return None


def pair(roles: list[Role]) -> dict[int, int]:
    """{request index: its reply's index} for packets of these roles, in order."""
    p = Pairer()
    for i, role in enumerate(roles):
        p.add(i, role)
    return p.answers
