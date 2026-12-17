"""A recording of a robot's link, as `rtb dev record` writes it and `rtb dev conform` reads it: a small JSON-lines text file.

The first line says what was recorded: the robot, its SDK and firmware as the person recording gave them, the link
(and a relay's addresses), the start state RTB serves to replay it (a case, a seed and robot options), the command
that ran, when, RTB's revision, and notes.
Every further line is one packet as it crossed between the SDK and the robot, in the order the recorder saw them:

    {"t": 0.0704, "to": "sdk", "ch": "crtp", "hex": "fd4269746372617a65"}

- `t`: seconds since the recording's first packet, to 0.1 ms, on the recorder's clock;
- `to`: "robot" for what the SDK sent, "sdk" for what came back;
- `ch`: the link's channel, as the robot's module in rtb/conform names it (LeKiwi's "connect", "actions" and
  "observations");
- the content: `text` (UTF-8), or `hex` (binary), and, for pictures, only their sizes (`pictures`, each [width,
  height, bytes]), so a recording stays a small text file.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROBOT, SDK = "robot", "sdk"  # a packet's direction: what the SDK sent, and what came back


@dataclass(frozen=True)
class Start:
    """Where RTB starts the robot to replay a recording: a case (a path, as `rtb dev play` takes it), a seed, and robot
    options on top of the case's."""

    case: str
    seed: int = 0
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Meta:
    robot: str
    link: str  # where the recorder sat (a relay on the robot's ports, cflib's link layer)
    start: Start
    sdk: str | None = None  # "cflib 0.1.34", as given
    firmware: str | None = None  # the robot's, as given (a self-recording names RTB's revision)
    command: list[str] | None = None  # the script that ran, if the recorder ran it
    recorded: str = ""  # when, ISO 8601 in UTC
    notes: str = ""
    relay: dict | None = None  # a relay's addresses: {"robot_host", "listen"}
    rtb: str = ""  # the revision of RTB that recorded it (`git describe`)


@dataclass(frozen=True)
class Packet:
    t: float
    to: str  # ROBOT or SDK
    ch: str
    text: str | None = None
    data: bytes | None = None
    pictures: tuple[tuple[int, int, int], ...] = ()  # pictures kept only as (width, height, bytes)

    def line(self) -> str:
        out: dict = {"t": round(self.t, 4), "to": self.to, "ch": self.ch}
        if self.text is not None:
            out["text"] = self.text
        if self.data is not None:
            out["hex"] = self.data.hex()
        if self.pictures:
            out["pictures"] = [list(p) for p in self.pictures]
        return json.dumps(out)

    @classmethod
    def parse(cls, row: dict) -> Packet:
        if row["to"] not in (ROBOT, SDK):
            raise ValueError(f"a packet goes to {ROBOT!r} or {SDK!r}, not {row['to']!r}")
        return cls(t=float(row["t"]), to=row["to"], ch=str(row["ch"]), text=row.get("text"),
                   data=bytes.fromhex(row["hex"]) if "hex" in row else None,
                   pictures=tuple(tuple(int(v) for v in p) for p in row.get("pictures", ())))


def payload(raw: bytes) -> dict:
    """A payload as a packet carries it: `text` when it is UTF-8 that survives a round trip, else `data`."""
    try:
        return {"text": raw.decode("utf-8")}
    except UnicodeDecodeError:
        return {"data": raw}


@dataclass(frozen=True)
class Recording:
    meta: Meta
    packets: tuple[Packet, ...]

    @property
    def duration(self) -> float:
        return self.packets[-1].t if self.packets else 0.0


def load(path: Path | str) -> Recording:
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        head = lines[0]
        meta = Meta(**{**head, "start": Start(**head["start"])})
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(f"{path} has an invalid RTB recording header") from exc
    return Recording(meta, tuple(Packet.parse(row) for row in lines[1:]))


class Writer:
    """Writes a recording as packets arrive, from any thread: the first packet is time zero, and each line is flushed
    so a recorder stopped hard keeps what it saw."""

    def __init__(self, path: Path | str, meta: Meta):
        self.file = open(path, "w", encoding="utf-8", newline="\n")
        self.file.write(json.dumps(asdict(meta)) + "\n")
        self.lock = threading.Lock()
        self.t0: float | None = None
        self.count = 0

    def add(self, to: str, ch: str, at: float | None = None, **content) -> None:
        """One packet, stamped now (or at `at`, a `time.perf_counter()` taken when it arrived)."""
        now = time.perf_counter() if at is None else at
        with self.lock:
            if self.t0 is None:
                self.t0 = now
            self.file.write(Packet(now - self.t0, to, ch, **content).line() + "\n")
            self.file.flush()
            self.count += 1

    def add_packet(self, p: Packet) -> None:
        """A packet already stamped relative to the recording's start (a log the SDK's own process wrote)."""
        with self.lock:
            self.file.write(p.line() + "\n")
            self.count += 1

    def close(self) -> None:
        self.file.close()
