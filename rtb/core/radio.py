"""The radio between the robots of a team: range, walls, latency and bandwidth. It loses nothing else."""

from __future__ import annotations

import heapq
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .requests import MAX_TEXT

LosCallback = Callable[[str, str, np.ndarray, np.ndarray], bool]  # (a, b, at a, at b): no wall is between them

BURST_BYTES = 4096  # a sender may always send this much at once, however slow the radio
COUNTED = ("sent", "delivered", "dropped_out_of_range", "dropped_wall_occluded", "dropped_bandwidth", "bytes_sent")


class RadioSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    range_m: float = Field(default=10.0, gt=0)
    through_walls: bool = False
    latency_ms: float = Field(default=10.0, ge=0.0)
    kbps: float = Field(default=250.0, gt=0)

    def datasheet(self) -> str:
        """What the robots' owner knows of the radio, for the solvers that share it."""
        walls = "it goes through walls" if self.through_walls else "walls stop it"
        return (f"The radio reaches {self.range_m:g} m and {walls}. A message is at most {MAX_TEXT} characters. `ok` "
                "means sent: nothing tells the sender whether anyone heard.")


class RadioMedium:
    """One episode's radio. `log` is `world/radio.jsonl`. With no `los_fn`, nothing stands between two robots."""

    def __init__(self, spec: RadioSpec, participants: Iterable[str], los_fn: LosCallback | None = None):
        self.spec = spec
        self.los_fn = los_fn or (lambda *_: True)
        self.bytes_per_s = spec.kbps * 1000.0 / 8.0
        self.burst = max(BURST_BYTES, self.bytes_per_s)
        self.budget = {p: (0.0, self.burst) for p in participants}  # each sender's bytes to spend, and as of when
        self.inbox: dict[str, list[dict]] = {p: [] for p in self.budget}
        self.in_flight: list[tuple[float, int, dict]] = []  # (due, seq, packet)
        self.seq = 0
        self.counts = Counter(dict.fromkeys(COUNTED, 0))
        self.log: list[dict] = []

    def send(self, sender: str, payload: Any, *, to: str | None = None, t: float,
             positions: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """Send to `to`, or to everyone with none or `*`. The result is for the record: a sender is told only `ok`."""
        if to not in (None, "*", *self.budget):
            return {"ok": False, "reason": f"radio: unknown recipient {to!r}"}
        size = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        since, left = self.budget[sender]
        left = min(self.burst, left + (t - since) * self.bytes_per_s)
        sent = {"t": round(t, 6), "from": sender, "bytes": size}
        if size > left:
            self.budget[sender] = (t, left)
            self._drop("bandwidth", {**sent, "to": to or "*"})
            return {"ok": False, "reason": "radio: bandwidth budget exceeded"}
        self.budget[sender] = (t, left - size)
        self.counts["sent"] += 1
        self.counts["bytes_sent"] += size

        due = round(t + self.spec.latency_ms / 1000.0 + size / self.bytes_per_s, 6)
        queued = dropped = 0
        for receiver in (self.budget if to in (None, "*") else [to]):
            if receiver == sender:
                continue
            self.seq += 1
            here, there = positions[sender], positions[receiver]
            distance = float(np.linalg.norm(np.subtract(there, here)))
            row = {**sent, "seq": self.seq, "to": receiver, "distance_m": round(distance, 4)}
            if distance > self.spec.range_m + 1e-9:
                self._drop("out_of_range", row)
                dropped += 1
            elif not self.spec.through_walls and not self.los_fn(sender, receiver, here, there):
                self._drop("wall_occluded", row)
                dropped += 1
            else:
                self.log.append({**row, "event": "queued", "deliver_t": due})
                heapq.heappush(self.in_flight, (due, self.seq, {**row, "payload": payload}))
                queued += 1
        return {"ok": True, "queued": queued, "dropped": dropped, "bytes": size}

    def _drop(self, reason: str, row: dict) -> None:
        self.counts[f"dropped_{reason}"] += 1
        self.log.append({**row, "event": "dropped", "reason": reason})

    def deliver(self, t: float) -> None:
        while self.in_flight and self.in_flight[0][0] <= t + 1e-9:
            _, _, packet = heapq.heappop(self.in_flight)
            self.inbox[packet["to"]].append(packet)
            self.counts["delivered"] += 1
            self.log.append({**{k: packet[k] for k in ("seq", "from", "to", "bytes")}, "t": round(t, 6),
                             "event": "delivered", "latency_ms": round((t - packet["t"]) * 1000.0, 3)})

    def recv(self, receiver: str) -> list[dict]:
        """What has come for a robot since it was last asked."""
        came, self.inbox[receiver] = self.inbox[receiver], []
        return came

    def summary(self) -> dict[str, Any]:
        return {**self.counts, "in_flight": len(self.in_flight), "spec": self.spec.model_dump(mode="json")}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in self.log), encoding="utf-8")
