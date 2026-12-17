"""World-shaped native radio medium for multi-robot communication (Phase 3.3).

Simulates realistic peer-to-peer / broadcast radio links shaped by world geometry and physics:
- Range cutoff (`range_m`)
- Wall occlusion (`through_walls=False` queries an engine-supplied LOS raycast callback `los_fn`)
- Optional partial wall attenuation (`wall_loss_prob` when `through_walls=True`)
- Propagation + serialization latency (`latency_ms` + packet transmission time at `kbps`)
- Per-sender bandwidth budget (`kbps` token bucket)
- Deterministic stochastic packet loss (`loss`, driven by isolated `rng_stream(seed, "radio")`)
- Full structured audit log (`world/radio.jsonl`)

This module stays strictly engine-free (zero MuJoCo or Blender imports).
"""

from __future__ import annotations

import heapq
import json
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .rng import rng_stream

LosCallback = Callable[[str, str, np.ndarray, np.ndarray], bool]


class RadioSpec(BaseModel):
    """Declarative radio channel parameters on a `Case`."""

    model_config = ConfigDict(extra="forbid")
    range_m: float = Field(default=10.0, gt=0)
    through_walls: bool = False
    wall_loss_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(default=10.0, ge=0.0)
    kbps: float = Field(default=250.0, gt=0)
    loss: float = Field(default=0.0, ge=0.0, le=1.0)
    anti_collusion: bool = False
    max_payload_bytes: int = Field(default=4096, gt=0)


@dataclass(order=True)
class _InFlight:
    deliver_t: float
    seq: int
    recipient: str
    packet: dict[str, Any]


class RadioMedium:
    """Stateful, deterministic world-shaped radio medium for one episode."""

    def __init__(
        self,
        spec: RadioSpec,
        seed: int,
        participants: Iterable[str],
        *,
        los_fn: LosCallback | None = None,
    ):
        self.spec = spec
        self.seed = int(seed)
        self.participants = tuple(participants)
        self._participant_set = set(self.participants)
        self._los_fn = los_fn
        self._rng = rng_stream(self.seed, "radio")
        self._seq = 0
        self._queue: list[_InFlight] = []
        self._inbox: dict[str, list[dict[str, Any]]] = {p: [] for p in self.participants}
        self.log: list[dict[str, Any]] = []

        # Per-sender token bucket in bytes
        self._bytes_per_s = float(spec.kbps) * 1000.0 / 8.0
        self._bucket_cap = max(float(spec.max_payload_bytes), self._bytes_per_s)
        self._tokens: dict[str, float] = {p: self._bucket_cap for p in self.participants}
        self._last_tx_t: dict[str, float] = {p: 0.0 for p in self.participants}

        self._counts = {
            "sent": 0,
            "delivered": 0,
            "dropped_out_of_range": 0,
            "dropped_wall_occluded": 0,
            "dropped_wall_attenuated": 0,
            "dropped_loss": 0,
            "dropped_bandwidth": 0,
            "bytes_sent": 0,
        }

    def _refill(self, sender: str, t: float) -> None:
        dt = max(0.0, float(t) - self._last_tx_t[sender])
        self._tokens[sender] = min(self._bucket_cap, self._tokens[sender] + dt * self._bytes_per_s)
        self._last_tx_t[sender] = float(t)

    def send(
        self,
        sender: str,
        payload: Any,
        *,
        to: str | None = None,
        channel: str = "default",
        t: float,
        positions: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Transmit `payload` from `sender` to `to` (or broadcast if `to` is None / `*`)."""
        if sender not in self._participant_set:
            return {"ok": False, "reason": f"radio: unknown sender {sender!r}"}
        if to is not None and to != "*" and to not in self._participant_set:
            return {"ok": False, "reason": f"radio: unknown recipient {to!r}"}
        if sender not in positions:
            return {"ok": False, "reason": f"radio: sender {sender!r} has no position"}

        try:
            encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        except (TypeError, ValueError) as e:
            return {"ok": False, "reason": f"radio: payload is not JSON-serializable: {e}"}
        size_bytes = len(encoded)
        if size_bytes > self.spec.max_payload_bytes:
            return {
                "ok": False,
                "reason": f"radio: payload {size_bytes} B exceeds limit {self.spec.max_payload_bytes} B",
            }

        self._refill(sender, t)
        if self._tokens[sender] < size_bytes:
            self._counts["dropped_bandwidth"] += 1
            self.log.append({
                "t": round(float(t), 6),
                "event": "dropped",
                "reason": "bandwidth",
                "from": sender,
                "to": to or "*",
                "channel": channel,
                "bytes": size_bytes,
            })
            return {"ok": False, "reason": "radio: bandwidth budget exceeded"}

        self._tokens[sender] -= size_bytes
        self._counts["sent"] += 1
        self._counts["bytes_sent"] += size_bytes

        recipients = (
            [p for p in self.participants if p != sender]
            if (to is None or to == "*")
            else [to]
        )
        p_from = np.asarray(positions[sender], dtype=float)
        queued = 0
        dropped = 0
        tx_s = (size_bytes * 8.0) / (float(self.spec.kbps) * 1000.0)

        for rcpt in recipients:
            if rcpt == sender or rcpt not in positions:
                continue
            self._seq += 1
            seq = self._seq
            p_to = np.asarray(positions[rcpt], dtype=float)
            dist = float(np.linalg.norm(p_to - p_from))

            if dist > self.spec.range_m + 1e-9:
                dropped += 1
                self._counts["dropped_out_of_range"] += 1
                self.log.append({
                    "t": round(float(t), 6),
                    "seq": seq,
                    "event": "dropped",
                    "reason": "out_of_range",
                    "from": sender,
                    "to": rcpt,
                    "channel": channel,
                    "distance_m": round(dist, 4),
                    "bytes": size_bytes,
                })
                continue

            los_clear = True if self._los_fn is None else bool(self._los_fn(sender, rcpt, p_from, p_to))
            if not los_clear and not self.spec.through_walls:
                dropped += 1
                self._counts["dropped_wall_occluded"] += 1
                self.log.append({
                    "t": round(float(t), 6),
                    "seq": seq,
                    "event": "dropped",
                    "reason": "wall_occluded",
                    "from": sender,
                    "to": rcpt,
                    "channel": channel,
                    "distance_m": round(dist, 4),
                    "los_clear": False,
                    "bytes": size_bytes,
                })
                continue

            if not los_clear and self.spec.wall_loss_prob > 0.0 and float(self._rng.random()) < self.spec.wall_loss_prob:
                dropped += 1
                self._counts["dropped_wall_attenuated"] += 1
                self.log.append({
                    "t": round(float(t), 6),
                    "seq": seq,
                    "event": "dropped",
                    "reason": "wall_attenuated",
                    "from": sender,
                    "to": rcpt,
                    "channel": channel,
                    "distance_m": round(dist, 4),
                    "los_clear": False,
                    "bytes": size_bytes,
                })
                continue

            if self.spec.loss > 0.0 and float(self._rng.random()) < self.spec.loss:
                dropped += 1
                self._counts["dropped_loss"] += 1
                self.log.append({
                    "t": round(float(t), 6),
                    "seq": seq,
                    "event": "dropped",
                    "reason": "packet_loss",
                    "from": sender,
                    "to": rcpt,
                    "channel": channel,
                    "distance_m": round(dist, 4),
                    "los_clear": los_clear,
                    "bytes": size_bytes,
                })
                continue

            deliver_t = round(float(t) + float(self.spec.latency_ms) / 1000.0 + tx_s, 6)
            packet = {
                "seq": seq,
                "from": sender,
                "to": rcpt,
                "channel": channel,
                "payload": json.loads(encoded.decode("utf-8")),
                "sent_t": round(float(t), 6),
                "deliver_t": deliver_t,
                "distance_m": round(dist, 4),
                "los_clear": los_clear,
                "bytes": size_bytes,
            }
            heapq.heappush(self._queue, _InFlight(deliver_t=deliver_t, seq=seq, recipient=rcpt, packet=packet))
            queued += 1
            self.log.append({
                "t": round(float(t), 6),
                "seq": seq,
                "event": "queued",
                "from": sender,
                "to": rcpt,
                "channel": channel,
                "deliver_t": deliver_t,
                "distance_m": round(dist, 4),
                "los_clear": los_clear,
                "bytes": size_bytes,
            })

        return {"ok": True, "queued": queued, "dropped": dropped, "bytes": size_bytes}

    def deliver(self, t: float) -> list[dict[str, Any]]:
        """Deliver every in-flight packet whose `deliver_t <= t` into its recipient's inbox."""
        delivered: list[dict[str, Any]] = []
        now = float(t)
        while self._queue and self._queue[0].deliver_t <= now + 1e-9:
            item = heapq.heappop(self._queue)
            self._inbox[item.recipient].append(item.packet)
            self._counts["delivered"] += 1
            delivered.append(item.packet)
            self.log.append({
                "t": round(now, 6),
                "seq": item.seq,
                "event": "delivered",
                "from": item.packet["from"],
                "to": item.recipient,
                "channel": item.packet["channel"],
                "latency_ms": round((now - item.packet["sent_t"]) * 1000.0, 3),
                "bytes": item.packet["bytes"],
            })
        return delivered

    def recv(self, entity: str, *, channel: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """Pop delivered messages waiting in `entity`'s inbox."""
        box = self._inbox.get(entity, [])
        if not box:
            return []
        if channel is None and limit is None:
            out = list(box)
            box.clear()
            return out
        taken: list[dict[str, Any]] = []
        kept: list[dict[str, Any]] = []
        for pkt in box:
            matches = channel is None or pkt["channel"] == channel
            if matches and (limit is None or len(taken) < limit):
                taken.append(pkt)
            else:
                kept.append(pkt)
        self._inbox[entity] = kept
        return taken

    def peek(self, entity: str) -> list[dict[str, Any]]:
        """Non-destructively inspect messages currently in `entity`'s inbox."""
        return list(self._inbox.get(entity, ()))

    def summary(self) -> dict[str, Any]:
        return {
            **self._counts,
            "in_flight": len(self._queue),
            "spec": self.spec.model_dump(mode="json"),
        }

    def save(self, path: Path) -> None:
        """Write every radio event as newline-delimited JSON (`world/radio.jsonl`)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in self.log)
        path.write_text(text, encoding="utf-8")
