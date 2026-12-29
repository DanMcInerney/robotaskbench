"""What an episode keeps of itself: the position trace, the command log and the refusals, and its files.

The log has all that a replay sends again (`requests.Item`), each with its simulated time, its robot and whether it was
taken, so any run can be replayed without its solver. A match's two solvers share it. In `commands.jsonl` a row's `kind`
says what its `cmd` is: the command, {"report": the answer} or {"close": the task, counted from 0}.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..record import RESULT, world
from .checks import State
from .requests import Close, Command, Item, Report

TRACE_HZ = 10.0
MAX_REFUSALS_KEPT = 20
REPLACE_TRIES, REPLACE_WAIT_S = 10, 0.05  # half a second for a Windows reader that holds result.json


def write_result(result: dict, out_dir: Path) -> None:
    """Write the world's `result.json` whole. On Windows a reader that has it open makes the replace fail for a moment,
    so it is tried again."""
    folder = world(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    written = folder / f"{RESULT}.tmp"
    written.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(written, folder / RESULT)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(REPLACE_WAIT_S)


@dataclass(frozen=True)
class Logged:
    """An entry of the command log. `ok`: it was taken."""

    t: float
    robot: str
    item: Item
    ok: bool

    def row(self) -> dict:
        return {"t": self.t, "robot": self.robot, "kind": _KINDS[type(self.item)], "cmd": as_cmd(self.item),
                "ok": self.ok}


_KINDS = {Command: "command", Report: "report", Close: "close"}


def as_cmd(item: Item) -> dict:
    match item:
        case Report(answer):
            return {"report": answer}
        case Close(task):
            return {"close": task - 1}
    return item.cmd


def logged(row: dict) -> Logged:
    cmd, kind = row["cmd"], row["kind"]
    item = Close(cmd["close"] + 1) if kind == "close" else Report(cmd["report"]) if kind == "report" else Command(cmd)
    return Logged(row["t"], row["robot"], item, bool(row["ok"]))


def read_commands(path: str | Path) -> list[Logged]:
    with open(path, encoding="utf-8") as f:
        return [logged(json.loads(line)) for line in f if line.strip()]


class Recorder:
    def __init__(self, solvers: list[str]):
        self.trace: list[dict] = []
        self.refused: dict[str, list[dict]] = {e: [] for e in solvers}
        self.refusals = dict.fromkeys(solvers, 0)
        self.log: list[Logged] = []
        self.path_m = dict.fromkeys(solvers, 0.0)  # how far each robot went, by the trace
        self._next_trace = 0.0

    def keep(self, t: float, robot: str, item: Item, ack: dict) -> None:
        """Log what a solver sent at simulated time `t`, and whether the reply took it."""
        ok = bool(ack.get("ok", False))
        self.log.append(Logged(round(t, 9), robot, item, ok))
        if not ok:
            self.refusals[robot] += 1
            if len(self.refused[robot]) < MAX_REFUSALS_KEPT:
                self.refused[robot].append({"t": round(t, 3), "cmd": as_cmd(item), "reason": ack.get("reason")})

    def sample(self, t: float, state: State) -> None:
        if t >= self._next_trace - 1e-9:
            row = {"t": round(t, 3), "pos": {k: [round(float(x), 3) for x in v] for k, v in state.pos.items()}}
            if self.trace:  # between the rows kept, in their millimetres
                for e in self.path_m:
                    self.path_m[e] += float(np.linalg.norm(np.subtract(row["pos"][e], self.trace[-1]["pos"][e])))
            self.trace.append(row)
            self._next_trace += 1.0 / TRACE_HZ

    def summary(self, robot: str, logged: bool = True) -> dict:
        """What one solver sent, and how far its robot went. Without `logged` its commands went over the product's own
        wire, so what the log would say of them is null."""
        return {
            "refused_commands": self.refused[robot] if logged else None,
            "refusals": self.refusals[robot] if logged else None,
            "commands_sent": sum(e.robot == robot for e in self.log) if logged else None,
            "path_m": round(self.path_m[robot], 3),
        }

    def evidence(self, out_dir: Path) -> dict[str, Callable[[], None]]:
        """The files that this keeps, each with what writes it."""
        folder = world(out_dir)
        return {"trace.jsonl": lambda: _write_rows(folder / "trace.jsonl", self.trace),
                "commands.jsonl": lambda: _write_rows(folder / "commands.jsonl", (e.row() for e in self.log))}


def _write_rows(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
