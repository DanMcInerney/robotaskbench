"""What an episode keeps of itself: the 10 Hz position trace, the command log and the refusals, and the files.

Whatever the solver sent that a replay sends again (`requests.Item`) is logged with the simulated time it arrived, the
robot it was for and whether it was taken (`Logged`): a command, an answer to the case's question, and the close of a
task that is not the last. So any run, including a paid live one, can be replayed for free with `ReplayAgent`. A match's
two solvers share the one log, each entry naming its side's robot (`a` or `b`), and each side's command log is its own
(`summary`); a lone solver's name `robot`. `commands.jsonl` is the log, a row an entry: its `kind` says which of the
three it is, and its `cmd` is the command, {"report": the answer} or {"close": the task, counted from 0}. `logged` is
the one reader.

The world's `result.json` (`write_result`) is put in place last of its files, whole (rtb/core/episode.py's `save`):
a trial whose `world/` has it has the rest. Each file here is in the record's `world/` (rtb/record), whose trial's
folder its writer is given.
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
REPLACE_TRIES, REPLACE_WAIT_S = 10, 0.05  # result.json's replace, held by a reader on Windows: about half a second


def write_result(result: dict, out_dir: Path) -> None:
    """The world's `result.json`, in the `world/` of the trial's folder `out_dir`, the one way it is written: by the
    episode (`Episode.save`), and again by the bridge when a close comes after the limit ended it
    (`client_closed_late_t`). Replaced whole, never read half-written. On Windows a reader that holds either file open
    (an antivirus scanning the new one) makes the replace fail for a moment: it is tried again REPLACE_TRIES times,
    REPLACE_WAIT_S apart, before the error is raised. The trial's own `result.json`, which holds it as the trial's
    player classified it, is rtb/trial/play.py's."""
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
    """One entry of the command log: what the solver of `robot` sent, when it arrived, and whether it was taken."""

    t: float
    robot: str
    item: Item
    ok: bool

    def row(self) -> dict:
        return {"t": self.t, "robot": self.robot, "kind": _KINDS[type(self.item)], "cmd": as_cmd(self.item),
                "ok": self.ok}


_KINDS = {Command: "command", Report: "report", Close: "close"}


def as_cmd(item: Item) -> dict:
    """What a row of the log, and a refusal in the result, keeps as an item's `cmd`."""
    match item:
        case Report(answer):
            return {"report": answer}
        case Close(task):
            return {"close": task - 1}
    return item.cmd


def logged(row: dict) -> Logged:
    """A row of a command log, as the entry its `kind` says it is (`Logged.row`)."""
    cmd, kind = row["cmd"], row["kind"]
    item = Close(cmd["close"] + 1) if kind == "close" else Report(cmd["report"]) if kind == "report" else Command(cmd)
    return Logged(row["t"], row["robot"], item, bool(row["ok"]))


def read_commands(path: str | Path) -> list[Logged]:
    """A command log (`commands.jsonl`), each row as `logged` reads it."""
    with open(path, encoding="utf-8") as f:
        return [logged(json.loads(line)) for line in f if line.strip()]


class Recorder:
    def __init__(self, solvers: list[str]):
        """`solvers`: the entities of the episode's solvers (`robot`, or a match's `a` and `b`)."""
        self.trace: list[dict] = []
        self.refused: dict[str, list[dict]] = {e: [] for e in solvers}
        self.refusals = dict.fromkeys(solvers, 0)
        self.log: list[Logged] = []  # everything the solvers sent that a replay sends again
        self.path_m = dict.fromkeys(solvers, 0.0)  # the length of each solver's robot's trace
        self._next_trace = 0.0

    def keep(self, t: float, robot: str, item: Item, ack: dict) -> None:
        """Log what the solver of `robot` sent, and whether the reply took it or why not, at sim time `t`."""
        ok = bool(ack.get("ok", False))
        self.log.append(Logged(round(t, 9), robot, item, ok))
        if not ok:
            self.refusals[robot] += 1
            if len(self.refused[robot]) < MAX_REFUSALS_KEPT:
                self.refused[robot].append({"t": round(t, 3), "cmd": as_cmd(item), "reason": ack.get("reason")})

    def sample(self, t: float, state: State) -> None:
        """Keep a trace row when the next 10 Hz sample is due."""
        if t >= self._next_trace - 1e-9:
            row = {"t": round(t, 3), "pos": {k: [round(float(x), 3) for x in v] for k, v in state.pos.items()}}
            if self.trace:  # between the rows kept, so the length is the trace's, in its millimetres
                for e in self.path_m:
                    self.path_m[e] += float(np.linalg.norm(np.subtract(row["pos"][e], self.trace[-1]["pos"][e])))
            self.trace.append(row)
            self._next_trace += 1.0 / TRACE_HZ

    def summary(self, robot: str, logged: bool = True) -> dict:
        """The result's fields about what one solver's agent did: the commands it sent (its rows of the log), and how
        far its robot went (when it first moved is the referee's, from the truth: `first_motion_t`). `logged`: the
        agent's commands came through the log; where they did not (a product's own wire carried them), how many it
        sent, and which the robot refused, are not the log's to say: all three are null."""
        return {
            "refused_commands": self.refused[robot] if logged else None,
            "refusals": self.refusals[robot] if logged else None,
            "commands_sent": sum(e.robot == robot for e in self.log) if logged else None,
            "path_m": round(self.path_m[robot], 3),
        }

    def evidence(self, out_dir: Path) -> dict[str, Callable[[], None]]:
        """The files this keeps in the `world/` of the trial's folder `out_dir`, each by its name with what writes it
        (`Episode.save`)."""
        folder = world(out_dir)
        return {"trace.jsonl": lambda: _write_rows(folder / "trace.jsonl", self.trace),
                "commands.jsonl": lambda: _write_rows(folder / "commands.jsonl", (e.row() for e in self.log))}


def _write_rows(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
