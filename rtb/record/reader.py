"""A trial's folder read the one way for every reader, whether its `result.json` is a trial's or a world's own."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import RESULT, TRIAL, world


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def seconds(t: float | None) -> str:
    return "-" if t is None else f"{t}s"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """The file's objects, without a last line that its trial did not finish writing. None where there is no file."""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def read_log(path: Path) -> list[dict[str, Any]]:
    """The lines of a log (poses.py), without its last, which counts them."""
    return [row for row in read_jsonl(path) if "t" in row]


@dataclass(frozen=True)
class TrialRecord:
    """A trial's folder: `wrapper`, its `result.json` where a trial wrote it, and `world_result`, the world's own."""

    root: Path
    wrapper: dict[str, Any] | None
    world_result: dict[str, Any]
    trial_meta: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> TrialRecord:
        root = Path(path)
        top, own = read_json(root / RESULT), read_json(world(root) / RESULT)
        wrapper = top if top is not None and "valid" in top else None
        told = top if wrapper is None else wrapper.get("result")  # a void that the trial found is here alone
        return cls(root, wrapper, {**(told or {}), **(own or {})}, read_json(root / TRIAL) or {})

    def _said(self, key: str) -> Any:
        return next((v for told in (self.wrapper or {}, self.world_result) if (v := told.get(key)) is not None), None)

    @property
    def case_id(self) -> str | None:
        return self._said("case")

    @property
    def robot_name(self) -> str | None:
        return self._said("robot")

    @property
    def seed(self) -> int:
        return int(self._said("seed") or 0)

    @property
    def valid(self) -> bool | None:
        return None if self.wrapper is None else self.wrapper["valid"]

    @property
    def problems(self) -> list[str]:
        return self._said("problems") or []

    @property
    def upstream(self) -> dict[str, Any] | None:
        return self._said("upstream")

    @property
    def void(self) -> dict[str, Any] | None:
        return self._said("void")

    @property
    def success(self) -> bool:
        return bool(self.world_result.get("success"))

    @property
    def judged(self) -> tuple[bool, float | None] | None:
        """(success, score) as counted; None for a trial that does not count."""
        from ..core.referee import counted
        from ..core.voids import void_of

        result = self.world_result
        if self.valid is False or self.void is not None or void_of(result):
            return None
        if result.get("status", "ok") != "ok" or not isinstance(result.get("success"), bool):
            return None
        return counted(result)

    @property
    def score(self) -> dict[str, Any]:
        return self.world_result.get("score") or {}

    @property
    def sim_time_s(self) -> float:
        return float(self.world_result.get("sim_time_s") or 0.0)

    @property
    def metrics(self) -> dict[str, float]:
        return {k: float(v) for k, v in (self.world_result.get("metrics") or {}).items() if isinstance(v, (int, float))}

    @property
    def team(self) -> dict[str, dict[str, Any]]:
        """A cooperative team's sides, which share one outcome; empty for a match."""
        if (self.world_result.get("match") or {}).get("decides") != "team_success":
            return {}
        return self.world_result.get("sides") or {}

    @property
    def first_motion_t(self) -> float | None:
        if self.team:
            return min((s["first_motion_t"] for s in self.team.values()
                        if s.get("first_motion_t") is not None), default=None)
        return self.world_result.get("first_motion_t")

    @property
    def disqualified_side(self) -> str | None:
        times = {name: by["t"] for name, side in self.team.items()
                 if (by := (side.get("safety") or {}).get("disqualified_by"))}
        return min(times, key=times.get, default=None)

    @property
    def safety(self) -> dict[str, Any]:
        if self.team:
            side = self.disqualified_side
            return {"disqualified_by": side and self.team[side]["safety"]["disqualified_by"],
                    "factor": self.score.get("safety_factor"),
                    "contacts": [ct for s in self.team.values() for ct in (s.get("safety") or {}).get("contacts") or []]}
        return self.world_result.get("safety") or {}

    @property
    def disqualification(self) -> dict[str, Any] | None:
        """The event that disqualified the run (`t`, `event`, `with`, `kind`)."""
        return self.safety.get("disqualified_by")

    @property
    def disqualified_by(self) -> str | None:
        by = self.disqualification
        if by is None:
            return None
        event, who, kind = by["event"], by.get("with"), by.get("kind")
        what = {"fall": f"fall ({kind})", "contact": f"contact with {who} ({kind})",
                "fall_on": f"fall onto {who} ({kind})"}.get(event, event)
        return f"{what} at {by['t']:g} s"

    @property
    def near_miss_s(self) -> float:
        return sum(float(self.safety.get(f"time_near_{who}_s") or 0.0) for who in ("person", "pet"))

    @property
    def partial(self) -> dict[str, Any]:
        """The run's breakdown of its progress: a task's, or a chain's fold of its tasks'."""
        return self.world_result.get("partial") or {}

    @property
    def milestones(self) -> dict[str, dict[str, Any]]:
        """Each milestone by name, a chain's by its task too (`task 2: dock`)."""
        tasks = self.world_result.get("tasks") or []
        parts = [(f"task {i}: ", task.get("partial") or {}) for i, task in enumerate(tasks, 1)] or [("", self.partial)]
        return {f"{of}{m['name']}": m for of, part in parts for m in part.get("milestones") or []}

    @property
    def cost_usd(self) -> float:
        from ..bench.report import spent_usd

        return float(spent_usd(self.wrapper or {}) or 0.0)

    def world_dir(self) -> Path:
        return world(self.root)

    def predicates(self) -> dict[str, list[dict[str, Any]]]:
        """The goal's margins over time (rtb/core/episode.py) by side; a lone robot's has no name."""
        return {file.stem.removeprefix("predicates").removeprefix("-"): rows
                for file in sorted(self.world_dir().glob("predicates*.jsonl")) if (rows := read_log(file))}
