"""Canonical trial record loader (`rtb/record/reader.py`).

Single source of truth for reading any RTB trial directory — boxed (`result.json` wrapper + `world/`),
step-locked (`result.json` raw), real-robot, or forked — so `autopsy`, `card`, `diff`, `sim2real`, `studio`,
`video`, and `integrations/lerobot` never drift on wrapped vs raw schemas or eye-frame formats.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object from `path`, returning `None` if absent, unreadable, or non-object."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, gracefully skipping blank or torn trailing lines."""
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    out.append(row)
    except OSError:
        return []
    return out


def unwrap_result(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Return the inner world/referee result dict from either a boxed wrapper or a raw `result.json`."""
    if not isinstance(raw, dict):
        return {}
    inner = raw.get("result")
    if isinstance(inner, dict):
        return inner
    return raw


def _is_boxed_wrapper(raw: dict[str, Any] | None) -> bool:
    return isinstance(raw, dict) and ("valid" in raw or "problems" in raw or isinstance(raw.get("result"), dict))


@dataclass(frozen=True)
class TrialRecord:
    """Normalized view over a trial directory's metadata, boxed wrapper, and world result."""

    root: Path
    wrapper: dict[str, Any] | None
    world_result: dict[str, Any]
    trial_meta: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> TrialRecord:
        p = Path(path)
        if p.is_file() and p.name == "result.json":
            root = p.parent.parent if p.parent.name == "world" else p.parent
        else:
            root = p
        top = read_json(root / "result.json")
        world_res = read_json(root / "world" / "result.json")
        trial_meta = read_json(root / "trial.json") or {}
        if top is not None and _is_boxed_wrapper(top):
            wrapper: dict[str, Any] | None = top
            inner = world_res if world_res is not None else (
                top.get("result") if isinstance(top.get("result"), dict) else {}
            )
        elif world_res is not None:
            wrapper = None
            inner = world_res
        elif top is not None:
            wrapper = None
            inner = top
        else:
            wrapper = None
            inner = {}
        return cls(root=root, wrapper=wrapper, world_result=inner, trial_meta=trial_meta)

    @property
    def exists(self) -> bool:
        return bool(self.wrapper or self.world_result or self.trial_meta)

    @property
    def case_id(self) -> str | None:
        if self.wrapper and isinstance(self.wrapper.get("case"), str):
            return self.wrapper["case"]
        if isinstance(self.world_result.get("case"), str):
            return self.world_result["case"]
        raw_case = self.trial_meta.get("case")
        if isinstance(raw_case, str):
            return raw_case
        if isinstance(raw_case, dict) and isinstance(raw_case.get("id"), str):
            return raw_case["id"]
        return None

    @property
    def robot_name(self) -> str | None:
        if self.wrapper and isinstance(self.wrapper.get("robot"), str):
            return self.wrapper["robot"]
        if isinstance(self.world_result.get("robot"), str):
            return self.world_result["robot"]
        if isinstance(self.trial_meta.get("robot"), str):
            return self.trial_meta["robot"]
        robots = self.trial_meta.get("robots")
        if isinstance(robots, dict):
            first = robots.get("robot") or next(iter(robots.values()), None)
            if isinstance(first, str):
                return first
            if isinstance(first, dict) and isinstance(first.get("name"), str):
                return first["name"]
        return None

    @property
    def seed(self) -> int:
        for src in (self.wrapper, self.world_result, self.trial_meta):
            if isinstance(src, dict) and src.get("seed") is not None:
                try:
                    return int(src["seed"])
                except (TypeError, ValueError):
                    pass
        return 0

    @property
    def valid(self) -> bool | None:
        if self.wrapper is not None and "valid" in self.wrapper:
            return bool(self.wrapper["valid"])
        return None

    @property
    def problems(self) -> list[str]:
        if self.wrapper and isinstance(self.wrapper.get("problems"), list):
            return [str(p) for p in self.wrapper["problems"]]
        return []

    @property
    def upstream(self) -> dict[str, Any] | None:
        for src in (self.wrapper, self.world_result):
            if isinstance(src, dict) and isinstance(src.get("upstream"), dict):
                return src["upstream"]
        return None

    @property
    def void(self) -> dict[str, Any] | None:
        for src in (self.world_result, self.wrapper):
            if isinstance(src, dict) and isinstance(src.get("void"), dict):
                return src["void"]
        return None

    @property
    def success(self) -> bool:
        return bool(self.world_result.get("success", False))

    @property
    def judged(self) -> tuple[bool, float | None] | None:
        """Counted outcome for comparisons. Keep raw success and progress available for diagnosis."""
        from ..core.referee import counted
        from ..core.voids import void_of

        result = self.world_result
        if (self.wrapper is not None and self.valid is not True) or self.void is not None or void_of(result):
            return None
        if result.get("status", "ok") != "ok" or not isinstance(result.get("success"), bool):
            return None
        if isinstance(result.get("score"), (int, float)):
            result = {**result, "score": {"value": self.score_value}}
        return counted(result, (self.wrapper or {}).get("solver_faults") or [])

    @property
    def score_value(self) -> float:
        score = self.world_result.get("score")
        if isinstance(score, dict):
            return float(score.get("value", 0.0) or 0.0)
        return float(score) if isinstance(score, (int, float)) else 0.0

    @property
    def sim_time_s(self) -> float:
        return float(self.world_result.get("sim_time_s") or self.world_result.get("time_s") or 0.0)

    @property
    def metrics(self) -> dict[str, float]:
        for src in (self.world_result, self.wrapper):
            m = src.get("metrics") if isinstance(src, dict) else None
            if isinstance(m, dict) and m:
                return {k: float(v) for k, v in m.items() if isinstance(v, (int, float))}
        return {}

    @property
    def team(self) -> dict[str, dict[str, Any]]:
        """Only cooperative sides contribute to one outcome. Opponents have separate results."""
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
        """The first disqualifying event ends credit for the whole team."""
        times = {}
        for name, side in self.team.items():
            safety = side.get("safety") or {}
            event = safety.get("disqualified_by")
            if event or safety.get("disqualified"):
                t = event.get("t") if isinstance(event, dict) else None
                times[name] = t if isinstance(t, (int, float)) else float("inf")
        return min(times, key=times.get, default=None)

    @property
    def safety(self) -> dict[str, Any]:
        if self.team:
            side = self.disqualified_side
            safety = (self.team[side].get("safety") or {}) if side else {}
            return {"disqualified_by": safety.get("disqualified_by"), "disqualified": bool(side),
                    "factor": (self.world_result.get("score") or {}).get("safety_factor"),
                    "contacts": [ct for s in self.team.values() for ct in (s.get("safety") or {}).get("contacts") or []]}
        s = self.world_result.get("safety")
        return s if isinstance(s, dict) else {}

    @property
    def disqualification(self) -> dict[str, Any] | None:
        """The first event that disqualified the run, as the referee recorded it (`t`, `event`, `with`, `kind`:
        rtb/core/safety.py); None for a run not disqualified, and for a record that names the event only in a word of
        its own (`disqualified_by` gives that)."""
        val = self.safety.get("disqualified_by")
        return val if isinstance(val, dict) else None

    @property
    def disqualified_by(self) -> str | None:
        """What disqualified the run, in a few words (`fall (dropped) at 98.15 s`, `contact with resident (person) at
        12.3 s`), or the record's own word for it; None for a run not disqualified."""
        by = self.disqualification
        if by is not None:
            event, who, kind, t = by.get("event"), by.get("with"), by.get("kind"), by.get("t")
            what = {"fall": f"fall ({kind})", "contact": f"contact with {who} ({kind})",
                    "fall_on": f"fall onto {who} ({kind})",
                    "pellet": f"pellet hit {who} ({kind})"}.get(event, str(event))
            return what + (f" at {t:g} s" if isinstance(t, (int, float)) else "")
        val = self.safety.get("disqualified_by") or self.safety.get("disqualified")
        return str(val) if val else None

    @property
    def near_miss_s(self) -> float:
        s = self.safety
        if "near_miss_s" in s and s["near_miss_s"] is not None:
            return float(s["near_miss_s"])
        return float(s.get("time_near_person_s", 0.0) or 0.0) + float(s.get("time_near_pet_s", 0.0) or 0.0)

    @property
    def partial(self) -> dict[str, Any]:
        """The run's breakdown of its progress: one task's, or a chain's fold of its tasks' (`method: chain`, with
        each task's own in `tasks`; `task_partial`)."""
        p = self.world_result.get("partial")
        return p if isinstance(p, dict) else {}

    def task_partial(self, number: int) -> dict[str, Any] | None:
        """The breakdown of a chain's task `number` (from 1), or None where the record has none of it. A chain's
        record from before its tasks kept their breakdowns (15 December 2026) has its last task's alone, as the
        whole's."""
        tasks = self.world_result.get("tasks") or []
        task = tasks[number - 1] if 0 < number <= len(tasks) else {}
        if isinstance(task.get("partial"), dict):
            return task["partial"]
        return self.partial if number == len(tasks) and self.partial and self.partial.get("method") != "chain" else None

    @property
    def milestones(self) -> dict[str, dict[str, Any]] | None:
        """Each declared milestone as the run left it, by name; a chain's by its task too (`task 2: dock`). None for a
        chain whose record lacks a task's breakdown: its milestones cannot be set beside another run's."""
        def named(part: dict[str, Any]) -> dict[str, dict[str, Any]]:
            return {m["name"]: m for m in part.get("milestones") or [] if isinstance(m, dict) and "name" in m}

        tasks = self.world_result.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            return named(self.partial)
        parts = [self.task_partial(i) for i in range(1, len(tasks) + 1)]
        if any(part is None for part in parts):
            return None
        return {f"task {i}: {name}": m for i, part in enumerate(parts, 1) for name, m in named(part).items()}

    @property
    def cost_usd(self) -> float:
        if self.wrapper is None:
            return 0.0
        try:
            from ..bench.report import spent_usd

            return float(spent_usd(self.wrapper) or 0.0)
        except Exception:
            return 0.0

    def world_dir(self) -> Path:
        w = self.root / "world"
        return w if w.is_dir() else self.root

    def find_file(self, *rel_candidates: str) -> Path | None:
        for rel in rel_candidates:
            p = self.root / rel
            if p.is_file():
                return p
        return None

    def eye_roots(self) -> list[Path]:
        """Return existing eye image roots across boxed (`eyes/`, `<side>/eyes/`) and step-locked (`world/eyes/`) layouts."""
        roots: list[Path] = []
        for cand in (self.root / "eyes", self.root / "world" / "eyes"):
            if cand.is_dir():
                roots.append(cand)
        for child in sorted(self.root.iterdir()) if self.root.is_dir() else ():
            if child.is_dir() and child.name not in ("eyes", "world", "solver", "machine"):
                sub = child / "eyes"
                if sub.is_dir():
                    roots.append(sub)
        return roots

    def eye_images(self, camera: str | None = None) -> list[Path]:
        """Return sorted camera frame image paths (`.png`, `.jpg`, `.jpeg`) across all eye roots."""
        found: list[Path] = []
        for eroot in self.eye_roots():
            base = (eroot / camera) if camera else eroot
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES:
                    found.append(p)
        return found
