"""`rtb studio`: a finished trial as one web page, alone or beside another. It needs no server and no network."""

from __future__ import annotations

import html
import json
from pathlib import Path

from ..exits import Refused
from .autopsy import autopsy
from .capture import read_physics_dump
from .reader import TrialRecord, read_json, read_jsonl

MOST_BOXES = 220  # the largest of a world's; a browser draws them all at every frame


def _scene(world_dir: Path) -> dict:
    """The world's regions, and its walls and furniture as boxes."""
    from ..core.world import WorldMap

    if (scene := read_json(world_dir / "scene.json")) is None:
        return {}
    try:
        regions = WorldMap.load(scene["case"]["world"]).regions
    except (OSError, ValueError):  # a world that has moved since
        regions = {}
    boxes = sorted(scene["plan"]["boxes"], key=lambda b: b[2] * b[3] * (b[6] - b[5]), reverse=True)[:MOST_BOXES]
    return {"regions": {name: {"min": list(at.min[:2]), "max": list(at.max[:2]), "goal": name in scene["goal_regions"]}
                        for name, at in regions.items()},
            "boxes": [{"c": [x, y], "h": [hx, hy], "yaw": yaw, "z": [low, high]}
                      for x, y, hx, hy, yaw, low, high, *_ in boxes]}


def _sample(rows: list[dict], limit: int) -> list[dict]:
    """At most `limit` of the rows: both sides of each change of task, verdict or contacts, and the rest evenly."""
    if len(rows) <= limit:
        return rows
    kept, last = {0, len(rows) - 1}, None
    for i, row in enumerate(rows):
        rho = row.get("rho")
        contacts = frozenset((c.get("g1"), c.get("g2")) for c in row.get("contacts") or ())
        state = row.get("task"), rho is not None and rho >= 0, contacts
        if i and state != last:
            kept.update((i - 1, i))
        last = state

    def spread(among: list[int], n: int) -> list[int]:
        return [among[i * (len(among) - 1) // max(1, n - 1)] for i in range(n)]

    if len(kept) >= limit:
        kept = set(spread(sorted(kept), limit))
    else:
        kept.update(spread([i for i in range(len(rows)) if i not in kept], limit - len(kept)))
    return [rows[i] for i in sorted(kept)]


def bundle(trial_dir: str | Path) -> dict:
    """What the page draws of a trial."""
    root = Path(trial_dir).resolve()
    if not root.is_dir():
        raise Refused(f"no trial folder at {root}")
    world, told = TrialRecord.load(root).world_dir(), autopsy(root)
    step = next((s for s in told["steps"] if not s["passed"]), told["steps"][-1])  # the first missed, or the last
    dump = world / "physics.bin"
    return {"trial": str(root), "autopsy": told, "scene": _scene(world), "partial": step["partial"],
            "partial_of": f"Step {step['step']} of {step['of']}" if step["of"] > 1 else "Overall",
            "predicates": _sample(read_jsonl(world / "predicates.jsonl"), 1000),
            "trace": _sample(read_jsonl(world / "trace.jsonl"), 1000),
            "physics": _sample(read_physics_dump(dump) if dump.is_file() else [], 500),
            "transcript": _sample(read_jsonl(root / "solver" / "transcript.jsonl"), 500)}


def page(trial: str | Path, compare: str | Path | None = None) -> str:
    shown = [bundle(folder) if folder else None for folder in (trial, compare)]
    title = "RTB Studio: " + " vs ".join(Path(each["trial"]).name for each in shown if each)
    first, second = (json.dumps(each).replace("</", "<\\/") for each in shown)  # no text may end the script
    template = (Path(__file__).parent / "studio_page.html").read_text(encoding="utf-8")
    return (template.replace("__TITLE__", html.escape(title)).replace("__DATA_JSON__", first)
            .replace("__COMPARE_JSON__", second))
