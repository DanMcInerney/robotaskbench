"""The record: one folder a trial, written as the trial runs and never edited after. None of it can break an episode,
and a solver's box mounts none of it.

- `trial.json`: what the trial was given (inputs.py); `result.json`: its verdict, score, times and cost, and whether it
  counts
- `events.jsonl`: every move of the trial's life (rtb/core/lifeline.py)
- `world/`: `scene.json`, `geometry.npz` and `poses.jsonl` (poses.py), `senses/` (senses.py), `commands.jsonl` and
  `trace.jsonl` (rtb/core/recorder.py), `world.log`, and how it began and ended (rtb/core/ending.py)
- `eyes/<camera>/`: every picture the robot's camera drew, with `index.jsonl`, their times
- `robot/`: the logs of the robot's own programs, and its real-time host's report
- `solver/`: the first task as given, the transcript, what it asked the internet for, and its `work/`
- `machine/`: what the keeper measured each second, the room it gave, and the teardown

A match's sides each have their own `eyes/`, `robot/`, `solver/` in `a/` and `b/`, and `machine/a/` and `machine/b/`."""

from __future__ import annotations

from pathlib import Path

TRIAL, RESULT = "trial.json", "result.json"
WORLD, EYES, ROBOT, SOLVER, MACHINE = "world", "eyes", "robot", "solver", "machine"


def side(folder: Path, entity: str = "robot") -> Path:
    """A side's own part of a trial's folder: a lone robot's is the folder itself."""
    return folder if entity == "robot" else folder / entity


def world(folder: Path) -> Path:
    return Path(folder) / WORLD


def eyes(folder: Path, entity: str = "robot") -> Path:
    return side(Path(folder), entity) / EYES


def robot(folder: Path, entity: str = "robot") -> Path:
    return side(Path(folder), entity) / ROBOT


def solver(folder: Path, entity: str = "robot") -> Path:
    return side(Path(folder), entity) / SOLVER


def prepare(folder: Path, entities: tuple[str, ...] = ("robot",)) -> None:
    """A folder that a container made first, as root, would refuse the owner's files."""
    for part in (world(folder), *(robot(folder, e) for e in entities)):
        part.mkdir(parents=True, exist_ok=True)


def machine(folder: Path) -> Path:
    return Path(folder) / MACHINE

