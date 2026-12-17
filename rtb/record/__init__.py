"""The record: one folder a trial, written as the trial runs and never edited after.
This module says where each part of it is, once; the modules beside it write and read the parts.

| In it | What |
| --- | --- |
| `trial.json` | the trial as run: its tasks (the case), robots and their levels, seed, players, each solver's image and share, and the four digests (the bench file's, RTB's tree, each robot package's, each solver image's) |
| `result.json` | the trial's result: each task's verdict, the score, safety and times as the world judged them (`result`), whether it counts and any void's cause, and the cost each solver reported |
| `events.jsonl` | every move of the trial's life, with its time (rtb/core/lifeline.py) |
| `world/` | what the world wrote: `scene.json`, `geometry.npz` and `poses.jsonl` (poses.py), `senses/` (senses.py), `commands.jsonl` and `trace.jsonl` (rtb/core/recorder.py), its own `result.json`, its log `world.log`, and when it was ready and how it ended (`ready.json`, `ended.json`, rtb/core/ending.py) |
| `eyes/<camera>/` | every picture the robot's camera drew, as drawn, with `index.jsonl`, each picture's time (rtb/render/camera.py) |
| `robot/` | the robot's own programs' logs, its firmware's among them, and on the real-time host its host's report (`realtime.json`) |
| `solver/` | the first task as given (`prompt.txt`), the transcript and when each line came, what it asked the internet for (`proxy.log`), and its `work/` |
| `machine/` | what the machine's keeper measured each second (the stall canary's `host_stall.jsonl`, the robot's container's `robot_cpu.jsonl`, the box's `agent_cpu.jsonl`), the room it was given (`room.json`), the cut's delay (`cut.json`) and its removal (`teardown.log`) |

A match's two sides each have their own `eyes/`, `robot/` and `solver/`, in `a/` and `b/` (`side`), and their own
measurements in `machine/a/` and `machine/b/`. On the real-time host, the marks its processes pass each other as the
trial runs (`booted`, `agent-set`, the cuts, `judged.json`) are in the folder itself, where they are passed.

No video is made: the pictures are the raw material. `rtb watch` makes one page beside the folder that shows the
world from above or from anywhere round it, the robot's own pictures in step with it, and the tasks and events on a
timeline (watch.py, pictures.py); `rtb dev export` writes the record as one MCAP file beside it (mcap.py). Neither
changes the folder.

The world writes its part for every MuJoCo episode that has a folder, in the same way whether anyone reads it or not,
and none of it can break an episode. A solver's box mounts none of it.
"""

from __future__ import annotations

from pathlib import Path

TRIAL, RESULT, EVENTS = "trial.json", "result.json", "events.jsonl"
WORLD, EYES, ROBOT, SOLVER, MACHINE = "world", "eyes", "robot", "solver", "machine"


def side(folder: Path, entity: str = "robot") -> Path:
    """A side's own part of a trial's folder: a lone robot's is the folder itself, each side's of a match its `a/` or
    `b/`, so neither overwrites the other's."""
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
    """The parts of a trial's folder that its owner on this host writes in beside its containers (the world's log in
    `world/`, each robot's launcher log in its `robot/`), made by the owner before any container starts: a container
    runs as root, and a folder it made first would refuse the owner's own files."""
    for part in (world(folder), *(robot(folder, e) for e in entities)):
        part.mkdir(parents=True, exist_ok=True)


def machine(folder: Path) -> Path:
    return Path(folder) / MACHINE


def write_trial(folder: Path, case, seed: int, robots: dict[str, str], players: dict[str, str],
                solvers: dict[str, dict] | None = None, camera: bool | None = None, run: dict | None = None) -> None:
    """`trial.json`, written once as the trial starts, by whoever owns the trial (rtb/trial/play.py; an episode run in
    one process, rtb/core/runner.py; a world served alone, rtb/trial/world.py): its tasks (the case whole, as its
    robot has it), seed and conditions; each side's robot (`robots`, by side), its level and its package's digest
    (rtb/robots); each side's player by its name, and each solver whole as it was given (`solvers`, by side, with its
    image's id); RTB's tree; and the run it is one of, with its bench file's hash. Those four digests make
    it again."""
    import json

    from .. import robots as packages
    from ..core.provenance import stamp

    def robot(name: str) -> dict:  # a body of RTB's own (the fake engine's point) has no package, level or digest
        known = name in packages.names()
        return {"name": name, "level": packages.robot(name).level if known else None,
                "digest": packages.digest(name) if known else None}

    # Every physical robot contributes to the trial, including peers the world drives without a player.
    robots = {**robots, **{r.entity: r.name for r in case.scripted}}
    made = stamp()
    body = {"case": case.model_dump(mode="json"), "seed": seed, "camera": camera,
            "robots": {side: robot(name) for side, name in robots.items()},
            "players": dict(players), "solvers": dict(solvers or {}),
            "rtb": {"tree": made["tree_fingerprint"]}, "run": run}
    from .inputs import fingerprint

    body["replay_sha256"] = fingerprint(case)
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / TRIAL).write_text(json.dumps(body, indent=2), encoding="utf-8")


def case_of(folder: Path):
    """The case as the trial in `folder` ran it, from its `trial.json`."""
    import json

    from ..core.case import Case

    return Case.model_validate(json.loads((Path(folder) / TRIAL).read_text(encoding="utf-8"))["case"])
