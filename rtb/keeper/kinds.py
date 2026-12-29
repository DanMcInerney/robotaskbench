"""What each kind of trial was measured to use on this machine: one file in the cache, which every checkout's keeper
reads and adds to under a lock. It is replaced whole, so a reader never sees half of it.

A kind is what decides a trial's use (`key`), and counts at the most its last `KEPT` trials used. One never measured
counts at the most it can use, so a machine starts carefully. A void still teaches what its camera cost. The machine's
target (target.py) is kept beside them."""

from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ..hosts import machine
from .room import PROBE_DRAW, Ask, Use
from .target import What

KEPT = 20  # trials
FILE = "measured.json"
TARGET = "target"  # its key there
# A world never measured. Assumed: its step thread's whole CPU, and its memory with no camera
WORLD_CPUS = 1.0
WORLD_GB = 1.6
# Its scene in the renderer, if it is the first of its world there (measured on the house: 2.0)
CAMERA_GB = 2.0


def key(robot: str, robots: int, world: str | None, camera: str | None) -> str:
    """A kind's name: "turtlebot3 x1 in house, camera on turtlebot3: front 640 x 480 at 10 Hz, by a GPU's renderer
    [7fe55468]"."""
    return f"{robot} x{robots} in {world or 'no world'}, " + (f"camera on {camera}" if camera else "no camera")


@dataclass(frozen=True)
class Board:
    """The limits of a robot's own computer (rtb/hosts/realtime's `Realtime`)."""

    cpus: float
    memory_gb: float
    world_cpus: float = 0.0  # what its world runs for it beside the physics: a firmware, a devices process


def unmeasured(board: Board, robots: int, camera: bool) -> Use:
    """What a kind never measured is counted at."""
    return unmeasured_boards((board,) * robots, camera)


def unmeasured_boards(boards: tuple[Board, ...], camera: bool) -> Use:
    """The same for unlike robots in one world, scripted peers included."""
    cpus = sum(b.cpus for b in boards)
    return Use(world_cpus=WORLD_CPUS + sum(b.world_cpus for b in boards), robot_cpus=cpus,
               memory_gb=WORLD_GB + (CAMERA_GB if camera else 0.0) + sum(b.memory_gb for b in boards),
               # A guess, for a camera on a device never measured
               draw_s=PROBE_DRAW if camera else 0.0)


def _draw_key(device: str, kind: str) -> str:
    return f"draw/{device}/{kind}"


def _box_key(solver: str) -> str:
    return f"box/{solver}"


def _recorded(seen: dict, kind: str, device: str | None, trial: str, solver: str | None) -> bool:
    keys = [kind, *([_draw_key(device, kind)] if device else ()), *([_box_key(solver)] if solver else ())]
    return any(row.get("trial") == trial for key in keys for row in seen.get(key, ()))


class Kinds:
    def __init__(self, folder: Path):
        self.path = Path(folder) / FILE
        try:
            self.seen = self._read()
        except OSError:
            self.seen = {}

    def _read(self) -> dict[str, list[dict]]:
        try:
            found = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}
        if not isinstance(found, dict):
            return {}
        for key, rows in found.items():
            if key.startswith("draw/"):
                found[key] = [r for r in rows if isinstance(r, dict) and "draw_s" in r]
        return found

    def share(self) -> float:
        """The machine's target as its last keeper left it, 0 for none."""
        return max((row.get("share", 0.0) for row in self.seen.get(TARGET, ())), default=0.0)

    def use(self, kind: str) -> Use | None:
        """The most its trials used here; None with none on record."""
        # One with a box's figures alone says nothing of a world
        rows = [row for row in self.seen.get(kind, ()) if row.get("world_cpus") and row.get("memory_gb")]
        if not rows:
            return None
        most = {name: max(row.get(name, 0.0) for row in rows)
                for name in ("world_cpus", "robot_cpus", "memory_gb", "draw_s")}
        return Use(trials=len(rows), **most)

    def _with_box(self, use: Use, solver: str, boxes: int) -> Use:
        """`use` with this `solver`'s own figures for its boxes, so that one solver's never count for another's."""
        rows = self.seen.get(_box_key(solver))
        return use if not rows else replace(
            use, box_cpus=statistics.median(r["box_cpus"] for r in rows) * boxes,
            box_memory_gb=max(r["box_memory_gb"] for r in rows) * boxes)

    def priced(self, ask: Ask) -> Ask:
        """`ask` at what its solver's boxes and its cameras were measured to cost. After a late camera they count as
        never measured until a clean trial."""
        if ask.solver:
            ask = replace(ask, use=self._with_box(ask.use, ask.solver, len(ask.boxes)))
        rows = self.seen.get(_draw_key(ask.device, ask.kind), ()) if ask.device else ()
        if not rows:
            return ask
        costs = [r["draw_s"] for r in rows if r["draw_s"] is not None]
        cost = statistics.median(costs) if costs else ask.use.draw_s
        last = rows[-1]
        measured = last.get("what") == What.COUNTED and last["draw_s"] is not None
        return replace(ask, use=replace(ask.use, draw_s=cost), draw_measured=measured)

    def recorded(self, ask: Ask, ident: str) -> bool:
        """Whether this trial's end is already on record: its owner may say it again after a keeper's restart."""
        return _recorded(self.seen, ask.kind, ask.device, ident, ask.solver)

    def add(self, kind: str, used: Use | None, *, device: str | None = None, draw_s: float | None = None,
            what: What = What.OTHER, trial: str | None = None, solver: str | None = None, boxes: int = 1,
            share: float | None = None) -> str | None:
        """Add one trial's figures, and the target's `share` after it. Returns why the file was not written, if it
        wasn't."""
        if type(draw_s) not in (float, int) or not math.isfinite(draw_s) or draw_s <= 0:
            draw_s = None
        sample = device and (draw_s is not None or what in (What.CAMERA_LATE, What.CAMERA_FAILED))
        if used is None and not sample and share in (None, self.share()):
            return None

        def updated(seen):
            if trial is not None and _recorded(seen, kind, device, trial, solver):
                return seen
            rows = seen.copy()
            if share is not None:
                rows[TARGET] = [{"share": share}]
            if used is not None:
                row = {k: v for k, v in asdict(used).items() if k != "trials"}
                rows[kind] = [*seen.get(kind, []), {**row, "trial": trial}][-KEPT:]
                if solver and boxes > 0 and (used.box_cpus > 0.0 or used.box_memory_gb > 0.0):
                    key = _box_key(solver)
                    rows[key] = [*seen.get(key, []), {"box_cpus": used.box_cpus / boxes,
                                                      "box_memory_gb": used.box_memory_gb / boxes, "trial": trial}][-KEPT:]
            if sample:
                key = _draw_key(device, kind)
                rows[key] = [*seen.get(key, []), {"draw_s": draw_s, "what": what, "trial": trial}][-KEPT:]
            return rows

        seen = partial = None
        try:
            with machine.file_lock(self.path.with_suffix(".lock")):
                seen = self._read() or self.seen
                self.seen = updated(seen)
                if self.seen is seen:  # another keeper recorded this end first
                    return None
                fd, partial = tempfile.mkstemp(dir=self.path.parent, prefix=f".{FILE}.", suffix=".partial")
                with os.fdopen(fd, "w", encoding="utf-8") as out:
                    os.fchmod(fd, 0o644)
                    out.write(json.dumps(self.seen, indent=1))
                os.replace(partial, self.path)
        except OSError as why:
            if seen is None:  # this keeper still learns it
                self.seen = updated(self.seen)
            if partial is not None:
                try:
                    Path(partial).unlink(missing_ok=True)
                except OSError as cleanup:
                    return f"{self.path} was not written: {why}. Could not remove {partial}: {cleanup}"
            return f"{self.path} was not written: {why}"
        return None

    def use_of(self, kind: str, said: dict | None) -> Use:
        """What a trial of `kind` is counted to use: as measured, or what its owner `said`, with its robots' figures
        from other worlds here if there are any."""
        measured = self.use(kind)
        if measured is not None:
            if not measured.draw_s and said and said.get("draw_s"):
                return replace(measured, draw_s=float(said["draw_s"]))
            return measured
        if said is None:
            raise KeyError(f"no trial of {kind!r} was measured here, and its owner did not say what one may use")
        robots = kind.partition(" in ")[0]
        elsewhere = [u for k in self.seen if k.partition(" in ")[0] == robots and (u := self.use(k))]
        if elsewhere:
            said = {**said, **{name: max(getattr(u, name) for u in elsewhere) for name in ("robot_cpus", "memory_gb")}}
        return Use(**{name: float(said[name]) for name in ("world_cpus", "robot_cpus", "memory_gb")},
                   draw_s=float(said.get("draw_s", 0.0)))
