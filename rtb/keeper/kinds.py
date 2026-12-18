"""What each kind of trial uses on this machine, as its trials were measured to: the keepers' memory of the machine, in one file in the cache, written whole after each
trial that adds to it. It is the machine's, not a tree's: every checkout's keeper here reads it and adds to it, so
what a machine has learned of a kind outlives a change of the code. Writers hold the same lock
file beside the data from the fresh read through the atomic replace. The lock stays put when the data file changes,
and readers always see a complete generation.

A kind is what decides a trial's use: its robot, how many of it share the world, the world, and what draws its
cameras (`key`). Its `Use` (room.py) is the most its trials used at their busiest: the largest of the last `KEPT`
trials' figures, so that one light trial does not lower what the next is counted at, and a figure from long ago goes
once newer trials have replaced it. Each renderer has an independent window per workload. A void may still
measure cost. Keep camera samples separate from CPU and memory measurements.

A kind with no trial on record is `unmeasured`: one CPU for its world and what its world runs beside for each robot,
its robots' whole boards, and their memory. That is the most it can use, so a machine starts carefully and learns
from its first trial of each kind.
"""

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
from .target import BACK_OFF, What

KEPT = 20  # the trials of a kind whose figures count
FILE = "measured.json"
WORLD_CPUS = 1.0  # a world never measured: its step thread's whole CPU
WORLD_GB = 1.6  # and its memory with no camera
# and what a camera adds: a world's scene in its device's renderer, which no trial's containers hold, where it is the
# first of its world there. Measured, a camera trial counts its own
# containers alone (rtb/render/start.py). Until 1 December 2026 each world drew its own camera, 3.6 GB.
CAMERA_GB = 2.0


def key(robot: str, robots: int, world: str | None, camera: str | None) -> str:
    """A kind's name: "turtlebot3 x1 in house, camera on turtlebot3: front 640 x 480 at 10 Hz, by a GPU's renderer"."""
    return f"{robot} x{robots} in {world or 'no world'}, " + (f"camera on {camera}" if camera else "no camera")


@dataclass(frozen=True)
class Board:
    """What a robot's own computer may take: its container's limits (rtb/hosts/realtime's `Realtime`)."""

    cpus: float
    memory_gb: float
    world_cpus: float = 0.0  # what its world runs beside the physics for it: a firmware, a devices process


def unmeasured(board: Board, robots: int, camera: bool) -> Use:
    """What a kind never seen is counted at (the module's text)."""
    return unmeasured_boards((board,) * robots, camera)


def unmeasured_boards(boards: tuple[Board, ...], camera: bool) -> Use:
    """One shared world and the full cost of each robot, including scripted peers."""
    cpus = sum(b.cpus for b in boards)
    return Use(world_cpus=WORLD_CPUS + sum(b.world_cpus for b in boards), robot_cpus=cpus,
               memory_gb=WORLD_GB + (CAMERA_GB if camera else 0.0) + sum(b.memory_gb for b in boards),
               # Probe at most a pair together on an unmeasured device. Estimates give way to observations.
               draw_s=PROBE_DRAW if camera else 0.0, boot_cpus=cpus)


def _draw_key(device: str, kind: str) -> str:
    return f"draw/{device}/{kind}"


def _box_key(solver: str) -> str:
    return f"box/{solver}"


def _reduced(parallel: int) -> int:
    return max(1, int(parallel * BACK_OFF))


class Kinds:
    """The measured kinds, in `folder`'s file."""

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
                found[key] = [r for r in rows if isinstance(r, dict) and "limit" in r and "draw_s" in r]
        return found

    def use(self, kind: str) -> Use | None:
        """What trials of `kind` used here at their busiest, or None with none on record."""
        # A box measurement alone cannot determine the cost of a world.
        rows = [row for row in self.seen.get(kind, ()) if row.get("world_cpus") and row.get("memory_gb")]
        if not rows:
            return None
        most = {name: max(row.get(name, 0.0) for row in rows)
                for name in ("world_cpus", "robot_cpus", "memory_gb", "draw_s", "boot_cpus", "box_cpus",
                             "box_memory_gb")}
        return Use(trials=len(rows), **most)

    def with_box(self, use: Use, solver: str | None, boxes: int = 1) -> Use:
        """Overlay solver-scoped per-box CPU/memory peaks scaled by `boxes` so solvers never cross-pollute.

        When `solver` is given and has not been measured yet, clears inherited per-kind box figures so
        `room.box_cpus`/`room.box_memory` conservatively reserve the full promised `Share` until this solver is
        observed. When `solver` is None, preserves legacy per-kind behavior.
        """
        if not solver:
            return use
        if boxes <= 0:
            return replace(use, box_cpus=0.0, box_memory_gb=0.0)
        rows = [r for r in self.seen.get(_box_key(solver), ()) if isinstance(r, dict)]
        if not rows:
            return replace(use, box_cpus=0.0, box_memory_gb=0.0)
        return replace(
            use,
            box_cpus=max(float(r.get("box_cpus", 0.0)) for r in rows) * boxes,
            box_memory_gb=max(float(r.get("box_memory_gb", 0.0)) for r in rows) * boxes,
        )

    def priced(self, ask: Ask) -> Ask:
        """Reserve median drawing service and solver-scoped box bounds. A miss limits sharing while that workload
        is present. A clean run admitted under the current limit proves one increase. Never slow an active trial."""
        if ask.solver:
            ask = replace(ask, use=self.with_box(ask.use, ask.solver, len(ask.boxes)))
        rows = self.seen.get(_draw_key(ask.device, ask.kind), ()) if ask.device else ()
        if not rows:
            return ask
        costs = [r["draw_s"] for r in rows if r["draw_s"] is not None]
        cost = statistics.median(costs) if costs else ask.use.draw_s
        last = rows[-1]
        measured = last.get("what") == What.COUNTED and last["draw_s"] is not None
        return replace(ask, use=replace(ask.use, draw_s=cost), camera_limit=last["limit"], draw_measured=measured)

    def recorded(self, ask: Ask, ident: str) -> bool:
        """Was this completion already sampled before a keeper restart and a lost acknowledgement?"""
        return self._recorded(self.seen, ask.kind, ask.device, ident, ask.solver)

    @staticmethod
    def _recorded(seen: dict, kind: str, device: str | None, ident: str, solver: str | None = None) -> bool:
        keys = [kind]
        if device:
            keys.append(_draw_key(device, kind))
        if solver:
            keys.append(_box_key(solver))
        return any(row.get("trial") == ident for key in keys for row in seen.get(key, ()))

    def add(self, kind: str, used: Use | None, *, device: str | None = None, draw_s: float | None = None,
            what: What = What.OTHER, parallel: int = 1, trial: str | None = None,
            admitted_limit: int | None = None, solver: str | None = None, boxes: int = 1) -> str | None:
        """Count one observation. On an I/O warning the local sample can be superseded by a fresh read."""
        if type(draw_s) not in (float, int) or not math.isfinite(draw_s) or draw_s <= 0:
            draw_s = None
        sample = device and (draw_s is not None or what in (What.CAMERA_LATE, What.CAMERA_FAILED))
        if used is None and not sample:
            return None

        def updated(seen):
            if trial is not None and self._recorded(seen, kind, device, trial, solver):
                return seen
            rows = seen.copy()
            if used is not None:
                row = {k: v for k, v in asdict(used).items() if k != "trials"}
                rows[kind] = [*seen.get(kind, []), {**row, "trial": trial}][-KEPT:]
                if solver and boxes > 0 and (used.box_cpus > 0.0 or used.box_memory_gb > 0.0):
                    bkey = _box_key(solver)
                    brow = {
                        "box_cpus": used.box_cpus / boxes,
                        "box_memory_gb": used.box_memory_gb / boxes,
                        "trial": trial,
                    }
                    rows[bkey] = [*seen.get(bkey, []), brow][-KEPT:]
            if sample:
                key = _draw_key(device, kind)
                history = seen.get(key, [])
                limit = history[-1]["limit"] if history else None
                if what == What.CAMERA_LATE:
                    reduced = _reduced(parallel)
                    limit = min(limit, reduced) if limit else reduced
                elif (what == What.COUNTED and draw_s is not None and limit is not None
                      and admitted_limit == limit and parallel == limit):
                    limit += 1
                row = {"draw_s": draw_s, "what": what, "parallel": parallel, "trial": trial, "limit": limit}
                rows[key] = [*history, row][-KEPT:]
            return rows

        seen = partial = None
        try:
            with machine.file_lock(self.path.with_suffix(".lock")):
                seen = self._read() or self.seen
                self.seen = updated(seen)
                if self.seen is seen:  # a peer recorded this completion first
                    return None
                fd, partial = tempfile.mkstemp(dir=self.path.parent, prefix=f".{FILE}.", suffix=".partial")
                with os.fdopen(fd, "w", encoding="utf-8") as out:
                    os.fchmod(fd, 0o644)
                    out.write(json.dumps(self.seen, indent=1))
                os.replace(partial, self.path)
        except OSError as why:
            if seen is None:  # even a failed lock or read leaves the sample in this keeper
                self.seen = updated(self.seen)
            if partial is not None:
                try:
                    Path(partial).unlink(missing_ok=True)
                except OSError as cleanup:
                    return f"{self.path} was not written: {why}. Could not remove {partial}: {cleanup}"
            return f"{self.path} was not written: {why}"
        return None

    def use_of(self, kind: str, said: dict | None) -> Use:
        """What a trial of `kind` is counted to use: what its kind was measured to use here, or what its owner
        `said` of one never seen (rtb/keeper/client.py's `Ask.said`)."""
        measured = self.use(kind)
        if measured is not None:
            if not measured.draw_s and said and said.get("draw_s"):
                return replace(measured, draw_s=float(said["draw_s"]))
            return measured
        if said is None:
            raise KeyError(f"no trial of {kind!r} was measured here, and its owner did not say what one may use")
        return Use(**{name: float(said[name]) for name in ("world_cpus", "robot_cpus", "memory_gb")},
                   draw_s=float(said.get("draw_s", 0.0)), boot_cpus=float(said.get("boot_cpus", 0.0)),
                   box_cpus=float(said.get("box_cpus", 0.0)), box_memory_gb=float(said.get("box_memory_gb", 0.0)))
