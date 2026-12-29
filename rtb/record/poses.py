"""The episode's poses in its record's `world/`: `scene.json` and `geometry.npz`, once, before the robot boots, to draw
the scene again; and `poses.jsonl`, about 20 lines per simulated second: the bodies, the movers, the camera, the
referee's running facts, and what touches and holds what. A match's facts are by side (`sides`). The last line (`over`)
counts the lines written and dropped.

On the wall clock the lines go through a pipe that never blocks to a `cat`: the world's thread never waits on a disk. A
line that finds the last one unwritten is dropped. Whatever fails costs the record its poses, never the episode."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from itertools import count, islice
from pathlib import Path

from ..core.requests import Close, Command, Item, Report
from ..hosts import machine
from . import world

POSES, SCENE, GEOMETRY = "poses.jsonl", "scene.json", "geometry.npz"
# the next boot's are the same, so a failed boot's stay
KEPT_ACROSS_BOOTS = (SCENE, GEOMETRY)
LINE_DT = 0.05  # simulated seconds between lines, at least
PIPE_BUF = 4096  # what a pipe takes whole on Linux
CAMERA_KEYS = ("width", "height", "fovy", "quality")
LAST_COMMANDS = 6
COMMAND_CHARS = 100
LAST_LINE_S = 1.0  # for room in the pipe for the last line
CAT_WAIT_S = 2.0  # for the `cat` to empty the pipe, before it is killed


def boot_files(folder: Path) -> set[Path]:
    """Everything in a trial's folder but what earlier failed boots left."""
    folder = Path(folder)
    return {p for p in folder.rglob("*") if not p.relative_to(folder).parts[0].startswith("boot-")}


def keep_failed_boot(folder: Path, before: set[Path]) -> Path:
    """Moves what a failed boot made to a new `boot-<n>`: all but what was there `before` and KEPT_ACROSS_BOOTS. A
    folder a container made as root can't get a new parent (rename(2): EACCES), so it is renamed where it is."""
    kept = next(f for n in count(1) if not (f := folder / f"boot-{n}").exists())
    kept.mkdir()
    stays = {*(world(folder) / f for f in KEPT_ACROSS_BOOTS)}

    def keep(made: Path) -> None:
        target = kept / made.relative_to(folder)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            made.replace(target)
        except PermissionError:
            made.replace(made.with_name(f"{kept.name}-{made.name}"))

    def sort(under: Path) -> None:
        for made in sorted(under.iterdir()):
            if under == folder and made.name.startswith("boot-") or made in stays:
                continue
            if made in before or made == world(folder):
                if made.is_dir() and not made.is_symlink():
                    sort(made)
            else:
                keep(made)

    sort(folder)
    return kept


class _Direct:
    """The file itself, unbuffered, so that it can be read while it is written."""

    def __init__(self, path: Path):
        self.file = open(path, "wb", buffering=0)

    def write(self, data: bytes) -> bool:
        self.file.write(data)
        return True

    def close(self, last: bytes) -> None:
        try:
            self.file.write(last)
        finally:
            self.file.close()


class _Pipe:
    def __init__(self, path: Path):
        with open(path, "wb") as out:
            self.proc = subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=out, stderr=subprocess.DEVNULL)
        self.fd = self.proc.stdin.fileno()
        os.set_blocking(self.fd, False)
        self.pending = memoryview(b"")

    def _drain(self) -> None:
        # A write above PIPE_BUF can come up short: its tail goes out before any other line.
        while self.pending:
            try:
                sent = os.write(self.fd, self.pending)
            except BlockingIOError:
                return
            self.pending = self.pending[sent:]

    def write(self, data: bytes) -> bool:
        self._drain()
        if self.pending:
            return False
        self.pending = memoryview(data)
        self._drain()
        return True

    def close(self, last: bytes) -> None:
        """Raises where it could not write it all: an unfinished file never says that it is whole."""
        until = time.monotonic() + LAST_LINE_S
        try:
            for row in (self.pending, memoryview(last)):
                self.pending = row
                self._drain()
                while self.pending:
                    if time.monotonic() >= until:
                        raise TimeoutError("record writer stalled")
                    time.sleep(0.01)
                    self._drain()
        finally:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=CAT_WAIT_S)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=CAT_WAIT_S)
        if self.proc.returncode:
            raise OSError(f"record writer exited with status {self.proc.returncode}")


def open_sink(path: Path, on_wall_clock: bool) -> _Pipe | _Direct:
    return (_Pipe if on_wall_clock and machine.host().posix else _Direct)(path)


def write_whole(path: Path, data: dict) -> None:
    """So that a reader finds it whole."""
    path.with_suffix(".tmp").write_text(json.dumps(data), encoding="utf-8")
    os.replace(path.with_suffix(".tmp"), path)


class Log:
    """A line at most every `dt` of the episode's clock. A line over `max_line` is dropped. Whatever fails costs the
    record this log (`what`), never the episode. An episode that raised abandons it, without a last line."""

    dt: float
    what: str
    max_line: int | None = None

    def __init__(self, on_wall_clock: bool):
        self.on_wall_clock = on_wall_clock
        self.sink: _Pipe | _Direct | None = None  # while it is open
        self.failed: str | None = None  # what went wrong, for the result to name
        self.lines = self.dropped = 0
        self.total_s = self.worst_s = 0.0
        self.next_t = 0.0

    def _open(self, case, seed: int) -> _Pipe | _Direct | None:
        """Writes what goes before the lines, and gives where they go: None where there is nothing to log."""
        raise NotImplementedError

    def _line(self, ep) -> bytes:
        raise NotImplementedError

    def begin(self, case, seed: int) -> None:
        """The plant's scene is built, its robot not started."""
        try:
            self.sink = self._open(case, seed)
        except Exception as e:  # noqa: BLE001 (the record is for people: the episode runs on without it)
            self._failed(f"no {self.what} for this run: {e!r}")

    def by_the_world(self, plant) -> None:
        """On the wall clock too where a robot of the plant's runs on it, whatever the episode's clock says: a slow disk
        would hold the world's thread, and void the trial."""
        self.on_wall_clock = self.on_wall_clock or any(r.on_wall_clock for r in plant.adapters.values())

    def _failed(self, said: str) -> None:
        print(said, file=sys.stderr, flush=True)
        self.failed = said

    def line(self, ep) -> None:
        if self.sink is None or ep.t + 1e-9 < self.next_t:
            return
        a = time.perf_counter()
        self.next_t = ep.t + self.dt
        try:
            data = self._line(ep)
            written = (self.max_line is None or len(data) <= self.max_line) and self.sink.write(data)
            self.lines += written
            self.dropped += not written
        except Exception as e:  # noqa: BLE001 (as in `begin`)
            self._failed(f"no more {self.what} for this run: {e!r}")
            self.abandon()
        spent = time.perf_counter() - a
        self.total_s += spent
        self.worst_s = max(self.worst_s, spent)

    def finish(self) -> None:
        last = {"over": True, "lines": self.lines, "dropped": self.dropped, "total_s": round(self.total_s, 4),
                "worst_ms": round(1e3 * self.worst_s, 2)}
        if self.sink is not None and self.dropped:
            self.failed = f"dropped {self.dropped} of {self.lines + self.dropped} samples"
        self._close((json.dumps(last) + "\n").encode("utf-8"), "have no end")

    def abandon(self) -> None:
        """Closes it without a last line, so that its file says that it did not end."""
        self._close(b"", "did not close")

    def _close(self, last: bytes, else_: str) -> None:
        sink, self.sink = self.sink, None
        try:
            if sink is not None:
                sink.close(last)
        except Exception as e:  # noqa: BLE001 (as in `begin`)
            self._failed(f"the {self.what} of this run {else_}: {e!r}")


def pose_log(plant, seed: int, limit_s: float, out_dir: Path | None, label: str, clock: str) -> PoseLog | None:
    if out_dir is None or plant.engine != "mujoco":
        return None
    return PoseLog(plant, seed, limit_s, world(Path(out_dir)), label, on_wall_clock=clock != "fast")


class PoseLog(Log):
    dt, what = LINE_DT, "poses"

    def __init__(self, plant, seed: int, limit_s: float, out_dir: Path, label: str, on_wall_clock: bool):
        super().__init__(on_wall_clock)
        self.plant, self.seed, self.limit_s, self.out_dir, self.label = plant, seed, limit_s, out_dir, label
        self.sent = 0  # the commands already in a line
        plant.add_spectator(self.begin)

    def _open(self, case, seed: int) -> _Pipe | _Direct:
        self.case = case
        self.by_the_world(self.plant)
        self._write_scene(case, seed)
        return open_sink(self.out_dir / POSES, self.on_wall_clock)

    def _write_scene(self, case, seed: int) -> None:
        import numpy as np

        from ..core.checks import regions_in

        p = self.plant
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.bodies = np.array(p.drawn_bodies(), dtype=int)
        cfg = p.cam_cfg
        self.has_camera = cfg is not None
        self.match = case.is_multi_robot
        lone = {} if self.match else {"flyer": "base.flight" in p.body("robot").capabilities,
                                      "radius": float(p.body("robot").radius)}
        scene = {"case": case.model_dump(mode="json"), "seed": seed, "label": self.label, "limit_s": self.limit_s,
                 "wall_clock": self.on_wall_clock, "goal_regions": sorted(set(regions_in(case.success))),
                 "movers": [{"name": mv.name, "kind": mv.kind, "radius": float(mv.radius), "colour": mv.spec.colour,
                             "character": mv.spec.character} for mv in p.movers],
                 "camera": ({**{k: cfg[k] for k in CAMERA_KEYS if k in cfg},
                             **({"lens": cfg["lens"]} if "lens" in cfg else {})} if cfg is not None else None),
                 **lone,
                 "scripted": [{"name": r.entity, "radius": float(p.body(r.entity).radius)} for r in case.scripted],
                 "geometry": p.record_geometry(self.out_dir / GEOMETRY),
                 # whose each of the lines' `bodies` is, in order: a robot's, an attachment (`a/balloon`) or an object
                 "robots": {e: {"flyer": "base.flight" in r.capabilities, "radius": float(r.radius),
                                "attachments": {n: float(r.ATTACHMENTS[n].radius) for n in r.attachments}}
                            for e, r in p.adapters.items()},
                 "bodies_of": _bodies_of(p, self.bodies),
                 "plan": p.static_plan()}
        write_whole(self.out_dir / SCENE, scene)

    def _line(self, ep) -> bytes:
        import numpy as np

        from ..core.checks.reach import holds

        p = self.plant
        d = p.sensor_geometry.at(p.model, p.data)  # as the cameras see it: a step leaves `data`'s own a step behind
        fresh = ep.recorder.log[self.sent:]
        self.sent += len(fresh)
        row = {"t": round(float(ep.t), 3),
               "bodies": np.concatenate((d.xpos[self.bodies], d.xquat[self.bodies]), axis=1).round(4).tolist(),
               "movers": [[round(float(mv.pos[0]), 3), round(float(mv.pos[1]), 3), round(float(mv.yaw), 3)]
                          for mv in p.movers]}
        state = ep.state
        if self.match:  # scripted robots have poses but no player and no referee
            row["robots"] = {e: _where(body) for e, body in p.adapters.items()}
            row["sides"] = {e: {**_running(side), "facts": _facts(state, e)} for e, side in ep.sides.items()}
        else:
            row |= {"robot": _where(p.body("robot")),
                    "scripted": [_where(p.body(r.entity)) for r in self.case.scripted], **_running(ep.solver)}
        if self.has_camera:
            eye = p.eyes["robot"]
            row["camera"] = [round(v, 4) for v in eye.pose(d)]
        if fresh:  # a match's name their side's robot
            row["commands"] = [[e.t, e.ok, _text(e.item)[:COMMAND_CHARS], *[e.robot] * self.match]
                               for e in fresh[-LAST_COMMANDS:]]
        if not self.match and not ep.solver.commands_logged:  # the product's wire carries them to the robot itself
            row["unlogged"] = True
        touching = sorted(sorted(pair) for pair in state.contacts)
        touching += [[e, "world"] for e, facts in state.extra.get("robots", {}).items() if facts["touching_static"]]
        if touching:
            row["touching"] = touching
        held = {
            o: e
            for o, facts in state.extra.get("objects", {}).items()
            if not facts.get("articulated") and "touching_static" in facts
            for e in ep.sides
            if holds(state, e, o)
        }
        if held:
            row["held"] = held
        return (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")


def _running(side) -> dict:
    """`progress` keeps the result's four decimals, so that a run short of done never reads as done."""
    ref = side.referee
    safety = ref.safety
    return {"success_t": ref.success_t, "done": ref.parts(ref.done)[0], "progress": round(float(ref.progress()), 4),
            "safety": [len(safety.contacts), len(safety.near_misses), len(safety.static_bumps), len(safety.falls)]}


# the line has them already, or they hold for the whole episode
FACTS_LEFT_OUT = ("yaw", "up_z", "touching_static", "dropped_m")


def _facts(state, entity: str) -> dict:
    return {k: v for k, v in state.extra.get("robots", {}).get(entity, {}).items() if k not in FACTS_LEFT_OUT}


def _bodies_of(plant, bodies) -> list[str]:
    """Whose each recorded body is: a robot's entity, an attachment (`a/balloon`), an object, or a station's body."""
    of = {b: e for e, r in plant.adapters.items() for b in r.view.bodies}
    of |= {b: name for name, (_, b) in plant.attachments.items()}
    of |= {b: name for name, b in plant.object_bodies.items()}
    of |= {b: plant.model.body(b).name for b in plant.articulated.moving}
    of |= {b: plant.model.body(b).name for b in plant.station_bodies}
    return [of[int(b)] for b in bodies]


def _where(body) -> list[float]:
    """[x, y, z, yaw]."""
    pos, yaw = body.view.pos(), body.view.yaw()
    return [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3), round(float(yaw), 3)]


def _text(item: Item) -> str:
    """What the solver sent, in a few words: on the world's thread, so its cost is bounded whatever was sent."""
    match item:
        case Report(answer):
            return f"report({_value(answer)})"
        case Close(task):
            return f"close({task})"
        case Command(dict() as cmd):
            room = COMMAND_CHARS // len("k=v")
            args = ", ".join(f"{k}={_value(v)}" for k, v in islice(cmd.items(), room) if k != "verb")
            return f"{_value(cmd.get('verb', '?'))}({args})"
    raise TypeError(f"unsupported command log item: {item!r}")


def _value(v) -> str:
    match v:
        case str() | None:
            return f"{v}"
        case int() | float():
            return f"{round(v, 2):g}"
    return "..."
