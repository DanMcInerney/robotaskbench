"""The episode's poses, part of its record (rtb/record/__init__.py).

Every MuJoCo episode with a trial's folder in a world with a render scene writes, always, in its `world/`:
- once, after the plant's scene is built and before its robot boots (`PoseLog.begin`, a spectator the plant
  was given, `add_spectator`): `scene.json`, what it takes to rebuild the scene (each solver's robot, `robots`; whose each body is,
  `bodies_of`; the world's static geoms as boxes, `plan`), and `geometry.npz`, the meshes of the robots and loose
  objects;
- `poses.jsonl`: about 20 lines per second of simulated time (`PoseLog.line`, after each tick the episode's loop
  makes), each the bodies' poses, the movers, the robot camera's pose and the referee's running facts, the pellets'
  streaks and marks drawn at that moment when a robot fires and there are any (`shots`: rtb/mujoco/pellets.py's
  `drawn`), what touches what (`touching`: the truth's entity pairs, and a robot against the world), what holds each
  loose object (`held`), each pellet kept with its shooter and what it stopped on (`pellets`), and a last line
  (`{"over": true, ...}`) with how many lines were written, how many dropped and what they cost, which the world's
  result.json comes after (`Episode.save`). A match's line has both robots (`robots`), each side's running facts and its
  robot's own (`sides`), and its commands each name their side; a lone solver's keeps its `robot`, `scripted` and facts
  at the top, as before.

An episode on the wall clock (its own clock, or a robot of its plant on the real-time host: `Log.by_the_world`) has its
lines go through a pipe, not blocking, to a `cat` of their own, started before the
boot: a single writer retains the unwritten tail of one line. If that tail cannot drain by the next sample, the
new sample is dropped and counted. The world's thread never waits on a disk. A run on the simulated clock writes the file itself. None of this
can break an episode: whatever fails here costs the record its poses, and nothing else.

The robot's senses (senses.py) are written the same way, by a `Log` of their own on the same sinks (`open_sink`).
"""

from __future__ import annotations

import enum
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from itertools import count, islice
from pathlib import Path

from ..core.requests import Close, Command, Item, Report
from ..hosts import machine
from ..moves import no_move
from . import world

POSES, SCENE, GEOMETRY = "poses.jsonl", "scene.json", "geometry.npz"
# Of the world's record, not moved aside with a failed boot's files (`boot-1`): the next boot's are the same
KEPT_ACROSS_BOOTS = (SCENE, GEOMETRY)
LINE_DT = 0.05  # simulated seconds between lines, at least
PIPE_BUF = 4096  # what a pipe takes whole (POSIX: at least 512; Linux, the one wall-clock host, 4096)
CAMERA_KEYS = ("width", "height", "fovy", "samples", "quality")  # of a robot's camera, as scene.json keeps it
LAST_COMMANDS = 6  # a line's new commands, at most
COMMAND_CHARS = 100  # of a command's text
LAST_LINE_S = 1.0  # for room in the pipe for the last line
CAT_WAIT_S = 2.0  # for the `cat` to empty the pipe and end, before it is killed


def boot_files(folder: Path) -> set[Path]:
    """Everything in a trial's `folder` now, at any depth, but what an earlier failed boot left (`boot-<n>`): what a
    boot found there, which `keep_failed_boot` leaves."""
    folder = Path(folder)
    return {p for p in folder.rglob("*") if not p.relative_to(folder).parts[0].startswith("boot-")}


def keep_failed_boot(folder: Path, before: set[Path]) -> Path:
    """What a failed boot made in `folder`, moved for the next boot's to the first `boot-<n>` there isn't yet (a void
    run is made again in the same folder, and each of its tries may fail a boot), each at its place under it: all but
    what was there `before` (`boot_files`), a folder that was there kept and what is new in it moved, and the world's
    record kept with its KEPT_ACROSS_BOOTS. On Linux a container's root owns the directories it made, and only a
    directory's owner may give it a new parent (rename(2)'s EACCES), so one of those takes a new name where it is,
    `boot-<n>-<name>`."""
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
    """A pipe to a `cat` into the file (the module's text)."""

    def __init__(self, path: Path):
        with open(path, "wb") as out:
            self.proc = subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=out, stderr=subprocess.DEVNULL)
        self.fd = self.proc.stdin.fileno()
        os.set_blocking(self.fd, False)
        self.pending = memoryview(b"")

    def _drain(self) -> None:
        # A nonblocking write above PIPE_BUF can succeed with a short count.
        # There is only one producer. Never interleave a new row with this tail.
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
        """Drain in order after the clock stops. Never certify an unfinished file."""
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


def recorded(plant, case, out_dir: Path | None) -> bool:
    """Whether an episode leaves its poses: it has a run folder, it runs on MuJoCo, and its world has a render scene
    (a Blender `layout` or a zero-Blender `place`), whose scene and meshes scene.json and geometry.npz describe."""
    from ..core.world import WorldMap

    extra = WorldMap.load(case.world).extra
    return (out_dir is not None and getattr(plant, "engine", None) == "mujoco" and case.engine == "mujoco"
            and ("layout" in extra or "place" in extra))


def open_sink(path: Path, on_wall_clock: bool) -> _Pipe | _Direct:
    """Where a log's lines go (the module's text): a pipe to a `cat` on the wall clock, the file itself otherwise."""
    return (_Pipe if on_wall_clock and machine.host().posix else _Direct)(path)


def write_whole(path: Path, data: dict) -> None:
    """A file a reader finds whole: written beside it, then put in its place."""
    path.with_suffix(".tmp").write_text(json.dumps(data), encoding="utf-8")
    os.replace(path.with_suffix(".tmp"), path)


class Shut(enum.Enum):
    """A log that writes nothing (`Log`)."""

    UNOPENED = "unopened"
    FAILED = "failed"
    FINISHED = "finished"
    ABANDONED = "abandoned"


@dataclass(frozen=True)
class Open:
    """A log writing its lines to its sink (`open_sink`)."""

    sink: _Pipe | _Direct


def _kind(state: Shut | Open) -> Shut | type[Open]:
    return Open if isinstance(state, Open) else state


_NEXT: dict[Shut | type[Open], frozenset] = {Shut.UNOPENED: frozenset({Open, Shut.FAILED}),
                                             Open: frozenset({Shut.FAILED, Shut.FINISHED, Shut.ABANDONED}),
                                             Shut.FAILED: frozenset(), Shut.FINISHED: frozenset(),
                                             Shut.ABANDONED: frozenset()}


def _shut(sink: _Pipe | _Direct, what: str) -> None:
    """A sink closed with no last line, so that its file says its log did not end."""
    try:
        sink.close(b"")
    except Exception as e:  # noqa: BLE001 (as in `Log.line`: the record is for people)
        print(f"the {what} of this run did not close: {e!r}", file=sys.stderr, flush=True)


class Log:
    """A line at most every `dt` of the episode's clock, after a tick, through a sink (`open_sink`), each timed; a last
    line with how many were written, how many dropped and what they cost. A line longer than `max_line` is dropped and
    counted. Whatever fails costs the record this log (`what`), never the episode.

    Its `state`: unopened until the plant's scene is built and the log opens its sink (`begin`: open), which it writes
    to until the episode's files are being saved (`finish`: finished, its last line written). Whatever fails first, the
    opening, a line or the last line, leaves it failed, said once on stderr, a sink it had closed with no last line;
    an episode that ends with its files not saved (it raised: `abandon`) leaves it abandoned, its sink closed the same
    way. No log writes again once failed, finished or abandoned. A log with nothing to write (a robot with no streams to
    sense) stays unopened."""

    dt: float
    what: str
    max_line: int | None = None

    def __init__(self, on_wall_clock: bool):
        self.on_wall_clock = on_wall_clock
        self.state: Shut | Open = Shut.UNOPENED
        self.failed: str | None = None  # what went wrong, once failed: the result names it (`Episode.save`)
        self.lines = self.dropped = 0
        self.total_s = self.worst_s = 0.0
        self.next_t = 0.0

    def _line(self, ep) -> bytes:
        raise NotImplementedError

    def by_the_world(self, plant) -> None:
        """Once the plant's scene is built: the log is on the wall clock too when a robot of the plant's is (the
        real-time host's kits, `on_wall_clock`), whatever the episode's clock says. An in-process agent's episode is
        `fast` (rtb/core/runner.py) while such a robot's kit paces the world, and a write to the file then held the
        world's thread 212 to 239 ms in 6 of 14 Microduck matches (23 November 2026): `world_late`, the match void."""
        robots = getattr(plant, "adapters", None) or {}
        self.on_wall_clock = self.on_wall_clock or any(getattr(r, "on_wall_clock", False) for r in robots.values())

    def _to(self, new: Shut | Open) -> None:
        if _kind(new) not in _NEXT[_kind(self.state)]:
            raise no_move(f"{type(self).__name__} of the {self.what} log", self.state, new)
        self.state = new

    def _failed(self, said: str) -> None:
        print(said, file=sys.stderr, flush=True)
        self._to(Shut.FAILED)
        self.failed = said

    def line(self, ep) -> None:
        """After a tick, on the episode's loop."""
        state = self.state
        if ep.t + 1e-9 < self.next_t or not isinstance(state, Open):
            return
        a = time.perf_counter()
        self.next_t = ep.t + self.dt
        try:
            data = self._line(ep)
            written = (self.max_line is None or len(data) <= self.max_line) and state.sink.write(data)
            self.lines += written
            self.dropped += not written
        except Exception as e:  # noqa: BLE001 (the record is for people: the episode runs on without it)
            self._failed(f"no more {self.what} for this run: {e!r}")
            _shut(state.sink, self.what)
        spent = time.perf_counter() - a
        self.total_s += spent
        self.worst_s = max(self.worst_s, spent)

    def finish(self) -> None:
        """The episode is over: the last line, which says so, and how many lines there were at what cost."""
        state = self.state
        if not isinstance(state, Open):
            return
        last = {"over": True, "lines": self.lines, "dropped": self.dropped, "total_s": round(self.total_s, 4),
                "worst_ms": round(1e3 * self.worst_s, 2)}
        try:
            state.sink.close((json.dumps(last) + "\n").encode("utf-8"))
        except Exception as e:  # noqa: BLE001 (as in `line`: the episode has its result)
            self._failed(f"the {self.what} of this run have no end: {e!r}")
            return
        if self.dropped:
            self.failed = f"dropped {self.dropped} of {self.lines + self.dropped} samples"
        self._to(Shut.FINISHED)

    def abandon(self) -> None:
        """The episode is over and its files were not saved (it raised, `Episode.close`): no last line."""
        state = self.state
        if not isinstance(state, Open):
            return
        self._to(Shut.ABANDONED)
        _shut(state.sink, self.what)


def pose_log(plant, case, seed: int, limit_s: float, out_dir: Path | None, label: str, clock: str) -> PoseLog | None:
    """The episode's pose log in the `world/` of the trial's folder `out_dir`, or None: it leaves no poses
    (`recorded`)."""
    if not recorded(plant, case, out_dir):
        return None
    return PoseLog(plant, seed, limit_s, world(Path(out_dir)), label, on_wall_clock=clock != "fast")


class PoseLog(Log):
    dt, what = LINE_DT, "poses"

    def __init__(self, plant, seed: int, limit_s: float, out_dir: Path, label: str, on_wall_clock: bool):
        super().__init__(on_wall_clock)
        self.plant, self.seed, self.limit_s, self.out_dir, self.label = plant, seed, limit_s, out_dir, label
        self.sent = 0  # the commands already in a line
        plant.add_spectator(self.begin)

    def begin(self, case, seed: int) -> None:
        """The plant's scene is built, its robot not started (`MujocoPlant.reset`)."""
        try:
            self.case = case
            self.by_the_world(self.plant)
            self._write_scene(case, seed)
            sink = open_sink(self.out_dir / POSES, self.on_wall_clock)
        except Exception as e:  # noqa: BLE001 (the record is for people: the episode runs on without it)
            self._failed(f"no poses for this run: {e!r}")
            return
        self._to(Open(sink))

    def _write_scene(self, case, seed: int) -> None:
        import numpy as np

        from ..core.checks import regions_in
        from ..mujoco.camera import hidden_models
        from ..mujoco.geoms import static_plan

        p = self.plant
        self.out_dir.mkdir(parents=True, exist_ok=True)
        drawn = p.record_geometry(self.out_dir / GEOMETRY)
        self.bodies = np.array(drawn.pop("ids"), dtype=int)
        cfg = p.cam_cfg
        self.has_camera = cfg is not None
        self.match = case.is_multi_robot
        lone = {} if self.match else {"flyer": "base.flight" in p.body("robot").capabilities,
                                      "radius": float(p.body("robot").radius)}
        scene = {"case": case.model_dump(mode="json"), "seed": seed, "label": self.label, "limit_s": self.limit_s,
                 "wall_clock": self.on_wall_clock, "goal_regions": sorted(set(regions_in(case.success))),
                 "hidden": hidden_models(next(iter(p.adapters.values())).world, seed),
                 "movers": [{"name": mv.name, "kind": mv.kind, "radius": float(mv.radius), "colour": mv.spec.colour,
                             "character": mv.spec.character} for mv in p.movers],
                 "camera": ({**{k: cfg[k] for k in CAMERA_KEYS if k in cfg},
                             **({"lens": cfg["lens"]} if "lens" in cfg else {})} if cfg is not None else None),
                 **lone,
                 "scripted": [{"name": r.entity, "radius": float(p.body(r.entity).radius)} for r in case.scripted],
                 **drawn,
                 # each robot (solver or scripted), and whose each body of the
                 # lines' `bodies` is, in their order: a robot's entity, an attachment's (`a/balloon`) or an object's
                 "robots": {e: {"flyer": "base.flight" in r.capabilities, "radius": float(r.radius),
                                "attachments": {n: float(r.ATTACHMENTS[n].radius) for n in r.attachments}}
                            for e, r in p.adapters.items()},
                 "bodies_of": _bodies_of(p, self.bodies),
                 "plan": static_plan(p.model, p.data)}
        write_whole(self.out_dir / SCENE, scene)

    def _line(self, ep) -> bytes:
        import numpy as np

        from ..core.checks.reach import holds

        p, d = self.plant, self.plant.data
        fresh = ep.recorder.log[self.sent:]
        self.sent += len(fresh)
        row = {"t": round(float(ep.t), 3),
               "bodies": np.concatenate((d.xpos[self.bodies], d.xquat[self.bodies]), axis=1).round(4).tolist(),
               "movers": [[round(float(mv.pos[0]), 3), round(float(mv.pos[1]), 3), round(float(mv.yaw), 3)]
                          for mv in p.movers]}
        state = ep.state
        if self.match:  # scripted robots have poses but never a player or referee
            row["robots"] = {e: _where(body) for e, body in p.adapters.items()}
            row["sides"] = {e: {**_running(side), "facts": _facts(state, e)} for e, side in ep.sides.items()}
        else:
            row |= {"robot": _where(p.body("robot")),
                    "scripted": [_where(p.body(r.entity)) for r in self.case.scripted], **_running(ep.solver)}
        if self.has_camera:
            row["camera"] = [round(v, 4) for v in p.eyes["robot"].pose()]
        pellets = getattr(p, "pellets", None)
        shots = pellets.drawn(float(d.time)) if pellets is not None else None
        if shots and (shots["streaks"] or shots["marks"]):
            row["shots"] = shots
        if fresh:  # a match's name their side's robot
            row["commands"] = [[e.t, e.ok, _text(e.item)[:COMMAND_CHARS], *[e.robot] * self.match]
                               for e in fresh[-LAST_COMMANDS:]]
        if not self.match and not ep.solver.commands_logged:  # the product's wire carries them to the robot itself
            row["unlogged"] = True
        # what touched what at this tick (the truth's entity pairs, and each robot against the world), what holds each
        # loose object (`held`), and each pellet kept, with its shooter (pellets.py's `flying`)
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
        if pellets is not None and pellets.flights:
            row["pellets"] = pellets.flying()
        return (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")


def _running(side) -> dict:
    """A side's referee's running facts: when its goal first held, the parts done, its progress (to the four decimals a
    result keeps, so that a run short of done never reads as done), and its safety's counts (contacts, near misses,
    bumps, falls)."""
    ref = side.referee
    safety = ref.safety
    return {"success_t": ref.success_t, "done": ref.parts(ref.done)[0], "progress": round(float(ref.progress()), 4),
            "safety": [len(safety.contacts), len(safety.near_misses), len(safety.static_bumps), len(safety.falls)]}


# the line has them already (its pose, `touching`, pellets), or they hold for the whole episode (where the plant set a
# ground body down: rtb/core/safety.py's DROP_M)
FACTS_LEFT_OUT = ("yaw", "up_z", "struck", "touching_static", "set_down_z")


def _facts(state, entity: str) -> dict:
    """A match side's robot's own facts at this tick (the plant's `_facts`: fallen, its motors stopped, the pad it is
    on, its launcher's rounds and shots), but those the line has already."""
    return {k: v for k, v in state.extra.get("robots", {}).get(entity, {}).items() if k not in FACTS_LEFT_OUT}


def _bodies_of(plant, bodies) -> list[str]:
    """Whose each recorded body is: its robot's entity, its attachment's (`a/balloon`), its loose object's name, or a
    station's body's own (`station/<name>`, rtb/mujoco/stations.py: its board and tray, which a page draws as it draws
    a loose object, at the one pose it keeps)."""
    of = {b: e for e, r in plant.adapters.items() for b in r.view.bodies}
    of |= {b: name for name, (_, b) in plant.attachments.items()}
    of |= {b: name for name, b in plant.object_bodies.items()}
    of |= {b: plant.model.body(b).name for b in getattr(plant, "articulated_moving_bodies", ())}
    of |= {b: plant.model.body(b).name for b in plant.station_bodies}
    return [of[int(b)] for b in bodies]


def _where(body) -> list[float]:
    """A robot on the map: [x, y, z, yaw]."""
    pos, yaw = body.view.pos(), body.view.yaw()
    return [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3), round(float(yaw), 3)]


def _text(item: Item) -> str:
    """What the solver sent, in a few words. It is made on the world's thread, so its cost is bounded, whatever was sent:
    no more arguments than the text's COMMAND_CHARS have room for, each a plain value and short
    (`requests.MAX_TEXT`), and a list or an object, which no kit's command takes, as `...`."""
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
