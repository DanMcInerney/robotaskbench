"""What the robot itself was given: the world's copy of its senses, part of the trial's record (rtb/record/__init__.py).

Every MuJoCo episode with a trial's folder writes, always, in its `world/`, whoever is looking and in any world (the
pose log, poses.py, only in one with a render scene):
- once, after the plant's scene is built and before its robot boots (`SenseLog.begin`, a spectator the plant
  was given, `add_spectator`): `senses/index.json`, what the robot has. `streams` are the kit's (`KitAdapter.senses_index`), each
  with its `name`, its `kind` and `carried_by`, the robot's own endpoint for it as its sheet names it, so a reader can
  tell what an agent would read to see the same thing; `cameras` are the robot's cameras whose pictures the trial
  keeps (`frames` is each one's folder in the trial's folder, `eyes/<camera>`, holding `index.jsonl` and its pictures;
  none without a record of them);
- `senses/state.jsonl`: a line every SENSES_DT of the episode's clock, `{"t": ..., "<stream>": <value>, ...}` with
  each stream's newest value (`KitAdapter.senses`), and a last line (`{"over": true, ...}`) with how many lines were
  written, how many dropped and what they cost. A line is at most PIPE_BUF bytes or it is dropped and counted.

Pictures are not copied: a camera's newest is the last row of its `eyes/<camera>/index.jsonl` (rtb/render/camera.py).
A kit with nothing to give has no streams, and its run no state file; with no camera kept either, no index.

The kinds of stream, and their values:
- `scan`: a lidar's newest whole ring, `{"t": <its last sample's time, s>, "mm": [count distances]}`, 0 for no return.
  The index gives `count`, `first_deg` and `step_deg` (sample j is at first + j * step degrees, clockwise if
  `clockwise`, of its frame's +x), `range_mm`, and its frame's `mount`: [x, y, yaw] in the robot's base frame;
- `ranges`: single-beam ranges, a list of mm (None: no target), one for each of the index's `names`, each with its
  `mounts` entry ([x, y, yaw] in the base frame; None for one that looks up or down);
- `zones`: a multizone ToF's newest frame, `rows` x `cols` mm (None: no target), row by row from the top left;
- `imu`, `joints` and `figures`: numbers by field, each field's unit in the index's `fields` (`joints`: a list a field,
  one for each of `names`; the others: a number or a list each).

The values are what the device gave the robot's programs (its registers, its packets), in the device's own units, not
what those programs made of them. `senses()` computes nothing new: no ray-cast, no render, no model call. Its line costs
are in the last line, as the pose log's. Whatever fails here costs the record its senses, and nothing else.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import eyes, world
from .poses import PIPE_BUF, Log, Open, open_sink, write_whole

SENSES_DT = 0.2  # of the episode's clock between lines, at least
FOLDER = "senses"
INDEX = f"{FOLDER}/index.json"
STATE = f"{FOLDER}/state.jsonl"
TAIL_BYTES = 3 * PIPE_BUF  # read from a file's end for its newest whole line: a torn one, a whole one and the last


def senses_folder(out_dir: Path, entity: str = "robot") -> Path:
    """Where `entity`'s senses live inside `out_dir`: `world/senses` for a lone robot, `world/senses/<entity>` for a
    multi-robot trial."""
    base = world(out_dir) / FOLDER
    return base if entity == "robot" else base / entity


def sense_log(plant, out_dir: Path | None, clock: str) -> EntitySenseLogs | None:
    """The episode's senses log: every MuJoCo episode with a trial's folder `out_dir` has one, in its `world/`, in any
    world, for every robot entity in `plant.adapters` (lone robot in `world/senses/`, multi-robot in
    `world/senses/<entity>/`). None without a folder."""
    if out_dir is None or getattr(plant, "engine", None) != "mujoco":
        return None
    return EntitySenseLogs(plant, Path(out_dir), on_wall_clock=clock != "fast")


class SenseLog(Log):
    dt, what, max_line = SENSES_DT, "senses", PIPE_BUF

    def __init__(self, plant, out_dir: Path, on_wall_clock: bool, *, entity: str = "robot", register: bool = True):
        super().__init__(on_wall_clock)
        self.plant, self.trial, self.entity = plant, out_dir, entity
        self.out_dir = world(out_dir)
        self.folder = senses_folder(out_dir, entity)
        if entity != "robot":
            self.what = f"senses ({entity})"
        if register:
            plant.add_spectator(self.begin)

    def _adapter(self):
        adapters = getattr(self.plant, "adapters", None) or {}
        if self.entity in adapters:
            return adapters[self.entity]
        return self.plant.adapter if self.entity == "robot" else None

    def begin(self, case, seed: int) -> None:
        """The plant's scene is built, its robot not started (`MujocoPlant.reset`): the index, and the state file opened
        when the robot has streams."""
        try:
            index = self.index()
            if index is None:
                return
            self.folder.mkdir(parents=True, exist_ok=True)
            write_whole(self.folder / "index.json", index)
            if not index["streams"]:
                return
            self.by_the_world(self.plant)
            sink = open_sink(self.folder / "state.jsonl", self.on_wall_clock)
        except Exception as e:  # noqa: BLE001 (the record is for people: the episode runs on without it)
            self._failed(f"no senses for this run: {e!r}")
            return
        self._to(Open(sink))

    def index(self) -> dict | None:
        adapter = self._adapter()
        if adapter is None:
            return None
        streams, cameras = adapter.senses_index(), self._cameras(adapter)
        if not streams and not cameras:
            return None
        return {**({"entity": self.entity} if self.entity != "robot" else {}),
                "robot": adapter.name, "hz": round(1.0 / SENSES_DT), "streams": streams, "cameras": cameras}

    def _cameras(self, adapter) -> list[dict]:
        """The robot's cameras whose every picture the trial keeps (its `eyes/`, where the plant's `record_dir` is the
        trial's folder), each folder as the trial's folder has it."""
        from ..render.camera import picture_size

        p = self.plant
        if p.record_dir is None:
            return []
        eye = (getattr(p, "eyes", None) or {}).get(self.entity)
        if eye is not None:
            camera, cam_cfg = eye.camera, eye.cfg
        elif self.entity == "robot":
            camera, cam_cfg = getattr(p, "camera", None), getattr(p, "cam_cfg", None)
        else:
            camera, cam_cfg = None, None
        if camera is None or cam_cfg is None:
            return []
        try:
            kept = eyes(Path(p.record_dir), self.entity).relative_to(self.trial)
        except ValueError:
            return []
        out = [{"name": adapter.camera_name, "frames": (kept / adapter.camera_name).as_posix(),
                "width": int(cam_cfg["width"]), "height": int(cam_cfg["height"])}]
        return out + [{"name": v["name"], "frames": (kept / v["name"]).as_posix(), **picture_size(v)}
                      for v in adapter.camera_views()]

    def _line(self, ep) -> bytes:
        row = {"t": round(float(ep.t), 3), **self._adapter().senses()}
        return (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")


class EntitySenseLogs:
    """Per-entity `SenseLog` coordinator for an episode (1 robot or N robots)."""

    what = "senses"

    def __init__(self, plant, out_dir: Path, on_wall_clock: bool):
        self.plant, self.out_dir, self.on_wall_clock = plant, out_dir, on_wall_clock
        self.logs: dict[str, SenseLog] = {}
        plant.add_spectator(self.begin)

    def begin(self, case, seed: int) -> None:
        entities = list((getattr(self.plant, "adapters", None) or {}).keys()) or ["robot"]
        self.logs = {entity: SenseLog(self.plant, self.out_dir, self.on_wall_clock, entity=entity, register=False)
                     for entity in entities}
        for log in self.logs.values():
            log.begin(case, seed)

    def line(self, ep) -> None:
        for log in self.logs.values():
            log.line(ep)

    def finish(self) -> None:
        for log in self.logs.values():
            log.finish()

    def abandon(self) -> None:
        for log in self.logs.values():
            log.abandon()

    @property
    def failed(self) -> str | None:
        errors = [f"{entity}: {log.failed}" for entity, log in self.logs.items() if log.failed is not None]
        return "; ".join(errors) if errors else None


# ------------------------------------------------------------------------------------------------- the readers' side
def newest_line(path: Path) -> dict | None:
    """The newest whole line of a file still being written that has a time ("t"), from its tail: a line not whole yet
    is skipped, and so is the last one (`over`). None while there is none (or no file)."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, 2)
            start = max(0, size - TAIL_BYTES)
            f.seek(start)
            data = f.read()
    except OSError:
        return None
    rows = data.split(b"\n")[:-1]  # each whole line ends in a newline
    if start:
        rows = rows[1:]  # the first may be the end of a line
    for raw in reversed(rows):
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and "t" in row:
            return row
    return None


def hits(index: dict, line: dict, pose: list[float]) -> list[tuple[float, float]]:
    """Where a line's scan and ranges met something, on the map: (x, y) in the world from the robot's base pose
    [x, y, z, yaw] (the pose log's `robot`) and each stream's mount."""
    x, y, yaw = pose[0], pose[1], pose[3]
    c, s = math.cos(yaw), math.sin(yaw)
    out = []

    def from_mount(mount, angle: float, r: float):
        mx, my = x + c * mount[0] - s * mount[1], y + s * mount[0] + c * mount[1]
        a = yaw + mount[2] + angle
        out.append((mx + r * math.cos(a), my + r * math.sin(a)))

    for stream in index["streams"]:
        value = line.get(stream["name"])
        if value is None:
            continue
        if stream["kind"] == "scan":
            sign = -1.0 if stream["clockwise"] else 1.0
            for j, mm in enumerate(value["mm"]):
                if mm:
                    from_mount(stream["mount"], sign * math.radians(stream["first_deg"] + j * stream["step_deg"]),
                               mm / 1000.0)
        elif stream["kind"] == "ranges":
            for mount, mm in zip(stream["mounts"], value):
                if mount is not None and mm is not None:
                    from_mount(mount, 0.0, mm / 1000.0)
    return out
