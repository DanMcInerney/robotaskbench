"""What the robot itself was given, in its record's `world/senses/`: `index.json`, its `streams` (each its `name`,
`kind` and `carried_by`, the robot's own endpoint for it) and `cameras`; and `state.jsonl`, a line every SENSES_DT with
each stream's newest value, in the device's own units. The kinds:
- `scan`: a lidar's newest whole ring, `{"t": <its last sample's time>, "mm": [...]}`, 0 for no return. Sample j is at
  `first_deg` + j * `step_deg` (clockwise if `clockwise`) from the +x of its frame, whose `mount` is [x, y, yaw] on the
  base.
- `ranges`: single beams in mm (None: no target), one for each of `names`, with its `mounts` entry (None: up or down).
- `zones`: a multizone ToF's newest frame, `rows` x `cols` mm (None: no target), row by row from the top left.
- `imu`, `joints` and `figures`: numbers by field, whose units are in `fields`."""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import eyes, world
from .poses import PIPE_BUF, Log, open_sink, write_whole

SENSES_DT = 0.2  # of the episode's clock between lines, at least
FOLDER = "senses"
INDEX = f"{FOLDER}/index.json"
STATE = f"{FOLDER}/state.jsonl"


def senses_folder(out_dir: Path, entity: str = "robot") -> Path:
    """`world/senses` for a lone robot, `world/senses/<entity>` for each of several."""
    base = world(out_dir) / FOLDER
    return base if entity == "robot" else base / entity


def sense_log(plant, out_dir: Path | None, clock: str) -> SenseLogs | None:
    if out_dir is None or plant.engine != "mujoco":
        return None
    return SenseLogs(plant, Path(out_dir), on_wall_clock=clock != "fast")


class SenseLog(Log):
    dt, what, max_line = SENSES_DT, "senses", PIPE_BUF

    def __init__(self, plant, out_dir: Path, on_wall_clock: bool, entity: str = "robot"):
        super().__init__(on_wall_clock)
        self.plant, self.trial, self.entity = plant, out_dir, entity
        self.folder = senses_folder(out_dir, entity)
        if entity != "robot":
            self.what = f"senses ({entity})"

    def _open(self, case, seed: int):
        self.adapter = self.plant.adapters[self.entity]
        streams, cameras = self.adapter.senses_index(), self._cameras()
        if not streams and not cameras:
            return None
        self.folder.mkdir(parents=True, exist_ok=True)
        write_whole(self.folder / "index.json", {
            **({"entity": self.entity} if self.entity != "robot" else {}),
            "robot": self.adapter.name, "hz": round(1.0 / SENSES_DT), "streams": streams, "cameras": cameras})
        if not streams:
            return None
        self.by_the_world(self.plant)
        return open_sink(self.folder / "state.jsonl", self.on_wall_clock)

    def _cameras(self) -> list[dict]:
        """Those whose every picture the trial keeps."""
        from ..render.pixels import picture_size

        eye, kept = self.plant.eyes.get(self.entity), self.plant.record_dir
        if eye is None or eye.camera is None or kept is None or not Path(kept).is_relative_to(self.trial):
            return []
        views = [{"name": self.adapter.camera_name, "width": int(eye.cfg["width"]), "height": int(eye.cfg["height"])},
                 *({"name": v["name"], **picture_size(v)} for v in self.adapter.camera_views())]
        frames = eyes(Path(kept), self.entity).relative_to(self.trial)
        return [{**view, "frames": (frames / view["name"]).as_posix()} for view in views]

    def _line(self, ep) -> bytes:
        row = {"t": round(float(ep.t), 3), **self.adapter.senses()}
        return (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")


class SenseLogs:
    """A log for each of the plant's robots."""

    what = "senses"

    def __init__(self, plant, out_dir: Path, on_wall_clock: bool):
        self.plant, self.out_dir, self.on_wall_clock = plant, out_dir, on_wall_clock
        self.logs: list[SenseLog] = []
        plant.add_spectator(self.begin)

    def begin(self, case, seed: int) -> None:
        self.logs = [SenseLog(self.plant, self.out_dir, self.on_wall_clock, entity) for entity in self.plant.adapters]
        for log in self.logs:
            log.begin(case, seed)

    def line(self, ep) -> None:
        for log in self.logs:
            log.line(ep)

    def finish(self) -> None:
        for log in self.logs:
            log.finish()

    def abandon(self) -> None:
        for log in self.logs:
            log.abandon()

    @property
    def failed(self) -> str | None:
        return "; ".join(f"{log.entity}: {log.failed}" for log in self.logs if log.failed is not None) or None


def hits(index: dict, line: dict, pose: list[float]) -> list[tuple[float, float]]:
    """Where a line's scan and ranges met something, (x, y) in the world, from the robot's base pose [x, y, z, yaw]."""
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
