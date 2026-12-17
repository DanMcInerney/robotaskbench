"""A finished trial as one MCAP file, `<trial>.mcap` beside its folder, for a tool of one's own to open (Foxglove opens
it as it is): the trial's poses, the robot's senses, the agent's commands and the referee's running facts, each a topic
on the episode's clock, and its result and `trial.json` as metadata. `rtb dev export TRIAL` writes it, for any trial's
folder, from what the trial left (its `world/`: poses.py, senses.py, the recorder's commands.jsonl; its result and
trial.json), once the trial is over: RTB still draws and streams nothing live (rtb/record/__init__.py). It is written
when asked, not after every trial: a trial's poses as MCAP's messages are 40 to 70 kB a second of the trial, and a run
of many trials has no use for them. The trial's folder is not touched.

The file is MCAP 0 (mcap.dev/spec): chunked, each chunk's messages indexed, uncompressed (the standard library has
neither of MCAP's compressions), with a summary of every schema, channel, chunk and metadata record and the counts,
and written here with no library. Every message is JSON with a JSON Schema, Foxglove's own where one fits, so its
panels draw them (its 3D panel the bodies and the lidar, its image panel the pictures); the rest are RTB's own.

The topics, each message stamped with its simulated time (from 0 at the episode's start):
- `/world` (`foxglove.SceneUpdate`), once at 0: the world's walls and furniture as scene.json draws them lightly, a box
  each (rtb/mujoco/geoms.py's `static_plan`);
- `/tf` (`foxglove.FrameTransforms`): each line of poses.jsonl, every frame a child of `world`: each solver's robot as
  `<entity>` (its base: x, y, z and its heading), each of its bodies as `<entity>/<i>` in scene.json's order
  (`bodies_of`; an attachment or a loose object under its own name), each mover as `mover/<name>`, and the robot's
  camera as `<entity>/camera`, in the optical frame an image panel takes (x right, y down, z forward);
- `/referee` (`rtb.Referee`): its running facts as the line has them, a match's for each side;
- `/senses/<stream>` (`rtb.Senses`): each of senses/state.jsonl's streams, its value in the device's own units as
  senses/index.json names them; a lidar's ring (`scan`) also as `/senses/<stream>/scan` (`foxglove.LaserScan`), in
  metres, in the frame of its mount on the robot's base;
- `/commands` (`rtb.Command`): each row of commands.jsonl, the agent's, at the time it was taken;
- `/camera/<name>` (`foxglove.CompressedImage`): with `frames`, each picture of the robot's cameras the trial kept
  (`eyes/<camera>/index.jsonl`), which are in the trial's folder already and so are left out unless asked for.
"""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import record

MAGIC = b"\x89MCAP0\r\n"
CHUNK_BYTES = 1 << 20  # a chunk is closed once its records pass this
LIBRARY = "rtb"
OP = {"header": 0x01, "footer": 0x02, "schema": 0x03, "channel": 0x04, "message": 0x05, "chunk": 0x06,
      "message_index": 0x07, "chunk_index": 0x08, "statistics": 0x0B, "metadata": 0x0C, "metadata_index": 0x0D,
      "summary_offset": 0x0E, "data_end": 0x0F}

_TIME = {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}}
_VEC = {"type": "object", "properties": {k: {"type": "number"} for k in "xyz"}}
_QUAT = {"type": "object", "properties": {k: {"type": "number"} for k in "xyzw"}}
SCHEMAS = {
    "foxglove.FrameTransforms": {"type": "object", "properties": {"transforms": {"type": "array", "items": {
        "type": "object", "properties": {"timestamp": _TIME, "parent_frame_id": {"type": "string"},
                                         "child_frame_id": {"type": "string"}, "translation": _VEC,
                                         "rotation": _QUAT}}}}},
    "foxglove.LaserScan": {"type": "object", "properties": {
        "timestamp": _TIME, "frame_id": {"type": "string"},
        "pose": {"type": "object", "properties": {"position": _VEC, "orientation": _QUAT}},
        "start_angle": {"type": "number"}, "end_angle": {"type": "number"},
        "ranges": {"type": "array", "items": {"type": "number"}},
        "intensities": {"type": "array", "items": {"type": "number"}}}},
    "foxglove.CompressedImage": {"type": "object", "properties": {
        "timestamp": _TIME, "frame_id": {"type": "string"}, "data": {"type": "string", "contentEncoding": "base64"},
        "format": {"type": "string"}}},
    "foxglove.SceneUpdate": {"type": "object", "properties": {"deletions": {"type": "array"}, "entities": {
        "type": "array", "items": {"type": "object", "properties": {
            "timestamp": _TIME, "frame_id": {"type": "string"}, "id": {"type": "string"},
            "frame_locked": {"type": "boolean"}, "cubes": {"type": "array"}}}}}},
    "rtb.Referee": {"type": "object",
                    "description": "the referee's running facts at this moment (rtb/record/poses.py)"},
    "rtb.Senses": {"type": "object", "description": "one stream's newest value, in the device's own units "
                                                   "(rtb/record/senses.py; the units in the file's metadata)"},
    "rtb.Command": {"type": "object", "description": "one command the agent sent and whether the robot took it"},
}


class NoMcap(Exception):
    """A trial's folder with no poses and no senses to write: what is missing, said."""


# ---------------------------------------------------------------------------------------------------- MCAP's records
def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _map(pairs: dict[str, str]) -> bytes:
    body = b"".join(_str(k) + _str(v) for k, v in pairs.items())
    return struct.pack("<I", len(body)) + body


def _record(op: str, body: bytes) -> bytes:
    return struct.pack("<BQ", OP[op], len(body)) + body


class _Message(NamedTuple):
    topic: str
    schema: str  # its JSON Schema's name in SCHEMAS
    t_ns: int  # its log time, on the episode's clock
    data: dict


def _chunk(f, records: bytes, index: dict[int, list[tuple[int, int]]]) -> tuple[bytes, int, int]:
    """One chunk of message records written at the file's end, each channel's message index after it (`index`: each
    channel's messages' times and offsets in `records`): its chunk index record for the summary, and the span of its
    messages' times."""
    times = [t for entries in index.values() for t, _ in entries]
    start, end, chunk_at = min(times), max(times), f.tell()
    chunk = _record("chunk", struct.pack("<QQQI", start, end, len(records), zlib.crc32(records)) + _str("")
                    + struct.pack("<Q", len(records)) + records)
    f.write(chunk)
    indexes_at, offsets = f.tell(), b""
    for cid, entries in sorted(index.items()):
        offsets += struct.pack("<HQ", cid, f.tell())
        pairs = b"".join(struct.pack("<QQ", t, at) for t, at in sorted(entries))
        f.write(_record("message_index", struct.pack("<HI", cid, len(pairs)) + pairs))
    return (_record("chunk_index", struct.pack("<QQQQ", start, end, chunk_at, len(chunk))
                    + struct.pack("<I", len(offsets)) + offsets + struct.pack("<Q", f.tell() - indexes_at)
                    + _str("") + struct.pack("<QQ", len(records), len(records))), start, end)


def _write(path: Path, messages: Iterable[_Message], channel_metadata: dict[str, dict[str, str]],
           metadata: Iterable[tuple[str, dict[str, str]]]) -> None:
    """MCAP 0, written whole in one call: `messages` in any order of time, chunked as they come, each topic's schema and
    channel (with its `channel_metadata`) written before the chunk that first holds it; then `metadata`, each a record
    of name and text pairs; then the summary (every schema and channel again, the statistics, the metadata and chunk
    indexes) and the footer."""
    schemas: dict[str, int] = {}  # a schema's name: its id
    channels: dict[str, int] = {}  # a topic: its channel's id, from 0 as they come
    counts: list[int] = []  # each channel's messages so far, its next message's sequence number
    defs: dict[str, list[bytes]] = {"schema": [], "channel": []}
    chunks: list[tuple[bytes, int, int]] = []
    with open(path, "wb") as f:
        f.write(MAGIC + _record("header", _str("") + _str(LIBRARY)))
        records, index = bytearray(), {}
        for m in messages:
            if m.topic not in channels:
                if m.schema not in schemas:
                    schemas[m.schema] = len(schemas) + 1
                    data = json.dumps(SCHEMAS[m.schema]).encode("utf-8")
                    defs["schema"].append(_record("schema", struct.pack("<H", schemas[m.schema]) + _str(m.schema)
                                                  + _str("jsonschema") + struct.pack("<I", len(data)) + data))
                    f.write(defs["schema"][-1])
                channels[m.topic] = len(counts)
                counts.append(0)
                defs["channel"].append(_record("channel", struct.pack("<HH", channels[m.topic], schemas[m.schema])
                                               + _str(m.topic) + _str("json")
                                               + _map(channel_metadata.get(m.topic, {}))))
                f.write(defs["channel"][-1])
            cid = channels[m.topic]
            index.setdefault(cid, []).append((m.t_ns, len(records)))
            records += _record("message", struct.pack("<HIQQ", cid, counts[cid], m.t_ns, m.t_ns)
                               + json.dumps(m.data, separators=(",", ":")).encode("utf-8"))
            counts[cid] += 1
            if len(records) >= CHUNK_BYTES:
                chunks.append(_chunk(f, bytes(records), index))
                records, index = bytearray(), {}
        if index:
            chunks.append(_chunk(f, bytes(records), index))
        indexes = []
        for name, pairs in metadata:
            rec = _record("metadata", _str(name) + _map(pairs))
            indexes.append(_record("metadata_index", struct.pack("<QQ", f.tell(), len(rec)) + _str(name)))
            f.write(rec)
        f.write(_record("data_end", struct.pack("<I", 0)))  # 0: the data section's CRC not given
        per = b"".join(struct.pack("<HQ", cid, n) for cid, n in enumerate(counts))
        statistics = _record("statistics", struct.pack(
            "<QHIIIIQQ", sum(counts), len(schemas), len(channels), 0, len(indexes), len(chunks),
            min((start for _, start, _ in chunks), default=0), max((end for _, _, end in chunks), default=0))
            + struct.pack("<I", len(per)) + per)
        summary_at, groups = f.tell(), []
        for op, group in (("schema", defs["schema"]), ("channel", defs["channel"]), ("statistics", [statistics]),
                          ("metadata_index", indexes), ("chunk_index", [c for c, _, _ in chunks])):
            if group:
                groups.append(_record("summary_offset", struct.pack("<BQQ", OP[op], f.tell(), sum(map(len, group)))))
                f.write(b"".join(group))
        offsets_at = f.tell()  # the footer's 0: the summary's CRC not given
        f.write(b"".join(groups) + _record("footer", struct.pack("<QQI", summary_at, offsets_at, 0)) + MAGIC)


# ---------------------------------------------------------------------------------------------------- the run's
def _stamp(t: float) -> dict:
    ns = round(t * 1e9)
    return {"sec": ns // 1_000_000_000, "nsec": ns % 1_000_000_000}


def _quat_of(m: np.ndarray) -> dict:
    """A rotation matrix's unit quaternion, as Foxglove takes it (Shepperd's way: from the largest of its diagonal's
    terms, so a half turn is as exact as any; the recorded matrix, rounded to 4 places, is normalised)."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        k = 2.0 * math.sqrt(tr + 1.0)
        q = (0.25 * k, (m[2, 1] - m[1, 2]) / k, (m[0, 2] - m[2, 0]) / k, (m[1, 0] - m[0, 1]) / k)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        k = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = ((m[2, 1] - m[1, 2]) / k, 0.25 * k, (m[0, 1] + m[1, 0]) / k, (m[0, 2] + m[2, 0]) / k)
    elif m[1, 1] > m[2, 2]:
        k = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = ((m[0, 2] - m[2, 0]) / k, (m[0, 1] + m[1, 0]) / k, 0.25 * k, (m[1, 2] + m[2, 1]) / k)
    else:
        k = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = ((m[1, 0] - m[0, 1]) / k, (m[0, 2] + m[2, 0]) / k, (m[1, 2] + m[2, 1]) / k, 0.25 * k)
    n = math.sqrt(sum(v * v for v in q))
    w, x, y, z = (v / n for v in q)
    return {"x": x, "y": y, "z": z, "w": w}


def _yawed(yaw: float) -> dict:
    return {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}


def _frame(t: float, child: str, xyz, rotation: dict) -> dict:
    return {"timestamp": _stamp(t), "parent_frame_id": "world", "child_frame_id": child,
            "translation": {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}, "rotation": rotation}


# the recorded camera's axes (right, up, backward) to the optical frame's (right, down, ahead)
OPTICAL = np.diag([1.0, -1.0, -1.0])


def _lines(path: Path):
    """Each whole JSON line of a log, but its last (`{"over": true, ...}`) and a line torn by a stopped run."""
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for text in f:
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "t" in row and not row.get("over"):
                yield row


def _transforms(t: float, row: dict, scene: dict, names: dict[int, str]) -> list[dict]:
    out = []
    robots = row["robots"] if "robots" in row else {"robot": row["robot"]} if "robot" in row else {}
    for entity, (x, y, z, yaw) in robots.items():
        out.append(_frame(t, entity, (x, y, z), _yawed(yaw)))
    for i, body in enumerate(row.get("bodies") or []):
        w, qx, qy, qz = body[3:7]
        out.append(_frame(t, names[i], body[:3], {"x": qx, "y": qy, "z": qz, "w": w}))
    for spec, (x, y, yaw) in zip(scene.get("movers") or [], row.get("movers") or []):
        out.append(_frame(t, f"mover/{spec['name']}", (x, y, 0.0), _yawed(yaw)))
    if "camera" in row:
        pose = row["camera"]
        out.append(_frame(t, "robot/camera", pose[:3], _quat_of(np.reshape(pose[3:12], (3, 3)) @ OPTICAL)))
    return out


def _body_names(scene: dict) -> dict[int, str]:
    """`<entity>/<i>` for each recorded body, numbered within its owner from its root (an object's: its name)."""
    seen: dict[str, int] = {}
    names = {}
    for i, owner in enumerate(scene.get("bodies_of") or []):
        k = seen[owner] = seen.get(owner, -1) + 1
        names[i] = f"{owner}/{k}"
    return names


def _scan(t: float, value: dict, spec: dict, frame_id: str = "robot") -> dict:
    step = math.radians(spec["step_deg"]) * (-1 if spec.get("clockwise") else 1)
    first = math.radians(spec["first_deg"])
    mx, my, myaw = spec.get("mount") or (0.0, 0.0, 0.0)
    return {"timestamp": _stamp(t), "frame_id": frame_id,
            "pose": {"position": {"x": mx, "y": my, "z": 0.0}, "orientation": _yawed(myaw)},
            "start_angle": first, "end_angle": first + step * (len(value["mm"]) - 1),
            "ranges": [mm / 1000.0 for mm in value["mm"]], "intensities": []}


def _world(plan: dict) -> dict:
    """The world's static geoms as scene.json's plan draws them lightly (rtb/mujoco/geoms.py's `static_plan`), each a
    cube in the `world` frame: its footprint's centre, sides and turn, its bottom and its top, and its colour."""
    colours = [(int(c[1:3], 16) / 255, int(c[3:5], 16) / 255, int(c[5:7], 16) / 255,
                int(c[7:9], 16) / 255 if len(c) > 7 else 1.0) for c in plan.get("colours") or []]
    cubes = []
    for cx, cy, hx, hy, yaw, z0, z1, colour in plan.get("boxes") or []:
        r, g, b, a = colours[colour] if colour < len(colours) else (0.6, 0.6, 0.6, 1.0)
        cubes.append({"pose": {"position": {"x": cx, "y": cy, "z": (z0 + z1) / 2}, "orientation": _yawed(yaw)},
                      "size": {"x": 2 * hx, "y": 2 * hy, "z": max(z1 - z0, 0.001)},
                      "color": {"r": r, "g": g, "b": b, "a": a}})
    return {"deletions": [], "entities": [{"timestamp": _stamp(0.0), "frame_id": "world", "id": "world",
                                           "lifetime": {"sec": 0, "nsec": 0}, "frame_locked": False, "metadata": [],
                                           "arrows": [], "cubes": cubes, "spheres": [], "cylinders": [], "lines": [],
                                           "triangles": [], "texts": [], "models": []}]}


def _sense_sources(world: Path) -> list[tuple[str | None, Path, dict]]:
    """Every senses folder present under `world/senses`: `[(None, world/senses, index)]` for a lone robot, or
    `[(entity, world/senses/entity, index), ...]` for multi-robot trials."""
    root = world / "senses"
    if not root.is_dir():
        return []
    if (root / "state.jsonl").exists() or (root / "index.json").exists():
        idx = json.loads((root / "index.json").read_text(encoding="utf-8")) if (root / "index.json").exists() else {}
        return [(None, root, idx)]
    out = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if (sub / "state.jsonl").exists() or (sub / "index.json").exists():
            idx = json.loads((sub / "index.json").read_text(encoding="utf-8")) if (sub / "index.json").exists() else {}
            out.append((sub.name, sub, idx))
    return out


def _messages(run: Path, scene: dict, sources: list[tuple[str | None, Path, dict]], frames: bool) -> Iterator[_Message]:
    """The trial's messages, read from its files as they are written: the world, then each pose line's frames and
    referee's facts, each senses line's streams (per entity in multi-robot trials), the commands, and with `frames` the
    cameras' pictures."""
    world = record.world(run)
    names = _body_names(scene)
    if scene.get("plan"):
        yield _Message("/world", "foxglove.SceneUpdate", 0, _world(scene["plan"]))
    for row in _lines(world / "poses.jsonl"):
        t = float(row["t"])
        yield _Message("/tf", "foxglove.FrameTransforms", round(t * 1e9),
                       {"transforms": _transforms(t, row, scene, names)})
        yield _Message("/referee", "rtb.Referee", round(t * 1e9),
                       row["sides"] if "sides" in row else {k: row[k] for k in ("success_t", "done", "progress",
                                                                                "safety") if k in row})
    for entity, folder, index in sources:
        prefix = f"/senses/{entity}" if entity else "/senses"
        scans = {s["name"]: s for s in index.get("streams") or [] if s.get("kind") == "scan"}
        for row in _lines(folder / "state.jsonl"):
            t = float(row["t"])
            for name, value in row.items():
                if name == "t":
                    continue
                yield _Message(f"{prefix}/{name}", "rtb.Senses", round(t * 1e9), {"t": t, "value": value})
                if name in scans and isinstance(value, dict) and value.get("mm"):
                    yield _Message(f"{prefix}/{name}/scan", "foxglove.LaserScan", round(t * 1e9),
                                   _scan(t, value, scans[name], frame_id=entity or "robot"))
    for row in _lines(world / "commands.jsonl"):
        yield _Message("/commands", "rtb.Command", round(float(row["t"]) * 1e9), row)
    for entity, _, index in sources if frames else []:
        cam_prefix = f"/camera/{entity}" if entity else "/camera"
        frame_id = f"{entity}/camera" if entity else "robot/camera"
        for cam in index.get("cameras") or []:
            folder = run / cam["frames"]
            for row in _lines(folder / "index.jsonl"):
                picture = folder / row["file"]
                if picture.exists():
                    yield _Message(f"{cam_prefix}/{cam['name']}", "foxglove.CompressedImage",
                                   round(float(row["t"]) * 1e9),
                                   {"timestamp": _stamp(float(row["t"])), "frame_id": frame_id,
                                    "data": base64.b64encode(picture.read_bytes()).decode("ascii"),
                                    "format": picture.suffix.lstrip(".").replace("jpg", "jpeg")})


def export_of(run: Path) -> Path:
    """Where the trial in `run` is written as MCAP: beside its folder, `<trial>.mcap`."""
    run = Path(run).resolve()
    return run.parent / f"{run.name}.mcap"


def write_mcap(run: Path, frames: bool = False, *, out: Path | None = None) -> Path:
    """Write the trial as MCAP at `out` (default: beside its folder via `export_of`); raises `NoMcap` if neither poses
    nor senses exist. `frames`: include recorded camera pictures too."""
    run = Path(run).resolve()
    world = record.world(run)
    sources = _sense_sources(world)
    has_senses = any((folder / "state.jsonl").exists() for _, folder, _ in sources)
    if not (world / "poses.jsonl").exists() and not has_senses:
        raise NoMcap(f"{run} has no {record.WORLD}/poses.jsonl and no {record.WORLD}/senses/state.jsonl: a MuJoCo "
                     "episode with a trial's folder writes them (rtb/record/poses.py, senses.py)")
    scene = json.loads((world / "scene.json").read_text(encoding="utf-8")) if (world / "scene.json").exists() else {}
    streams = {}
    for entity, _, index in sources:
        prefix = f"/senses/{entity}" if entity else "/senses"
        for s in index.get("streams") or []:
            streams[f"{prefix}/{s['name']}"] = {"kind": str(s.get("kind", "")),
                                                **{k: str(v) for k, v in (s.get("fields") or {}).items()}}
    result = run / record.RESULT if (run / record.RESULT).exists() else world / record.RESULT
    target = Path(out).resolve() if out is not None else export_of(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.part")
    try:
        _write(part, _messages(run, scene, sources, frames), streams,
               [(name, {"json": path.read_text(encoding="utf-8")})
                for name, path in (("result", result), ("trial", run / record.TRIAL)) if path.exists()])
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(target)
    return target
