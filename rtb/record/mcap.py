"""`rtb dev export TRIAL`: a finished trial as one MCAP file (mcap.dev/spec), for Foxglove or any other tool: MCAP 0,
chunked, indexed and uncompressed, written here without a library. Every message is JSON, in Foxglove's own schema where
one fits, on the episode's clock:
- `/world`: walls and furniture, once;
- `/tf`: each robot's base as `<entity>`, its bodies as `<entity>/<i>` in scene.json's order, movers as `mover/<name>`,
  and `<entity>/camera` in the optical frame (x right, y down, z forward);
- `/referee`: its running facts; `/commands`: each at the time it was taken;
- `/senses/<stream>`, in the device's own units; a lidar's also as `.../scan`, in metres;
- `/camera/<name>`, only with `frames`: the trial's folder has them already."""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

from .. import record
from .pictures import pictures
from .reader import read_json, read_log
from .senses import FOLDER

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


class NoMcap(ValueError):
    """A trial's folder with no poses and no senses."""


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
    schema: str  # in SCHEMAS
    t_ns: int  # on the episode's clock
    data: dict


def _chunk(f, records: bytes, index: dict[int, list[tuple[int, int]]]) -> tuple[bytes, int, int]:
    """Writes one chunk, and each channel's message index after it (`index`: times and offsets in `records`): its chunk
    index record, and its messages' first and last times."""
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
    """Each topic's schema and channel come before the chunk that first holds it, and the summary repeats them."""
    schemas: dict[str, int] = {}  # by name: its id
    channels: dict[str, int] = {}  # by topic: its channel's id
    counts: list[int] = []  # each channel's messages so far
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
        f.write(_record("data_end", struct.pack("<I", 0)))  # 0: no CRC of the data section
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
        offsets_at = f.tell()  # the footer's 0: no CRC of the summary
        f.write(b"".join(groups) + _record("footer", struct.pack("<QQI", summary_at, offsets_at, 0)) + MAGIC)


def _stamp(t: float) -> dict:
    ns = round(t * 1e9)
    return {"sec": ns // 1_000_000_000, "nsec": ns % 1_000_000_000}


def _quat_of(m: np.ndarray) -> dict:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, m.ravel())
    return dict(zip("wxyz", q.tolist()))


def _yawed(yaw: float) -> dict:
    return {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}


def _frame(t: float, child: str, xyz, rotation: dict) -> dict:
    return {"timestamp": _stamp(t), "parent_frame_id": "world", "child_frame_id": child,
            "translation": {"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2])}, "rotation": rotation}


# from the recorded camera's axes (right, up, backward) to the optical frame's (right, down, ahead)
OPTICAL = np.diag([1.0, -1.0, -1.0])


def _transforms(t: float, row: dict, scene: dict, names: dict[int, str]) -> list[dict]:
    out = []
    for entity, (x, y, z, yaw) in (row["robots"] if "robots" in row else {"robot": row["robot"]}).items():
        out.append(_frame(t, entity, (x, y, z), _yawed(yaw)))
    for i, body in enumerate(row["bodies"]):
        w, qx, qy, qz = body[3:7]
        out.append(_frame(t, names[i], body[:3], {"x": qx, "y": qy, "z": qz, "w": w}))
    for spec, (x, y, yaw) in zip(scene["movers"], row["movers"]):
        out.append(_frame(t, f"mover/{spec['name']}", (x, y, 0.0), _yawed(yaw)))
    if "camera" in row:
        pose = row["camera"]
        out.append(_frame(t, "robot/camera", pose[:3], _quat_of(np.reshape(pose[3:12], (3, 3)) @ OPTICAL)))
    return out


def _body_names(scene: dict) -> dict[int, str]:
    """`<entity>/<i>` for each recorded body, numbered from its owner's root; an object's is its name."""
    seen: dict[str, int] = {}
    names = {}
    for i, owner in enumerate(scene["bodies_of"]):
        k = seen[owner] = seen.get(owner, -1) + 1
        names[i] = f"{owner}/{k}"
    return names


def _scan(t: float, value: dict, spec: dict, frame_id: str) -> dict:
    step = math.radians(spec["step_deg"]) * (-1 if spec["clockwise"] else 1)
    first = math.radians(spec["first_deg"])
    mx, my, myaw = spec["mount"]
    return {"timestamp": _stamp(t), "frame_id": frame_id,
            "pose": {"position": {"x": mx, "y": my, "z": 0.0}, "orientation": _yawed(myaw)},
            "start_angle": first, "end_angle": first + step * (len(value["mm"]) - 1),
            "ranges": [mm / 1000.0 for mm in value["mm"]], "intensities": []}


def _world(plan: dict) -> dict:
    colours = [(int(c[1:3], 16) / 255, int(c[3:5], 16) / 255, int(c[5:7], 16) / 255,
                int(c[7:9], 16) / 255 if len(c) > 7 else 1.0) for c in plan["colours"]]
    cubes = []
    for cx, cy, hx, hy, yaw, z0, z1, colour in plan["boxes"]:
        r, g, b, a = colours[colour]
        cubes.append({"pose": {"position": {"x": cx, "y": cy, "z": (z0 + z1) / 2}, "orientation": _yawed(yaw)},
                      "size": {"x": 2 * hx, "y": 2 * hy, "z": max(z1 - z0, 0.001)},
                      "color": {"r": r, "g": g, "b": b, "a": a}})
    return {"deletions": [], "entities": [{"timestamp": _stamp(0.0), "frame_id": "world", "id": "world",
                                           "lifetime": {"sec": 0, "nsec": 0}, "frame_locked": False, "metadata": [],
                                           "arrows": [], "cubes": cubes, "spheres": [], "cylinders": [], "lines": [],
                                           "triangles": [], "texts": [], "models": []}]}


def _messages(run: Path, senses: dict[str, tuple[Path, dict]], frames: bool) -> Iterator[_Message]:
    """`senses`: by entity, where each robot's senses are and their index."""
    world = record.world(run)
    poses = read_log(world / "poses.jsonl")
    if poses:
        scene = read_json(world / "scene.json")
        names = _body_names(scene)
        yield _Message("/world", "foxglove.SceneUpdate", 0, _world(scene["plan"]))
    for row in poses:
        t = float(row["t"])
        yield _Message("/tf", "foxglove.FrameTransforms", round(t * 1e9),
                       {"transforms": _transforms(t, row, scene, names)})
        yield _Message("/referee", "rtb.Referee", round(t * 1e9),
                       row["sides"] if "sides" in row else {k: row[k] for k in ("success_t", "done", "progress",
                                                                                "safety")})
    for entity, (folder, index) in senses.items():
        scans = {s["name"]: s for s in index["streams"] if s["kind"] == "scan"}
        for row in read_log(folder / "state.jsonl"):
            t = float(row["t"])
            for name, value in row.items():
                if name == "t":
                    continue
                topic = f"{_under('senses', entity)}/{name}"
                yield _Message(topic, "rtb.Senses", round(t * 1e9), {"t": t, "value": value})
                if name in scans and value and value["mm"]:
                    yield _Message(f"{topic}/scan", "foxglove.LaserScan", round(t * 1e9),
                                   _scan(t, value, scans[name], entity))
    for row in read_log(world / "commands.jsonl"):
        yield _Message("/commands", "rtb.Command", round(float(row["t"]) * 1e9), row)
    for entity, (_, index) in senses.items() if frames else ():
        for cam in index["cameras"]:
            for row in pictures(run / cam["frames"]):
                picture, t = run / cam["frames"] / row["file"], float(row["t"])
                yield _Message(f"{_under('camera', entity)}/{cam['name']}", "foxglove.CompressedImage", round(t * 1e9),
                               {"timestamp": _stamp(t), "frame_id": f"{entity}/camera",
                                "data": base64.b64encode(picture.read_bytes()).decode("ascii"),
                                "format": picture.suffix.lstrip(".").replace("jpg", "jpeg")})


def _under(what: str, entity: str) -> str:
    """A lone robot's topics don't name it."""
    return f"/{what}" if entity == "robot" else f"/{what}/{entity}"


def export_of(run: Path) -> Path:
    run = Path(run).resolve()
    return run.parent / f"{run.name}.mcap"


def write_mcap(run: Path, frames: bool = False, *, out: Path | None = None) -> Path:
    """`frames`: with its cameras' pictures."""
    run = Path(run).resolve()
    world = record.world(run)
    senses = {index.get("entity", "robot"): (file.parent, index) for file in sorted((world / FOLDER).rglob("index.json"))
              if (index := read_json(file)) is not None}
    if not (world / "poses.jsonl").exists() and not any((folder / "state.jsonl").exists() for folder, _ in senses.values()):
        raise NoMcap(f"{run} has no {record.WORLD}/poses.jsonl and no {record.WORLD}/senses/state.jsonl: a MuJoCo "
                     "episode with a trial's folder writes them (rtb/record/poses.py, senses.py)")
    streams = {f"{_under('senses', entity)}/{s['name']}": {"kind": s["kind"], **{k: str(v) for k, v in (s.get("fields") or {}).items()}}
               for entity, (_, index) in senses.items() for s in index["streams"]}
    result = run / record.RESULT if (run / record.RESULT).exists() else world / record.RESULT
    target = Path(out).resolve() if out is not None else export_of(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{target.name}.part")
    try:
        _write(part, _messages(run, senses, frames), streams,
               [(name, {"json": path.read_text(encoding="utf-8")})
                for name, path in (("result", result), ("trial", run / record.TRIAL)) if path.exists()])
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(target)
    return target
