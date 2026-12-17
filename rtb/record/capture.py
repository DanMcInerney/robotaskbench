"""Synchronized physics capture: 1 Hz `mjState` keyframes & failure-triggered physics ring dump (Phase 6.1).

- `KeyframeTape` writes full MuJoCo physics state checkpoints (`mj_getState(..., mjSTATE_FULLPHYSICS)`) at 1 Hz
  to `world/keyframes.mjstate` so `rtb fork <trial>@<t>` can restore exact physics state at any second `t`.
- `PhysicsRingBuffer` keeps a rolling 20 Hz circular buffer of active contacts (geom names, distance, normal
  force), joint velocities, and actuator efforts/saturation ratios, dumping `world/physics.bin` (gzip-compressed
  JSON frames) on episode failure (or always when requested) with negligible runtime overhead.
"""

from __future__ import annotations

import enum
import gzip
import json
import struct
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ..moves import no_move, refused

KEYFRAME_MAGIC = b"RTBK1\x00\x00\x00"  # 8-byte header magic
KEYFRAME_SPEC = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)


class _TapePhase(enum.Enum):
    OPEN = "open"
    CLOSED = "closed"


_TAPE_NEXT = {_TapePhase.OPEN: frozenset({_TapePhase.CLOSED}), _TapePhase.CLOSED: frozenset()}


class KeyframeTape:
    """Writes 1 Hz `mjSTATE_FULLPHYSICS` binary checkpoints into `world/keyframes.mjstate`."""

    def __init__(self, path: str | Path, model: mujoco.MjModel, *, period_s: float = 1.0):
        self.path = Path(path)
        self.period_s = float(period_s)
        self.state_size = int(mujoco.mj_stateSize(model, KEYFRAME_SPEC))
        self._buf = np.zeros(self.state_size, dtype=np.float64)
        self._next_t: float = 0.0
        self.count: int = 0
        self._phase = _TapePhase.OPEN
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("wb")
        # Header: 8-byte magic + uint32 state_size + uint32 spec_flags
        self._fh.write(KEYFRAME_MAGIC)
        self._fh.write(struct.pack("<II", self.state_size, KEYFRAME_SPEC))

    def maybe_capture(self, model: mujoco.MjModel, data: mujoco.MjData, *, force: bool = False) -> bool:
        if self._phase is not _TapePhase.OPEN:
            raise refused("KeyframeTape", "maybe_capture", self._phase)
        t = float(data.time)
        if not force and t + 1e-9 < self._next_t:
            return False
        mujoco.mj_getState(model, data, self._buf, KEYFRAME_SPEC)
        self._fh.write(struct.pack("<d", t))
        self._fh.write(self._buf.tobytes())
        self._fh.flush()
        self.count += 1
        while self._next_t <= t + 1e-9:
            self._next_t += self.period_s
        return True

    def close(self) -> None:
        if self._phase is _TapePhase.CLOSED:
            return
        if _TapePhase.CLOSED not in _TAPE_NEXT[self._phase]:
            raise no_move("KeyframeTape", self._phase, _TapePhase.CLOSED)
        self._phase = _TapePhase.CLOSED
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> KeyframeTape:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def read_keyframes(path: str | Path) -> list[tuple[float, np.ndarray]]:
    """Read all `(sim_time_s, state_vector)` entries from a `world/keyframes.mjstate` file."""
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:8] != KEYFRAME_MAGIC:
        raise ValueError(f"invalid keyframe file header: {path}")
    state_size, _spec = struct.unpack_from("<II", data, 8)
    rec_bytes = 8 + state_size * 8
    out: list[tuple[float, np.ndarray]] = []
    off = 16
    while off + rec_bytes <= len(data):
        (t,) = struct.unpack_from("<d", data, off)
        vec = np.frombuffer(data, dtype=np.float64, count=state_size, offset=off + 8).copy()
        out.append((float(t), vec))
        off += rec_bytes
    return out


def load_keyframe_at(path: str | Path, target_t: float) -> tuple[float, np.ndarray]:
    """Return the `(actual_t, state_vec)` checkpoint closest to (and preferring <=) `target_t`."""
    frames = read_keyframes(path)
    if not frames:
        raise ValueError(f"keyframe tape {path} has zero snapshots")
    earlier = [f for f in frames if f[0] <= target_t + 1e-6]
    return earlier[-1] if earlier else frames[0]


def restore_keyframe(model: mujoco.MjModel, data: mujoco.MjData, state_vec: np.ndarray) -> None:
    """Restore `state_vec` into `(model, data)` via `mj_setState` and recompute derived kinematics/forces."""
    expected = int(mujoco.mj_stateSize(model, KEYFRAME_SPEC))
    if len(state_vec) != expected:
        raise ValueError(f"keyframe state length {len(state_vec)} != model mjSTATE_FULLPHYSICS size {expected}")
    mujoco.mj_setState(model, data, state_vec, KEYFRAME_SPEC)
    mujoco.mj_forward(model, data)


class PhysicsRingBuffer:
    """Private 20 Hz tail plus the first device overload or sustained force limit.

    Pin up to one second around the first event even if it ages out of the tail. Frames
    are immutable once appended. The recorder never writes or compresses on the step path.
    """

    def __init__(self, model: mujoco.MjModel, *, capacity: int = 200, period_s: float = 0.05,
                 motor_probes: dict | None = None):
        self._probes = motor_probes or {}
        self._event: list[dict] = []
        self._limited = [0] * model.nu
        self.period_s = float(period_s)
        self._next_t: float = 0.0
        self._ring: deque[dict[str, Any]] = deque(maxlen=int(capacity))
        self._geom_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            for g in range(model.ngeom)
        ]
        self._act_names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"act_{a}"
            for a in range(model.nu)
        ]
        self._jnt_meta: list[tuple[str, int, int]] = []
        for j in range(model.njnt):
            if int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}"
                self._jnt_meta.append((name, int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])))
        # A scalar joint permits comparing the opposing constraint reaction with motor effort
        # in the same units. No such conversion is assumed for tendons or site transmissions.
        self._joint_drives = {}
        drives: list[set[str]] = [set() for _ in range(model.nbody)]
        for a, (kind, (joint, _)) in enumerate(zip(model.actuator_trntype, model.actuator_trnid)):
            if (kind == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_gear[a, 0] != 0
                    and int(model.jnt_type[joint]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))):
                self._joint_drives[a] = (model.jnt_dofadr[joint], model.actuator_gear[a, 0])
                drives[model.jnt_bodyid[joint]].add(self._act_names[a])
        # A joint can change the separation of two geoms only if it moves one but not both.
        # MuJoCo numbers parents before children. Resolve the tree once, outside the step loop.
        for body in range(1, model.nbody):
            drives[body].update(drives[model.body_parentid[body]])
        self._geom_drives = {name: drives[body] for name, body in zip(self._geom_names, model.geom_bodyid)}
        self._force_buf = np.zeros(6, dtype=np.float64)

    def maybe_sample(self, model: mujoco.MjModel, data: mujoco.MjData, *, force: bool = False) -> None:
        t = float(data.time)
        if not force and t + 1e-9 < self._next_t:
            return
        contacts: list[dict[str, Any]] = []
        for k in range(int(data.ncon)):
            ct = data.contact[k]
            g1 = self._geom_names[int(ct.geom1)]
            g2 = self._geom_names[int(ct.geom2)]
            if g1 == "floor" and g2 == "floor":
                continue
            mujoco.mj_contactForce(model, data, k, self._force_buf)
            fn = float(self._force_buf[0])
            ft = float(np.hypot(self._force_buf[1], self._force_buf[2]))
            contacts.append({
                "g1": g1,
                "g2": g2,
                "dist": round(float(ct.dist), 5),
                "fn": round(fn, 3),
                "ft": round(ft, 3),
                "pos": [round(float(x), 4) for x in ct.pos],
            })

        actuators = {}
        event = None
        for a, aname in enumerate(self._act_names):
            f = float(data.actuator_force[a])
            entry = {"ctrl": round(float(data.ctrl[a]), 4), "force": round(f, 3),
                     "velocity": round(float(data.actuator_velocity[a]), 4)}
            if model.actuator_forcelimited[a]:
                # Respect asymmetric limits and dynamic mode/supply changes. A zero
                # endpoint can mean disabled. An unbounded motor has no known fraction.
                limit = abs(float(model.actuator_forcerange[a, int(f > 0)]))
                entry["limit"] = round(limit, 4)
                if limit:
                    entry["sat"] = round(abs(f) / limit, 4)
            if a in self._joint_drives:
                dof, gear = self._joint_drives[a]
                entry["reaction"] = round(float(data.qfrc_constraint[dof] / gear), 3)
            if a in self._probes:
                entry.update(self._probes[a]())
            self._limited[a] = self._limited[a] + 1 if entry.get("sat", 0) >= 1 else 0
            if entry.get("overload") or self._limited[a] == 3:
                event = {"actuator": aname, "kind": "overload" if entry.get("overload") else "force_limit"}
            actuators[aname] = entry

        joints: dict[str, dict[str, float]] = {}
        for jname, qadr, dadr in self._jnt_meta:
            joints[jname] = {
                "q": round(float(data.qpos[qadr]), 4),
                "qd": round(float(data.qvel[dadr]), 4),
            }

        frame = {
            "t": round(t, 4),
            "contacts": contacts if len(contacts) <= 24 else sorted(contacts, key=lambda c: -c["fn"])[:24],
            "actuators": actuators,
            "joints": joints,
        }
        if event and not self._event:
            frame["trigger"] = event
            self._event.extend(list(self._ring)[-10:])
        if "trigger" in frame or (self._event and len(self._event) < 21):
            self._event.append(frame)
        self._ring.append(frame)
        while self._next_t <= t + 1e-9:
            self._next_t += self.period_s

    def dump(self, path: str | Path) -> Path:
        """Write buffered frames gzip-compressed to `world/physics.bin`."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = [frame for frame in self._event if frame["t"] < self._ring[0]["t"]] if self._ring else []
        frames.extend(self._ring)
        if frames:
            touched = {ct[k] for frame in frames for ct in frame["contacts"] for k in ("g1", "g2")}
            frames[0] = {**frames[0], "geom_drives": {g: sorted(self._geom_drives[g]) for g in sorted(touched)}}
        payload = "".join(json.dumps(frame, separators=(",", ":")) + "\n" for frame in frames)
        out.write_bytes(gzip.compress(payload.encode("utf-8"), compresslevel=4))
        return out


def read_physics_dump(path: str | Path) -> list[dict[str, Any]]:
    """Load frames from a gzipped (or plain JSONL) `world/physics.bin` physics ring dump."""
    p = Path(path)
    raw = p.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        text = gzip.decompress(raw).decode("utf-8", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    return [json.loads(line) for line in text.splitlines() if line.strip()]
