"""What a trial keeps of its physics: a full MuJoCo state each second (`world/keyframes.mjstate`), from which `rtb fork`
goes on, and the last seconds' contacts and efforts of a trial that failed (`world/physics.bin`)."""

from __future__ import annotations

import gzip
import json
import queue
import struct
import threading
from collections import deque
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

KEYFRAME_MAGIC = b"RTBK1\x00\x00\x00"
KEYFRAME_SPEC = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)


class KeyframeTape:
    """Writes a full state each PERIOD_S, on a thread of its own: a slow disk would hold the step, and make a
    real-time world late. A write that failed ends the tape, and the next call raises it."""

    PERIOD_S = 1.0

    def __init__(self, path: Path, model: mujoco.MjModel):
        self._buf = np.zeros(mujoco.mj_stateSize(model, KEYFRAME_SPEC))
        self._next_t = 0.0
        self._closed = False
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("wb")
        # Header: 8-byte magic + uint32 state_size + uint32 spec_flags
        self._fh.write(KEYFRAME_MAGIC + struct.pack("<II", len(self._buf), KEYFRAME_SPEC))
        self._taken: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()  # None ends the thread
        self._error: OSError | None = None
        self._writer = threading.Thread(target=self._write, name="rtb-keyframes", daemon=True)
        self._writer.start()

    def _write(self) -> None:
        with self._fh:
            while (taken := self._taken.get()) is not None:
                try:
                    self._fh.write(taken)
                    self._fh.flush()
                except OSError as error:
                    self._error = error
                    return

    def capture(self, model: mujoco.MjModel, data: mujoco.MjData, *, force: bool = False) -> None:
        """Takes the state where one is due, or with `force` now."""
        if self._closed:
            raise RuntimeError("the keyframe tape is closed")
        if self._error is not None:
            raise self._error
        t = float(data.time)
        if not force and t + 1e-9 < self._next_t:
            return
        mujoco.mj_getState(model, data, self._buf, KEYFRAME_SPEC)
        self._taken.put(struct.pack("<d", t) + self._buf.tobytes())
        while self._next_t <= t + 1e-9:
            self._next_t += self.PERIOD_S

    def close(self) -> None:
        """May come twice."""
        if self._closed:
            return
        self._closed = True
        self._taken.put(None)
        self._writer.join()
        if self._error is not None:
            raise self._error


def read_keyframes(path: str | Path) -> list[tuple[float, np.ndarray]]:
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:8] != KEYFRAME_MAGIC:
        raise ValueError(f"invalid keyframe file header: {path}")
    row = 1 + struct.unpack_from("<I", data, 8)[0]  # the time, then the state
    rows = np.frombuffer(data, offset=16, count=(len(data) - 16) // (8 * row) * row).reshape(-1, row)
    return [(float(r[0]), r[1:].copy()) for r in rows]


def load_keyframe_at(path: str | Path, target_t: float) -> tuple[float, np.ndarray]:
    """The last checkpoint at or before `target_t`, else the first."""
    frames = read_keyframes(path)
    if not frames:
        raise ValueError(f"keyframe tape {path} has zero snapshots")
    earlier = [f for f in frames if f[0] <= target_t + 1e-6]
    return earlier[-1] if earlier else frames[0]


def restore_keyframe(model: mujoco.MjModel, data: mujoco.MjData, state_vec: np.ndarray) -> None:
    expected = int(mujoco.mj_stateSize(model, KEYFRAME_SPEC))
    if len(state_vec) != expected:
        raise ValueError(f"keyframe state length {len(state_vec)} != model mjSTATE_FULLPHYSICS size {expected}")
    mujoco.mj_setState(model, data, state_vec, KEYFRAME_SPEC)
    mujoco.mj_forward(model, data)


class PhysicsRingBuffer:
    """The last frames at 20 Hz, and up to a second round the first overload. It never writes on the step path."""

    PERIOD_S = 0.05

    def __init__(self, model: mujoco.MjModel, *, capacity: int = 200, motor_probes: dict | None = None):
        self._probes = motor_probes or {}
        self._event: list[dict] = []
        self._limited = [0] * model.nu
        self._next_t = 0.0
        self._ring: deque[dict[str, Any]] = deque(maxlen=capacity)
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
        # Only a scalar joint's reaction is in the motor's own units.
        self._joint_drives = {}
        drives: list[set[str]] = [set() for _ in range(model.nbody)]
        for a, (kind, (joint, _)) in enumerate(zip(model.actuator_trntype, model.actuator_trnid)):
            if (kind == mujoco.mjtTrn.mjTRN_JOINT and model.actuator_gear[a, 0] != 0
                    and int(model.jnt_type[joint]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))):
                self._joint_drives[a] = (model.jnt_dofadr[joint], model.actuator_gear[a, 0])
                drives[model.jnt_bodyid[joint]].add(self._act_names[a])
        # Which motors move each geom: a parent is numbered before its children.
        for body in range(1, model.nbody):
            drives[body].update(drives[model.body_parentid[body]])
        self._geom_drives = {name: drives[body] for name, body in zip(self._geom_names, model.geom_bodyid)}
        self._force_buf = np.zeros(6, dtype=np.float64)

    def sample(self, model: mujoco.MjModel, data: mujoco.MjData, *, force: bool = False) -> None:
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
                # Limits may differ by direction and change with the supply. 0 can mean disabled.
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
            self._next_t += self.PERIOD_S

    def dump(self, path: str | Path) -> Path:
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


class PhysicsTape:
    """Both, for one trial, in its `folder`."""

    def __init__(self, folder: Path, model: mujoco.MjModel, data: mujoco.MjData, motor_probes: dict):
        self._now = model, data
        self._keyframes = KeyframeTape(folder / "keyframes.mjstate", model)
        self._ring, self._dump = PhysicsRingBuffer(model, motor_probes=motor_probes), folder / "physics.bin"
        self.keyframe()
        self._ring.sample(*self._now, force=True)

    def look(self) -> None:
        self._keyframes.capture(*self._now)
        self._ring.sample(*self._now)

    def keyframe(self) -> None:
        self._keyframes.capture(*self._now, force=True)

    def close(self) -> None:
        try:
            self._ring.sample(*self._now, force=True)
            self._ring.dump(self._dump)
        finally:
            self._keyframes.close()


def read_physics_dump(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in gzip.decompress(Path(path).read_bytes()).splitlines()]
