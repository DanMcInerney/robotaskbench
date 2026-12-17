"""Sim-to-real LAN hardware runner (`--real ROBOT_HOST`, Phase 6.4).

Runs the exact same RTB solver / `Episode` interface against a remote LAN robot endpoint speaking
line-delimited JSON over TCP (`HOST:PORT`), while writing the EXACT same RTB trial record format
(`trial.json`, `result.json`, `world/commands.jsonl`, `world/trace.jsonl`, `world/predicates.jsonl`,
`world/wire.jsonl`) stamped with `real_hardware: true`.
"""

from __future__ import annotations

import json
import math
import socket
import time
from enum import Enum, auto
from pathlib import Path
from typing import Any

import numpy as np

from .. import record
from ..core.agents import Agent
from ..core.case import Case
from ..core.checks import State, entities_in
from ..core.episode import Episode
from ..core.plant import Plant
from ..core.world import WorldMap
from ..exits import Refused
from ..moves import no_move, refused
from ..record.wire_tap import WireTapLogger


class RealPlantPhase(Enum):
    """Explicit lifecycle phase of `RealRobotPlant`."""

    NEW = auto()
    READY = auto()
    CLOSED = auto()


_REAL_PLANT_NEXT: dict[RealPlantPhase, frozenset[RealPlantPhase]] = {
    RealPlantPhase.NEW: frozenset({RealPlantPhase.READY, RealPlantPhase.CLOSED}),
    RealPlantPhase.READY: frozenset({RealPlantPhase.READY, RealPlantPhase.CLOSED}),
    RealPlantPhase.CLOSED: frozenset(),
}


def parse_host_port(endpoint: str, *, default_port: int = 8765) -> tuple[str, int]:
    cleaned = endpoint.strip()
    for scheme in ("tcp://", "real://", "http://", "https://", "udp://", "mavlink://", "zmq://"):
        if cleaned.startswith(scheme):
            if scheme in ("http://", "https://") and ":" not in cleaned[len(scheme):].rstrip("/"):
                default_port = 8080
            elif scheme in ("udp://", "mavlink://") and ":" not in cleaned[len(scheme):].rstrip("/"):
                default_port = 14550
            cleaned = cleaned[len(scheme):]
            break
    cleaned = cleaned.rstrip("/")
    if ":" in cleaned:
        h, p = cleaned.rsplit(":", 1)
        return h, int(p)
    return cleaned, default_port


class RealRobotPlant(Plant):
    """`Plant` adapter talking to a physical/LAN robot over native HTTP REST, MAVLink2 UDP, or TCP JSON-lines,
    writing the unified RTB trial record format (`real_hardware: true`)."""

    engine = "real"
    external_clock = True

    def __init__(self, endpoint: str, *, record_dir: Path | None = None, timeout_s: float = 5.0):
        self.endpoint = endpoint
        self._scheme = endpoint.split("://", 1)[0].lower() if "://" in endpoint else "tcp"
        self.host, self.port = parse_host_port(endpoint)
        self.timeout_s = float(timeout_s)
        self._record_dir = record_dir
        self._wire: WireTapLogger | None = None
        self._t: float = 0.0
        self._t_wall0: float = 0.0
        self._device_t: float | None = None
        self._sample_t: float | None = None
        self._udp_sock: socket.socket | None = None
        self._need_fall = self._need_tilt = False
        self._last_obs: dict[str, Any] = {}
        self._last_state: dict[str, Any] = {}
        self._iface: dict[str, Any] = {"engine": "real", "endpoint": endpoint, "transport": self._scheme}
        self._caps: set[str] = {"base.planar", "arm.ee", "base.flight"}
        self._phase: RealPlantPhase = RealPlantPhase.NEW

    def _to(self, new: RealPlantPhase) -> None:
        if new not in _REAL_PLANT_NEXT[self._phase]:
            raise no_move("RealRobotPlant", self._phase, new)
        self._phase = new

    def _require_ready(self, call: str) -> None:
        if self._phase is not RealPlantPhase.READY:
            raise refused("RealRobotPlant", call, self._phase)

    @property
    def capabilities(self) -> set[str]:
        return set(self._caps)

    def _http_req(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        import urllib.request

        url = f"{self._scheme}://{self.host}:{self.port}{path}"
        raw_tx = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if raw_tx is not None else {}
        if self._wire is not None:
            self._wire.record_frame(self._t, "tx", "real_http", {"method": method, "path": path})
        req = urllib.request.Request(url, data=raw_tx, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        reply = {} if method == "POST" and not raw.strip() else self._decode(raw)
        if self._wire is not None:
            self._wire.record_frame(self._t, "rx", "real_http", {"path": path, "keys": sorted(reply.keys())})
        return reply

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_tx = (json.dumps(payload) + "\n").encode("utf-8")
        if self._wire is not None:
            self._wire.record_frame(self._t, "tx", "real_lan", {"op": payload.get("op"), "keys": sorted(payload.keys())})
        with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as sock:
            sock.settimeout(self.timeout_s)
            sock.sendall(raw_tx)
            buf = b""
            while b"\n" not in buf:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                buf += chunk
        reply = self._decode(buf)
        if self._wire is not None:
            self._wire.record_frame(self._t, "rx", "real_lan", {"ok": reply.get("ok", True), "keys": sorted(reply.keys())})
        return reply

    @staticmethod
    def _decode(raw: str | bytes) -> dict:
        try:
            reply = json.loads(raw)
        except ValueError as exc:
            raise Refused("hardware returned invalid JSON") from exc
        if not isinstance(reply, dict):
            raise Refused("hardware reply must be a JSON object")
        return reply

    def _update_state(self, reply: dict, *, initial: bool = False) -> None:
        """Only a fresh observation can advance a hardware trial. Never carry stale truth forward."""
        if not isinstance(reply, dict):
            raise Refused("invalid hardware reply")
        if reply.get("ok") is False or reply.get("error"):
            reason = reply.get("error") or reply.get("reason")
            raise Refused(f"hardware state unavailable: {reason or 'invalid reply'}")
        http = self._scheme in ("http", "https")
        obs = reply if http else reply.get("obs")
        truth = {} if http else reply.get("truth") or {}
        if not isinstance(obs, dict) or not obs or not isinstance(truth, dict):
            raise Refused("hardware state missing observation")
        pos = truth.get("pos")
        xyz = pos.get("robot") if isinstance(pos, dict) else obs.get("pose")
        if not isinstance(xyz, (list, tuple)) or len(xyz) < 3 or not all(
            type(v) in (int, float) and math.isfinite(v) for v in xyz[:3]
        ):
            raise Refused("hardware state missing a finite robot position for judging")
        # Required telemetry is evidence on every sample, even if the position is fresh.
        if self._need_fall or self._need_tilt:
            extra = truth.get("extra", {})
            robots = extra.get("robots") if isinstance(extra, dict) else None
            facts = robots.get("robot") if isinstance(robots, dict) else None
            if http:
                facts = {k: obs[k] for k in ("fallen", "up_z") if k in obs}
                truth = {"extra": {"robots": {"robot": facts}}}
            if not isinstance(facts, dict):
                raise Refused("hardware state missing required attitude telemetry")
            if self._need_fall and type(facts.get("fallen")) is not bool:
                raise Refused("hardware state missing a measured fallen flag")
            tilt = facts.get("up_z")
            if self._need_tilt and (type(tilt) not in (int, float) or not -1 <= tilt <= 1):
                raise Refused("hardware state missing a measured up_z")
        # A fresh reply can carry a stale observation. Check both device clocks before
        # charging wall time, which advances even when the device has stopped updating.
        reported = reply.get("t", obs.get("t"))
        sample = obs.get("t", reported)
        if "t" in reply or "t" in obs:
            for stamp in (reported, sample):
                if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
                    raise Refused("invalid hardware timestamp")
        if not initial and self._device_t is not None:
            if reported is None or reported <= self._device_t or sample <= self._sample_t:
                raise Refused("hardware timestamp did not advance")
        if initial:
            self._t_wall0 = time.perf_counter()
            self._t = 0.0
        else:
            elapsed = time.perf_counter() - self._t_wall0
            # HTTP state can carry device uptime. TCP's step clock is relative to reset.
            if not http and reported is not None:
                elapsed = max(elapsed, float(reported))
            if elapsed <= self._t:
                raise Refused("hardware clock did not advance")
            self._t = elapsed
        self._device_t, self._sample_t = reported, sample
        self._last_obs = {**obs, "t": self._t}
        self._last_state = dict(truth)

    def reset(self, case: Case, seed: int) -> dict:
        if self._phase is RealPlantPhase.CLOSED:
            raise refused("RealRobotPlant", "reset", self._phase)
        trees = [tree for leg in case.legs() for tree in
                 (leg.success, *(leg.answer or {}).values(), *(m.check for m in leg.milestones))]
        self._need_tilt = any("robot" in entities_in(tree, "upright") for tree in trees)
        self._need_fall = case.realism.falls_fail or any("robot" in entities_in(tree, "parked") for tree in trees)
        self._t = 0.0
        self._t_wall0 = time.perf_counter()
        if self._record_dir is not None and self._wire is None:
            self._wire = WireTapLogger(record.world(self._record_dir) / "wire.jsonl")
        if self._scheme in ("http", "https"):
            self._update_state(self._http_req("GET", "/state"), initial=True)
            self._to(RealPlantPhase.READY)
            return dict(self._last_obs)
        if self._scheme in ("udp", "mavlink"):
            from ..bridges.mavlink_wire import MSG_HEARTBEAT, pack_mavlink2
            import struct

            self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp_sock.settimeout(0.05)
            hb = pack_mavlink2(MSG_HEARTBEAT, struct.pack("<IBBBBB", 0, 6, 8, 0, 0, 3), sysid=255, compid=190)
            self._udp_sock.sendto(hb, (self.host, self.port))
            self._last_obs = {"t": 0.0, "pose": [0.0, 0.0, 0.0, 0.0]}
            self._to(RealPlantPhase.READY)
            return dict(self._last_obs)
        rep = self._rpc({"op": "reset", "case": case.id, "seed": seed})
        self._update_state(rep, initial=True)
        if isinstance(rep.get("interface"), dict):
            self._iface = rep["interface"]
        if isinstance(rep.get("capabilities"), list):
            self._caps = {str(c) for c in rep["capabilities"]}
        self._to(RealPlantPhase.READY)
        return dict(self._last_obs)

    def interface(self) -> dict:
        return dict(self._iface)

    def command(self, cmd: dict, robot: str = "robot") -> dict:
        self._require_ready("command")
        if self._scheme in ("http", "https"):
            verb = cmd.get("verb", "")
            if verb == "move_by_speed":
                return self._http_req("POST", "/cmd_vel", cmd)
            if verb == "drive_ackermann":
                return self._http_req("POST", "/ackermann", cmd)
            if verb == "set_joints":
                return self._http_req("POST", "/joints", {"joints": cmd.get("joints") or {}})
            if verb == "grip":
                return self._http_req("POST", "/gripper", cmd)
            if verb == "land":
                return self._http_req("POST", "/land", {})
            return self._http_req("POST", "/stop", {})
        if self._scheme in ("udp", "mavlink") and self._udp_sock is not None:
            from ..bridges.mavlink_wire import (
                MAV_CMD_NAV_LAND,
                pack_command_long,
                pack_set_position_target_local_ned,
            )

            verb = cmd.get("verb", "")
            if verb == "land":
                pkt = pack_command_long(MAV_CMD_NAV_LAND)
            else:
                pkt = pack_set_position_target_local_ned(
                    vx=float(cmd.get("vx", 0.0)),
                    vy=-float(cmd.get("vy", 0.0)),
                    vz=-float(cmd.get("vz", 0.0)),
                    yaw_rate=-float(cmd.get("yaw_rate", 0.0)),
                )
            self._udp_sock.sendto(pkt, (self.host, self.port))
            return {"ok": True}
        rep = self._rpc({"op": "command", "robot": robot, "cmd": cmd})
        return dict(rep.get("result") or {"ok": bool(rep.get("ok", True))})

    def step(self, dt: float) -> None:
        self._require_ready("step")
        if self._scheme in ("http", "https"):
            time.sleep(max(0.005, min(0.2, float(dt))))
            self._update_state(self._http_req("GET", "/state"))
            return
        if self._scheme in ("udp", "mavlink"):
            time.sleep(max(0.005, min(0.2, float(dt))))
            self._t = time.perf_counter() - self._t_wall0
            self._last_obs["t"] = self._t
            return
        self._update_state(self._rpc({"op": "step", "dt": float(dt)}))

    def observe(self, robot: str = "robot") -> dict:
        self._require_ready("observe")
        return dict(self._last_obs)

    def truth(self) -> State:
        self._require_ready("truth")
        raw_pos = self._last_state.get("pos") or {"robot": self._last_obs["pose"][:3]}
        pos = {k: np.asarray(v[:3], dtype=float) for k, v in raw_pos.items()}
        radius = {k: float(v) for k, v in (self._last_state.get("radius") or {"robot": 0.18}).items()}
        extra = dict(self._last_state.get("extra") or {})
        return State(t=self._t, pos=pos, radius=radius, contacts=set(), engine_contacts=False, extra=extra)

    def close(self) -> None:
        if self._phase is not RealPlantPhase.CLOSED:
            self._to(RealPlantPhase.CLOSED)
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except OSError:
                pass
            self._udp_sock = None
        if self._wire is not None:
            self._wire.close()
            self._wire = None


def run_real_episode(
    endpoint: str,
    case: Case,
    seed: int,
    agent: Agent,
    *,
    out_dir: str | Path,
    control_dt: float = 0.05,
    limit_s: float | None = None,
    time_scale: float | None = None,
) -> dict[str, Any]:
    """Run one episode against `--real ROBOT_HOST`, writing the full unified RTB trial record."""
    from ..core.pairs import require_attempt

    case = case.with_limit(limit_s, time_scale=time_scale)
    require_attempt(case)
    if case.is_multi_robot:
        raise Refused("the hardware runner supports a single robot per endpoint")
    if getattr(agent, "pace", 1.0) != 1.0:
        raise Refused("the hardware runner has no kit pilot to enforce a paced solver's speed limits")
    out = Path(out_dir).resolve()
    plant = RealRobotPlant(endpoint, record_dir=out)
    if plant._scheme in ("udp", "mavlink"):
        raise Refused("this hardware transport has no state feedback for judging")
    if plant._scheme not in ("tcp", "real", "http", "https"):
        raise Refused("the hardware runner requires TCP, HTTP or HTTPS")
    # Reserve the recording before opening a connection. Even a failed reset writes a wire log.
    if (out / record.RESULT).exists() or (out / record.TRIAL).exists():
        raise Refused(f"trial evidence already exists at {out}. Choose a new --out folder.")
    try:
        record.world(out).mkdir(parents=True)
    except FileExistsError as exc:
        raise Refused(f"trial evidence already exists at {out}. Choose a new --out folder.") from exc
    t_wall0 = time.perf_counter()
    try:
        from ..core.runner import _InProcess, drive

        aname = getattr(agent, "name", "real-solver")
        ep = Episode(plant, case, seed, control_dt=control_dt, out_dir=out, label=aname)
        try:
            agent.reset(case, ep.world, ep.solver.obs)
            drive(ep, _InProcess(agent, stop_on_success=True))
            res = ep.result(aname)
            res["real_hardware"] = True
            res["endpoint"] = endpoint
            res["wall_time_s"] = round(time.perf_counter() - t_wall0, 3)
            ep.save(res, out)
        finally:
            ep.close()
        record.write_trial(
            out,
            case,
            seed,
            robots={"robot": case.robot.name},
            players={"robot": aname},
            run={"real_hardware": True, "endpoint": endpoint,
                 **({"limit_override_s": limit_s} if limit_s is not None else {}),
                 **({"time_scale": time_scale} if time_scale is not None else {})},
        )
        (out / record.RESULT).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res
    finally:
        plant.close()
