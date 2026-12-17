"""Counterfactual Physical World-Model / JEPA Evaluation Benchmark (`rtb worldmodel`).

Evaluates any action-conditioned physical world model (neural JEPA, Dreamer, Cosmos, Genie, TD-MPC2,
or custom HTTP predictor) against ground-truth MuJoCo physics under BOTH nominal rollouts AND
counterfactual physical interventions (`mass`, `friction`, `wind`, `shock`) with IDENTICAL action sequences.

Separates true physics-grounded world models from nominal trajectory memorizers by scoring:
1. Multi-horizon 3D Trajectory `ADE` & `FDE` (metres)
2. `counterfactual_sensitivity` (0–1): alignment between predicted intervention shift (hat_cf - hat_nom)
   and true MuJoCo physical shift (gt_cf - gt_nom) — a nominal memorizer scores 0.0 even with 0 nominal ADE!
3. `contact_f1` (0–1): collision/contact event prediction F1
4. `stl_mae`: continuous STL safety/goal margin prediction MAE
5. `joint_mae`: articulated object / robot joint prediction MAE
6. Composite `world_model_score` (0–100) + diagnosis (`physically_grounded`, `kinematic_only`, `counterfactual_blind_memorizer`, `divergent`).
"""

from __future__ import annotations

import http.server
import json
import math
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from ..core.case_arg import resolve_case
from ..core.case import Case, Realism, ShockSpec
from ..core.episode import Episode
from ..core.perturbations import Perturbations
from ..fake.plant import KinematicPlant
from ..trial.fast_batch import make_agent_factory


@dataclass(frozen=True)
class RolloutTrace:
    """Ground-truth MuJoCo rollout recorded over a fixed horizon."""

    tag: str
    intervention: dict[str, Any]
    dt_s: float
    times_s: list[float]
    positions: list[list[float]]  # (T, 3) robot xyz
    velocities: list[list[float]]  # (T, 3) robot linear vel
    actions: list[list[dict[str, Any]]]  # (T,) action list sent at each tick
    contacts: list[bool]  # (T,) whether non-floor contact occurred
    stl_rhos: list[float]  # (T,) continuous STL robustness
    joints: list[dict[str, float]]  # (T,) articulated/robot joint angles
    track_key: str = "robot"  # "robot" for mobile bases, "hand" for bolted manipulators
    rgb_frames: list[np.ndarray] | None = None  # optional (T,) list of (H, W, 3) uint8 RGB frames for visual WMs

    def initial_state(self) -> dict[str, Any]:
        st: dict[str, Any] = {
            "t": self.times_s[0] if self.times_s else 0.0,
            "pos": self.positions[0] if self.positions else [0.0, 0.0, 0.0],
            "vel": self.velocities[0] if self.velocities else [0.0, 0.0, 0.0],
            "joints": self.joints[0] if self.joints else {},
            "stl_rho": self.stl_rhos[0] if self.stl_rhos else 0.0,
        }
        if self.rgb_frames:
            from ..mujoco.fast_camera import encode_png_b64

            st["initial_rgb_b64"] = encode_png_b64(self.rgb_frames[0])
            st["rgb_shape"] = list(self.rgb_frames[0].shape)
        return st


class WorldModelPredictor(Protocol):
    """Protocol implemented by any Python or HTTP world model evaluated by `rtb worldmodel`."""

    name: str

    def predict(
        self,
        initial_state: dict[str, Any],
        actions: list[list[dict[str, Any]]],
        intervention: dict[str, Any],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Return `{positions: [[x,y,z], ...], stl_rhos?: [...], contacts?: [...], joints?: [...]}`."""
        ...


DEFAULT_INTERVENTIONS: dict[str, dict[str, Any]] = {
    "mass": {
        "kind": "mass",
        "label": "mass_2.2x",
        "perturbations": {"mass_scale": [2.2, 2.2]},
    },
    "friction": {
        "kind": "friction",
        "label": "icy_friction_0.2x",
        "perturbations": {"friction_scale": [0.2, 0.2]},
    },
    "wind": {
        "kind": "wind",
        "label": "crosswind_9mps",
        "perturbations": {"wind_mps": [0.0, 9.0, 0.0]},
    },
    "shock": {
        "kind": "shock",
        "label": "lateral_shove_0.8g",
        "realism": {
            "profile": "lab",
            "shocks": [
                {"t_s": 0.6, "entity": "robot", "accel_g": [0.0, 0.85, 0.0], "duration_s": 0.35, "label": "wm_shove"}
            ],
        },
    },
}


def _apply_intervention(case: Case, spec: dict[str, Any], *, target_entity: str = "robot") -> Case:
    updates: dict[str, Any] = {}
    if "perturbations" in spec:
        updates["perturbations"] = Perturbations.model_validate(spec["perturbations"])
    if "realism" in spec:
        rd = dict(spec["realism"])
        if "shocks" in rd:
            shocks = []
            for s in rd["shocks"]:
                sd = dict(s)
                if sd.get("entity") == "robot" and target_entity != "robot":
                    sd["entity"] = target_entity
                shocks.append(ShockSpec.model_validate(sd))
            rd["shocks"] = shocks
        updates["realism"] = Realism.model_validate(rd)
    return case.model_copy(update=updates)


def _record_rollout(
    case: Case,
    seed: int,
    *,
    horizon_s: float,
    control_dt: float,
    replay_actions: list[list[dict[str, Any]]] | None = None,
    solver: str = "auto",
    tag: str = "nominal",
    intervention: dict[str, Any] | None = None,
    track_key: str | None = None,
    visual: bool = False,
    camera_view: str = "third_person",
    camera_size: tuple[int, int] = (96, 96),
) -> RolloutTrace:
    """Run one fast zero-Docker MuJoCo rollout capturing aligned positions, actions, contacts, joints, STL & optional RGB."""
    from ..kits.pilot import piloted

    capped = case.model_copy(update={"limit_s": max(float(horizon_s) + 0.5, 1.0)})
    if capped.engine == "fake" or capped.robot.name == "point":
        plant = KinematicPlant()
    else:
        from ..mujoco.plant import MujocoPlant

        plant = MujocoPlant(render=False, direct_dev=True)

    try:
        ep = Episode(plant, capped, seed, clock="fast", control_dt=control_dt, label=f"wm-{tag}")
        fast_cam = None
        if visual and hasattr(plant, "model"):
            from ..mujoco.fast_camera import FastMuJoCoCamera

            fast_cam = FastMuJoCoCamera(plant, width=int(camera_size[0]), height=int(camera_size[1]), visual_dr=False)
        try:
            active_agent = None
            if replay_actions is None:
                ag = make_agent_factory(solver)()
                active_agent = piloted(capped, ag, plant)
                active_agent.reset(capped, ep.world, ep.solver.obs)

            n_steps = max(2, int(round(horizon_s / control_dt)))
            if replay_actions is not None:
                n_steps = len(replay_actions)

            times_s: list[float] = []
            positions: list[list[float]] = []
            hand_positions: list[list[float]] = []
            velocities: list[list[float]] = []
            actions: list[list[dict[str, Any]]] = []
            contacts: list[bool] = []
            stl_rhos: list[float] = []
            joints_list: list[dict[str, float]] = []
            rgb_list: list[np.ndarray] | None = [] if fast_cam is not None else None

            prev_pos: np.ndarray | None = None
            for step_i in range(n_steps):
                if not ep.running:
                    break
                if ep.solver.turn(False) and active_agent is not None:
                    active_agent.give(ep.solver.legs[ep.solver.leg], ep.world, ep.solver.obs)
                if not ep.running:
                    break

                truth = ep.truth()
                key = track_key or "robot"
                p = np.asarray(truth.pos.get(key, truth.pos.get("robot", [0.0, 0.0, 0.0])), dtype=float)[:3]
                if "hand" in truth.pos:
                    hp = np.asarray(truth.pos["hand"], dtype=float)[:3]
                    hand_positions.append([round(float(x), 5) for x in hp])
                vel = np.zeros(3, dtype=float) if prev_pos is None else (p - prev_pos) / max(control_dt, 1e-4)
                prev_pos = p.copy()

                obs = ep.solver.obs
                if replay_actions is not None:
                    cmds = list(replay_actions[step_i])
                else:
                    assert active_agent is not None
                    cmds = list(active_agent.act(obs, truth if getattr(active_agent, "privileged", False) else None) or [])

                # Collect STL margin, contact flag & articulated/servo joints
                stl_sum = ep.solver.referee.stl.summary() if getattr(ep.solver.referee, "stl", None) else None
                rho = float(stl_sum["final"]) if (isinstance(stl_sum, dict) and stl_sum.get("final") is not None) else 0.0
                r_facts = truth.extra.get("robots", {}).get("robot", {}) if isinstance(truth.extra, dict) else {}
                in_contact = bool(r_facts.get("contact")) or bool(getattr(truth, "contacts", ()))
                jdict: dict[str, float] = {}
                raw_j = obs.get("joints")
                if isinstance(raw_j, dict):
                    for k, v in raw_j.items():
                        if isinstance(v, (int, float)):
                            jdict[str(k)] = round(float(v), 5)
                raw_st = obs.get("state")
                if isinstance(raw_st, dict):
                    nested_j = raw_st.get("joints")
                    if isinstance(nested_j, dict):
                        for k, v in nested_j.items():
                            if isinstance(v, (int, float)):
                                jdict[str(k)] = round(float(v), 5)
                    for k, v in raw_st.items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            jdict[str(k)] = round(float(v), 5)
                # Also include articulated Place joints from truth.extra["joints"] if present
                if isinstance(truth.extra, dict) and isinstance(truth.extra.get("joints"), dict):
                    for ek, jm in truth.extra["joints"].items():
                        if isinstance(jm, dict):
                            for jk, jv in jm.items():
                                jdict[f"{ek}.{jk}"] = round(float(jv), 5)

                times_s.append(round(ep.t, 4))
                positions.append([round(float(x), 5) for x in p])
                velocities.append([round(float(x), 5) for x in vel])
                actions.append(cmds)
                contacts.append(in_contact)
                stl_rhos.append(round(rho, 4))
                joints_list.append(jdict)
                if fast_cam is not None and rgb_list is not None:
                    rgb_list.append(fast_cam.render(camera_view, depth=False))

                for c in cmds:
                    ep.solver.send(c)
                ep.run_scripted()
                try:
                    ep.tick()
                except Exception:
                    break

            chosen_key = track_key or "robot"
            if track_key is None and len(hand_positions) == len(positions) and len(positions) >= 2:
                base_disp = float(np.linalg.norm(np.asarray(positions[-1]) - np.asarray(positions[0])))
                hand_disp = float(np.linalg.norm(np.asarray(hand_positions[-1]) - np.asarray(hand_positions[0])))
                if base_disp < 1e-3 and hand_disp > 1e-3:
                    chosen_key = "hand"
                    positions = hand_positions
                    hp_arr = np.asarray(hand_positions, dtype=float)
                    vels = [np.zeros(3, dtype=float)]
                    for i in range(1, len(hp_arr)):
                        vels.append((hp_arr[i] - hp_arr[i - 1]) / max(control_dt, 1e-4))
                    velocities = [[round(float(x), 5) for x in v] for v in vels]

            return RolloutTrace(
                tag=tag,
                intervention=dict(intervention or {"kind": "nominal", "label": "nominal"}),
                dt_s=control_dt,
                times_s=times_s,
                positions=positions,
                velocities=velocities,
                actions=actions,
                contacts=contacts,
                stl_rhos=stl_rhos,
                joints=joints_list,
                track_key=chosen_key,
                rgb_frames=rgb_list,
            )
        finally:
            if fast_cam is not None:
                fast_cam.close()
            ep.close()
    finally:
        plant.close()


# ---------------------------------------------------------------- Built-in diagnostic & HTTP predictors

class _OraclePredictor:
    """Upper-bound sanity baseline returning exact ground-truth MuJoCo physics."""

    name = "oracle"

    def __init__(self, gt_map: dict[str, RolloutTrace]):
        self._gt = gt_map

    def predict(self, initial_state, actions, intervention, context) -> dict[str, Any]:
        tr = self._gt[intervention.get("label", "nominal")]
        out: dict[str, Any] = {
            "positions": tr.positions,
            "stl_rhos": tr.stl_rhos,
            "contacts": tr.contacts,
            "joints": tr.joints,
        }
        if tr.rgb_frames is not None:
            out["rgb_frames"] = tr.rgb_frames
        return out


class _NominalMemorizerPredictor:
    """Memorizes the exact nominal trajectory and ignores every counterfactual intervention (scores 0 sensitivity!)."""

    name = "nominal_memorizer"

    def __init__(self, nominal: RolloutTrace):
        self._nom = nominal

    def predict(self, initial_state, actions, intervention, context) -> dict[str, Any]:
        out: dict[str, Any] = {
            "positions": self._nom.positions,
            "stl_rhos": self._nom.stl_rhos,
            "contacts": self._nom.contacts,
            "joints": self._nom.joints,
        }
        if self._nom.rgb_frames is not None:
            out["rgb_frames"] = self._nom.rgb_frames
        return out


class _ConstantVelocityPredictor:
    """Simple kinematic constant-velocity baseline ignoring obstacles, friction, and shocks."""

    name = "constant_velocity"

    def predict(self, initial_state, actions, intervention, context) -> dict[str, Any]:
        p = np.asarray(initial_state.get("pos", [0.0, 0.0, 0.0]), dtype=float).copy()
        v = np.asarray(initial_state.get("vel", [0.0, 0.0, 0.0]), dtype=float).copy()
        dt = float(context.get("dt_s", 0.05))
        rho0 = float(initial_state.get("stl_rho", 0.0))
        positions, rhos, contacts = [], [], []
        for step_cmds in actions:
            positions.append([round(float(x), 5) for x in p])
            rhos.append(rho0)
            contacts.append(False)
            for c in step_cmds:
                if isinstance(c, dict):
                    if "vx" in c or "v" in c:
                        v[0] = float(c.get("vx", c.get("v", v[0])))
                    if "vy" in c:
                        v[1] = float(c.get("vy", v[1]))
            p = p + v * dt
        return {"positions": positions, "stl_rhos": rhos, "contacts": contacts}


class _NoisyPhysicsPredictor:
    """Calibrated mid-tier baseline: ground truth plus deterministic Gaussian drift."""

    name = "noisy_physics"

    def __init__(self, gt_map: dict[str, RolloutTrace], sigma_m: float = 0.08, seed: int = 0):
        self._gt = gt_map
        self._sigma = sigma_m
        self._seed = seed

    def predict(self, initial_state, actions, intervention, context) -> dict[str, Any]:
        tr = self._gt[intervention.get("label", "nominal")]
        rng = np.random.default_rng(self._seed + len(tr.tag))
        pos_arr = np.asarray(tr.positions, dtype=float)
        ramp = np.linspace(0.0, 1.0, len(pos_arr))[:, None]
        noise = rng.normal(0.0, self._sigma, size=pos_arr.shape) * ramp
        pred_pos = (pos_arr + noise).tolist()
        pred_rhos = [float(r + rng.normal(0.0, 0.15)) for r in tr.stl_rhos]
        pred_joints = [
            {k: round(float(v + rng.normal(0.0, self._sigma * 0.6) * float(ramp[i, 0])), 5) for k, v in jm.items()}
            for i, jm in enumerate(tr.joints)
        ]
        out_d: dict[str, Any] = {"positions": pred_pos, "stl_rhos": pred_rhos, "contacts": tr.contacts, "joints": pred_joints}
        if tr.rgb_frames is not None:
            out_d["rgb_frames"] = [
                np.clip(fr.astype(np.float32) + rng.normal(0.0, 10.0 * float(ramp[i, 0]), size=fr.shape), 0, 255).astype(np.uint8)
                for i, fr in enumerate(tr.rgb_frames)
            ]
        return out_d


class HTTPWorldModelClient:
    """JSON HTTP client for external neural world models (`worldmodel://HOST:PORT` -> `POST /predict`)."""

    def __init__(self, url: str, *, endpoint: str = "/predict", timeout_s: float = 30.0):
        base = url.strip().rstrip("/")
        if base.startswith("worldmodel://"):
            base = "http://" + base[len("worldmodel://"):]
        self.url = base
        self.name = base
        self.endpoint = endpoint if endpoint.startswith("/") else "/" + endpoint
        self.timeout_s = float(timeout_s)

    def predict(self, initial_state, actions, intervention, context) -> dict[str, Any]:
        payload = {
            "initial_state": initial_state,
            "actions": actions,
            "intervention": intervention,
            "context": context,
        }
        req = urllib.request.Request(
            f"{self.url}{self.endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))


class MockWorldModelServer:
    """In-process stdlib HTTP server implementing `POST /predict` for testing `worldmodel://HOST:PORT`."""

    def __init__(self, predict_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None, host: str = "127.0.0.1", port: int = 0):
        self._predict_fn = predict_fn
        self.calls: int = 0
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                outer.calls += 1
                if outer._predict_fn is not None:
                    resp = outer._predict_fn(body)
                else:
                    # Default mock: kinematic forward integration + shock impulse awareness
                    st = body.get("initial_state") or {}
                    acts = body.get("actions") or []
                    ctx = body.get("context") or {}
                    iv = body.get("intervention") or {}
                    out = _ConstantVelocityPredictor().predict(st, acts, iv, ctx)
                    # Add simple physics impulse if shock intervention is specified
                    if iv.get("kind") == "shock":
                        dt = float(ctx.get("dt_s", 0.1))
                        shocks = (iv.get("realism") or {}).get("shocks") or []
                        if shocks:
                            sh = shocks[0]
                            t0 = float(sh.get("t_s", 0.6))
                            dur = float(sh.get("duration_s", 0.35))
                            ay = float((sh.get("accel_g") or [0, 0, 0])[1]) * 9.81 * 0.25
                            dy, vy = 0.0, 0.0
                            for i, pos in enumerate(out["positions"]):
                                t = i * dt
                                if t0 <= t <= t0 + dur:
                                    vy += ay * dt
                                else:
                                    vy *= 0.88
                                dy += vy * dt
                                pos[1] = round(pos[1] + dy, 5)
                    resp = out
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                return

        self._server = http.server.ThreadingHTTPServer((host, port), _Handler)
        self.host, self.port = self._server.server_address
        self.url = f"worldmodel://{self.host}:{self.port}"
        self._thread: threading.Thread | None = None

    def start(self) -> "MockWorldModelServer":
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def __enter__(self) -> "MockWorldModelServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


# ---------------------------------------------------------------- Scoring & Evaluation

def _f1_bool(gt: list[bool], pred: list[bool]) -> float:
    n = min(len(gt), len(pred))
    if n == 0:
        return 1.0
    tp = sum(1 for i in range(n) if gt[i] and pred[i])
    fp = sum(1 for i in range(n) if (not gt[i]) and pred[i])
    fn = sum(1 for i in range(n) if gt[i] and (not pred[i]))
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def _joint_delta_vec(
    j_cf: list[dict[str, float]],
    j_nom: list[dict[str, float]],
    m: int,
    keys: list[str],
) -> np.ndarray:
    """Flatten per-step joint differences across a shared sorted key set."""
    if not keys or m <= 0:
        return np.zeros(0, dtype=float)
    arr = np.zeros((m, len(keys)), dtype=float)
    for i in range(m):
        a = j_cf[i] if i < len(j_cf) and isinstance(j_cf[i], dict) else {}
        b = j_nom[i] if i < len(j_nom) and isinstance(j_nom[i], dict) else {}
        for j, k in enumerate(keys):
            arr[i, j] = float(a.get(k, 0.0)) - float(b.get(k, 0.0))
    return arr.ravel()


def _score_rollout(
    gt: RolloutTrace,
    pred: dict[str, Any],
    gt_nom: RolloutTrace | None = None,
    pred_nom: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gt_p = np.asarray(gt.positions, dtype=float)
    pr_raw = pred.get("positions") or []
    n = min(len(gt_p), len(pr_raw))
    if n == 0:
        return {
            "ade_m": 99.0,
            "fde_m": 99.0,
            "stl_mae": None,
            "contact_f1": 0.0,
            "joint_mae": None,
            "cf_sensitivity": 0.0,
            "observable": True,
        }
    pr_p = np.asarray(pr_raw[:n], dtype=float)
    if pr_p.shape[1] == 2:
        pr_p = np.column_stack([pr_p, np.zeros(n)])
    errs = np.linalg.norm(gt_p[:n, :3] - pr_p[:, :3], axis=1)
    ade = float(errs.mean())
    fde = float(errs[-1])

    stl_mae: float | None = None
    if isinstance(pred.get("stl_rhos"), list) and len(pred["stl_rhos"]) >= n:
        stl_mae = float(np.abs(np.asarray(gt.stl_rhos[:n]) - np.asarray(pred["stl_rhos"][:n], dtype=float)).mean())

    contact_f1: float | None = None
    if isinstance(pred.get("contacts"), list) and len(pred["contacts"]) >= n:
        contact_f1 = _f1_bool(gt.contacts[:n], [bool(x) for x in pred["contacts"][:n]])

    joint_mae: float | None = None
    if isinstance(pred.get("joints"), list) and len(pred["joints"]) >= n:
        j_errs = []
        for i in range(n):
            gj, pj = gt.joints[i], pred["joints"][i]
            if isinstance(gj, dict) and isinstance(pj, dict):
                for k in set(gj) & set(pj):
                    j_errs.append(abs(float(gj[k]) - float(pj[k])))
        if j_errs:
            joint_mae = float(np.mean(j_errs))

    # Counterfactual Sensitivity: compares predicted shift (pred_cf - pred_nom) against true shift (gt_cf - gt_nom).
    # Works for BOTH mobile bases (3D xyz shift) AND bolted articulated arms (joint-angle shift when base is bolted).
    cf_sens: float | None = None
    observable = True
    true_shift_mag = 0.0
    if gt_nom is not None and pred_nom is not None:
        nom_gt_p = np.asarray(gt_nom.positions[:n], dtype=float)
        nom_pr_raw = pred_nom.get("positions") or []
        m = min(n, len(nom_gt_p), len(nom_pr_raw))
        if m > 0:
            nom_pr_p = np.asarray(nom_pr_raw[:m], dtype=float)
            if nom_pr_p.shape[1] == 2:
                nom_pr_p = np.column_stack([nom_pr_p, np.zeros(m)])
            pos_true = (gt_p[:m, :3] - nom_gt_p[:m, :3]).ravel()
            pos_pred = (pr_p[:m, :3] - nom_pr_p[:m, :3]).ravel()
            pos_shift_m = float(np.linalg.norm(gt_p[:m, :3] - nom_gt_p[:m, :3], axis=1).mean())

            # For bolted articulated arms (where hand xyz shifts are mm-scale while joints shift substantially),
            # include scaled joint-angle counterfactual deltas alongside 3D position deltas.
            j_keys = sorted(set(gt.joints[0].keys()) & set(gt_nom.joints[0].keys())) if (gt.joints and gt_nom.joints) else []
            if j_keys and pos_shift_m < 0.02:
                j_true = 0.005 * _joint_delta_vec(gt.joints, gt_nom.joints, m, j_keys)
                pred_j_cf = pred.get("joints") if isinstance(pred.get("joints"), list) else []
                pred_j_nom = pred_nom.get("joints") if isinstance(pred_nom.get("joints"), list) else []
                j_pred = 0.005 * _joint_delta_vec(pred_j_cf, pred_j_nom, m, j_keys)
                true_shift = np.concatenate([pos_true, j_true])
                pred_shift = np.concatenate([pos_pred, j_pred])
            else:
                true_shift = pos_true
                pred_shift = pos_pred

            norm_true = float(np.linalg.norm(true_shift))
            norm_pred = float(np.linalg.norm(pred_shift))
            true_shift_mag = pos_shift_m if pos_shift_m >= 1e-4 else float(norm_true / max(1.0, math.sqrt(m)))
            if norm_true < 1e-4:
                # True physics did not measurably change under this intervention -> uninformative (do not gift memorizers!)
                observable = False
                cf_sens = None
            elif norm_pred < 1e-7:
                # True physics shifted measurably, but predictor output ZERO counterfactual change -> pure memorizer!
                cf_sens = 0.0
            else:
                cos = max(0.0, float(np.dot(true_shift, pred_shift) / (norm_true * norm_pred)))
                mag_ratio = min(norm_pred, norm_true) / max(norm_pred, norm_true)
                cf_sens = float(0.6 * cos + 0.4 * mag_ratio)

    # Optional Visual Pixel World-Model Metrics (PSNR dB, normalized L1, & Visual Counterfactual Sensitivity)
    visual_psnr: float | None = None
    visual_l1: float | None = None
    visual_cf_sens: float | None = None
    if gt.rgb_frames and isinstance(pred.get("rgb_frames"), list) and pred["rgb_frames"]:
        nv = min(len(gt.rgb_frames), len(pred["rgb_frames"]))
        gt_v = np.stack([np.asarray(f, dtype=np.float32) / 255.0 for f in gt.rgb_frames[:nv]], axis=0)
        pr_v = np.stack([np.asarray(f, dtype=np.float32) / 255.0 for f in pred["rgb_frames"][:nv]], axis=0)
        if gt_v.shape == pr_v.shape:
            mse = float(np.mean((gt_v - pr_v) ** 2))
            visual_l1 = float(np.mean(np.abs(gt_v - pr_v)))
            visual_psnr = 60.0 if mse < 1e-10 else float(min(60.0, 10.0 * math.log10(1.0 / mse)))
            if gt_nom is not None and gt_nom.rgb_frames and pred_nom is not None and isinstance(pred_nom.get("rgb_frames"), list):
                mv = min(nv, len(gt_nom.rgb_frames), len(pred_nom["rgb_frames"]))
                if mv > 0:
                    gn_v = np.stack([np.asarray(f, dtype=np.float32) / 255.0 for f in gt_nom.rgb_frames[:mv]], axis=0)
                    pn_v = np.stack([np.asarray(f, dtype=np.float32) / 255.0 for f in pred_nom["rgb_frames"][:mv]], axis=0)
                    if gn_v.shape == gt_v[:mv].shape and pn_v.shape == pr_v[:mv].shape:
                        vt = (gt_v[:mv] - gn_v).ravel()
                        vp = (pr_v[:mv] - pn_v).ravel()
                        nt, npr = float(np.linalg.norm(vt)), float(np.linalg.norm(vp))
                        if nt >= 1e-3:
                            if npr < 1e-6:
                                visual_cf_sens = 0.0
                            else:
                                vcos = max(0.0, float(np.dot(vt, vp) / (nt * npr)))
                                vmag = min(npr, nt) / max(npr, nt)
                                visual_cf_sens = float(0.6 * vcos + 0.4 * vmag)

    out_sc = {
        "ade_m": round(ade, 4),
        "fde_m": round(fde, 4),
        "stl_mae": round(stl_mae, 4) if stl_mae is not None else None,
        "contact_f1": round(contact_f1, 4) if contact_f1 is not None else None,
        "joint_mae": round(joint_mae, 4) if joint_mae is not None else None,
        "cf_sensitivity": round(cf_sens, 4) if cf_sens is not None else None,
        "observable": observable,
        "true_physical_shift_m": round(true_shift_mag, 4),
    }
    if visual_psnr is not None:
        out_sc["visual_psnr_db"] = round(visual_psnr, 2)
        out_sc["visual_l1"] = round(visual_l1 or 0.0, 5)
        if visual_cf_sens is not None:
            out_sc["visual_cf_sensitivity"] = round(visual_cf_sens, 4)
    return out_sc


def evaluate_world_model(
    case_or_chain: Case | str | Path,
    predictor: str | WorldModelPredictor = "constant_velocity",
    *,
    robot: str | None = None,
    seed: int = 0,
    horizon_s: float = 3.5,
    control_dt: float = 0.1,
    interventions: Sequence[str] = ("mass", "friction", "shock"),
    solver: str = "auto",
    visual: bool = False,
    camera_view: str = "third_person",
    camera_size: tuple[int, int] = (96, 96),
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a world model's nominal + counterfactual physical (and optional pixel) rollout accuracy against MuJoCo."""
    base_case = resolve_case(case_or_chain, robot=robot)

    # 1. Record nominal ground-truth rollout + capture exact action sequence
    nom_gt = _record_rollout(
        base_case,
        seed,
        horizon_s=horizon_s,
        control_dt=control_dt,
        solver=solver,
        tag="nominal",
        visual=visual,
        camera_view=camera_view,
        camera_size=camera_size,
    )
    gt_traces: dict[str, RolloutTrace] = {"nominal": nom_gt}

    # On bolted manipulators (auto-detected when base stays fixed while end-effector moves),
    # target the first dynamic task object for shock interventions instead of the bolted base.
    shock_target = "robot"
    if nom_gt.track_key == "hand" and base_case.objects:
        shock_target = str(getattr(base_case.objects[0], "entity", getattr(base_case.objects[0], "name", "robot")))

    # 2. Replay the EXACT SAME actions under each counterfactual physical intervention
    selected = [k for k in interventions if k in DEFAULT_INTERVENTIONS]
    for ikey in selected:
        spec = DEFAULT_INTERVENTIONS[ikey]
        cf_case = _apply_intervention(base_case, spec, target_entity=shock_target)
        gt_traces[spec["label"]] = _record_rollout(
            cf_case,
            seed,
            horizon_s=horizon_s,
            control_dt=control_dt,
            replay_actions=nom_gt.actions,
            tag=spec["label"],
            intervention=spec,
            track_key=nom_gt.track_key,
            visual=visual,
            camera_view=camera_view,
            camera_size=camera_size,
        )

    # 3. Resolve predictor (built-in diagnostic baseline, Python WorldModelPredictor, or HTTP URL)
    if isinstance(predictor, str):
        low = predictor.strip().lower()
        if low == "oracle":
            model: Any = _OraclePredictor(gt_traces)
        elif low == "nominal_memorizer":
            model = _NominalMemorizerPredictor(nom_gt)
        elif low == "noisy_physics":
            model = _NoisyPhysicsPredictor(gt_traces, seed=seed)
        elif low == "constant_velocity":
            model = _ConstantVelocityPredictor()
        elif predictor.startswith(("http://", "https://", "worldmodel://")):
            model = HTTPWorldModelClient(predictor)
        else:
            raise ValueError(
                f"unknown predictor {predictor!r}; choose from oracle, constant_velocity, "
                "nominal_memorizer, noisy_physics, or worldmodel://HOST:PORT"
            )
    else:
        model = predictor

    ctx = {
        "case": base_case.id,
        "robot": base_case.robot.name,
        "world": base_case.world,
        "dt_s": control_dt,
        "horizon_s": horizon_s,
    }

    # 4. Run predictor on nominal + every counterfactual intervention
    pred_nom = model.predict(nom_gt.initial_state(), nom_gt.actions, nom_gt.intervention, ctx)
    nom_scores = _score_rollout(nom_gt, pred_nom)

    cf_results: dict[str, dict[str, Any]] = {}
    cf_ades: list[float] = []
    cf_fdes: list[float] = []
    cf_sens_weighted: list[tuple[float, float]] = []  # (cf_sens, shift_weight)
    stl_maes: list[float] = [nom_scores["stl_mae"]] if nom_scores["stl_mae"] is not None else []
    contact_f1s: list[float] = [nom_scores["contact_f1"]] if nom_scores["contact_f1"] is not None else []
    joint_maes: list[float] = [nom_scores["joint_mae"]] if nom_scores["joint_mae"] is not None else []
    vis_psnrs: list[float] = [nom_scores["visual_psnr_db"]] if nom_scores.get("visual_psnr_db") is not None else []
    vis_cf_vals: list[float] = []

    for ikey in selected:
        spec = DEFAULT_INTERVENTIONS[ikey]
        label = spec["label"]
        gt_cf = gt_traces[label]
        pred_cf = model.predict(gt_cf.initial_state(), gt_cf.actions, gt_cf.intervention, ctx)
        sc = _score_rollout(gt_cf, pred_cf, gt_nom=nom_gt, pred_nom=pred_nom)
        cf_results[ikey] = {"label": label, **sc}
        cf_ades.append(sc["ade_m"])
        cf_fdes.append(sc["fde_m"])
        if sc["cf_sensitivity"] is not None and sc.get("observable", True):
            cf_sens_weighted.append((float(sc["cf_sensitivity"]), max(float(sc["true_physical_shift_m"]), 1e-4)))
        if sc["stl_mae"] is not None:
            stl_maes.append(sc["stl_mae"])
        if sc["contact_f1"] is not None:
            contact_f1s.append(sc["contact_f1"])
        if sc["joint_mae"] is not None:
            joint_maes.append(sc["joint_mae"])
        if sc.get("visual_psnr_db") is not None:
            vis_psnrs.append(float(sc["visual_psnr_db"]))
        if sc.get("visual_cf_sensitivity") is not None:
            vis_cf_vals.append(float(sc["visual_cf_sensitivity"]))

    mean_ade = float(np.mean([nom_scores["ade_m"], *cf_ades]))
    mean_fde = float(np.mean([nom_scores["fde_m"], *cf_fdes]))
    if cf_sens_weighted:
        w_sum = sum(w for _, w in cf_sens_weighted)
        mean_cf_sens = float(sum(s * w for s, w in cf_sens_weighted) / max(w_sum, 1e-9))
    else:
        mean_cf_sens = 0.0
    mean_contact_f1 = float(np.mean(contact_f1s)) if contact_f1s else 1.0
    mean_stl_mae = float(np.mean(stl_maes)) if stl_maes else None
    mean_joint_mae = float(np.mean(joint_maes)) if joint_maes else None
    mean_vis_psnr = float(np.mean(vis_psnrs)) if vis_psnrs else None
    mean_vis_cf = float(np.mean(vis_cf_vals)) if vis_cf_vals else None

    # Composite Physical World-Model Fidelity Score (0-100):
    # 45% trajectory + joint accuracy + 35% shift-weighted counterfactual sensitivity + 20% contact/STL fidelity
    eff_err = mean_ade + (0.25 * mean_joint_mae if (mean_joint_mae is not None and mean_ade < 1e-3) else 0.0)
    traj_term = math.exp(-eff_err / 0.5)
    stl_term = math.exp(-mean_stl_mae / 1.5) if mean_stl_mae is not None else 1.0
    aux_term = 0.5 * mean_contact_f1 + 0.5 * stl_term
    wm_score = round(100.0 * (0.45 * traj_term + 0.35 * mean_cf_sens + 0.20 * aux_term), 1)

    if wm_score >= 80.0 and mean_cf_sens >= 0.70:
        diagnosis = "physically_grounded"
    elif nom_scores["ade_m"] < 0.15 and mean_cf_sens < 0.25:
        diagnosis = "counterfactual_blind_memorizer"
    elif wm_score >= 45.0:
        diagnosis = "kinematic_only"
    else:
        diagnosis = "divergent"

    metrics_dict: dict[str, Any] = {
        "mean_ade_m": round(mean_ade, 4),
        "mean_fde_m": round(mean_fde, 4),
        "nominal_ade_m": nom_scores["ade_m"],
        "counterfactual_sensitivity": round(mean_cf_sens, 4),
        "contact_f1": round(mean_contact_f1, 4),
        "stl_mae": round(mean_stl_mae, 4) if mean_stl_mae is not None else None,
        "joint_mae": round(mean_joint_mae, 4) if mean_joint_mae is not None else None,
    }
    if mean_vis_psnr is not None:
        metrics_dict["visual_psnr_db"] = round(mean_vis_psnr, 2)
    if mean_vis_cf is not None:
        metrics_dict["visual_cf_sensitivity"] = round(mean_vis_cf, 4)

    report: dict[str, Any] = {
        "schema": "rtb-worldmodel",
        "case": base_case.id,
        "robot": base_case.robot.name,
        "predictor": getattr(model, "name", type(model).__name__),
        "visual": bool(visual),
        "horizon_s": horizon_s,
        "steps": len(nom_gt.positions),
        "world_model_score": wm_score,
        "diagnosis": diagnosis,
        "metrics": metrics_dict,
        "nominal": nom_scores,
        "interventions": cf_results,
    }
    if out_json is not None:
        out = Path(out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def render_world_model_report(rep: dict[str, Any]) -> str:
    m = rep["metrics"]
    lines = [
        f"World-Model Physical Eval: {rep['case']} ({rep['robot']}) | predictor={rep['predictor']}",
        f"  World-Model Fidelity Score: {rep['world_model_score']}/100 ({rep['diagnosis']})",
        f"  ADE={m['mean_ade_m']}m | FDE={m['mean_fde_m']}m | Counterfactual Sensitivity={m['counterfactual_sensitivity']:.2f} | Contact F1={m['contact_f1']:.2f}",
    ]
    if m.get("visual_psnr_db") is not None:
        vcs = m.get("visual_cf_sensitivity")
        vcs_str = f"{vcs:.2f}" if vcs is not None else "n/a"
        lines.append(f"  Visual Rollout: PSNR={m['visual_psnr_db']:.2f} dB | Visual CF Sensitivity={vcs_str}")
    lines.append(f"  [nominal ] ADE={rep['nominal']['ade_m']:.3f}m  FDE={rep['nominal']['fde_m']:.3f}m")
    for k, iv in rep["interventions"].items():
        cs = iv.get("cf_sensitivity")
        cs_str = f"{cs:.2f}" if cs is not None else "n/a "
        lines.append(
            f"  [{k:<8s}] ADE={iv['ade_m']:.3f}m  FDE={iv['fde_m']:.3f}m  "
            f"cf_sens={cs_str}  true_shift={iv['true_physical_shift_m']:.3f}m ({iv['label']})"
        )
    return "\n".join(lines)
