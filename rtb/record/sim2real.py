"""Quantitative Sim-to-Real Fidelity Engine (`rtb/record/sim2real.py` / `rtb fidelity`, Phase 8.4).

Compares any simulated RTB trial against a `--real` hardware trial (both sharing RTB's unified record format)
and computes a 0–100 **Sim-to-Real Fidelity Score** across:
- Time-aligned Trajectory RMSE & Dynamic Time Warping (DTW) distance (m)
- Signal Temporal Logic (STL) robustness curve correlation & MAE
- Speed / timing / completion alignment
Plus actionable physics calibration recommendations to tighten the sim-to-real gap.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..exits import Refused
from .reader import TrialRecord, read_jsonl


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Interpolation needs a real interval covered by two increasing time series."""
    if any(len(t) < 2 or not np.isfinite(t).all() or not (np.diff(t) > 0).all() for t in (a, b)):
        return None
    start, end = max(a[0], b[0]), min(a[-1], b[-1])
    return np.linspace(start, end, 60) if start < end else None


def _extract_trajectory(folder: Path, entity: str = "robot") -> tuple[np.ndarray, np.ndarray]:
    """Return `(times, xyz)` arrays from `world/trace.jsonl` (falling back to empty arrays if absent)."""
    wdir = folder / "world" if (folder / "world").is_dir() else folder
    rows = read_jsonl(wdir / "trace.jsonl")
    ts: list[float] = []
    pts: list[list[float]] = []
    for r in rows:
        t = r.get("t")
        pos = None
        if isinstance(r.get("pos"), dict) and entity in r["pos"]:
            pos = r["pos"][entity]
        elif isinstance(r.get("robots"), dict) and entity in r["robots"]:
            rob = r["robots"][entity]
            pos = rob.get("pos") or rob.get("pose")
        elif entity == "robot" and "pose" in r:
            pos = r["pose"]
        if t is not None and isinstance(pos, (list, tuple)) and len(pos) >= 2:
            ts.append(float(t))
            pts.append([float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) >= 3 else 0.0])
    if not ts:
        return np.zeros((0,), dtype=float), np.zeros((0, 3), dtype=float)
    return np.asarray(ts, dtype=float), np.asarray(pts, dtype=float)


def _extract_stl(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    wdir = folder / "world" if (folder / "world").is_dir() else folder
    rows = [r for r in read_jsonl(wdir / "predicates.jsonl") if r.get("rho") is not None and r.get("t") is not None]
    if not rows:
        return np.zeros((0,), dtype=float), np.zeros((0,), dtype=float)
    ts = np.asarray([float(r.get("t", 0.0)) for r in rows], dtype=float)
    rhos = np.asarray([float(r.get("rho", 0.0)) for r in rows], dtype=float)
    return ts, rhos


def _dtw_mean_distance(a: np.ndarray, b: np.ndarray, max_points: int = 120) -> float:
    """Normalized Dynamic Time Warping mean Euclidean distance between two 3D trajectories."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    if len(a) > max_points:
        a = a[np.linspace(0, len(a) - 1, max_points, dtype=int)]
    if len(b) > max_points:
        b = b[np.linspace(0, len(b) - 1, max_points, dtype=int)]
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), math.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = float(np.linalg.norm(a[i - 1] - b[j - 1]))
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / max(n, m))


def _resample_series(t_src: np.ndarray, y_src: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    if y_src.ndim == 1:
        return np.interp(t_grid, t_src, y_src)
    return np.column_stack([np.interp(t_grid, t_src, y_src[:, c]) for c in range(y_src.shape[1])])


def compute_sim2real_fidelity(
    sim_trial: str | Path,
    real_trial: str | Path,
    *,
    entity: str = "robot",
) -> dict[str, Any]:
    """Compare `sim_trial` against `real_trial` and return a 0–100 Sim-to-Real Fidelity Report + calibration hints."""
    sim_dir = Path(sim_trial).resolve()
    real_dir = Path(real_trial).resolve()
    if not sim_dir.is_dir():
        raise Refused(f"no sim trial folder at {sim_dir}")
    if not real_dir.is_dir():
        raise Refused(f"no real trial folder at {real_dir}")

    sim, real = TrialRecord.load(sim_dir), TrialRecord.load(real_dir)
    sim_res, real_res = sim.world_result, real.world_result
    sim_outcome, real_outcome = sim.judged, real.judged
    if sim_outcome is None or real_outcome is None:
        raise Refused("fidelity requires two judged trials")
    if sim_res.get("real_hardware") or real_res.get("real_hardware") is not True:
        raise Refused("fidelity requires a simulation followed by a hardware trial")
    if not sim.case_id or not sim.robot_name or (
        (sim.case_id, sim.robot_name, sim.seed) != (real.case_id, real.robot_name, real.seed)
    ):
        raise Refused("fidelity requires matching case, robot and seed")

    t_sim, p_sim = _extract_trajectory(sim_dir, entity)
    t_real, p_real = _extract_trajectory(real_dir, entity)
    ts_stl_s, rho_s = _extract_stl(sim_dir)
    ts_stl_r, rho_r = _extract_stl(real_dir)

    speed_ratio: float | None = None
    grid = _overlap(t_sim, t_real)
    if grid is None or not np.isfinite(p_sim).all() or not np.isfinite(p_real).all():
        raise Refused(f"fidelity requires overlapping, time-ordered trajectories for {entity}")
    ps_i = _resample_series(t_sim, p_sim, grid)
    pr_i = _resample_series(t_real, p_real, grid)
    if not any(np.ptp(points, axis=0).max() >= 0.001 for points in (ps_i, pr_i)):
        raise Refused(f"neither trace shows measurable motion of {entity} in the shared interval. "
                      "Select a moving tool or object with --entity.")
    traj_rmse = float(np.sqrt(np.mean(np.sum((ps_i - pr_i) ** 2, axis=1))))
    traj_dtw = _dtw_mean_distance(p_sim, p_real)

    # Mean path speeds
    s_len = float(np.sum(np.linalg.norm(np.diff(p_sim, axis=0), axis=1)))
    r_len = float(np.sum(np.linalg.norm(np.diff(p_real, axis=0), axis=1)))
    s_spd = s_len / max(float(t_sim[-1] - t_sim[0]), 1e-3)
    r_spd = r_len / max(float(t_real[-1] - t_real[0]), 1e-3)
    if s_spd > 1e-3:
        speed_ratio = r_spd / s_spd

    stl_mae: float | None = None
    stl_corr: float | None = None
    grid = _overlap(ts_stl_s, ts_stl_r)
    if grid is not None and np.isfinite(rho_s).all() and np.isfinite(rho_r).all():
        rs = _resample_series(ts_stl_s, rho_s, grid)
        rr = _resample_series(ts_stl_r, rho_r, grid)
        stl_mae = float(np.mean(np.abs(rs - rr)))
        if float(np.std(rs)) > 1e-6 and float(np.std(rr)) > 1e-6:
            stl_corr = float(np.corrcoef(rs, rr)[0, 1])
        else:
            stl_corr = 1.0 if stl_mae < 0.05 else 0.0

    # Verdict & timing agreement
    verdict_match = sim_outcome[0] == real_outcome[0]
    sim_t = float(sim_res.get("time_to_success_s") or sim_res.get("sim_time_s") or 0.0)
    real_t = float(real_res.get("time_to_success_s") or real_res.get("sim_time_s") or 0.0)
    time_ratio = (real_t / sim_t) if sim_t > 1e-3 else 1.0

    # Composite calibrated 0..100 fidelity score
    components: list[float] = []
    components.append(math.exp(-traj_rmse / 0.35))
    components.append(math.exp(-traj_dtw / 0.30))
    if stl_mae is not None:
        components.append(math.exp(-stl_mae / 0.40))
    if stl_corr is not None:
        components.append(max(0.0, 0.5 * (stl_corr + 1.0)))
    components.append(math.exp(-abs(math.log(max(time_ratio, 0.1))) / 0.5))
    components.append(1.0 if verdict_match else 0.25)

    fidelity_score = round(100.0 * (sum(components) / max(1, len(components))), 1)

    hints: list[str] = []
    if stl_mae is None:
        hints.append("No comparable STL margins. The score excludes predicate agreement.")
    if not verdict_match:
        hints.append(
            f"Verdict mismatch (sim success={sim_outcome[0]}, real success={real_outcome[0]}): "
            "enable `realism.profile: lab` or increase `control_delay_ms` / `friction_scale` sweep."
        )
    if speed_ratio is not None and speed_ratio < 0.85:
        hints.append(
            f"Real robot moves {(1.0 - speed_ratio) * 100:.0f}% slower than sim: "
            "increase joint damping / frictionloss or add `realism.battery_sag_pct`."
        )
    elif speed_ratio is not None and speed_ratio > 1.18:
        hints.append(
            f"Real robot moves {(speed_ratio - 1.0) * 100:.0f}% faster than sim: "
            "raise actuator gain / velocity limit in the robot model."
        )
    if traj_rmse > 0.20:
        hints.append(
            f"Trajectory RMSE is {traj_rmse:.3f} m (DTW={traj_dtw:.3f} m): "
            "calibrate `control_delay_ms` and wheel/contact friction."
        )
    if not hints:
        hints.append("Sim-to-real alignment is tight across trajectory, STL margins, and timing.")

    return {
        "sim_trial": str(sim_dir),
        "real_trial": str(real_dir),
        "entity": entity,
        "fidelity_score": fidelity_score,
        "verdict_match": verdict_match,
        "trajectory_rmse_m": round(traj_rmse, 4),
        "trajectory_dtw_m": round(traj_dtw, 4),
        "stl_mae": None if stl_mae is None else round(stl_mae, 4),
        "stl_correlation": None if stl_corr is None else round(stl_corr, 4),
        "speed_ratio_real_over_sim": None if speed_ratio is None else round(speed_ratio, 3),
        "time_ratio_real_over_sim": round(time_ratio, 3),
        "calibration_hints": hints,
    }


def render_fidelity_report(rep: dict[str, Any]) -> str:
    lines = [
        f"Sim-to-Real Fidelity for {rep['entity']}: {rep['fidelity_score']}/100 (verdict_match={rep['verdict_match']})",
        f"  sim:   {rep['sim_trial']}",
        f"  real:  {rep['real_trial']}",
        f"  traj:  RMSE={rep['trajectory_rmse_m']} m | DTW={rep['trajectory_dtw_m']} m | speed_ratio={rep['speed_ratio_real_over_sim']}",
        f"  stl:   MAE={rep['stl_mae']} | corr={rep['stl_correlation']} | time_ratio={rep['time_ratio_real_over_sim']}",
        "  calibration:",
    ]
    for h in rep["calibration_hints"]:
        lines.append(f"    - {h}")
    return "\n".join(lines)
