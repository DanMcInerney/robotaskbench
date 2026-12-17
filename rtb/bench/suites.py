"""Canonical Benchmark Suite Registry, Resolution & Live MuJoCo Soundness Auditor (`rtb/bench/suites.py`).

Manages shipped canonical suites under `suites/` (starting with `standard` and its domain/tier subsets):
- `list_suites()`: enumerate every canonical suite and subset with task counts, robots, worlds, and SHA-256 fingerprint
- `resolve_suite_bench(name)`: resolve `"standard"` / `"standard-mini"` / `"standard-aerial"` to its Bench YAML path
- `suite_info(name)`: structured metadata & per-task breakdown (tier, domain, robot, world, milestones, realism, brief)
- `audit_suite(name, *, check_cameras=True)`: live MuJoCo soundness audit over every task in the suite — verifies
  schema load, clean MuJoCo compile, 0 NaN stability, inaction `DoNothing` strictly scoring 0.0, weighted milestone
  coverage, and non-blank GPU camera rendering!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ..core.case import load_case
from ..core.root import REPO
from ..exits import Refused

SUITES_DIR = REPO / "suites"


def _load_manifest(suite_dir: Path) -> dict[str, Any]:
    mf = suite_dir / "manifest.json"
    if not mf.is_file():
        raise Refused(f"suite directory {suite_dir} has no manifest.json")
    return json.loads(mf.read_text(encoding="utf-8"))


def list_suites() -> list[dict[str, Any]]:
    """Return every canonical suite & subset installed under `suites/`."""
    out: list[dict[str, Any]] = []
    if not SUITES_DIR.is_dir():
        return out
    for sdir in sorted(p for p in SUITES_DIR.iterdir() if p.is_dir() and (p / "manifest.json").is_file()):
        mf = _load_manifest(sdir)
        for sub_name, sub_info in (mf.get("subsets") or {}).items():
            bench_path = (sdir / sub_info["file"]).resolve()
            out.append({
                "name": sub_name,
                "parent": mf.get("name", sdir.name),
                "tasks": int(sub_info.get("tasks", mf.get("total_tasks", 0))),
                "description": str(sub_info.get("description", "")),
                "bench_file": str(bench_path),
                "suite_sha256": mf.get("suite_sha256", ""),
            })
    return out


def resolve_suite_bench(name_or_path: str | Path) -> Path | None:
    """If `name_or_path` names a canonical suite or subset (e.g. `standard`, `standard-mini`), return its bench YAML."""
    raw = str(name_or_path).strip()
    if not raw or Path(raw).exists():
        return None
    for item in list_suites():
        if item["name"] == raw:
            p = Path(item["bench_file"])
            if p.is_file():
                return p
    return None


def suite_info(name: str = "standard") -> dict[str, Any]:
    """Return full structured metadata & task table for a canonical suite or subset."""
    for sdir in sorted(p for p in SUITES_DIR.iterdir() if p.is_dir() and (p / "manifest.json").is_file()):
        mf = _load_manifest(sdir)
        subsets = mf.get("subsets") or {}
        if name in subsets:
            sub = subsets[name]
            bench_path = (sdir / sub["file"]).resolve()
            import yaml

            bdoc = yaml.safe_load(bench_path.read_text(encoding="utf-8"))
            wanted_files = {str(t["case"]).lstrip("./") for t in (bdoc.get("trials") or []) if isinstance(t, dict)}
            tasks = [t for t in (mf.get("tasks") or []) if t["file"] in wanted_files]
            return {
                "name": name,
                "description": sub.get("description", ""),
                "bench_file": str(bench_path),
                "suite_sha256": mf.get("suite_sha256", ""),
                "total_tasks": len(tasks),
                "robots": sorted({r for t in tasks for r in t["robots"]}),
                "worlds": sorted({t["world"] for t in tasks}),
                "tiers": {str(k): sum(1 for t in tasks if t["tier"] == k) for k in range(1, 6)},
                "domains": {d: sum(1 for t in tasks if t["domain"] == d) for d in sorted({t["domain"] for t in tasks})},
                "sensor_tiers": {
                    s: sum(1 for t in tasks if t.get("sensor_tier") == s)
                    for s in sorted({str(t["sensor_tier"]) for t in tasks if t.get("sensor_tier")})
                },
                "chain_lengths": {
                    str(c): sum(1 for t in tasks if int(t.get("chain_length", 1)) == c)
                    for c in sorted({int(t.get("chain_length", 1)) for t in tasks})
                },
                "tasks": tasks,
            }
    known = [s["name"] for s in list_suites()]
    raise Refused(f"unknown suite {name!r}; available: {', '.join(known)}", code="unknown_suite", choices=known)


def audit_suite(
    name: str = "standard",
    *,
    check_cameras: bool = True,
    inaction_s: float = 1.0,
) -> dict[str, Any]:
    """Run live MuJoCo soundness checks on every task in `name`:
    1. Schema & Case load
    2. MuJoCo scene compile + zero NaN/divergence under `inaction_s` stepping
    3. Ungameability: `DoNothing` strictly fails (`success=False`) with `score.value == 0.0`
    4. Weighted milestone coverage (`>= 4` milestones with positive weights)
    5. Optional GPU `FastMuJoCoCamera` render check (`std > 3.0`, non-blank image)
    """
    from ..core.episode import Episode
    from ..mujoco.fast_camera import FastMuJoCoCamera
    from ..mujoco.plant import MujocoPlant

    info = suite_info(name)
    suite_root = Path(info["bench_file"]).parent
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for tmeta in info["tasks"]:
        cpath = (suite_root / tmeta["file"]).resolve()
        entry: dict[str, Any] = {
            "id": tmeta["id"],
            "tier": tmeta["tier"],
            "domain": tmeta["domain"],
            "robots": tmeta["robots"],
            "world": tmeta["world"],
            "ok": False,
            "errors": [],
        }
        try:
            case = load_case(cpath)
            total_ms = len(case.milestones) + sum(len(t.milestones) for t in (case.tasks or []))
            if total_ms < 4:
                entry["errors"].append(f"only {total_ms} milestones (expected >= 4)")
            capped = case.model_copy(update={"limit_s": max(inaction_s, 0.5)})
            plant = MujocoPlant(render=False, direct_dev=True)
            try:
                ep = Episode(plant, capped, 0, clock="fast", control_dt=0.1, label="audit")
                try:
                    n_steps = max(2, int(round(inaction_s / 0.1)))
                    for _ in range(n_steps):
                        if not ep.running:
                            break
                        ep.run_scripted()
                        ep.tick()
                    res = ep.result(*("audit" for _ in case.sides()))
                    if case.is_multi_robot and isinstance(res.get("sides"), dict):
                        sc_val = max(
                            (float((sv.get("score") or {}).get("value", 0.0)) for sv in res["sides"].values()),
                            default=0.0,
                        )
                        any_ok = any(bool(sv.get("success")) for sv in res["sides"].values())
                    else:
                        sc_val = float((res.get("score") or {}).get("value", 0.0))
                        any_ok = bool(res.get("success"))
                    if any_ok:
                        entry["errors"].append("DoNothing succeeded (ungameability violation!)")
                    if sc_val > 1e-6:
                        entry["errors"].append(f"DoNothing earned non-zero score {sc_val}")
                    entry["inaction_score"] = sc_val
                    entry["milestones"] = total_ms
                    entry["physics"] = case.physics
                    if check_cameras:
                        cam = FastMuJoCoCamera(plant, width=96, height=96, visual_dr=False)
                        try:
                            first_side = case.sides()[0]
                            first_ent = first_side.robot.entity
                            entry["camera_backend"] = cam.backend_name
                            rgb = cam.render("third_person", entity=first_ent)
                            std = float(rgb.std())
                            entry["camera_std"] = round(std, 2)
                            if std < 3.0:
                                entry["errors"].append(f"blank third_person render (std={std:.2f})")
                            # Also audit ego front camera whenever camera is not explicitly disabled (S0 blind)
                            cam_opt = (first_side.robot.options or {}).get("camera")
                            if cam_opt is not False:
                                ego_rgb = cam.render("front", entity=first_ent)
                                ego_std = float(ego_rgb.std())
                                entry["ego_camera_std"] = round(ego_std, 2)
                                if ego_std < 3.0:
                                    entry["errors"].append(f"blank ego front render (std={ego_std:.2f})")
                        finally:
                            cam.close()
                finally:
                    ep.close()
            finally:
                plant.close()
        except Exception as exc:
            entry["errors"].append(f"{type(exc).__name__}: {exc}")
        entry["ok"] = len(entry["errors"]) == 0
        results.append(entry)

    passed = sum(1 for r in results if r["ok"])
    calibrated_count = sum(1 for r in results if r.get("physics") == "calibrated")
    return {
        "suite": name,
        "suite_sha256": info["suite_sha256"],
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "all_passed": passed == len(results),
        "physics_calibrated_count": calibrated_count,
        "domains": info["domains"],
        "sensor_tiers": info.get("sensor_tiers") or {},
        "wall_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }


def prefetch_suite(name: str = "standard") -> dict[str, Any]:
    """Download and cache all MuJoCo Menagerie robot models required by `name` into `assets/cache/menagerie`."""
    from ..mujoco import assets as _sets_menagerie_cache  # noqa: F401
    from ..robots.traits import traits_for
    import mujoco_menagerie

    info = suite_info(name)
    models: list[str] = []
    for rname in info["robots"]:
        try:
            tr = traits_for(rname)
            if tr.menagerie_model and tr.menagerie_model not in models:
                models.append(tr.menagerie_model)
        except KeyError:
            pass
    t0 = time.perf_counter()
    if models:
        mujoco_menagerie.prefetch(models)
    return {
        "suite": name,
        "robots": info["robots"],
        "menagerie_models": models,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def render_suite_info(info: dict[str, Any]) -> str:
    sensor_line = f" | Sensors: {info['sensor_tiers']}" if info.get("sensor_tiers") else ""
    chain_line = f" | Chains: {info['chain_lengths']}" if info.get("chain_lengths") else ""
    lines = [
        f"RTB Suite: {info['name']} ({info['total_tasks']} tasks) | sha256={info['suite_sha256'][:16]}",
        f"  {info['description']}",
        f"  Robots ({len(info['robots'])}): {', '.join(info['robots'])}",
        f"  Worlds ({len(info['worlds'])}): {', '.join(info['worlds'])}",
        f"  Tiers: {info['tiers']} | Domains: {info['domains']}{sensor_line}{chain_line}",
        "",
        "  ID                                    Tier  Chain  Sensor  Domain                Robots                     World              Milestones  Realism",
        "  " + "-" * 141,
    ]
    for t in info["tasks"]:
        rstr = "+".join(t["robots"])
        st = str(t.get("sensor_tier") or "-")
        cl = f"{int(t.get('chain_length', 1))}x"
        lines.append(
            f"  {t['id']:<38s} T{t['tier']}   {cl:<5s}  {st:<6s}  {t['domain']:<20s}  {rstr:<26s} {t['world']:<18s} {t['milestones']:<11d} {t['realism']}"
        )
    return "\n".join(lines)
