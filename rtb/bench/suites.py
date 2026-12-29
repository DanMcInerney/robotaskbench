"""The suites shipped under `suites/` and their subsets: listed, resolved to bench files, described and audited."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from ..core import yamlfile
from ..core.case import load_case
from ..core.root import REPO
from ..exits import Refused

SUITES_DIR = REPO / "suites"


def _manifests() -> list[tuple[Path, dict[str, Any]]]:
    return [(file.parent, json.loads(file.read_text(encoding="utf-8")))
            for file in sorted(SUITES_DIR.glob("*/manifest.json"))]


def content_sha256(folder: Path) -> str:
    """Of all that a suite's trials are made of, which a bench's own hash leaves out: its cases, worlds and benches."""
    digest = hashlib.sha256()
    for member in sorted([*folder.rglob("*.yaml"), *folder.rglob("*.xml")]):
        digest.update(member.relative_to(folder).as_posix().encode() + b"\0" + hashlib.sha256(member.read_bytes()).digest())
    return digest.hexdigest()


def list_suites() -> list[dict[str, Any]]:
    return [{"name": name, "parent": suite["name"], "tasks": subset["tasks"], "description": subset["description"],
             "bench_file": str(folder / subset["file"])}
            for folder, suite in _manifests() for name, subset in suite["subsets"].items()]


def resolve_suite_bench(name_or_path: str | Path) -> Path | None:
    """The bench file of the suite or subset of this name, if it is one's."""
    if Path(name_or_path).exists():
        return None
    return next((Path(s["bench_file"]) for s in list_suites() if s["name"] == str(name_or_path)), None)


def _count(values: Iterable) -> dict[str, int]:
    return {str(value): n for value, n in sorted(Counter(values).items())}


def suite_info(name: str = "standard") -> dict[str, Any]:
    for folder, suite in _manifests():
        if (subset := suite["subsets"].get(name)) is None:
            continue
        file = folder / subset["file"]
        files = {trial["case"].removeprefix("./") for trial in yamlfile.load(file)["trials"]}
        tasks = [task for task in suite["tasks"] if task["file"] in files]
        return {"name": name, "description": subset["description"], "bench_file": str(file),
                "suite_sha256": content_sha256(folder), "total_tasks": len(tasks),
                "robots": sorted({robot for task in tasks for robot in task["robots"]}),
                "worlds": sorted({task["world"] for task in tasks}),
                "tiers": _count(task["tier"] for task in tasks), "domains": _count(task["domain"] for task in tasks),
                "sensor_tiers": _count(task["sensor_tier"] for task in tasks if "sensor_tier" in task), "tasks": tasks}
    known = [s["name"] for s in list_suites()]
    raise Refused(f"unknown suite {name!r}; available: {', '.join(known)}", code="unknown_suite", choices=known)


def _audit_world(tasks: list[tuple[dict[str, Any], Path]], check_cameras: bool, inaction_s: float) -> list[dict[str, Any]]:
    """In a process of its own, which loads its models once."""
    from ..core.agents import DoNothing
    from ..core.runner import run_roster
    from ..mujoco.plant import MujocoPlant
    from ..mujoco.spectator import Spectator, framing, orbit

    def picture(entry, key, whose, rgb):
        std = float(rgb.std())
        entry[key] = round(std, 2)
        if std < 3.0:
            entry["errors"].append(f"blank {whose} picture (std={std:.2f})")

    results = []
    for task, path in tasks:
        entry: dict[str, Any] = {**{k: task[k] for k in ("id", "tier", "domain", "robots", "world")}, "errors": []}
        try:
            case = load_case(path)
            entry["milestones"] = len(case.milestones) + sum(len(t.milestones) for t in (case.tasks or []))
            if entry["milestones"] < 4:
                entry["errors"].append(f"only {entry['milestones']} milestones (expected >= 4)")
            plant = MujocoPlant(render=False, direct_dev=True)
            try:
                res = run_roster(plant, case.model_copy(update={"limit_s": max(inaction_s, 0.5)}), 0,
                                 {entity: DoNothing() for entity in case.solver_entities}, control_dt=0.1)
                sides = list((res.get("sides") or {"": res}).values())
                entry["inaction_score"] = max(float((side.get("score") or {}).get("value", 0.0)) for side in sides)
                if any(side.get("success") for side in sides):
                    entry["errors"].append("doing nothing succeeded")
                if entry["inaction_score"] > 1e-6:
                    entry["errors"].append(f"doing nothing scored {entry['inaction_score']}")
                if check_cameras:
                    robot = case.sides()[0].robot.entity
                    focus, far, heading = framing(plant, case, robot)
                    spectator = Spectator(plant)
                    try:
                        picture(entry, "camera_std", "spectator's", spectator.look(orbit(focus, far, heading - 42, -32), 96, 96))
                    finally:
                        spectator.close()
                    if (eye := plant.eyes.get(robot)) is not None:
                        picture(entry, "ego_camera_std", "robot's", next(iter(eye.look().values())))
            finally:
                plant.close()
        except Exception as exc:
            entry["errors"].append(f"{type(exc).__name__}: {exc}")
        results.append({**entry, "ok": not entry["errors"]})
    return results


def audit_suite(name: str = "standard", *, check_cameras: bool = True, inaction_s: float = 1.0,
                workers: int = 4) -> dict[str, Any]:
    """Whether every task of a suite is sound: it loads, doing nothing for `inaction_s` neither passes nor scores, it
    has at least 4 milestones, and its pictures are not blank. `workers` worlds at once."""
    info = suite_info(name)
    suite_root = Path(info["bench_file"]).parent
    t0 = time.perf_counter()
    worlds: dict[str, list] = {}
    for task in info["tasks"]:
        worlds.setdefault(task["world"], []).append((task, (suite_root / task["file"]).resolve()))
    biggest_first = sorted(worlds.values(), key=len, reverse=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        audited = pool.map(_audit_world, biggest_first, repeat(check_cameras), repeat(inaction_s))
        results = [entry for of_a_world in audited for entry in of_a_world]
    order = [task["id"] for task in info["tasks"]]
    results.sort(key=lambda entry: order.index(entry["id"]))

    passed = sum(r["ok"] for r in results)
    return {
        "suite": name,
        "suite_sha256": info["suite_sha256"],
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "all_passed": passed == len(results),
        "domains": info["domains"],
        "sensor_tiers": info["sensor_tiers"],
        "wall_s": round(time.perf_counter() - t0, 2),
        "results": results,
    }


def render_audit(found: dict[str, Any]) -> str:
    lines = [f"RTB Suite Audit ({found['suite']}): {found['passed']}/{found['total']} passed in {found['wall_s']}s"]
    for r in found["results"]:
        lines.append(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['id']:<38s} inaction={r.get('inaction_score', '?')} "
                     f"ms={r.get('milestones', '?')} cam_std={r.get('camera_std', '-')}"
                     + (f"  ERRORS={r['errors']}" if r["errors"] else ""))
    return "\n".join(lines)


def prefetch_suite(name: str = "standard") -> dict[str, Any]:
    from ..mujoco import assets as _sets_menagerie_cache  # noqa: F401
    from .. import robots
    from ..robots import is_imported_robot
    from ..robots.traits import traits_for
    import mujoco_menagerie

    wanted = suite_info(name)["robots"]
    models = [model for kit in robots.every() if kit.model.mounted and kit.name in wanted
              for model in kit.model.menagerie]
    models += [traits_for(robot).menagerie_model for robot in wanted if is_imported_robot(robot)]
    models = [model for model in dict.fromkeys(models) if model]
    t0 = time.perf_counter()
    if models:
        mujoco_menagerie.prefetch(models)
    return {"suite": name, "robots": wanted, "menagerie_models": models, "wall_s": round(time.perf_counter() - t0, 2)}


def render_suite_info(info: dict[str, Any]) -> str:
    return "\n".join([
        f"{info['name']}: {info['description']}",
        f"  its cases and worlds: sha256 {info['suite_sha256'][:16]}",
        "",
        f"  {'mission':<38} {'kind':<21} {'tier':<5} {'sensors':<8} {'world':<18} robots",
        *(f"  {t['id']:<38} {t['domain']:<21} {t['tier']:<5} {t.get('sensor_tier', '-'):<8} {t['world']:<18} "
          f"{', '.join(t['robots'])}" for t in info["tasks"])])
