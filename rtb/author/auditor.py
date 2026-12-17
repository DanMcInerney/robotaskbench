"""Automated adversarial benchmark auditor stage (`rtb/author/auditor.py`, Phase 7).

Inspects any RTB Case or benchmark package for common reward-hacking, underspecification, and fairness pitfalls
(trivial start, unheld delivery checks, ungrounded objects, unrealistic time budgets, single-seed fragility)
and emits a machine-readable `GateResult` ready for inclusion in `proof.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.case import Case, load_case
from ..core.checks import compile_check
from ..core.world import WorldMap
from ..packages.schema import GateResult


def _tree_contains_key(tree: Any, key: str) -> bool:
    if isinstance(tree, dict):
        if key in tree:
            return True
        return any(_tree_contains_key(v, key) for v in tree.values())
    if isinstance(tree, list):
        return any(_tree_contains_key(v, key) for v in tree)
    return False


def audit_case(case_or_path: Case | str | Path, *, strict: bool = False) -> tuple[GateResult, list[dict[str, str]]]:
    """Run static + semantic adversarial checks on a Case, returning `(GateResult, findings)`."""
    case = case_or_path if isinstance(case_or_path, Case) else load_case(Path(case_or_path))
    findings: list[dict[str, str]] = []
    world = WorldMap.load(case.world)

    # 1. Check that the case has a non-empty natural-language prompt
    if not (case.say or "").strip() or len(case.say.strip()) < 8:
        findings.append({"severity": "error", "code": "weak_prompt", "detail": "case `say` prompt is empty or under 8 chars"})

    # 2. Check seed diversity
    seeds_obj = case.seeds
    dev_seeds = list(seeds_obj.dev) if hasattr(seeds_obj, "dev") else list((seeds_obj or {}).get("dev") or [])
    if len(dev_seeds) < 2:
        findings.append({
            "severity": "warn",
            "code": "single_seed",
            "detail": f"only {len(dev_seeds)} dev seed(s); recommend >= 2 seeds to prevent coordinate memorization",
        })

    # 3. Check time limit reasonableness
    if case.limit_s > 600.0:
        findings.append({
            "severity": "warn",
            "code": "excessive_limit",
            "detail": f"limit_s={case.limit_s}s exceeds 600s; tight time bands prevent slow brute-force exploits",
        })

    # 4. Delivery / placement checks without `held_for` or `at_rest` (object could fly through region!)
    if case.objects and case.success:
        obj_names = {o.name for o in case.objects}
        succ = case.success
        if _tree_contains_key(succ, "inside") and not (_tree_contains_key(succ, "held_for") or _tree_contains_key(succ, "at_rest")):
            # Warn when an object delivery lacks a settle/hold window
            if any(name in str(succ) for name in obj_names):
                findings.append({
                    "severity": "warn",
                    "code": "unheld_delivery",
                    "detail": "object `inside` check has no `held_for` or `at_rest` guard; throwing objects through target region could exploit it",
                })

    # 5. Verify check tree compiles cleanly against world vocabulary
    try:
        if case.success is not None:
            compile_check(case.success, world)
    except Exception as e:  # noqa: BLE001
        findings.append({"severity": "error", "code": "invalid_check", "detail": f"check tree failed to compile: {e}"})

    # 6. Verify all loose objects have realistic positive mass
    for obj in case.objects:
        if float(obj.mass) <= 0.0:
            findings.append({"severity": "error", "code": "zero_mass_object", "detail": f"object {obj.name!r} has non-positive mass"})

    errors = [f for f in findings if f["severity"] == "error"]
    warns = [f for f in findings if f["severity"] == "warn"]
    passed = (len(errors) == 0) and (not strict or len(warns) == 0)
    detail = (
        f"auditor clean ({len(warns)} warnings)"
        if passed
        else f"auditor found {len(errors)} error(s), {len(warns)} warning(s): " + "; ".join(f["code"] for f in errors + warns)
    )
    return GateResult(passed=passed, detail=detail, duration_s=0.0), findings
