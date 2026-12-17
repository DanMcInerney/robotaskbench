"""Tests for RTB's 7-package format, content hashing, `proof.json`, built-in catalog projection, and
`Bench.min_proof_level` enforcement."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rtb.bench import bench as B
from rtb.core.case_arg import CaseArg
from rtb.core.schemas import kinds, schema_of
from rtb.exits import Refused
from rtb.packages import (
    PACKAGE_KINDS,
    GateResult,
    ProofBand,
    ProofRecord,
    builtin_packages,
    builtin_proofs,
    hash_package,
    load_package,
    meets_proof_level,
    proof_level_of,
    validate_package,
)

REPO = Path(__file__).resolve().parents[1]


def test_all_seven_package_kinds_and_proof_have_json_schemas():
    avail = set(kinds())
    assert set(PACKAGE_KINDS) <= avail
    assert {"package", "proof"} <= avail
    for k in (*PACKAGE_KINDS, "package", "proof"):
        schema = schema_of(k)
        assert isinstance(schema, dict) and "properties" in schema


def test_package_hash_load_validate_and_proof_freshness(tmp_path):
    """Writing `proof.json` beside a package keeps its content hash stable; editing content invalidates `proof_fresh`."""
    pkg = tmp_path / "desk-sort"
    pkg.mkdir()
    (pkg / "ref.py").write_text("def plan(scene): pass\n", encoding="utf-8")
    (pkg / "task.yaml").write_text(yaml.safe_dump({
        "id": "desk-sort",
        "summary": "Sort red and blue blocks",
        "assets": ["ref.py"],
        "reference": "ref.py",
        "say": "Sort blocks by colour.",
    }), encoding="utf-8")

    loaded = load_package(pkg)
    assert loaded.manifest.kind == "task"
    assert loaded.manifest.id == "desk-sort"
    assert loaded.effective_proof_level == "unproven"
    h1 = loaded.content_hash
    assert h1 == hash_package(pkg)

    # Save matching proof.json: hash must remain unchanged and proof_fresh becomes True
    rec = ProofRecord(
        kind="task",
        target_id="desk-sort",
        robot="so101",
        world="house",
        content_hash=h1,
        proven_by="demonstration",
        passed=True,
        gates={"settling": GateResult(passed=True), "inaction_fails": GateResult(passed=True)},
        band=ProofBand(median_s=12.4, max_s=15.1, min_s=11.0, seeds=[0, 1]),
    )
    rec.save(pkg / "proof.json")
    loaded2 = load_package(pkg)
    assert loaded2.content_hash == h1
    assert loaded2.proof_fresh is True
    assert loaded2.effective_proof_level == "demonstration"
    assert meets_proof_level(loaded2.effective_proof_level, "solver")
    assert not meets_proof_level(loaded2.effective_proof_level, "reference")

    rep = validate_package(pkg)
    assert rep["ok"] is True and rep["proven_by"] == "demonstration" and rep["proof_fresh"] is True

    # Editing an asset changes content_hash and automatically marks proof stale (`unproven`):
    (pkg / "ref.py").write_text("def plan(scene): return 42\n", encoding="utf-8")
    loaded3 = load_package(pkg)
    assert loaded3.content_hash != h1
    assert loaded3.proof_fresh is False
    assert loaded3.effective_proof_level == "unproven"


def test_builtin_catalog_projects_all_shipped_cases_matches_robots_and_worlds():
    pkgs = builtin_packages()
    by_kind: dict[str, list] = {}
    for p in pkgs:
        by_kind.setdefault(p.kind, []).append(p)
    assert len(by_kind["robot"]) >= 7
    assert len(by_kind["place"]) >= 5
    assert len(by_kind["task"]) >= 85
    assert len(by_kind["arena"]) >= 8

    proofs = builtin_proofs()
    assert any(r.target_id == "h1-go" and r.robot == "turtlebot3" and r.proven_by == "reference" for r in proofs)
    assert any(r.target_id == "sv-race-air" and r.robot == "crazyflie" and r.kind == "arena" for r in proofs)


def test_bench_min_proof_level_enforces_proof_records(tmp_path):
    """A bench with `min_proof_level: reference` accepts shipped pairs & proven chains, and refuses unproven external
    cases until a matching `proof.json` is written beside them."""
    # Shipped pair passes `min_proof_level: reference`
    shipped = B.of({
        "name": "official",
        "robots": ["turtlebot3"],
        "min_proof_level": "reference",
        "trials": [{"case": "h1-go", "seeds": [0]}],
    })
    assert len(B.plan(shipped)) == 1

    # Proven chain passes `min_proof_level: reference`
    chain_ok = B.of({
        "name": "chain-ref",
        "robots": ["turtlebot3"],
        "min_proof_level": "reference",
        "trials": [{"case": "house@hall/0: go:kitchen, dock", "seeds": [0]}],
    })
    assert len(B.plan(chain_ok)) == 1

    # External unproven case file is refused when min_proof_level is demonstration/reference
    ext_case = tmp_path / "custom.yaml"
    ext_case.write_text((REPO / "cases" / "h1-go.yaml").read_text(encoding="utf-8").replace("id: h1-go", "id: custom-go"),
                        encoding="utf-8")
    assert proof_level_of(ext_case, "turtlebot3") == "unproven"
    strict = B.of({
        "name": "strict-custom",
        "robots": ["turtlebot3"],
        "min_proof_level": "demonstration",
        "trials": [{"case": str(ext_case), "seeds": [0]}],
    })
    with pytest.raises(Refused, match=r"below bench min_proof_level 'demonstration'"):
        B.plan(strict)

    # A hash of the YAML alone does not cover the inputs that determine this trial.
    proof = ProofRecord(
        kind="task",
        target_id="custom-go",
        robot="turtlebot3",
        world="house",
        content_hash=hash_package(ext_case),
        proven_by="demonstration",
        passed=True,
    )
    proof.save(ext_case.with_suffix(".proof.json"))
    assert proof_level_of(ext_case, "turtlebot3") == "unproven"
    proof.content_hash = CaseArg.of(ext_case).content_digest(robot="turtlebot3")
    proof.save(ext_case.with_suffix(".proof.json"))
    assert proof_level_of(ext_case, "turtlebot3") == "demonstration"
    assert len(B.plan(strict)) == 1
