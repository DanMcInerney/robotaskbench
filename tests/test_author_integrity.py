"""Proof and registration failures must leave no unwarranted evidence."""

import shutil
from pathlib import Path

import pytest
import yaml

from rtb.author import prove
from rtb.author.multimodal import register_task
from rtb.bench import bench
from rtb.core.agents import DoNothing
from rtb.core.case import load_case
from rtb.core.case_arg import CaseArg
from rtb.core.runner import run_episode
from rtb.exits import Refused
from rtb.fake.plant import KinematicPlant
from rtb.packages import ProofRecord, proof_level_of
from rtb.packages.loader import hash_package
from rtb.share.bundle import export_bundle, unpack_bundle

ROOT = Path(__file__).resolve().parents[1]


def _case(tmp_path, **changes):
    (tmp_path / "flat.yaml").write_bytes((ROOT / "tests/fixtures/flat.yaml").read_bytes())
    case = {
        "id": "my-go", "engine": "fake", "world": "./flat.yaml", "robot": {"name": "point", "spawn": "hall"},
        "say": "Go to the kitchen.", "category": ["go"], "limit_s": 20, "seeds": {"dev": [0]},
        "success": {"inside": {"entity": "robot", "region": "kitchen"}},
        **changes,
    }
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(case))
    return path


def test_idle_must_earn_zero_even_after_the_short_cheater_probe(tmp_path):
    path = _case(tmp_path, success={"after": {"seconds": 11}})
    result = run_episode(KinematicPlant(), load_case(path), 0, DoNothing())
    assert result["success"] and result["time_to_success_s"] == 11
    proof = prove(path, require_reference=False)
    assert not proof.passed and not proof.gates["inaction_fails"].passed


def test_idle_partial_credit_on_later_assignment_fails_proof(tmp_path):
    data = yaml.safe_load((ROOT / "tests/fixtures/f02.yaml").read_text())
    data["tasks"][0]["limit_s"] = 1
    data["tasks"][1].update(success={"after": {"seconds": 6}}, limit_s=8)
    path = tmp_path / "chain.yaml"
    path.write_text(yaml.safe_dump(data))
    proof = prove(path, seeds=[0], require_reference=False)
    gate = proof.gates["inaction_fails"]
    assert not gate.passed and "success=False" in gate.detail and "0.5" in gate.detail


def test_idle_proof_covers_all_requested_seeds_and_all_dev_seeds_by_default(tmp_path):
    path = _case(tmp_path, seeds={"dev": [0, 2, 1]}, limit_s=1,
                 movers=[{"name": "ball", "kind": "object", "start": ["kitchen", "living"]}],
                 success={"inside": {"entity": "ball", "region": "kitchen"}})
    assert prove(path, seeds=[0, 2], require_reference=False).passed
    for seeds in (None, [0, 1]):
        proof = prove(path, seeds=seeds, require_reference=False)
        assert not proof.passed and "seed 1" in proof.gates["inaction_fails"].detail
    with pytest.raises(ValueError, match="seed"):
        prove(path, seeds=[])


def test_modified_shipped_case_cannot_inherit_reference_level_by_name(tmp_path):
    data = yaml.safe_load((ROOT / "cases/h1-go.yaml").read_text())
    data["success"] = {"inside": {"entity": "robot", "region": "dining"}}
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(data))
    assert proof_level_of(path, "turtlebot3") == "unproven"
    assert proof_level_of(load_case(path), "turtlebot3") == "unproven"


def test_strict_team_bench_requires_evidence_for_the_whole_roster(tmp_path):
    path = tmp_path / "team.yaml"
    path.write_bytes((ROOT / "suites/standard/cases/task-33-team-dexi-home-retrieve.yaml").read_bytes())
    strict = bench.of({"name": "team", "min_proof_level": "reference", "trials": [{"case": str(path)}]})
    rec = ProofRecord(kind="task", target_id=load_case(path).id, robot="dexi3", world="house",
                      content_hash=CaseArg.of(path).content_digest(), proven_by="reference", passed=True)
    rec.save(tmp_path / "proof.json")
    with pytest.raises(Refused, match="below bench min_proof_level"):
        bench.plan(strict)
    rec.robot = "dexi3+lekiwi"
    rec.save(tmp_path / "proof.json")
    assert {p.robot for p in bench.plan(strict)} == {rec.robot}


def test_proof_follows_case_dependencies_and_the_selected_robot(tmp_path):
    path = _case(tmp_path)
    proof_file = path.with_suffix(".proof.json")
    rec = prove(path, require_reference=False, out_path=proof_file)
    assert proof_level_of(path) == "soundness"
    for field, wrong in (("robot", "another"), ("target_id", "another"), ("kind", "arena")):
        rec.model_copy(update={field: wrong}).save(proof_file)
        assert proof_level_of(path) == "unproven"
    rec.save(proof_file)
    world = tmp_path / "flat.yaml"
    world.write_text(world.read_text().replace("hall: [0, 0]", "hall: [0.1, 0]"))
    assert proof_level_of(path) == "unproven"


def test_registered_case_and_proof_survive_rejected_update(tmp_path):
    path = _case(tmp_path)
    root = tmp_path / "registry"
    result = register_task(path, dest_root=root, render_sheet=False)
    dest = Path(result["dest"])
    assert result["ok"] and proof_level_of(dest / "case.yaml") == "soundness"
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    bad = _case(tmp_path, success={"after": {"seconds": 1}})
    assert not register_task(bad, dest_root=root, render_sheet=False)["ok"]
    assert not register_task(bad, dest_root=root, task_id="new", render_sheet=False)["ok"]
    assert not (root / "new").exists()
    with pytest.raises(FileNotFoundError):
        register_task(bad, dest_root=root, verify=False, render_sheet=False, suite=tmp_path / "missing.yaml")
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before

    suite = tmp_path / "suite.yaml"
    suite.write_text("name: kitchen\ntrials: []\n")
    (dest / "notes.txt").write_text("keep")
    good = _case(tmp_path, limit_s=5)
    assert register_task(good, dest_root=root, render_sheet=False, suite=suite)["ok"]
    assert (dest / "notes.txt").read_text() == "keep"
    assert load_case(dest / "case.yaml").limit_s == 5
    assert proof_level_of(dest / "case.yaml") == "soundness"
    assert yaml.safe_load(suite.read_text())["trials"] == [{"case": "registry/my-go/case.yaml", "seeds": [0]}]


def test_legacy_case_hash_is_insufficient_for_external_robot(tmp_path):
    robot = shutil.copytree(ROOT / "suites/standard/robots/delivery_rover", tmp_path / "rover")
    path = _case(tmp_path, world="house", engine="mujoco", robot={"name": str(robot), "spawn": "hall"})
    rec = ProofRecord(kind="task", target_id="my-go", robot=str(robot), world="house",
                      proven_by="demonstration", passed=True, content_hash=hash_package(path))
    rec.save(tmp_path / "proof.json")
    assert proof_level_of(path) == "unproven"
    rec.content_hash = CaseArg.of(path).content_digest()
    rec.save(tmp_path / "proof.json")
    assert proof_level_of(path) == "demonstration"
    (robot / "sensor.bin").write_bytes(b"\xff")
    assert proof_level_of(path) == "unproven"


def test_exported_case_stages_world_robot_and_reference_without_original_tree(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    robot = shutil.copytree(ROOT / "suites/standard/robots/delivery_rover", source / "rover")
    (robot / "asset.bin").write_bytes(b"\x00\xff")
    (source / "reference.py").write_text("# portable\n")
    path = _case(source, engine="mujoco", robot={"name": "./rover", "spawn": "hall"},
                 reference={"kind": "python", "module": "./reference.py"})
    archive = tmp_path / "portable.rtb"
    export_bundle({"name": "portable", "trials": [{"case": str(path), "seeds": [0]}]}, archive)
    shutil.rmtree(source)
    unpacked = unpack_bundle(archive, cache_dir=tmp_path / "cache")
    [trial] = bench.plan(bench.load(unpacked))
    arg = CaseArg.of(trial.case)
    arg.stage_into(tmp_path / "staged")
    stage = tmp_path / "staged" / arg.digest()
    shutil.rmtree(unpacked.parent)
    case = load_case(stage / path.name)
    assert Path(case.world).is_relative_to(stage)
    assert (Path(case.robot.name) / "asset.bin").read_bytes() == b"\x00\xff"
    assert Path(case.reference["module"]).read_text() == "# portable\n"


def test_bundle_stages_local_place_object_and_chain_files_without_extra_files(tmp_path):
    source = tmp_path / "source"
    assets = source / "scene" / "assets"
    assets.mkdir(parents=True)
    (assets / "fixture").mkdir()
    (assets / "fixture/model.xml").write_text("<mujoco/>")
    for name in ("label.png", "light.hdr", "chair.glb"):
        (assets / name).write_bytes(name.encode() + b"\x00\xff")
    world = yaml.safe_load((ROOT / "tests/fixtures/flat.yaml").read_text())
    world["place"] = {"hdri": "./assets/light.hdr", "props": [
        {"name": "desk", "texture_file": "assets/label.png"},
        {"name": "chair", "asset": "./assets/chair.glb"},
        {"name": "catalog", "asset": "dining_chair_02"},
        {"name": "fixture", "kind": "mesh", "mesh_package": "./assets/fixture"},
    ]}
    (source / "scene/map.yaml").write_text(yaml.safe_dump(world))
    pkg = source / "part"
    pkg.mkdir()
    (pkg / "mesh.obj").write_text("v 0 0 0\n")
    (pkg / "object.yaml").write_text("kind: object\n")
    for folder in (assets, pkg, source):
        (folder / "private.txt").write_text("unrelated")
    (source / "token.glb").write_bytes(b"\x00\xff")
    (source / "solve.py").write_text("# local reference\n")
    case = yaml.safe_load((ROOT / "tests/fixtures/f02.yaml").read_text())
    case["world"] = "./scene/map.yaml"
    case["tasks"][1]["reference"] = {"kind": "python", "module": "./solve.py"}
    case["objects"] = [{"name": "part", "shape": "mesh", "mesh_package": "./part", "at": "living"},
                       {"name": "token", "asset": "./token.glb", "at": "bedroom"}]
    path = source / "case.yaml"
    path.write_text(yaml.safe_dump(case))
    archive = tmp_path / "portable.rtb"
    info = export_bundle({"name": "portable", "trials": [{"case": str(path), "seeds": [0]}]}, archive)
    assert not any("private.txt" in name for name in info["files"])
    shutil.rmtree(source)
    unpacked = unpack_bundle(archive, cache_dir=tmp_path / "cache")
    [trial] = bench.plan(bench.load(unpacked))
    arg = CaseArg.of(trial.case)
    arg.stage_into(tmp_path / "staged")
    stage = tmp_path / "staged" / arg.digest()
    shutil.rmtree(unpacked.parent)
    staged = load_case(stage / "case.yaml")
    place = yaml.safe_load(Path(staged.world).read_text())["place"]
    for ref in (place["hdri"], place["props"][0]["texture_file"], place["props"][1]["asset"]):
        assert (Path(staged.world).parent / ref).read_bytes() == Path(ref).name.encode() + b"\x00\xff"
    assert place["props"][2]["asset"] == "dining_chair_02"
    assert (Path(staged.world).parent / place["props"][3]["mesh_package"] / "model.xml").read_text() == "<mujoco/>"
    assert Path(staged.tasks[1].reference["module"]).read_text() == "# local reference\n"
    assert (Path(staged.objects[0].mesh_package) / "mesh.obj").read_text() == "v 0 0 0\n"
    assert Path(staged.objects[1].asset).read_bytes() == b"\x00\xff"


@pytest.mark.parametrize("ref", ["../outside.glb", "./link.glb", "./directory", "./part", "./directory/private.txt"])
def test_bundle_refuses_escaping_or_arbitrary_mesh_dependencies(tmp_path, ref):
    src = tmp_path / "source"
    src.mkdir()
    (tmp_path / "outside.glb").write_text("private")
    (src / "link.glb").symlink_to(tmp_path / "outside.glb")
    (src / "directory").mkdir()
    (src / "directory/private.txt").write_text("private")
    (src / "part").mkdir()
    (src / "part/mesh.glb").symlink_to(tmp_path / "outside.glb")
    path = _case(src, objects=[{"name": "token", "asset": ref, "at": "bedroom"}])
    with pytest.raises(Refused, match="dependency"):
        export_bundle({"name": "escape", "trials": [{"case": str(path), "seeds": [0]}]}, tmp_path / "bad.rtb")
    assert not (tmp_path / "bad.rtb").exists()
