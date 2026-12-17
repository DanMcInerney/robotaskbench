"""Tests for 1:1 Python builder API (`rtb.Bench`, `rtb.Mission`, `rtb.Task`, `rtb.Scene`, `rtb.Arena`, `rtb.Robot`),
portable `.rtb` bundle export/unpack/verification, `rtb freeze`, and pinned remote refs (`gh:`, `hf:`, `https://`)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
import yaml

import rtb
from rtb.__main__ import main
from rtb.bench import bench as B
from rtb.exits import Exit, Refused
from rtb.share import (
    export_bundle,
    freeze_bench,
    parse_remote_ref,
    resolve_bench_source,
    unpack_bundle,
    verify_lock,
)

REPO = Path(__file__).resolve().parents[1]


def test_python_builder_api_roundtrips_yaml_and_checks_cleanly(tmp_path):
    """`rtb.Bench`, `rtb.Mission`, `rtb.Task`, `rtb.Scene`, `rtb.Arena`, `rtb.Robot` serialize cleanly 1:1 to YAML."""
    scene = (
        rtb.Scene("mini_lab")
        .add_spot("start", [0, 0])
        .add_spot("goal", [3, 0])
        .add_region("goal_zone", [2.5, -0.5], [3.5, 0.5])
        .add_edge("start", "goal")
    )
    scene_path = scene.save(tmp_path / "mini_lab.yaml")
    assert scene_path.is_file()

    mission = rtb.Mission.then(
        rtb.Mission.stage("reach", {"inside": {"entity": "robot", "region": "goal_zone"}}, hold_s=1.0),
    ).with_always({"upright": {"entity": "robot", "max_deg": 45}})
    task = rtb.Task(
        "mini-go",
        world=str(scene_path),
        robot="turtlebot3",
        spawn="start",
        say="Drive to the goal zone.",
        category="go",
        mission=mission,
        reference={"kind": "route", "goal": "goal"},
        metrics=["path_length_m", "stl_final"],
    )
    task_path = task.save(tmp_path / "mini_go.yaml")

    bench = (
        rtb.Bench("mini-eval", robots=["turtlebot3"], metrics=["path_length_m"])
        .add_case(task_path, seeds=[0])
        .add_chain("house@hall/0: go:kitchen, dock", seeds=[0])
    )
    bench_path = bench.save(tmp_path / "bench.yaml")
    checked = rtb.check(bench_path)
    assert len(checked.trials) == 2

    # Arena & Robot builders serialize cleanly
    arena = rtb.Arena("tag-house", world="house", template="tag", roster=[{"id": "a", "robot": "lekiwi"}])
    assert yaml.safe_load(arena.to_yaml())["kind"] == "arena"
    robot = rtb.Robot("custom_bot", link_level="l0", computer={"image": "ubuntu:24.04"})
    loaded_robot = yaml.safe_load(robot.to_yaml())
    assert loaded_robot["name"] == "custom_bot" and loaded_robot["link"] == {"level": "l0"}


def test_rtb_bundle_export_unpack_isolated_cache_and_tamper_detection(tmp_path, monkeypatch):
    """Exporting a bench with external case + custom world + proof into `.rtb` runs cleanly on an isolated `RTB_CACHE`
    even after original source files are deleted, and rejects tampered bundles."""
    src_dir = tmp_path / "author_machine"
    src_dir.mkdir()

    # Copy flat.yaml as an external world and create an external case referencing it
    world_src = src_dir / "custom_flat.yaml"
    world_src.write_text((REPO / "tests" / "fixtures" / "flat.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    case_src = src_dir / "custom_go.yaml"
    case_src.write_text(yaml.safe_dump({
        "id": "custom-go-ext",
        "engine": "mujoco",
        "world": "./custom_flat.yaml",
        "robot": {"name": "turtlebot3", "spawn": "hall"},
        "say": "Go to the kitchen.",
        "category": ["go"],
        "success": {"held_for": {"seconds": 1, "check": {"inside": {"entity": "robot", "region": "kitchen"}}}},
        "limit_s": 90,
        "seeds": {"dev": [0], "test": [1]},
        "reference": {"kind": "route", "goal": "kitchen"},
    }), encoding="utf-8")

    bench_src = src_dir / "bench.yaml"
    bench_src.write_text(yaml.safe_dump({
        "name": "portable-eval",
        "robots": ["turtlebot3"],
        "trials": [
            {"case": "./custom_go.yaml", "seeds": [0]},
            {"case": "house@hall/0: go:kitchen, dock", "seeds": [0]},
        ],
    }), encoding="utf-8")

    bundle_out = tmp_path / "portable.rtb"
    info = export_bundle(bench_src, bundle_out, offline=True)
    assert info["ok"] is True and bundle_out.is_file()
    assert "bench.yaml" in info["files"] and "bundle.json" in info["files"]
    assert "content/custom_go.yaml" in info["files"]
    assert any(f.startswith("content/worlds/") for f in info["files"])

    # Simulate a second machine: delete original author folder and point RTB_CACHE to a brand new empty dir!
    import shutil

    shutil.rmtree(src_dir)
    second_cache = tmp_path / "second_machine_cache"
    monkeypatch.setenv("RTB_CACHE", str(second_cache))

    # Both `bench.load(bundle_out)` and CLI `rtb check portable.rtb --json` work seamlessly!
    loaded = B.load(bundle_out)
    planned = B.plan(loaded)
    assert len(planned) == 2

    rc = main(["check", str(bundle_out), "--json"])
    assert rc == Exit.PASSED

    # Tamper detection: corrupt a file inside a raw tar `.rtb` archive -> unpack must refuse with checksum mismatch!
    unpacked_dir = unpack_bundle(bundle_out, cache_dir=second_cache / "bundles").parent
    bad_rtb = tmp_path / "tampered.rtb"
    with tarfile.open(bad_rtb, "w") as tf:
        for p in sorted(unpacked_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(unpacked_dir).as_posix()
                if rel == "bench.yaml":
                    tampered = tmp_path / "evil_bench.yaml"
                    tampered.write_text(p.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8")
                    tf.add(tampered, arcname=rel)
                else:
                    tf.add(p, arcname=rel)
    with pytest.raises(Refused, match="checksum mismatch"):
        unpack_bundle(bad_rtb, cache_dir=second_cache / "bundles_bad")


def test_freeze_lockfile_and_cli_export_freeze(tmp_path, capsys):
    """`rtb freeze` writes deterministic `bench.lock`, verifies clean, and detects drift on edit."""
    bench_file = tmp_path / "eval.yaml"
    bench_file.write_text(yaml.safe_dump({
        "name": "freeze-eval",
        "robots": ["turtlebot3"],
        "trials": [{"case": "h1-go", "seeds": [0]}],
    }), encoding="utf-8")

    # CLI export & freeze
    bundle = tmp_path / "eval.rtb"
    assert main(["export", str(bench_file), "-o", str(bundle), "--json"]) == Exit.PASSED
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["ok"] is True and bundle.is_file()

    lock = tmp_path / "eval.lock"
    assert main(["freeze", str(bench_file), "-o", str(lock), "--json"]) == Exit.PASSED
    frz_out = json.loads(capsys.readouterr().out)
    assert frz_out["ok"] is True and lock.is_file()
    assert frz_out["cases"]["cases/h1-go.yaml"]["proof_level"] == "reference"

    # Verify passes unchanged
    assert main(["freeze", str(bench_file), "--verify", str(lock), "--json"]) == Exit.PASSED
    ver_ok = json.loads(capsys.readouterr().out)
    assert ver_ok["ok"] is True and ver_ok["diffs"] == []

    # Mutate bench file -> verify detects drift and exits FAILED (1)
    bench_file.write_text(bench_file.read_text(encoding="utf-8") + "\npass_mark: 0.5\n", encoding="utf-8")
    assert main(["freeze", str(bench_file), "--verify", str(lock), "--json"]) == Exit.FAILED
    ver_bad = json.loads(capsys.readouterr().out)
    assert ver_bad["ok"] is False and any("bench.hash" in d for d in ver_bad["diffs"])


def test_pinned_remote_refs_parsing_and_mock_fetch(tmp_path):
    """Pinned `gh:`, `hf:`, and `https://` refs resolve cleanly; unpinned refs are refused."""
    gh = parse_remote_ref("gh:acme/rtb-benches@a1b2c3d:evals/desk.yaml")
    assert gh.url == "https://raw.githubusercontent.com/acme/rtb-benches/a1b2c3d/evals/desk.yaml"
    assert gh.pinned_rev == "a1b2c3d"

    hf = parse_remote_ref("hf:datasets/acme/benches@v1.0:suite.rtb")
    assert hf.url == "https://huggingface.co/datasets/acme/benches/resolve/v1.0/suite.rtb"

    with pytest.raises(Refused, match="must pin a revision"):
        parse_remote_ref("gh:acme/rtb-benches")
    with pytest.raises(Refused, match="must pin a revision"):
        parse_remote_ref("hf:acme/benches:bench.yaml")

    # End-to-end resolution via injected offline fetcher (both YAML and `.rtb` bundle)
    bench_bytes = yaml.safe_dump({
        "name": "remote-eval",
        "robots": ["turtlebot3"],
        "trials": [{"case": "h1-go", "seeds": [0]}],
    }).encode("utf-8")
    resolved = resolve_bench_source(
        "gh:acme/rtb@deadbeef:bench.yaml",
        cache_dir=tmp_path / "cache",
        fetcher=lambda url: bench_bytes,
    )
    assert resolved.is_file() and B.load(resolved).name == "remote-eval"

    # Remote `.rtb` bundle auto-unpacks and verifies!
    rtb_file = tmp_path / "remote.rtb"
    export_bundle(resolved, rtb_file)
    rtb_bytes = rtb_file.read_bytes()
    resolved_rtb = resolve_bench_source(
        "https://example.invalid/releases/remote.rtb",
        cache_dir=tmp_path / "cache2",
        fetcher=lambda url: rtb_bytes,
    )
    assert resolved_rtb.name == "bench.yaml" and B.load(resolved_rtb).name == "remote-eval"
