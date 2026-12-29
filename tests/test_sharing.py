"""A benchmark of one's own goes to another machine in one file (rtb/share.py) with all that it names, or is named by
where it lies on the web."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest
import yaml
from casefiles import ROOT, desk_task, flat_task, mounted
from score_checks import check_pass_score

from rtb.__main__ import main
from rtb.bench import bench
from rtb.core.case import load_case
from rtb.core.case_arg import CONTENT_MOUNT, CaseArg
from rtb.exits import Exit, Refused
from rtb.places.assets import resolve_asset
from rtb.record.inputs import fingerprint
from rtb.record.video import for_video
from rtb.share import address, export_bundle, unpack_bundle

SPOTS = {"start": [2.5, 6.0, 0.0], "midpoint": [10.0, 6.0, 0.0], "finish": [17.5, 6.0, 0.0]}
MAP = {"name": "road", "spots": SPOTS, "edges": [["start", "midpoint"], ["midpoint", "finish"]],
       "regions": {"midpoint": {"min": [8.5, 4.0], "max": [11.5, 8.0]},
                   "finish": {"min": [16.0, 4.0], "max": [19.0, 8.0]}}}
ROAD = {**MAP, "place": {**MAP, "size": [22.0, 12.0], "outdoor": True, "ceiling": False,
                         "floor_material": "concrete_pavement"}}
CART = """<robot name="cart"><link name="chassis">
  <inertial><origin xyz="0 0 0.08"/><mass value="2.5"/>
    <inertia ixx="0.04" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.08"/></inertial>
  <collision><origin xyz="0 0 0.08"/><geometry><box size="0.32 0.22 0.08"/></geometry></collision></link></robot>"""


def dump(path: Path, body) -> Path:
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def rtb(capsys):
    """`rtb ARGS --json`: what it printed, once it ended with `code`."""
    def run(*args, code=Exit.PASSED):
        capsys.readouterr()
        ended = main([*map(str, args), "--json"])
        out, err = capsys.readouterr()
        assert ended == code, err or out
        return json.loads(out)
    return run


def test_a_benchmark_of_ones_own_robot_world_and_tasks_plays_the_same_once_it_has_travelled(tmp_path, rtb):
    """On the development clock, and in a sweep whether one worker plays it or two."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "cart.urdf").write_text(CART)
    rtb("robots", "import", source / "cart.urdf", "--out", source / "cart", "--locomotion", "diff")
    dump(source / "world.yaml", ROAD)
    dump(source / "bench.yaml", {"name": "road", "robots": ["./cart"],
                                 "trials": [{"case": "./case.yaml", "seeds": [0, 1]}]})
    dump(source / "case.yaml", {"id": "road", "world": "./world.yaml", "seeds": {"dev": [0, 1]},
                                "robot": {"name": "./cart", "spawn": "start"}, "tasks": [
                                    {"say": f"Drive to the {goal}.", "category": "go", "limit_s": 15,
                                     "success": {"inside": {"entity": "robot", "region": goal}}}
                                    for goal in ("midpoint", "finish")]})
    rtb("export", source / "bench.yaml", "--out", tmp_path / "road.rtb")
    source.rename(tmp_path / "gone")
    trials = bench.plan(bench.load(unpack_bundle(tmp_path / "road.rtb")))
    assert [t.seed for t in trials] == [0, 1]
    case = trials[0].case

    idle = rtb("run", case, "--clock", "step_locked", "--solver", "still", code=Exit.FAILED)
    assert not idle["success"] and idle["score"]["value"] == 0
    driven = rtb("run", case, "--clock", "step_locked", "--solver", "auto")
    assert len(driven["tasks"]) == 2
    check_pass_score(driven)
    two, one = (rtb("sweep", case, "--solver", "auto", "--seeds", "0,1", "--workers", n) for n in (2, 1))
    assert two["errors"] == 0 and two["passed"] == two["count"] == 2 and two["trials_per_s"] > 0
    for trial in two["trials"]:
        assert trial["score"] == round(sum(t["score"]["value"] for t in trial["tasks"]) / 2, 4)
        for task in trial["tasks"]:
            check_pass_score(task)
    for key in ("seed", "motion_sha256", "ticks", "tasks", "safety", "score"):
        assert [r[key] for r in two["trials"]] == [r[key] for r in one["trials"]], key
    assert all(result["leaderboard_eligible"] is False for result in (idle, driven, two))
    blind = rtb("sweep", case, "--camera", "--count", "1", code=Exit.NO_VERDICT)
    assert blind["mean_score"] is None and "no camera" in blind["trials"][0]["error"]


def test_a_bundle_carries_every_file_that_is_named_and_no_other(tmp_path, monkeypatch):
    """The world's pictures and models, a task's reference, the things and the robot, to where a container has them."""
    source, raw = tmp_path / "source", b"\x00\xff"
    assets = source / "scene" / "assets"
    robot = shutil.copytree(ROOT / "tests/fixtures/robots/custom_rover", source / "rover")
    assets.mkdir(parents=True)
    for file in (*(assets / name for name in ("label.png", "light.hdr", "chair.glb")), source / "token.glb",
                 robot / "asset.bin"):
        file.write_bytes(file.name.encode() + raw)
    (source / "part.obj").write_text("v 0 0 0\n")
    (source / "solve.py").write_text("# mine\n")
    for folder in (assets, source):
        (folder / "private.txt").write_text("unrelated")
    dump(source / "scene/map.yaml", {**yaml.safe_load((ROOT / "tests/fixtures/flat.yaml").read_text()), "place": {
        "hdri": "./assets/light.hdr", "props": [{"name": "desk", "texture_file": "assets/label.png"},
                                                {"name": "chair", "asset": "./assets/chair.glb"},
                                                {"name": "catalog", "asset": "dining_chair_02"}]}})
    case = yaml.safe_load((ROOT / "tests/fixtures/f02.yaml").read_text())
    case |= {"engine": "mujoco", "world": "./scene/map.yaml", "robot": {"name": "./rover", "spawn": "hall"},
             "objects": [{"name": "part", "asset": "./part.obj", "size": [0.1, 0.1, 0.1], "at": "living"},
                         {"name": "token", "asset": "./token.glb", "size": [0.1, 0.1, 0.1], "at": "bedroom"}]}
    case["tasks"][1]["reference"] = {"kind": "python", "module": "./solve.py"}
    dump(source / "case.yaml", case)
    dump(source / "bench.yaml", {"name": "portable", "trials": [{"case": "./case.yaml", "seeds": [0]}]})
    files = export_bundle(source / "bench.yaml", tmp_path / "portable.rtb")["files"]
    assert not any("private.txt" in name for name in files)
    shutil.rmtree(source)
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    unpacked = unpack_bundle(tmp_path / "portable.rtb")
    [trial] = bench.plan(bench.load(unpacked))
    arg, staged = CaseArg.of(trial.case), tmp_path / "staged"
    mounted(arg, staged)
    inside = staged / Path(arg.inside()).relative_to(CONTENT_MOUNT)
    shutil.rmtree(unpacked.parent)

    case = load_case(inside)
    place = yaml.safe_load(Path(case.world).read_text())["place"]
    scene = [Path(case.world).parent / ref for ref in (place["hdri"], place["props"][0]["texture_file"],
                                                       place["props"][1]["asset"])]
    for file in (*scene, Path(case.objects[1].asset), Path(case.robot.name) / "asset.bin"):
        assert file.is_relative_to(staged) and file.read_bytes() == file.name.encode() + raw, file
    assert Path(case.objects[0].asset).read_text() == "v 0 0 0\n"
    assert Path(case.tasks[1].reference["module"]).read_text() == "# mine\n"


def test_a_file_that_could_not_travel_is_refused_with_what_to_do(tmp_path):
    (tmp_path / "solve.py").write_text("# mine\n")
    with pytest.raises(Refused, match="name it from the file that names it"):
        CaseArg.of(flat_task(tmp_path, reference={"kind": "python", "module": str(tmp_path / "solve.py")})).package()
    (tmp_path / "chair.gltf").write_text('{"buffers": [{"uri": "chair.bin"}]}')
    with pytest.raises(ValueError, match="save it as one .glb"):
        resolve_asset("./chair.gltf", beside=tmp_path)


def test_a_case_of_ones_own_travels_without_a_bench_and_never_by_its_id(tmp_path, monkeypatch):
    task = flat_task(tmp_path)
    assert export_bundle(task, tmp_path / "case.rtb")["files"] == ["case.yaml", "flat.yaml"]
    assert main(["check", str(tmp_path / "case.rtb")]) == Exit.PASSED
    monkeypatch.setattr("rtb.core.pairs.custom_listed", lambda: [(task, "my-go")])  # as after `rtb tasks add`
    dump(tmp_path / "bench.yaml", {"name": "listed", "trials": [{"case": "my-go", "seeds": [0]}]})
    with pytest.raises(Refused, match="name my-go by its file"):
        export_bundle(tmp_path / "bench.yaml", tmp_path / "listed.rtb")


def test_a_torn_bundle_is_refused(tmp_path):
    flat_task(tmp_path)
    dump(tmp_path / "bench.yaml", {"name": "torn", "trials": [{"case": "./case.yaml", "seeds": [0]}]})
    bundle = tmp_path / "torn.rtb"
    assert export_bundle(tmp_path / "bench.yaml", bundle)["files"] == ["bench.yaml", "case.yaml", "flat.yaml"]
    assert main(["check", str(bundle)]) == Exit.PASSED
    bundle.write_bytes(bundle.read_bytes()[:-200])
    with pytest.raises(Refused, match="no whole .rtb bundle"):
        bench.load(bundle)


def test_a_trial_is_filmed_in_the_world_it_was_played_in_or_not_at_all(tmp_path):
    """From its author's files if they are as they were, or from a bundle that has them so."""
    project = tmp_path / "author"
    case = load_case(desk_task(project))
    trial = {"case": case.model_dump(mode="json"), "seed": 0, "replay_sha256": fingerprint(case)}
    export_bundle(project / "bench.yaml", tmp_path / "right.rtb")
    world = yaml.safe_load(Path(case.world).read_text())
    world["place"]["size"] = [side + 0.1 for side in world["place"]["size"]]
    dump(Path(case.world), world)
    with pytest.raises(Refused, match="changed"):
        for_video(trial, None)
    export_bundle(project / "bench.yaml", tmp_path / "wrong.rtb")
    project.rename(tmp_path / "gone")
    with pytest.raises(FileNotFoundError, match="--bundle"):
        for_video(trial, None)
    with pytest.raises(Refused, match="does not match"):
        for_video(trial, tmp_path / "wrong.rtb")
    filmed = for_video(trial, tmp_path / "right.rtb")
    assert filmed.world != case.world and fingerprint(filmed) == trial["replay_sha256"]


def test_a_bench_is_named_by_where_it_lies_on_the_web_at_one_revision_and_fetched_once(tmp_path, monkeypatch):
    raw = "https://raw.githubusercontent.com/acme/rtb-benches/a1b2c3d"
    assert address("gh:acme/rtb-benches@a1b2c3d:evals/desk.yaml") == f"{raw}/evals/desk.yaml"
    assert address("hf:datasets/acme/benches@v1.0:suite.rtb") == (
        "https://huggingface.co/datasets/acme/benches/resolve/v1.0/suite.rtb")
    assert address("https://example.org/bench.yaml") == "https://example.org/bench.yaml"
    for loose in ("gh:acme/rtb-benches:desk.yaml", "hf:acme/benches"):
        with pytest.raises(Refused, match="revision"):
            address(loose)
    asked = []

    def web(request, timeout):
        asked.append(request.full_url)
        return io.BytesIO(b"{name: remote, robots: [turtlebot3], trials: [{case: h1-go, seeds: [0]}]}")

    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr("urllib.request.urlopen", web)
    for _ in range(2):
        assert bench.load("gh:acme/rtb-benches@a1b2c3d").name == "remote"
    assert asked == [f"{raw}/bench.yaml"]
