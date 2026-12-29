"""What a trial keeps of what happened in it (rtb/record): its page and its MCAP file beside its folder (`rtb watch`,
`rtb dev export`), and the pictures its cameras drew. Skipped without the downloaded assets, like test_renderer.py."""

import json
import math
import shutil
from contextlib import closing

import numpy as np
import pytest

from rtb.core.references.route import RouteReference
from rtb.core.pairs import case_for
from rtb.core.runner import run_episode
from rtb.core.world import REPO, WorldMap

CASE = REPO / "cases" / "h1-go.yaml"


def _ready() -> str | None:
    from rtb.places.assets import resolve_asset

    return "the models are not downloaded" if resolve_asset("dining_table").path is None else None


pytestmark = [pytest.mark.skipif(_ready() is not None, reason=str(_ready()))]


def _short(seconds: float, robot: str = "lekiwi"):  # a robot whose camera streams from the start (held: `held_lekiwi`)
    case = case_for(CASE, robot)
    return case.model_copy(update={"limit_s": seconds})


@pytest.fixture(scope="module")
def flown(tmp_path_factory):
    """The folder of one run of the X500 in this process: 6 s of the scripted route, its IMU kept as a robot on the
    real-time host keeps its senses."""
    from rtb.mujoco.plant import MujocoPlant
    from rtb.mujoco.robots.imported import ImportedRobot

    run = tmp_path_factory.mktemp("flown") / "run"
    with closing(MujocoPlant()) as plant, pytest.MonkeyPatch.context() as patch:
        patch.setattr(ImportedRobot, "senses_index", lambda self: [{"name": "imu", "kind": "imu"}], raising=False)
        patch.setattr(ImportedRobot, "senses", lambda self: {"imu": self.samples["imu"].value}, raising=False)
        run_episode(plant, _short(6.0, "holybro_x500"), 0, RouteReference(), out_dir=run, stop_on_success=False)
    return run


def test_a_trials_record_names_its_robots_package_and_rtbs_tree_as_they_were(flown, tmp_path):
    """What makes the trial again."""
    from rtb import robots
    from rtb.core.provenance import stamp
    from rtb.record.inputs import write_trial

    trial = json.loads((flown / "trial.json").read_text(encoding="utf-8"))
    assert trial["robots"] == {"robot": {"name": "holybro_x500", "level": None, "digest": None}}, trial["robots"]
    made = stamp()
    assert trial["rtb"] == {"tree": made["tree_fingerprint"]}, trial["rtb"]
    assert (trial["players"], trial["seed"]) == ({"robot": RouteReference().name}, 0), trial
    write_trial(tmp_path, case_for(CASE, "lekiwi"), 0, robots={"robot": "lekiwi"}, players={})
    kit = json.loads((tmp_path / "trial.json").read_text(encoding="utf-8"))["robots"]["robot"]
    assert kit == {"name": "lekiwi", "level": robots.robot("lekiwi").link.level, "digest": robots.digest("lekiwi")}, kit


def test_rtb_watch_writes_a_trials_page_beside_it_with_its_robot_where_its_poses_had_it(flown, capsys):
    """And adds nothing to the trial's folder. The trial kept no pictures: the page and the command say so, and the
    command says how to draw them."""
    from rtb.__main__ import main

    before = sorted(flown.rglob("*"))
    capsys.readouterr()
    assert main(["watch", str(flown)]) == 0
    said = capsys.readouterr()
    page = flown.resolve().parent / "run.html"
    assert said.out.startswith(f"{page} (") and sorted(flown.rglob("*")) == before
    assert said.err == (f"note: the robot's camera is not in it: the trial kept no pictures. `rtb watch "
                        f"{flown} --eyes` draws it afterwards from the record\n")
    d = _watched(page)
    poses = {p["t"]: p["robot"] for p in
             map(json.loads, (flown / "world" / "poses.jsonl").read_text(encoding="utf-8").splitlines())
             if "t" in p}
    assert not d["match"] and d["outcome"] == "no success" and len(poses) > 100
    [side] = d["sides"]
    assert side["entity"] == "robot" and side["flyer"] and side["kit"] == "holybro_x500" and side["success"] is False
    assert side["eye"] is None and side["eye_undrawn"] is True
    assert dict(zip(d["frames"]["t"], d["frames"]["robots"]["robot"])) == poses
    study = WorldMap.load("house").region("study")
    [goal] = side["goals"]
    assert goal["region"] == "study" and not goal["kept_out"]
    assert goal["min"] == [float(v) for v in study.min[:2]] and goal["max"] == [float(v) for v in study.max[:2]]
    assert d["events"][0]["kind"] == "start" and d["events"][-1]["text"] == "end: no success"


def test_a_trials_page_shows_the_void_its_gate_found(flown, tmp_path, capsys):
    from rtb.__main__ import main

    run = tmp_path / "run"
    shutil.copytree(flown, run)
    result = json.loads((run / "world" / "result.json").read_text(encoding="utf-8"))
    void = {"failure": "world_late", "t_s": 1.4, "why": "the world was 80 ms late"}
    result["plant"] = {**result["plant"], "gate": {"void": void, "scored": [], "worst": {}}}
    (run / "world" / "result.json").write_text(json.dumps(result), encoding="utf-8")
    assert main(["watch", str(run)]) == 0
    capsys.readouterr()
    assert _watched(tmp_path / "run.html")["void"] == void


def _picture(path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=float)


def _apart(a, b) -> float:
    """How far apart two pictures are, in counts a pixel, once `b` is as bright as `a`: a camera's exposure settles over
    its pictures, so two cameras at different rates are at different exposures while the light changes."""
    a, b = ((_picture(p) / 255) ** 2.2 for p in (a, b))  # linear, where an exposure is one factor
    plain = (np.maximum(a, b) < 0.6).all(axis=-1) & (np.minimum(a, b) > 0.05).all(axis=-1)  # not burnt out, nor too dark
    gain = np.median(a[plain] / b[plain]) if plain.any() else 1.0
    return float(255 * np.abs(a ** (1 / 2.2) - np.minimum(b * gain, 1.0) ** (1 / 2.2)).mean())


def _watched(page) -> dict:
    text = page.read_text(encoding="utf-8")
    start = text.index("const D = ") + len("const D = ")
    return json.loads(text[start:text.index(";\n", start)].replace("<\\/", "</"))


def test_rtb_watch_eyes_draws_a_robots_camera_again_as_it_saw_the_trial(tmp_path, capsys):
    """Ten pictures a second, beside the trial's folder, each within 3 counts a pixel of the trial's own of that
    moment, where one a second later is 40 away. A draw that stops halfway leaves none that the page takes as drawn,
    and the trial's own pictures come first. The page says which it has."""
    from urllib.parse import unquote

    from rtb.__main__ import main
    from rtb.mujoco.plant import MujocoPlant

    run = tmp_path / "run"
    with closing(MujocoPlant(render=True, record_dir=run)) as plant:
        plant.on_exposure = lambda frame: None  # simulated time waits for each picture
        run_episode(plant, _short(4.0, "holybro_x500"), 0, RouteReference(), out_dir=run, stop_on_success=False)
    kept = run / "eyes" / "front"
    in_run = {round(row["t"], 2): row["file"]
              for row in map(json.loads, (kept / "index.jsonl").read_text().splitlines())}
    shutil.move(run / "eyes", tmp_path / "kept")
    in_run = {t: tmp_path / "kept" / "front" / file for t, file in in_run.items()}
    capsys.readouterr()
    assert main(["watch", str(run), "--eyes"]) == 0
    assert "not in it" not in capsys.readouterr().err
    drawn = tmp_path / "run.eyes" / "front"
    after = {round(row["t"], 2): drawn / row["file"]
             for row in map(json.loads, (drawn / "index.jsonl").read_text().splitlines())}
    assert len(after) >= 39 and min(after) == 0.0 and max(after) >= 3.9, sorted(after)
    both = sorted(t for t in in_run if t in after and t >= 1.0)  # in flight: on the floor every picture is the same
    assert len(both) >= 15, (sorted(in_run), sorted(after))
    same = [_apart(after[t], in_run[t]) for t in both]
    other = [_apart(after[t], in_run[u]) for t, u in zip(both, both[5:])]
    assert max(same) < 3.0 and min(other) > 5 * max(same), (same, other)
    [side] = _watched(tmp_path / "run.html")["sides"]
    eye = side["eye"]
    assert eye["in_run"] is False and not side["eye_undrawn"]
    # the page reads the pictures themselves, from beside it: each by its time, and no video made of them
    assert [tmp_path / unquote(file) for file in eye["files"]] == [after[t] for t in sorted(after)]
    assert [round(t, 2) for t in eye["t"]] == sorted(after) and not list(tmp_path.rglob("*.mp4"))
    stopped = tmp_path / "stopped"
    shutil.copytree(run, stopped)
    poses = stopped / "world" / "poses.jsonl"
    lines = poses.read_text().splitlines()
    k = next(n for n, line in enumerate(lines) if json.loads(line).get("t", 0.0) >= 2.0)
    row = json.loads(lines[k])
    lines[k] = json.dumps({**row, "bodies": []})  # the draw fails here, half done
    poses.write_text("\n".join(lines) + "\n")
    assert main(["watch", str(stopped), "--eyes"]) == 2
    assert "inhomogeneous" in capsys.readouterr().err
    assert main(["watch", str(stopped)]) == 0
    assert f"`rtb watch {stopped} --eyes` draws it afterwards" in capsys.readouterr().err
    [side] = _watched(tmp_path / "stopped.html")["sides"]
    assert side["eye"] is None and side["eye_undrawn"] is True
    shutil.move(tmp_path / "kept", run / "eyes")
    assert main(["watch", str(run)]) == 0
    assert capsys.readouterr().err == ""
    [side] = _watched(tmp_path / "run.html")["sides"]
    assert side["eye"]["in_run"] is True and not side["eye_undrawn"]
    assert [tmp_path / unquote(file) for file in side["eye"]["files"]][0].parent == kept


def test_a_cameras_record_in_a_folder_used_again_holds_its_own_pictures_alone(tmp_path):
    from types import SimpleNamespace

    from rtb.render import camera as cameras

    for frames in (3, 2):
        cameras.begin_record(tmp_path, ["front", "wrist"])
        camera = SimpleNamespace(recorded=0, record_dir=tmp_path, name="front", views=[{"name": "wrist"}])
        for n in range(frames):
            cameras.Camera._record(camera, 0.2 * n, {name: name.encode() for name in ("front", "wrist")}, ".jpg", 1.0)
        (tmp_path / "seen.json").touch()  # another's file there, not the camera's to remove
    for folder in (tmp_path / "front", tmp_path / "wrist"):
        rows = [json.loads(line) for line in (folder / "index.jsonl").read_text().splitlines()]
        assert [(row["t"], row["file"]) for row in rows] == [(0.0, "00000.jpg"), (0.2, "00001.jpg")]
        assert {p.name: p.read_bytes() for p in folder.glob("*.jpg")} == dict.fromkeys(
            ("00000.jpg", "00001.jpg"), folder.name.encode())
    assert (tmp_path / "seen.json").exists()


@pytest.mark.clock  # a live trial whose camera falls behind is void, and ends
def test_a_live_trial_keeps_the_pictures_its_cameras_drew(tmp_path, held_lekiwi):
    from rtb.mujoco.plant import MujocoPlant
    from tests.live import Ask, living

    case, out = _short(1.0), tmp_path / "out"
    with living(MujocoPlant(render=True, record_dir=out), case, out_dir=out) as (at, _), Ask(at["robot"]) as ask:
        assert ask("status")["over"] is False
    for eye in ("front", "wrist"):
        folder = out / "eyes" / eye
        rows = [json.loads(line) for line in (folder / "index.jsonl").read_text().splitlines()]
        # five a second through the limit and the window that judges a solver which never closed, and the one at 0
        assert abs(len(rows) - (case.limit_s + case.claim_window_s) * 5) <= 3, (eye, len(rows))
        assert all((folder / row["file"]).exists() for row in rows)


def test_rtb_dev_export_writes_the_trial_whole_as_an_mcap_a_reader_from_the_specification_takes(flown, capsys):
    """The reader is tests/mcap_spec.py. On the trial's clock: the scene once, then for every line of the record where
    the robot, its base and its camera were, the referee's facts and the senses; every command; and the result and
    trial.json as metadata. A trial that kept no pictures has no camera topic, even when they are asked for."""
    from mcap_spec import read

    from rtb.__main__ import main

    run, world = flown, flown / "world"
    capsys.readouterr()
    assert main(["dev", "export", str(run), "--frames"]) == 0
    out = run.resolve().parent / "run.mcap"
    assert capsys.readouterr().out.startswith(f"{out} (")
    f = read(out)

    def lines(path):
        return [row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if "t" in row]

    scene, poses = json.loads((world / "scene.json").read_text(encoding="utf-8")), lines(world / "poses.jsonl")
    index = json.loads((world / "senses" / "index.json").read_text(encoding="utf-8"))
    senses = lines(world / "senses" / "state.jsonl")
    streams = [s["name"] for s in index["streams"]]
    assert f.schemas == {"/world": "foxglove.SceneUpdate", "/tf": "foxglove.FrameTransforms",
                         "/referee": "rtb.Referee", **{f"/senses/{s}": "rtb.Senses" for s in streams},
                         "/commands": "rtb.Command"}, f.schemas
    [(t0, plan)] = f.messages["/world"]
    assert t0 == 0 and len(plan["entities"][0]["cubes"]) == len(scene["plan"]["boxes"]) > 10
    frames = f.messages["/tf"]
    assert [t for t, _ in frames] == [round(p["t"] * 1e9) for p in poses] and len(frames) > 100
    for (_, msg), line in zip(frames, poses):
        by = {tf["child_frame_id"]: tf for tf in msg["transforms"]}
        robot, q = by["robot"]["translation"], by["robot"]["rotation"]
        assert [robot["x"], robot["y"], robot["z"]] == line["robot"][:3], line["t"]
        assert abs(math.remainder(2 * math.atan2(q["z"], q["w"]) - line["robot"][3], math.tau)) < 1e-6, line["t"]
        root, q = by["robot/0"]["translation"], by["robot/0"]["rotation"]  # its base body, recorded apart, is there
        yaw = math.atan2(2 * (q["w"] * q["z"] + q["x"] * q["y"]), 1 - 2 * (q["y"] ** 2 + q["z"] ** 2))
        assert np.allclose([root["x"], root["y"], root["z"]], line["robot"][:3], atol=2e-3), line["t"]
        assert abs(math.remainder(yaw - line["robot"][3], math.tau)) < 2e-3, line["t"]
        c = by["robot/camera"]["rotation"]  # its optical z, ahead, is the recorded camera's backward axis turned
        ahead = [2 * (c["x"] * c["z"] + c["y"] * c["w"]), 2 * (c["y"] * c["z"] - c["x"] * c["w"]),
                 1 - 2 * (c["x"] ** 2 + c["y"] ** 2)]
        backward = np.reshape(line["camera"][3:12], (3, 3))[:, 2]
        assert np.allclose(ahead, -backward, atol=1e-3), (line["t"], ahead, backward)
        assert len(msg["transforms"]) == 1 + len(line["bodies"]) + len(line["movers"]) + 1
    referee = f.messages["/referee"]
    assert [(t, m["done"], m["progress"]) for t, m in referee] == [(t, p["done"], p["progress"])
                                                                    for (t, _), p in zip(frames, poses)]
    for s in streams:
        assert [m for _, m in f.messages[f"/senses/{s}"]] == [{"t": row["t"], "value": row[s]} for row in senses], s
    logged = lines(world / "commands.jsonl")
    assert [m for _, m in f.messages["/commands"]] == logged and len(logged) > 0
    assert json.loads(f.metadata["result"]["json"]) == json.loads((world / "result.json").read_text(encoding="utf-8"))
    assert json.loads(f.metadata["trial"]["json"])["case"]["id"] == "h1-go"
