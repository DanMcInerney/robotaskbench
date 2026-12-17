"""What a trial keeps of what happened in it (rtb/record): a Crazyflie's senses against its world, the trial as a
page and as an MCAP file beside its folder (`rtb watch`, `rtb dev export`), and an agent's trial keeping the pictures
its camera drew and it was shown, with no video made of them.

Skipped without Blender (the visual model's build) or the downloaded assets, like test_render.py.
"""

import json
import math
import shutil
import threading
import time

import numpy as np
import pytest

from rtb.blender import blender_exe
from rtb.core.references.route import RouteReference
from rtb.core.bridge import serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.pairs import case_for
from rtb.core.runner import run_episode
from rtb.core.world import REPO, WorldMap

CASE = REPO / "cases" / "h1-go.yaml"


def _ready() -> str | None:
    if blender_exe() is None:
        return "Blender is not installed"
    try:
        from rtb.blender.scene import scene_payload

        scene_payload(WorldMap.load("house"))
    except FileNotFoundError as e:
        return f"assets are not downloaded ({e})"
    return None


pytestmark = [pytest.mark.skipif(_ready() is not None, reason=str(_ready())), pytest.mark.xdist_group("render")]


def _short(seconds: float, robot: str = "lekiwi"):  # a robot whose camera streams from the start (held: `held_lekiwi`)
    case = case_for(CASE, robot)
    return case.model_copy(update={"limit_s": seconds})


@pytest.fixture(scope="module")
def crazyflie_run(tmp_path_factory):
    """The folder of one run of the Crazyflie in this process, flying the scripted route for 6 s."""
    from rtb.mujoco.plant import MujocoPlant

    run = tmp_path_factory.mktemp("crazyflie") / "run"
    plant = MujocoPlant()
    try:
        run_episode(plant, _short(6.0, "crazyflie"), 0, RouteReference(), out_dir=run, stop_on_success=False)
    finally:
        plant.close()
    return run


def test_a_trials_record_names_its_robots_package_and_rtbs_tree_as_they_were(crazyflie_run):
    """trial.json holds what makes its trial again (rtb/record's `write_trial`): its robot by name, level and its
    package's digest, its player, its seed, and RTB's tree as the trial began. Until 2 December 2026 no
    test read them from a trial."""
    from rtb import robots
    from rtb.core.provenance import stamp

    trial = json.loads((crazyflie_run / "trial.json").read_text(encoding="utf-8"))
    assert trial["robots"] == {"robot": {"name": "crazyflie", "level": "firmware",
                                         "digest": robots.digest("crazyflie")}}, trial["robots"]
    made = stamp()
    assert trial["rtb"] == {"tree": made["tree_fingerprint"]}, trial["rtb"]
    assert (trial["players"], trial["seed"]) == ({"robot": RouteReference().name}, 0), trial


def test_a_crazyflies_episode_leaves_the_senses_its_firmware_was_given(crazyflie_run):
    """The Crazyflie in this process, flying the scripted route: its index names the Multi-ranger, the Flow deck, the IMU
    and the battery, and every line carries each of them. The Flow deck's height is the drone's height in its poses
    where its VL53L1x reports one, which it does always within 0.76 m, ST's reach for its medium mode in strong
    ambient light on a grey target. Higher, near the mode's reach in the house's light, a measurement may find no
    target: on this route, which climbs to about 1.9 m, 4 of the chip's 55 answers above 1.7 m found none, all above
    1.91 m, which left 1 of the 24 flying lines without a height; 3 such lines are allowed, so a chip that goes blind high up fails. The up
    ranger's range is the rest of the way to the house's ceiling (its layout's) from a height the drone had in the
    100 ms before the line: the firmware reads the Multi-ranger every 100 ms (multiranger.c's mrTask), and a line has
    its newest range, so on take-off, at about 1 m/s, it can trail the line's height by up to 100 mm."""
    from rtb.core.world_layout import layout_of

    run = crazyflie_run / "world"
    index = json.loads((run / "senses" / "index.json").read_text(encoding="utf-8"))
    names = [s["name"] for s in index["streams"]]
    assert names == ["ranges", "flow", "imu", "battery"] and index["robot"] == "crazyflie", index
    ranges = index["streams"][0]
    assert len(ranges["names"]) == len(ranges["mounts"]) == 5 and ranges["mounts"][ranges["names"].index("up")] is None
    sensed = [json.loads(line) for line in (run / "senses" / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sensed[-1]["over"] and sensed[-1]["dropped"] == 0 and sensed[-1]["lines"] == len(sensed) - 1
    rows = sensed[:-1]
    assert abs(len(rows) - 30) <= 1 and all(set(row) == {"t", *names} and len(row["ranges"]) == 5 for row in rows)
    poses = {p["t"]: p["robot"] for p in map(json.loads, (run / "poses.jsonl").read_text(encoding="utf-8").splitlines())
             if "t" in p}
    ceiling_mm = 1000 * layout_of(WorldMap.load("house")).lid_z()
    flying = [(row, poses[row["t"]][2] * 1000) for row in rows if poses[row["t"]][2] > 0.3]
    assert len(flying) >= 10, len(flying)
    no_height = [(row["t"], z_mm) for row, z_mm in flying if row["flow"]["height"] is None]
    assert len(no_height) <= 3 and all(z_mm > 760 for _, z_mm in no_height), ("flying lines with no height",
                                                                             no_height)
    for row, z_mm in flying:  # within a VL53L1x's error and its mount's offset
        height = row["flow"]["height"]
        assert height is None or abs(height - z_mm) < 60, (row["t"], row["flow"], z_mm)
        up = row["ranges"][ranges["names"].index("up")]
        since = [1000 * p[2] for t, p in poses.items() if row["t"] - 0.1 - 1e-6 <= t <= row["t"]]
        assert up is not None and min(since) - 60 < ceiling_mm - up < max(since) + 60, (row["t"], up, since,
                                                                                        ceiling_mm)


def test_rtb_watch_writes_a_lone_trials_page_beside_it_with_its_robot_where_its_poses_had_it(crazyflie_run, capsys):
    """`rtb watch` on a lone solver's trial writes its page beside its folder, `<trial>.html`, and adds nothing to the
    folder: one side, the robot, a flyer at its level, at every tick where the trial's poses had it, with the house's
    study, its goal, drawn where the world has it (worlds/house.yaml) and the trial's end told as no success, since
    6 s is short of the route. The Crazyflie has its camera and the trial, which did not render, kept no pictures: the
    page has no camera and is told to say so, and the command says so after the page's path, with the command that
    draws it."""
    from rtb.__main__ import main

    before = sorted(crazyflie_run.rglob("*"))
    capsys.readouterr()
    assert main(["watch", str(crazyflie_run)]) == 0
    said = capsys.readouterr()
    page = crazyflie_run.resolve().parent / "run.html"
    assert said.out.startswith(f"{page} (") and sorted(crazyflie_run.rglob("*")) == before
    assert said.err == (f"note: the robot's camera is not in it: the trial kept no pictures. `rtb watch "
                        f"{crazyflie_run} --eyes` draws it afterwards from the record\n")
    d = _watched(page)
    poses = {p["t"]: p["robot"] for p in
             map(json.loads, (crazyflie_run / "world" / "poses.jsonl").read_text(encoding="utf-8").splitlines())
             if "t" in p}
    assert not d["match"] and d["outcome"] == "no success" and len(poses) > 100
    [side] = d["sides"]
    assert side["entity"] == "robot" and side["flyer"] and side["kit"] == "crazyflie" and side["success"] is False
    assert side["level"] == "firmware"
    assert side["eye"] is None and side["eye_undrawn"] is True
    assert dict(zip(d["frames"]["t"], d["frames"]["robots"]["robot"])) == poses
    study = WorldMap.load("house").region("study")
    [goal] = side["goals"]
    assert goal["region"] == "study" and not goal["kept_out"]
    assert goal["min"] == [float(v) for v in study.min[:2]] and goal["max"] == [float(v) for v in study.max[:2]]
    assert [e["kind"] for e in d["events"]] == ["start", "end"] and d["events"][-1]["text"] == "end: no success"


def test_a_trials_page_shows_the_void_its_gate_found(crazyflie_run, tmp_path, capsys):
    """The page says a trial is void by the one rule (rtb/core/voids.py), from the void its gate found."""
    from rtb.__main__ import main

    run = tmp_path / "run"
    shutil.copytree(crazyflie_run, run)
    result = json.loads((run / "world" / "result.json").read_text(encoding="utf-8"))
    void = {"failure": "world_late", "t_s": 1.4, "why": "the world was 80 ms late"}
    result["plant"] = {**result["plant"], "gate": {"void": void, "scored": [], "worst": {}}}
    (run / "world" / "result.json").write_text(json.dumps(result), encoding="utf-8")
    assert main(["watch", str(run)]) == 0
    capsys.readouterr()
    assert _watched(tmp_path / "run.html")["void"] == void


def test_rtb_watch_says_nothing_of_a_camera_the_case_turned_off(tmp_path, capsys):
    """A Crazyflie whose case turns its camera off (`camera: false`) had none in its trial, so none is missing
    from its page: `rtb watch` prints the page's path alone, and the page is not told to say a camera is not there."""
    from rtb.__main__ import main
    from rtb.mujoco.plant import MujocoPlant

    run = tmp_path / "run"
    plant = MujocoPlant()
    try:
        run_episode(plant, _short(1.0, "crazyflie").with_options({"camera": False}), 0, RouteReference(), out_dir=run,
                    stop_on_success=False)
    finally:
        plant.close()
    capsys.readouterr()
    assert main(["watch", str(run)]) == 0
    said = capsys.readouterr()
    assert said.out.startswith(f"{tmp_path.resolve() / 'run.html'} (") and said.err == ""
    [side] = _watched(tmp_path / "run.html")["sides"]
    assert side["eye"] is None and side["eye_undrawn"] is False


def _picture(path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=float)


def _watched(page) -> dict:
    text = page.read_text(encoding="utf-8")
    start = text.index("const D = ") + len("const D = ")
    return json.loads(text[start:text.index(";\n", start)].replace("<\\/", "</"))


def test_rtb_watch_eyes_draws_a_robots_camera_from_the_record_as_the_camera_drew_it_in_the_trial(tmp_path, capsys):
    """A Crazyflie flies h1-go's route for 4 s with its camera drawn, so its trial keeps the camera's pictures
    (`eyes/front/`). With those moved aside, `rtb watch --eyes` draws the camera's view again from the record alone,
    beside the trial's folder (`<trial>.eyes/front/`): ten pictures a second of the trial, each as the camera drew that
    moment in the trial (the same renderer, from poses the record keeps to 0.1 mm: 1.0 count a pixel apart at most on
    23 November 2026, where the picture a second later is 22 away), and the page has them as the robot's camera, said
    to be drawn afterwards. A draw stopped halfway (a line of the record it cannot put in place, at 2 s) leaves no
    pictures the page takes as drawn. With the trial's own pictures back, the page has those instead, said to be drawn
    in the trial. Only the page with no pictures is said to lack its camera, by the page and by the command: not the
    one `--eyes` drew, nor the one with the trial's own."""
    from urllib.parse import unquote

    from rtb.__main__ import main
    from rtb.mujoco.plant import MujocoPlant

    run = tmp_path / "run"
    plant = MujocoPlant(render=True, record_dir=run)
    try:
        run_episode(plant, _short(4.0, "crazyflie"), 0, RouteReference(), out_dir=run, stop_on_success=False)
    finally:
        plant.close()
    kept = run / "eyes" / "front"
    in_run = {round(row["t"], 2): row["file"]
              for row in map(json.loads, (kept / "index.jsonl").read_text().splitlines())}
    assert len(in_run) >= 15, len(in_run)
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
    assert len(both) >= 8, (sorted(in_run), sorted(after))
    same = [float(np.abs(_picture(after[t]) - _picture(in_run[t])).mean()) for t in both]
    other = [float(np.abs(_picture(after[t]) - _picture(in_run[u])).mean()) for t, u in zip(both, both[5:])]
    assert max(same) < 2.0 and min(other) > 3 * max(same), (same, other)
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
    assert "IndexError" in capsys.readouterr().err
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
    """A camera records three pictures into a robot's `eyes/`, and then another records two there, as
    `python -m rtb.trial --run-dir DIR` twice does: each of its cameras' folders holds the second's two rows and two
    pictures. Until 30 November 2026 it held five rows over three pictures, the first run's rows naming pictures the
    second had replaced."""
    from types import SimpleNamespace

    from rtb.render import camera as cameras

    eyes = tmp_path / "eyes"

    def recorded(frames: int) -> None:
        cameras.begin_record(eyes, ["front", "wrist"])
        camera = SimpleNamespace(recorded=0, record_dir=eyes, name="front", views=[{"name": "wrist"}])
        for n in range(frames):
            cameras.Camera._record(camera, 0.2 * n, [b"front", b"wrist"], ".jpg", 1.0)

    recorded(3)
    (eyes / "seen.json").write_text("[0.0]")  # another's file there: not the camera's to remove
    recorded(2)
    for folder in (eyes / "front", eyes / "wrist"):
        rows = [json.loads(line) for line in (folder / "index.jsonl").read_text().splitlines()]
        assert [row["file"] for row in rows] == ["00000.jpg", "00001.jpg"], rows
        assert [row["t"] for row in rows] == [0., .2]
        assert all((folder / row["file"]).read_bytes() == folder.name.encode() for row in rows)
        assert sorted(p.name for p in folder.glob("*.jpg")) == ["00000.jpg", "00001.jpg"]
    assert (eyes / "seen.json").exists()


def test_an_agents_trial_keeps_the_pictures_its_camera_drew_and_it_was_shown(tmp_path, held_lekiwi):
    from rtb.mujoco.plant import MujocoPlant

    case = _short(3.0)
    plant = MujocoPlant(render=True, record_dir=tmp_path)
    # a socket file of the test's own, not a free port: the bridge binds only after the plant's reset, which may wait
    # minutes for a GPU that is busy, and a port free when looked up can by then be another process's server, which
    # would answer this client in the bridge's place (the batch's merge run, 22 November)
    endpoint = f"ipc://{tmp_path}/bridge"
    out = {}
    # the camera's renderer may wait for a GPU other work keeps busy (rtb/render/health.py), so the bridge's
    # first reply may too
    server = threading.Thread(target=lambda: out.update(r=serve_episode(
        plant, case, 0, endpoint=endpoint, out_dir=tmp_path, linger_s=0.2, first_request_timeout_s=700)), daemon=True)
    server.start()
    client = BridgeClient(endpoint, timeout_ms=700_000)
    try:
        client.ask("hello")
        for _ in range(4):
            client.observe()
            time.sleep(0.5)
        client.observe(image=False)  # not shown: must not count as seen
        server.join(timeout=30)
    finally:
        client.disconnect()
        plant.close()
    front = tmp_path / "eyes" / "front"  # LeKiwi's first camera; its wrist camera's are in eyes/wrist
    rows = [json.loads(line) for line in (front / "index.jsonl").read_text().splitlines()]
    # the 3 s limit, then the claim window that judges a client that never closed (the world runs on), at 5 frames
    # a second, plus the one at t = 0
    frames = (case.limit_s + case.claim_window_s) * 5
    assert frames - 3 <= len(rows) <= frames + 2, (len(rows), frames)
    assert all((front / row["file"]).exists() for row in rows)
    assert (tmp_path / "eyes" / "wrist" / "index.jsonl").exists()
    seen = json.loads((tmp_path / "eyes" / "seen.json").read_text())
    assert 1 <= len(seen) <= 4 and set(seen) <= {row["t"] for row in rows}
    assert out["r"]["camera_frames_seen"] == len(seen)
    assert not list(tmp_path.rglob("*.mp4")), "no video is made of a trial: its pictures are its record"


def test_rtb_dev_export_writes_the_trial_whole_as_an_mcap_a_reader_from_the_specification_takes(crazyflie_run,
                                                                                                  capsys):
    """`rtb dev export` on a lone trial's folder writes `<trial>.mcap` beside it, which a reader written from MCAP's
    specification alone takes (tests/mcap_spec.py: every record, chunk and index where the file says). In it, on the
    trial's clock: the world's walls and furniture once, as the record draws them; a frame message for every line of
    poses.jsonl, the robot where its poses had it (and its base body, recorded apart, with it) and its camera looking
    where the record's camera looked; the referee's running facts at every line; each stream of the senses at every
    line, as the trial gave it; every command the trial logged; and its result and trial.json as metadata. A trial that
    kept no pictures has no camera topic, even when they are asked for."""
    from mcap_spec import read

    from rtb.__main__ import main

    run, world = crazyflie_run, crazyflie_run / "world"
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
