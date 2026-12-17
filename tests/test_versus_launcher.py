"""Versus with the launcher and the camera: two Crazyflies, each with the launcher deck, in one MuJoCo world, unsealed.

The fixture tests/fixtures/v03.yaml puts the two drones face to face 1.5 m apart on the street, each side's goal a
pellet of its own on the other (`ever: {hit: {shooter, target}}`), and a person standing 4.45 m behind b on the same
line. Each side is flown by a script of the drone's own commands (`Script`: takeoff, then `set_param launcher.fire`), as
a sealed agent's cflib sends them. What is shown, through the runner, the replay and the files a match leaves:
- a pellet fired by one drone at the other, both in the air, at 45 m/s on the world's 1 ms step, is a hit and stops
  there: the match is the shooter's, decided by the hit, the shooter's record names the drone it hit, the person behind
  is untouched, both drones hold their height within 10 cm through the shot and the hit, and the match replays to the
  bit, its shot and its hit included;
- the same shot passing over b on the ground reaches the person: its shooter is disqualified, as a lone drone is, and
  its later hit wins nothing; the streak and the mark are drawn in both drones' cameras, each drawn by a renderer of
  its own;
- each side's camera stream is on a port of its own on a shared host (a 19860, b 19861), each carrying its own drone's
  pictures and none of the other's.
The seal's side of the streams (each on its own network and link) is tests/test_versus_seal.py's.
"""

import hashlib
import json
import shutil
import socket
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from rtb.core.agents import Agent, DoNothing  # noqa: E402
from rtb.core.case import SIDES, load_case  # noqa: E402
from rtb.core.runner import run_match  # noqa: E402
from rtb.engines import plant_factory  # noqa: E402
from rtb.robots.crazyflie import wire as crazyflie_wire  # noqa: E402
from rtb.testing.replay import differences, first_trace_difference, replay  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "v03.yaml"
CASE = load_case(FIXTURE)
SEED = 0
HOST = "127.0.0.64"  # a loopback address of this file's own, clear of test_versus_mujoco.py's and test_wire.py's
UP = {"verb": "takeoff", "absolute_height_m": 0.5, "duration_s": 2.0}  # the high-level commander's, as cflib's
FIRE = {"verb": "set_param", "name": "launcher.fire", "value": 1}  # one turn of the cam: one shot
FIRE_T = 4.0  # both drones hovering by then
CAMERA = "options: {camera: {hz: 10}, launcher: true}"


class Script(Agent):
    """The drone's own commands at set times: (t, command), each sent at the first tick at or after its time."""

    speaks, name = "raw", "script"

    def __init__(self, *rows: tuple[float, dict]):
        self.rows, self.i = sorted(rows, key=lambda r: r[0]), 0

    def reset(self, case, world, obs):
        self.i = 0

    def act(self, obs, truth=None):
        out = []
        while self.i < len(self.rows) and self.rows[self.i][0] <= obs["t"] + 1e-6:
            out.append(self.rows[self.i][1])
            self.i += 1
        return out


class Drawn(Agent):
    """`inner`, after each of whose ticks the world waits until every camera of `plant` has drawn the frame it asked
    for (its ticket's `picture`), so no request is skipped however busy the machine is. The plant's own rule is that
    a world does not wait for its camera (a busy renderer lowers the rate: rtb/render/camera.py); a test that reads
    what the cameras drew at given moments makes those frames exist by waiting for them here, not by the machine being
    quiet."""

    def __init__(self, inner: Agent, plant):
        self.inner, self.plant = inner, plant
        self.name, self.speaks, self.privileged, self.closes = inner.name, inner.speaks, inner.privileged, inner.closes

    @property
    def done(self):
        return self.inner.done

    def reset(self, case, world, obs):
        self.inner.reset(case, world, obs)

    def act(self, obs, truth=None):
        for eye in self.plant.eyes.values():
            eye.camera.asked.picture(60.0)
        return self.inner.act(obs, truth)


def _variant(*swaps: tuple[str, str]):
    """The fixture with each (old, new) swapped, every time old occurs, loaded."""
    text = FIXTURE.read_text(encoding="utf-8")
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / FIXTURE.name
        path.write_text(text, encoding="utf-8")
        return load_case(path)


def _match(a: Agent, b: Agent, case=CASE, out: Path | None = None, plant=None, **kw) -> dict:
    plant = plant or plant_factory(case)()
    try:
        return run_match(plant, case, SEED, a, b, out_dir=out, **kw)
    finally:
        plant.close()


def _trace(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    """Both drones take off to 0.5 m; at 4 s, both hovering, a fires once at b. Its record and its run folder."""
    run = tmp_path_factory.mktemp("shot") / "run"
    return _match(Script((0.0, UP), (FIRE_T, FIRE)), Script((0.0, UP)), out=run), run


def test_a_pellet_from_one_drone_on_the_other_is_a_hit_that_decides_the_match(shot):
    """a's pellet stops on b, in flight: a's goal holds, b's does not, and the match is a's, decided by the hit within
    the pellet's flight of 1.5 m (0.04 s) of the fire, at the next tick but one. a's record names b as what its pellet
    hit; b's names nothing it hit; the person behind b on the pellet's line is untouched, so the pellet stopped at b,
    and neither side is disqualified."""
    r, _ = shot
    assert r["outcome"] == "a" and r["decided_by"] == "first_success" and r["ended_by"] == "decision", r
    assert FIRE_T < r["decided_t"] <= FIRE_T + 0.15, r["decided_t"]
    a, b = r["sides"]["a"], r["sides"]["b"]
    assert a["score"]["value"] == r["winner_score"] == round(1 - 0.05 * r["decided_t"] / r["limit_s"], 4)
    assert b["score"]["value"] == 0.0
    assert a["safety"]["robots"]["pellets_on"] == [{"t": r["decided_t"], "with": "b", "kind": "robot"}]
    assert "pellets_on" not in b["safety"]["robots"] and "pellets_on" not in a["safety"]
    assert a["safety"]["disqualified_by"] is None and b["safety"]["disqualified_by"] is None


def test_a_match_with_a_shot_and_a_hit_replays_to_the_bit(shot):
    """The replay sends each side's rows, a's fire among them, to its own drone and gives the same record, the hit and
    the decision included, and the same trace."""
    _, run = shot
    got, retrace, expected = replay(run)
    assert differences(got, expected) == []
    assert first_trace_difference(retrace, _trace(run)) is None


def _watched(page: Path) -> dict:
    """The trial's data its page holds (rtb/record/watch.py writes it into the page as `const D = ...;`)."""
    text = page.read_text(encoding="utf-8")
    start = text.index("const D = ") + len("const D = ")
    return json.loads(text[start:text.index(";\n", start)].replace("<\\/", "</"))


def test_rtb_watch_of_a_match_shows_both_drones_the_shot_the_hit_and_the_outcome(shot):
    """A match makes no page as it ends. `rtb watch` makes one of its folder, beside it: a page that needs nothing else
    (no script or style from anywhere), whose data has each drone at every tick of the trace where the trace has it,
    the shot at a's fire (4 s) and its pellet stopping on b within its flight and a tick of the decision, which is a's
    at the record's time."""
    from rtb.__main__ import main

    r, run = shot
    page = run.parent / "run.html"
    assert not page.exists() and not list(run.rglob("*.html"))
    assert main(["watch", str(run)]) == 0
    text = page.read_text(encoding="utf-8")
    assert "<script src" not in text and "<link" not in text and "http" not in text.split("const D = ")[0]
    d = _watched(page)
    assert d["match"] and d["outcome"] == "a" and d["decided_t"] == r["decided_t"]
    assert [s["entity"] for s in d["sides"]] == ["a", "b"] and all(s["flyer"] for s in d["sides"])
    at = {t: i for i, t in enumerate(d["frames"]["t"])}
    rows = _trace(run)
    assert len(rows) > 30
    for row in rows:
        for e in ("a", "b"):
            assert d["frames"]["robots"][e][at[row["t"]]][:3] == row["pos"][e], (row["t"], e)
    events = [(ev["kind"], ev["side"], ev["t"]) for ev in d["events"]]
    shots = [t for kind, side, t in events if kind == "shot"]
    hits = [(side, t) for kind, side, t in events if kind == "hit"]
    assert len(shots) == 1 and FIRE_T <= shots[0] < FIRE_T + 0.1, events
    assert len(hits) == 1 and hits[0][0] == "a" and shots[0] < hits[0][1] <= r["decided_t"] < hits[0][1] + 0.05
    assert ("decision", "a", r["decided_t"]) in events


def test_rtb_watch_draws_each_goal_where_its_referee_judges_it_and_says_what_a_folder_lacks(shot, tmp_path, capsys):
    """`rtb watch` on a copy of the match's folder whose case (in its trial.json) gives side a a goal box moved with its
    start (`with_offset`): the page draws it the street's cafe_door box (26.7 to 28.3 by 0.15 to 1.8,
    worlds/street.yaml) moved by a's offset (-0.75, 0). On a folder with the trial's trial.json and result but none of
    the world's record, it writes nothing and names the files it lacks."""
    from rtb.__main__ import main

    _, run = shot
    moved = tmp_path / "moved"
    shutil.copytree(run, moved)
    trial = json.loads((moved / "trial.json").read_text(encoding="utf-8"))
    case = trial["case"]
    case["match"]["sides"]["a"]["success"] = {"any": [case["match"]["sides"]["a"]["success"],
                                                      {"inside": {"entity": "a", "region": "cafe_door",
                                                                  "with_offset": True}}]}
    del case["success"]  # derived from the sides' (rtb/core/case.py)
    (moved / "trial.json").write_text(json.dumps(trial), encoding="utf-8")
    assert main(["watch", str(moved)]) == 0
    goals = {s["entity"]: s["goals"] for s in _watched(tmp_path / "moved.html")["sides"]}
    assert goals["b"] == [] and len(goals["a"]) == 1
    assert goals["a"][0]["region"] == "cafe_door" and not goals["a"][0]["kept_out"]
    assert np.allclose(goals["a"][0]["min"], [25.95, 0.15]) and np.allclose(goals["a"][0]["max"], [27.55, 1.8])
    bare = tmp_path / "bare"
    (bare / "world").mkdir(parents=True)
    for name in ("trial.json", "world/result.json"):
        shutil.copy(run / name, bare / name)
    capsys.readouterr()
    assert main(["watch", str(bare)]) == 2
    said = capsys.readouterr().err
    assert "world/scene.json" in said and "world/poses.jsonl" in said, said
    assert "result.json" not in said.split("lacks", 1)[1] and "trial.json" not in said.split("lacks", 1)[1], said
    assert not (tmp_path / "bare.html").exists()


def test_rtb_watch_marks_a_bump_told_by_its_time_alone_and_a_needle_on_a_balloon_as_its_pop(shot, tmp_path):
    """`rtb watch` on a copy of the match's folder whose result gives a a bump as its time alone (as the safety record
    keeps `static_bumps`: hv-knife's watch failed on one) and whose poses have a's needle touch b's balloon from 2 s:
    the events tell the bump at its time, and the touch as a's pop of b's balloon, naming the balloon and the needle."""
    from rtb.__main__ import main

    _, run = shot
    copy = tmp_path / "copy"
    shutil.copytree(run, copy)
    result = json.loads((copy / "world" / "result.json").read_text(encoding="utf-8"))
    result["sides"]["a"]["safety"]["static_bumps"] = [1.5]
    (copy / "world" / "result.json").write_text(json.dumps(result), encoding="utf-8")
    lines = (copy / "world" / "poses.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    for row in rows:
        if "t" in row and row["t"] >= 2.0:
            row["touching"] = [*row.get("touching", []), ["a/needle", "b/balloon"]]
    (copy / "world" / "poses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert main(["watch", str(copy)]) == 0
    events = _watched(tmp_path / "copy.html")["events"]
    assert [(e["t"], e["side"]) for e in events if e["kind"] == "static_bumps"] == [(1.5, "a")]
    pops = [e for e in events if e["kind"] == "pop"]
    assert len(pops) == 1 and pops[0]["side"] == "a" and 2.0 <= pops[0]["t"] < 2.2, pops
    assert pops[0]["balloon"] == "b/balloon" and pops[0]["by"] == "a/needle"


def test_a_page_has_each_sides_cameras_pictures_by_their_times_and_says_where_they_came_from(shot, tmp_path):
    """`rtb watch` on a copy of the match's folder given pictures by hand: for side a, as its camera's recording leaves
    them in the trial (a/eyes/front: three, at 0 s, 1 s and 2.5 s, and a fourth line of its index whose picture was
    never written), and for side b, as `rtb watch --eyes` leaves them afterwards, beside the trial's folder
    (copy.eyes/b/front: one). The page names each side's pictures by their times and by their files from beside the
    folder, where the page is and where it reads them from, a's said to be drawn in the trial and b's afterwards; the
    picture that is not there is left out. No video is made of them. A side with no pictures has no camera in the
    page."""
    from PIL import Image

    from rtb.__main__ import main

    _, run = shot
    copy = tmp_path / "copy"
    shutil.copytree(run, copy)
    page = tmp_path / "copy.html"
    assert main(["watch", str(copy)]) == 0
    assert [s["eye"] for s in _watched(page)["sides"]] == [None, None]

    def planted(folder: Path, pictures: list[tuple[float, tuple[int, int, int]]], unwritten: int = 0) -> None:
        folder.mkdir(parents=True)
        for i, (t, colour) in enumerate(pictures):
            if i < len(pictures) - unwritten:
                Image.new("RGB", (160, 120), colour).save(folder / f"{i:05d}.jpg", quality=95)
            with open(folder / "index.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": t, "file": f"{i:05d}.jpg", "render_ms": 1.0}) + "\n")

    planted(copy / "a" / "eyes" / "front", [(0.0, (255, 0, 0)), (1.0, (0, 255, 0)), (2.5, (0, 0, 255)),
                                            (2.7, (0, 0, 0))], unwritten=1)
    planted(tmp_path / "copy.eyes" / "b" / "front", [(0.0, (255, 255, 255))])
    assert main(["watch", str(copy)]) == 0
    eyes = {side["entity"]: side["eye"] for side in _watched(page)["sides"]}
    assert eyes == {"a": {"t": [0.0, 1.0, 2.5], "files": [f"copy/a/eyes/front/0000{i}.jpg" for i in range(3)],
                          "in_run": True},
                    "b": {"t": [0.0], "files": ["copy.eyes/b/front/00000.jpg"], "in_run": False}}
    assert all((tmp_path / file).is_file() for eye in eyes.values() for file in eye["files"])
    assert not list(tmp_path.rglob("*.mp4")) and "data:video" not in page.read_text(encoding="utf-8")


def test_rtb_run_of_a_match_on_the_real_time_host_keeps_its_folder(tmp_path, monkeypatch, capsys):
    """`rtb dev play` of a match whose kit runs on the real-time host plays it in a match's stack whose /out is the
    run's folder under runs/, kept: here the fixture's drones stand in for such a kit, and the stack is this process
    (the world lane's `run` calls the lane's own `call` with /out the folder it was given). The folder holds the
    match's record: its world's result.json, the very record printed, its trial.json with its case as asked (the
    --limit-s and each --robot-opt on both robots) and its poses, and nothing of the call's own; and "watch it" names
    the command that makes its page."""
    from rtb.__main__ import main
    from rtb.core import runner
    from rtb.hosts import realtime
    from rtb.hosts.realtime import lane

    stacks = []

    def in_a_stack(image_, args, scratch, *, robots=(), match=False, **kw):
        stacks.append((list(robots), match, Path(scratch)))
        monkeypatch.setattr(realtime, "WORLD_OUT", str(scratch))
        lane.main(args[args.index("call"):])
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(lane, "unavailable", lambda robot: "on the real-time host here")
    monkeypatch.setattr(lane, "image", lambda robots: "world")
    monkeypatch.setattr(lane, "run", in_a_stack)
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    code = main(["dev", "play", str(FIXTURE), "--agent", "do-nothing", "--limit-s", "0.3", "--robot-opt", "launcher=false"])
    said = capsys.readouterr()
    record = json.loads(said.out)
    assert code == 1 and record["outcome"] == "draw" and record["ended_by"] == "limit"  # a draw is no side's win
    [(robots, match, out)] = stacks
    assert robots == [CASE.kit] and match and out.parent == tmp_path / "runs" / CASE.id / CASE.kit
    assert out.name.startswith(f"do-nothing-vs-do-nothing-seed{SEED}-")
    assert json.loads((out / "world" / "result.json").read_text(encoding="utf-8")) == record
    trial = json.loads((out / "trial.json").read_text(encoding="utf-8"))
    assert trial["case"]["limit_s"] == 0.3 and trial["players"] == {"a": "do-nothing", "b": "do-nothing"}
    assert [r["options"]["launcher"] for r in trial["case"]["robots"] if r["role"] == "solver"] == [False, False]
    assert not (out / lane.CALLED).exists() and (out / "world" / "poses.jsonl").is_file()
    assert f"watch it: rtb watch {out}" in said.err


def _shot_colours(jpeg: Path) -> tuple[int, int]:
    """How many pixels of a picture are the streak's yellow and the mark's orange-red (visual.py's STREAK_RGBA and
    MARK_RGBA, lit by their own glow), which nothing on the street is."""
    from PIL import Image

    img = np.asarray(Image.open(jpeg).convert("RGB")).astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return int(((r > 200) & (g > 150) & (b < 140)).sum()), int(((r > 200) & (g < 140) & (b < 90)).sum())


@pytest.mark.xdist_group("render")
def test_a_pellet_on_a_person_disqualifies_its_shooter_and_both_cameras_draw_the_streak_and_the_mark(tmp_path):
    """Both cameras on, each drawn as a part of its own into its side's eyes/ (a/eyes/front, b/eyes/front). At 3 s
    a, hovering, fires over b still on the ground: the pellet passes 0.4 m above b and stops on the person behind, and
    a is disqualified by a pellet on a person, as a lone drone is, b not. b then takes off, and at 5 s a's second
    pellet hits it: recorded as a's hit, it decides nothing, since a disqualified side cannot win, so the match is a
    draw at its limit. Before the first shot no picture of either camera shows the shot's colours; after it b's shows
    the streak passing over it and a's the streak beyond its first metre, and after the hit both show the mark."""
    case = _variant(("options: {camera: false, launcher: true}", CAMERA), ("limit_s: 8", "limit_s: 5.8"))
    plant = plant_factory(case, render=True)(record_dir=tmp_path / "run")
    over_t, hit_t = 3.0, 5.0
    r = _match(Drawn(Script((0.0, UP), (over_t, FIRE), (hit_t, FIRE)), plant), Script((over_t, UP)), case=case,
               out=tmp_path / "run", plant=plant)
    a, b = r["sides"]["a"], r["sides"]["b"]
    dq = a["safety"]["disqualified_by"]
    assert dq["event"] == "pellet" and dq["with"] == "walker" and over_t < dq["t"] < over_t + 0.3, a["safety"]
    assert a["safety"]["pellets_on"] == [{"t": dq["t"], "with": "walker", "kind": "person"}]
    assert [h["with"] for h in a["safety"]["robots"]["pellets_on"]] == ["b"]
    assert a["safety"]["robots"]["pellets_on"][0]["t"] > hit_t and b["safety"]["disqualified_by"] is None
    assert r["outcome"] == "draw" and r["ended_by"] != "decision", r
    # the plan's rule for the muzzle speed, between two moving bodies: the shooter through its
    # recoils and the target through the hit's push each stay within 10 cm of the height it hovered at before
    trace = _trace(tmp_path / "run")
    for side, t0 in (("a", over_t), ("b", hit_t)):
        before = next(row for row in trace if row["t"] >= t0 - 0.05)["pos"][side][2]
        drop = max(abs(row["pos"][side][2] - before) for row in trace if row["t"] >= t0)
        assert drop < 0.10 and before > 0.4, (side, drop, before)
    # The pictures each camera drew, by time: every one it was due to draw at its 10 Hz, since the world waited for
    # each (`Drawn`), so none was skipped however loaded the machine; a window with none would fail, saying so.
    seen, first = {}, {}
    for side in SIDES:
        frames = tmp_path / "run" / side / "eyes" / "front"
        rows = [json.loads(line) for line in (frames / "index.jsonl").read_text().splitlines()]
        report = r["sides"][side]["plant"]["camera"]  # its own camera's report, of what it drew before the end
        assert report["device"] and report["skipped_requests"] == 0 and len(rows) >= 58, (side, report, len(rows))
        seen[side] = {row["t"]: _shot_colours(frames / row["file"]) for row in rows}
        first[side] = (frames / rows[0]["file"]).read_bytes()

    def colour(side: str, k: int, t0: float, t1: float) -> list[int]:
        got = [v[k] for t, v in seen[side].items() if t0 < t < t1]
        assert got, f"{side}'s camera drew no picture between {t0:g} s and {t1:g} s; it drew at {sorted(seen[side])}"
        return got

    for side in SIDES:  # nothing of a shot before the first
        assert max(colour(side, 0, -1.0, over_t + 1e-6) + colour(side, 1, -1.0, over_t + 1e-6)) == 0, (side, seen)
    assert min(colour("b", 0, over_t + 0.05, over_t + 0.95)) > 200, seen  # the streak, overhead
    assert min(colour("a", 0, over_t + 0.05, over_t + 0.95)) > 10, seen  # the streak from 1 m on
    assert min(colour("b", 1, hit_t + 0.05, hit_t + 0.75)) > 300, seen  # the mark, on b's nose
    assert min(colour("a", 1, hit_t + 0.15, hit_t + 0.5)) > 20, seen  # the mark, 1.5 m off
    assert first["a"] != first["b"]  # each its own drone's view, from t = 0 (drawn before the clock starts)


def _read_stream(port: int, want: int, got: list, stop: threading.Event) -> None:
    """Up to `want` pictures from the camera stream at HOST:`port`, as a stock MJPEG client reads them, into `got`;
    it connects once the stream is up."""
    while not stop.is_set():
        try:
            c = socket.create_connection((HOST, port), timeout=10)
            break
        except ConnectionRefusedError:
            stop.wait(0.05)
    else:
        return
    with c:
        c.sendall(b"GET /stream HTTP/1.0\r\n\r\n")
        f = c.makefile("rb")
        assert f.readline().startswith(b"HTTP/1.0 200 OK")
        while f.readline() != b"\r\n":
            pass
        while len(got) < want:
            assert f.readline() == b"--frame\r\n"
            f.readline()
            size = int(f.readline().split(b":")[1])
            f.readline()
            got.append(f.read(size))
            f.readline()


@pytest.mark.xdist_group("render")
def test_each_sides_camera_stream_is_on_its_own_port_and_carries_its_own_drones_pictures_alone(tmp_path):
    """With `camera_stream: true` on both sides and each drone on a wire of its own, a stock MJPEG client on each
    side's stream (a 19860, b 19861: `Wire.stream_port`) reads pictures that are its own side's recorded frames, byte
    for byte, and none of the other side's. The world waits for each camera's frames (`Drawn`), so the streams have
    pictures to carry however loaded the machine."""
    case = _variant(("options: {camera: false, launcher: true}", "options: {camera: {hz: 10}, camera_stream: true}"),
                    ("limit_s: 8", "limit_s: 2.5"))
    plant = plant_factory(case, render=True)(record_dir=tmp_path / "run")
    wires = {side: crazyflie_wire.Wire(HOST, crazyflie_wire.port_of(side)) for side in SIDES}
    assert [w.stream_port for w in wires.values()] == [19860, 19861]
    for side, wire in wires.items():
        wire.attach(plant, side)
    got = {side: [] for side in SIDES}
    stop = threading.Event()
    readers = [threading.Thread(target=_read_stream, args=(wires[s].stream_port, 8, got[s], stop), daemon=True)
               for s in SIDES]
    for t in readers:
        t.start()
    try:
        _match(Drawn(DoNothing(), plant), DoNothing(), case=case, out=tmp_path / "run", plant=plant, clock="realtime")
    finally:
        stop.set()
        for wire in wires.values():
            wire.close()
        for t in readers:
            t.join(timeout=10)
    sha = {}
    for side in SIDES:
        frames = tmp_path / "run" / side / "eyes" / "front"
        sha[side] = {hashlib.sha256(p.read_bytes()).hexdigest() for p in frames.glob("*.jpg")}
    for side, other in (("a", "b"), ("b", "a")):
        mine = {hashlib.sha256(j).hexdigest() for j in got[side]}
        assert len(got[side]) >= 5, (side, len(got[side]))
        assert mine <= sha[side] and not mine & sha[other], side
