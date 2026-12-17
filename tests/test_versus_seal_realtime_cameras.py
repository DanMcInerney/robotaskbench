"""One sealed LeKiwi match on the real-time host in which each agent sees through its own robot's cameras
(rtb/trial/trial.py, "On the real-time host"): tests/fixtures/v14.yaml, sv-race's
start with both robots' cameras on, booted once. By hand only (`manual`: `rtb dev test --manual`), and it needs the machine
alone, as tests/test_versus_seal_realtime_stack.py's match does; that one shows each side kept to its own robot, this
one what each side sees.

Each agent drives its own robot with LeRobot's own, unmodified `LeKiwiClient`, whose observations carry its front and
wrist cameras' pictures. Side a's turns where it stands for TURN_S of the world's clock; side b's stays still. The two
act apart so that pictures crossed between the sides fail: a's front picture changes as it turns and b's does not, in
what each agent's client decoded and in what the world recorded of each side's camera (`a/eyes/front/`,
`b/eyes/front/`). Each camera draws the other side's robot: a's pictures show b's yellow arm as a turns past it, and
b's never show a's. Each picture is drawn, not the grey a robot has before its first (its spread of brightness), in the
shapes LeKiwi's cameras have. Both sides are valid: every gate quiet, the match not void, neither camera stopped.
What it measured is printed: the worst world lag, each kit's control time, the longest answer, each camera's frames
and drawing times, the machine's load.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

from rtb.core.case import SIDES
from rtb.hosts import docker_cli
from rtb.trial import trial as seal
from rtb.trial.trial import Trial

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "tests" / "fixtures" / "v14.yaml"
LIMIT_S, TURN_S = 45, 20.0
SHAPES = {"front": [480, 640, 3], "wrist": [640, 480, 3]}  # LeKiwi's two, as LeRobot's client gives them

# An agent: its own robot over LeRobot's LeKiwiClient at LeRobot's 30 Hz for TURN_S of the world's clock, turning at
# argv[1] degrees a second (0: still); each camera's pictures as it read them: their shape, their widest spread of
# brightness, how many differed, and how far the front one moved from the first (each 40 x 40 block's mean colour)
LOOK = textwrap.dedent("""
    import json, os, sys, time
    import numpy as np, subprocess
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig


    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    def blocks(picture, size=40):
        h, w, _ = picture.shape
        return picture.astype(float).reshape(h // size, size, w // size, size, 3).mean(axis=(1, 3))

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()
    first = robot.get_observation()
    still = {**{k: v for k, v in first.items() if k.endswith(".pos")}, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    seen = {}
    began = ask("status")["t"]
    while ask("status")["t"] < began + float(sys.argv[2]):
        step = time.time()
        obs = robot.get_observation()
        for name in ("front", "wrist"):
            picture = obs.get(name)
            if not isinstance(picture, np.ndarray):
                continue
            s = seen.setdefault(name, {"shape": list(picture.shape), "last": None, "pictures": 0, "std": 0.0,
                                       "first": blocks(picture), "moved": 0.0})
            if s["last"] is None or picture is not s["last"]:
                s["pictures"] += s["last"] is None or not np.array_equal(picture, s["last"])
                s["last"] = picture
                s["std"] = max(s["std"], float(picture.std()))
                s["moved"] = max(s["moved"], float(np.abs(blocks(picture) - s["first"]).mean()))
        robot.send_action({**still, "theta.vel": float(sys.argv[1])})
        time.sleep(max(0.0, 1 / 30 - (time.time() - step)))
    robot.send_action(still)
    robot.disconnect()
    print(json.dumps({name: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()
                             if k not in ("last", "first")} for name, s in seen.items()}), flush=True)
""")


def _blocks(jpeg: bytes, size: int = 40) -> np.ndarray:
    from PIL import Image

    picture = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=float)
    h, w, _ = picture.shape
    return picture.reshape(h // size, size, w // size, size, 3).mean(axis=(1, 3))


def _arm(jpeg: bytes) -> int:
    """How many of a picture's pixels are the yellow of a LeKiwi's arm (red and green both 80 over blue), which
    nothing else on the street is."""
    from PIL import Image

    p = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")).astype(int)
    return int((np.minimum(p[..., 0], p[..., 1]) - p[..., 2] > 80).sum())


def _recorded(frames: Path) -> tuple[int, float, int]:
    """A side's recorded front pictures: how many, how far the furthest moved from the first, as LOOK measures it, and
    the most of an arm's yellow in any one."""
    files = [json.loads(line)["file"] for line in (frames / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    pictures = [(frames / f).read_bytes() for f in files]
    first = _blocks(pictures[0])
    return (len(files), max(float(np.abs(_blocks(p) - first).mean()) for p in pictures),
            max(_arm(p) for p in pictures))


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build(robot="lekiwi", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))


@pytest.mark.manual  # a sealed match's stack with two renderers: `rtb dev test --manual` alone runs it
@pytest.mark.stack(lane="seal", robots=("lekiwi",))
def test_each_agent_of_a_sealed_lekiwi_match_sees_through_its_own_robots_cameras_and_the_match_is_valid(images, tmp_path):
    loads, stop = [], threading.Event()

    def sample():
        while not stop.wait(1.0):
            with open("/proc/loadavg", encoding="ascii") as f:
                loads.append(float(f.read().split()[0]))

    try:
        with Trial(CASE, 0, tmp_path / "match", linger_s=2.0, limit_s=LIMIT_S) as m:
            assert m.renderers == 2 and m.line.device, (m.renderers, m.line.device)  # a renderer for each side's
            agents = {side: m.box(side) for side in SIDES}
            threading.Thread(target=sample, daemon=True).start()
            played = {}
            turn = {"a": "30", "b": "0"}
            threads = [threading.Thread(target=lambda side=side: played.update({side: subprocess.run(
                ["docker", "exec", agents[side], "python", "-c", LOOK, turn[side], str(TURN_S)], capture_output=True,
                text=True)})) for side in SIDES]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert all(p.returncode == 0 for p in played.values()), {s: p.stderr[-2000:] for s, p in played.items()}
            record = m.result(wait_s=LIMIT_S + 60)
    finally:
        stop.set()
    said = {side: json.loads(p.stdout.strip().splitlines()[-1]) for side, p in played.items()}
    out = tmp_path / "match"
    recorded = {side: _recorded(out / side / "eyes" / "front") for side in SIDES}
    print(json.dumps({"said": said, "recorded": recorded}, indent=1))

    for side in SIDES:  # each agent got both of its robot's cameras' pictures, drawn, and kept getting new ones
        assert {name: s["shape"] for name, s in said[side].items()} == SHAPES, said[side]
        for name in SHAPES:
            assert said[side][name]["std"] > 8, (side, name, said[side])  # not the grey before a first picture
        assert said[side]["wrist"]["pictures"] >= 1 and recorded[side][0] >= 0.6 * 5 * TURN_S, (said, recorded)
    # a turned and b stood: a's front picture moved, in what its agent saw and what the world recorded of its camera,
    # and b's did not: pictures crossed between the sides would move b's and hold a's
    assert said["a"]["front"]["pictures"] >= 0.5 * 5 * TURN_S and said["a"]["front"]["moved"] > 10, said
    assert said["b"]["front"]["moved"] < 0.3 * said["a"]["front"]["moved"], said
    assert recorded["a"][1] > 10 and recorded["b"][1] < 0.3 * recorded["a"][1], recorded
    # each camera draws the other side's robot: a, turning, comes to face b, 0.6 m beside it, and b's arm is in its
    # picture; b, facing the bakery's door throughout, never sees a's (nor its own, out of its front camera's view)
    assert recorded["a"][2] > 2000 and recorded["b"][2] < 50, recorded

    assert record is not None and "void" not in record, record and record.get("void")
    assert record["ended_by"] == "limit", record["ended_by"]
    poses = [row["robots"] for row in map(json.loads, (out / "world" / "poses.jsonl").read_text().splitlines())
             if "robots" in row]
    yaw = {side: max(abs(row[side][3] - poses[0][side][3]) for row in poses) for side in SIDES}
    assert yaw["a"] > 1.0 and yaw["b"] < 0.1, yaw  # the robots themselves: a turned, b did not
    measured = {}
    for side in SIDES:
        plant = record["sides"][side]["plant"]
        gate, camera = plant["gate"], plant["camera"]
        assert gate["void"] is None and gate["scored"] == [], (side, gate)
        assert camera["frames"] >= 0.6 * 5 * TURN_S and "error" not in camera, (side, camera)
        measured[side] = {"worst": gate["worst"], "control_ms": plant.get("control_ms"),
                          "camera": {k: camera.get(k) for k in ("frames", "skipped_requests", "device",
                                                                "draw_ms_median", "render_ms_median", "render_ms_p95")}}
    print(json.dumps({"measured": measured, "yaw": yaw,
                      "load_1min": {"max": max(loads, default=None),
                                    "mean": round(sum(loads) / len(loads), 2) if loads else None},
                      "room": json.loads((out / "machine" / "room.json").read_text())}, indent=1))
