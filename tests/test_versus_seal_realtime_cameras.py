"""What each agent of a sealed LeKiwi match sees (tests/fixtures/v14.yaml: both robots with their cameras on), over
LeRobot's own client: a's robot turns where it stands and b's stays still, so that pictures crossed between the sides
would show."""

from __future__ import annotations

import io
import json
import textwrap
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sides import at_once, moved

from rtb.core.case import SIDES
from rtb.hosts import docker_cli
from rtb.trial import trial as seal
from rtb.trial.trial import Trial

CASE = Path(__file__).resolve().parent / "fixtures" / "v14.yaml"
LIMIT_S, TURN_S = 35, 12.0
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
    picture = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=float)
    h, w, _ = picture.shape
    return picture.reshape(h // size, size, w // size, size, 3).mean(axis=(1, 3))


def _arm(jpeg: bytes) -> int:
    """How many of a picture's pixels are the yellow of a LeKiwi's arm (red and green both 80 over blue), which
    nothing else on the street is."""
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
    seal.build(robot="lekiwi")


@pytest.mark.manual
@pytest.mark.stack
def test_each_agent_of_a_sealed_lekiwi_match_sees_through_its_own_robots_cameras_and_the_match_is_valid(images, tmp_path):
    out = tmp_path / "match"
    with Trial(CASE, 0, out, linger_s=2.0, limit_s=LIMIT_S) as m:
        assert len(m.cameras) == 2 and m.line.device, (m.cameras, m.line.device)  # a renderer for each side's
        said = at_once({side: m.box(side) for side in SIDES}, {"a": [LOOK, "30", str(TURN_S)],
                                                               "b": [LOOK, "0", str(TURN_S)]})
        record = m.result(wait_s=LIMIT_S + 60)
    recorded = {side: _recorded(out / side / "eyes" / "front") for side in SIDES}

    for side in SIDES:  # each agent got both of its robot's cameras' pictures, drawn, and kept getting new ones
        assert {name: s["shape"] for name, s in said[side].items()} == SHAPES, said[side]
        for name in SHAPES:
            assert said[side][name]["std"] > 8, (side, name, said[side])  # not the grey before a first picture
        assert said[side]["wrist"]["pictures"] >= 1 and recorded[side][0] >= 0.6 * 5 * TURN_S, (said, recorded)
    # a's front picture moved and b's did not, in what its agent saw and in what the world recorded of its camera
    assert said["a"]["front"]["pictures"] >= 0.5 * 5 * TURN_S and said["a"]["front"]["moved"] > 10, said
    assert said["b"]["front"]["moved"] < 0.3 * said["a"]["front"]["moved"], said
    assert recorded["a"][1] > 10 and recorded["b"][1] < 0.3 * recorded["a"][1], recorded
    # each camera draws the other side's robot: a, turning, comes to face b, 0.6 m beside it, and b's arm is in its
    # picture; b, facing the bakery's door throughout, never sees a's (nor its own, out of its front camera's view)
    assert recorded["a"][2] > 2000 and recorded["b"][2] < 50, recorded

    assert record is not None and "void" not in record, record
    assert record["ended_by"] == "limit", record["ended_by"]
    turned = {side: radians for side, (_, radians) in moved(out).items()}
    assert turned["a"] > 1.0 and turned["b"] < 0.1, turned
    for side in SIDES:
        gate, camera = record["sides"][side]["plant"]["gate"], record["sides"][side]["plant"]["camera"]
        assert gate["void"] is None and gate["scored"] == [], (side, gate)
        assert camera["frames"] >= 0.6 * 5 * TURN_S and "error" not in camera, (side, camera)
