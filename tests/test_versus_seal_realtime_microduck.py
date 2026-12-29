"""A sealed match of two Microducks (tests/fixtures/v15.yaml), each driven and seen by the stock WebRTC client in its
own agent's box: a's robot walks and b's steps where it stands, so that whatever crossed between them would show."""

from __future__ import annotations

import base64
import io
import itertools
import subprocess
from pathlib import Path

import numpy as np
import pytest
from budgets import VIDEO_CLIENT
from PIL import Image
from sides import ACROSS, at_once, moved

from rtb.box.share import Share
from rtb.core.case import SIDES
from rtb.core.runner import refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.trial import trial as seal
from rtb.trial.trial import Trial

TESTS = Path(__file__).resolve().parent
CASE = TESTS / "fixtures" / "v15.yaml"
IMAGE = f"rtb-test-solver{seal.TAG}"
LIMIT_S, WALK_S = 40, 6
# the last frame's bytes' spread at least: the grey frame's is about 0 after H.264. a's last frame is the bakery's door
# from close by, plain: 7.7 to 10.6
SPREAD = 3.0
# An agent: the stock client to its own robot, walking at argv[1] m/s for WALK_S; what it logged, its last decoded
# frame's spread, its own robot's `GET /frame`, and whether the address argv[2] (the other side's robot) takes a
# connection on the robot's HTTP port
GO = """
import base64, json, os, socket, statistics, subprocess, sys, urllib.request

host = os.environ["ROBOT_HOST"]
walked = subprocess.run([sys.executable, "/opt/solver/microduck_solver.py", "--host", host, "--out", "/tmp/s",
                         "--vx", sys.argv[1], "--walk-s", sys.argv[3], "--end-after-s", "2"])
log = open("/tmp/s/solver.log").read()
direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
frame = direct.open(f"http://{host}:8080/frame", timeout=30).read()
try:
    socket.create_connection((sys.argv[2], 8080), timeout=3).close()
    other = "connected"
except OSError as e:
    other = f"refused: {type(e).__name__}"
print(json.dumps({"exit": walked.returncode, "connected": " walking " in log or " connected" in log,
                  "spread": statistics.pstdev(open("/tmp/s/last.rgb", "rb").read()),
                  "frame": base64.b64encode(frame).decode(), "other": other, "log": log[-1500:]}), flush=True)
"""


def _small(picture: bytes) -> np.ndarray:
    """A picture as 16 x 12 blocks' mean colours, whatever its size."""
    return np.asarray(Image.open(io.BytesIO(picture)).convert("RGB").resize((16, 12), Image.BOX), dtype=float)


def _nearest(frame: np.ndarray, frames: Path) -> float:
    """How far `frame` is from the nearest of the pictures recorded in `frames` (mean counts a block)."""
    return min(float(np.abs(_small(p.read_bytes()) - frame).mean()) for p in sorted(frames.glob("*.jpg")))


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    """The operator's image: the trial's agent image and the stock client."""
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("microduck")
    context = tmp_path_factory.mktemp("solver")
    (context / "microduck_solver.py").write_bytes((TESTS / "microduck_solver.py").read_bytes())
    built = subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-f", "-", str(context)],
                           input=f"FROM {seal.IMAGES['agent']}\nCOPY microduck_solver.py /opt/solver/\n",
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return IMAGE


@pytest.mark.manual
@pytest.mark.stack
def test_a_sealed_microduck_match_gives_each_agent_its_own_robot_and_its_own_camera_and_plays_valid(image, tmp_path):
    limits, runs = Share(cpus=VIDEO_CLIENT.cpus, memory_gb=VIDEO_CLIENT.memory_gb), itertools.count(1)

    def once():
        out = tmp_path / f"match{next(runs)}"
        with Trial(CASE, 0, out, linger_s=2.0, limit_s=LIMIT_S, images=dict.fromkeys(SIDES, image), share=limits) as m:
            assert len(m.cameras) == 2
            said = at_once({side: m.box(side) for side in SIDES},
                           {"a": [GO, "0.3", m.sides["b"].address, str(WALK_S)],
                            "b": [GO, "0.0", m.sides["a"].address, str(WALK_S)]})
            return out, said, refuse_void(m.result(wait_s=LIMIT_S + 60) or {})

    out, said, record = until_counted(once)
    for side, other in ACROSS:
        assert said[side]["exit"] == 0 and said[side]["connected"], said[side]["log"]
        assert said[side]["spread"] > SPREAD, (side, said[side]["spread"])
        assert said[side]["other"].startswith("refused"), (side, said[side]["other"])
        frame = _small(base64.b64decode(said[side]["frame"]))  # its own camera's picture, not the other's
        near = {of: _nearest(frame, out / of / "eyes" / "head") for of in SIDES}
        assert near[side] < 0.5 * near[other], (side, near)
    assert record
    # a biped told to stand still shuffles: 0.40 m of path against 1.48 m, and 0.20 m from its start against 0.52 m
    path = {side: record["sides"][side]["path_m"] for side in SIDES}
    assert path["a"] > 1.0 and path["a"] > 2 * path["b"], path
    away = {side: metres for side, (metres, _) in moved(out).items()}
    assert away["a"] > 0.4 and away["a"] > 1.5 * away["b"], away
    for side in SIDES:
        plant = record["sides"][side]["plant"]
        assert plant["gate"]["void"] is None and plant["gate"]["scored"] == [], (side, plant["gate"])
        assert "error" not in plant["camera"] and not (plant.get("pictures") or {}).get("failed"), (side, plant)
