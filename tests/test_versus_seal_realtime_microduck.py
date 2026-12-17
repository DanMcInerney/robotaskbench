"""One sealed Microduck match on the real-time host (rtb/trial/trial.py, "On the real-time host"): tests/fixtures/v15.yaml, sv-race's start for a Microduck pair, booted once. It is what shows the
Microduck's pair sealed (`seal.SEALED_REALTIME`), as tests/test_versus_seal_realtime_stack.py and
tests/test_versus_seal_realtime_cameras.py show the LeKiwi's. By hand only (`manual`: `rtb dev test --manual`), and it
needs the machine alone.

Each agent's computer is the operator's image with the stock WebRTC client in it (tests/test_command_solver.py's, for
a lone Microduck), on its own side's network, where its robot's real daemons are. The two act apart so that a build
that crossed the sides fails: side a's client walks its robot forward for WALK_S and side b's sends its robot a twist
of zero, on which it steps where it stands.
- Each client connects to its own robot and decodes its video: its last frame is a picture, not the grey a robot with
  no camera sends.
- a's robot walked and b's stayed about where it was: each side's path in the match's record, and the robots in its
  poses, a's at least twice b's.
- Each robot's own `GET /frame`, fetched by its own agent at its program's end, is a picture its own side's camera
  drew: nearer the pictures the world recorded of that side (`<side>/eyes/head/`) than any it recorded of the other,
  whose robot stands 0.6 m away.
- Neither agent reaches the other side's robot: a connection to its address from the other agent's container fails.
- Both sides are valid: every gate quiet, the match not void, neither camera stopped. What it measured is printed.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rtb.core.case import SIDES
from rtb.hosts import docker_cli
from rtb.box.share import Share
from rtb.trial import trial as seal
from rtb.trial.trial import Trial
from rtb.testing.budgets import VIDEO_CLIENT

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "tests" / "fixtures" / "v15.yaml"
IMAGE = f"rtb-test-solver{seal.TAG}"
LIMIT_S, WALK_S = 45, 6
# the last frame's bytes' spread at least: the grey frame's is about 0 after H.264 (test_command_solver.py, whose room
# asks 8). Here a's last frame is the bakery's door from close by, plain: 10.6, 7.7 and 10.6 in three matches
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
    """The operator's image: `FROM` the seal's agent image, holding the stock client (test_command_solver.py's)."""
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", "agent", "proxy", once=run_id)
    seal.build("microduck", once=run_id)
    context = tmp_path_factory.mktemp("solver")
    (context / "microduck_solver.py").write_bytes((REPO / "rtb" / "robots" / "microduck" / "solver.py").read_bytes())
    built = subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-f", "-", str(context)],
                           input=f"FROM {seal.IMAGES['agent']}\nCOPY microduck_solver.py /opt/solver/\n",
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return IMAGE


@pytest.mark.manual  # a sealed match's stack with two renderers: `rtb dev test --manual` alone runs it
@pytest.mark.stack(lane="seal", robots=("microduck",))
def test_a_sealed_microduck_match_gives_each_agent_its_own_robot_and_its_own_camera_and_plays_valid(image, tmp_path):
    loads, stop = [], threading.Event()

    def sample():
        while not stop.wait(1.0):
            with open("/proc/loadavg", encoding="ascii") as f:
                loads.append(float(f.read().split()[0]))

    limits = Share(cpus=VIDEO_CLIENT.cpus, memory_gb=VIDEO_CLIENT.memory_gb)
    try:
        with Trial(CASE, 0, tmp_path / "match", linger_s=2.0, limit_s=LIMIT_S, images=image,
                       share=limits) as m:
            assert m.renderers == 2
            agents = {side: m.box(side) for side in SIDES}
            robot_ip = dict(m.robot_ips)
            threading.Thread(target=sample, daemon=True).start()
            played = {}
            speed, other = {"a": "0.3", "b": "0.0"}, {"a": "b", "b": "a"}
            threads = [threading.Thread(target=lambda side=side: played.update({side: subprocess.run(
                ["docker", "exec", agents[side], "python3", "-c", GO, speed[side], robot_ip[other[side]], str(WALK_S)],
                capture_output=True, text=True)})) for side in SIDES]
            [t.start() for t in threads]
            [t.join() for t in threads]
            assert all(p.returncode == 0 for p in played.values()), {s: p.stderr[-2000:] for s, p in played.items()}
            record = m.result(wait_s=LIMIT_S + 60)
    finally:
        stop.set()
    said = {side: json.loads(p.stdout.strip().splitlines()[-1]) for side, p in played.items()}
    out = tmp_path / "match"
    frames = {side: _small(base64.b64decode(said[side].pop("frame"))) for side in SIDES}
    near = {side: {of: round(_nearest(frames[side], out / of / "eyes" / "head"), 2) for of in SIDES} for side in SIDES}
    print(json.dumps({"said": {s: {k: v for k, v in d.items() if k != "log"} for s, d in said.items()}, "near": near},
                     indent=1))

    for side in SIDES:  # each client connected to its own robot and decoded a picture; the other side's is out of reach
        assert said[side]["exit"] == 0 and said[side]["connected"], said[side]["log"]
        assert said[side]["spread"] > SPREAD, (side, said[side]["spread"])
        assert said[side]["other"].startswith("refused"), (side, said[side]["other"])
        assert near[side][side] < 0.5 * near[side][other[side]], near  # its own camera's picture, not the other's
    assert record is not None and "void" not in record, record and record.get("void")
    path = {side: record["sides"][side]["path_m"] for side in SIDES}
    # a walked and b, sent a twist of zero, stepped where it stood (a biped's policy shuffles: 1.48 m against 0.40 m of
    # path, 0.52 m against 0.20 m from the start, 23 November 2026)
    assert path["a"] > 1.0 and path["a"] > 2 * path["b"], path
    poses = [row["robots"] for row in map(json.loads, (out / "world" / "poses.jsonl").read_text().splitlines())
             if "robots" in row]
    away = {side: max(sum((row[side][i] - poses[0][side][i]) ** 2 for i in (0, 1)) ** 0.5 for row in poses)
            for side in SIDES}
    assert away["a"] > 0.4 and away["a"] > 1.5 * away["b"], away
    measured = {}
    for side in SIDES:
        plant = record["sides"][side]["plant"]
        gate, camera = plant["gate"], plant["camera"]
        assert gate["void"] is None and gate["scored"] == [], (side, gate)
        assert "error" not in camera and not (plant.get("pictures") or {}).get("failed"), (side, camera, plant.get("pictures"))
        measured[side] = {"worst": gate["worst"], "control_ms": plant.get("control_ms"),
                          "camera": {k: camera.get(k) for k in ("frames", "skipped_requests", "device",
                                                                "draw_ms_median", "render_ms_median", "render_ms_p95")},
                          "pictures": plant.get("pictures")}
    print(json.dumps({"measured": measured, "path_m": path, "away_m": away,
                      "load_1min": {"max": max(loads, default=None),
                                    "mean": round(sum(loads) / len(loads), 2) if loads else None},
                      "room": json.loads((out / "machine" / "room.json").read_text())}, indent=1))
