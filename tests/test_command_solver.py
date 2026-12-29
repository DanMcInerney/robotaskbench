"""A solver that is a program in its own image (rtb/box/solver.py), end to end on a Microduck: the stock WebRTC client
to the robot's real daemons, and `status`, `usage` and `close` on the task channel. The same run is the head camera's:
the renderer draws it raw, the ring carries it to the robot's `feed`, `mediad` sends it, and the senses are kept for the
record."""

from __future__ import annotations

import base64
import io
import json
import subprocess
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rtb.core.runner import refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.robots.microduck import camera as cam
from rtb.robots.microduck.kit import CAMERA_HZ
from rtb.trial import trial as seal
from rtb.box.solver import Solver
from rtb.trial.play import play
from budgets import VIDEO_CLIENT

REPO = Path(__file__).resolve().parents[1]
H1_GO = REPO / "cases" / "h1-go.yaml"
IMAGE = f"rtb-test-solver{seal.TAG}"
SECRET = "RTB_TEST_SOLVER_KEY"
# The operator's program: the stock client walks the robot. Then the program says what the client logged and decoded last
# and the robot's `GET /frame`, asked for straight and not through the internet's proxy, and closes.
SOLVER = """
import base64, json, os, statistics, subprocess, sys, urllib.request

def say(**line):
    print(json.dumps(line), flush=True)


def ask(op):
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

host = os.environ["ROBOT_HOST"]
say(told_the_channel="rtb-task" in sys.stdin.read(), status=ask("status"), model=os.environ["MODEL"],
    secret=os.environ["RTB_TEST_SOLVER_KEY"], proxy=os.environ.get("HTTPS_PROXY", ""), cwd=os.getcwd())
open("notes.txt", "w").write("what I found\\n")  # in /work, which is kept with the trial
walked = subprocess.run([sys.executable, "/opt/solver/microduck_solver.py", "--host", host,
                         "--out", "/tmp/s", "--vx", "0.3", "--walk-s", "6", "--end-after-s", "2"])
log = open("/tmp/s/solver.log").read()
say(solver_exit=walked.returncode, walked=" walking " in log, log=log)
say(spread=statistics.pstdev(open("/tmp/s/last.rgb", "rb").read()))
direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
say(frame=base64.b64encode(direct.open(f"http://{host}:8080/frame", timeout=30).read()).decode())
say(spent=json.loads(subprocess.run(["rtb-task", "usage", "usd=0", "tokens_in=7"], capture_output=True,
                                    text=True).stdout))
say(closed=ask("close"))
"""
WALKED_M = 0.2  # at least, over the twist's 6 s (tests/test_realtime_microduck.py's: 0.3 m and up in a line)
FRAMES_PER_S = 15.0  # at least, at the client: the feed's 30 less what a loaded host drops
PICTURES = 0.6  # of the kit's rate at least, from the ready line to the end: four stacks at once drew 0.94 of it
SPREAD = 8.0  # the last frame's bytes' spread at least: the grey frame's is about 0 after H.264, a room's far more
UPRIGHT = 3.0  # times nearer the world's pictures that `GET /frame` is than its mirror or its flip: 14 to 46 measured
NEAR_S = 1.5  # before the close, the oldest that frame may be. After it, robotd's idle look-around turns the head


def _small_grey(picture: Image.Image) -> np.ndarray:
    return np.asarray(picture.convert("L").resize((160, 90), Image.BOX)).astype(int)


@pytest.fixture(scope="module")
def image(tmp_path_factory):
    """The operator's image, from the seal's agent image: the stock client and the program that drives it."""
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("microduck")  # from the world image's daemons
    context = tmp_path_factory.mktemp("solver")
    (context / "microduck_solver.py").write_bytes((REPO / "tests" / "microduck_solver.py").read_bytes())
    (context / "go.py").write_text(SOLVER, encoding="utf-8")
    dockerfile = f"FROM {seal.IMAGES['agent']}\nCOPY microduck_solver.py go.py /opt/solver/\n"
    built = subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-f", "-", str(context)], input=dockerfile,
                           capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return IMAGE


@pytest.mark.stack
def test_a_command_solver_connects_walks_the_robot_sees_its_head_camera_through_the_ring_closes_and_is_scored(
        image, tmp_path, monkeypatch):
    value = uuid.uuid4().hex
    monkeypatch.setenv(SECRET, value)
    cfg = Solver("mine", image=image, command=["python3", "/opt/solver/go.py"], secrets=[SECRET],
                 env={"MODEL": "scripted"}, share={"cpus": VIDEO_CLIENT.cpus, "memory_gb": VIDEO_CLIENT.memory_gb})
    tries = iter(range(1, 100))

    def once() -> tuple[dict, Path]:
        out = tmp_path / f"try{next(tries)}"
        record = play(H1_GO, 0, cfg, out, robot="microduck")
        assert record["result"] is not None, record["problems"]
        refuse_void(record["result"])
        return record, out

    record, out = until_counted(once)
    transcript = (out / "solver" / "transcript.jsonl").read_text(encoding="utf-8")
    assert record["valid"], (record["problems"], transcript[-3000:])
    lines = [json.loads(line) for line in transcript.splitlines()]
    said = {k: v for line in lines for k, v in line.items()}
    assert lines[0]["told_the_channel"] and lines[0]["model"] == "scripted" and lines[0]["proxy"]
    assert lines[0]["cwd"] == "/work" and (out / "solver" / "work" / "notes.txt").read_text() == "what I found\n"
    assert lines[0]["secret"] == "[secret]" and said["solver_exit"] == 0 and record["agent_exit"] == 0
    assert said["walked"]

    result = record["result"]
    assert result["client_connected"] and result["claim"] is not None and result["path_m"] >= WALKED_M
    assert isinstance(result["success"], bool)
    assert (result["cost"]["source"], result["cost"]["tokens_in"]) == ("reported", 7)

    assert record["network"] == "internet" and record["config"]["secrets"] == [SECRET]
    assert record["solver_version"].startswith(f"{image}@sha256:") and said["spent"] == {"ok": True}
    assert "names_rtb" not in record  # nothing it printed or asked for named RTB
    for path in out.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".txt", ".log"):
            assert value not in path.read_text(encoding="utf-8", errors="replace"), path

    # the head camera, as the stock client decoded it and as the robot's `GET /frame` gave it
    rows = [ln.split(" ", 2) for ln in said["log"].splitlines() if " " in ln]
    frames = [int(r[0]) for r in rows if r[1] == "frame"]
    done = int(next(r[0] for r in rows if r[1] == "done"))
    assert frames and len(frames) >= (done - frames[0]) / 1e9 * FRAMES_PER_S, (len(frames), (done - frames[0]) / 1e9)
    assert said["spread"] >= SPREAD, f"the client's last frame is flat (spread {said['spread']:.2f}): the feed's grey"
    got = np.asarray(Image.open(io.BytesIO(base64.b64decode(said["frame"]))).convert("RGB"))
    assert got.shape == (cam.HEIGHT, cam.WIDTH, 3), got.shape
    closed = result["client_closed_t"]
    kept = [json.loads(line) for line in (out / "eyes" / "head" / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    near = [row["file"] for row in kept if closed - NEAR_S <= row["t"] <= closed]
    assert near, (closed, [row["t"] for row in kept][-5:])
    got = _small_grey(Image.fromarray(got))
    drawn = np.stack([_small_grey(Image.open(out / "eyes" / "head" / name)) for name in near])
    off = {name: float(np.abs(picture - drawn).mean(axis=(1, 2)).min())
           for name, picture in (("as sent", got), ("mirrored", got[:, ::-1]), ("flipped", got[::-1]))}
    # the frame is one of those pictures, but for the colours' round trip; mirrored or flipped, it is none of them
    assert off["as sent"] * UPRIGHT < min(off["mirrored"], off["flipped"]), off

    plant = result["plant"]
    pictures, hz = plant["pictures"], CAMERA_HZ  # not the case's 5: drawn at 5, the floor fails
    trace = (out / "world" / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    episode_s = json.loads(trace[-1])["t"]
    assert pictures["failed"] == 0 and pictures["error"] is None, pictures
    assert pictures["written"] >= episode_s * hz * PICTURES, (pictures, episode_s)
    assert "camera" in plant, sorted(plant)  # the renderer's own report, beside the ring's
    assert set(plant["gate"]) >= {"void", "scored", "worst"}, plant["gate"]
    report = json.loads((out / "robot" / "realtime.json").read_text(encoding="utf-8"))
    assert report["exits"] == {} and not report["refused"], (report["exits"], report["first_refusals"])

    # what the robot was given, for the run's record (rtb/record/senses.py): its streams five times a second, and its raw
    # camera's pictures kept at most five a second of the pictures' time
    index = json.loads((out / "world" / "senses" / "index.json").read_text(encoding="utf-8"))
    names = [s["name"] for s in index["streams"]]
    assert names == ["tof", "imu", "head_imu", "joints"], index
    assert len(index["streams"][3]["names"]) == 15 and index["cameras"][0]["frames"] == "eyes/head", index
    sensed = [json.loads(line)
              for line in (out / "world" / "senses" / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sensed[-1]["over"] and sensed[-1]["dropped"] == 0 and len(sensed) - 1 >= episode_s * 5 * 0.9, sensed[-1]
    states = sensed[:-1]
    whole = [row for row in states if set(names) <= set(row)]
    assert len(whole) >= 0.8 * len(states) and all(set(names) <= set(row) for row in states[len(states) // 2:]), states[:3]
    for row in whole:
        tof, joints = row["tof"], row["joints"]
        # 8 x 8: a hit within the VL53L8CX's 4 m, with the model's noise of 1.85 % on top (five of it: 4,370 mm)
        assert len(tof) == 64 and all(mm is None or 0 <= mm <= 4000 * (1 + 5 * 0.0185) for mm in tof), tof
        assert len(joints["position"]) == len(joints["speed"]) == 15, joints
        assert all(0 <= p <= 4095 for p in joints["position"]), joints  # the XL330's 12-bit position
        assert np.linalg.norm(row["imu"]["game"]) <= 1.001, row["imu"]  # a unit quaternion's vector part
    # the head's accelerometer: 1 g at the median, though a walking duck's steps reach 0.6 to 2.2 g (one run, 11 November)
    assert abs(np.median([np.linalg.norm(row["head_imu"]["accel"]) for row in whole]) - 9.81) < 0.5
    times = [row["t"] for row in kept]
    slots = [int(t * 5 + 1e-6) for t in times]  # at most one in each fifth of a second of the pictures' time
    assert len(set(slots)) == len(slots) and slots == sorted(slots), times[:12]
    assert episode_s * 5 * PICTURES <= len(kept) <= episode_s * 5 + 2, (len(kept), episode_s)
    assert all((out / "eyes" / "head" / row["file"]).stat().st_size > 0 for row in kept)
