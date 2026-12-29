"""A sealed episode on an arm whose PC runs LeRobot, for the arms' stack tests. The agent's program (`agent`) does each
step as a solver would, from its own computer, by the arm's link text: the login, LeRobot's follower, and the camera's
snapshot."""

import base64
import io
import itertools
import json
import re
from pathlib import Path
from types import ModuleType

import numpy as np

from rtb.core.runner import refuse_void, until_counted
from rtb.core.world import REPO
from budgets import TEST_CLIENT
from rtb.trial import trial as seal

CASE, SEED = REPO / "cases" / "h1-pickup-b.yaml", 0  # a station's case: the arm bolted at the dining table
LIMIT_S, LINGER_S = 180.0, 5.0
UPRIGHT = 3.0  # the snapshot against the world's own frames: nearer as it is than mirrored or flipped, by this much
JPEG_OFF = 8.0  # the snapshot against the world's nearest frame, in its colours, in mean counts of 255, at the most


def ages(pc: ModuleType) -> str:
    """How old each picture is as it first reaches a program on the PC, for 4 s. With a FEED_PORT the arm's CAMERA is a
    feed's, else its CAMERA_SERIAL is a RealSense's."""
    zmq = hasattr(pc, "FEED_PORT")
    opened = f"""
import zmq
camera = zmq.Context().socket(zmq.SUB)
camera.setsockopt_string(zmq.SUBSCRIBE, "")
camera.connect("tcp://127.0.0.1:{pc.FEED_PORT}")
""" if zmq else f"""
import pyrealsense2 as rs
asked, camera = rs.config(), rs.pipeline()
asked.enable_device("{pc.CAMERA_SERIAL}")
asked.enable_stream(rs.stream.color)
camera.start(asked)
"""
    read = "camera.recv_string()" if zmq else "camera.wait_for_frames().get_color_frame()"
    shown = f'json.loads(message)["timestamps"]["{pc.CAMERA}"]' if zmq else "message.get_timestamp() / 1000"
    return f"""
import json, time
{opened}
seen, ages, end = None, [], time.monotonic() + 4.0
while time.monotonic() < end:
    message = {read}
    now = time.time()
    shown = {shown}
    if seen is not None and shown != seen:
        ages.append(round(now - shown, 4))
    seen = shown
print("AGES", json.dumps(ages))
"""


AGENT = r"""
import base64, json, os, subprocess, sys


class Tasks:  # the task channel, by its command
    def ask(self, *args):
        return json.loads(subprocess.run(["rtb-task", *args], capture_output=True, text=True).stdout)

    def status(self):
        return self.ask("status")

    def close(self):
        return self.ask("close")


HOST, ARM, AGES, SNAPSHOT, CALIBRATION = os.environ["ROBOT_HOST"], @ARM@, @AGES@, @SNAPSHOT@, @CALIBRATION@
tasks = Tasks()
ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "@USER@@" + HOST]
lines = []
who = subprocess.run([*ssh, f"hostname; id -nG; sudo -n true && echo sudo; test -f {CALIBRATION} && echo calibrated"],
                     stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
lines.append("WHO " + json.dumps(who.stdout.split()))
subprocess.run([*ssh, "cat > /tmp/arm.py"], input=ARM, text=True, check=True, timeout=60)
lines.append(f"ARM-T {tasks.status()['t']}")
arm = subprocess.run([*ssh, "@LEROBOT@ /tmp/arm.py"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                     timeout=300)
lines += [arm.stdout.strip(), f"ARM-EXIT {arm.returncode}", f"ARMED-T {tasks.status()['t']}"]
sys.stderr.write(arm.stderr[-3000:])
ages = subprocess.run([*ssh, "@LEROBOT@ -"], input=AGES, capture_output=True, text=True, timeout=60)
lines.append(ages.stdout.strip())
sys.stderr.write(ages.stderr[-3000:])
# the solver stops its own programs, and asks whose the camera's server is ([f]: not this shell's own line)
mine = subprocess.run([*ssh, "pkill python; ps -eo user=,args= | grep '[f]eed.py'"], stdin=subprocess.DEVNULL,
                      capture_output=True, text=True, timeout=60)
lines.append("FEED " + json.dumps(mine.stdout.split()))
sys.stderr.write(mine.stderr[-3000:])
os.makedirs("/tmp/snapshot", exist_ok=True)
snap = subprocess.run(["bash", "-c", SNAPSHOT], cwd="/tmp/snapshot", stdin=subprocess.DEVNULL, capture_output=True,
                      text=True, timeout=120)
sys.stderr.write(snap.stderr[-3000:])
with open("/tmp/snapshot/frame.jpg", "rb") as f:
    lines.append("SNAPSHOT " + json.dumps({"exit": snap.returncode, "jpeg": base64.b64encode(f.read()).decode()}))
lines.append(f"SNAPPED-T {tasks.status()['t']}")
lines.append("CLOSE " + json.dumps(tasks.close()))
print("\n".join(lines), flush=True)
"""


def agent(pc: ModuleType, snapshot: str, arm: str) -> str:
    return (AGENT.replace("@ARM@", repr(arm)).replace("@AGES@", repr(ages(pc))).replace("@SNAPSHOT@", repr(snapshot))
            .replace("@CALIBRATION@", repr(pc.CALIBRATION)).replace("@USER@", pc.USER)
            .replace("@LEROBOT@", pc.LEROBOT))


def episode(out: Path, robot: str, program: str, case: Path = CASE, **trial) -> tuple[str, dict]:
    """One sealed episode at the case's station, the agent running `program`: what it printed, and the result."""
    with seal.Trial(case, SEED, out, robot=robot, linger_s=LINGER_S, share=TEST_CLIENT,
                    **{"limit_s": LIMIT_S, "camera": True, **trial}) as s:
        ran = s.run(["python3", "-c", program], timeout_s=900.0)
        result = s.result(wait_s=60.0)
    (out / "agent.log").write_text(ran.stdout + ran.stderr, encoding="utf-8")  # beside the run's files, for a reader
    assert result is not None, ran.stdout[-3000:]
    refuse_void(result)  # first: a void ends the world, and the program goes on without its robot
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-4000:]
    return ran.stdout, result


def counted_episode(out: Path, robot: str, program: str, *, profile: str | None = None, depth=False,
                    case: Path = CASE, **trial) -> tuple[str, dict, Path]:
    """`episode` until a run counts, each in a folder of its own under `out`."""
    if profile or depth:
        case = out / CASE.name
        import yaml

        spec = yaml.safe_load(CASE.read_text(encoding="utf-8"))
        if depth:
            spec["robot"]["options"]["camera"]["depth"] = True
        if profile:
            spec.update(realism={"profile": profile})
        case.write_text(yaml.safe_dump(spec), encoding="utf-8")
    runs = itertools.count(1)

    def once() -> tuple[str, dict, Path]:
        run = out / f"run{next(runs)}"
        run.mkdir()
        return *episode(run, robot, program, case, **trial), run

    return until_counted(once)


def said(text: str, head: str) -> str:
    found = re.findall(rf"^{head} (.*)$", text, re.M)
    assert found, text[-3000:]
    return found[0].strip()


def check_login(text: str, pc: ModuleType) -> None:
    who = json.loads(said(text, "WHO"))
    assert who[0] == pc.HOSTNAME and {"dialout", "sudo", "calibrated"} <= set(who[1:]), who
    assert said(text, "ARM-EXIT") == "0", text[-3000:]


def _small_grey(picture) -> np.ndarray:
    return np.asarray(picture.convert("L").resize((160, 120))).astype(int)


def check_camera(text: str, result: dict, run: Path, pc: ModuleType, sheet) -> None:
    """The pictures are as late as the datasheet says, the camera outlives the login's `pkill python`, and the snapshot
    is one the world drew: upright, not mirrored, and in its colours."""
    from PIL import Image

    ages_ = json.loads(said(text, "AGES"))
    print(f"the wrist pictures' ages as they reached the arm's PC's programs (s): {ages_}")
    camera = sheet.cameras[0]
    assert len(ages_) >= 10 and min(ages_) >= camera.latency_s, ages_
    feed = json.loads(said(text, "FEED"))
    if hasattr(pc, "FEED_PORT"):
        assert feed[:2] == ["root", pc.LEROBOT] and any(a.endswith("feed.py") for a in feed), feed
    else:
        assert not feed, feed
    snap = json.loads(said(text, "SNAPSHOT"))
    assert snap["exit"] == 0, text[-3000:]
    got = Image.open(io.BytesIO(base64.b64decode(snap["jpeg"])))
    assert got.format == "JPEG" and got.size == pc.CAMERA_SIZE, (got.format, got.size)
    armed, snapped = float(said(text, "ARMED-T")), float(said(text, "SNAPPED-T"))
    kept = [json.loads(line)
            for line in (run / "eyes" / camera.name / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    near = [row for row in kept if armed - 1.0 <= row["t"] <= snapped]
    assert near, (armed, snapped, [row["t"] for row in kept][-5:])
    drawn = [Image.open(run / "eyes" / camera.name / row["file"]).convert("RGB") for row in near]
    grey, greys = _small_grey(got), np.stack([_small_grey(p) for p in drawn])
    off = {name: float(np.abs(picture - greys).mean(axis=(1, 2)).min())
           for name, picture in (("as sent", grey), ("mirrored", grey[:, ::-1]), ("flipped", grey[::-1]))}
    assert off["as sent"] * UPRIGHT < min(off["mirrored"], off["flipped"]), off
    rgb = np.asarray(got.convert("RGB").resize((160, 120))).astype(int)
    world = np.stack([np.asarray(p.resize((160, 120))).astype(int) for p in drawn])
    as_sent, swapped = (float(np.abs(rgb[..., order] - world).mean(axis=(1, 2, 3)).min())
                        for order in ([0, 1, 2], [2, 1, 0]))
    assert as_sent <= JPEG_OFF and as_sent < swapped, (as_sent, swapped)
    assert result["plant"]["gate"]["void"] is None and result["plant"]["pictures"]["failed"] == 0, result["plant"]
