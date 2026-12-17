"""A sealed episode on an arm whose PC runs LeRobot (rtb/kits/lerobot_pc.py), for the arms' stack tests: the reBot
B601-DM's (tests/test_b601_stack.py) and the SO-101's (tests/test_so101_stack.py). Not a test file.

The PC is a robot's container beside the world's, reached as the arm's link text tells a solver. The agent's program
(`agent`) does each step as a solver would, from its own computer:
- **The login**: `ssh USER@$ROBOT_HOST` with the keys the seal gave the agent, to the PC by its host name, where the
  account is in dialout, has `sudo`, and finds the follower's calibration file where LeRobot reads it (`check_login`).
- **LeRobot's follower**: the arm's own program, a login's as the link's text gives it, which prints what it read
  first and at the end; each test holds those to its arm.
- **The camera**, the world's renderer on: the link's snapshot command (LeRobot's zmq camera on the PC) brings the
  wrist's picture to the agent's own computer, one the world drew: upright, not mirrored, and in its colours, red and
  blue where the world drew them, as the zmq camera gives LeRobot an RGB picture from the feed's swapped JPEG. It is
  taken after the login has stopped its own programs with `pkill python`: the camera's server is root's, a system
  service as the real camera is a USB device, and that command leaves it running (`check_camera`). Not `pkill -f
  lerobot`: on the SO-101's PC, whose account is `lerobot`, that ends the login's own session, as it would there.
- **Its delay** (`AGES`, a login's program beside LeRobot's zmq camera, on the messages it reads): no picture reaches
  the PC's programs before it is as old as the datasheet says (the sheet's `latency_s`), by the time it shows, which
  each message gives, as LeRobot's image server's do.
- The run counts by the gate (a void is the machine's, so it runs again, `until_counted`).
"""

from __future__ import annotations

import base64
import io
import itertools
import json
import re
from pathlib import Path
from types import ModuleType

import numpy as np

from rtb.core.runner import RunVoid, until_counted
from rtb.core.world import REPO
from rtb.testing.budgets import TEST_CLIENT
from rtb.trial import trial as seal

CASE, SEED = REPO / "cases" / "h1-pickup-b.yaml", 0  # a station's case: the arm bolted at the dining table
LIMIT_S, LINGER_S = 180.0, 5.0
UPRIGHT = 3.0  # the snapshot against the world's own frames: nearer as it is than mirrored or flipped, by this much
JPEG_OFF = 8.0  # the snapshot against the world's nearest frame, in its colours, in mean counts of 255, at the most


def ages(pc: ModuleType) -> str:
    """How old each picture is as it reaches a program on the PC, the first message that brings it: for 4 s, every
    message of the camera's as a subscriber of its own gets it. The first picture seen may have come before: it is left
    out. `pc` is the arm's realtime module (its FEED_PORT and CAMERA)."""
    return f"""
import json, time, zmq
camera = zmq.Context().socket(zmq.SUB)
camera.setsockopt_string(zmq.SUBSCRIBE, "")
camera.connect("tcp://127.0.0.1:{pc.FEED_PORT}")
seen, ages, end = None, [], time.monotonic() + 4.0
while time.monotonic() < end:
    message = camera.recv_string()
    now = time.time()
    shown = json.loads(message)["timestamps"]["{pc.CAMERA}"]
    if seen is not None and shown != seen:
        ages.append(round(now - shown, 4))
    seen = shown
print("AGES", json.dumps(ages))
"""


# The agent's program: who the login is, the arm's program, the snapshot command as given, and the episode's clock by
# the task channel between them; what each said, a line a head, printed at the end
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
# the solver stops its own programs, as one that tidies up a background script does, and asks whose the camera's
# server is ([f]: not this shell's own line)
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
    """The agent's program for the arm whose realtime module is `pc`, its wire's snapshot command and the login's
    program `arm`."""
    return (AGENT.replace("@ARM@", repr(arm)).replace("@AGES@", repr(ages(pc))).replace("@SNAPSHOT@", repr(snapshot))
            .replace("@CALIBRATION@", repr(pc.CALIBRATION)).replace("@USER@", pc.USER)
            .replace("@LEROBOT@", pc.LEROBOT))


def episode(out: Path, robot: str, program: str, case: Path = CASE) -> tuple[str, dict]:
    """One sealed episode of `robot` at the case's station, the world drawing the wrist camera, the agent running
    `program`: what it printed, and the result."""
    with seal.Trial(case, SEED, out, robot=robot, limit_s=LIMIT_S, linger_s=LINGER_S, share=TEST_CLIENT,
                    camera=True) as s:
        ran = s.run(["python3", "-c", program], timeout_s=900.0)
        result = s.result(wait_s=60.0)
    (out / "agent.log").write_text(ran.stdout + ran.stderr, encoding="utf-8")  # beside the run's files, for a reader
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-4000:]
    assert result is not None, ran.stdout[-3000:]
    return ran.stdout, result


def counted_episode(out: Path, robot: str, program: str, *, profile: str | None = None, depth=False) -> tuple[str, dict, Path]:
    """`episode` until a run counts (`until_counted`), each in a folder of its own under `out`."""
    case = CASE
    if profile:
        case = out / CASE.name
        import yaml

        spec = yaml.safe_load(CASE.read_text(encoding="utf-8"))
        if depth:
            spec["robot"]["options"]["camera"]["depth"] = True
        case.write_text(yaml.safe_dump({**spec, "physics": "calibrated", "realism": {"profile": profile}}), encoding="utf-8")
    runs = itertools.count(1)

    def once() -> tuple[str, dict, Path]:
        n = next(runs)
        run = out / f"run{n}"
        run.mkdir()
        text, result = episode(run, robot, program, case)
        gate = result["plant"]["gate"]
        void = result.get("void") or gate["void"]
        if void:
            raise RunVoid([{**void, "worst": gate["worst"], "case": CASE.stem, "robot": robot, "seed": SEED, "run": n}])
        return text, result, run

    return until_counted(once)


def said(text: str, head: str) -> str:
    found = re.findall(rf"^{head} (.*)$", text, re.M)
    assert found, text[-3000:]
    return found[0].strip()


def check_login(text: str, pc: ModuleType) -> None:
    """The PC by its host name, the account in dialout with `sudo`, the calibration file where LeRobot reads it, and the
    arm's program run to its end."""
    who = json.loads(said(text, "WHO"))
    assert who[0] == pc.HOSTNAME and {"dialout", "sudo", "calibrated"} <= set(who[1:]), who
    assert said(text, "ARM-EXIT") == "0", text[-3000:]


def _small_grey(picture) -> np.ndarray:
    return np.asarray(picture.convert("L").resize((160, 120))).astype(int)


def check_camera(text: str, result: dict, run: Path, pc: ModuleType, sheet) -> None:
    """The pictures' ages on the PC, the camera's server root's and still running, the snapshot one the world drew,
    upright and in its colours, and a run with no void and no picture failed (the module's text). `sheet` is the
    arm's, whose wrist camera is the record's `eyes/<name>/`."""
    from PIL import Image

    ages_ = json.loads(said(text, "AGES"))
    print(f"the wrist pictures' ages as they reached the arm's PC's programs (s): {ages_}")
    camera = sheet.cameras[0]
    assert len(ages_) >= 10 and min(ages_) >= camera.latency_s, ages_
    # the camera's server is the PC's own service, so the login's `pkill python` left it running: the snapshot, taken
    # after it, is the proof
    feed = json.loads(said(text, "FEED"))
    assert feed[:2] == ["root", pc.LEROBOT] and any(a.endswith("feed.py") for a in feed), feed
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
