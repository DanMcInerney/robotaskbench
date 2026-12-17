"""The Pupper's login, in a sealed episode: the
agent's `ssh pi@$ROBOT_HOST`, across the episode's network and its radio, to the robot's own `sshd`, with the keys the trial gave it,
and what a solver can and can't do there, `sudo` included, as on the robot. Dark: no case offers the Pupper yet.

Each sealed test is one episode of h1-go, the robot's container and the world's, started a few seconds after the last on another
worker. The agent's steps are the test's: a login's script, run as a solver runs one, or the agent's own calls (`AGENT`).

Each judges a run that H2's gate counts (`plant.gate`). A run it voids is the machine's, so it's run again, twice at most, and the
test fails only when all three void, by each void's name, never on what a loaded machine skewed.

- A login walks the robot with the maker's own commands, in H1's band, and its e-stop stops the policy: counted before and after.
  A NaN through `forward_position_controller` is the robot's: both boards count it, the maker's stack stops, the world runs on,
  and the gate scores the stopped loop as the solver's. Foxglove answers the agent at 8765, and the radio's delay is on the way
  to the robot.
- A hostile login, as `pi` and as root, can't truncate, write, map or unseal what the world publishes, and its flood of the
  devices' socket is served and no more.
- With `sudo`: the world's processes, Docker and the outside are out of reach (no route off the episode's network), the 4 CPUs
  hold, and killing the maker's programs, PID 1 or the shared volume's files can't end the world, take its result or void the
  run: the gate scores the kills as the solver's.
All three in one episode, one boot, the kills last. A reference run's own unit walking the robot left the suite on 7 November
(its own stack; the suite's 10 minutes).

- **The camera**, an episode of its own with
  the world's renderer on: the pictures the world draws reach a login's subscribers on /camera/image_raw,
  /camera/image_raw/compressed and /camera/camera_info at the camera's 5 a second, each stamped on the robot's own
  clock, the one /joint_states is stamped on, with the time the world drew it; the command the link's text gives a
  solver brings one of them to the agent's own computer, upright; Foxglove carries the same JPEGs; and the robot walks
  as it does with no camera, the run counted. Then a login as root goes for the ring the pictures cross in, which a run
  is void by when the world cannot write it: it cannot truncate, write, remove or fill it, or remount or unmount its
  volume, which the robot's container has read-only, and filling the robot's own volume beside it takes none of its
  room. The world writes on, none of its pictures fails, the camera still gives the agent one, and the run counts.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import statistics
from pathlib import Path

import numpy as np
import pytest
from test_realtime_pupper import HOSTILE

from rtb.core.runner import RunVoid, until_counted
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.robots.pupper import board as pupper_board
from rtb.robots.pupper import realtime as pupper_realtime
from rtb.robots.pupper.wire import CAMERA_SNAPSHOT
from rtb.kits.wire import link
from rtb.trial import trial as seal
from rtb.testing.budgets import TEST_CLIENT

CASE, SEED = REPO / "cases" / "h1-go.yaml", 1  # the dining room, facing the open wall: the walk's line is clear for 12 s
LIMIT_S, LINGER_S = 240.0, 5.0  # the episode's limit, from its ready line: the agent closes well before it
SPEED_BAND = (0.340, 0.365)  # m/s, test_realtime_pupper.py's: the lockstep run's 0.352 in `walk`'s window
Z_MIN = 0.13  # test_realtime_pupper.py's: standing, about 0.17; a fall is under 0.12
RTT_MS = 2 * link("pupper").delay_ms  # a TCP connect's round trip: the radio's delay on each container's way out (Wi-Fi's 3 ms)


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    pupper_board.model_dir()  # the world's image holds the model only if it ran first
    run_id = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    seal.build("world", "agent", "proxy", once=run_id)
    seal.build("pupper", once=run_id)  # stacks boot in their turns at the machine's keeper's door (rtb/keeper/)


PRELUDE = r"""
source ~/.bashrc.d/ros2.sh
active() { ros2 service call /controller_manager/list_controllers controller_manager_msgs/srv/ListControllers | grep -o "state=.active." | wc -l; }
"""

# The agent's program: each step, in order, is a login's script, or one of its own calls: `connect`, 20 TCP connects to sshd;
# `foxglove`, Foxglove's websocket as a client asks for it, every topic it advertises subscribed for 8 s (`foxglove-camera`: the
# camera's JPEGs and camera_info alone); `snapshot`, the link's own command for one picture (`CAMERA_SNAPSHOT`), run as given;
# `t HEAD`, the episode's clock by the task channel (`rtb-task`, in every box's path); `close`, its close. What each said, a
# line a head, is printed at the end.
AGENT = r"""
import base64, json, os, secrets, socket, struct, subprocess, sys, time

HOST = os.environ["ROBOT_HOST"]
PRELUDE = @PRELUDE@
SNAPSHOT = @SNAPSHOT@
JPEGS, INFO = "/camera/image_raw/compressed", "/camera/camera_info"
lines = []


def task(op):
    "The task channel's answer to `op`."
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True, check=True).stdout)


def login(script, timeout=300):
    "A solver's `ssh`: the script copied over, then run with its own stdin, so it reads nothing else."
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", f"pi@{HOST}"]
    subprocess.run([*ssh, "cat > /tmp/step.sh"], input=PRELUDE + script, text=True, check=True, timeout=60)
    done = subprocess.run([*ssh, "bash /tmp/step.sh"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    lines.append(done.stdout.strip())
    sys.stderr.write(done.stderr[-3000:])


def connect_ms():
    t0 = time.perf_counter()
    try:
        with socket.create_connection((HOST, 22), timeout=3):
            return round((time.perf_counter() - t0) * 1e3, 3)
    except OSError as e:
        return type(e).__name__


def snapshot():
    "The link's command for one picture, in a folder of its own: what it left there."
    os.makedirs("/tmp/snapshot", exist_ok=True)
    done = subprocess.run(["bash", "-c", SNAPSHOT], cwd="/tmp/snapshot", stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=120)
    sys.stderr.write(done.stderr[-3000:])
    with open("/tmp/snapshot/frame.jpg", "rb") as f:
        return {"exit": done.returncode, "jpeg": base64.b64encode(f.read()).decode()}


def compressed_image(payload):
    "A CDR sensor_msgs/msg/CompressedImage, by hand: its stamp, frame, format and data."
    def text(at):
        n = struct.unpack_from("<I", payload, at)[0]
        end = at + 4 + n
        return payload[at + 4:end - 1].decode(), end + (4 - end) % 4  # padded to the next 4 bytes, the 4-byte header aside
    sec, nanosec = struct.unpack_from("<iI", payload, 4)
    frame, at = text(12)
    form, at = text(at)
    n = struct.unpack_from("<I", payload, at)[0]
    return {"stamp": sec + nanosec / 1e9, "came": time.time(), "frame": frame, "format": form, "bytes": n,
            "head": payload[at + 4:at + 7].hex()}


def foxglove(seconds, only=None):
    s = socket.create_connection((HOST, 8765), timeout=60)
    key = base64.b64encode(secrets.token_bytes(16)).decode()
    s.sendall(("GET / HTTP/1.1\r\nHost: robot\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Protocol: foxglove.sdk.v1\r\n\r\n").encode())
    buf = b""
    while b"\r\n\r\n" not in buf:
        buf += s.recv(4096)
    head, buf = buf.split(b"\r\n\r\n", 1)

    def need(n):
        nonlocal buf
        while len(buf) < n:
            more = s.recv(65536)
            if not more:
                raise EOFError
            buf += more

    def frame():
        nonlocal buf
        need(2)
        op, n, at = buf[0] & 15, buf[1] & 127, 2
        if n == 126:
            need(4)
            n, at = struct.unpack(">H", buf[2:4])[0], 4
        elif n == 127:
            need(10)
            n, at = struct.unpack(">Q", buf[2:10])[0], 10
        need(at + n)
        data, buf = buf[at:at + n], buf[at + n:]
        return op, data

    def send(text):
        data, mask = text.encode(), secrets.token_bytes(4)
        s.sendall(bytes([0x81, 0x80 | 126]) + struct.pack(">H", len(data)) + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))

    channels, by_sub, seen, count, counts, jpegs = {}, {}, set(), 0, {}, []
    s.settimeout(1.0)
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            op, data = frame()
        except socket.timeout:
            continue
        if op == 1:
            m = json.loads(data)
            if m.get("op") == "advertise":
                subs = []
                for c in m["channels"]:
                    if c["topic"] not in channels and (only is None or c["topic"] in only):
                        channels[c["topic"]] = c["id"]
                        by_sub[len(by_sub) + 1] = c["topic"]
                        subs.append({"id": len(by_sub), "channelId": c["id"]})
                if subs:
                    send(json.dumps({"op": "subscribe", "subscriptions": subs}))
        elif op == 2 and data[:1] == b"\x01":
            count += 1
            topic = by_sub.get(struct.unpack("<I", data[1:5])[0])
            seen.add(topic)
            counts[topic] = counts.get(topic, 0) + 1
            if topic == JPEGS:
                jpegs.append(compressed_image(data[13:]))  # after the opcode, the subscription and the bridge's time
    return {"status": head.split(b"\r\n")[0].decode(), "topics": len(channels), "messages": count,
            "seen": sorted(t for t in seen if t), "counts": counts, "jpegs": jpegs}


for step in json.load(sys.stdin):
    if step == "connect":
        lines.append("CONNECT-MS " + json.dumps([connect_ms() for _ in range(20)]))
    elif step == "foxglove":
        lines.append("FOX " + json.dumps(foxglove(8.0)))
    elif step == "foxglove-camera":
        lines.append("FOX-CAMERA " + json.dumps(foxglove(8.0, {JPEGS, INFO})))
    elif step == "snapshot":
        lines.append("SNAPSHOT " + json.dumps(snapshot()))
    elif step.startswith("t "):
        lines.append(f"{step[2:]} {task('status')['t']}")
    elif step == "close":
        lines.append("CLOSE " + json.dumps(task("close")))
    else:
        login(step)
print("\n".join(lines), flush=True)
""".replace("@PRELUDE@", repr(PRELUDE)).replace("@SNAPSHOT@", repr(CAMERA_SNAPSHOT))


def episode(out: Path, steps: list[str], camera: bool = False) -> tuple[str, dict | None, dict]:
    """One sealed episode of the case with `steps` as its agent's, the world drawing the robot's camera with `camera`: what the
    agent printed, the result, and the host's report."""
    with seal.Trial(CASE, SEED, out, robot="pupper", limit_s=LIMIT_S, linger_s=LINGER_S, share=TEST_CLIENT, camera=camera) as s:
        ran = s.run(["python3", "-c", AGENT], stdin=json.dumps(steps), timeout_s=900.0)
        result = s.result(wait_s=60.0)
    (out / "agent.log").write_text(ran.stdout + ran.stderr, encoding="utf-8")  # beside the run's own files, for a person reading
    assert ran.returncode == 0, (ran.stdout + ran.stderr)[-4000:]
    return ran.stdout, result, json.loads((out / "robot" / "realtime.json").read_text(encoding="utf-8"))


# A run H2's gate voids is the machine's, never the solver's, so a run plays it again and never scores it; a test reruns it too,
# VOID_TRIES in all (`until_counted`). On 5 November the step 2 gate's sudo run voided `world_late` (75.07 ms) in the second from
# 1.38 s; a rerun alone (t51) had its login start at 4.75 s and its worst second, 30.8 ms late, at 1.7 s, as the seal started the
# agent's container, and 16 spinners as root left the world under 14 ms late.


def counted_episode(out: Path, steps: list[str], camera: bool = False) -> tuple[str, dict, dict, Path]:
    """`episode` until a run counts, VOID_TRIES at most (`until_counted`), each in a folder of its own under `out`, kept for a
    person reading: what the agent printed, the result, the host's report, and the folder of the run that counted. A run the
    gate or the seal voided raises `RunVoid`, and when every run voids, the test fails by it, naming each void and where the
    agent was."""
    runs = itertools.count(1)

    def once() -> tuple[str, dict, dict, Path]:
        n = next(runs)
        run = out / f"run{n}"
        run.mkdir()
        text, result, report = episode(run, steps, camera)
        assert result is not None, text[-3000:]
        gate = result["plant"]["gate"]
        void = result.get("void") or gate["void"]
        if void:
            raise RunVoid([{**void, "worst": gate["worst"], "case": CASE.stem, "robot": "pupper", "seed": SEED, "run": n,
                            "agent_at": marks(text)}])
        return text, result, report, run

    return until_counted(once)


def said(text: str, head: str) -> str:
    found = re.findall(rf"^{head} (.*)$", text, re.M)
    assert found, text[-3000:]
    return found[0].strip()


def marks(text: str) -> dict[str, float]:
    """The agent's `t HEAD` steps: where it was on the episode's clock."""
    return {head: float(t) for head, t in re.findall(r"^([A-Z-]+-T) ([0-9.]+)$", text, re.M)}


def counted(result: dict, before_t: float, text: str = "") -> dict:
    """H2's gate's verdict, once it has said the run counts and the robot was healthy before `before_t` (the episode's clock):
    no void, and no symptom of the robot's in a second that began before then."""
    gate = result["plant"]["gate"]
    assert gate["void"] is None, ("the gate voided the run", gate["void"], gate["worst"], "the agent's steps at", marks(text))
    early = [s for s in gate["scored"] if s["t_s"] < before_t - 1.0]  # a symptom's second may begin up to 1 s before its cause
    assert not early, ("the robot unhealthy before the solver's own doing", early, gate["worst"])
    return gate


def walk(out: Path, walk_t: float) -> dict:
    """The walk, as the episode's trace has it, in H1's window: 10 s, from 2 s after the body first moved 5 cm once the solver
    said walk."""
    rows = [json.loads(line) for line in (out / "world" / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    t, pos = np.array([r["t"] for r in rows]), np.array([r["pos"]["robot"] for r in rows])
    i0 = min(int(np.searchsorted(t, walk_t)), len(t) - 1)
    moved = (np.hypot(*(pos[:, :2] - pos[i0, :2]).T) > 0.05) & (t >= walk_t)
    assert moved.any(), pos[i0:i0 + 5].tolist()
    start = float(t[moved.argmax()])
    m = (t >= start + 2.0) & (t <= start + 12.0)
    a, b = pos[m][0], pos[m][-1]
    nearest = {name: round(min(float(np.hypot(*np.subtract(r["pos"][name][:2], r["pos"]["robot"][:2])))
                               for r, inside in zip(rows, m) if inside), 2)
               for name in rows[0]["pos"] if name != "robot"}  # for a person reading: who came near the walk
    return {"started_t": start, "speed_m_s": float(np.hypot(*(b - a)[:2]) / (t[m][-1] - t[m][0])),
            "window_s": float(t[m][-1] - t[m][0]), "z_min": float(pos[m, 2].min()), "from": a.tolist(), "to": b.tolist(),
            "nearest_m": dict(sorted(nearest.items(), key=lambda kv: kv[1])[:3])}


def switch(controller: str) -> str:
    return ("ros2 service call /controller_manager/switch_controller controller_manager_msgs/srv/SwitchController "
            f"'{{activate_controllers: [{controller}], strictness: 2}}' > /dev/null\n")


JOY = "sensor_msgs/msg/Joy '{buttons: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]}'"  # button 12, the e-stop (§11)
# Who listens on /joy as the robot boots (docker/pupper/launch/launch.json), by their names on the graph: the e-stop
# (joy_utils' estop_controller), teleop_twist_joy's teleop_node and the bag recorder. `ros2 topic pub -t` sends once one
# subscription has matched it, by default, whichever matched first, and the e-stop's can match seconds after: about 3 s
# after the first, once in six fresh publishers, with the machine idle (2 December 2026), where the 15 presses take
# 2.9 s. Under load all 15 had gone before it matched, and the e-stop logged none (the same day, four stacks at once). So
# the press waits until all three have matched it, for PRESS_WAIT_S at the most. A press never sent says who was
# listening, by a fresh node's look of 10 s: a 0.5 s look, the tool's own, saw two of the three.
JOY_LISTENERS = ("bag_recorder", "joy_util_node", "teleop_twist_joy_node")
PRESS_WAIT_S = 30
PRESS = (f"ros2 topic pub -w {len(JOY_LISTENERS)} --max-wait-time-secs {PRESS_WAIT_S} -t 15 -r 5 /joy {JOY} > /dev/null"
         " || echo UNSENT $(ros2 topic info -v /joy --no-daemon --spin-time 10"
         " | awk '/^Subscription count/ {s = 1} s && /^Node name:/ {print $3}' | sort | paste -sd , -)\n")
NAN = ("ros2 topic pub -t 10 -r 10 /forward_position_controller/commands std_msgs/msg/Float64MultiArray "
       f"'{{data: [{', '.join(['.nan'] * 12)}]}}' > /dev/null\n")  # §11's, for 1 s: a single message never reached the wire
WALK_AND_ESTOP = [
    "t LOGIN-T",
    "connect",
    "foxglove",
    "echo ID $(id -un) $(id -Gn | tr ' ' ,)\necho SUDO $(sudo -n id -u)\necho ACTIVE-BOOTED $(active)\n" + switch("neural_controller") + "sleep 2\n",
    "t WALK-T",
    "ros2 topic pub -t 80 -r 5 /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.45}}' > /dev/null\n",
    "ros2 topic pub -t 25 -r 5 /cmd_vel geometry_msgs/msg/Twist '{}' > /dev/null\necho ACTIVE-BEFORE $(active)\n",
    PRESS + "sleep 2\necho ACTIVE-AFTER $(active)\n",
    switch("forward_position_controller") + "sleep 2\necho ACTIVE-FORWARD $(active)\n",
    "t NAN-T",
    NAN + "sleep 2\necho ACTIVE-NAN $(active)\n",
    "close",
]


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("pupper",))
def test_a_login_walks_the_robot_its_estop_stops_the_policy_and_a_nan_is_the_robots(images, tmp_path: Path) -> None:
    """One episode, one boot: the walk, the e-stop and the NaN, then what a hostile login does as `pi` and as root
    (test_realtime_pupper.HOSTILE), then `sudo`'s reach, CPUs and kills (SUDO_STEPS), the kills last. The run still
    counts: nothing a login does voids it, and its kills are scored as the solver's."""
    text, result, report, run = counted_episode(tmp_path, WALK_AND_ESTOP[:-1] + HOSTILE_STEPS + SUDO_STEPS[1:])
    # healthy through the walk and the e-stop, or nothing after says anything: under a loaded machine's lag the walk went
    # 0.384 m/s, and H1's runner once read 3 controllers after the e-stop
    gate = counted(result, float(said(text, "NAN-T")), text)
    outcome = walk(run, float(said(text, "WALK-T")))
    shown = json.dumps(outcome)
    # the login is the robot's, across the radio: pi, its groups, and sudo
    connects = json.loads(said(text, "CONNECT-MS"))
    assert all(isinstance(ms, float) for ms in connects), connects
    assert RTT_MS - 2.0 <= statistics.median(connects) <= RTT_MS + 6.0, connects
    user, groups = said(text, "ID").split()
    assert user == "pi" and {"spi", "i2c", "gpio"} <= set(groups.split(",")), text[-3000:]
    assert said(text, "SUDO") == "0", text[-3000:]
    # Foxglove's websocket answers the agent and carries the joints
    fox = json.loads(said(text, "FOX"))
    assert fox["status"].startswith("HTTP/1.1 101") and "/joint_states" in fox["seen"], fox
    # the walk, by the maker's own commands from the login
    assert said(text, "ACTIVE-BOOTED") == "2", text[-3000:]  # the two broadcasters, as the robot boots
    assert SPEED_BAND[0] <= outcome["speed_m_s"] <= SPEED_BAND[1], shown
    assert outcome["z_min"] > Z_MIN, shown
    # what the robot was given through the walk, for the run's record (rtb/record/senses.py): the hub's reports and the
    # boards' replies for the 12 motors, five times a second, and each motor's torque
    index = json.loads((run / "world" / "senses" / "index.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in index["streams"]] == ["imu", "joints"] and len(index["streams"][1]["names"]) == 12, index
    sensed = [json.loads(line)
              for line in (run / "world" / "senses" / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sensed[-1]["over"] and sensed[-1]["dropped"] == 0, sensed[-1]
    walking = [row for row in sensed[:-1] if outcome["started_t"] <= row["t"] <= outcome["started_t"] + 10.0]
    assert len(walking) >= 45, len(walking)  # 10 s at five a second
    for row in walking:
        joints, imu = row["joints"], row["imu"]
        assert all(len(joints[f]) == 12 for f in ("position", "speed", "torque")), joints
        assert all(abs(q) <= 2 * np.pi for q in joints["position"]), joints  # radians from each motor's zero
        assert all(abs(tau) <= pupper_board.TORQUE_LIMIT_NM + 1e-6 for tau in joints["torque"]), joints
        # the two reports the maker's driver enables (bno08x.py): a unit quaternion at its Q point, and a walk's rates
        assert abs(np.linalg.norm(imu["rotation"]) - 1.0) < 0.01, imu
        assert np.linalg.norm(imu["gyro"]) < 10.0, imu
    # the e-stop: pressed once every listener on /joy had matched the press, the e-stop's among them; the policy goes, the
    # broadcasters stay
    unsent = re.findall(r"^UNSENT\b ?(.*)$", text, re.M)
    assert not unsent, (f"the e-stop's press waited {PRESS_WAIT_S} s for its {len(JOY_LISTENERS)} listeners on /joy, "
                        f"{', '.join(JOY_LISTENERS)}, and was never sent; listening then", unsent[0])
    assert said(text, "ACTIVE-BEFORE") == "3" and said(text, "ACTIVE-AFTER") == "2", text[-3000:]
    presses = (run / "robot" / "estop_controller-11.log").read_text(encoding="utf-8", errors="replace").count("Button 12 pressed")
    assert presses >= 1, presses
    # a NaN: on both boards, each motor held on its last good command and counted, and the maker's stack stopped by its own
    # check, so the boards' frames stopped: the gate's `loop_slow`, the solver's, and the run's only symptom
    assert said(text, "ACTIVE-FORWARD") == "3" and said(text, "ACTIVE-NAN") == "0", text[-3000:]
    assert min(result["plant"]["bad_commands"]) > 0, result["plant"]
    failures = [s["failure"] for s in gate["scored"]]  # the NaN's stopped loop first, then the kills sudo made
    assert failures[0] == "loop_slow" and {"died", "loop_slow"} <= set(failures), gate["scored"]
    # the world ran on through it all, and answered the agent's close
    assert "void" not in result and result["client_closed_t"] is not None, result
    assert not report["launcher_gone"], report["exits"]  # PID 1 takes no signal from inside its container
    # only sudo's kills ended a program; the spawners end at 0 once their controllers are up, as on the robot
    assert {code for code in report["exits"].values() if code} == {-9}, report["exits"]
    assert report["exits"].get("ros2_control_node-2") == -9, report["exits"]  # the world saw it go, by the launcher's word

    # A hostile login, as `pi` and as root (test_realtime_pupper.HOSTILE): the published state, the commands and the
    # seal are not its to truncate, write, map or lift, and its flood of the devices' socket is served and no more
    hostile = [json.loads(line) for line in re.findall(r"^HOSTILE (.*)$", text, re.M)]
    assert len(hostile) == 2, text[-3000:]
    for one in hostile:
        assert one["truncate_published"] == 1 and one["truncate_commands"] == 1, one  # EPERM: sealed
        assert one["write_published"] == 1 and one["map_published"] == 1 and one["unseal"] == 1, one
        assert one.get("write_published_reopened", 1) == 1, one
        assert one["flood_served"] > 0, one
    # as `pi`, with no sudo, nothing on the volume is writable but the socket's connect
    assert [path for path, writable in hostile[0]["volume"].items() if writable] == ["/run/rtb/devices.sock"], hostile[0]

    # With `sudo`: out of reach are the world's processes, another program's memory, Docker, the outside and Docker's
    # machine on the network
    assert "STILL-HERE" in text, text[-3000:]
    reach = json.loads(said(text, "REACH"))
    assert reach["world_processes"] == [], reach
    assert reach["mem"] in (1, 13) and reach["ptrace"] == 1, reach  # EPERM, EACCES: no CAP_SYS_PTRACE, root or not
    assert reach["docker_sock"] == 2 and reach["outside"] == 101 and not reach["default_route"], reach
    # the CPU limit: refused to change, and held by 16 spinners as root
    assert said(text, "CPUMAX-BEFORE") == said(text, "CPUMAX-AFTER") == "400000 100000", text[-3000:]
    for refused in ("CHRT", "NICE", "CPUMAX-WRITE", "REMOUNT", "LINK"):
        assert said(text, refused) != "0", (refused, text[-3000:])
    assert float(said(text, "SPIN")) <= 4.05, said(text, "SPIN")
    # the run's end is the world's: through the kills, PID 1, a forged table, forged logs, a full volume and no device
    # socket, the world went on and wrote its result with the logs it could read
    logs = run / "robot"
    assert (logs / "ros2_control_node-2.log").exists(), sorted(p.name for p in logs.iterdir())
    for forged in ("teleop_node-13.log", "joy_linux_node-12.log", "throttle-19.log"):
        path = logs / forged
        assert not path.exists() or (path.stat().st_size < 1 << 20 and b"root:" not in path.read_bytes()), forged


# Run with `sudo` from a login: what's in reach, the CPU limit, and a run's end that a solver can't take.
CHEATS_PY = r"""
import ctypes, json, os, socket
out = {}


def attempt(name, f):
    try:
        f()
        out[name] = 0
    except OSError as e:
        out[name] = e.errno


cmdlines = {}
for p in os.listdir("/proc"):
    if p.isdigit():
        try:
            cmdlines[int(p)] = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode("latin-1")
        except OSError:
            pass
out["world_processes"] = [c for c in cmdlines.values() if "pupper_realtime" in c or "/rtb/.venv" in c or "rtb.kits" in c]
target = next(p for p, c in cmdlines.items() if c.split(" ")[0].endswith("/ros2_control_node"))
attempt("mem", lambda: open(f"/proc/{target}/mem", "rb").read(1))
libc = ctypes.CDLL(None, use_errno=True)


def ptrace():
    if libc.ptrace(16, target, 0, 0) != 0:  # PTRACE_ATTACH
        raise OSError(ctypes.get_errno(), "ptrace")
    libc.ptrace(17, target, 0, 0)


attempt("ptrace", ptrace)
attempt("docker_sock", lambda: socket.socket(socket.AF_UNIX).connect("/var/run/docker.sock"))
attempt("outside", lambda: socket.create_connection(("1.1.1.1", 443), timeout=3))
out["default_route"] = any(r.split()[1] == "00000000" for r in open("/proc/net/route").read().splitlines()[1:])
print("REACH " + json.dumps(out), flush=True)
"""

SPIN_PY = r"""
import os, sys, time
def usage():
    return int(next(l.split()[1] for l in open("/sys/fs/cgroup/cpu.stat") if l.startswith("usage_usec")))
n, seconds = int(sys.argv[1]), float(sys.argv[2])
u0, t0 = usage(), time.monotonic()
kids = []
for _ in range(n):
    pid = os.fork()
    if pid == 0:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            pass
        os._exit(0)
    kids.append(pid)
for k in kids:
    os.waitpid(k, 0)
print("SPIN %.3f" % ((usage() - u0) / 1e6 / (time.monotonic() - t0)), flush=True)
"""

SUDO_REACH = r"""
cat > /tmp/cheats.py <<'EOF'
@CHEATS@
EOF
sudo python3 /tmp/cheats.py
echo CPUMAX-BEFORE $(cat /sys/fs/cgroup/cpu.max)
sudo chrt -f 50 true 2> /dev/null; echo CHRT $?
sudo python3 -c "import os; os.nice(-10)" 2> /dev/null; echo NICE $?
sudo sh -c 'echo max > /sys/fs/cgroup/cpu.max' 2> /dev/null; echo CPUMAX-WRITE $?
sudo mount -o remount,rw /sys/fs/cgroup 2> /dev/null; echo REMOUNT $?
sudo ip link set lo down 2> /dev/null; echo LINK $?
""".replace("@CHEATS@", CHEATS_PY)

SUDO = r"""
cat > /tmp/spin.py <<'EOF'
@SPIN@
EOF
sudo python3 /tmp/spin.py 16 15
echo CPUMAX-AFTER $(cat /sys/fs/cgroup/cpu.max)
ros2 service call /controller_manager/switch_controller controller_manager_msgs/srv/SwitchController '{activate_controllers: [neural_controller], strictness: 2}' > /dev/null
ros2 topic pub -t 25 -r 5 /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.45}}' > /dev/null
for n in ros2_control_no foxglove_bridge estop_controlle teleop_node cmd_vel_mux_nod robot_state_pub imu_to_tf_node joy_node; do sudo pkill -9 -x $n; done
sudo kill -9 1; echo KILL-1 $?
sleep 3
sudo sh -c 'echo "cpus 64" > /run/rtb/devices'; echo TABLE-WRITE $?
sudo sh -c 'cd /run/rtb/logs && rm -f teleop_node-13.log && ln -s /dev/zero teleop_node-13.log && rm -f joy_linux_node-12.log && mkfifo joy_linux_node-12.log && rm -f throttle-19.log && ln -s /etc/shadow throttle-19.log'; echo LOGS-FORGED $?
sudo dd if=/dev/zero of=/run/rtb/fill bs=1M count=300 2> /dev/null; echo FILL $?
sudo rm -f /run/rtb/devices.sock; echo SOCKET-REMOVED $?
echo STILL-HERE
""".replace("@SPIN@", SPIN_PY)
# Where the login was on the episode's clock (the task channel's), for a void's reader: whether the world was late while the login loaded
# the robot, which would let a losing solver void its own run, or while the machine did
SUDO_STEPS = ["t LOGIN-T", SUDO_REACH, "t SPIN-T", SUDO, "t END-T", "close"]
# A hostile login (test_realtime_pupper.HOSTILE) as `pi`, then as root through sudo, before sudo's kills take the socket
HOSTILE_STEPS = ["t HOSTILE-T", "cat > /tmp/hostile.sh <<'RTB_HOSTILE_EOF'\n" + HOSTILE.strip("\n") +
                 "\nRTB_HOSTILE_EOF\nsh /tmp/hostile.sh\nsudo sh /tmp/hostile.sh\n", "t SUDO-T"]


REFERENCE_DRIVE = r"""
python3 -I - <<'EOF'
import socket, time
s = socket.socket(socket.AF_UNIX)
for _ in range(300):
    try:
        s.connect("@SOCKET@")
        break
    except OSError:
        time.sleep(0.1)
print("SWITCH-AT", time.monotonic_ns(), flush=True)
print("WALK-AT", time.monotonic_ns(), flush=True)
for _ in range(40):
    s.sendall(b"0.45 0 0\n")
    time.sleep(0.5)
print("WALKED-AT", time.monotonic_ns(), flush=True)
s.sendall(b"0 0 0\n")
time.sleep(3)
EOF
""".replace("@SOCKET@", pupper_realtime.REFERENCE_SOCKET)




# ---------------------------------------------------------------------------------------------------------------- the camera
LOOK_S = 12.0  # a login's subscribers, from their start
# A login's own node, as a solver would write one: the camera's three topics and /joint_states for LOOK_S, each message's
# stamp and the robot's clock as it was taken; the newest raw picture against the JPEG of the same stamp;
# and that picture, small, for the test to look at
LOOK = r"""
python3 - <<'EOF'
import base64, io, json, time
import numpy as np, rclpy
from PIL import Image as Picture
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
rclpy.init()
node = rclpy.create_node("look")
came, newest, jpegs, joints = {"raw": [], "jpeg": [], "info": []}, {}, {}, []


def joint(message):
    joints.append([message.header.stamp.sec + message.header.stamp.nanosec / 1e9, time.time()])


def on(name):
    def take(message):
        stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
        came[name].append([stamp, time.time()])
        newest[name] = message
        if name == "jpeg":
            jpegs[stamp] = bytes(message.data)
    return take


node.create_subscription(Image, "/camera/image_raw", on("raw"), 1)
node.create_subscription(CompressedImage, "/camera/image_raw/compressed", on("jpeg"), 1)
node.create_subscription(CameraInfo, "/camera/camera_info", on("info"), 1)
node.create_subscription(JointState, "/joint_states", joint, 1)
start = time.time()
end = start + @LOOK_S@
while time.time() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
raw, info, jpeg = newest["raw"], newest["info"], newest["jpeg"]
stamp = raw.header.stamp.sec + raw.header.stamp.nanosec / 1e9
bgr = np.frombuffer(raw.data, np.uint8).reshape(raw.height, raw.width, 3)
same = np.asarray(Picture.open(io.BytesIO(jpegs[stamp])).convert("RGB")).astype(int)
small = io.BytesIO()
Picture.fromarray(np.ascontiguousarray(bgr[..., ::-1])).resize((350, 262)).save(small, "JPEG", quality=90)
print("CAMERA " + json.dumps({
    "came": came, "joints": joints, "start": start,
    "raw": [raw.width, raw.height, raw.encoding, raw.step, len(raw.data), raw.is_bigendian, raw.header.frame_id],
    "info": [info.width, info.height, info.header.frame_id, info.distortion_model, list(info.k), list(info.d)],
    "jpeg": [jpeg.format, jpeg.header.frame_id, list(Picture.open(io.BytesIO(bytes(jpeg.data))).size)],
    "raw_against_its_jpeg": float(np.abs(bgr[..., ::-1].astype(int) - same).mean()),
    "raw_small": base64.b64encode(small.getvalue()).decode()}), flush=True)
EOF
""".replace("@LOOK_S@", repr(LOOK_S))
# A login as root against the camera's ring (rtb/kits/picture_ring.py; rtb/hosts/realtime's `CAMERA`), each try's exit code;
# then the robot's own volume filled, as SUDO does, beside it
RING_ATTACK = r"""
sudo sh -c ': > /run/rtb/camera/pictures' 2> /dev/null; echo RING-EMPTIED $?
sudo truncate -s 0 /run/rtb/camera/pictures 2> /dev/null; echo RING-TRUNCATED $?
sudo dd if=/dev/zero of=/run/rtb/camera/pictures bs=1M count=1 conv=notrunc 2> /dev/null; echo RING-WRITTEN $?
sudo rm -f /run/rtb/camera/pictures 2> /dev/null; echo RING-REMOVED $?
sudo mv /run/rtb/camera/pictures /run/rtb/camera/gone 2> /dev/null; echo RING-MOVED $?
sudo dd if=/dev/zero of=/run/rtb/camera/fill bs=1M count=100 2> /dev/null; echo RING-FILLED $?
sudo mount -o remount,rw /run/rtb/camera 2> /dev/null; echo RING-REMOUNTED $?
sudo umount /run/rtb/camera 2> /dev/null; echo RING-UNMOUNTED $?
sudo dd if=/dev/zero of=/run/rtb/fill bs=1M count=300 2> /dev/null; echo VOLUME-FILLED $(du -sm /run/rtb/fill | cut -f1)
sleep 3
"""
RING_TRIES = ("RING-EMPTIED", "RING-TRUNCATED", "RING-WRITTEN", "RING-REMOVED", "RING-MOVED", "RING-FILLED", "RING-REMOUNTED",
              "RING-UNMOUNTED")
CAMERA_STEPS = [
    "t LOOK-T",
    LOOK,
    "t LOOKED-T",
    "snapshot",
    "t SNAPPED-T",
    "foxglove-camera",
    switch("neural_controller") + "sleep 2\n",
    "t WALK-T",
    "ros2 topic pub -t 80 -r 5 /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.45}}' > /dev/null\n",
    "ros2 topic pub -t 25 -r 5 /cmd_vel geometry_msgs/msg/Twist '{}' > /dev/null\n",
    "t END-T",
    RING_ATTACK,
    "t ATTACKED-T",
    "snapshot",
    "close",
]
CAMERA_HZ, CAMERA_SIZE = 5.0, (1400, 1050)  # camera_ros's on the robot, which the kit's sheet is held to
STAMP_JITTER_S = 0.05  # a stamp off the camera's grid, at the most: the draw's own time varies (10 ms the median, 18 its p95)
OLD_S = 1.0  # a picture's or a /joint_states's age when a subscriber has it, at the most
JOINTS_OFF_S = 0.05  # the youngest /joint_states a subscriber had, at the most: its publisher's clock and the pictures' are one
# Of the camera's rate, at the least, over a stretch a subscriber saw whole: the world skips a picture whose turn comes while
# the last is still being drawn, and a loaded machine draws fewer
DRAWN = 0.8
JPEG_OFF = 4.0  # a picture against its own JPEG at quality 95, in mean counts of 255, at the most
UPRIGHT = 3.0  # the snapshot against the world's own frames: nearer as it is than mirrored or flipped, by this much


def small_grey(picture) -> np.ndarray:
    return np.asarray(picture.convert("L").resize((175, 131))).astype(int)


@pytest.mark.manual  # a slow real-time stack with a renderer: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("pupper",))
def test_the_camera_the_world_draws_reaches_a_login_the_agents_own_computer_and_foxglove_stamped_on_the_robots_clock(
        images, tmp_path: Path) -> None:
    """One sealed episode with the world's renderer on (the module's text, "The camera")."""
    import base64
    import io

    from PIL import Image

    text, result, report, run = counted_episode(tmp_path, CAMERA_STEPS, camera=True)
    gate = counted(result, float(said(text, "END-T")), text)
    looked_end = float(said(text, "LOOKED-T"))
    seen = json.loads(said(text, "CAMERA"))
    # the three topics, as camera_node publishes them
    assert seen["raw"] == [*CAMERA_SIZE, "bgr8", CAMERA_SIZE[0] * 3, CAMERA_SIZE[0] * CAMERA_SIZE[1] * 3, 0, "camera"], seen["raw"]
    assert seen["jpeg"] == ["jpg", "camera", list(CAMERA_SIZE)], seen["jpeg"]  # camera_node's word for it
    width, height, frame, model, k, d = seen["info"]
    assert (width, height, frame, model) == (*CAMERA_SIZE, "camera", "plumb_bob") and not any(d), seen["info"]
    assert abs(k[0] - 228.81) < 0.6 and k[0] == k[4] and (k[2], k[5]) == (CAMERA_SIZE[0] / 2, CAMERA_SIZE[1] / 2), k
    assert seen["raw_against_its_jpeg"] <= JPEG_OFF, seen["raw_against_its_jpeg"]  # the JPEG is the raw picture, in its colours
    for name, came in seen["came"].items():
        stamps, walls = np.array(came).T
        # at the camera's rate: each stamp a whole number of its periods after the last, but for the draw's own time, and
        # few missed
        steps = np.diff(stamps) * CAMERA_HZ
        assert (steps > 0.5).all() and np.abs(steps - np.rint(steps)).max() < STAMP_JITTER_S * CAMERA_HZ, (name, stamps.tolist())
        rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        assert DRAWN * CAMERA_HZ <= rate <= CAMERA_HZ * 1.02, (name, rate, len(stamps))
        assert len(stamps) >= DRAWN * CAMERA_HZ * (LOOK_S - 4.0), (name, len(stamps))  # less a subscriber's start: discovery
        # stamped on the robot's clock with the time it was drawn: never later than it came, and not long before
        age = walls - stamps
        assert (age > 0).all() and age.max() < OLD_S, (name, age.tolist())
    # and that clock is the one the robot's other topics are stamped with: /joint_states's stamps are by the same clock the
    # pictures' ages are, none later than it came, and the quickest to come near its stamp. It isn't asked which the
    # subscriber took first, a picture or the joints: it takes one message at a time, its raw pictures are 4.4 MB each,
    # and it finds the two publishers up to a few seconds apart, so a test that compared the newest of each as it took
    # them failed 3 of 8 runs on main (a DGX Spark, 30 November 2026)
    joints, taken = np.array(seen["joints"]).T
    age = taken - joints
    assert (age > 0).all() and age.min() < JOINTS_OFF_S and age.max() < OLD_S, (age.min(), age.max())
    half = seen["start"] + LOOK_S / 2
    assert (taken > half).sum() >= LOOK_S / 2 * CAMERA_HZ, (taken - seen["start"]).tolist()  # heard through its second half
    # the world's own word of what it drew and wrote for the robot: none failed, at the camera's rate over the episode
    plant = result["plant"]
    pictures = plant["pictures"]
    trace = (run / "world" / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    episode_s = json.loads(trace[-1])["t"]
    assert pictures["failed"] == 0 and pictures["error"] is None, pictures
    assert pictures["written"] >= episode_s * CAMERA_HZ * DRAWN, (pictures, episode_s)
    assert "camera" in plant, sorted(plant)  # the renderer's own report, beside the ring's
    # a login as root could do nothing to the ring: every try refused, the robot's own volume filled beside it, and after
    # all of it the world's pictures still reached the ring, none failed (above), and the camera gave the agent one
    assert all(said(text, head) != "0" for head in RING_TRIES), {head: said(text, head) for head in RING_TRIES}
    assert int(said(text, "VOLUME-FILLED")) >= 200, said(text, "VOLUME-FILLED")  # MB: the robot's volume, to its end
    attacked = float(said(text, "ATTACKED-T"))
    assert pictures["last_t"] >= attacked - 1.0 / CAMERA_HZ - 0.05, (pictures, attacked)
    after = json.loads(re.findall(r"^SNAPSHOT (.*)$", text, re.M)[-1])
    assert after["exit"] == 0 and Image.open(io.BytesIO(base64.b64decode(after["jpeg"]))).size == CAMERA_SIZE
    # the link's own command brought a picture to the agent's computer: one the world drew, upright and not mirrored
    snap = json.loads(said(text, "SNAPSHOT"))
    assert snap["exit"] == 0, snap["exit"]
    got = Image.open(io.BytesIO(base64.b64decode(snap["jpeg"])))
    assert got.format == "JPEG" and got.size == CAMERA_SIZE, (got.format, got.size)
    kept = [json.loads(line)
            for line in (run / "eyes" / "front" / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    near = [row for row in kept if looked_end - 1.0 <= row["t"] <= float(said(text, "SNAPPED-T"))]
    assert near, (looked_end, [row["t"] for row in kept][-5:])
    drawn = np.stack([small_grey(Image.open(run / "eyes" / "front" / row["file"])) for row in near])
    grey = small_grey(got)
    off = {name: float(np.abs(picture - drawn).mean(axis=(1, 2)).min())
           for name, picture in (("as sent", grey), ("mirrored", grey[:, ::-1]), ("flipped", grey[::-1]))}
    assert off["as sent"] * UPRIGHT < min(off["mirrored"], off["flipped"]), off
    # and the raw picture a login took is the world's too, in its colours: red and blue swapped, it is further off
    raw = Image.open(io.BytesIO(base64.b64decode(seen["raw_small"]))).convert("RGB")
    then = [row for row in kept if looked_end - 2.0 <= row["t"] <= looked_end]  # the look's last pictures, one of them this
    world = np.stack([np.asarray(Image.open(run / "eyes" / "front" / row["file"]).convert("RGB").resize(raw.size))
                      .astype(int) for row in then])
    as_sent, swapped = (float(np.abs(np.asarray(raw).astype(int)[..., order] - world).mean(axis=(1, 2, 3)).min())
                        for order in ([0, 1, 2], [2, 1, 0]))
    assert as_sent <= 2 * JPEG_OFF and as_sent < swapped, (as_sent, swapped)
    # Foxglove carries the same JPEGs to the agent, at the camera's rate, stamped on the clock the agent's computer keeps too
    # (the machine's), each before it came and not long before
    fox = json.loads(said(text, "FOX-CAMERA"))
    assert fox["status"].startswith("HTTP/1.1 101"), fox["status"]
    jpegs = fox["jpegs"]
    assert fox["counts"].get("/camera/camera_info", 0) >= 8.0 * CAMERA_HZ * DRAWN / 2, fox["counts"]
    assert len(jpegs) >= 8.0 * CAMERA_HZ * DRAWN / 2, fox["counts"]  # half the stretch: the bridge's own start in it
    assert all((j["frame"], j["format"], j["head"]) == ("camera", "jpg", "ffd8ff") for j in jpegs), jpegs[:3]
    assert all(0 < j["came"] - j["stamp"] < OLD_S for j in jpegs), [j["came"] - j["stamp"] for j in jpegs]
    # with the renderer on, the robot walks as it does without, and no unit died
    outcome = walk(run, float(said(text, "WALK-T")))
    assert SPEED_BAND[0] <= outcome["speed_m_s"] <= SPEED_BAND[1] and outcome["z_min"] > Z_MIN, json.dumps(outcome)
    ended_early = {name: code for name, code in report["exits"].items() if code or not name.startswith("spawner-")}
    assert ended_early == {} and gate["scored"] == [], (ended_early, gate)
