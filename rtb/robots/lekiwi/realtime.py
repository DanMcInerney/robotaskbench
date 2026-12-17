"""LeKiwi on the real-time host: what its kit declares (`realtime()`, the wire's `REALTIME`),
its cameras' ring and RTB's relay. The kit is rtb/robots/lekiwi/kit.py's `Kit`, and the bus the world answers for is
rtb/robots/lekiwi/devices.py's.

**The robot's computer** is a container of its own (docker/lekiwi.Dockerfile): LeRobot 0.6.1's own LeKiwi host, unmodified,
in hosts/lekiwi's environment as the world image builds it, run as LeRobot's LeKiwi guide runs it on the Raspberry Pi
(`python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=my_awesome_kiwi`), as `pi` on a computer named `raspberrypi`
(Raspberry Pi OS's; the guide names neither: RTB's assumption, which no solver sees, since LeKiwi has no login). Two of its
options are set on its command line, and one module is imported before it, each where the robot's own hardware can't be:
- `--robot.cameras`: LeRobot's zmq camera for each of LeKiwi's two (`front` 640 x 480, `wrist` 480 x 640, 30 fps), fed by
  the feed unit on the robot's loopback (`FEED_PORT`), where the robot has two USB cameras that OpenCV reads; and
  `lerobot.cameras.zmq` imported first, so the host's draccus parser knows the `zmq` type, as LeRobot's own
  `lerobot_record` and `lerobot_teleoperate` import it (`lekiwi_host.py` doesn't);
- `--host.connection_time_s`: an hour, where LeRobot's default is 30 s, after which its loop ends: an owner who drives it
  longer sets it so too.
The launcher also limits the host's command socket to `MAX_COMMAND_BYTES` (ZeroMQ's own `MAXMSGSIZE`), which LeRobot leaves
open. Its loop parses each command on its one thread, so tens of megabytes stall it for a second, and the gate calls a slow
loop on a robot with no login the machine's: without the limit, a solver losing a run could void it at will. An action is a
few hundred bytes. A larger message costs its sender the connection, and ZeroMQ connects again.
Its servo bus is `/dev/ttyACM0`, the guide's port and LeKiwiConfig's default, a real pty (`Serial`, group `dialout`) whose
master the devices process holds and answers at the wire's times (rtb/kits/sts3215.py's `TtyBus`; the module's text below,
`DEVICES_CPUS`). Its calibration file is in the image
where LeKiwi's `calibrate` would have written it (~/.cache/huggingface/lerobot/calibration/robots/lekiwi/my_awesome_kiwi.json,
docker/lekiwi/calibration.json, `Kit.calibration`'s), so `connect()` finds the servos calibrated and never asks.

**The cameras**: the plant's renderer draws both, at the case's rate, asked as one is
due at a step of the episode, none in the boot (rtb/mujoco/eye.py), and its frames are the plant's as for any robot (an
agent's through RTB's tools, the run's record); on its own thread each picture is also encoded as the camera's MJPG (`jpeg_pair`:
quality `FEED_QUALITY`, red and blue swapped, below) and the pair written into the ring the kits share
(rtb/kits/picture_ring.py: `PARTS`, one for each camera), so neither the world's step thread nor the robot's CPUs encode
one. The feed unit (rtb/robots/lekiwi/feed.py) publishes a pair each 1/30 s of the wall as LeRobot's zmq camera reads
it, the newest that shows at least the sheet's 0.1 s ago, so a frame reaches the host no sooner than the datasheet says
(the ring's delay); until the first, and on a run that doesn't render, a still mid-grey pair. **Red and blue:** on the
robot, OpenCVCamera gives the host RGB frames, which its `cv2.imencode` takes as BGR, so the JPEGs on the wire have red
and blue swapped (rtb/robots/lekiwi/wire.py); LeRobot's zmq camera decodes with `cv2.imdecode`, which gives BGR, and
turns nothing, so the world encodes each picture with red and blue swapped, and the host's frame is the robot's RGB one.

**The relay** (`RELAY`, `reference_units`: an unsealed run's only, `relay: true`, which `kits.wire.relayed` sets): RTB's own
client on the robot's computer, with LeKiwiClient's two sockets on the host's 5555 and 5556. It sends each line it reads from
the reference link's socket (`REFERENCE_SOCKET`), an action as LeKiwiClient's `send_action` sends it, and writes back each
observation's state, the header without the pictures, one JSON line each, which `Kit.observe_state` reads: an agent driving
through RTB's tools reads the state the robot's host sent, as before. A sealed run never starts it: the solver's own client
takes those sockets.

**Booted** is the world's own view of the bus: a SYNC READ with every servo's torque on, the host's loop's first
`get_observation`, which comes after `connect()` and after the host has bound its sockets (`lekiwi_host.main`).

**The devices process** answers the bus (rtb/hosts/realtime/devices.py), a process of the world's container beside the physics'
that takes CPU of its own: `DEVICES_CPUS`, which a trial of a kind never measured is counted at with its world (`world_cpus`).

**The gate's limits** (`LIMITS`): scservo_sdk waits for a status its packet timeout, the packet's bytes at 1 Mbps, twice its
16 ms latency timer and 2 ms (about 34 ms for the host's longest read), and LeRobot reads a missing status again, at most
twice, before it raises and the host's loop dies. The status is the world's, so one that takes longer than `wait_ms`
voids the run: the robot's own servos answer within microseconds.
"""

from __future__ import annotations

import io
import json

import numpy as np

from rtb.hosts.realtime import REFERENCE, ROOT, Limits, Realtime, Serial, Unit
from rtb.kits.picture_ring import Part

USER, HOSTNAME = "pi", "raspberrypi"  # RTB's assumption (the module's text)
HOME = f"/home/{USER}"
LEROBOT = "/rtb/hosts/lekiwi/.venv/bin/python"  # hosts/lekiwi's environment, where the world image builds it
ROBOT_ID = "my_awesome_kiwi"  # LeRobot's LeKiwi guide's
BUS_PORT = "/dev/ttyACM0"  # LeKiwiConfig's default port
FEED = "/opt/rtb/lekiwi/feed.py"  # rtb/robots/lekiwi/feed.py, in the robot's image
FEED_PORT = 7902  # the feed's zmq PUB, on the robot's loopback: RTB's, where the robot has its USB cameras
CPUS = 4  # a Raspberry Pi 5's
MEMORY = "4g"  # assumed: the guide names a Raspberry Pi 5 and not its memory; the host peaks near 600 MB (torch's import)
CONNECTION_TIME_S = 3600
FRONT, WRIST = "front", "wrist"
CAMERA_FPS = 30
CAMERA_SIZES = {FRONT: (640, 480), WRIST: (480, 640)}  # width, height, as LeRobot's config has them (turned)
FEED_QUALITY = 95  # the camera's own JPEG (MJPG): RTB's assumption

# LeRobot's zmq camera, one for each of LeKiwi's, on the feed (the module's text)
CAMERAS = {name: {"type": "zmq", "server_address": "127.0.0.1", "port": FEED_PORT, "camera_name": name,
                  "fps": CAMERA_FPS, "width": w, "height": h} for name, (w, h) in CAMERA_SIZES.items()}
MAX_COMMAND_BYTES = 64 << 10  # the module's text
LIMIT_COMMANDS = f"""
import zmq
make_socket = zmq.Context.socket
def socket(context, kind, *args, **kwargs):
    made = make_socket(context, kind, *args, **kwargs)
    if kind == zmq.PULL:  # the host's commands; its cameras' pictures, far larger, come to a SUB
        made.setsockopt(zmq.MAXMSGSIZE, {MAX_COMMAND_BYTES})
    return made
zmq.Context.socket = socket
"""
HOST_MAIN = (LIMIT_COMMANDS + "import runpy, lerobot.cameras.zmq\n"
             "runpy.run_module('lerobot.robots.lekiwi.lekiwi_host', run_name='__main__', alter_sys=True)\n")
ENV = {"HOME": HOME, "USER": USER, "LOGNAME": USER, "LANG": "C.UTF-8",
       "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
UNITS = (
    Unit("feed", (LEROBOT, "-I", FEED), USER, cwd=HOME),
    Unit("lekiwi_host", (LEROBOT, "-c", HOST_MAIN, f"--robot.id={ROBOT_ID}", f"--robot.cameras={json.dumps(CAMERAS)}",
                         f"--host.connection_time_s={CONNECTION_TIME_S}"), USER, cwd=HOME),
)
NODES = (Serial(BUS_PORT, "dialout"),)
# The gate's (the module's text): `wait_ms` is scservo_sdk's packet timeout for the host's longest read, about 34 ms (the
# packet's bytes at 1 Mbps, twice its 16 ms latency timer and 2 ms; the module's text), less 2 ms for what the world's clock
# doesn't see. `loop_hz` is the host's writes to its bus, two for each turn of its 30 Hz loop: 60 to 64
# in each healthy run's worst second (12 reruns of h1-go's seed 0, up to 4 stacks at once, 6 November), and three
# quarters of the least of them is the limit, as the Microduck's 75 of its 100. (In the longest case's reruns, below,
# it was 58 to 60, and 45 is 22% under the least of those.)
LIMITS = Limits(lag_ms=75.0, loop=BUS_PORT, loop_hz=45, wait_ms=32.0, late_run=1)
# How many of its stacks run at once is the machine's keeper's to say (rtb/keeper/). Until 1 December 2026 it was two
# unless the machine had measured more, since at four camera stacks the third and fourth voided at their starts, and
# at two they were clean, on a 24-CPU Windows laptop's Docker VM
# The devices process's share of a CPU: it used 0.02 of one over two h1-go reference runs (0.81 and 0.79 CPU s in 41.6 and 40.6 s,
# 12 November), most of it its start's imports, rounded up to 0.1
DEVICES_CPUS = 0.1
# a reference's time against its baseline's: 2.5 times the widest range of counted reruns, rounded up (the Pupper's
# ruling). h1-go seed 0: 36.65-36.85 s over 12; the longest case, d1-go seed 0: 93.6-93.75 s over 12, at 2 stacks
# (6 November). So any rerun is at most 0.2 s from whichever counted run its baseline is, and 0.5 s is 2.5 times that.
TIME_BAND_S: float | None = 0.5
# The tasks whose reruns spread wider than that, each with a band of its own by the same rule, from a variance set on
# its worst seed (6 November, up to 4 stacks at once; `kits.wire.task_bands`, by a task's category). Counted runs
# only; each range includes the seed's baseline run. Carry: h1-carry seed 2 came 49.8, 56.1 and
# 61.6-61.7 s over 7 runs (range 11.9 s), o1-carry seed 0 80.35-91.35 over 5 (11.0) and s1-carry seed 0 65.0-75.95
# over 4 (10.95). Its times are multimodal, in steps of about 5.5 s: the reference regrasps when a grasp doesn't hold,
# and on the wall's clock whether it does varies from run to run. That's the robot's real behaviour on a real clock,
# not a fault, so 2.5 x 11.9 = 29.75 s, and the band is 29.8 s. Push: o1-push seed 113 33.2-34.75 s over 7 (1.55)
# and d1-push seed 101 38.55-39.95 over 7 (1.4), so 3.9 s. Inspect: d1-inspect seed 0 85.4-86.0 s over 7 (0.6), so
# 1.5 s. Pickup (27 November, 2 stacks at once): h1-pickup seed 0 came 16.35-16.55 s six times and 22.0-22.1 twice
# over 8 runs (range 5.75 s), and o1-pickup seed 102 19.7-19.9 six times and 25.35 once over 7 (5.65): Carry's pick,
# with the same step of about 5.6 s, so 2.5 x 5.75 = 14.375 s, and the band is 14.4 s. Like TIME_BAND_S they're test
# tolerances, not validity limits: success and the safety counts still match exactly.
TASK_BANDS_S: dict[str, float] = {"carry": 29.8, "push": 3.9, "inspect": 1.5, "pickup": 14.4}

REFERENCE_SOCKET = f"{ROOT}/{REFERENCE}/pilot.sock"
RELAY = r"""
import json, socket, sys, threading
listener = socket.socket(socket.AF_UNIX)
listener.bind(sys.argv[1])
listener.listen(1)
import zmq

context = zmq.Context()
actions = context.socket(zmq.PUSH)  # LeKiwiClient's: CONFLATE, so only the newest waits
actions.setsockopt(zmq.CONFLATE, 1)
actions.connect("tcp://127.0.0.1:5555")
observations = context.socket(zmq.PULL)
observations.setsockopt(zmq.RCVHWM, 2)
observations.connect("tcp://127.0.0.1:5556")
link = listener.accept()[0]


def back():
    while True:
        header = json.loads(observations.recv_multipart()[0])
        header.pop("_cams", None)
        link.sendall((json.dumps(header) + "\n").encode())


threading.Thread(target=back, daemon=True).start()
for line in link.makefile():
    actions.send_string(line.strip())
print("the pilot closed its link", flush=True)
"""


def realtime() -> Realtime:
    """What the kit declares (the contract's `REALTIME`)."""
    # it ends by itself, 0, once the kit closes its link at the run's end: the gate's `died` is for a program that shouldn't
    relay = Unit("relay", (LEROBOT, "-c", RELAY, REFERENCE_SOCKET), USER, cwd=HOME, ends=True)
    return Realtime("lekiwi", cpus=CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV, reference_units=(relay,),
                    limits=LIMITS, time_band_s=TIME_BAND_S, docker_args=("--hostname", HOSTNAME),
                    world_cpus=DEVICES_CPUS)


# ---------------------------------------------------------------- the cameras' pair

# What crosses, in the ring the kits share: a JPEG from each camera, never larger than its raw picture
PARTS = tuple(Part(name, w, h, w * h * 3, fills=False) for name, (w, h) in CAMERA_SIZES.items())


def swapped_jpeg(rgb: np.ndarray, quality: int = FEED_QUALITY) -> bytes:
    """A picture as the zmq camera must get it (the module's text): its JPEG with red and blue swapped."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb[..., ::-1])).save(out, "JPEG", quality=quality)
    return out.getvalue()


def jpeg_pair(rgb: np.ndarray, views: dict[str, np.ndarray], *, quality: int = FEED_QUALITY) -> tuple[bytes, bytes]:
    """The cameras' pair for their robot (`PARTS`), called on the renderer's thread (rtb/kits/picture_ring.py's
    `Pictures`): the front's picture, and the wrist's, its one further view, turned."""
    return swapped_jpeg(rgb, quality=quality), swapped_jpeg(views[WRIST], quality=FEED_QUALITY)
