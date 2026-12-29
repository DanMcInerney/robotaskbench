"""LeKiwi on the real-time host, its cameras' pair and RTB's relay. Its computer is a container
(docker/lekiwi.Dockerfile) that runs LeRobot 0.6.1's host as LeRobot's guide does on the Raspberry Pi. RTB's changes:
- `--robot.cameras`: LeRobot's zmq cameras in the place of USB ones, their type imported first.
- `--host.connection_time_s`: an hour, where LeRobot's loop ends after 30 s.
- `MAX_COMMAND_BYTES` on the command socket. Tens of megabytes would stall the host's one thread and look like the
  machine's fault, so a solver losing a run could void it at will.

The pictures cross with red and blue swapped: the host gets RGB on the robot, and the zmq camera decodes a JPEG to BGR.
"""

from __future__ import annotations

import io
import json

import numpy as np

from rtb.hosts.realtime import RELAY_SOCKET, Limits, Realtime, Serial, Unit, login_env
from rtb.kits.picture_ring import Part

USER, HOSTNAME = "pi", "raspberrypi"  # Raspberry Pi OS's (assumed)
HOME = f"/home/{USER}"
LEROBOT = f"{HOME}/lerobot/.venv/bin/python"
ROBOT_ID = "my_awesome_kiwi"  # LeRobot's LeKiwi guide's
BUS_PORT = "/dev/ttyACM0"  # LeKiwiConfig's default port
FEED = "/opt/rtb/lekiwi/feed.py"  # in the robot's image
FEED_PORT = 7902  # the feed's zmq PUB, on the robot's loopback
CPUS = 4  # a Raspberry Pi 5's
MEMORY = "4g"  # assumed: the guide names a Raspberry Pi 5, not its memory. The host peaks near 600 MB (torch)
CONNECTION_TIME_S = 3600
FRONT, WRIST = "front", "wrist"
CAMERA_FPS = 30
CAMERA_SIZES = {FRONT: (640, 480), WRIST: (480, 640)}  # width, height, as LeRobot's config has them (turned)
FEED_QUALITY = 95  # the camera's own JPEG (assumed)
CAMERAS = {name: {"type": "zmq", "server_address": "127.0.0.1", "port": FEED_PORT, "camera_name": name,
                  "fps": CAMERA_FPS, "width": w, "height": h} for name, (w, h) in CAMERA_SIZES.items()}
MAX_COMMAND_BYTES = 64 << 10  # an action is a few hundred. A larger message costs its sender the connection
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
ENV = login_env(USER)
UNITS = (
    Unit("feed", (LEROBOT, "-I", FEED), USER, cwd=HOME),
    Unit("lekiwi_host", (LEROBOT, "-c", HOST_MAIN, f"--robot.id={ROBOT_ID}", f"--robot.cameras={json.dumps(CAMERAS)}",
                         f"--host.connection_time_s={CONNECTION_TIME_S}"), USER, cwd=HOME),
)
NODES = (Serial(BUS_PORT, "dialout"),)
# scservo_sdk waits about 34 ms for the host's longest read (the bytes at 1 Mbps, twice its 16 ms latency timer and 2
# ms), less 2 ms for what the world's clock doesn't see. A real servo answers within microseconds, so one later answer
# voids the run. `loop_hz`: three quarters of the host's 60 writes to its bus in healthy runs' worst second (measured)
LIMITS = Limits(lag_ms=75.0, loop=BUS_PORT, loop_hz=45, wait_ms=32.0, late_run=1)
DEVICES_CPUS = 0.1  # the devices process's share of a CPU: 0.02 measured, rounded up
# s, a reference's time against its baseline's, for tests: 2.5 times the widest range of reruns, 0.2 s (measured)
TIME_BAND_S: float | None = 0.5
# By the same rule from its worst seed, where reruns spread wider (measured). Carry's and Pickup's times come in steps
# of about 5.5 s: the reference grasps again when a grasp doesn't hold
TASK_BANDS_S: dict[str, float] = {"carry": 29.8, "push": 3.9, "inspect": 1.5, "pickup": 14.4}

# RTB's client on the robot's computer, in unsealed runs only: it sends each line of the kit's link as an action, and
# each observation's state back, without the pictures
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
    # it ends by itself, with 0, once the kit closes its link
    relay = Unit("relay", (LEROBOT, "-c", RELAY, RELAY_SOCKET), USER, cwd=HOME, ends=True)
    return Realtime("lekiwi", cpus=CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV, reference_units=(relay,),
                    limits=LIMITS, time_band_s=TIME_BAND_S, docker_args=("--hostname", HOSTNAME),
                    world_cpus=DEVICES_CPUS)


# in the ring: a JPEG from each camera, never larger than its raw picture
PARTS = tuple(Part(name, w, h, w * h * 3, fills=False) for name, (w, h) in CAMERA_SIZES.items())


def swapped_jpeg(rgb: np.ndarray, quality: int = FEED_QUALITY) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb[..., ::-1])).save(out, "JPEG", quality=quality)
    return out.getvalue()


def jpeg_pair(rgb: np.ndarray, views: dict[str, np.ndarray], *, quality: int = FEED_QUALITY) -> tuple[bytes, bytes]:
    return swapped_jpeg(rgb, quality=quality), swapped_jpeg(views[WRIST], quality=FEED_QUALITY)
