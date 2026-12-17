"""The SO-101 follower arm on the real-time host: what its kit declares (`realtime()`, the wire's `REALTIME`). The kit
is rtb/robots/so101/kit.py's `Kit`, the bus the world answers rtb/robots/so101/devices.py's, the camera's feed
rtb/kits/zmq_feed.py, and RTB's relay rtb/kits/lerobot_relay.py.

**The arm's PC** is a container of its own (docker/so101.Dockerfile): the computer the arm's serial bus adapter and its
wrist camera are plugged into, which has no part of the arm's own. LeRobot's SO-101 guide names none, so its account,
`lerobot`, its name, `so101-pc`, and its 4 CPUs and 8 GB are RTB's assumptions, the B601's. It holds LeRobot 0.6.1 as
an owner installs it, in ~/lerobot/.venv (hosts/lekiwi's environment, LeKiwi's own: the SO-101 is LeKiwi's arm), and
the calibration file LeRobot's `calibrate` writes for the follower `ROBOT_ID` (docker/so101/calibration.json, the kit's
`calibration()`), so `connect()` finds the arm calibrated and never asks. Its bus adapter is `/dev/ttyACM0`, the port
LeRobot's SO-101 guide finds, a real pty (`Serial`, group `dialout`) whose master the devices process holds and answers
as the six STS3215 servos (rtb/kits/sts3215.py's `TtyBus`). Its units, as an owner's computer runs them at power-on,
both root's, as the B601's: the camera's feed (`FEED`, a system service standing in for the camera's USB device, so a
solver's `pkill python` doesn't stop it) and the distribution's `sshd` (`SSHD`: docker/so101/sshd.sh makes this
episode's keys in the PC's own /run, `LOGIN_DIR`). No program of the arm's runs until someone runs one: the servos'
torque is off at power-on, and the arm lies limp, folded on its board (rtb/robots/so101/kit.py's `limp`).

**A sealed run** gives the solver a login to the PC, where it runs LeRobot itself: `SO101Follower` on `/dev/ttyACM0`
with `id=ROBOT_ID`, and the wrist camera through LeRobot's zmq camera at `127.0.0.1:FEED_PORT`
(rtb/robots/so101/wire.py's `ABOUT`). The real arm's wrist camera is a USB camera that LeRobot reads with OpenCV, which
needs the camera's own device; RTB can't make one, so the camera is LeRobot's zmq camera, fed on the PC's loopback from
the pictures the world draws: a stated change of the camera's source, as the B601's.

**An unsealed run** (`relay: true`) adds RTB's relay (`reference_units`), which drives LeRobot's follower with every
action the kit writes to the reference link's socket and passes each observation's state back.

**Booted** (`Kit.booted`): with the relay, once the follower's first read of the servos finds every torque on, after
`connect()` (the bus's own word: rtb/kits/sts3215_devices.py's `looping`); without it, `SEALED_BOOT_NS` on the boot's
clock with no unit exited, the feed and sshd up.

**The gate's limits** (`LIMITS`): scservo_sdk waits for a status its packet timeout, about 34 ms for a read of the six
(LeKiwi's text: the packet's bytes at 1 Mbps, twice its 16 ms latency timer and 2 ms), and LeRobot reads a missing
status again at most twice before it raises, so an answer the world makes later than `wait_ms` voids the run: the servos
answer within microseconds. The arm's PC has no loop of its own on the bus (the solver's program sets its rate), so the
gate checks none.

**The devices process** answers the bus, with a share of a CPU of its own: `DEVICES_CPUS`, LeKiwi's, whose bus carries
more.
"""

from __future__ import annotations

from rtb.hosts.realtime import Limits, Realtime, Serial, Unit
from rtb.kits import lerobot_relay

USER, HOSTNAME = "lerobot", "so101-pc"  # RTB's assumption (the module's text)
HOME = f"/home/{USER}"
LEROBOT = f"{HOME}/lerobot/.venv/bin/python"  # hosts/lekiwi's environment, where the image copies it
ROBOT_ID = "my_awesome_follower_arm"  # the follower's `id`, LeRobot's SO-101 guide's: its calibration file's name
BUS_PORT = "/dev/ttyACM0"
CALIBRATION = f"{HOME}/.cache/huggingface/lerobot/calibration/robots/so_follower/{ROBOT_ID}.json"
FEED = "/opt/rtb/so101/feed.py"  # rtb/kits/zmq_feed.py, in the robot's image, beside picture_ring.py
FEED_PORT = 5555  # the zmq camera's default port (ZMQCameraConfig), on the PC's loopback
CAMERA = "wrist"  # its camera_name
CAMERA_SIZE = (480, 640)  # width, height: the kit's camera, upright (its sheet's text)
CAMERA_FPS = 30
CPUS = 4
MEMORY = "8g"  # the follower's process peaks near 600 MB (torch's import, as LeKiwi's host), a sealed solver's own more
SSHD = Unit("sshd", ("/bin/sh", "/etc/rtb/so101/sshd.sh"), "root")
# In the PC: `id_ed25519`, the solver's key, `host_key.pub`, and `ready` once both are written, just before sshd starts
LOGIN_DIR = "/run/rtb-login"
ENV = {"HOME": HOME, "USER": USER, "LOGNAME": USER, "LANG": "C.UTF-8",
       "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
# The camera's server is a system service, root's as sshd is (rtb/robots/b601/realtime.py's UNITS says why). `-B`: root
# writes no bytecode into the account's environment.
UNITS = (Unit("feed", (LEROBOT, "-I", "-B", FEED, CAMERA, *map(str, CAMERA_SIZE), str(FEED_PORT)), "root"), SSHD)
NODES = (Serial(BUS_PORT, "dialout"),)
# scservo_sdk's packet timeout for a read of the six, about 34 ms, less 2 ms for what the world's clock doesn't see
LIMITS = Limits(lag_ms=75.0, wait_ms=32.0, late_run=1)
DEVICES_CPUS = 0.1  # LeKiwi's, for nine servos and a loop at 30 Hz (rtb/robots/lekiwi/realtime.py)
SEALED_BOOT_NS = 1_000_000_000  # the boot's clock, with no relay: the units' start (the B601's)
# A reference's time against its baseline's, either way: 2.5 times the widest range of counted reruns, rounded up (the
# Pupper's ruling, as LeKiwi's and the B601's). 2 December 2026, through the wire on DGX Sparks, the pilot solving off
# the world's thread: 8 reruns of each task's seed 0 on one Spark, each range with the seed's baseline run, recorded on
# another: h1-place, a Place, 12.45-12.7 s; h3-find-place-place, the longest case, 26.3-26.55 s, each of its tasks
# within 0.15 s; o1-pickup-b, the suite's reference row, 6.8-6.9 s; h1-find-b 3.85-3.95 s and d1-find-b 3.75-3.8 s. So
# 2.5 x 0.25 = 0.625 s, and the band is 0.7 s. A test tolerance, not a validity limit: success and the safety counts
# still match exactly.
TIME_BAND_S: float | None = 0.7
# The tasks whose reruns spread wider than that on another seed, each with a band of its own by the same rule, from its
# worst seed (LeKiwi's `TASK_BANDS_S`; `kits.wire.task_bands`, by a task's category). The same day, each shipped seed
# run once more, then the seeds that moved most 8 times more, each range with the seed's baseline run. Place:
# h3-find-place-place seed 1's second Place came 9.45-23.4 s (range 13.95 s); h1-place seed 101 15.2-23.25 s, and
# h2-find-place seed 1's Place 15.4-23.2 s. Its times come in steps of 7 to 8 s: on some seeds the fixed jaw meets the
# board as the hand comes down on a thing to pick it, the arm stalls there short of its point, and the reference's wait
# for `arrived` gives up after 8 s and closes the jaws anyway (rtb/core/references/station.py's TIMEOUT_S; traced in
# process on h3's seed 1, the hand 2.5 cm off its point). On the wall's clock whether the jaw meets the board varies
# from run to run. So 2.5 x 13.95 = 34.875 s, and the band is 34.9 s. Pickup: s1-pickup-b seed 101 came 6.4-8.05 s
# (1.65 s), so 4.2 s; every other shipped pickup seed moved 0.15 s at most. Like TIME_BAND_S, test tolerances.
TASK_BANDS_S: dict[str, float] = {"place": 34.9, "pickup": 4.2}


def realtime() -> Realtime:
    """What the kit declares (the contract's `REALTIME`)."""
    relay = lerobot_relay.unit(LEROBOT, "lerobot.robots.so_follower", "SO101Follower", "SO101FollowerConfig", BUS_PORT,
                               ROBOT_ID, USER, HOME)
    return Realtime("so101", cpus=CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV, reference_units=(relay,),
                    login=LOGIN_DIR, limits=LIMITS, time_band_s=TIME_BAND_S, docker_args=("--hostname", HOSTNAME),
                    world_cpus=DEVICES_CPUS)
