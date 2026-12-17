"""The reBot B601-DM on the real-time host: what its kit declares (`realtime()`, the
wire's `REALTIME`), RTB's relay, and the calibration file. The kit is rtb/robots/b601/kit.py's `Kit`, the bus the world
answers for rtb/robots/b601/devices.py's, and the camera's feed rtb/kits/zmq_feed.py.

**The arm's PC** is a container of its own (docker/b601.Dockerfile): the computer the arm's USB-CAN bridge and its D405 are
plugged into, which has no part of the arm's own. Seeed names none, so its account, `rebot`, its name, `rebot-pc`, and its
4 CPUs and 8 GB are RTB's assumptions. It holds LeRobot 0.7.0 with its `rebot` extra, as an owner installs it, in
~/lerobot/.venv (docker/b601's environment, with PyTorch's CPU wheels), and the calibration file LeRobot's `calibrate`
writes for the follower `ROBOT_ID` (docker/b601/calibration.json, the kit's `calibration()`), so `connect()` finds the
arm calibrated and never asks. Its bridge is `/dev/ttyACM0`, LeRobot's config's default port, a real pty (`Serial`, group
`dialout`) whose master the devices process holds and answers as Damiao's bridge and the arm's seven motors
(rtb/kits/damiao.py). Its units, as an owner's computer runs them at power-on, both root's: the camera's feed (`FEED`,
a system service standing in for the D405's USB device: `UNITS` says why it isn't the account's) and the
distribution's `sshd` (`SSHD`, the Pupper's pattern: docker/b601/sshd.sh makes this episode's keys in the
PC's own /run, `LOGIN_DIR`, for the seal to hand on). No program of the arm's runs until someone runs one: the motors are
disabled at power-on, and the arm sits limp where its sit-down pose lets it fall (rtb/robots/b601/arm.py's `limp`).

**A sealed run** gives the solver a login to the PC, where it runs LeRobot itself: `RebotB601Follower` on
`/dev/ttyACM0` with `id=ROBOT_ID`, and the wrist camera through LeRobot's zmq camera at `127.0.0.1:FEED_PORT`
(rtb/robots/b601/wire.py's `ABOUT`). The D405 is a USB 3 camera that LeRobot reads with its RealSense camera, which
needs the camera's own USB device; RTB can't make one, so the camera is LeRobot's zmq camera, fed on the PC's loopback
from the pictures the world draws (the feed's text): a stated change of the camera's source.

**An unsealed run** (`relay: true`, which only `kits.wire.relayed` sets) adds RTB's relay (rtb/kits/lerobot_relay.py,
`reference_units`): RTB's own program on the PC, which drives LeRobot's follower as an owner's script does, with
every action the kit writes to the reference link's socket, and passes each observation's state back, which
`Kit.observe_state` reads. A sealed run never starts it.

**Booted** (`Kit.booted`): with the relay, once every motor has acted on a command of its mode since it was enabled, the
relay's first hold (the bus's own word: rtb/robots/b601/devices.py's `held`); without it, `SEALED_BOOT_NS` on the boot's
clock with no unit exited, the feed and sshd up.

**The gate's limits** (`LIMITS`): motorbridge waits 50 ms for a register's answer (`ensure_mode`'s, up to three tries,
then LeRobot's `connect` raises), so an answer the world makes later than `wait_ms` voids the run: the motors answer in
under a millisecond. The arm's PC has no loop of its own on the bus (the solver's program sets its rate), so the gate
checks none.

**The devices process** answers the bus, with a share of a CPU of its own: `DEVICES_CPUS`, which a trial of a kind
never measured is counted at with its world (`world_cpus`).
"""

from __future__ import annotations

from rtb.hosts.realtime import Limits, Realtime, Serial, Unit
from rtb.kits import lerobot_relay

from .body import GRIPPER, JOINTS, LIMITS_DEG

USER, HOSTNAME = "rebot", "rebot-pc"  # RTB's assumption (the module's text)
HOME = f"/home/{USER}"
LEROBOT = f"{HOME}/lerobot/.venv/bin/python"  # docker/b601's environment, where the image builds it
ROBOT_ID = "rebot_b601"  # the follower's `id`: its calibration file's name
BUS_PORT = "/dev/ttyACM0"  # RebotB601FollowerConfig's `port`, LeRobot's B601 guide's
CALIBRATION = f"{HOME}/.cache/huggingface/lerobot/calibration/robots/rebot_b601_follower/{ROBOT_ID}.json"
FEED = "/opt/rtb/b601/feed.py"  # rtb/kits/zmq_feed.py, in the robot's image, beside picture_ring.py
FEED_PORT = 5555  # the zmq camera's default port (ZMQCameraConfig), on the PC's loopback
CAMERA = "wrist"  # its camera_name
CAMERA_SIZE = (640, 480)  # width, height: the kit's camera
CAMERA_FPS = 30
CPUS = 4
MEMORY = "8g"  # the follower's process peaks near 600 MB (torch's import), a sealed solver's own more
SSHD = Unit("sshd", ("/bin/sh", "/etc/rtb/b601/sshd.sh"), "root")
# In the PC: `id_ed25519`, the solver's key, `host_key.pub`, and `ready` once both keys are written, just before sshd starts
LOGIN_DIR = "/run/rtb-login"
ENV = {"HOME": HOME, "USER": USER, "LOGNAME": USER, "LANG": "C.UTF-8",
       "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
# The camera's server is a system service, root's as sshd is and as the Microduck's feed is, not a program of the
# login's account: the real arm's D405 is a USB device, which no command an owner gives their own programs can stop. As
# `rebot`'s (until 30 November 2026) it ran under LeRobot's interpreter in the solver's own account, so a solver that
# stopped its own background script with `pkill -f lerobot` or `pkill python` lost the wrist camera for the rest of the
# episode: no unit is started again. It needs nothing of the account's: the ring is 0644 and its port is the
# loopback's. `-B`: root writes no bytecode into the account's environment. `sudo` still stops it, as it stops sshd.
UNITS = (Unit("feed", (LEROBOT, "-I", "-B", FEED, CAMERA, *map(str, CAMERA_SIZE), str(FEED_PORT)), "root"), SSHD)
NODES = (Serial(BUS_PORT, "dialout"),)
# motorbridge's wait for a register's answer, 50 ms, less 2 ms for what the world's clock doesn't see (the module's text)
LIMITS = Limits(lag_ms=75.0, wait_ms=48.0, late_run=1)
# The devices process's share of a CPU: the bus's frames are LeKiwi's few hundred a second, so LeKiwi's 0.1
DEVICES_CPUS = 0.1
SEALED_BOOT_NS = 1_000_000_000  # the boot's clock, with no relay: the units' start (the module's text)
# A reference's time against its baseline's, either way: 2.5 times the widest range of counted reruns, rounded up (the
# Pupper's ruling, as LeKiwi's). 30 November 2026, through the wire on a DGX Spark, up to six stacks at once, 8 reruns of
# each task's seed 0, each range with the seed's baseline run: h1-place, a Place, the longest task, 13.6-13.75 s;
# h1-pickup-b, the suite's reference row, 7.35-7.4 s; h1-find-b 4.2-4.25 s and d1-find-b 4.9 s each time. So
# 2.5 x 0.15 = 0.375 s, and the band is 0.4 s. A test tolerance, not a validity limit: success and the safety counts
# still match exactly.
TIME_BAND_S: float | None = 0.4

def realtime() -> Realtime:
    """What the kit declares (the contract's `REALTIME`)."""
    relay = lerobot_relay.unit(LEROBOT, "lerobot.robots.rebot_b601_follower", "RebotB601Follower",
                               "RebotB601FollowerRobotConfig", BUS_PORT, ROBOT_ID, USER, HOME)
    return Realtime("b601", cpus=CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV, reference_units=(relay,),
                    login=LOGIN_DIR, limits=LIMITS, time_band_s=TIME_BAND_S, docker_args=("--hostname", HOSTNAME),
                    world_cpus=DEVICES_CPUS)


def calibration() -> dict:
    """LeRobot's calibration file for the arm (what `RebotB601Follower.calibrate` writes once the arm is set at its zero):
    each motor's send id, no drive mode or homing offset, and its range the profile's soft limits in whole degrees.
    docker/b601/calibration.json is this, which tests/test_b601_realtime.py holds it to."""
    return {name: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": int(LIMITS_DEG[name][0]),
                   "range_max": int(LIMITS_DEG[name][1])} for i, name in enumerate((*JOINTS, GRIPPER))}
