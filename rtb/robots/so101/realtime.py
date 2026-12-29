"""The SO-101 on the real-time host: LeRobot 0.6.1 on the arm's PC (docker/so101.Dockerfile, rtb/kits/arm_pc.py), with
the follower's calibration file. Nothing drives the arm until a program on it does.

The real wrist camera is a USB device, which RTB can't make, so it is LeRobot's zmq camera, fed on the PC's loopback.
"""

from __future__ import annotations

from rtb.hosts.realtime import Realtime, Unit
from rtb.kits import lerobot_relay
from rtb.kits.arm_pc import arm_pc

USER, HOSTNAME = "lerobot", "so101-pc"  # assumed
HOME = f"/home/{USER}"
LEROBOT = f"{HOME}/lerobot/.venv/bin/python"
ROBOT_ID = "my_awesome_follower_arm"  # LeRobot's SO-101 guide's: the calibration file's name
BUS_PORT = "/dev/ttyACM0"
CALIBRATION = f"{HOME}/.cache/huggingface/lerobot/calibration/robots/so_follower/{ROBOT_ID}.json"
FEED = "/opt/rtb/so101/feed.py"  # rtb/kits/zmq_feed.py, in the robot's image
FEED_PORT = 5555  # ZMQCameraConfig's default
CAMERA = "wrist"  # its camera_name
CAMERA_SIZE = (480, 640)  # width, height: the kit's camera, upright (its sheet's text)
CAMERA_FPS = 30
# s, a reference's time against its baseline's, for tests: 2.5 times the widest range of reruns, 0.25 s (measured)
TIME_BAND_S = 0.7
# By the same rule from its worst seed, where reruns spread wider: Place's 13.95 s (on some seeds the fixed jaw meets
# the board, or doesn't, as the hand comes down) and Pickup's 1.65
TASK_BANDS_S: dict[str, float] = {"place": 34.9, "pickup": 4.2}


def realtime() -> Realtime:
    # root's, so a solver's `pkill python` doesn't stop the camera. `-B`: no bytecode of root's in its environment
    feed = Unit("feed", (LEROBOT, "-I", "-B", FEED, CAMERA, *map(str, CAMERA_SIZE), str(FEED_PORT)), "root")
    relay = lerobot_relay.unit(LEROBOT, "lerobot.robots.so_follower", "SO101Follower", "SO101FollowerConfig", BUS_PORT,
                               ROBOT_ID, USER, HOME)
    # scservo_sdk waits about 34 ms for a read of the six (the bytes at 1 Mbps, twice its 16 ms latency timer and 2 ms)
    return arm_pc("so101", USER, HOSTNAME, (BUS_PORT,), (feed,), relay, wait_ms=32.0, time_band_s=TIME_BAND_S)
