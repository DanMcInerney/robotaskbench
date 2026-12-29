"""The B601-DM on the real-time host: LeRobot 0.7.0 on the arm's PC (docker/b601.Dockerfile, rtb/kits/arm_pc.py), with
the follower's calibration file.

LeRobot's RealSense class needs the camera's USB device under Intel's `pyrealsense2`, which RTB can't make, so the PC
has a stand-in for that module (rtb/kits/realsense_sdk.py)."""

from __future__ import annotations

from rtb.hosts.realtime import Realtime
from rtb.kits import lerobot_relay, realsense_sdk
from rtb.kits.arm_pc import arm_pc

from .body import GRIPPER, JOINTS, LIMITS_DEG

USER, HOSTNAME = "rebot", "rebot-pc"  # assumed
HOME = f"/home/{USER}"
LEROBOT = f"{HOME}/lerobot/.venv/bin/python"
ROBOT_ID = "rebot_b601"  # the calibration file's name
BUS_PORT = "/dev/ttyACM0"  # LeRobot's B601 guide's
CALIBRATION = f"{HOME}/.cache/huggingface/lerobot/calibration/robots/rebot_b601_follower/{ROBOT_ID}.json"
CAMERA = "wrist"  # its name in the follower's config
CAMERA_SERIAL = realsense_sdk.SERIAL
CAMERA_SIZE = (realsense_sdk.WIDTH, realsense_sdk.HEIGHT)
CAMERA_FPS = realsense_sdk.RATES[0]
# s, a reference's time against its baseline's, for tests: 2.5 times the widest range of reruns, 0.15 s (measured)
TIME_BAND_S = 0.4


def realtime() -> Realtime:
    relay = lerobot_relay.unit(LEROBOT, "lerobot.robots.rebot_b601_follower", "RebotB601Follower",
                               "RebotB601FollowerRobotConfig", BUS_PORT, ROBOT_ID, USER, HOME)
    # motorbridge waits 50 ms for a register's answer
    return arm_pc("b601", USER, HOSTNAME, (BUS_PORT,), (), relay, wait_ms=48.0, time_band_s=TIME_BAND_S)


def calibration() -> dict:
    """LeRobot's file, as `RebotB601Follower.calibrate` writes it: each range is the profile's soft limits in whole
    degrees. docker/b601/calibration.json is this."""
    return {name: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": int(LIMITS_DEG[name][0]),
                   "range_max": int(LIMITS_DEG[name][1])} for i, name in enumerate((*JOINTS, GRIPPER))}
