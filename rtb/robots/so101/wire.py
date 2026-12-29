"""The SO-101's link: a login as `lerobot` to the PC the arm is plugged into, at the address in `ROBOT_HOST`, where
LeRobot 0.6.1 drives the arm as for an owner sitting there (rtb/kits/lerobot_pc.py)."""

from __future__ import annotations

from rtb.kits import lerobot_pc
from rtb.kits.sts3215 import MISSING
from rtb.kits.wire import WIFI, KitLink

from .realtime import (BUS_PORT, CAMERA, CAMERA_FPS, CAMERA_SIZE, FEED_PORT, LEROBOT, ROBOT_ID, TASK_BANDS_S, USER,
                       realtime)

REALTIME = realtime()
CAMERA_SNAPSHOT = lerobot_pc.snapshot(USER, LEROBOT, lerobot_pc.zmq_camera(FEED_PORT, CAMERA))
_LINK = (f"The arm is on your network at the address in the environment variable ROBOT_HOST: the PC an SO-101 follower "
         f"arm is plugged into. Log in with `ssh {USER}@$ROBOT_HOST`, a shell on that PC: your ssh already has this "
         f"episode's key and the PC's host key. `{USER}` has `sudo` and the dialout group. LeRobot 0.6.1 is installed "
         f"in ~/lerobot/.venv ({LEROBOT}), with the arm's calibration file for the follower id `{ROBOT_ID}`, so "
         f"connect() doesn't ask for one. That environment has NumPy but no SciPy, and the PC no pip and no unzip. "
         f"The arm's servo bus adapter is {BUS_PORT}: "
         "`from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig`; "
         f"`robot = SO101Follower(SO101FollowerConfig(port='{BUS_PORT}', id='{ROBOT_ID}'))`; `robot.connect()`, then "
         "`robot.get_observation()` (`shoulder_pan.pos`, `shoulder_lift.pos`, `elbow_flex.pos`, `wrist_flex.pos` and "
         "`wrist_roll.pos` in degrees, `gripper.pos` from 0 shut to 100 open) and "
         "`robot.send_action({'shoulder_pan.pos': 10.0, ...})`. The servos' torque is off at power-on, so the arm lies "
         "limp, folded with its gripper on the board, until a program connects the follower, which turns it on; "
         "disconnect() turns it off again, and the arm falls. A program that ends without it leaves the servos holding "
         "their last goals. Connecting takes a few seconds, most of it LeRobot's import of PyTorch: a program that "
         f"keeps running between your commands holds the arm as you leave it. {MISSING} ")
ABOUT = _LINK + lerobot_pc.camera_text("a USB camera on the real arm's wrist mount", "the camera's USB device",
                                       FEED_PORT, CAMERA, CAMERA_SIZE, CAMERA_FPS, CAMERA_SNAPSHOT)


def about(options: dict) -> str:
    return _LINK + lerobot_pc.NO_CAMERA if options.get("camera") is False else ABOUT


KIT_LINK = KitLink(wire=lerobot_pc.Wire, about=about, realtime=REALTIME, radio=WIFI, task_bands_s=TASK_BANDS_S)
