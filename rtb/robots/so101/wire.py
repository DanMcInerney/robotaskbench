"""The SO-101's own link: a login as `lerobot` to the PC the arm is plugged into, at the address in `ROBOT_HOST`, where
LeRobot 0.6.1 drives the arm as an owner sitting at that PC does (rtb/robots/so101/realtime.py's text). The login
carries the camera: LeRobot's zmq camera on the PC's loopback. The wire, and what a solver is told of the camera, are an
arm's PC's (rtb/kits/lerobot_pc.py), as the B601's are; the kit declares the PC, `REALTIME`.
"""

from __future__ import annotations

from rtb.kits import lerobot_pc
from rtb.kits.sts3215 import MISSING
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink

from .realtime import (BUS_PORT, CAMERA, CAMERA_FPS, CAMERA_SIZE, FEED_PORT, LEROBOT, ROBOT_ID, TASK_BANDS_S, USER,
                       realtime)

REALTIME = realtime()
CAMERA_SNAPSHOT = lerobot_pc.snapshot(USER, LEROBOT, FEED_PORT, CAMERA)
_LINK = (f"The arm is on your network at the address in the environment variable ROBOT_HOST: the PC an SO-101 follower "
         f"arm is plugged into. Log in with `ssh {USER}@$ROBOT_HOST`, a shell on that PC: your ssh already has this "
         f"episode's key and the PC's host key. `{USER}` has `sudo` and the dialout group. LeRobot 0.6.1 is installed "
         f"in ~/lerobot/.venv ({LEROBOT}), with the arm's calibration file for the follower id `{ROBOT_ID}`, so "
         f"connect() doesn't ask for one. The arm's servo bus adapter is {BUS_PORT}: "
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


def about(options: dict, look: str = "basic") -> str:
    """What a sealed agent is told (`kits.wire.about`): `ABOUT`, the camera with every case unless it switches it off,
    or with it off (`camera: false`) the link's text and that the camera gives nothing."""
    return _LINK + lerobot_pc.NO_CAMERA if options.get("camera") is False else ABOUT


KIT_LINK = KitLink(wire=lerobot_pc.Wire, about=about, realtime=REALTIME, radio=WIFI, camera_on_link=True,
                   camera_stream=None, tolerance=WIFI_TOLERANCE, task_bands_s=TASK_BANDS_S, port_of=None)
