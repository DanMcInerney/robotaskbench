"""The reBot B601-DM's own link: a login as `rebot` to the PC the arm is plugged into, at the address in `ROBOT_HOST`,
where LeRobot 0.7.0 drives the arm as an owner sitting at that PC does (rtb/robots/b601/realtime.py's text). The login
carries the camera: LeRobot's zmq camera on the PC's loopback. The wire, and what a solver is told of the camera, are an
arm's PC's (rtb/kits/lerobot_pc.py), as the SO-101's are; the kit declares the PC, `REALTIME`.
"""

from __future__ import annotations

from rtb.kits import damiao, lerobot_pc
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink

from .realtime import BUS_PORT, CAMERA, CAMERA_FPS, CAMERA_SIZE, FEED_PORT, LEROBOT, ROBOT_ID, USER, realtime

REALTIME = realtime()
CAMERA_SNAPSHOT = lerobot_pc.snapshot(USER, LEROBOT, FEED_PORT, CAMERA)
_LINK = (f"The arm is on your network at the address in the environment variable ROBOT_HOST: the PC a reBot Arm B601-DM is "
         f"plugged into. Log in with `ssh {USER}@$ROBOT_HOST`, a shell on that PC: your ssh already has this episode's key "
         f"and the PC's host key. `{USER}` has `sudo` and the dialout group. LeRobot 0.7.0 is installed with its `rebot` "
         f"extra in ~/lerobot/.venv ({LEROBOT}), with the arm's calibration file for the follower id `{ROBOT_ID}`, so "
         f"connect() doesn't ask for one. The arm's USB-CAN bridge is {BUS_PORT}, the follower's default port: "
         "`from lerobot.robots.rebot_b601_follower import RebotB601Follower, RebotB601FollowerRobotConfig`; "
         f"`robot = RebotB601Follower(RebotB601FollowerRobotConfig(port='{BUS_PORT}', id='{ROBOT_ID}'))`; "
         "`robot.connect()`, then `robot.get_observation()` (each motor's `<name>.pos` in degrees) and "
         "`robot.send_action({'shoulder_pan.pos': 10.0, ...})`. The motors are off at power-on, so the arm lies limp, "
         "its wrist fallen onto the forearm, until a program connects the follower and sends it an action; disconnect() "
         "turns them off again, and the arm falls. A program that ends without it leaves the motors holding its last "
         "action. Connecting takes a few seconds, most of it LeRobot's import of PyTorch: a program that keeps running "
         f"between your commands holds the arm as you leave it. {damiao.MISSING} ")
ABOUT = _LINK + lerobot_pc.camera_text("a RealSense D405 on the real arm", "the D405's USB device", FEED_PORT, CAMERA,
                                       CAMERA_SIZE, CAMERA_FPS, CAMERA_SNAPSHOT)


def about(options: dict, look: str = "basic") -> str:
    """What a sealed agent is told (`kits.wire.about`): `ABOUT`, the camera with every case unless it switches it off,
    or with it off (`camera: false`) the link's text and that the camera gives nothing."""
    camera = options.get("camera")
    if isinstance(camera, dict) and camera.get("depth"):
        return ABOUT + (" The same ZMQ message carries depth.wrist, a base64 16-bit PNG in millimetres "
                        "(zero invalid), aligned to images.wrist at timestamps.wrist. Use camera_info.wrist.k "
                        "for the shared row-major 3 by 3 intrinsic matrix.")
    return _LINK + lerobot_pc.NO_CAMERA if camera is False else ABOUT


KIT_LINK = KitLink(wire=lerobot_pc.Wire, about=about, realtime=REALTIME, radio=WIFI, camera_on_link=True,
                   camera_stream=None, tolerance=WIFI_TOLERANCE, task_bands_s={}, port_of=None)
