"""The B601-DM's link: a login as `rebot` to the PC the arm is plugged into, at the address in `ROBOT_HOST`, where
LeRobot 0.7.0 drives the arm as for an owner sitting there (rtb/kits/lerobot_pc.py)."""

from __future__ import annotations

from rtb.kits import damiao, lerobot_pc
from rtb.kits.wire import WIFI, KitLink

from .realtime import BUS_PORT, CAMERA, CAMERA_FPS, CAMERA_SERIAL, CAMERA_SIZE, LEROBOT, ROBOT_ID, USER, realtime

REALTIME = realtime()
_WIDTH, _HEIGHT = CAMERA_SIZE
CAMERA_SNAPSHOT = lerobot_pc.snapshot(USER, LEROBOT, f"""from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
camera = RealSenseCamera(RealSenseCameraConfig(serial_number_or_name=\\"{CAMERA_SERIAL}\\", width={_WIDTH}, height={_HEIGHT}, fps={CAMERA_FPS}))""")
_LINK = (f"The arm is on your network at the address in the environment variable ROBOT_HOST: the PC a reBot Arm B601-DM is "
         f"plugged into. Log in with `ssh {USER}@$ROBOT_HOST`, a shell on that PC: your ssh already has this episode's key "
         f"and the PC's host key. `{USER}` has `sudo` and the dialout group. LeRobot 0.7.0 is installed with its `rebot` "
         f"extra in ~/lerobot/.venv ({LEROBOT}), with the arm's calibration file for the follower id `{ROBOT_ID}`, so "
         f"connect() doesn't ask for one. That environment has NumPy but no SciPy, and the PC no pip and no unzip. "
         f"Calibrating anew sets the motors' zeros where the arm lies limp, and no one here "
         "can hold it in its zero pose by hand: the wrist then reads 50 degrees off until the run ends. "
         f"The arm's USB-CAN bridge is {BUS_PORT}, the follower's default port: "
         "`from lerobot.robots.rebot_b601_follower import RebotB601Follower, RebotB601FollowerRobotConfig`; "
         f"`robot = RebotB601Follower(RebotB601FollowerRobotConfig(port='{BUS_PORT}', id='{ROBOT_ID}'))`; "
         "`robot.connect()`, then `robot.get_observation()` (each motor's `<name>.pos` in degrees) and "
         "`robot.send_action({'shoulder_pan.pos': 10.0, ...})`. The motors are off at power-on, so the arm lies limp, "
         "its wrist fallen onto the forearm, until a program connects the follower and sends it an action; disconnect() "
         "turns them off again, and the arm falls. A program that ends without it leaves the motors holding its last "
         "action. Connecting takes a few seconds, most of it LeRobot's import of PyTorch: a program that keeps running "
         f"between your commands holds the arm as you leave it. {damiao.MISSING} ")


def _camera(depth: bool) -> str:
    config = (f"RealSenseCameraConfig(serial_number_or_name='{CAMERA_SERIAL}', width={_WIDTH}, height={_HEIGHT}, "
              f"fps={CAMERA_FPS}{', use_depth=True' if depth else ''})")
    return (f"The wrist camera is an Intel RealSense D405 on that PC, serial number {CAMERA_SERIAL}, which LeRobot's RealSense "
            f"camera reads: in the follower's config, `cameras={{'{CAMERA}': {config}}}` "
            "(`from lerobot.cameras.realsense import RealSenseCameraConfig`), and get_observation() has its RGB picture "
            f"under `{CAMERA}`"
            + (f" and its depth under `{CAMERA}_depth`: {_HEIGHT} x {_WIDTH} x 1, uint16, on the picture's own pixels, 0 where "
               "it has none, as nearer than 7 cm or farther than 50 cm. Depth is in the D405's unit, 0.1 mm "
               "(get_depth_scale() is 0.0001 m), not in the millimetres LeRobot's documentation gives. "
               if depth else ". Its depth is off in this run. ")
            + "Its lens sits, by Seeed's drawing, 10.9 cm behind the fingertips along the hand, 10.8 cm above and 0.9 cm to the "
            "left (from `end_link` in Seeed's URDF: x -0.109, y 0.009, z 0.108 m), and looks forward along the hand and 31 "
            f"degrees down, at the fingers. It gives {_WIDTH} x {_HEIGHT} at 30, 15 or 5 frames a second and nothing else, to one program at a time. The lens is "
            f"`camera.rs_profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()` (fx, fy, ppx, ppy, no "
            f"distortion), `camera` being `robot.cameras['{CAMERA}']` once connected and `rs` `pyrealsense2`. That module is "
            "RTB's stand-in for Intel's: it has what LeRobot's camera uses, and raises on the rest. One picture, from your "
            f"own computer:\n{CAMERA_SNAPSHOT}\n")


NO_CAMERA = "The wrist camera is switched off in this run: LeRobot finds no RealSense camera on the PC."


def about(options: dict) -> str:
    camera = options.get("camera")
    return _LINK + (NO_CAMERA if camera is False else _camera(bool(isinstance(camera, dict) and camera.get("depth"))))


KIT_LINK = KitLink(wire=lerobot_pc.Wire, about=about, realtime=REALTIME, radio=WIFI)
