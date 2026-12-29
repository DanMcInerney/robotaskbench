"""An arm's PC that a sealed solver logs in to: the wire of the reBot B601-DM and of the SO-101. The robot's container
is on the episode's network, so the wire is only its address: the PC's sshd answers, and LeRobot's follower behind it.
After the episode a program the solver started there runs on, as on a PC whose owner has walked away.

Nothing here imports LeRobot or Linux, so `has_wire` and `about` work on any host.
"""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire

SSH_PORT = 22
NO_CAMERA = ("The wrist camera is switched off in this run: its server on the PC sends a still grey picture, and "
             "nothing else.")


def snapshot(user: str, lerobot: str, opened: str) -> str:
    """How a solver takes one picture from its own computer. `opened` is the Python that makes LeRobot's `camera`."""
    return f"""ssh {user}@$ROBOT_HOST '{lerobot} -c "
import sys, cv2
{opened}
camera.connect()
sys.stdout.buffer.write(cv2.imencode(\\".jpg\\", camera.read()[..., ::-1])[1].tobytes())"' > frame.jpg"""


def zmq_camera(port: int, camera: str) -> str:
    """LeRobot's zmq camera on RTB's feed (rtb/kits/zmq_feed.py), for `snapshot`."""
    return f"""from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
camera = ZMQCamera(ZMQCameraConfig(server_address=\\"127.0.0.1\\", port={port}, camera_name=\\"{camera}\\"))"""


def camera_text(real: str, device: str, port: int, camera: str, size: tuple[int, int], fps: int, shot: str) -> str:
    """What a solver is told of a wrist camera on RTB's feed. `real` is what it is on the real arm, `device` the USB
    device its server stands in for, `shot` its `snapshot`."""
    w, h = size
    return (f"The wrist camera, {real}, is LeRobot's zmq camera here: in the follower's config, "
            f"`cameras={{'{camera}': ZMQCameraConfig(server_address='127.0.0.1', port={port}, camera_name='{camera}', "
            f"width={w}, height={h}, fps={fps})}}` (`from lerobot.cameras.zmq import ZMQCameraConfig`), and "
            f"get_observation() has its RGB picture under `{camera}`. Its server on the PC sends {fps} frames a second "
            f"at 127.0.0.1:{port}, each a JSON message with the picture as a base64 JPEG, encoded as LeRobot's image "
            "server encodes it, with red and blue swapped: LeRobot's zmq camera decodes it with OpenCV, which swaps "
            "them back, and any other decoder sees red as blue. That server is a system service of the PC's (root's, "
            f"as sshd is), standing in for {device}: stopping your own programs leaves it running, and nothing starts "
            f"it again once it is stopped. One picture, from your own computer:\n{shot}\n")


class Wire(RealtimeWire):
    def address(self) -> dict:
        return {"ssh": f"{self.host}:{SSH_PORT}"}
