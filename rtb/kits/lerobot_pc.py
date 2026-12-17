"""An arm's PC that a sealed solver logs in to, where LeRobot drives the arm and LeRobot's zmq camera reads the wrist
camera RTB feeds (rtb/kits/zmq_feed.py): the reBot B601-DM's wire and the SO-101's (rtb/robots/b601/wire.py,
rtb/robots/so101/wire.py). The robot's container joins the episode's network with its own address, and the wire is only
the address (`Wire`): what answers is the PC's sshd, and behind it LeRobot's follower over the emulated bus, on the real
clock (rtb/hosts/realtime/). At the episode's end the host's cutter takes the agent's container off the robot's network
(`RealtimeWire.cut`): a program the solver started on the PC runs on, as on a PC whose owner has walked away from it.

What a solver is told of the camera (`camera_text`) and how it takes one picture from its own computer (`snapshot`) are
here too, said once for both. Nothing here imports LeRobot or Linux, so `has_wire` and `about` work on any host.
"""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire

SSH_PORT = 22
NO_CAMERA = ("The wrist camera is switched off in this run: its server on the PC sends a still grey picture, and "
             "nothing else.")


def snapshot(user: str, lerobot: str, port: int, camera: str) -> str:
    """One picture, from the solver's own computer: the next the wrist camera sends, as a JPEG, on its standard output.
    Each arm's stack test runs it as told (tests/test_b601_stack.py, tests/test_so101_stack.py)."""
    return f"""ssh {user}@$ROBOT_HOST '{lerobot} -c "
import sys, cv2
from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
camera = ZMQCamera(ZMQCameraConfig(server_address=\\"127.0.0.1\\", port={port}, camera_name=\\"{camera}\\"))
camera.connect()
sys.stdout.buffer.write(cv2.imencode(\\".jpg\\", camera.read()[..., ::-1])[1].tobytes())"' > frame.jpg"""


def camera_text(real: str, device: str, port: int, camera: str, size: tuple[int, int], fps: int, shot: str) -> str:
    """What a solver is told of the wrist camera: `real`, what it is on the real arm, and `device`, the USB device its
    server stands in for; LeRobot's zmq camera at the PC's `port` as `camera`, `size` (width, height) at `fps`; and
    `shot`, its `snapshot`."""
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
    """The PC's address (the module's text)."""

    def address(self) -> dict:
        return {"ssh": f"{self.host}:{SSH_PORT}"}
