"""LeKiwi's own link: LeRobot's own `lekiwi_host`, at the address in `ROBOT_HOST`, so LeRobot's own `LeKiwiClient` drives the
robot as an owner's laptop on the same Wi-Fi does.

The robot's container joins the episode's network with its own address, and the radio's delay is on that network: the wire is
only the address. What answers is LeRobot's host on the real clock (rtb/hosts/realtime/), as the kit declares it, `REALTIME`
(rtb/robots/lekiwi/realtime.py). At the episode's end the host's cutter takes the agent's container off the robot's
network (`RealtimeWire.cut`): the host's loop runs on, finds no action, and its own watchdog stops the base 500 ms on,
as on a robot whose operator's laptop has left its network. This module imports nothing of LeRobot or Linux, so
`has_wire` and `about` work on any host.

The protocol, read from LeRobot's `src/lerobot/robots/lekiwi/` (`lekiwi_host.py`, `lekiwi_client.py`, `config_lekiwi.py` and
`rtb/robots/lekiwi/kit.py`) at v0.6.1 and main (commit d3793b7 of 2026-10-23), is the host's own. It binds two ZeroMQ
sockets on all its interfaces:
- **Actions:** a PULL on 5555 with CONFLATE, so only the newest message waits. The client's PUSH (CONFLATE too) sends one JSON
  object per `send_action`: `x.vel` and `y.vel` (m/s), `theta.vel` (degrees/s) and any of the arm's `arm_<joint>.pos`
  (degrees; the gripper 0-100), every value a float. The host takes one message per loop and gives it to
  `LeKiwi.send_action`, which reads the keys ending `.pos` as arm goals and the base's three `.vel` keys (a missing one
  raises), and writes the arm's goals in one sync write, which raises when there are none; an action that raises is logged
  ("Message fetching failed") and dropped, and does not feed the watchdog. It stops the base once 500 ms pass without an
  action.
- **Observations:** a PUSH on 5556 with a send high-water mark of 2. Each loop the host sends one multipart message without
  blocking, and drops it when those two are queued. Frame 1 is a JSON header, `{"_cams": [camera names], <state>}`, the
  state being `arm_<joint>.pos` (six, degrees, the gripper 0-100) and `x.vel`, `y.vel`, `theta.vel`; then one raw JPEG frame
  for each camera, in the order of `_cams`. The client's PULL (receive high-water mark 2) polls 15 ms, keeps the newest
  message, and decodes the frames of the cameras it is configured with (OpenCV); with nothing new it returns what it last
  had. `connect` blocks up to 5 s for the first observation, before any action is sent.
- **A client that reads less often than the host sends gets old observations, state and pictures alike.** The host's PUSH
  drops a message only when its own two are queued and the TCP send buffer is full, and the client's PULL takes more from the
  link only as a read empties its two. So once a slow client has filled the link, messages enter it at the rate the client
  drains it, about two a read, and the backlog held in both machines' TCP buffers is as old as its length over that rate:
  longer the slower the client reads. Measured on 4 November under the old simulated clock (LeRobot's own `LeKiwiClient`
  reading 5 times a second got observations 0.95 s old, median); the host is LeRobot's own, unmodified, so this is the
  product's link, not RTB's.
- **The JPEGs have red and blue swapped.** OpenCVCamera's default `color_mode` is RGB (`camera_opencv.py`'s
  `_postprocess_image` turns OpenCV's BGR frame with `COLOR_BGR2RGB`; LeKiwi's config sets no other), and the host encodes
  that frame with `cv2.imencode(".jpg", frame, [IMWRITE_JPEG_QUALITY, 90])`, which takes it as BGR. LeRobot's client decodes
  with `cv2.imdecode` and so gets RGB back; any other decoder (Pillow, a browser, an image viewer) sees red as blue. So at
  v0.6.1 and on main at 9f45b7b (2026-10-27). Here the host's camera is LeRobot's zmq camera, fed so that its frame is
  OpenCVCamera's (rtb/robots/lekiwi/realtime.py), and the host encodes it itself.
- **Rate:** the host loops at most `max_loop_freq_hz` = 30 times a second, less when its loop takes longer.

Releases before v0.6.1 (v0.6.0 and earlier) send each observation as one JSON string with the frames as base64 text; their
client cannot read what this host sends.
"""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink

from .realtime import TASK_BANDS_S, realtime

CMD_PORT, OBS_PORT = 5555, 5556
REALTIME = realtime()
ABOUT = ("The robot is on your network at the address in the environment variable ROBOT_HOST, running LeRobot's "
         "LeKiwi host: it takes actions as JSON strings on a ZeroMQ PULL socket at port 5555 and sends observations, "
         "a JSON header with the camera names then one JPEG per camera, from a PUSH socket at port 5556. LeRobot 0.6.1 "
         "is installed, with its own client (`from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig`; "
         "`robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ['ROBOT_HOST']))`; `robot.connect()`, then "
         "`robot.get_observation()` and `robot.send_action(action)`), or use pyzmq on the sockets.")


class Wire(RealtimeWire):
    """The robot's address (the module's text)."""

    def address(self) -> dict:
        return {"actions": f"{self.host}:{CMD_PORT}", "observations": f"{self.host}:{OBS_PORT}"}


KIT_LINK = KitLink(wire=Wire, about=lambda options, look: ABOUT, realtime=REALTIME, radio=WIFI, camera_on_link=True,
                   camera_stream=None, tolerance=WIFI_TOLERANCE, task_bands_s=TASK_BANDS_S, port_of=None)
