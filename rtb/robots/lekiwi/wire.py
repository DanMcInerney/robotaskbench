"""LeKiwi's link: LeRobot's own `lekiwi_host`, at the address in `ROBOT_HOST`, for LeRobot's `LeKiwiClient`.

The protocol is LeRobot 0.6.1's (src/lerobot/robots/lekiwi/), over two ZeroMQ sockets:
- 5555, a PULL with CONFLATE, takes a JSON object: `x.vel`, `y.vel` (m/s), `theta.vel` (degrees/s) and `arm_<joint>.pos`
  (degrees, the gripper 0-100). One with no `.vel` or no arm goal is dropped and does not feed the watchdog.
- 5556, a PUSH with a high-water mark of 2, sends a JSON header, `{"_cams": [names], <state>}`, then a JPEG for each
  camera, red and blue swapped. A client that reads less often than the host sends gets old observations: they queue.
"""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, KitLink

from .realtime import TASK_BANDS_S, realtime

CMD_PORT, OBS_PORT = 5555, 5556
REALTIME = realtime()
ABOUT = ("The robot is on your network at the address in the environment variable ROBOT_HOST, running LeRobot's "
         "LeKiwi host: it takes actions as JSON strings on a ZeroMQ PULL socket at port 5555 and sends observations, "
         "a JSON header with the camera names then one JPEG per camera, from a PUSH socket at port 5556. LeRobot 0.6.1 "
         "is installed, with its own client (`from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig`; "
         "`robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ['ROBOT_HOST']))`; `robot.connect()`, then "
         "`robot.get_observation()` and `robot.send_action(action)`), or use pyzmq on the sockets. The host's JPEGs have red and "
         "blue swapped: LeRobot's client undoes it, and any other program has to.")


class Wire(RealtimeWire):

    def address(self) -> dict:
        return {"actions": f"{self.host}:{CMD_PORT}", "observations": f"{self.host}:{OBS_PORT}"}


KIT_LINK = KitLink(wire=Wire, about=lambda options: ABOUT, realtime=REALTIME, radio=WIFI, task_bands_s=TASK_BANDS_S)
