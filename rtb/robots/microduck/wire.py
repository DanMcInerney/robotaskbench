"""The Microduck's own link: the maker's WebRTC
session and HTTP console, which `mediad` serves on the robot's network. A solver reaches the robot as an owner on the
same Wi-Fi does, with a stock WebRTC client in its own computer (aiortc, docker/agent.Dockerfile), and has no shell on
the robot.

What answers is Pollen's code, unmodified, in the robot's own container (rtb/robots/microduck/kit.py): `mediad` binds
0.0.0.0, libnice gathers the container's own interfaces, and the ICE candidates are the robot's real address, so nothing
is rewritten. The world carries nothing (`RealtimeWire`), and the link carries the head camera's video. At the episode's
end the seal cuts the robot's network, and `robotd`, with no more twists, stops the robot itself 500 ms after the last,
as on a robot whose client has gone.
"""

from __future__ import annotations

from rtb.hosts.realtime.kit import RealtimeWire
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink

from .kit import REALTIME

SIGNALLING_PORT, CONSOLE_PORT = 8443, 8080  # mediad's defaults (read)

ABOUT = ("The robot is on your network at the address in the environment variable ROBOT_HOST: a Pollen Robotics "
         "Microduck (beta) running Pollen's own daemons 0.18.3. You have no shell on it. Its API is what its own "
         "console page speaks, over WebRTC: `http://$ROBOT_HOST:8080/` serves that page, which you may read, and "
         "`GET /frame` there is a PNG of the camera's next frame. For Python, `aiortc`, `av` and `websockets` are "
         "installed.\n"
         "Signalling: a WebSocket to `ws://$ROBOT_HOST:8443`, JSON messages in gst-plugins-rs's protocol. The server "
         "says `welcome`; send `{\"type\":\"list\"}`, and its `list` answer's `producers` holds the robot (its `id`), "
         "once its camera has given a frame; send `{\"type\":\"startSession\",\"peerId\":id}`, and `sessionStarted` "
         "gives your `sessionId`. The robot then offers: `{\"type\":\"peer\",\"sessionId\":...,\"sdp\":{...}}`. Answer "
         "the same way, and take its candidates from `peer` messages with `ice` ({candidate, sdpMLineIndex}); the "
         "last has an empty `candidate`, the end of them, which is none to add. In "
         "aiortc: `RTCConfiguration(iceServers=[])`, since there is no internet here; your candidates go in the "
         "answer; "
         "and each of the robot's is `candidate_from_sdp(line.split(\":\", 1)[1])` with its `sdpMid` set from the "
         "offer's `a=mid:` lines. `endSession` ends a session; there is one consumer at a time.\n"
         "The session: one H.264 video track, 1280 x 720 at 30 frames a second, from the head camera, and a data "
         "channel, `control`, which the robot creates, so accept it (aiortc's `datachannel` event, which comes with "
         "the channel open already: its `open` event does not come after it). On it each message is one JSON-RPC 2.0 "
         "object.\n"
         "Methods (params in braces; each answers by its `id` unless it says otherwise): `hello` {api_version: 47}; "
         "`system.info`; `media.video`, the picture's size and geometry; `robot.subscribe` {hz}, then `robot.state` "
         "notifications (joints, imu, odom: its position and yaw from where it was switched on, move, safety, policy); "
         "`robot.health`; `robot.init`, which powers the joints and takes them to the home pose in 2 s, the robot "
         "still lying back on its seat as it was set down, where `robot.state` says fallen; `robot.enable` {on: true}, "
         "which starts the policy, and only then does it stand up (give it about 3 s) and walk; `robot.move` "
         "{vx, vy, vyaw}, in m/s and rad/s, a notification "
         "(no id) to send at 20 to 50 Hz, since the robot stops 500 ms after the last (here the walking policy makes "
         "about 0.1 m/s of a 0.3 m/s command, 0.2 of 0.4, 0.32 of 0.6, 0.41 of 0.8 and 0.49 of 1.0, stands still at "
         "0.2, and turns left about 0.2 rad/s at vyaw 0, so watch where it goes; at 1.0 it has fallen on turns); "
         "`robot.stop`; `robot.head` "
         "{neck_pitch, head_pitch, head_yaw, head_roll}; `robot.look` {x, y, z, neck_pitch}, a point in the trunk's "
         "frame; `robot.skills`, then `robot.do` {skill}; `robot.pose` {z, roll, pitch, active}; `robot.mouth` {open}; "
         "`robot.rest`, which sits it down, and once it has stood that counts as a fall; `tof.stream`, then "
         "`tof.frame` notifications (8 x 8 distances at 15 Hz). The console page "
         "holds the rest. Don't call `head_imu.stream` before `tof.stream`: on a beta it does not reach the head's IMU "
         "over WebRTC, and the second stream gets no answer. `robot.shutdown` and `system.reboot` aren't modelled "
         "here: the robot neither powers off nor reboots.")


class Wire(RealtimeWire):
    """The robot's address (the module's text)."""

    def address(self) -> dict:
        return {"WebRTC signalling (WebSocket)": f"{self.host}:{SIGNALLING_PORT}", "console (HTTP)": f"{self.host}:{CONSOLE_PORT}"}


KIT_LINK = KitLink(wire=Wire, about=lambda options, look: ABOUT, realtime=REALTIME, radio=WIFI, camera_on_link=True,
                   camera_stream=None, tolerance=WIFI_TOLERANCE, task_bands_s={}, port_of=None)
