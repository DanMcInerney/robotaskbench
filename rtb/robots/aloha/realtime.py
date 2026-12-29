"""ALOHA on the real-time host: the PC its arms and cameras are plugged into (docker/aloha.Dockerfile,
rtb/kits/arm_pc.py).

It runs `aloha_bringup.launch.py`, unmodified: a driver (`xs_sdk`) for each of the four arms, gravity compensation for
the leaders, and the cameras' nodes, which are RTB's. It uses 0.3 of a CPU with nobody logged in, and 4.6 for a second
as it starts (measured).
"""

from __future__ import annotations

from rtb.hosts.realtime import RELAY_SOCKET, Unit
from rtb.kits.arm_pc import arm_pc

USER = "aloha"
HOME = f"/home/{USER}"
BUSES = {arm: f"/dev/ttyDXL_{arm}" for arm in ("leader_left", "leader_right", "follower_left", "follower_right")}
IN_ROS = ". /etc/rtb/aloha/env.sh && exec "
REALTIME = arm_pc(
    "aloha", USER, "aloha-pc", BUSES.values(),
    (Unit("bringup", ("sh", "-c", f"{IN_ROS}ros2 launch aloha aloha_bringup.launch.py"), USER, cwd=HOME),),
    Unit("relay", ("sh", "-c", f"{IN_ROS}python3 /opt/rtb/aloha/relay.py {RELAY_SOCKET}"), USER, cwd=HOME, ends=True),
    wait_ms=32.0)  # the DYNAMIXEL SDK waits about 34 ms: twice its 16 ms latency timer, and 2 ms
