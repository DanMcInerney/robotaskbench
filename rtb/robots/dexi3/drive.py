"""RTB's own flying of the DEXI 3, on a run with no solver in it: each line of a socket is one command for DroneBlocks'
offboard manager, on `/dexi/flight/command`.

    python3 drive.py SOCKET
"""

import json
import socket
import sys

import rclpy
from dexi_interfaces.srv import FlightCommand

listener = socket.socket(socket.AF_UNIX)
listener.bind(sys.argv[1])
listener.listen(1)
rclpy.init()
node = rclpy.create_node("rtb_drive")
client = node.create_client(FlightCommand, "/dexi/flight/command")
for line in listener.accept()[0].makefile():
    if not client.wait_for_service(timeout_sec=30):
        sys.exit("no /dexi/flight/command in 30 s")
    client.call_async(FlightCommand.Request(**json.loads(line)))
