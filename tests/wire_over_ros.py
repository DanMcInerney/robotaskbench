"""Run in the world's image (test_imported_wire_startup.py): each topic of a robot with every sensor, over ROS 2 itself.
Prints, as JSON, the topics whose messages arrived and the commands the robot heard."""

import base64
import json
import sys
import time
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).parent.parent))

from rtb.bridges import imported_ros2_wire as wires  # noqa: E402
from rtb.core.case import load_case  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402
from rtb.render.optics import png_mm  # noqa: E402
from tests.ros_node import episode  # noqa: E402

import numpy as np  # noqa: E402

case = load_case("tests/fixtures/robots/custom_rover/parking.yaml")
case.robot.options = {"camera": {"depth": True, "width": 8, "height": 6},
                      "sensors": {"gps": True, "rangefinder": True, "force_torque": True}}
plant = MujocoPlant(render=False)
plant.reset(case, 0)
wire = wires.ImportedRos2Wire("localhost")
wire.attach(plant)

import rclpy  # noqa: E402
from PIL import Image  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
import io  # noqa: E402

context, arrived = Context(), {}
rclpy.init(args=[], context=context)
client, executor = rclpy.create_node("client", context=context), SingleThreadedExecutor(context=context)
executor.add_node(client)
for topic in wires.published(plant.body().traits, case.robot.options):
    client.create_subscription(wires.message(topic.kind), topic.path,
                               lambda msg, path=topic.path: arrived.setdefault(path, msg), wires._qos(topic.qos))
speakers = [client.create_publisher(wires.message(topic.kind), topic.path, 10) for topic in wires.heard(plant.body().traits)]

jpeg = io.BytesIO()
Image.new("RGB", (8, 6)).save(jpeg, "JPEG")
mm = np.full((6, 8), 1000, "<u2")
depth = {"width": 8, "height": 6, "mm": mm.tobytes(), "data": base64.b64encode(png_mm(mm)).decode()}
picture = {"width": 8, "height": 6, "data": base64.b64encode(jpeg.getvalue()).decode(), "depth": depth,
           "mounts": {"camera_link": ([0.1, 0.0, 0.2], [1.0, 0.0, 0.0, 0.0])}}
plant.eyes = {"robot": Mock(camera=Mock(first=Mock(lens=None)))}  # the pictures are the ones above
heard, until = [], time.monotonic() + 20
while time.monotonic() < until and (len(arrived) < len(wire.node.senders) or len(heard) < len(speakers)):
    plant.step(0.05)
    obs = {**{k: v for k, v in plant.body().observe().items()}, "t": plant.data.time, "camera": {**picture, "t": plant.data.time}}
    wire.send(episode(obs), plant)
    if len(arrived) == len(wire.node.senders) and not heard:
        for speaker in speakers:
            speaker.publish(speaker.msg_type())
    executor.spin_once(timeout_sec=0.05)
    while wire.waiting():
        heard.append(wire.node.commands.get())
wire.cut()
print(json.dumps({"published": sorted(arrived), "commands": [c["verb"] for c in heard],
                  "wheel": arrived["/odom"].header.frame_id, "info": list(arrived["/camera/camera_info"].k)}))
