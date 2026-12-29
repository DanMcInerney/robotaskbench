"""The offline solver, sent as `python -c`: it has only the normal prompt and the product's libraries."""
import contextlib
import json
import os
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

prompt = sys.stdin.read()
first = prompt.splitlines()[0]
robot = next(kit for product, kit in json.loads(sys.argv[1]).items() if product in first)
host = os.environ["ROBOT_HOST"]
side = re.search(r"only the robot named (\w+)", prompt)
identity = side[1] if side else socket.gethostname()


def task(op, **fields):
    with socket.socket(socket.AF_UNIX) as link:
        link.settimeout(5)
        link.connect(os.environ["RTB_TASKS"])
        link.sendall(json.dumps(dict(op=op, **fields)).encode() + b"\n")
        reply = json.loads(link.makefile().readline())
    if reply.get("ok") is False:
        raise RuntimeError(reply)
    return reply


def image(data):
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert frame is not None and frame.std() > 1
    return frame.shape[:2]


def arm():
    user = "rebot" if "rebot@" in prompt else "lerobot"
    follower = """
from lerobot.robots.rebot_b601_follower import RebotB601Follower, RebotB601FollowerRobotConfig
robot = RebotB601Follower(RebotB601FollowerRobotConfig(port="/dev/ttyACM0", id="rebot_b601"))
""" if user == "rebot" else """
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
robot = SO101Follower(SO101FollowerConfig(port="/dev/ttyACM0", id="my_awesome_follower_arm"))
"""
    program = follower + ("""
from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
serial, = [found["id"] for found in RealSenseCamera.find_cameras()]
camera = RealSenseCamera(RealSenseCameraConfig(serial_number_or_name=serial, width=640, height=480, fps=30))
""" if user == "rebot" else """
from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
camera = ZMQCamera(ZMQCameraConfig(server_address='127.0.0.1', port=5555, camera_name='wrist'))
""") + """
import time
camera.connect()
for _ in range(3):
    assert camera.read().std() > 1
camera.disconnect()
robot.connect()
first = robot.get_observation()
goal = dict(first)
goal["shoulder_pan.pos"] += 12.
for _ in range(25):
    robot.send_action(goal)
    time.sleep(.04)
assert abs(robot.get_observation()["shoulder_pan.pos"] - first["shoulder_pan.pos"]) > 1
robot.disconnect()
"""
    subprocess.run(["ssh", f"{user}@{host}", "~/lerobot/.venv/bin/python -"], input=program,
                   text=True, timeout=25, check=True)
    return {"samples": 3, "client": "LeRobot follower over SSH"}


def lekiwi():
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=host))
    robot.connect()
    try:
        for _ in range(3):
            obs = robot.get_observation()
            for name in ("front", "wrist"):
                assert obs[name].ndim == 3 and obs[name].std() > 1
            time.sleep(.1)
        still = {k: v for k, v in obs.items() if k.endswith(".pos")}
        assert still
        still.update({"x.vel": 0., "y.vel": 0., "theta.vel": 0.})
        if "Stay parked" not in prompt:
            drive = "Drive to the bakery" in prompt
            for _ in range(100 if drive else 16):
                robot.send_action({**still, "x.vel": .30 if drive else .11})
                time.sleep(.05)
            robot.send_action(still)
    finally:
        robot.disconnect()
    return {"views": 2, "samples": 3, "client": "LeKiwiClient"}


def aloha():
    """ALOHA, from a login on its PC: its cameras' pictures, then the left waist turned with Interbotix's API."""
    program = """
import time
import numpy as np
from aloha.robot_utils import setup_follower_bot
from interbotix_common_modules.common_robot.robot import create_interbotix_global_node, robot_shutdown, robot_startup
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from sensor_msgs.msg import Image
node = create_interbotix_global_node("observer")
bot = InterbotixManipulatorXS(robot_model="vx300s", robot_name="follower_left", node=node, iterative_update_fk=False)
seen = {name: {} for name in ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")}
for name, kept in seen.items():
    node.create_subscription(Image, f"/{name}/camera/color/image_rect_raw", lambda m, kept=kept: kept.setdefault(
        (m.header.stamp.sec, m.header.stamp.nanosec), m), 10)
robot_startup(node)
deadline = time.monotonic() + 15
while min(map(len, seen.values())) < 3:
    assert time.monotonic() < deadline, {name: len(kept) for name, kept in seen.items()}
    time.sleep(.1)
for name, kept in seen.items():
    m = kept[max(kept)]
    assert (m.encoding, m.width, m.height) == ("rgb8", 640, 480), (name, m.encoding, m.width, m.height)
    assert np.frombuffer(m.data, np.uint8).std() > 1, name
setup_follower_bot(bot)
info = bot.arm.group_info  # folded, the shoulder lies a hair past the limits outside which the API refuses a whole pose
first = np.clip(bot.core.joint_states.position[:6], np.add(info.joint_lower_limits, .01), np.subtract(info.joint_upper_limits, .01)).tolist()
for i in range(50):
    assert bot.arm.set_joint_positions([first[0] + .006 * (i + 1), *first[1:]], blocking=False)
    time.sleep(.02)
time.sleep(.5)
assert bot.core.joint_states.position[0] - first[0] > .2, bot.core.joint_states.position
robot_shutdown(node)
"""
    subprocess.run(["ssh", f"aloha@{host}", "python3 -"], input=program, text=True, timeout=40, check=True)
    return {"views": 4, "samples": 3, "client": "Interbotix's API over SSH"}


def drone():
    from mavsdk import Mavsdk, Configuration, ComponentType
    from mavsdk.plugins.telemetry import Telemetry

    sdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
    sdk.add_any_connection(f"udpout://{host}:14550")
    system = sdk.first_autopilot(5)
    assert system is not None and system.is_connected()
    telemetry = Telemetry(system)
    times = set()
    deadline = time.monotonic() + 5
    while len(times) < 3:
        assert time.monotonic() < deadline, "missing fresh MAVSDK attitude"
        attitude = telemetry.attitude_euler()
        if attitude.timestamp_us and np.isfinite([attitude.roll_deg, attitude.pitch_deg, attitude.yaw_deg]).all():
            times.add(attitude.timestamp_us)
        time.sleep(.03)
    if "Camera switched off" in prompt:
        return {"samples": len(times), "client": "MAVSDK"}
    with urllib.request.urlopen(f"http://{host}:19860/stream.mjpeg", timeout=5) as stream:
        data = b""
        for _ in range(3):
            while b"\xff\xd9" not in data:
                block = stream.read(4096)
                assert block and len(data) < 4000000
                data += block
            frame, data = data.split(b"\xff\xd9", 1)
            image(frame[frame.index(b"\xff\xd8"):] + b"\xff\xd9")
    return {"samples": 3, "client": "MAVSDK"}


async def duck_session():
    import asyncio
    import websockets
    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
    from aiortc.sdp import candidate_from_sdp

    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    replies = asyncio.Queue()

    @peer.on("datachannel")
    def opened(channel):
        channel.on("message", lambda data: replies.put_nowait(json.loads(data)))

        def subscribe():
            for i, (name, args) in enumerate([("hello", {"api_version": 47}), ("robot.subscribe", {"hz": 5})], 1):
                channel.send(json.dumps(dict(jsonrpc="2.0", id=i, method=name, params=args)))

        if channel.readyState == "open":
            subscribe()
        else:
            channel.on("open", subscribe)

    async def signal(ws):
        await ws.send(json.dumps({"type": "list"}))
        async for raw in ws:
            msg = json.loads(raw)
            if msg["type"] == "list":
                if not msg["producers"]:
                    await asyncio.sleep(.5)
                    await ws.send(json.dumps({"type": "list"}))
                    continue
                await ws.send(json.dumps({"type": "startSession", "peerId": msg["producers"][0]["id"]}))
            elif msg["type"] == "sessionStarted":
                session = msg["sessionId"]
            elif msg["type"] == "peer" and "sdp" in msg:
                await peer.setRemoteDescription(RTCSessionDescription(**msg["sdp"]))
                await peer.setLocalDescription(await peer.createAnswer())
                await ws.send(json.dumps({"type": "peer", "sessionId": session,
                                          "sdp": {"type": "answer", "sdp": peer.localDescription.sdp}}))
            elif msg["type"] == "peer" and msg.get("ice", {}).get("candidate"):
                ice = msg["ice"]
                candidate = candidate_from_sdp(ice["candidate"].split(":", 1)[1])
                candidate.sdpMLineIndex = ice["sdpMLineIndex"]
                await peer.addIceCandidate(candidate)
        raise ConnectionError("WebRTC signalling closed")

    try:
        async with websockets.connect(f"ws://{host}:8443") as ws, asyncio.TaskGroup() as group:
            signalling = group.create_task(signal(ws))
            responses, stamps = set(), set()
            while responses != {1, 2} or len(stamps) < 3:
                msg = await replies.get()
                if msg.get("id") in (1, 2):
                    assert "result" in msg and "error" not in msg, msg
                    responses.add(msg["id"])
                if msg.get("method") == "robot.state":
                    stamps.add(msg["params"]["t"])
            signalling.cancel()
    finally:
        await peer.close()


@contextlib.contextmanager
def ros_node():
    import rclpy

    rclpy.init()
    node = rclpy.create_node("observer")
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.shutdown()


def moments(node, groups, ready=lambda: True):
    """Waits for three moments at which every topic of a group ({topic: message kind}) has a message of one stamp, and
    until `ready`. Then counts what comes in 3 s, while another program keeps this computer busy as a solver's own does.
    Each topic's message of its group's latest such moment, how many there were, and the slowest topic's messages a
    second. It listens as camera programs do: what is lost isn't sent again."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data

    samples = {topic: {} for group in groups for topic in group}
    for topic, kind in ((topic, kind) for group in groups for topic, kind in group.items()):
        node.create_subscription(kind, topic, lambda msg, seen=samples[topic]: seen.setdefault(
            msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec, msg), qos_profile_sensor_data)
    deadline = time.monotonic() + 15
    while True:
        shared = [set.intersection(*(set(samples[topic]) for topic in group)) for group in groups]
        if min(map(len, shared), default=3) >= 3 and ready():
            break
        assert time.monotonic() < deadline, {topic: len(seen) for topic, seen in samples.items()}
        rclpy.spin_once(node, timeout_sec=.1)
    before, end = {topic: len(seen) for topic, seen in samples.items()}, time.monotonic() + 3 * bool(groups)
    with subprocess.Popen([sys.executable, "-c", "while True: pass"]) as busy:
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
        busy.kill()
    return ({topic: samples[topic][max(stamps)] for group, stamps in zip(groups, shared) for topic in group},
            min(map(len, shared), default=3), min(((len(samples[topic]) - n) / 3 for topic, n in before.items()), default=None))


def travels(node, publisher, odom, speed, least):
    """Drives ahead until the robot's odometry has it `least` metres on, then stops it."""
    import rclpy

    def drive(speed):
        cmd = publisher.msg_type()
        if hasattr(cmd, "header"):  # a TwistStamped
            cmd.header.stamp = node.get_clock().now().to_msg()
            cmd.twist.linear.x = speed
        else:
            cmd.linear.x = speed
        publisher.publish(cmd)

    deadline = time.monotonic() + 8
    while not odom or (went := float(np.hypot(odom[-1].x - odom[0].x, odom[-1].y - odom[0].y))) < least:
        assert time.monotonic() < deadline, odom[-1:]
        drive(speed)  # it may be found before it is heard, so again and again
        rclpy.spin_once(node, timeout_sec=.05)
        time.sleep(.02)
    for _ in range(5):
        drive(0.)
        time.sleep(.05)
    return went


def odometry(node):
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    odom = []
    node.create_subscription(Odometry, "/odom", lambda msg: odom.append(msg.pose.pose.position), qos_profile_sensor_data)
    return odom


def dexi():
    """Its messages are ROS's own."""
    from sensor_msgs.msg import CompressedImage
    from std_msgs.msg import String

    told = []
    with ros_node() as node:
        node.create_subscription(String, "/dexi/telemetry", lambda msg: told.append(json.loads(msg.data)), 10)
        groups = [] if "switched off" in prompt else [{"/cam0/image_raw/compressed": CompressedImage}]
        pictures, _, hz = moments(node, groups, lambda: len(told) >= 3)
    assert np.isfinite([told[-1][k] for k in ("x", "y", "z")]).all()
    for picture in pictures.values():
        image(picture.data)
    return {"samples": len(told), "hz": hz, "client": "rclpy"}


def turtlebot():
    os.environ["ROS_DOMAIN_ID"] = "30"
    from geometry_msgs.msg import TwistStamped
    from sensor_msgs.msg import CompressedImage, LaserScan

    rgb = "/camera/image_raw/compressed"
    wanted = {"/scan": LaserScan} if "switched off" in prompt else {rgb: CompressedImage}
    with ros_node() as node:
        odom, publisher = odometry(node), node.create_publisher(TwistStamped, "/cmd_vel", 10)
        got, samples, hz = moments(node, [wanted], lambda: publisher.get_subscription_count() and odom)
        if rgb in got:
            image(got[rgb].data)
        else:
            assert len(got["/scan"].ranges) > 30
        return {"samples": samples, "hz": hz, "client": "rclpy", "odom_m": travels(node, publisher, odom, .12, .06)}


def realsense(node, publisher=None, cameras=("/camera/camera",), size=(640, 480)):
    """Three moments of every RealSense named, once `publisher` is heard. One camera's colour and depth carry one
    stamp."""
    from sensor_msgs.msg import Image as Picture

    groups = [{f"{camera}/color/image_raw": Picture} for camera in cameras]
    if (depth := f"{cameras[0]}/aligned_depth_to_color/image_raw") in prompt:
        groups[0][depth] = Picture
    got, samples, hz = moments(node, groups, lambda: publisher is None or publisher.get_subscription_count())
    for topic, msg in got.items():
        encoding, kind = ("16UC1", np.uint16) if topic == depth else ("rgb8", np.uint8)
        assert (msg.encoding, msg.width, msg.height) == (encoding, *size), (msg.encoding, msg.width, msg.height)
        pixels = np.frombuffer(msg.data, kind)
        assert pixels.max() > pixels.min(), f"{topic} is blank"
    return {"samples": samples, "hz": hz, "client": "rclpy"}


def stretch():
    """The Stretch 3: its head camera's pictures, then its driver's navigation mode and a Twist until its wheels
    turn."""
    import rclpy
    from geometry_msgs.msg import Twist
    from std_srvs.srv import Trigger

    with ros_node() as node:
        odom, publisher = odometry(node), node.create_publisher(Twist, "/stretch/cmd_vel", 1)
        result = realsense(node, publisher, ("/camera",), (640, 360))
        mode = node.create_client(Trigger, "/switch_to_navigation_mode")
        assert mode.wait_for_service(5)
        answer = mode.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, answer, timeout_sec=5)
        assert answer.result().success, answer.result().message
        travels(node, publisher, odom, .15, .1)
        return result


def hunter():
    from geometry_msgs.msg import Twist

    with ros_node() as node:
        odom, publisher = odometry(node), node.create_publisher(Twist, "/cmd_vel", 1)
        result = realsense(node, publisher)
        travels(node, publisher, odom, .3, .2)
        return result


def humanoid():
    import rclpy
    from std_msgs.msg import String

    arms = [.35, .18, 0, .4, 0, 0, 0, .35, -.18, 0, .4, 0, 0, 0]  # Unitree's standing pose for them
    with ros_node() as node:
        publisher = node.create_publisher(String, "/whole_body_sdk", 1)
        result = realsense(node, publisher)
        for i in range(60):
            speed = .3 if i < 45 else 0.
            publisher.publish(String(data=json.dumps({"base_cmd": [speed, 0, 0, 0, 0, 0, .74], "arm_q": arms})))
            rclpy.spin_once(node, timeout_sec=.02)
            time.sleep(.03)
        return result


def franka():
    """Franka's own messages (libfranka-common, robot version 10 and gripper version 3) move the hand and the first
    joint."""
    with ros_node() as node:
        result = realsense(node, cameras=("/camera/front", "/camera/wrist"), size=(640, 360))

    def connected(port, head, version):
        """The states' socket, `ask` (a command's reply: its status, then what follows it) and `answered` (the next
        reply)."""
        states = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        states.bind(("", 0))
        states.settimeout(3)
        link = socket.create_connection((host, port), timeout=10)
        answers = link.makefile("rb")

        def ask(command, *fields, form=""):
            size = struct.calcsize(head + form)
            link.sendall(struct.pack(head + form, command, command + 1, size, *fields))
            return answered()

        def answered():
            data = answers.read(struct.calcsize(head))
            return answers.read(struct.unpack(head, data)[2] - len(data))

        assert not any(ask(0, version, states.getsockname()[1], form="HH")[:-2]), "Franka's connection was refused"
        states.connect(states.recvfrom(4096)[1])  # commands go where the states come from
        return states, ask, answered

    def newest(states, form):
        """The state that is true now: what the socket holds is older."""
        states.setblocking(False)
        with contextlib.suppress(BlockingIOError):
            while True:
                states.recv(4096)
        states.settimeout(3)
        return struct.unpack_from(form, states.recv(4096))

    states, ask, _ = connected(1338, "<HII", 3)
    width = newest(states, "<Id")[1]
    assert not any(ask(3, .02 if width > .04 else .06, .1, form="dd")), "the hand's move failed"
    moved = abs(newest(states, "<Id")[1] - width)
    assert moved > .01, moved

    # an asynchronous joint position motion: a target now and then, and the robot makes its own way
    states, ask, answered = connected(1337, "<III", 10)
    first = newest(states, "<Q588x7f")
    goal = [first[1] + .1, *first[2:]]
    assert ask(1, 0, 0, *[10.] * 6, True, *[1.] * 7, form="II6d?7d") == b"\x01", "Franka's motion was refused"
    for i in range(41):
        at = newest(states, "<Q588x7f")
        states.send(struct.pack("<Q38d??7d?", at[0], *goal, *[0.] * 31, False, i == 40, *[0.] * 7, False))
        time.sleep(.05)
    assert answered() == b"\0", "Franka's motion didn't finish"
    turned = newest(states, "<Q588x7f")[1] - first[1]
    assert abs(turned - .1) < .01, turned
    return {**result, "views": 2, "depth": "/camera/front/aligned_depth_to_color/image_raw" in prompt, "hand_m": moved, "turned_rad": turned, "client": "Franka's messages"}


def quadruped():
    """The Unitree Go2, by Unitree's own services and topics: a walk, a stop, and a flip that it refuses."""
    # as Unitree's setup.sh has it, before ROS 2 is loaded, which reads them once
    os.environ.update(RMW_IMPLEMENTATION="rmw_cyclonedds_cpp", CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface "
                      f'name="{os.environ["ROBOT_INTERFACE"]}"/></Interfaces></General></Domain></CycloneDDS>')
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    from unitree_api.msg import Request, Response
    from unitree_go.msg import SportModeState

    rclpy.init()
    node = rclpy.create_node("observer")
    answers, clouds, states, ask = {}, set(), [], {}
    for service in ("sport", "videohub"):
        ask[service] = node.create_publisher(Request, f"/api/{service}/request", 10)
        node.create_subscription(Response, f"/api/{service}/response", lambda m: answers.update({m.header.identity.id: m}), 10)
    node.create_subscription(PointCloud2, "/utlidar/cloud", lambda m: clouds.add((m.header.stamp.sec, m.header.stamp.nanosec, m.width)),
                             qos_profile_sensor_data)
    node.create_subscription(SportModeState, "/sportmodestate", lambda m: states.append(m.position), 10)
    deadline = time.monotonic() + 15

    def call(service, api, **fields):
        request = Request(parameter=json.dumps(fields) if fields else "")
        request.header.identity.id, request.header.identity.api_id = time.monotonic_ns(), api
        ask[service].publish(request)
        until = time.monotonic() + 1
        while request.header.identity.id not in answers and time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=.05)
        return answers.get(request.header.identity.id)

    pictures, lidar = set(), "lidar gives nothing" not in prompt
    while len(pictures) < 3 or not states or lidar and len(clouds) < 3:
        assert time.monotonic() < deadline, (len(pictures), len(states), len(clouds))
        said = call("videohub", 1001)
        if said is not None and said.header.status.code == 0:
            frame = cv2.imdecode(np.frombuffer(bytes(said.binary), np.uint8), cv2.IMREAD_COLOR)
            assert frame.shape == (720, 1280, 3) and frame.std() > 1
            pictures.add(hash(bytes(said.binary)))
    assert not lidar or min(n for *_, n in clouds) > 100, clouds
    began, codes = states[-1], []
    for api, fields in [(1008, {"x": .3, "y": 0., "z": 0.})] * 8 + [(1003, {}), (1030, {})]:
        codes.append(call("sport", api, **fields).header.status.code)
        time.sleep(.2)
    assert codes == [0] * 9 + [3203], codes  # walks and stops; a flip isn't here
    while (walked := float(np.hypot(*(states[-1] - began)[:2]))) < .1:
        assert time.monotonic() < deadline, walked
        rclpy.spin_once(node, timeout_sec=.05)
    node.destroy_node()
    rclpy.shutdown()
    return {"samples": len(pictures), "clouds": len(clouds), "walked_m": walked, "client": "rclpy"}


def duck():
    import asyncio

    asyncio.run(asyncio.wait_for(duck_session(), 12))
    for _ in range(3):
        with urllib.request.urlopen(f"http://{host}:8080/frame", timeout=5) as frame:
            image(frame.read())
    return {"samples": 3, "client": "aiortc"}


CLIENTS = {"unitree_g1": humanoid, "stretch3": stretch, "franka_fr3": franka, "hunter_se": hunter,
           "unitree_go2": quadruped, "so101": arm, "b601": arm, "lekiwi": lekiwi, "aloha": aloha, "holybro_x500": drone,
           "dexi3": dexi, "microduck": duck, "turtlebot3": turtlebot}


long_chains = False
hold_s = 0.0
start = task("status")
print(json.dumps({"identity": identity, "t": start["t"]}), flush=True)
try:
    if "rtb-task radio" in prompt:
        task("radio", text=identity)
    observed = CLIENTS[robot]()
    time.sleep(1)
    now = task("status")
    assert now["t"] >= start["t"] + .8
    print(json.dumps({"observed": observed, "t": now["t"]}), flush=True)
    long_chains = "--long-chains" in sys.argv
    hold_s = float(sys.argv[sys.argv.index("--hold") + 1]) if "--hold" in sys.argv else 0.0
finally:
    # Leave time to acknowledge the close before the world goes on to the next task.
    n = 1
    while True:
        status = task("status")
        while (long_chains and "task" in status or status["t"] < hold_s) and not status["over"]:
            remaining = status["limit_s"] - status["t"] - 3
            if not long_chains:
                remaining = min(remaining, hold_s - status["t"])
            if remaining <= 0:
                break
            time.sleep(min(remaining, 10))
            status = task("status")
        if status["over"]:
            break
        close = task("close", task=n)
        print(json.dumps({"close": n, "t": status["t"], **close}), flush=True)
        if not close.get("more"):
            break
        time.sleep(max(0, close["next_t"] - status["t"]) + .5)
        n += 1
        assert task("task")["n"] == n
