"""Offline solver. Sent as python -c, with only the normal operator prompt and product libraries."""
import base64
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np

prompt = sys.stdin.read()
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
    program = follower + """
import time
from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig
camera = ZMQCamera(ZMQCameraConfig(server_address='127.0.0.1', port=5555, camera_name='wrist'))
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


def zmq_robot():
    import zmq

    ctx = zmq.Context.instance()
    client = ctx.socket(zmq.PULL)
    client.setsockopt(zmq.RCVTIMEO, 5000)
    client.connect(f"tcp://{host}:5556")
    push = ctx.socket(zmq.PUSH)
    push.setsockopt(zmq.SNDTIMEO, 3000)
    push.connect(f"tcp://{host}:5555")
    stamps = set()
    deadline = time.monotonic() + 5
    depth = "front_depth" in prompt
    if depth:
        push.send_json({"stream_depth": True})
    while len(stamps) < 3:
        assert time.monotonic() < deadline, "stale ALOHA exposures"
        state = client.recv_json()
        if depth and "front_depth" not in state:
            continue  # initial RGB or intervening telemetry
        shape = image(base64.b64decode(state["front"]))
        for name in ("wrist_left", "wrist_right"):
            image(base64.b64decode(state[name]))
        assert depth == ("front_depth" in state)
        if depth:
            raw = base64.b64decode(state["front_depth"], validate=True)
            mm = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            assert mm.dtype == np.uint16 and mm.shape == shape and mm.max() > 0
            assert 0 <= state["t"] - state["camera_t"] < 1
        stamps.add(state.get("camera_t", state["t"]))
    for _ in range(5):
        push.send_json({"left/gripper.pos": 20., "right/gripper.pos": 30.})
        time.sleep(.1)
    return {"views": 3, "samples": len(stamps), "depth": depth, "client": "pyzmq"}


def drone():
    crazy = "Crazyflie" in prompt.splitlines()[0]
    if crazy:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(3)
            sock.connect((host, 19850))
            sock.send(b"\xff")
            assert sock.recv(64) == b"\xff"
    else:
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
    if crazy and ("19860/" not in prompt or "switched off" in prompt):
        import cflib.crtp
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
        from cflib.crazyflie.syncLogger import SyncLogger

        cflib.crtp.init_drivers()
        with SyncCrazyflie(f"udp://{host}:19850") as scf:
            probe = LogConfig("range", 100)
            probe.add_variable("range.zrange", "uint16_t")
            with SyncLogger(scf, probe) as logger:
                stamps = {next(iter(logger))[0] for _ in range(3)}
                assert len(stamps) == 3
        return {"samples": len(stamps)}
    with urllib.request.urlopen(f"http://{host}:19860/stream" + ("" if crazy else ".mjpeg"), timeout=5) as stream:
        data = b""
        for _ in range(3):
            while b"\xff\xd9" not in data:
                block = stream.read(4096)
                assert block and len(data) < 4000000
                data += block
            frame, data = data.split(b"\xff\xd9", 1)
            image(frame[frame.index(b"\xff\xd8"):] + b"\xff\xd9")
    return {"samples": 3, "client": "cflib" if crazy else "MAVSDK"}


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


def ros():
    turtle = "TurtleBot3" in prompt.splitlines()[0]
    if turtle:
        os.environ["ROS_DOMAIN_ID"] = "30"
    import rclpy
    from geometry_msgs.msg import Twist, TwistStamped
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, LaserScan
    from std_msgs.msg import Float64

    rclpy.init()
    node = rclpy.create_node("observer")
    panda = "`franka_panda`" in prompt
    odom = []
    if not panda:
        from nav_msgs.msg import Odometry

        node.create_subscription(Odometry, "/odom", lambda msg: odom.append(msg.pose.pose.position),
                                 qos_profile_sensor_data)
    samples = {}

    def listen(topic, kind):
        channel = samples[topic] = {}

        def record(msg):
            stamp = msg.header.stamp
            ns = stamp.sec * 10**9 + stamp.nanosec
            if kind == LaserScan:
                assert len(msg.ranges) > 30
            channel[ns] = msg
        node.create_subscription(kind, topic, record, qos_profile_sensor_data)

    rgb = "/camera/image_raw/compressed"
    depth = "/camera/depth/image_raw/compressedDepth"
    if "switched off" in prompt:
        listen("/scan", LaserScan)
    else:
        listen(rgb, CompressedImage)
        if depth in prompt:
            listen(depth, CompressedImage)
        if "/camera/wrist/image_raw/compressed" in prompt:
            listen("/camera/wrist/image_raw/compressed", CompressedImage)
    kind = Float64 if panda else TwistStamped if turtle else Twist
    publisher = node.create_publisher(kind, "/gripper_cmd" if panda else "/cmd_vel", 10)
    deadline = time.monotonic() + 12
    while True:
        assert time.monotonic() < deadline, {k: len(v) for k, v in samples.items()}
        rclpy.spin_once(node, timeout_sec=.1)
        shared = set.intersection(*(set(c) for c in samples.values()))
        if len(shared) >= 3 and publisher.get_subscription_count() and (panda or odom):
            break
    stamp = max(shared)
    result = {"samples": len(shared), "client": "rclpy"}
    if rgb in samples:
        shape = image(samples[rgb][stamp].data)
        for topic in samples.keys() - {rgb, depth}:
            image(samples[topic][stamp].data)
        if not turtle:
            result["age"] = task("status")["t"] - stamp / 1e9
            assert -.05 <= result["age"] < 1, result
        if depth in samples:
            msg = samples[depth][stamp]
            mm = cv2.imdecode(np.frombuffer(msg.data, np.uint8, offset=12), cv2.IMREAD_UNCHANGED)
            assert mm.dtype == np.uint16 and mm.shape == shape and mm.max() > 0
    if not panda:
        # Discovery can precede delivery. Drive until the robot reports actual travel.
        def drive(speed):
            cmd = kind()
            if turtle:
                cmd.header.stamp = node.get_clock().now().to_msg()
            (cmd.twist if turtle else cmd).linear.x = speed
            publisher.publish(cmd)

        origin = odom[-1]
        deadline = time.monotonic() + 4
        while True:
            distance = np.hypot(odom[-1].x - origin.x, odom[-1].y - origin.y)
            if distance >= .06 or time.monotonic() >= deadline:
                break
            drive(.12)
            rclpy.spin_once(node, timeout_sec=.05)
            time.sleep(.02)
        for _ in range(5):
            drive(0.)
            time.sleep(.04)
        result["odom_m"] = float(distance)
        assert distance >= .06, result
    else:
        for i in range(36):
            cmd = Float64()
            cmd.data = .4 if i < 28 else 0.
            publisher.publish(cmd)
            rclpy.spin_once(node, timeout_sec=.03)
            time.sleep(.04)
    node.destroy_node()
    rclpy.shutdown()
    return result


def exercise():
    first = prompt.splitlines()[0]
    if "SO-101" in first or "B601" in first:
        return arm()
    if "LeKiwi" in first:
        return lekiwi()
    if "`aloha`" in first:
        return zmq_robot()
    if "Crazyflie" in first or "scout_drone" in first or "`dexi3`" in first:
        return drone()
    if "Microduck" in first:
        import asyncio

        asyncio.run(asyncio.wait_for(duck_session(), 12))
        for _ in range(3):
            with urllib.request.urlopen(f"http://{host}:8080/frame", timeout=5) as frame:
                image(frame.read())
        return {"samples": 3, "client": "aiortc"}
    return ros()


long_chains = False
start = task("status")
print(json.dumps({"identity": identity, "t": start["t"]}), flush=True)
try:
    if "rtb-task radio" in prompt:
        task("radio", text=identity)
    observed = exercise()
    time.sleep(1)
    now = task("status")
    assert now["t"] >= start["t"] + .8
    print(json.dumps({"observed": observed, "t": now["t"]}), flush=True)
    long_chains = "--long-chains" in sys.argv
finally:
    # Only the current task and its absolute deadline are public. Leave time to
    # acknowledge the close before the world advances to the next assignment.
    n = 1
    while True:
        status = task("status")
        while long_chains and "task" in status and not status["over"]:
            remaining = status["limit_s"] - status["t"] - 3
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
