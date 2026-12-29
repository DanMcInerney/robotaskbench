"""The ROS 2 interface of an imported robot: the usual topics of its kind, which the world serves over Fast DDS.

`published` and `heard` are the whole interface. The node serves exactly these topics and the solver's brief lists them.
"""

from __future__ import annotations

import base64
import io
import math
import os
import queue
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from importlib import import_module
from typing import NamedTuple

import numpy as np

from ..kits.ros_camera_feed import lens_fields
from ..kits.wire import WIFI, KitLink, Wire, measured
from ..render.optics import imported_views
from ..robots import imported_traits
from ..robots.traits import RobotTraits

# A topic's quality of service: reliability, durability, depth.
STATE, SENSOR = ("RELIABLE", "VOLATILE", 5), ("BEST_EFFORT", "VOLATILE", 5)
PICTURE = ("RELIABLE", "VOLATILE", 1)  # a slow reader gets the newest one
LATCHED = ("RELIABLE", "TRANSIENT_LOCAL", 1)
COMMAND = ("BEST_EFFORT", "VOLATILE", 10)  # hears reliable and best-effort senders alike

SPEED_HOLDS_S = 0.6
ROS_SITES = ("/opt/ros/jazzy/lib/python3.12/site-packages", "/opt/ros/jazzy/local/lib/python3.12/dist-packages")


class Topic(NamedTuple):
    path: str
    kind: str  # its message, `package/Type`
    qos: tuple[str, str, int]
    about: str = ""  # what the brief says of it
    commands: Callable[[object], list[dict]] | None = None  # for one the robot hears: what a message tells it to do


def published(traits: RobotTraits, options: dict) -> list[Topic]:
    """What the robot sends, with the sensors this case leaves it."""
    loco, topics = traits.locomotion.kind, []
    views = imported_views(traits, options)
    if options.get("odom") is not False and loco != "none":
        senses = {"rotor": "cameras, compass and barometer", "vtol": "cameras, compass and barometer",
                  "legged": "legs and IMU"}.get(loco, "wheels and IMU")
        topics.append(Topic("/odom", "nav_msgs/Odometry", STATE,
                            f"~20 Hz, its own estimate of its motion since it started, from its {senses}; it drifts"))
    if topics or views:
        topics += [Topic("/tf", "tf2_msgs/TFMessage", STATE, "`odom` to `base_link`, `base_link` to its cameras"),
                   Topic("/tf_static", "tf2_msgs/TFMessage", LATCHED, "`base_link` to its other sensors")]
    if traits.sensor_cfg("imu", options) is not None:
        topics.append(Topic("/imu", "sensor_msgs/Imu", STATE,
                            "~20 Hz, orientation, gyro and acceleration in its body's frame"))
    if (lidar := traits.sensor_cfg("lidar", options)) is not None:
        topics.append(Topic("/scan", "sensor_msgs/LaserScan", SENSOR,
                            f"~{lidar['hz']:g} Hz, a 360-degree 2D LiDAR of {lidar['num_rays']} rays, "
                            f"{lidar['range_min']:g} to {lidar['range_max']:g} m, 0 deg ahead, counterclockwise"))
    if (gps := traits.sensor_cfg("gps", options)) is not None:
        topics.append(Topic("/gps/fix", "sensor_msgs/NavSatFix", STATE,
                            f"~{gps.get('hz', 5):g} Hz, WGS84; `status.status` is -1 where it has no fix"))
    if (ring := traits.sensor_cfg("rangefinder", options)) is not None:
        from ..mujoco.robots.senses import RING

        about = f"~{ring.get('hz', 15):g} Hz, a short-range ultrasonic sensor"
        topics += [Topic(f"/proximity/{beam.get('name', 'range')}", "sensor_msgs/Range", SENSOR, about)
                   for beam in ring.get("beams") or RING]
    if traits.sensor_cfg("bumper", options) is not None:
        topics.append(Topic("/bumper", "std_msgs/UInt8MultiArray", STATE,
                            "~20 Hz, 1 where it touches: [front_left, front_center, front_right, rear]"))
    if traits.sensor_cfg("force_torque", options) is not None:
        topics.append(Topic("/ft_sensor/wrench", "geometry_msgs/WrenchStamped", STATE,
                            "~20 Hz, contact force (N) and torque (N*m) at the wrist, in the hand's frame"))
    topics.append(Topic("/joint_states", "sensor_msgs/JointState", STATE, "~20 Hz"))
    for view in views:
        at = camera(view, views)
        looks = "".join(f", {what}" for key, what in (("grayscale", "monochrome"), ("lens", "a fisheye lens"),
                                                      ("noise_std", "a noisy sensor")) if view.get(key))
        topics += [Topic(f"{at}/image_raw/compressed", "sensor_msgs/CompressedImage", PICTURE,
                         f"~{view['hz']:g} Hz, JPEG, {view['width']}x{view['height']}, vertical field of view "
                         f"{view['fovy']:g} deg, pitched {view['pitch_deg']:+.1f} deg{looks}; the one for Wi-Fi"),
                   Topic(f"{at}/image_raw", "sensor_msgs/Image", PICTURE, "the same as `bgr8`"),
                   Topic(f"{at}/camera_info", "sensor_msgs/CameraInfo", PICTURE)]
        if view["depth"]:
            topics += [Topic(f"{at}/depth/image_raw", "sensor_msgs/Image", PICTURE,
                             "depth aligned with the picture, `16UC1` in millimetres, 0 where it has none"),
                       Topic(f"{at}/depth/image_raw/compressedDepth", "sensor_msgs/CompressedImage", PICTURE,
                             "the same, for Wi-Fi: a 12-byte header, then a 16-bit PNG"),
                       Topic(f"{at}/depth/camera_info", "sensor_msgs/CameraInfo", PICTURE)]
    return topics


def camera(view: dict, views: list[dict]) -> str:
    """A camera's topics are under this: the first one's under `/camera`, another's under its name too."""
    return "/camera" if view is views[0] else f"/camera/{view['name']}"


def heard(traits: RobotTraits) -> list[Topic]:
    """What the robot listens to, and what each message tells it to do."""
    loco, hands, topics = traits.locomotion.kind, [m.name for m in traits.manipulators], []
    flies = loco in ("rotor", "vtol")

    def speed(twist) -> list[dict]:
        go = {"vx": twist.linear.x, "vy": twist.linear.y, "vz": twist.linear.z, "yaw_rate": twist.angular.z}
        if all(abs(v) < 1e-4 for v in go.values()):
            return [{"verb": "stop"}]
        return [{"verb": "move_by_speed", **go, "ttl_s": SPEED_HOLDS_S}]

    def grip(arms: list[str]) -> Callable:
        return lambda msg: [{"verb": "grip", "arm": arm, "amount": msg.data} for arm in arms]

    if loco != "none":
        also = "`linear.y` left, `linear.z` up, " if flies else ""
        topics += [Topic("/cmd_vel", "geometry_msgs/Twist", COMMAND, f"`linear.x` forward, {also}m/s, `angular.z` "
                         f"counterclockwise, rad/s; it holds for {SPEED_HOLDS_S:g} s, and zeros stop it", speed),
                   Topic("/cmd_vel_stamped", "geometry_msgs/TwistStamped", COMMAND, "the same",
                         lambda msg: speed(msg.twist))]
    if flies:
        topics += [Topic("/takeoff", "std_msgs/Float64", COMMAND, "climb to about this height, m",
                         lambda msg: [{"verb": "move_by_speed", "vx": 0.0, "vy": 0.0, "yaw_rate": 0.0, "ttl_s": 1.5,
                                       "vz": min(1.5, 0.6 * max(0.3, msg.data or 1.5))}]),
                   Topic("/land", "std_msgs/Empty", COMMAND, "come down and stop the rotors",
                         lambda _: [{"verb": "land"}])]
    if hands:
        topics += [Topic("/joint_commands", "sensor_msgs/JointState", COMMAND, "`name` and `position` of joints to move",
                         lambda msg: [{"verb": "set_joints", "joints": dict(zip(msg.name, msg.position))}]),
                   Topic("/gripper_cmd", "std_msgs/Float64", COMMAND,
                         "0 open to 1 closed" + ", every hand" * (len(hands) > 1), grip(hands)),
                   *(Topic(f"/{hand}/gripper_cmd", "std_msgs/Float64", COMMAND, "this hand alone", grip([hand]))
                     for hand in hands if len(hands) > 1)]
    return topics


def imported_about(robot_ref: str, options: dict) -> str:
    """How a solver talks to the robot, for its brief."""
    traits = imported_traits(robot_ref)

    def listed(topics: list[Topic]) -> list[str]:
        return [f"- `{t.path}` (`{t.kind}`)" + (f": {t.about}" if t.about else "") for t in topics]

    commands = listed(heard(traits))
    return "\n".join([
        f"The robot (`{traits.name}`) is on your network at the address in the environment variable ROBOT_HOST, running "
        "a ROS 2 Jazzy (Fast DDS) node on the default domain (`ROS_DOMAIN_ID=0`). Your computer's Fast DDS unicast "
        "profile already points at ROBOT_HOST, and `rclpy` and the `ros2` CLI are installed. Discovery takes 1 to 3 s: "
        "`ros2 topic list --no-daemon --spin-time 5`.",
        *(["Its camera is switched off in this run."] if options.get("camera") is False else []),
        *(["It listens to:", *commands] if commands else []), "It publishes:", *listed(published(traits, options))])


def stamp(t: float) -> dict:
    sec, nanosec = divmod(round(max(0.0, t) * 1e9), 1_000_000_000)
    return {"sec": sec, "nanosec": nanosec}


def header(t: float, frame: str) -> dict:
    return {"stamp": stamp(t), "frame_id": frame}


def xyz(values) -> dict:
    return dict(zip("xyz", values, strict=True))


def turned(yaw: float, imu: dict | None) -> dict:
    """The IMU's tilt with the odometry's heading."""
    x, y, z, w = imu["orientation_xyzw"] if imu else (0.0, 0.0, 0.0, 1.0)
    half = (yaw - math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))) / 2
    c, s = math.cos(half), math.sin(half)
    return {"x": c * x - s * y, "y": c * y + s * x, "z": c * z + s * w, "w": c * w - s * z}


def reading(name: str, value, t: float) -> Iterator[tuple[str, dict]]:
    """One sensor's reading as its message: the topic and the message's fields."""
    if name == "imu":
        yield "/imu", {"header": header(t, "imu_link"), "orientation": dict(zip("xyzw", value["orientation_xyzw"])),
                       "angular_velocity": xyz(value["angular_velocity"]),
                       "linear_acceleration": xyz(value["linear_acceleration"])}
    elif name == "bumper":
        yield "/bumper", {"data": [int(value[side]) for side in ("front_left", "front_center", "front_right", "rear")]}
    elif name == "force_torque":
        yield "/ft_sensor/wrench", {"header": header(t, "ee_link"),
                                    "wrench": {"force": xyz(value["force"]), "torque": xyz(value["torque"])}}
    elif name == "gps":
        var = value["sigma_m"] ** 2
        yield "/gps/fix", {"header": header(t, "gps_link"), "status": {"status": value["status"], "service": 1},
                           "latitude": value["lat"], "longitude": value["lon"], "altitude": value["alt"],
                           "position_covariance": [var, 0.0, 0.0, 0.0, var, 0.0, 0.0, 0.0, 2 * var],
                           "position_covariance_type": 2}  # COVARIANCE_TYPE_DIAGONAL_KNOWN
    elif name == "proximity":
        for beam in value:
            yield f"/proximity/{beam['name']}", {
                "header": header(t, f"proximity_{beam['name']}_link"), "radiation_type": 0,  # ULTRASOUND
                "field_of_view": beam["fov_rad"], "min_range": beam["min_range_m"], "max_range": beam["max_range_m"],
                "range": beam["range_m"]}


class Node:
    """The robot's ROS 2 node, in a context and on a thread of its own. What it hears waits in `commands`."""

    def __init__(self, host: str, name: str, sends: list[Topic], hears: list[Topic]):
        self.closed = False
        sys.path += [site for site in ROS_SITES if os.path.isdir(site) and site not in sys.path]
        self.profile = None
        if host not in ("", "0.0.0.0", "127.0.0.1", "localhost"):  # its one address, before rclpy reads the profile
            file, self.profile = tempfile.mkstemp(prefix="rtb-fastdds-", suffix=".xml")
            with os.fdopen(file, "w", encoding="utf-8") as f:
                f.write(trial_profile(host))
            os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = self.profile
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor

        self.commands: queue.SimpleQueue[dict] = queue.SimpleQueue()
        self.context = Context()
        rclpy.init(args=[], context=self.context, domain_id=0)
        self.node = rclpy.create_node(name, context=self.context)
        self.senders = {t.path: self.node.create_publisher(message(t.kind), t.path, _qos(t.qos)) for t in sends}
        for t in hears:
            def hear(msg, told=t.commands) -> None:
                for command in told(msg):
                    self.commands.put(command)

            self.node.create_subscription(message(t.kind), t.path, hear, _qos(t.qos))
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._listen, name="ros2-wire", daemon=True)
        self.thread.start()

    def _listen(self) -> None:
        while not self.closed:
            try:
                self.executor.spin_once(timeout_sec=0.02)
            except Exception:  # a broken message is its sender's fault: the robot goes on listening
                time.sleep(0.01)

    def listened(self, path: str) -> bool:
        return path in self.senders and self.senders[path].get_subscription_count() > 0

    def publish(self, path: str, fields: dict) -> None:
        """Send one message, if the robot has this topic."""
        if path in self.senders:
            self.senders[path].publish(filled(self.senders[path].msg_type(), fields))

    def close(self) -> None:
        self.closed = True
        self.thread.join(timeout=1.0)
        self.executor.shutdown(timeout_sec=0.5)
        self.node.destroy_node()
        self.context.try_shutdown()
        if self.profile:
            os.unlink(self.profile)


def message(kind: str):
    package, name = kind.split("/")
    return getattr(import_module(f"{package}.msg"), name)


def _qos(kept: tuple[str, str, int]):
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    reliability, durability, depth = kept
    return QoSProfile(reliability=ReliabilityPolicy[reliability], durability=DurabilityPolicy[durability], depth=depth)


def filled(msg, fields: dict):
    """A message with these fields. ROS 2 takes no int for a float."""
    for name, value in fields.items():
        if isinstance(value, dict):
            filled(getattr(msg, name), value)
        elif name == "transforms":
            msg.transforms = [filled(message("geometry_msgs/TransformStamped")(), each) for each in value]
        else:
            setattr(msg, name, float(value) if isinstance(getattr(msg, name), float) else value)
    return msg


def trial_profile(host: str) -> str:
    """Fast DDS on one address only, so that no other trial's network hears it. It takes the place of the image's
    profile (docker/ros2/fastdds-world.xml), whose limit on a message's size keeps its datagrams whole."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors><transport_descriptor>
    <transport_id>trial</transport_id><type>UDPv4</type>
    <interfaceWhiteList><address>{host}</address></interfaceWhiteList>
  </transport_descriptor></transport_descriptors>
  <participant profile_name="trial" is_default_profile="true"><rtps>
    <userTransports><transport_id>trial</transport_id></userTransports>
    <useBuiltinTransports>false</useBuiltinTransports>
    <propertiesPolicy><properties><property>
      <name>fastdds.max_message_size</name><value>1400</value>
    </property></properties></propertiesPolicy>
  </rtps></participant>
</profiles>
"""


class ImportedRos2Wire(Wire):
    logs_commands = True
    world_ros = True
    attach_after_reset = True
    node_of = Node  # a test's stand-in takes its place

    def __init__(self, host: str):
        super().__init__(host)
        self.entity = "robot"
        self.node: Node | None = None
        self.sent: dict[str, float] = {}  # when each reading that was last sent was taken

    def attach(self, plant, robot: str = "robot") -> None:
        body = plant.body(robot)
        self.entity, self.views = robot, imported_views(body.traits, body.options)
        name = "".join(ch if ch.isalnum() else "_" for ch in body.traits.name.lower())[:28]
        self.node = self.node_of(self.host, f"rtb_{name}_{robot}", published(body.traits, body.options), heard(body.traits))
        self._transforms("/tf_static", 0.0, body.sensor_mounts())

    def waiting(self) -> bool:
        return self.node is not None and not self.node.commands.empty()

    def receive(self, ep, plant) -> None:
        while self.waiting():
            ep.sides[self.entity].command(self.node.commands.get())

    def _new(self, name: str, t: float) -> bool:
        new = t > self.sent.get(name, -1.0)
        if new:
            self.sent[name] = t
        return new

    def send(self, ep, plant) -> None:
        if self.node is None:
            return
        obs, body = measured(ep.sides[self.entity].obs), plant.body(self.entity)
        now = float(obs.get("t", ep.t))
        if self._new("state", now):
            self._state(obs, now)
        for name, sample in body.samples.items():
            if name not in ("odometry", "lidar") and sample.t <= now and self._new(name, sample.t):
                for path, fields in reading(name, sample.value, sample.t):
                    self.node.publish(path, fields)
        if (scan := body.samples.get("lidar")) and self._new("lidar", scan.t):
            ranges, near, far = scan.value
            step = math.tau / len(ranges)
            self.node.publish("/scan", {
                "header": header(scan.t, "base_scan"), "angle_min": 0.0, "angle_max": step * (len(ranges) - 1),
                "angle_increment": step, "scan_time": 1 / body.sensors["lidar"][0].hz,
                "range_min": near, "range_max": far, "ranges": ranges})
        if self.views and (frame := obs.get("camera")) and self._new("camera", frame["t"]):
            self._pictures(frame, plant.eyes[self.entity].camera)

    def _state(self, obs: dict, now: float) -> None:
        if "/odom" in self.node.senders:
            here, frames = obs["odometry"], {"header": header(now, "odom"), "child_frame_id": "base_link"}
            place, facing = xyz(here["position"]), turned(here["yaw"], obs.get("imu"))
            speed = {"linear": xyz(here["velocity"]), "angular": {"z": here["yaw_rate"]}}
            self.node.publish("/odom", {**frames, "pose": {"pose": {"position": place, "orientation": facing}},
                                        "twist": {"twist": speed}})
            self.node.publish("/tf", {"transforms": [
                {**frames, "transform": {"translation": place, "rotation": facing}}]})
        if joints := obs.get("joints"):
            names = sorted(joints)
            self.node.publish("/joint_states", {"header": header(now, ""), "name": names,
                                                "position": [joints[n] for n in names],
                                                "velocity": [obs["joint_vel"][n] for n in names]})

    def _transforms(self, path: str, t: float, mounts: dict) -> None:
        self.node.publish(path, {"transforms": [
            {"header": header(t, "base_link"), "child_frame_id": frame,
             "transform": {"translation": xyz(place), "rotation": dict(zip("wxyz", turn))}}
            for frame, (place, turn) in mounts.items()]})

    def _pictures(self, frame: dict, drawn) -> None:
        """One exposure of every camera. A raw picture is made only for a reader."""
        node, t = self.node, frame["t"]
        self._transforms("/tf", t, frame["mounts"])
        for view in self.views:
            first = view is self.views[0]
            shot, at = frame if first else frame["views"][view["name"]], camera(view, self.views)
            head = header(t, "camera_link" if first else f"camera_{view['name']}_link")
            jpeg, w, h = base64.b64decode(shot["data"]), shot["width"], shot["height"]
            lens = drawn.first.lens if first else None
            info = {"header": head, "width": w, "height": h,
                    **lens_fields(lens.camera_info() if lens else None, w, h, view["fovy"])}
            node.publish(f"{at}/image_raw/compressed", {"header": head, "format": "jpeg", "data": jpeg})
            node.publish(f"{at}/camera_info", info)
            if node.listened(f"{at}/image_raw"):
                from PIL import Image

                bgr = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))[:, :, ::-1].tobytes()
                node.publish(f"{at}/image_raw", {"header": head, "width": w, "height": h, "encoding": "bgr8",
                                                 "step": 3 * w, "data": bgr})
            if view["depth"]:
                self._depth(f"{at}/depth", shot["depth"], head, drawn.depth)
                node.publish(f"{at}/depth/camera_info", info)

    def _depth(self, at: str, depth: dict, head: dict, sensor) -> None:
        sensor.png = self.node.listened(f"{at}/image_raw/compressedDepth")  # makes the next exposure's
        if sensor.png and depth["data"]:
            self.node.publish(f"{at}/image_raw/compressedDepth", {
                "header": head, "format": "16UC1; compressedDepth png",
                "data": bytes(12) + base64.b64decode(depth["data"])})
        if self.node.listened(f"{at}/image_raw"):
            self.node.publish(f"{at}/image_raw", {"header": head, "width": depth["width"], "height": depth["height"],
                                                  "encoding": "16UC1", "step": 2 * depth["width"], "data": depth["mm"]})

    def address(self) -> dict:
        return {"ROS 2 (Fast DDS, domain 0)": f"ros2://{self.host}:7400"}

    def cut(self) -> None:
        super().cut()
        self.close()

    def close(self) -> None:
        if self.node is not None:
            self.node.close()
            self.node = None


def kit_link(robot_ref: str) -> KitLink:
    return KitLink(wire=ImportedRos2Wire, about=lambda options: imported_about(robot_ref, options), realtime=None,
                   radio=WIFI)
