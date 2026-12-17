"""Universal sealed ROS 2 Jazzy Wire (`ImportedRos2Wire`) for ANY imported L1 robot package (`traits.yaml`).

Runs an in-process `rclpy` ROS 2 Jazzy node inside the world container over Fast DDS UDP unicast
(`FASTRTPS_DEFAULT_PROFILES_FILE=/etc/rtb/ros2/fastdds.xml`) so ANY imported robot package — including
all 5 ROS 2 `standard` suite robots (`delivery_rover`, `franka_panda`, `stretch3`, `unitree_g1`, `unitree_go2`)
and any user-authored custom robot (such as a `microros_esp32_car`) — can be evaluated in sealed Docker
with Codex, Claude Code, or custom ROS 2 solvers with zero per-robot Docker base-image rebuilds.

Standard ROS 2 topics exposed on `ROS_DOMAIN_ID=0` (derived strictly from `traits.yaml`):
- Subscribers (agent -> robot):
  - `/cmd_vel` (`geometry_msgs/Twist`) — planar / aerial velocity command (`linear.{x,y,z}`, `angular.z`)
  - `/cmd_vel_stamped` (`geometry_msgs/TwistStamped`) — stamped velocity command alias
  - `/joint_commands` (`sensor_msgs/JointState`) — target joint positions (for manipulators / articulated limbs)
  - `/gripper_cmd` (`std_msgs/Float64`) — gripper closure amount in `[0.0 (open), 1.0 (closed)]`
- Publishers (robot -> agent, RELIABLE QoS so both reliable and best-effort subscribers connect cleanly):
  - `/odom` (`nav_msgs/Odometry`, 20 Hz)
  - `/imu` (`sensor_msgs/Imu`, 20 Hz, when enabled)
  - `/joint_states` (`sensor_msgs/JointState`, 20 Hz, when joints exist)
  - `/scan` (`sensor_msgs/LaserScan`, 10 Hz, 360° MuJoCo raycast when a `lidar` sensor is declared)
  - `/camera/image_raw/compressed` (`sensor_msgs/CompressedImage`, JPEG), `/camera/camera_info`
    (`sensor_msgs/CameraInfo`), and `/camera/image_raw` (`sensor_msgs/Image`, `bgr8`, only when subscribed)

`rclpy` and ROS 2 message packages are imported lazily inside `attach()` so host machines without ROS 2
can still call `has_wire()`, `about()`, and `imported_datasheet()` cleanly.
"""

from __future__ import annotations

import base64
import enum
import io
import math
import queue
import threading
import time
from typing import Any

import numpy as np

from ..core.rng import rng_stream
from ..kits.ros_camera_feed import lens_fields
from ..kits.wire import WIFI, WIFI_TOLERANCE, KitLink, Wire
from ..moves import no_move
from ..mujoco.camera import imported_views
from ..robots.traits import RobotTraits


class _WirePhase(enum.Enum):
    NEW = "new"
    ATTACHED = "attached"
    CLOSED = "closed"


_WIRE_NEXT: dict[_WirePhase, frozenset[_WirePhase]] = {
    _WirePhase.NEW: frozenset({_WirePhase.ATTACHED, _WirePhase.CLOSED}),
    _WirePhase.ATTACHED: frozenset({_WirePhase.CLOSED}),
    _WirePhase.CLOSED: frozenset(),
}


def _traits_for_ref(robot_ref: str) -> RobotTraits | None:
    from ..core.categories import imported_traits

    return imported_traits(robot_ref)


def _has_sensor(traits: RobotTraits, kind: str, options: dict | None = None) -> bool:
    if kind in ("camera", "depth"):
        views = imported_views(traits, options)
        return bool(views and (kind == "camera" or views[0]["depth"]))
    return traits.sensor_cfg(kind, options) is not None


def imported_about(robot_ref: str, options: dict, look: str = "basic") -> str:
    """Hardware-authentic network & ROS 2 link brief for an imported L1 robot (zero RTB internals)."""
    traits = _traits_for_ref(robot_ref)
    if traits is None:
        return ""
    loco = traits.locomotion.kind
    lidar = traits.sensor_cfg("lidar", options)
    has_gps = _has_sensor(traits, "gps", options)
    has_prox = _has_sensor(traits, "rangefinder", options)
    has_bumper = _has_sensor(traits, "bumper", options)
    has_ft = _has_sensor(traits, "force_torque", options)
    has_odom = options.get("odom") is not False
    cams = imported_views(traits, options)
    cam = cams[0] if cams else None

    parts: list[str] = [
        f"The robot (`{traits.name}`) is on your network at the address in the environment variable ROBOT_HOST, "
        "running a ROS 2 Jazzy (micro-ROS / Fast DDS) node on the default domain (`ROS_DOMAIN_ID=0`). "
        "Your computer's Fast DDS unicast profile already points at ROBOT_HOST. `rclpy` and the `ros2` CLI are installed."
    ]
    cmds: list[str] = []
    if loco in ("rotor", "vtol"):
        cmds.append(
            "`/cmd_vel` (`geometry_msgs/Twist` — `linear.x` fwd m/s, `linear.y` left m/s, `linear.z` climb m/s, "
            "`angular.z` CCW yaw rad/s), `/takeoff` (`std_msgs/Float64`, target altitude m), and `/land` (`std_msgs/Empty` — descend & disarm rotors cleanly)"
        )
    elif loco == "ackermann":
        cmds.append(
            "`/ackermann_cmd` (`ackermann_msgs/AckermannDriveStamped` — `drive.speed` m/s, `drive.steering_angle` rad) "
            "or `/cmd_vel` (`geometry_msgs/Twist` — `linear.x` m/s, `angular.z` CCW rad/s; reverse sign handled automatically)"
        )
    elif loco != "none":
        cmds.append(
            "`/cmd_vel` (`geometry_msgs/Twist` — `linear.x` forward m/s, `angular.z` CCW rad/s; "
            "also accepts `geometry_msgs/TwistStamped` on `/cmd_vel_stamped`; send zero twist to stop cleanly)"
        )
    if traits.manipulators:
        if len(traits.manipulators) >= 2:
            arm_topics = ", ".join(f"`/{m.name}/gripper_cmd`" for m in traits.manipulators)
            cmds.append(
                f"`/joint_commands` (`sensor_msgs/JointState`), per-arm {arm_topics} (`std_msgs/Float64`, 0=open..1=closed), "
                "and `/gripper_cmd` (`std_msgs/Float64`, both hands)"
            )
        else:
            cmds.append("`/joint_commands` (`sensor_msgs/JointState`) and `/gripper_cmd` (`std_msgs/Float64`, 0=open..1=closed)")
    if cmds:
        parts.append("Command topics: " + "; ".join(cmds) + ".")

    pubs: list[str] = []
    if has_odom:
        pubs.append("`/odom` (`nav_msgs/Odometry`, ~20 Hz — relative odometry from spawn, using wheel encoders where fitted and IMU where available) and `/tf` (`odom -> base_link`)")
    if _has_sensor(traits, "imu", options):
        pubs.append("`/imu` (`sensor_msgs/Imu`, ~20 Hz — 3D orientation, gyro, and body-frame linear acceleration)")
    if lidar:
        pubs.append(f"`/scan` (`sensor_msgs/LaserScan`, ~{float(lidar['hz']):g} Hz, 360-degree 2D LiDAR "
                    "in the robot's frame, 0 deg = straight ahead, CCW positive)")
    if has_gps:
        pubs.append("`/gps/fix` (`sensor_msgs/NavSatFix`, ~5 Hz — outdoor GNSS fix; `status.status == -1` indicates GPS-denied dropout)")
    if has_prox:
        pubs.append("`/proximity/<dir>` (`sensor_msgs/Range`, ~15 Hz — short-range closeness sensors: front, front_left, front_right, left, right, rear)")
    if has_bumper:
        pubs.append("`/bumper` (`std_msgs/UInt8MultiArray`, ~20 Hz — directional contact flags [front_left, front_center, front_right, rear])")
    if has_ft:
        pubs.append("`/ft_sensor/wrench` (`geometry_msgs/WrenchStamped`, ~20 Hz — 6-axis end-effector force/torque in EE frame)")
    if traits.manipulators:
        pubs.append("`/joint_states` (`sensor_msgs/JointState`, ~20 Hz)")
    if pubs:
        parts.append("Sensor topics: " + "; ".join(pubs) + ".")

    if cam is not None:
        pitch_str = (
            f"pitched {abs(cam['pitch_deg']):g} deg upward"
            if cam["pitch_deg"] > 0.5
            else f"pitched {abs(cam['pitch_deg']):g} deg downward"
            if cam["pitch_deg"] < -0.5
            else "level"
        )
        extras: list[str] = []
        if cam.get("grayscale"):
            extras.append("monochrome")
        if cam.get("lens"):
            extras.append("wide-angle fisheye lens")
        if cam.get("noise_std", 0.0) > 0:
            extras.append("noisy budget sensor")
        ex_str = (", " + ", ".join(extras)) if extras else ""
        parts.append(
            f"Front camera ({cam['width']}x{cam['height']}, vertical FOV {cam['fovy']:g} deg, {pitch_str}{ex_str}): "
            "publishes JPEG frames on `/camera/image_raw/compressed` (`sensor_msgs/CompressedImage`), "
            "`/camera/camera_info` (`sensor_msgs/CameraInfo`), and `/camera/image_raw` (`sensor_msgs/Image`, `bgr8`). "
            "Subscribe to `/camera/image_raw/compressed` for fast low-latency frames over Wi-Fi."
        )
        if cam["depth"]:
            parts.append(
                "Aligned metric depth: `/camera/depth/image_raw` (`sensor_msgs/Image`, `16UC1` millimetres, 0 = invalid) "
                "and `/camera/depth/camera_info` (`sensor_msgs/CameraInfo`). "
                "Over Wi-Fi use `/camera/depth/image_raw/compressedDepth` (`sensor_msgs/CompressedImage`, "
                "skip the 12-byte header and decode the lossless 16-bit PNG unchanged) to avoid saturating the link."
            )
        if len(cams) > 1:
            extra_names = ", ".join(f"`/camera/{c['name']}/image_raw/compressed`" for c in cams[1:])
            parts.append(f"Additional cameras: {extra_names}.")
    elif options.get("camera") is False:
        parts.append("Its camera is switched off in this run.")
    parts.append("Discovery takes ~1-3 s: `ros2 topic list --no-daemon --spin-time 5`.")
    return " ".join(parts)


def imported_datasheet(traits: RobotTraits, options: dict, look: str = "basic", *, ros: bool = True) -> str:
    """Concise, authentic hardware datasheet derived strictly from `traits.yaml` (zero benchmark leakage)."""
    loco = traits.locomotion
    cams = imported_views(traits, options)
    cam = cams[0] if cams else None
    lines = [
        f"Hardware datasheet — {traits.name}:",
        f"- Chassis: footprint radius ~{traits.footprint_radius_m:.2f} m (diameter ~{2.0 * traits.footprint_radius_m:.2f} m), "
        f"height ~{traits.height_m:.2f} m, mass ~{traits.mass_kg:.2f} kg.",
    ]
    if loco.kind != "none":
        lines.append(
            f"- Drive ({loco.kind}): max linear speed {loco.max_speed_mps:.2f} m/s, "
            f"max yaw rate {loco.max_yaw_rate_rad_s:.2f} rad/s."
            + ("" if traits.bridge == "px4_sitl" else " Velocity commands time out after ~0.6 s if not refreshed.")
        )
    if traits.manipulators:
        for m in traits.manipulators:
            lines.append(f"- Manipulator `{m.name}`: joints={list(m.joints)}, reach ~{m.reach_m:.2f} m.")
    if not ros:
        return "\n".join(lines)
    if lidar := traits.sensor_cfg("lidar", options):
        lines.append(f"- 2D LiDAR (`/scan`) uses {int(lidar['num_rays'])} rays, "
                     f"{float(lidar['range_min']):g}–{float(lidar['range_max']):g} m range, ~{float(lidar['hz']):g} Hz, "
                     "angle 0 = robot forward (+x), +pi/2 = left (+y).")
    if _has_sensor(traits, "gps", options):
        lines.append("- GNSS/GPS (`/gps/fix`): ~5 Hz WGS84 fix (`status == -1` in GPS-denied canopy/indoor zones).")
    if _has_sensor(traits, "rangefinder", options):
        lines.append("- Ultrasonic closeness ring (`/proximity/<dir>`): 0.03–2.5 m short-range obstacle clearance at ~15 Hz.")
    if _has_sensor(traits, "bumper", options):
        lines.append("- Contact bumpers (`/bumper`): 4 directional zones `[front_left, front_center, front_right, rear]` at ~20 Hz.")
    if _has_sensor(traits, "force_torque", options):
        lines.append("- Wrist Force/Torque (`/ft_sensor/wrench`): 6-axis contact force (N) & torque (N*m) in end-effector frame.")
    if cam is not None:
        depth_note = " + aligned 16UC1 metric depth (`/camera/depth/image_raw`)" if cam["depth"] else ""
        lines.append(
            f"- Camera (`/camera/image_raw/compressed`): {cam['width']}x{cam['height']} JPEG at ~{cam['hz']:g} Hz, "
            f"vertical FOV {cam['fovy']:g} deg, pitch {cam['pitch_deg']:+.1f} deg{depth_note}."
        )
        for extra_cam in cams[1:]:
            lines.append(
                f"- Extra camera `{extra_cam['name']}` (`/camera/{extra_cam['name']}/image_raw/compressed`): "
                f"{extra_cam['width']}x{extra_cam['height']} JPEG at ~{extra_cam['hz']:g} Hz."
            )
    return "\n".join(lines)


def _odom_orientation(yaw: float, imu: dict | None) -> tuple[float, float, float, float]:
    """Keep measured roll and pitch, but express heading in the frame used for integrated displacement."""
    if not imu or "orientation_xyzw" not in imu:
        return 0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)
    x, y, z, w = map(float, imu["orientation_xyzw"])
    imu_yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    # Pre-multiply the measured orientation by a rotation around the vertical axis.
    half = (yaw - imu_yaw) * 0.5
    c, s = math.cos(half), math.sin(half)
    return c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z


class ImportedRos2Wire(Wire):
    """Sealed ROS 2 Jazzy wire bridging any `ImportedRobot` in `MujocoPlant` to standard ROS 2 topics."""

    logs_commands = True
    binds = True
    attach_after_reset = True

    def __init__(self, host: str, robot_ref: str = "", *, domain_id: int = 0):
        super().__init__(host)
        self.robot_ref = robot_ref
        self._domain_id = int(domain_id)
        self._default_domain = False
        self._entity = "robot"
        self._plant = None
        self._traits: RobotTraits | None = None
        self._pending: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._node = None
        self._exec = None
        self._ctx = None
        self._thread: threading.Thread | None = None
        self._fastdds_xml_path: str | None = None
        self._pubs: dict[str, Any] = {}
        self._msgs: dict[str, Any] = {}
        self._last_odom_t = -1.0
        self._last_scan_t = -1.0
        self._last_cam_t = -1.0
        self._published: dict[str, float] = {}
        # Integrated encoder/IMU odometry state (NO ground-truth world xpos leakage!)
        self._odom_x = 0.0
        self._odom_y = 0.0
        self._odom_z = 0.0
        self._odom_yaw = 0.0
        self._odom_z0: float | None = None
        self._odom_prev_t: float | None = None
        self._prev_travel: tuple[float, float] | None = None
        self._odom_rng = None
        self._has_odom = True
        self._has_imu = False
        self._has_lidar = False
        self._has_gps = False
        self._has_prox = False
        self._prox_beams: list[str] = ["front", "front_left", "front_right", "left", "right", "rear"]
        self._has_bumper = False
        self._has_ft = False
        self._has_depth = False
        self._cam_enabled = False
        self._extra_cams: list[dict[str, Any]] = []
        self._cam_fovy = 68.0
        self._cam_w = 640
        self._cam_h = 480
        self._phase = _WirePhase.NEW

    def _to(self, new: _WirePhase) -> None:
        if new not in _WIRE_NEXT[self._phase]:
            raise no_move("ImportedRos2Wire", self._phase, new)
        self._phase = new

    def use_default_domain(self) -> None:
        """A single sealed ROS wire advertises domain 0 regardless of the entity's name."""
        self._domain_id = 0
        self._default_domain = True

    def attach(self, plant, robot: str = "robot") -> None:
        self._to(_WirePhase.ATTACHED)
        self._plant = plant
        self._entity = robot
        if robot != "robot" and self._domain_id == 0 and not self._default_domain:
            # Isolate multi-robot/match sides onto distinct DDS domains when running multiple ROS 2 wires in one host
            self._domain_id = (sum(ord(c) for c in robot) % 40) + 1 if robot not in ("a", "robot") else 0
        adapter = plant.body(robot)
        traits = getattr(adapter, "traits", None)
        if traits is None and self.robot_ref:
            traits = _traits_for_ref(self.robot_ref)
        self._traits = traits
        opts = dict(getattr(adapter, "options", {}) or {})
        self._odom_rng = rng_stream(getattr(plant, "seed", 0), "odometry", getattr(adapter, "noise_stream", robot))
        self._has_odom = opts.get("odom") is not False
        if traits is not None:
            self._has_imu = _has_sensor(traits, "imu", opts)
            self._has_lidar = _has_sensor(traits, "lidar", opts)
            self._has_gps = _has_sensor(traits, "gps", opts)
            proximity = traits.sensor_cfg("rangefinder", opts)
            self._has_prox = proximity is not None
            if proximity and (beams := proximity.get("beams")):
                self._prox_beams = [str(b.get("name", "range")) for b in beams]
            self._has_bumper = _has_sensor(traits, "bumper", opts)
            self._has_ft = _has_sensor(traits, "force_torque", opts)
            cams = imported_views(traits, opts)
            self._cam_enabled = bool(cams)
            self._has_depth = bool(cams and cams[0]["depth"])
            if cams:
                self._cam_fovy = cams[0]["fovy"]
                self._cam_w = cams[0]["width"]
                self._cam_h = cams[0]["height"]
                self._extra_cams = cams[1:]
        self._start_ros(traits.name if traits is not None else "imported_robot")

    def _start_ros(self, name: str) -> None:
        import os
        import sys
        import tempfile

        for ros_site in (
            "/opt/ros/jazzy/lib/python3.12/site-packages",
            "/opt/ros/jazzy/local/lib/python3.12/dist-packages",
        ):
            if os.path.isdir(ros_site) and ros_site not in sys.path:
                sys.path.append(ros_site)

        # Bind Fast DDS explicitly to self.host interface when running on an isolated trial IP (prevents cross-side leaks!)
        if self.host and self.host not in ("0.0.0.0", "127.0.0.1", "localhost"):
            try:
                xml_body = (
                    '<?xml version="1.0" encoding="UTF-8"?>\n'
                    '<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">\n'
                    '  <transport_descriptors><transport_descriptor>\n'
                    '    <transport_id>rtb_udp_wl</transport_id><type>UDPv4</type>\n'
                    f'    <interfaceWhiteList><address>{self.host}</address></interfaceWhiteList>\n'
                    '  </transport_descriptor></transport_descriptors>\n'
                    '  <participant profile_name="rtb_wl" is_default_profile="true"><rtps>\n'
                    '    <useBuiltinTransports>false</useBuiltinTransports>\n'
                    '    <userTransports><transport_id>rtb_udp_wl</transport_id></userTransports>\n'
                    '  </rtps></participant>\n'
                    '</profiles>\n'
                )
                fd, fpath = tempfile.mkstemp(prefix="rtb-fastdds-", suffix=".xml")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(xml_body)
                self._fastdds_xml_path = fpath
                os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = fpath
            except OSError:
                if self._default_domain:
                    raise  # never fall back to binding all interfaces in a sealed roster

        import rclpy
        from geometry_msgs.msg import TransformStamped, Twist, TwistStamped, WrenchStamped
        from nav_msgs.msg import Odometry
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image, Imu, JointState, LaserScan, NavSatFix, Range
        from std_msgs.msg import Empty, Float64, UInt8MultiArray

        try:
            from tf2_msgs.msg import TFMessage  # type: ignore[import-not-found]
        except Exception:
            TFMessage = None
        try:
            from ackermann_msgs.msg import AckermannDriveStamped  # type: ignore[import-not-found]
        except Exception:
            AckermannDriveStamped = None

        self._msgs = {
            "Twist": Twist,
            "TwistStamped": TwistStamped,
            "TransformStamped": TransformStamped,
            "WrenchStamped": WrenchStamped,
            "Odometry": Odometry,
            "Imu": Imu,
            "JointState": JointState,
            "LaserScan": LaserScan,
            "NavSatFix": NavSatFix,
            "Range": Range,
            "CompressedImage": CompressedImage,
            "Image": Image,
            "CameraInfo": CameraInfo,
            "Empty": Empty,
            "Float64": Float64,
            "UInt8MultiArray": UInt8MultiArray,
            "TFMessage": TFMessage,
            "AckermannDriveStamped": AckermannDriveStamped,
        }
        ctx = Context()
        rclpy.init(args=[], context=ctx, domain_id=self._domain_id)
        safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.lower())[:28] or "robot"
        ns = "" if self._default_domain or self._entity == "robot" else f"/{self._entity}"
        node = rclpy.create_node(f"rtb_{safe}_{self._entity}", context=ctx)
        qos_state = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        # BEST_EFFORT matches both BEST_EFFORT sensor_data and RELIABLE publishers for command inputs,
        # and is standard ROS 2 QoS for LaserScan / Range sensors!
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        qos_cmd = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        qos_static = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        qos_cam = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        if self._has_odom:
            self._pubs["odom"] = node.create_publisher(Odometry, f"{ns}/odom", qos_state)
        if TFMessage is not None and (self._has_odom or self._cam_enabled):
            self._pubs["tf"] = node.create_publisher(TFMessage, f"{ns}/tf", qos_state)
            self._pubs["tf_static"] = node.create_publisher(TFMessage, f"{ns}/tf_static", qos_static)
        if self._has_imu:
            self._pubs["imu"] = node.create_publisher(Imu, f"{ns}/imu", qos_state)
        self._pubs["joints"] = node.create_publisher(JointState, f"{ns}/joint_states", qos_state)
        if self._has_lidar:
            self._pubs["scan"] = node.create_publisher(LaserScan, f"{ns}/scan", qos_sensor)
        if self._has_gps:
            self._pubs["gps"] = node.create_publisher(NavSatFix, f"{ns}/gps/fix", qos_state)
        if self._has_prox:
            # Pre-create all proximity publishers on the setup thread (eliminates cross-thread rclpy mutation!)
            for pname in self._prox_beams:
                self._pubs[f"prox_{pname}"] = node.create_publisher(Range, f"{ns}/proximity/{pname}", qos_sensor)
        if self._has_bumper:
            self._pubs["bumper"] = node.create_publisher(UInt8MultiArray, f"{ns}/bumper", qos_state)
        if self._has_ft:
            self._pubs["ft"] = node.create_publisher(WrenchStamped, f"{ns}/ft_sensor/wrench", qos_state)
        if self._cam_enabled:
            self._pubs["cam_comp"] = node.create_publisher(CompressedImage, f"{ns}/camera/image_raw/compressed", qos_cam)
            self._pubs["cam_raw"] = node.create_publisher(Image, f"{ns}/camera/image_raw", qos_cam)
            self._pubs["cam_info"] = node.create_publisher(CameraInfo, f"{ns}/camera/camera_info", qos_cam)
            if self._has_depth:
                self._pubs["depth_raw"] = node.create_publisher(Image, f"{ns}/camera/depth/image_raw", qos_cam)
                self._pubs["depth_comp"] = node.create_publisher(
                    CompressedImage, f"{ns}/camera/depth/image_raw/compressedDepth", qos_cam)
                self._pubs["depth_info"] = node.create_publisher(CameraInfo, f"{ns}/camera/depth/camera_info", qos_cam)
            for ec in self._extra_cams:
                cname = ec["name"]
                self._pubs[f"cam_{cname}_comp"] = node.create_publisher(CompressedImage, f"{ns}/camera/{cname}/image_raw/compressed", qos_cam)
                self._pubs[f"cam_{cname}_raw"] = node.create_publisher(Image, f"{ns}/camera/{cname}/image_raw", qos_cam)
                self._pubs[f"cam_{cname}_info"] = node.create_publisher(CameraInfo, f"{ns}/camera/{cname}/camera_info", qos_cam)

        # Publish /tf_static once for sensor mounts
        if "tf_static" in self._pubs and TFMessage is not None:
            static_tfs = []
            mounts = (("imu", "imu_link", (0.0, 0.0, 0.05)),
                      ("scan", "base_scan", (0.0, 0.0, 0.12)))
            for sensor, child_frame, xyz in mounts:
                if sensor not in self._pubs:
                    continue
                tf_m = TransformStamped()
                tf_m.header.frame_id = "base_link"
                tf_m.child_frame_id = child_frame
                tf_m.transform.translation.x, tf_m.transform.translation.y, tf_m.transform.translation.z = xyz
                tf_m.transform.rotation.w = 1.0
                static_tfs.append(tf_m)
            tmsg = TFMessage()
            tmsg.transforms = static_tfs
            self._pubs["tf_static"].publish(tmsg)

        def _on_twist(msg) -> None:
            if self.is_cut:
                return
            vx, vy, vz = float(msg.linear.x), float(msg.linear.y), float(msg.linear.z)
            wz = float(msg.angular.z)
            if abs(vx) < 1e-4 and abs(vy) < 1e-4 and abs(vz) < 1e-4 and abs(wz) < 1e-4:
                self._pending.put({"verb": "stop"})
            else:
                self._pending.put({
                    "verb": "move_by_speed",
                    "vx": vx,
                    "vy": vy,
                    "vz": vz,
                    "yaw_rate": wz,
                    "ttl_s": 0.6,
                })

        def _on_twist_stamped(msg) -> None:
            _on_twist(msg.twist)

        def _on_ackermann(msg) -> None:
            if self.is_cut:
                return
            self._seen_any_cmd = True
            self._pending.put({
                "verb": "drive_ackermann",
                "speed": float(msg.drive.speed),
                "steer": float(msg.drive.steering_angle),
                "ttl_s": 0.6,
            })

        def _on_land(_msg) -> None:
            if self.is_cut:
                return
            self._seen_any_cmd = True
            self._pending.put({"verb": "land"})

        def _on_takeoff(msg) -> None:
            if self.is_cut:
                return
            self._seen_any_cmd = True
            z_tgt = max(0.3, float(getattr(msg, "data", 1.5) or 1.5))
            self._pending.put({"verb": "move_by_speed", "vx": 0.0, "vy": 0.0, "vz": min(1.5, z_tgt * 0.6), "yaw_rate": 0.0, "ttl_s": 1.5})

        def _on_joints(msg) -> None:
            if self.is_cut or not msg.name:
                return
            self._seen_any_cmd = True
            self._pending.put({
                "verb": "set_joints",
                "joints": {str(n): float(p) for n, p in zip(msg.name, msg.position)},
            })

        def _make_grip_cb(arm_name: str | None):
            def _cb(msg) -> None:
                if self.is_cut:
                    return
                self._seen_any_cmd = True
                amt = float(msg.data)
                if arm_name is not None:
                    self._pending.put({"verb": "grip", "arm": arm_name, "amount": amt})
                elif self._traits is not None and len(self._traits.manipulators) >= 2:
                    for m in self._traits.manipulators:
                        self._pending.put({"verb": "grip", "arm": m.name, "amount": amt})
                else:
                    self._pending.put({"verb": "grip", "amount": amt})
            return _cb

        node.create_subscription(Twist, f"{ns}/cmd_vel", _on_twist, qos_cmd)
        node.create_subscription(TwistStamped, f"{ns}/cmd_vel_stamped", _on_twist_stamped, qos_cmd)
        node.create_subscription(JointState, f"{ns}/joint_commands", _on_joints, qos_cmd)
        node.create_subscription(Float64, f"{ns}/gripper_cmd", _make_grip_cb(None), qos_cmd)
        if self._traits is not None:
            for m in self._traits.manipulators:
                node.create_subscription(Float64, f"{ns}/{m.name}/gripper_cmd", _make_grip_cb(m.name), qos_cmd)
            if self._traits.locomotion.kind in ("rotor", "vtol"):
                node.create_subscription(Empty, f"{ns}/land", _on_land, qos_cmd)
                node.create_subscription(Float64, f"{ns}/takeoff", _on_takeoff, qos_cmd)
            if self._traits.locomotion.kind == "ackermann" and AckermannDriveStamped is not None:
                node.create_subscription(AckermannDriveStamped, f"{ns}/ackermann_cmd", _on_ackermann, qos_cmd)

        ex = SingleThreadedExecutor(context=ctx)
        ex.add_node(node)
        self._ctx, self._node, self._exec = ctx, node, ex

        def _spin() -> None:
            while not self._stop.is_set() and ctx.ok():
                try:
                    ex.spin_once(timeout_sec=0.02)
                except Exception:
                    if self._stop.is_set():
                        break
                    time.sleep(0.01)

        self._thread = threading.Thread(target=_spin, name=f"ros2-wire-{safe}", daemon=True)
        self._thread.start()

    def waiting(self) -> bool:
        return not self._pending.empty()

    def receive(self, ep, plant) -> None:
        if self.is_cut:
            while not self._pending.empty():
                try:
                    self._pending.get_nowait()
                except queue.Empty:
                    break
            return
        side = ep.sides[self._entity]
        while not self._pending.empty():
            try:
                cmd = self._pending.get_nowait()
            except queue.Empty:
                break
            side.command(cmd)

    def _stamp(self, sim_t: float):
        sec = int(max(0.0, sim_t))
        nsec = int(round((max(0.0, sim_t) - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec += 1
            nsec = 0
        return sec, nsec

    def send(self, ep, plant) -> None:
        if self.is_cut or self._node is None or not self._pubs:
            return
        side = ep.sides[self._entity]
        raw_obs = side.obs if getattr(side, "obs", None) is not None else plant.observe(self._entity)
        obs = plant.agent_obs(raw_obs, self._entity) if hasattr(plant, "agent_obs") else raw_obs
        now = float(obs.get("t", ep.t))
        sec, nsec = self._stamp(now)
        adapter = plant.body(self._entity) if hasattr(plant, "body") else None
        samples = {} if obs.get("obs_dropped") else getattr(adapter, "packet_samples", {})

        def fresh(name):
            sample = samples.get(name)
            if sample is None or not self._published.get(name, -1.0) < sample.t <= now:
                return None
            self._published[name] = sample.t
            return sample

        # 1. Integrated wheel/IMU /odom + /tf + true 3D /imu + /joint_states + /bumper + /ft_sensor/wrench at ~20 Hz
        if not obs.get("obs_dropped") and now - self._last_odom_t >= 0.045:
            dt_odom = max(0.0, now - self._odom_prev_t) if self._odom_prev_t is not None else 0.0
            self._odom_prev_t = now
            self._last_odom_t = now

            raw_pose = obs.get("pose")
            pose = [float(v) for v in raw_pose] if raw_pose is not None else [0.0, 0.0, 0.0, 0.0]
            wz_pos, yaw = pose[2], pose[3]
            if self._odom_z0 is None:
                self._odom_z0 = wz_pos

            imu_obs = obs["imu"] if self._has_imu and isinstance(obs.get("imu"), dict) else None
            if encoders := obs.get("encoders"):
                travel, heading = encoders["travel"]
                old, angle = self._prev_travel or (travel, heading)
                self._prev_travel = travel, heading
                dx, dy, turn = travel - old, 0.0, heading - angle
                bvx, gyro_z = encoders["rate"]
                bvy = bvz = 0.0
            else:
                # Aerial, legged and wheel-less models estimate body twist.
                vx, vy, bvz = obs.get("velocity", (0., 0., 0.))
                cw, sw = math.cos(-yaw), math.sin(-yaw)
                bvx, bvy = cw * vx - sw * vy, sw * vx + cw * vy
                gyro_z = obs.get("angular_velocity", (0., 0., 0.))[2]
                slip = float(self._odom_rng.normal(1.0, 0.012)) if dt_odom and self._odom_rng is not None else 1.0
                dx, dy, turn = bvx * slip * dt_odom, bvy * slip * dt_odom, gyro_z * dt_odom
            if imu_obs and "angular_velocity" in imu_obs:
                gyro_z = float(imu_obs["angular_velocity"][2])
                turn = gyro_z * dt_odom
            if dt_odom > 0.0:
                self._odom_yaw = math.remainder(self._odom_yaw + turn, math.tau)
                cy, sy = math.cos(self._odom_yaw), math.sin(self._odom_yaw)
                self._odom_x += cy * dx - sy * dy
                self._odom_y += sy * dx + cy * dy
                is_aerial = self._traits is not None and self._traits.locomotion.kind in ("rotor", "vtol")
                if is_aerial:
                    # Relative barometric altitude from takeoff height (realistic ~3 cm baro noise, not raw world Z!)
                    baro_n = float(self._odom_rng.normal(0.0, 0.025)) if self._odom_rng is not None else 0.0
                    self._odom_z = (wz_pos - self._odom_z0) + baro_n
                else:
                    self._odom_z = 0.0

            if self._has_odom and "odom" in self._pubs:
                odom = self._msgs["Odometry"]()
                odom.header.stamp.sec, odom.header.stamp.nanosec = sec, nsec
                odom.header.frame_id = "odom"
                odom.child_frame_id = "base_link"
                odom.pose.pose.position.x = self._odom_x
                odom.pose.pose.position.y = self._odom_y
                odom.pose.pose.position.z = self._odom_z
                orientation = odom.pose.pose.orientation
                orientation.x, orientation.y, orientation.z, orientation.w = _odom_orientation(self._odom_yaw, imu_obs)
                odom.twist.twist.linear.x = bvx
                odom.twist.twist.linear.y = bvy
                odom.twist.twist.linear.z = float(bvz)
                odom.twist.twist.angular.z = gyro_z
                self._pubs["odom"].publish(odom)
                if "tf" in self._pubs and self._msgs.get("TFMessage") is not None:
                    tf_m = self._msgs["TransformStamped"]()
                    tf_m.header.stamp.sec, tf_m.header.stamp.nanosec = sec, nsec
                    tf_m.header.frame_id = "odom"
                    tf_m.child_frame_id = "base_link"
                    tf_m.transform.translation.x = self._odom_x
                    tf_m.transform.translation.y = self._odom_y
                    tf_m.transform.translation.z = self._odom_z
                    tf_m.transform.rotation = odom.pose.pose.orientation
                    tmsg = self._msgs["TFMessage"]()
                    tmsg.transforms = [tf_m]
                    self._pubs["tf"].publish(tmsg)

            if self._has_imu and "imu" in self._pubs and (sample := fresh("imu")):
                imu = self._msgs["Imu"]()
                imu.header.stamp.sec, imu.header.stamp.nanosec = self._stamp(sample.t)
                imu.header.frame_id = "imu_link"
                q = sample.value["orientation_xyzw"]
                g = sample.value["angular_velocity"]
                la = sample.value["linear_acceleration"]
                imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = (
                    float(q[0]), float(q[1]), float(q[2]), float(q[3]),
                )
                imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (
                    float(g[0]), float(g[1]), float(g[2]),
                )
                imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = (
                    float(la[0]), float(la[1]), float(la[2]),
                )
                self._pubs["imu"].publish(imu)

            joints = obs.get("joints")
            if isinstance(joints, dict) and joints:
                jvel = obs.get("joint_vel")
                jvel_d = jvel if isinstance(jvel, dict) else {}
                js = self._msgs["JointState"]()
                js.header.stamp.sec, js.header.stamp.nanosec = sec, nsec
                names = sorted(joints)
                js.name = names
                js.position = [float(joints[n]) for n in names]
                js.velocity = [float(jvel_d.get(n, 0.0)) for n in names]
                self._pubs["joints"].publish(js)

            if self._has_bumper and "bumper" in self._pubs and (sample := fresh("bumper")):
                b = sample.value
                bmsg = self._msgs["UInt8MultiArray"]()
                bmsg.data = [
                    1 if b.get("front_left") else 0,
                    1 if b.get("front_center") else 0,
                    1 if b.get("front_right") else 0,
                    1 if b.get("rear") else 0,
                ]
                self._pubs["bumper"].publish(bmsg)

            if self._has_ft and "ft" in self._pubs and (sample := fresh("force_torque")):
                ft = sample.value
                fvec = ft.get("force", [0.0, 0.0, 0.0])
                tvec = ft.get("torque", [0.0, 0.0, 0.0])
                wmsg = self._msgs["WrenchStamped"]()
                wmsg.header.stamp.sec, wmsg.header.stamp.nanosec = self._stamp(sample.t)
                wmsg.header.frame_id = "ee_link"
                wmsg.wrench.force.x, wmsg.wrench.force.y, wmsg.wrench.force.z = float(fvec[0]), float(fvec[1]), float(fvec[2])
                wmsg.wrench.torque.x, wmsg.wrench.torque.y, wmsg.wrench.torque.z = float(tvec[0]), float(tvec[1]), float(tvec[2])
                self._pubs["ft"].publish(wmsg)

        # 1b. Outdoor GNSS /gps/fix at ~5 Hz
        if self._has_gps and "gps" in self._pubs:
            if sample := fresh("gps"):
                gps = sample.value
                gmsg = self._msgs["NavSatFix"]()
                gmsg.header.stamp.sec, gmsg.header.stamp.nanosec = self._stamp(sample.t)
                gmsg.header.frame_id = "gps_link"
                gmsg.status.status = int(gps.get("status", 0))
                gmsg.status.service = 1
                gmsg.latitude = float(gps["lat"]) if not gps.get("denied") else float("nan")
                gmsg.longitude = float(gps["lon"]) if not gps.get("denied") else float("nan")
                gmsg.altitude = float(gps["alt"]) if not gps.get("denied") else float("nan")
                sig = float(gps.get("sigma_m", 0.5))
                var = sig * sig
                gmsg.position_covariance = [var, 0.0, 0.0, 0.0, var, 0.0, 0.0, 0.0, var * 2.0]
                gmsg.position_covariance_type = 2  # COVARIANCE_TYPE_DIAGONAL_KNOWN
                self._pubs["gps"].publish(gmsg)

        # 1c. Ultrasonic/IR closeness ring /proximity/<dir> at ~15 Hz (publishers pre-created on setup thread!)
        if self._has_prox:
            if sample := fresh("proximity"):
                for item in sample.value:
                    pname = str(item.get("name", "range"))
                    pub = self._pubs.get(f"prox_{pname}")
                    if pub is None:
                        continue
                    rmsg = self._msgs["Range"]()
                    rmsg.header.stamp.sec, rmsg.header.stamp.nanosec = self._stamp(sample.t)
                    rmsg.header.frame_id = f"proximity_{pname}_link"
                    rmsg.radiation_type = 0  # ULTRASOUND
                    rmsg.field_of_view = float(item.get("fov_rad", 0.28))
                    rmsg.min_range = float(item.get("min_range_m", 0.03))
                    rmsg.max_range = float(item.get("max_range_m", 2.5))
                    rmsg.range = float(item.get("range_m", rmsg.max_range))
                    pub.publish(rmsg)

        # 2. LiDAR has its own clock. Publish the actual scan once even when ROS and acquisition rates differ.
        if self._has_lidar and "scan" in self._pubs:
            sample = getattr(adapter, "samples", {}).get("lidar")
            if sample is not None and sample.t > self._last_scan_t:
                self._last_scan_t = sample.t
                ranges, r_min, r_max = sample.value
                n_rays = len(ranges)
                scan = self._msgs["LaserScan"]()
                scan.header.stamp.sec, scan.header.stamp.nanosec = self._stamp(self._last_scan_t)
                scan.header.frame_id = "base_scan"
                scan.angle_min = 0.0
                scan.angle_increment = (2.0 * math.pi) / max(1, n_rays)
                scan.angle_max = scan.angle_increment * max(0, n_rays - 1)
                scan.time_increment = 0.0
                scan.scan_time = adapter.scan_period
                scan.range_min = float(r_min)
                scan.range_max = float(r_max)
                scan.ranges = [float(r) for r in ranges]
                self._pubs["scan"].publish(scan)

        # 3. Live Filament PBR camera frames on /camera/image_raw/compressed + /camera/camera_info (+ raw if subscribed)
        cam = obs.get("camera") if self._cam_enabled and "cam_comp" in self._pubs else None
        if isinstance(cam, dict) and cam.get("data"):
            ct = float(cam.get("t", now))
            if ct > self._last_cam_t + 1e-6:
                self._last_cam_t = ct
                c_sec, c_nsec = self._stamp(ct)
                jpg_bytes = base64.b64decode(cam["data"])
                w = int(cam.get("width", self._cam_w))
                h = int(cam.get("height", self._cam_h))

                if "tf" in self._pubs and cam.get("mounts"):
                    transforms = self._msgs["TFMessage"]()
                    for child, (xyz, quat) in cam["mounts"].items():
                        mount = self._msgs["TransformStamped"]()
                        mount.header.stamp.sec, mount.header.stamp.nanosec = c_sec, c_nsec
                        mount.header.frame_id = "base_link"
                        mount.child_frame_id = child
                        pos, rot = mount.transform.translation, mount.transform.rotation
                        pos.x, pos.y, pos.z = xyz
                        rot.w, rot.x, rot.y, rot.z = quat
                        transforms.transforms.append(mount)
                    self._pubs["tf"].publish(transforms)

                cmsg = self._msgs["CompressedImage"]()
                cmsg.header.stamp.sec, cmsg.header.stamp.nanosec = c_sec, c_nsec
                cmsg.header.frame_id = "camera_link"
                cmsg.format = "jpeg"
                cmsg.data = jpg_bytes
                self._pubs["cam_comp"].publish(cmsg)

                fovy = self._cam_fovy
                eye = plant.eyes.get(self._entity) if hasattr(plant, "eyes") else None
                cam_cfg = getattr(eye, "cfg", None) if eye is not None else getattr(plant, "cam_cfg", None)
                if isinstance(cam_cfg, dict) and "fovy" in cam_cfg:
                    fovy = float(cam_cfg["fovy"])
                info = self._msgs["CameraInfo"]()
                info.header.stamp.sec, info.header.stamp.nanosec = c_sec, c_nsec
                info.header.frame_id = "camera_link"
                info.width = w
                info.height = h
                projection = getattr(getattr(eye, "camera", None), "first", None)
                lens = getattr(projection, "lens", None)
                calibration = lens_fields(lens.camera_info() if lens else None, w, h, fovy)
                for field, value in calibration.items():
                    setattr(info, field, value)
                self._pubs["cam_info"].publish(info)

                if self._pubs["cam_raw"].get_subscription_count() > 0:
                    from PIL import Image as PILImage

                    im = PILImage.open(io.BytesIO(jpg_bytes)).convert("RGB")
                    rgb = im.tobytes()
                    bgr = np.frombuffer(rgb, dtype=np.uint8).reshape(im.height, im.width, 3)[:, :, ::-1].tobytes()
                    rmsg = self._msgs["Image"]()
                    rmsg.header.stamp.sec, rmsg.header.stamp.nanosec = c_sec, c_nsec
                    rmsg.header.frame_id = "camera_link"
                    rmsg.width = im.width
                    rmsg.height = im.height
                    rmsg.encoding = "bgr8"
                    rmsg.step = im.width * 3
                    rmsg.data = bgr
                    self._pubs["cam_raw"].publish(rmsg)

                # 3b. Aligned metric depth image (16UC1 millimetres) on /camera/depth/image_raw
                if self._has_depth and "depth_raw" in self._pubs:
                    dep = cam.get("depth")
                    if isinstance(dep, dict) and dep.get("data"):
                        self._publish_depth(dep["data"], cmsg.header)
                        self._pubs["depth_info"].publish(info)

                # 3c. Extra wrist/auxiliary camera views (fixes dropped wrist cameras on aloha, franka_panda, stretch3!)
                views = cam.get("views")
                if isinstance(views, dict) and views:
                    for ec in self._extra_cams:
                        cname = ec["name"]
                        vframe = views.get(cname)
                        if not isinstance(vframe, dict) or not vframe.get("data"):
                            continue
                        vjpg = base64.b64decode(vframe["data"])
                        vw = int(vframe.get("width", ec["width"]))
                        vh = int(vframe.get("height", ec["height"]))
                        vc_pub = self._pubs.get(f"cam_{cname}_comp")
                        if vc_pub is not None:
                            vcmsg = self._msgs["CompressedImage"]()
                            vcmsg.header.stamp.sec, vcmsg.header.stamp.nanosec = c_sec, c_nsec
                            vcmsg.header.frame_id = f"camera_{cname}_link"
                            vcmsg.format = "jpeg"
                            vcmsg.data = vjpg
                            vc_pub.publish(vcmsg)
                        vi_pub = self._pubs.get(f"cam_{cname}_info")
                        if vi_pub is not None:
                            vinfo = self._msgs["CameraInfo"]()
                            vinfo.header.stamp.sec, vinfo.header.stamp.nanosec = c_sec, c_nsec
                            vinfo.header.frame_id = f"camera_{cname}_link"
                            vinfo.width, vinfo.height = vw, vh
                            for field, value in lens_fields(None, vw, vh, ec["fovy"]).items():
                                setattr(vinfo, field, value)
                            vi_pub.publish(vinfo)
                        vr_pub = self._pubs.get(f"cam_{cname}_raw")
                        if vr_pub is not None and vr_pub.get_subscription_count() > 0:
                            from PIL import Image as PILImage

                            vim = PILImage.open(io.BytesIO(vjpg)).convert("RGB")
                            vbgr = np.frombuffer(vim.tobytes(), dtype=np.uint8).reshape(vim.height, vim.width, 3)[:, :, ::-1].tobytes()
                            vrmsg = self._msgs["Image"]()
                            vrmsg.header.stamp.sec, vrmsg.header.stamp.nanosec = c_sec, c_nsec
                            vrmsg.header.frame_id = f"camera_{cname}_link"
                            vrmsg.width, vrmsg.height = vim.width, vim.height
                            vrmsg.encoding = "bgr8"
                            vrmsg.step = vim.width * 3
                            vrmsg.data = vbgr
                            vr_pub.publish(vrmsg)

    def _publish_depth(self, data: str, header) -> None:
        """Both ROS transports share the same metric exposure. The renderer already encoded its PNG."""
        from ..mujoco.camera import depth_mm

        raw, compressed = self._pubs["depth_raw"], self._pubs["depth_comp"]
        if not (raw.get_subscription_count() or compressed.get_subscription_count()):
            return
        png = base64.b64decode(data)
        if compressed.get_subscription_count():
            msg = self._msgs["CompressedImage"]()
            msg.header, msg.format = header, "16UC1; compressedDepth png"
            # compressed_depth_image_transport ConfigHeader (INV_DEPTH=0, two unused floats for 16UC1).
            msg.data = bytes(12) + png
            compressed.publish(msg)
        if raw.get_subscription_count():
            mm = depth_mm(png)
            msg = self._msgs["Image"]()
            msg.header, msg.encoding = header, "16UC1"
            msg.height, msg.width = mm.shape
            msg.step, msg.data = msg.width * 2, mm.tobytes()
            raw.publish(msg)

    def address(self) -> dict:
        return {f"ROS 2 (Fast DDS, domain {self._domain_id})": f"ros2://{self.host}:{7400 + self._domain_id}"}

    def cut(self) -> None:
        super().cut()
        self._shutdown_ros()

    def close(self) -> None:
        self._shutdown_ros()

    def _shutdown_ros(self) -> None:
        import os

        if self._phase is not _WirePhase.CLOSED:
            self._to(_WirePhase.CLOSED)
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._exec is not None:
            try:
                self._exec.shutdown(timeout_sec=0.5)
            except Exception:
                pass
            self._exec = None
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._ctx is not None:
            try:
                if self._ctx.ok():
                    self._ctx.shutdown()
            except Exception:
                pass
            self._ctx = None
        if self._fastdds_xml_path:
            try:
                os.unlink(self._fastdds_xml_path)
            except OSError:
                pass
            self._fastdds_xml_path = None
        self._pubs.clear()


def imported_kit_link(robot_ref: str) -> KitLink | None:
    """Construct a `KitLink` dynamically for any imported L1 robot package (`traits.yaml`)."""
    traits = _traits_for_ref(robot_ref)
    if traits is None:
        return None
    has_cam = _has_sensor(traits, "camera")

    class _BoundImportedWire(ImportedRos2Wire):
        def __init__(self, host: str):
            super().__init__(host, robot_ref=robot_ref)

    return KitLink(
        wire=_BoundImportedWire,
        about=lambda options, look="basic": imported_about(robot_ref, options, look),
        realtime=None,
        radio=WIFI,
        camera_on_link=has_cam,
        camera_stream=None,
        tolerance=WIFI_TOLERANCE,
        task_bands_s={},
        port_of=None,
    )
