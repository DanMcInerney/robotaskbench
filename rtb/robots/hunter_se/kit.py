"""The AgileX Hunter SE with an RPLIDAR, a u-blox receiver and a RealSense camera, driven by AgileX's own ROS 2 driver
in the robot's container (realtime.py), whose topics a solver meets as they are (wire.py). On an unsealed run `cmd_vel`
goes to RTB's relay on the robot. A sealed run has none.

Options: `lidar: false`, and `gps: false` or the sky its antenna has, `rtk`, `field` (the default) or `urban_canyon`."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from rtb.core.angles import wrap
from rtb.kits import drive, rplidar, ublox
from rtb.kits.base import rounded
from rtb.kits.motor_bus import MotorBusKit
from rtb.kits.picture_ring import raw_pictures
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.realsense_feed import CAMERA
from rtb.kits.sheet import Arg, Camera, Command, Sensor, Sheet, StateField
from rtb.kits.surfaces import Floors
from rtb.mujoco.assets import attach, copy_options
from rtb.robots import robot

from . import devices as hd
from . import realtime as hr
from .body import MODEL, STEP_NS, Body

TIGHTEST_M = 1.62  # its turning circle's radius, at the middle of the rear axle
REAR_M = 0.208  # base_link is this far ahead of that

_CMD_VEL = ("AgileX's driver takes a radius from it, |linear.x / angular.z|, and steers for that, its stop at 1.62 m; under 0.55 m, and with no "
            "speed, it steers to 16 degrees (2.15 m). It never turns on the spot. 500 ms after the last one the chassis stops itself.")

SHEET = Sheet(
    id="hunter_se",
    product="Hunter SE",
    maker="AgileX Robotics",
    category="outdoor research and delivery base with car-like steering",
    price="Quoted by AgileX and its resellers",
    sold="AgileX and its resellers",
    interface="ROS 2 Jazzy on the owner's computer on the robot: AgileX's hunter_base_node (hunter_ros2, on ugv_sdk) over the chassis's CAN bus, "
              "with rplidar_ros and ublox_gps for what is fitted to it. geometry_msgs/Twist on /cmd_vel; /odom, /hunter_status, /tf, /scan, /fix, "
              "/fix_velocity and the camera's topics, on ROS_DOMAIN_ID 0. Local",
    body="A 42 kg four-wheeled base, 0.82 x 0.63 m, wheels 0.275 m across, a 0.55 m wheelbase: it steers its front wheels as a car does, to 22 degrees, "
         "and drives its rear ones, to 1.5 m/s. Fitted by RTB: a computer, a RealSense D455 at the front, an RPLIDAR A3 on a post and a "
         "u-blox ZED-F9P, 2.5 kg together",
    pose="/odom: the middle of the rear axle from switch-on, from the wheels' and the steering's encoders. It drifts, and AgileX's driver "
         "integrates its heading with a 0.65 m wheelbase, so it turns about 15 % less than the robot does",
    capabilities=frozenset({"base.planar"}),
    commands=(
        Command("cmd_vel", "velocity",
                (Arg("linear.x", unit="m/s", lo=-1.5, hi=1.5, doc="forward"),
                 Arg("angular.z", unit="rad/s", lo=-3.0, hi=3.0, doc="counter-clockwise")),
                "The /cmd_vel topic, geometry_msgs/Twist, which your own ROS 2 node publishes. " + _CMD_VEL),
    ),
    sensors=(
        Sensor("lidar", "lidar", "RPLIDAR A3, on /scan: 360 ranges a turn, 0.2 to 16 m in the driver's Standard mode, within 1 to 2.5 %",
               float(rplidar.HZ), "rays from the lidar's place with its error, behind the driver's tty (rtb/kits/rplidar.py)", "M"),
        Sensor("gps", "gnss", "u-blox ZED-F9P, on /fix and /fix_velocity", float(ublox.HZ),
               "the antenna's place with a receiver's drift and noise for the sky the case gives it, behind the driver's tty "
               "(rtb/kits/ublox.py)", "M"),
        Sensor("wheels", "encoders", "the motors' speeds and turns, on /hunter_status", 50.0, "the body's own, with noise", "V/M"),
    ),
    state=(
        StateField("odom", "hunter_base_node's nav_msgs/Odometry on /odom", "m, rad", 50.0),
        StateField("hunter_status", "hunter_msgs/HunterStatus: the mode, the faults, the battery and the motors", "", 50.0),
    ),
    cameras=(Camera("front", "a RealSense D455 at the front, 5 degrees down, on /camera/camera/color/image_raw (rgb8, 640 x 480, 65 degrees high) "
                    "and its camera_info, with depth aligned to it where the task turns depth on",
                    hr.CAMERA_FOVY_DEG, "base_link", (0.379, 0.0115, 0.1), -5.0, hr.CAMERA_WIDTH, hr.CAMERA_HEIGHT, ev="V/M",
                    hz=hr.CAMERA_HZ, stands=(0.38, 0.40, 5.0)),),
    notes=(
        "hunter_base_node and the SDK under it are AgileX's, unmodified, and so are the lidar's and the receiver's drivers. The chassis they "
        "speak to is RTB's stand-in, on the CAN messages AgileX publishes for the Hunter 2.0: it publishes no source of its controller.",
        "AgileX sells the base with no sensor on it. The camera, the lidar and the receiver are RTB's choice of what owners fit, and where they "
        "sit is RTB's. The camera's node is RTB's, in the place of Intel's realsense2_camera, with its topic names and types; the "
        "infrared, the point cloud and the camera's IMU are not published.",
        "RTB's own figures, where AgileX gives none: how fast it speeds up (1.5 m/s2), brakes (3 m/s2) and steers (1 rad/s), its springs and its "
        "tyres' grip.",
        "Checked in simulation only: this robot has not been compared with a real Hunter SE.",
    ),
    sources=("https://github.com/agilexrobotics/hunter_ros2", "https://github.com/agilexrobotics/ugv_sdk",
             "https://github.com/agilexrobotics/ugv_gazebo_sim", "https://github.com/Slamtec/rplidar_ros",
             "https://github.com/KumarRobotics/ublox"),
)


class Pilot(_Pilot):
    """Drives it as a car: on an arc through each point, backing off one inside its turning circle, through a place
    short of the last to arrive at the yaw asked for, and shuttling to and fro to turn where it stands."""

    VMAX, WMAX = robot("hunter_se").drive.max
    ARRIVE_M, ARRIVE_YAW, PASS_M = 0.2, 0.2, 0.5
    TIGHTEST = 1.7  # a little over the robot's, so that it can correct
    LEAD_M = 2.5
    SHUTTLE_S, SHUTTLE_MPS = 3.0, 0.5

    def reset(self, case, world, obs):
        self.backing = False
        super().reset(case, world, obs)

    def accept(self, cmd):
        if cmd.get("verb") in ("move_to_point", "follow_path") and cmd.get("yaw") is not None:
            *before, last = [cmd] if cmd["verb"] == "move_to_point" else cmd["points"]
            x, y, _ = self._point(last)
            yaw = float(cmd["yaw"])
            lead = x - self.LEAD_M * math.cos(yaw), y - self.LEAD_M * math.sin(yaw)
            cmd = {"verb": "follow_path", "points": [*before, lead, (x, y)]}
        return super().accept(cmd)

    def toward(self, pose, target, dist, last):
        yaw = pose[3]
        dx, dy = target[0] - pose[0] + REAR_M * math.cos(yaw), target[1] - pose[1] + REAR_M * math.sin(yaw)
        ahead, left = math.cos(yaw) * dx + math.sin(yaw) * dy, math.cos(yaw) * dy - math.sin(yaw) * dx
        curve = 2 * left / max(ahead * ahead + left * left, 1e-6)
        most = 1 / self.TIGHTEST
        self.backing = abs(curve) > most * (0.7 if self.backing else 1.0)
        if self.backing:
            return -self.SHUTTLE_MPS, 0.0, 0.0, math.copysign(self.SHUTTLE_MPS * most, left)
        if abs(wrap(math.atan2(left, ahead))) > 1.6:  # behind it: round at full lock
            curve = math.copysign(most, left)
        v = min(self.VMAX, self.WMAX / max(abs(curve), 1e-6), max(0.2, dist) if last else math.inf)
        return v, 0.0, 0.0, v * curve

    def velocity(self, vx, vy, vz, wz):
        if not vx and wz:
            vx = self.SHUTTLE_MPS * (1 if self.t % (2 * self.SHUTTLE_S) < self.SHUTTLE_S else -1)
            wz = math.copysign(self.SHUTTLE_MPS / self.TIGHTEST, wz)
        return [{"verb": "cmd_vel", "linear.x": vx, "angular.z": wz}]


class Kit(MotorBusKit):
    sheet = SHEET
    REALTIME = hr.REALTIME
    STEP_NS = STEP_NS
    DEVICES = hd.__name__
    SEALED = "publish /cmd_vel from your own node"
    KIT_OPTIONS = MotorBusKit.KIT_OPTIONS | {"gps", "lidar"}
    PICTURES_FIXED_SIZE = True
    PICTURES_DEPTH = True
    radius = 0.48
    half_height = 0.25
    root = "base_link"
    feet = ("front_left_wheel", "front_right_wheel", "rear_left_wheel", "rear_right_wheel")

    def __init__(self, options=None):
        super().__init__(options)
        self.gps, self.has_lidar = self.options.get("gps", "field"), self.options.get("lidar", True)
        if self.has_lidar not in (True, False) or not (self.gps is False or self.gps in ublox.SKIES):
            raise ValueError(f"hunter_se: lidar is true or false, and gps is false or one of {', '.join(ublox.SKIES)}")
        self.REALTIME = hr.fitted(self.has_lidar, bool(self.gps))

    def build(self, scene, prefix, pos, yaw):
        child = mujoco.MjSpec.from_file(str(MODEL))
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.robot = Body(model, data, prefix, rng.spawn(1)[0])
        self.lidar_site, self.antenna = model.site(prefix + "rplidar").id, model.site(prefix + "gnss").id
        noise, sky = rng.spawn(2)
        self.lidar = self.gnss = None
        if self.has_lidar:
            seen = rplidar.Seen(model, data, prefix + "rplidar", Floors(self.place),
                                self.robot.mounted)
            self.lidar = rplidar.A3(seen, self.tables.stream(hd.SCAN), self.tables.stream(hd.LIDAR_COMMANDS), noise)
        if self.gps:
            self.gnss = ublox.ZedF9P(self.gps, self.tables.stream(hd.FIXES), self.robot.covered, sky)

    def booted(self, host) -> bool:
        """AgileX's node commands the chassis, the lidar has turned once, and the receiver's driver awaits its fixes."""
        return (self.robot.driven and (self.lidar is None or self.lidar.newest is not None)
                and (self.gnss is None or b"configured successfully" in host.log("gnss")))

    def step_body(self, moment) -> None:
        self.robot.drive()
        if self.lidar is not None:
            self.lidar.measure(moment.t_ns)
        if self.gnss is not None:
            self.gnss.measure(moment.t_ns, self.data.site_xpos[self.antenna].copy(), self.robot.velocity(self.antenna))

    def set_supply(self, fraction: float) -> None:
        self.robot.supply = fraction

    def ring_pictures(self, crossing):
        return raw_pictures(crossing, CAMERA, hr.CAMERA_WIDTH, hr.CAMERA_HEIGHT)

    def on_cmd_vel(self, args, t):
        return self.relayed(drive.line(args["linear.x"], 0.0, args["angular.z"]))

    def senses_index(self):
        return [
            *([{"name": "scan", "kind": "scan", "unit": "mm", "count": rplidar.TURN, "first_deg": 0.0, "step_deg": 360 / rplidar.TURN,
                "clockwise": True, "range_mm": [round(r * 1000) for r in rplidar.RANGE_M], "frame": "the head's own, facing the tail",
                "mount": self.mount(self.lidar_site), "carried_by": "/scan, from rplidar_ros"}] if self.lidar is not None else []),
            *([{"name": "gps", "kind": "figures", "fields": {"fix": "degrees, degrees, m"}, "carried_by": "/fix, from ublox_gps"}]
              if self.gnss is not None else []),
            {"name": "wheels", "kind": "joints", "names": ["rear_right", "rear_left"], "fields": {"position": "rad", "speed": "rad/s"},
             "carried_by": "/hunter_status's actuator_states, and /odom"},
            {"name": "chassis", "kind": "figures", "fields": {"steering": "rad", "pack": "V"}, "carried_by": "/hunter_status"}]

    def senses(self):
        out = {}
        if self.robot.told is not None:
            steering, angle, speed, pack = self.robot.told
            out = {"wheels": {"position": rounded(angle, 3), "speed": rounded(speed, 3)},
                   "chassis": {"steering": round(steering, 4), "pack": round(pack, 2)}}
        if self.lidar is not None and self.lidar.newest is not None and self.in_episode:
            ended, ranges = self.lidar.newest
            out["scan"] = {"t": round((ended - self.anchor_ns) / 1e9, 3), "mm": np.where(np.isfinite(ranges), np.nan_to_num(
                ranges, posinf=0) * 1000, 0).astype(int).tolist()}
        if self.gnss is not None and self.gnss.newest is not None:
            lat, lon, up = self.gnss.newest
            out["gps"] = {"fix": [round(lat, 7), round(lon, 7), round(up, 2)]}
        return out
