"""DroneBlocks' DEXI 3, an indoor drone: PX4 flies it (rtb/mujoco/robots/px4.py's `Px4Quad`), and its Raspberry Pi runs
DroneBlocks' own ROS 2 programs (realtime.py), which a solver meets on the Pi's network (wire.py). On an unsealed run
`flight_command` goes to RTB's program on the Pi (drive.py). A sealed run has none, and the verb is refused."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.tables import Layout
from rtb.kits.base import rounded
from rtb.kits.picture_ring import bgr8, raw_pictures
from rtb.kits.pilot import Arrived
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.ros_camera_feed import CAMERA
from rtb.kits.sheet import Arg, Camera, Command, Sensor, Sheet, StateField
from rtb.mujoco.robots.px4 import Airframe

from . import realtime, uarts
from .game import Quad
from .realtime import HEIGHT, HERE, TRAITS, WIDTH

PX4 = Airframe.model_validate(TRAITS.extra["px4"])
_MOUNT, _HZ = realtime.CAMERA.extra, realtime.CAMERA.hz

# every command px4_offboard_manager.cpp's service takes
_COMMANDS = ("arm", "disarm", "takeoff", "offboard_takeoff", "land", "fly_forward", "fly_backward", "fly_left", "fly_right",
             "fly_up", "fly_down", "yaw_left", "yaw_right", "goto_ned", "hold_ned", "set_velocity_body", "stop_velocity",
             "circle", "start_offboard_heartbeat", "stop_offboard_heartbeat", "start_setpoint_stream", "switch_offboard_mode",
             "switch_hold_mode")
_FLIGHT = ("The service /dexi/flight/command (dexi_interfaces/srv/FlightCommand): arm, disarm, offboard_takeoff, land, fly_*, yaw_*, "
           "goto_ned, hold_ned, set_velocity_body, stop_velocity and the rest, one at a time.")

SHEET = Sheet(
    id="dexi3",
    product="DEXI 3",
    maker="DroneBlocks",
    category="quadrotor for indoors",
    price="On DroneBlocks' shop",
    sold="DroneBlocks",
    interface="ROS 2 Jazzy on the drone's Raspberry Pi: DroneBlocks' flight service and topics (dexi_interfaces), PX4's own "
              "topics (px4_msgs), rosbridge, and MAVLink 2 over UDP. Local",
    body="A quadrotor of 0.42 kg, 0.29 m across, with guarded propellers, an IMU, a barometer, a downward range sensor "
         "with optical flow, and a camera on its nose",
    pose="/fmu/out/vehicle_local_position: north, east and down of where it was switched on, north along its heading then, "
         "from optical flow, so it drifts, and so does its heading, by the gyro alone",
    capabilities=frozenset({"base.flight"}),
    commands=(
        Command("flight_command", "action",
                (Arg("command", type="str", choices=_COMMANDS), Arg("value", default=0.0, doc="metres or degrees"),
                 Arg("north", unit="m or m/s", default=0.0), Arg("east", unit="m or m/s", default=0.0),
                 Arg("down", unit="m or m/s", default=0.0), Arg("yaw", unit="deg or deg/s", default=0.0),
                 Arg("timeout", unit="s", lo=0.0, default=30.0)), _FLIGHT),
    ),
    sensors=(
        Sensor("imu", "imu", "its rates and specific force, on /fmu/out/sensor_combined", 100.0, "the body's own, with noise and a drifting bias",
               "V/M"),
        Sensor("down", "rangefinder", "the height over the floor, on /fmu/out/vehicle_local_position (dist_bottom)", 50.0,
               "a ray, 0.02 to 5 m, with noise", "V/M"),
        Sensor("flow", "optical_flow", "how the floor passes under it, which PX4 takes its velocity from", 50.0,
               "the body's own motion, with noise and a scale error", "V/M"),
    ),
    state=(
        StateField("/fmu/out/vehicle_local_position", "PX4's estimate: position, velocity, heading, height over the floor", "SI", 100.0),
        StateField("/dexi/offboard_manager/status", "DroneBlocks' offboard manager, as JSON: its mode, its target, armed, landed", "", 5.0),
    ),
    cameras=(Camera("front", f"a Raspberry Pi camera with Arducam's IMX708 on the nose, {-_MOUNT['pitch_deg']:g} degrees below level, on "
                    f"/cam0/image_raw (bgra8, {WIDTH} x {HEIGHT}, {_MOUNT['fovy']:g} degrees high), its JPEG on "
                    "/cam0/image_raw/compressed, and /cam0/camera_info",
                    _MOUNT["fovy"], realtime.CAMERA.body, tuple(_MOUNT["pos"]), _MOUNT["pitch_deg"], WIDTH, HEIGHT,
                    ev="V/M", hz=_HZ),),
    notes=(
        "PX4 is v1.16.1 in its simulator's build, with DroneBlocks' published indoor settings. DroneBlocks' own build for this "
        "airframe is v1.16.2, whose estimator can take its height from the range sensor. Here the barometer gives height.",
        "DroneBlocks' start-up runs unmodified, but for the AprilTag detector, which is off, and the LED strip, which is not "
        "here. Its web pages, Node-RED, mavlink2rest and login are not here either.",
        "The camera's tilt is its owner's to set on the real drone. The picture has the lens's field without its distortion, and "
        "camera_info says so.",
        "Its owner's transmitter is on with nobody at it, its mode switch at Position, as DroneBlocks' settings map it. So a drone "
        "whose setpoints stop holds where it is.",
        "The raw pictures are 320 Mbit/s: a computer beside the drone gets the JPEG only. A program on the real drone's own "
        "Raspberry Pi can read them, and none runs there here.",
        "Checked in simulation only: it has not been compared with a real DEXI 3.",
    ),
    sources=("https://github.com/DroneBlocks/dexi_bringup", "https://github.com/DroneBlocks/dexi_offboard",
             "https://github.com/DroneBlocks/dexi-fc-params"),
)


class Pilot(_Pilot):
    """Flies it by DroneBlocks' commands. Their service does one at a time, so nothing is sent while it climbs."""

    FLYER = True
    VMAX, VZ_MAX, WMAX = 0.8, 0.5, 0.8
    ARRIVE_M, ARRIVE_YAW = 0.2, 0.15
    TURN_IN_PLACE = 0.3
    TAKEOFF_M, CLIMB_S = 1.0, 6.0

    def reset(self, case, world, obs):
        self.flying_from: float | None = None  # when the climb is over; None on the ground
        super().reset(case, world, obs)

    def ensure_airborne(self):
        if self.flying_from is not None:
            return []
        self.flying_from = self.t + self.CLIMB_S
        return [_fly("arm"), _fly("offboard_takeoff", value=self.TAKEOFF_M)]

    def drive(self):
        return [] if self.flying_from is not None and self.t < self.flying_from else super().drive()

    def velocity(self, vx, vy, vz, wz):
        return [_fly("set_velocity_body", north=vx, east=-vy, down=-vz, yaw=-math.degrees(wz))]

    def halt(self):
        self.last_sent = None
        return [] if self.flying_from is None else [_fly("stop_velocity")]

    def land_now(self):
        return [] if self.flying_from is None else [_fly("land", timeout=60.0)]

    def landing(self):
        if self.truth.robot(self.entity, "motors_stopped", False):
            self.flying_from = None
            self.goal = Arrived(self.goal.verb)
        return []


def _fly(command: str, **args) -> dict:
    return {"verb": "flight_command", "command": command, **args}


class Kit(RealtimeKit):
    ATTACHMENTS = Quad.ATTACHMENTS
    sheet = SHEET
    REALTIME = realtime.REALTIME
    DEVICES = "rtb.robots.dexi3.devices"
    SEALED = "call /dexi/flight/command"
    PICTURES_FIXED_SIZE = True
    radius, half_height, root = TRAITS.footprint_radius_m, TRAITS.height_m / 2, TRAITS.root_body
    uarts = None

    def __init__(self, options=None):
        super().__init__(options)
        self.quad = Quad(HERE, options)

    def build(self, scene, prefix, pos, yaw):
        self.quad.build(scene, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        quad = self.quad
        quad.world, quad.unit, quad.entity, quad.step_divider = self.world, self.unit, self.entity, self.step_divider
        quad.noise_stream, quad.imu_bias_drift = self.noise_stream, self.imu_bias_drift
        quad.sensor_geometry = getattr(self, "sensor_geometry", quad.sensor_geometry)  # the scene's, in a plant
        quad.bind(model, data, prefix, rng)

    def layout(self):
        return Layout()

    def devices_config(self, seed):
        pi = PX4.companion
        return {"folder": str(self.uarts.folder), "bauds": {uarts.MAVLINK: pi.mavlink_baud, uarts.DDS: pi.dds_baud}}

    def meet(self, case, seed):
        self.uarts = self.quad.link = uarts.Uarts()
        super().meet(case, seed)
        self.quad.sample_sensors(0.0)
        self.quad.start(case, seed)  # PX4, up by itself before the Pi has power
        self.uarts.met()

    def booted(self, host) -> bool:
        return self.steps % 100 == 0 and all(said in host.log("dexi") for said in realtime.UP)

    def step_body(self, moment) -> None:
        t = self.steps * self.quad.control_dt  # PX4's clock and its sensors' run on from power-on, through the episode's 0
        self.quad.sample_sensors(t)
        self.quad.control(t)

    def motors_stopped(self):
        return self.quad.motors_stopped()

    def facts(self):
        return self.quad.facts()

    def ring_pictures(self, crossing):
        return raw_pictures(crossing, CAMERA, WIDTH, HEIGHT, bgr8)

    def on_flight_command(self, args, t):
        return self.relayed(json.dumps(args).encode() + b"\n")

    def senses_index(self):
        return [{"name": "imu", "kind": "imu", "fields": {"gyro": "rad/s", "accel": "m/s²"}, "carried_by": "/fmu/out/sensor_combined"},
                {"name": "down", "kind": "range", "fields": {"range": "m"}, "carried_by": "/fmu/out/vehicle_local_position's dist_bottom"}]

    def senses(self):
        got = self.quad.samples
        if "imu" not in got or "proximity" not in got:
            return {}
        imu, down = got["imu"].value, got["proximity"].value[0]
        return {"imu": {"gyro": rounded(imu["angular_velocity"], 3), "accel": rounded(imu["linear_acceleration"], 2)},
                "down": {"range": round(down["range_m"], 3) if down["hit"] else None}}

    def own_report(self) -> dict:
        px4 = self.quad.report()["host"]
        return {**super().own_report(), "px4": {"firmware": px4["firmware"], "ticks": px4["ticks"], "off": px4["off"],
                                                "serial_bytes_lost": self.uarts.lost if self.uarts else 0}}

    def save(self, out_dir) -> None:
        super().save(out_dir)
        self.quad.save(Path(out_dir))

    def close(self) -> None:
        self.quad.close()
        if self.uarts is not None:
            self.uarts.close()
        super().close()
