"""The Unitree Go2 EDU, driven through Unitree's own services and topics at the address a real Go2 has (wire.py). Every
program behind them is RTB's, the walk included, since Unitree publishes no source (realtime.py). On an unsealed run
RTB's program on the robot (docker/unitree_go2/drive.cpp) calls Unitree's SportClient for each verb. A sealed run has
none, and the verbs are refused."""

from __future__ import annotations

import io

from rtb.kits.base import rounded
from rtb.kits.motor_bus import MotorBusKit
from rtb.kits.picture_ring import Part, Pictures
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.sheet import Arg, Camera, Command, Sensor, Sheet, StateField
from rtb.mujoco.assets import attach, copy_options

from . import bus, realtime as gr

CALLS = ("StandUp", "StandDown", "BalanceStand", "RecoveryStand", "Sit", "RiseSit", "StopMove", "Damp")

SHEET = Sheet(
    id="unitree_go2",
    product="Go2 EDU",
    maker="Unitree",
    category="quadruped robot",
    price="From $1,600; the EDU version, whose network is open to programs, is quoted",
    sold="Unitree's shop and distributors",
    interface="Unitree's DDS services and topics on the robot's own wired network (unitree_sdk2, or ROS 2 with unitree_ros2's "
              "messages): the \"sport\" service moves it. Local",
    body="A 15 kg four-legged robot, 0.70 m long, 0.31 m wide and 0.40 m high standing: three joints a leg, an IMU, a force "
         "sensor under each foot, a wide camera in the head and an L1 lidar under it",
    pose="rt/sportmodestate: position from where it was switched on, by its legs and its IMU, and it drifts",
    capabilities=frozenset({"base.planar"}),
    commands=(
        Command("Move", "velocity", (
            Arg("vx", unit="m/s", lo=-2.5, hi=3.8, default=0.0, doc="forward"),
            Arg("vy", unit="m/s", lo=-1.0, hi=1.0, default=0.0, doc="left"),
            Arg("vyaw", unit="rad/s", lo=-4.0, hi=4.0, default=0.0, doc="counter-clockwise")),
            "Walks at this velocity for a second, and stops unless it is sent again. The ranges are Unitree's; this one "
            "reaches 1.2 m/s ahead, 0.85 back, 0.6 to a side and 2 rad/s."),
        Command("Euler", "action", tuple(Arg(a, unit="rad", lo=-0.75, hi=0.75, default=0.0) for a in ("roll", "pitch", "yaw")),
                "Leans the body over its feet, until StopMove. This one leans to 0.5 rad."),
        Command("sport", "action", (Arg("call", type="str", choices=CALLS),),
                "SportClient's calls with no argument. After StandUp its joints are locked, and it moves only after BalanceStand."),
    ),
    sensors=(
        Sensor("joints", "encoders", "each motor's angle, speed and torque, on rt/lowstate", 500.0, "the body's own, with noise", "V/M"),
        Sensor("imu", "imu", "in the body, on rt/lowstate and rt/sportmodestate", 500.0,
               "the body's own, with noise, a small tilt and a slow drift of heading", "V/M"),
        Sensor("feet", "force", "the force under each foot, on rt/lowstate, in newtons", 500.0, "the contact's own, with noise", "M"),
        Sensor("lidar", "lidar", "an L1 under the head, all round and down: 21,600 points a second, 0.05 to 30 m, on rt/utlidar/cloud "
               "(sensor_msgs PointCloud2, frame utlidar_lidar)", 15.0, "rays from where the robot is at each point's moment", "V/M"),
    ),
    state=(
        StateField("rt/lowstate", "unitree_go LowState_: the 12 motors, the IMU, the feet", "SI", 500.0),
        StateField("rt/sportmodestate", "unitree_go SportModeState_: mode, position, velocity, body height, the feet", "SI", 500.0),
    ),
    cameras=(Camera("front", "a wide camera in the head, looking ahead: \"videohub\"'s GetImageSample returns its newest picture, a JPEG, "
                    "1280 x 720, 90 degrees across", gr.CAMERA_FOVY_DEG, "base", gr.CAMERA_POS, 0.0, gr.CAMERA_WIDTH, gr.CAMERA_HEIGHT,
                    ev="A/M", hz=gr.CAMERA_HZ, stands=(0.33, 0.33, 0.0)),),
    notes=(
        "The interface is Unitree's and every program behind it is RTB's: Unitree publishes no source for the robot's own. How it "
        "walks, how fast, and what it can climb are RTB's controller's: a step or an edge of about 10 cm, up or down, at any "
        "angle, now and then with a fall, and at 16 cm often with one.",
        "Not here: the flips, the dances, the other gaits, Pose and SpeedLevel (the service answers 3203, not implemented), obstacle "
        "avoidance, the map and the voxels, voice, the lights, and the robot_state service.",
        "A call the robot can't do from the state it is in returns 4205. Which code a real one returns isn't published.",
        "The camera's picture is a pinhole's, where the real lens bends straight lines. The lidar's intensity is always 100. "
        "The battery, the temperatures and the gamepad are zeros.",
        "Checked in simulation only: neither the walk nor the sensors have been compared with a real Go2.",
    ),
    sources=("https://github.com/unitreerobotics/unitree_sdk2", "https://github.com/unitreerobotics/unitree_ros2"),
)


class Pilot(_Pilot):
    """Drives the base with `Move`, which holds a second, so each is sent again well within it."""

    VMAX, VY_MAX, WMAX = 0.9, 0.3, 1.5
    ARRIVE_M, ARRIVE_YAW = 0.12, 0.12
    RESEND_S = 0.3

    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        return [{"verb": "Move", "vx": vx, "vy": vy, "vyaw": wz}]

    def halt(self) -> list[dict]:
        return [{"verb": "sport", "call": "StopMove"}]


def jpeg(rgb, views=None) -> tuple[bytes]:
    """As "videohub" returns it. Called on the renderer's thread."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "JPEG", quality=gr.JPEG_QUALITY)
    return (out.getvalue(),)


class Kit(MotorBusKit):
    sheet = SHEET
    KIT_OPTIONS = MotorBusKit.KIT_OPTIONS | {"lidar"}  # False: the lidar gives nothing
    REALTIME = gr.REALTIME
    STEP_NS = bus.PERIOD_NS
    SEALED = "call the robot's own services"
    PICTURES_FIXED_SIZE = True
    radius = 0.36
    half_height = 0.21
    root = "base"
    feet = ("FL_calf", "FR_calf", "RL_calf", "RR_calf")
    camera_housing = ("base",)  # the head, whose shell is around the lens

    def build(self, scene, prefix, pos, yaw):
        child = gr.body()
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.robot = gr.Body(model, data, prefix, rng.spawn(1)[0], lidar=self.options.get("lidar") is not False)

    def booted(self, host) -> bool:
        return self.robot.stands(float(self.data.time))

    def ring_pictures(self, crossing):
        return Pictures(crossing, (Part("front", gr.CAMERA_WIDTH, gr.CAMERA_HEIGHT, gr.CAMERA_WIDTH * gr.CAMERA_HEIGHT * 3, fills=False),), jpeg)

    def _call(self, name: str, *numbers: float) -> dict | None:
        return self.relayed((" ".join([name, *(f"{x:g}" for x in numbers)]) + "\n").encode())

    def on_Move(self, args, t):
        return self._call("Move", args["vx"], args["vy"], args["vyaw"])

    def on_Euler(self, args, t):
        return self._call("Euler", args["roll"], args["pitch"], args["yaw"])

    def on_sport(self, args, t):
        return self._call(args["call"])

    def senses_index(self):
        return [{"name": "imu", "kind": "imu", "fields": {"orientation": "w x y z", "gyro": "rad/s", "accel": "m/s²"},
                 "carried_by": "rt/lowstate's imu_state"},
                {"name": "joints", "kind": "joints", "names": list(bus.MOTORS), "fields": {"position": "rad", "torque": "N·m"},
                 "carried_by": "rt/lowstate's motor_state"},
                {"name": "feet", "kind": "joints", "names": list(bus.LEGS), "fields": {"force": "N"}, "carried_by": "rt/lowstate's foot_force"}]

    def senses(self):
        told = self.robot.told
        if told is None:
            return {}
        quat, gyro, acc, q, _, _, torque, feet = told
        return {"imu": {"orientation": rounded(quat, 4), "gyro": rounded(gyro, 3), "accel": rounded(acc, 2)},
                "joints": {"position": rounded(q, 3), "torque": rounded(torque, 2)}, "feet": {"force": rounded(feet, 1)}}
