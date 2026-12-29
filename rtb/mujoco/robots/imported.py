"""Any robot from its folder, a model and a `traits.yaml`, with no code of its own: one way to move (drives.py), an arm
for each manipulator (arms.py) and a class for each sensor (senses.py), which this class runs before every physics step.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, NamedTuple

import mujoco
import numpy as np

from ...core.rng import rng_stream
from ...core.schedule import Slots
from ...robots.traits import RobotTraits, traits_for
from ..assets import OPTION_FIELDS, attach, copy_options, menagerie_spec
from ..body import SensorGeometry
from ...render.optics import camera_matrix, imported_views
from ..geoms import lowest
from .arms import Arm
from .base import Robot
from .drives import DRIVES, GoTo, Hold, Land, Raw, Speed, Steer, bearing
from .motors import Motor, Parts
from .senses import SENSES, Rays, SensorSample, rounded

# how a model file names what a robot grips with and what it stands or rolls on
HANDS = ("gripper", "jaw", "finger", "rubber_tip", "hand_thumb", "hand_index", "hand_middle", "hand_ring", "hand_pinky", "end_link")
FEET = ("wheel", "tire", "tyre", "foot", "ankle_roll", "ankle_left", "ankle_right")
MOVES = ("move_to_point", "follow_path", "rotate", "move_by_speed", "drive_ackermann")
VERBS = (*MOVES, "stop", "hold", "land", "move_hand_to", "grip", "set_joints", "set_actuators")


class Touch(NamedTuple):
    """Something outside the robot touches it: the contact's number, its axes (a row each, the normal first), where it
    is, and 1 where MuJoCo gives its force as on the robot, -1 where as on the other."""

    id: int
    frame: np.ndarray
    pos: np.ndarray
    sign: int


class ImportedRobot(Robot):
    stands = ""  # why it only stands, where it has legs and nothing that walks it

    def __init__(self, package: str | Path | RobotTraits, options: dict | None = None):
        super().__init__(options)
        self.traits = traits = package if isinstance(package, RobotTraits) else traits_for(Path(package).resolve())
        self.folder = None if isinstance(package, RobotTraits) else Path(package).resolve()
        self.name, self.root, self.fixed = traits.name, traits.root_body, traits.fixed_base
        self.radius, self.half_height = traits.footprint_radius_m, traits.height_m / 2
        self.capabilities = traits.capabilities()
        self.sensor_geometry = SensorGeometry()  # its own, replaced by the scene's when it is part of a plant
        self.camera_mount, *self.more_cameras = imported_views(traits, {"camera": True})
        if traits.locomotion.kind == "legged":
            self.stands = "RTB has no walk for this robot, which only stands: move its joints yourself"

    def build(self, scene: mujoco.MjSpec, prefix: str, pos, yaw: float) -> None:
        traits = self.traits
        child = menagerie_spec(traits.menagerie_model, traits.menagerie_entry) if traits.menagerie_model else \
            mujoco.MjSpec.from_file(str(self.folder / (traits.model_file or "model.xml")))
        for key in list(child.keys):  # `attach` would leave them pending, with a warning
            child.delete(key)
        self.hands, self.feet = (tuple({b.name for b in child.bodies if any(word in part.lower() for part in (b.name, *(g.name for g in b.geoms)) for word in words)})
                                 for words in (HANDS, FEET))
        self.hand_material = traits.contact_materials.get("jaw", self.hand_material)
        self.foot_material = traits.contact_materials.get("wheel", self.foot_material)
        if not self.fixed:  # Menagerie's arms float free of their weight, which a moving base has to carry
            for body in child.bodies:
                body.gravcomp = 0.0
        step = min(scene.option.timestep, traits.timestep_s)
        if len(scene.worldbody.bodies):  # others are there already: one <option> for all
            if child.option.integrator in (mujoco.mjtIntegrator.mjINT_IMPLICIT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
                scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            scene.option.timestep = step
            for name in OPTION_FIELDS:
                setattr(child.option, name, getattr(scene.option, name))
        else:
            copy_options(child, scene, timestep=step)
        attach(scene, child, prefix, (*pos[:2], pos[2] + (0.0 if self.fixed else self._stands_at(child))), yaw)

    def _stands_at(self, child: mujoco.MjSpec) -> float:
        """How far its model has to be lifted for it to stand on the floor."""
        model = child.compile()
        data = mujoco.MjData(model)
        for joint, place in self.traits.default_qpos.items():
            data.joint(joint).qpos = place
        mujoco.mj_forward(model, data)
        solid = np.flatnonzero(model.geom_contype)
        return 0.002 - lowest(model, data, solid) if len(solid) else 0.0

    def bind(self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str, rng: np.random.Generator) -> None:
        super().bind(model, data, prefix, rng)
        self.prefix, self.parts = prefix, Parts(model, data, prefix)
        for joint, place in self.traits.default_qpos.items():
            data.qpos[self.parts.places[joint]] = place
        mujoco.mj_forward(model, data)
        self.mass = float(model.body_mass[list(self.view.bodies)].sum())
        self.thinking = mujoco.MjData(model) if self.traits.manipulators else None  # where an arm tries its joints out
        self.arms = {trait.name: Arm(self, trait) for trait in self.traits.manipulators}
        self.drive = self.make_drive()
        moved = {motor for arm in self.arms.values() for motor in arm.fingers} | set(self.drive.motors)
        self.held: dict[Motor, float] = {m: m.at for m in self.parts.motors.values() if m.joints and m not in moved}
        self.at_first = dict(self.held)
        self.order = Hold()
        self.rays, seed = Rays(self), int(rng.bit_generator.random_raw())
        self.samples: dict[str, SensorSample] = {}
        self.sensors = {kind: (sense := made(self, cfg, rng_stream(seed, kind)), Slots(sense.hz)) for kind, made in SENSES.items()
                        if (cfg := {} if kind == "odometry" else self.sensor_cfg(kind)) is not None}
        self.control(0.0)  # its servos where they are, before anything looks

    def make_drive(self):
        return DRIVES[self.traits.locomotion.kind](self)

    def angular_controls(self):
        if any("_backlash" in joint for joint in self.parts.joints):
            return  # its model has the play already
        m = self.model
        for motor in self.parts.motors.values():
            if (motor.servo and motor.joint is not None and m.jnt_type[motor.joint] == mujoco.mjtJoint.mjJNT_HINGE
                    and motor.gear == 1 and m.actuator_gainprm[motor.id, 0] == -m.actuator_biasprm[motor.id, 1]):
                yield motor.id

    def at_pace(self, pace: float) -> None:
        """Take every way it is sent at this share of its speeds."""
        loc = self.traits.locomotion
        slower = {key: pace * getattr(loc, key) for key in ("max_speed_mps", "max_yaw_rate_rad_s", "max_climb_mps")}
        self.traits = self.traits.model_copy(update={"locomotion": loc.model_copy(update=slower)})

    def refuse(self, cmd: dict, capabilities: set[str]) -> str | None:
        verb, why = cmd.get("verb"), None
        if verb not in VERBS:
            why = f"unknown verb {verb!r}: it takes {', '.join(VERBS)}"
        elif verb in MOVES and "base.planar" not in capabilities:
            why = "it is bolted down"
        elif verb in MOVES and self.stands:
            why = self.stands
        elif verb == "land" and "base.flight" not in capabilities:
            why = "it does not fly"
        elif verb == "move_hand_to" and "arm.ee" not in capabilities:
            why = "it has no arm"
        elif cmd.get("arm") is not None and cmd["arm"] not in self.arms:
            why = f"no arm {cmd['arm']!r}: it has {', '.join(self.arms)}"
        return why and f"{self.name}: {why}"

    def command(self, cmd: dict, t: float) -> dict:
        verb = cmd["verb"]
        number = lambda key, other=0.0: other if cmd.get(key) is None else float(cmd[key])
        until = t + number("ttl_s", 1.0)
        arm = self.arms.get(cmd.get("arm") or next(iter(self.arms), None))
        if verb in ("stop", "hold"):
            self.order = Hold()
        elif verb == "land":
            self.order = Land()
        elif verb == "rotate":
            self.order = GoTo((self.point(self.view.pos()),), number("yaw"))
        elif verb in ("move_to_point", "follow_path"):
            points = cmd["points"] if verb == "follow_path" else [[cmd["x"], cmd["y"], *([cmd["z"]] if cmd.get("z") is not None else [])]]
            self.order = GoTo(tuple(map(self.point, points)), number("yaw", None), cmd.get("frame") == "odometry")
        elif verb == "move_by_speed":
            self.order = Speed(number("vx"), number("vy"), number("vz"), number("yaw_rate"), until)
        elif verb == "drive_ackermann":
            self.order = Steer(number("speed"), number("steer"), until)
        elif verb == "move_hand_to":
            along = cmd.get("approach")
            arm.reach([number("x"), number("y"), number("z")], along if along == "free" or along is None else np.array(along, dtype=float))
            for motor in arm.motors:
                self.held.pop(motor, None)
        elif verb == "grip" and arm is not None:
            arm.closed = min(max(number("amount", float(cmd.get("close", True))), 0.0), 1.0)
            for motor in arm.fingers:
                self.held.pop(motor, None)
        elif verb == "set_joints":
            self._hold({str(name): float(place) for name, place in (cmd.get("joints") or {}).items()})
        elif verb == "set_actuators":
            values = cmd.get("values") or {}
            for name, value in (values if isinstance(values, dict) else dict(zip(self.parts.motors, values))).items():
                if name in self.parts.motors:
                    self.data.ctrl[self.parts.motors[name].id] = value
            self.order = Raw()
        return {"ok": True}

    def point(self, xyz) -> tuple[float, float, float]:
        """A point as given: on the floor or, for a flyer, at its cruising height where no height was given."""
        x, y, *z = map(float, xyz)
        return x, y, z[0] if z else (self.traits.locomotion.cruise_z_m or 0.8) if self.drive.flies else 0.0

    def _hold(self, told: dict[str, float]) -> None:
        """Hold these joints, or motors, here. One motor may move several joints: those not named stay as they are."""
        ids = {self.parts.joints[name]: place for name, place in told.items() if name in self.parts.joints}
        q, adr = self.data.qpos, self.model.jnt_qposadr
        for motor in self.parts.motors.values():
            if motor.name in told:
                self.held[motor] = told[motor.name]
            elif motor.joints.keys() & ids:
                self.held[motor] = sum(by * ids.get(j, q[adr[j]]) for j, by in motor.joints.items())
        for arm in self.arms.values():
            if any(motor in self.held for motor in arm.motors):
                arm.goal = None

    def control(self, t: float) -> None:
        self.data.xfrc_applied[self.view.root] = 0.0
        if isinstance(self.order, Raw):
            self.drive.aloft = self.drive.flies
            return
        if isinstance(self.order, GoTo) and len(self.order.points) > 1 and bearing(self, self.order)[0] < 2 * self.drive.near:
            self.order = GoTo(self.order.points[1:], self.order.yaw, self.order.reckoned)
        self.drive.step(self, self.order, t)
        for arm in self.arms.values():
            arm.step(self, t)
        for motor, place in self.held.items():
            motor.to(place)

    def goal(self, order: GoTo) -> tuple[np.ndarray, float | None]:
        """Where it is going, and the yaw it is to end on. A goal in its own odometry is off by as much as that is."""
        goal = np.array(order.points[0])
        if not order.reckoned or "odometry" not in self.samples:
            return goal, order.yaw
        reading, (pos, yaw) = self.samples["odometry"].value, self.truly
        off = yaw - reading["yaw"]
        x, y, z = goal - reading["position"]
        c, s = math.cos(off), math.sin(off)
        return pos + [c * x - s * y, s * x + c * y, z], None if order.yaw is None else order.yaw + off

    def sample_sensors(self, t: float, *, reset: bool = False) -> None:
        for sense, slots in self.sensors.values():
            if reset:
                slots.n, sense.last = 0, None
            if slots.due(t):
                slots.take(t)
                self.samples[sense.name] = SensorSample(t, sense.take(self, t))
                if sense.name == "odometry":
                    self.truly = self.view.pos(), self.view.yaw()

    def sensor_cfg(self, kind: str) -> dict[str, Any] | None:
        return self.traits.sensor_cfg(kind, self.options)

    def touching(self, bodies):
        contacts = self.data.contact
        for i, (one, other) in enumerate(self.model.geom_bodyid[contacts.geom[:self.data.ncon]].tolist()):
            if (one in bodies and other not in self.view.bodies) or (other in bodies and one not in self.view.bodies):
                yield Touch(i, contacts.frame[i].reshape(3, 3), contacts.pos[i], 1 if other in bodies else -1)

    def hand_pos(self) -> np.ndarray | None:
        return next((arm.at(self.data) for arm in self.arms.values()), None)

    def motors_stopped(self) -> bool | None:
        return not self.drive.aloft if self.drive.flies else None

    def controlled(self) -> bool:
        """Whether anything it was told to do can explain its moving."""
        return (self.drive.aloft or self.held != self.at_first or self.order.moves(self.data.time)
                or any(arm.goal is not None or arm.closed for arm in self.arms.values()))

    def facts(self) -> dict:
        return {"controlled": self.controlled(), "locomotion": self.traits.locomotion.kind,
                "joints": {name: float(self.data.qpos[at]) for name, at in self.parts.places.items()}, **self._hands()}

    def _hands(self) -> dict:
        return {"hands": {name: rounded(arm.at(self.data)) for name, arm in self.arms.items()}} if len(self.arms) > 1 else {}

    def observe(self) -> dict:
        d, parts, there = self.data, self.parts, False
        if isinstance(self.order, GoTo) and len(self.order.points) == 1:
            far, _, turn = bearing(self, self.order)
            there = far < self.drive.near and (turn is None or not self.drive.pivots or abs(turn) < 0.1)
        said = {"pose": np.array([*self.view.pos(), self.view.yaw()]), "velocity": rounded(self.view.lin_vel()),
                "angular_velocity": rounded(self.view.ang_vel()), "active": self.order.verb, "arrived": there,
                "joints": {name: round(float(d.qpos[at]), 5) for name, at in parts.places.items()},
                "joint_vel": {name: round(float(d.qvel[at]), 5) for name, at in parts.speeds.items()}, **self._hands(),
                **copy.deepcopy({name: sample.value for name, sample in self.samples.items() if name != "lidar"})}
        if self.arms:
            said["hand"] = rounded(self.hand_pos())
        if scan := self.samples.get("lidar"):
            ranges, _, _ = scan.value
            said["scan"] = {"t": scan.t, "first_deg": 0.0, "step_deg": 360.0 / len(ranges), "clockwise": False,
                            "mm": [round(r * 1000) if math.isfinite(r) else 0 for r in ranges]}
        return said

    def camera_config(self, option) -> dict | None:
        views = imported_views(self.traits, {**self.options, "camera": option})
        return {k: v for k, v in views[0].items() if k not in ("name", "body")} if views else None

    def camera_body(self) -> int:
        return self.model.body(self.prefix + self.camera_mount["body"]).id

    def camera_views(self) -> list[dict]:
        return [{key: camera[key] for key in ("name", "width", "height", "fovy")} for camera in self.more_cameras]

    def view_poses(self, upright: bool = False, *, data=None) -> list[list[float]]:
        d, poses = self.data if data is None else data, []
        for camera in self.more_cameras:
            body = d.body(self.prefix + camera["body"])
            poses.append(list(camera_matrix(body.xpos, body.xmat.reshape(3, 3), camera["pos"], math.radians(camera["pitch_deg"]), math.radians(camera["yaw_deg"]))))
        return poses

    def optical_mounts(self, data, poses) -> dict[str, tuple[list, list]]:
        """ROS's optical frames in base_link when a picture is taken: a wrist's camera moves."""
        names = ["camera_link", *(f"camera_{camera['name']}_link" for camera in self.more_cameras)]
        return {name: self._mount(data, pose[:3], np.reshape(pose[3:], (3, 3)) * [1, -1, -1])  # ROS's looks along z, y down
                for name, pose in zip(names, poses, strict=True)}

    def sensor_mounts(self) -> dict[str, tuple[list, list]]:
        """The IMU's and the LiDAR's frames in base_link."""
        d, mounts = self.data, {}
        for kind, frame in (("imu", "imu_link"), ("lidar", "base_scan")):
            if kind in self.sensors:
                sense = self.sensors[kind][0]
                turn = d.xmat[sense.body].reshape(3, 3)
                mounts[frame] = self._mount(d, d.xpos[sense.body] + turn @ sense.at, turn)
        return mounts

    def _mount(self, data, place, turn) -> tuple[list, list]:
        """A place and a rotation in the world as the base sees them, the rotation a quaternion, w first."""
        root, quat = self.view.root, np.empty(4)
        base = data.xmat[root].reshape(3, 3).T
        mujoco.mju_mat2Quat(quat, (base @ turn).ravel())
        return (base @ (np.asarray(place) - data.xpos[root])).tolist(), quat.tolist()
