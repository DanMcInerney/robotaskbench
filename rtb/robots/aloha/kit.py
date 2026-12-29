"""ALOHA 2, stationary (Google DeepMind and Stanford's design; Trossen Robotics' Interbotix arms and software): two
ViperX 300 S arms facing each other over a table, four cameras, and the PC they are plugged into, which runs
Interbotix's and ALOHA's own software (realtime.py). RTB's are the servos (arms.py) and the cameras (camera.py)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.realtime.relay import JsonLines
from rtb.kits.arm_pilot import ArmPilot, Reach, Refused, point, shuts, way
from rtb.kits.pilot import Arrived, Idle
from rtb.kits.picture_ring import Pictures, rgb8
from rtb.kits.sheet import Arg, Camera, Command, Sensor, Sheet, StateField
from rtb.mujoco.assets import attach, copy_options

from . import arms, camera, realtime
from . import devices as dev
from .arms import JOINTS, SIDES
from .kinematics import Arm, aim

NAMES = tuple(f"{side}_{name}" for side in SIDES for name in (*JOINTS, "gripper"))  # ALOHA's action and its qpos, in order
_WORDS = {"cam_high": "1.02 m over the table and 0.30 m from its middle toward the near edge, looking 65 degrees down at it",
          "cam_low": "at the table's near edge, 0.38 m from its middle and 3 cm over its top, looking across it 5 degrees up",
          "cam_left_wrist": "on the left arm's wrist, looking past its fingers",
          "cam_right_wrist": "on the right arm's wrist, looking past its fingers"}
_SIZE = f"{camera.WIDTH} x {camera.HEIGHT}"


def _camera(name: str) -> Camera:
    own = dict(link=arms.LENS) if name == camera.NAMES[0] else dict(link=arms.ROOT, model_camera=name)
    return Camera(name, f"Intel RealSense D405, colour, {_SIZE} at 60 pictures a second in ALOHA's settings; {_WORDS[name]}",
                  camera.FOVY_DEG, pos=(0.0, 0.0, 0.0), width=camera.WIDTH, height=camera.HEIGHT, ev="V/M",
                  latency_s=0.07, hz=camera.HZ, **own)


SHEET = Sheet(
    id="aloha",
    product="ALOHA 2, stationary",
    maker="Google DeepMind and Stanford University (open design); Trossen Robotics (Interbotix arms and software)",
    category="two-armed tabletop workstation with parallel grippers and four cameras",
    price="under $20,000 in parts for the first ALOHA (its paper, A)",
    sold="Built from its published parts list, or as a kit from Trossen Robotics (A)",
    interface="ROS 2 Jazzy on the PC the arms are plugged into: Interbotix's xs_sdk driver for each arm, its Python API "
              "(interbotix_xs_modules) and ALOHA's own package (aloha), whose action is each arm's six joint angles in radians "
              "and its gripper from 0 shut to 1 open",
    body="Two ViperX 300 S arms, six joints and a gripper each, 0.94 m apart, facing each other over a table: DYNAMIXEL "
         "XM540-W270 servos, two each at the shoulder and the elbow, and XM430-W350 at the wrist's rotation and the gripper. "
         "Bolted down. 8.5 kg together",
    pose="None: the arms are where they are bolted, and the servos report the joints' angles",
    capabilities=frozenset({"arm", "gripper"}),
    commands=(
        Command("send_action", "joint", tuple(
            Arg(name, unit="" if name.endswith("gripper") else "rad", default=None,
                doc="0 shut, 1 open" if name.endswith("gripper") else "") for name in NAMES),
                "ALOHA's action, as its RealEnv sends one: absolute angles for each arm's six joints and its gripper. What is "
                "left out keeps its last target. Interbotix's API refuses an arm's six together if one is past its limits. A "
                "joint goes to its target at once, at full speed: ALOHA sends a new one 50 times a second."),
    ),
    sensors=(
        *(Sensor(name, "camera", f"Intel RealSense D405 {_WORDS[name]}: colour, {_SIZE} at 60 pictures a second, no depth, in "
                 "ALOHA's settings", 60.0, f"drawn {camera.HZ:g} times a second through a pinhole lens, {camera.FOVY_DEG:g} "
                 "degrees across its rows", "V/M") for name in camera.NAMES),
        Sensor("servos", "encoders", "each servo's position (12 bits a turn), speed and current, 100 times a second, on the "
               "arm's joint_states", 100.0, "the same registers on an emulated bus, the servo's own physics behind them", "V/M"),
    ),
    state=(StateField("<side>_<joint>", "each arm's waist, shoulder, elbow, forearm_roll, wrist_angle and wrist_rotate", "rad"),
           StateField("<side>_gripper", "0 shut, 1 open")),
    cameras=tuple(_camera(name) for name in camera.NAMES),
    notes=(
        "Interbotix's drivers, its Python API and ALOHA's launch file and scripts run on the arms' PC, unmodified. The launch "
        "file is started for you. RTB's are the servos behind the buses, the arms' physics and the cameras' pictures.",
        "The arms start folded, their torque on, holding.",
        "A servo that is overloaded for about a second turns its torque off and stays off until it is rebooted, as a real one "
        "does. The shoulder and the elbow sag a few hundredths of a radian under the arm's weight: Interbotix's settings give "
        "the servos no integral gain.",
        "The leader arms are there on their buses, folded and still: nobody moves them, and the world shows none.",
        "The cameras' frame isn't drawn, and nothing of it is in the arms' way.",
    ),
    sources=("https://github.com/Interbotix/aloha", "https://github.com/Interbotix/interbotix_ros_manipulators",
             "https://github.com/Interbotix/interbotix_ros_core", "https://aloha-2.github.io",
             "https://github.com/google-deepmind/mujoco_menagerie/tree/main/aloha"),
)


class Kit(JsonLines, RealtimeKit):
    sheet = SHEET
    REALTIME = realtime.REALTIME
    DEVICES = "rtb.robots.aloha.devices"
    SEALED = "a sealed solver runs ALOHA's and Interbotix's own programs on the arms' PC"
    PICTURES_FIXED_SIZE = True
    PICTURES_RAW = True  # four cameras' JPEGs in the record would make the world late: five a second are kept
    root = arms.ROOT
    hands = ("gripper_base", "left_finger_link", "right_finger_link")
    fixed = True
    radius = 0.6  # the two arms' bases about the table's middle

    def build(self, scene, prefix, pos, yaw):
        child = arms.body()
        copy_options(child, scene, noslip_iterations=3)  # the model's own, plus noslip for grasps
        attach(scene, child, prefix, pos, yaw)

    @staticmethod
    def reaching(mount, yaw: float):
        """Whether either arm gets its fingers to a point, down and turned to a heading."""
        arms = [Arm(side, mount, yaw) for side in SIDES]
        return lambda p, heading: any(arm.solve(p, aim(heading), np.zeros(6)) is not None for arm in arms)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.followers = arms.Followers(model, data, prefix, self.tables.registers, rng, self.control_dt)
        self.followers.place(*arms.limp())  # as its owner left it, the torque off
        for arm in (f"leader_{side}" for side in SIDES):
            arms.leader(lambda i, arm=arm: self.tables.registers(arms.register_file(arm, i)))
        self._hands = {side: model.site(f"{prefix}{side}/gripper").id for side in SIDES}

    def set_down(self) -> None:
        self.followers.step()  # the encoders read once, before the buses are powered

    def booted(self, host) -> bool:
        """Every arm's driver is in its loop and, on an unsealed run, the relay has set the followers up."""
        return (all(self.tables.sample(dev.bus_sample(arm)).read()[1] for arm in realtime.BUSES)
                and (not self.options.get("relay") or bool(self.observe_state())))

    def ring_pictures(self, crossing):
        one = rgb8(camera.WIDTH, camera.HEIGHT)
        return Pictures(crossing, camera.PARTS, lambda rgb, views: tuple(
            one(picture)[0] for picture in (rgb, *(views[name] for name in camera.NAMES[1:]))))

    def set_supply(self, fraction: float) -> None:
        self.followers.volts = arms.VOLTS * fraction

    def step_body(self, moment) -> None:
        self.followers.step()

    def senses_index(self):
        return [{"name": "servos", "kind": "joints", "names": list(NAMES), "fields": {"position": "rad"},
                 "carried_by": "Present Position: the servos' registers, which Interbotix's driver reads"}]

    def senses(self):
        return {"servos": {"position": [round(q, 5) for side in SIDES for q in self.followers.present(side)]}}

    def own_report(self):
        return {**super().own_report(), "bus_packets": {arm: self.tables.sample(dev.bus_sample(arm)).read()[0]
                                                        for arm in realtime.BUSES}}

    def hand(self, side: str) -> np.ndarray:
        return self.data.site_xpos[self._hands[side]].copy()

    def hand_pos(self):
        return self.hand("left")

    def facts(self) -> dict:
        """Both hands: either one's motion is the robot's own."""
        return {"hands": {side: self.hand(side) for side in SIDES}}

    def joints(self, side: str) -> np.ndarray:
        n = len(arms.MASTERS)
        first = SIDES.index(side) * n
        return np.array([self.data.qpos[at] for at, *_ in self.followers.joints[first:first + n - 1]])


@dataclass(frozen=True)
class Moving:
    """One arm's move or both's, by the side."""

    moves: dict[str, Reach]
    verb: ClassVar[str] = "move_hand_to"
    arrived: ClassVar[bool] = False


class Pilot(ArmPilot):
    """Drives ALOHA with `send_action`, from the arms' own kinematics (privileged). `arm` is `left` unless given:
    - `move_hand_to {arm?, x, y, z, heading?, tilt?, roll?, line?}`: that hand to a world point, straight down unless
      tilted up (degrees) toward `heading` (radians, away from the arm's base unless given), closing across it unless
      rolled (degrees). `line` keeps to a straight line. The other arm's move goes on meanwhile
    - `grip {arm?, close, width?}`: shut, or open `width` metres (all the way unless given)
    - `stop`, `hold`: the arms held where they are

    Each target then leads by what the joint still misses (`KI`): the servos hold an arm's weight with an error."""

    PERIOD_S = 0.02
    HAND_V = 0.3
    ARRIVE_M = 0.01
    KI, LEAD_MAX = 2.0, 0.15

    def reset(self, case, world, obs):
        self.entity = case.robot.entity
        kit = self.kit
        yaw = 2.0 * math.atan2(kit.view.quat()[3], kit.view.quat()[0])
        self.ik = {side: Arm(side, kit.view.pos(), yaw) for side in SIDES}
        self.goal_q = {side: kit.joints(side) for side in SIDES}
        self.lead = {side: np.zeros(len(JOINTS)) for side in SIDES}
        self.opening = dict.fromkeys(SIDES, 0.0)
        self.next_t = -math.inf
        super().reset(case, world, obs)

    def inner_sensors(self):
        return {"hands": {side: self.kit.hand(side).tolist() for side in SIDES}}

    def accept(self, cmd):
        verb = cmd.get("verb")
        if verb in ("stop", "hold"):
            self._stay()
        if verb == "send_action":  # the kit's own: the pilot's targets are then these
            for side in SIDES:
                self.goal_q[side] = np.array([float(q if (given := cmd.get(f"{side}_{name}")) is None else given)
                                              for name, q in zip(JOINTS, self.goal_q[side])])
                self.lead[side][:] = 0.0
                if (given := cmd.get(f"{side}_gripper")) is not None:
                    self.opening[side] = float(given)
        return super().accept(cmd)

    def arm(self, cmd):
        side = cmd.get("arm") or "left"
        if side not in SIDES:
            raise ValueError(f"ALOHA's arms are {' and '.join(SIDES)}, not {side!r}")
        if cmd["verb"] == "grip":
            most = arms.FINGER_OPEN - arms.FINGER_SHUT
            self.opening[side] = 0.0 if shuts(cmd) else min(1.0, float(cmd.get("width", 2 * most)) / (2 * most))
            return [self._action()]
        p, ik, here = point(cmd), self.ik[side], self.kit.hand(side)
        away = p - ik.base
        frame = aim(float(cmd.get("heading", math.atan2(away[1], away[0]))), math.radians(float(cmd.get("tilt", 0.0))),
                    math.radians(float(cmd.get("roll", 0.0))))
        qs = way(lambda at, q: ik.solve(at, frame, q), self.goal_q[side], here, p, bool(cmd.get("line")))
        if qs is None:
            self.goal = Refused("move_hand_to")
            return []
        others = self.goal.moves if isinstance(self.goal, Moving) else {}
        self.goal = Moving({**others, side: self.reach("move_hand_to", qs, p, float(np.linalg.norm(p - here)))})
        return []

    def drive(self):
        if self.t < self.next_t:
            return []
        self.next_t = self.t + self.PERIOD_S - 1e-6
        if isinstance(self.goal, Moving):
            there = True
            for side, move in self.goal.moves.items():
                s, _, self.goal_q[side], _ = move.at(self.t)
                there = there and s >= 1.0 and float(np.linalg.norm(self.kit.hand(side) - move.p)) < self.ARRIVE_M
            if there:
                self.goal = Arrived(self.goal.verb)
        if isinstance(self.goal, Idle):
            return []  # nothing asked yet: the arms hold as the drivers left them
        for side in SIDES:
            missed = self.goal_q[side] - self.kit.joints(side)
            self.lead[side] = np.clip(self.lead[side] + self.KI * self.PERIOD_S * missed, -self.LEAD_MAX, self.LEAD_MAX)
        return [self._action()]

    def _action(self) -> dict:
        out = {"verb": "send_action"}
        for side in SIDES:
            q = np.clip(self.goal_q[side] + self.lead[side], self.ik[side].lo, self.ik[side].hi)
            out.update({f"{side}_{name}": round(float(v), 5) for name, v in zip(JOINTS, q)})
            out[f"{side}_gripper"] = round(self.opening[side], 4)
        return out

    def _stay(self) -> None:
        for side in SIDES:
            self.goal_q[side] = self.kit.joints(side)
            self.lead[side][:] = 0.0

    def halt(self):
        self._stay()
        return []
