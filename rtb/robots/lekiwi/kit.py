"""LeKiwi (Hugging Face LeRobot): an SO-101 arm on a three-omniwheel base, driven by LeRobot 0.6.1's own host
(`lekiwi_host`), unmodified, on the robot's computer (realtime.py).

This kit is what lies below the host: the body, the nine servos' presents and goals in the tables, over which the
devices process answers the bus, and the cameras' pictures. RTB's relay sends `send_action` in unsealed runs, a sealed
solver's own LeKiwiClient otherwise.

The base (`_step_base`): each servo drives a wheel's shaft, and the tire's shear loads the shaft and pushes the chassis
at floor height. Three frictionless skids give the wheels' normal loads. Assumed: a still floor, the rollers' average,
and the servo's figures from the arm's BAM fit (7.4 V, 345:1), which didn't measure velocity mode or tire grip."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from rtb.core.materials import contact_pair, rolling_resistance
from rtb.kits.arm_pilot import ArmPilot, Reach, Refused, point, way
from rtb.kits.base import body_twist
from rtb.kits.picture_ring import Pictures
from rtb.kits.pilot import Arrived
from rtb.kits import so101_arm, sts3215_law
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet, StateField
from rtb.kits.so101_arm import STEPS_PER_RAD, sag
from rtb.mujoco.assets import attach, copy_options
from rtb.mujoco.attachments import duel_kit
from rtb.mujoco.robots.arm_ik import ARM, GRIP

from . import realtime as lr
from .wire import REALTIME

WHEEL_R, BASE_R = 0.05, 0.125
WHEEL_ANGLES = np.radians(np.array([240.0, 0.0, 120.0]) - 90.0)
KIN = np.array([[math.cos(a), math.sin(a), BASE_R] for a in WHEEL_ANGLES])  # body (x, y, theta) -> wheel m/s
_WHEEL_AXES = KIN.tolist()  # scalar arithmetic in the per-wheel loop
STEPS_PER_DEG = 4096.0 / 360.0
CHASSIS_R, CHASSIS_Z0, CHASSIS_Z1 = 0.15, 0.03, 0.12  # the round chassis: radius, bottom and top above the floor
ARM_X = 0.07  # the arm's base, ahead of the centre on the top plate
LOOP_HZ = 30.0  # the host's max_loop_freq_hz
WHEEL_IDS = (7, 8, 9)  # left, back, right
ARM_UP_S = 1.0  # from LeRobot's first loop: the arm it let fall is up and still after 0.7 s (measured)
WHEEL_R_TRUE = 0.0508  # a VEX 4 inch omniwheel's nominal radius, against LeRobot's 0.05 m
SERVO_NOISE, SERVO_NOISE_FRAC = 3.0, 0.01  # Present_Velocity's (assumed): ticks/s, and a fraction of the speed
WHEEL_KV = 0.65  # duty per (rad/s) of velocity-loop error, estimated
WHEEL_MASS = 0.05  # kg, estimated, carried by each skid
WHEEL_INERTIA = sts3215_law.ARMATURE + 0.5 * WHEEL_MASS * WHEEL_R_TRUE**2  # kg m², solid disk + reflected rotor
# Both USB cameras are one model (the BOM), 50 degrees across 480 pixels (assumed). The wrist one is turned 90 degrees
# in its mount (LeRobot's ROTATE_90), so the field across its 640 pixels is vertical
FRONT_FOVY = 50.0
WRIST_FOVY = math.degrees(2.0 * math.atan(math.tan(math.radians(FRONT_FOVY / 2.0)) * 640.0 / 480.0))  # 63.7

_joint_args = tuple(Arg(f"arm_{n}.pos", unit="degrees", lo=-180.0, hi=180.0, default=None, clamp=True,
                        doc=f"{n.replace('_', ' ')} target") for n in ARM)
SHEET = Sheet(
    id="lekiwi",
    # Its reference's time over a way (rtb/core/estimate.py), fitted to tests/baselines/ by `python -m rtb dev pace
    # --robot lekiwi`. `find_s` is negative because the wait for a moving thing is counted in full
    pace=Pace(start_s=3.37, speed_mps=0.2591, dock_s=0.46, leg_s=1.29, find_s=-1.35, margin=1.19),
    product="LeKiwi",
    maker="Hugging Face LeRobot (SIGRobotics-UIUC design; kits from Seeed Studio)",
    category="low-cost, open-source mobile manipulator",
    price="Base kit $225.73 at RobotShop (on demand, A) or $260 wired (AIFITLAB, A); plus an SO-101 follower arm "
          "($121.94 in parts, V) and a Raspberry Pi 5: about $450-550 built (RTB's sum)",
    sold="Sold as kits and parts (Seeed Studio and resellers; several listings out of stock, A)",
    interface="LeRobot (Python, Apache-2.0): the LeKiwi host on the robot's Raspberry Pi and a client on a laptop "
              "(`LeKiwiClient`, given the Pi's address), over ZeroMQ: actions pushed to port 5555 as JSON, "
              "observations pushed from port 5556 (a JSON header of the state, then a JPEG for each camera) at up to "
              "30 Hz; Feetech STS3215 servos on one serial bus. Local",
    body="A 0.3 m round chassis on three omniwheels (4 inch VEX wheels, 0.125 m from the centre; LeRobot's kinematics "
         "assume a 5 cm radius), so it drives in any "
         "direction and turns in place; LeRobot's speed presets go up to 0.3 m/s and 90 degrees/s, of which its motors reach about 0.27 m/s. An SO-101 arm "
         "(5 joints and a gripper) on the top plate, its base 0.125 m above the floor and 7 cm ahead of the centre",
    pose="None: the base reports its body-frame velocity as the wheel servos read it, not a position. A developer "
         "integrates it, and the wheels slip",
    capabilities=frozenset({"base.planar", "arm", "gripper"}),
    commands=(
        Command("send_action", "velocity",
                (Arg("x.vel", unit="m/s", lo=-1.0, hi=1.0, doc="forward"),
                 Arg("y.vel", unit="m/s", lo=-1.0, hi=1.0, doc="left"),
                 Arg("theta.vel", unit="degrees/s", lo=-360.0, hi=360.0, doc="counter-clockwise"),
                 *_joint_args,
                 Arg(f"arm_{GRIP}.pos", lo=0.0, hi=100.0, default=None, clamp=True, doc="0 closed, 100 open")),
                "LeKiwi.send_action: the base's body velocity (required) and the arm's targets (any of the six; the "
                "rest keep theirs). An action with no arm target is dropped, as LeRobot 0.6.1's host drops it on "
                "the real robot (its write of no goals raises, and it logs 'Message fetching failed'): send the "
                "arm's targets with every action, the ones it holds included. If a wheel would exceed its speed "
                "limit, all three are slowed together. The host commands zero speed 0.5 s after the last action it took."),
    ),
    sensors=(
        Sensor("front", "camera", "USB camera, 640 x 480 at 30 fps (MJPG), on the chassis front, rotated 180 degrees "
               "in LeRobot's config", 30.0, "rendered at the case's rate; 50 degrees vertical, tipped 10 degrees "
               "down, as the LeKiwi repository's URDF and printed base camera mount hold it", "V/M"),
        Sensor("wrist", "camera", "USB camera, 480 x 640 at 30 fps (MJPG), on the gripper, rotated 90 degrees in "
               "LeRobot's config", 30.0, "rendered with the front camera, by the same renderer at the case's rate; "
               "where Menagerie's SO-101 has its wrist camera (`wrist_cam`, on the fixed jaw's camera mount, looking "
               "past the jaw tips); 64 degrees vertical and 50 across: the front's lens, turned (lens: RTB's "
               "assumption)", "V/M"),
        Sensor("servos", "encoders", "STS3215: 12-bit magnetic encoders (4096 steps, 0.088 degrees); position, speed, "
               "load, voltage, current and temperature on the bus (LeRobot reads positions and wheel speeds)", LOOP_HZ,
               "nine emulated STS3215s that LeRobot's own host reads over its serial bus: the MuJoCo joint "
               "positions in whole encoder steps and noisy wheel speeds", "V/M"),
    ),
    state=(
        StateField("arm_<joint>.pos", "the six servo positions: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, "
                   "wrist_roll (degrees, 0 at the model's zero) and gripper (0 closed, 100 open), in encoder steps",
                   "", LOOP_HZ),
        StateField("x.vel, y.vel, theta.vel", "the base's body-frame velocity from the wheel servos' Present_Velocity "
                   "through LeRobot's kinematics (what the wheels do, not what the chassis does)", "m/s, degrees/s",
                   LOOP_HZ),
    ),
    cameras=(Camera("front", "640 x 480 at 30 fps, on the chassis front", FRONT_FOVY, "base", (0.14, 0.0, 0.08),
                    -10.0, 640, 480, ev="M", latency_s=0.1, stands=(0.14, 0.11, 10.0)),
             # posed as Menagerie's SO-101 poses its own wrist camera, so its pos and pitch go unused
             Camera("wrist", "480 x 640 at 30 fps, on the gripper, looking past the jaws", WRIST_FOVY,
                    "arm/camera_mount", (0.0, 0.0, 0.0), 0.0, 480, 640, ev="V/M", latency_s=0.1,
                    model_camera="arm/wrist_cam", rotate=90)),
    notes=(
        "The robot runs LeRobot 0.6.1's own host program (lekiwi_host), unmodified, on the real clock, on a computer "
        "held to a Raspberry Pi 5's four CPUs: its loop, its watchdog and what it drops are LeRobot's. Only its servos "
        "and cameras are emulated: the servo bus answers at 1 Mbps as the servos do, and the two USB cameras are "
        "LeRobot's zmq camera, fed the pictures the simulation draws.",
        "Its loop's time is the host's own on this computer, which is not a Raspberry Pi 5's: its bus reads, its JPEG "
        "encoding and its send take what they take here, and a loop that takes longer than 33 ms delays the next, as "
        "on the robot.",
        "Camera frames come in get_observation as images with no capture time; RTB assumes a frame reaches the host "
        "no sooner than 0.1 s after it is taken (USB and the MJPG decode), and the host's network link adds its own delay.",
        "Call get_observation in a fast loop, and keep the newest: LeRobot's link queues what you don't read, so a client "
        "that reads a few times a second gets state and pictures about a second old. The images it returns are RGB, "
        "as LeRobot's client decodes them: OpenCV's imwrite, which expects BGR, saves red as blue.",
        "The VEX 4 inch wheels have a nominal radius of 5.08 cm. LeRobot assumes 5 cm. RTB models "
        "7.4 V STS3215s, a velocity loop, wheel inertia, gearbox drag and surface-dependent traction. "
        "The velocity loop and rolling resistance are estimates.",
        "The velocity read back is what the wheels did, so it can drift from the chassis motion. The wheels "
        "can slip against a wall. LeRobot's laptop client has only send_action and get_observation. The "
        "host commands zero speed after 0.5 s without an action.",
        "Arm positions are whole encoder steps as LeRobot reads them (360/4095 degrees a step; the gripper, 1/1245 "
        "of its travel).",
        "Degrees are measured from the Menagerie model's zero, where RTB's calibration puts LeRobot's zero; a real "
        "arm's zero comes from its own calibration.",
        "Both cameras are drawn by one renderer, the wrist one just after the front one, at the case's rate: each "
        "observation's two frames show the same moment.",
        "The wrist camera is where Menagerie's SO-101 model (robotstudio_so101) has it (The Robot Studio's camera mount on the fixed jaw); "
        "LeKiwi's own wrist mounts, for its webcam or Arducam, are not modelled. Its lens is taken to be the "
        "front's (the BOM lists two of one camera), turned 90 degrees.",
    ),
    sources=("https://huggingface.co/docs/lerobot/lekiwi",
             "https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/robots/lekiwi/lekiwi.py",
             "https://github.com/SIGRobotics-UIUC/LeKiwi/blob/efa608d7ee5a495a4803b1d28cd0c955b4f1e033/BOM.md",
             "https://akizukidenshi.com/goodsaffix/STS3215-C001%20SEPC.pdf",
             "https://github.com/TheRobotStudio/SO-ARM100"),
)


def body_from_wheels(raw: np.ndarray) -> np.ndarray:
    """LeRobot's _wheel_raw_to_body: the wheels' ticks/s as x and y m/s and theta degrees/s, before slip."""
    wheel_lin = np.radians(np.asarray(raw, float) / STEPS_PER_DEG) * WHEEL_R
    x, y, th = np.linalg.solve(KIN, wheel_lin)
    return np.array([x, y, math.degrees(th)])


def lekiwi_spec() -> mujoco.MjSpec:
    s = mujoco.MjSpec()
    s.modelname = "lekiwi"
    arm = so101_arm.spec()
    copy_options(arm, s, noslip_iterations=3)  # noslip for grasps
    base = s.worldbody.add_body(name="base", pos=[0, 0, CHASSIS_Z0])
    base.add_freejoint(name="root")
    h = (CHASSIS_Z1 - CHASSIS_Z0) / 2
    base.add_geom(name="chassis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CHASSIS_R, h], pos=[0, 0, h],
                  mass=2.2, rgba=[0.92, 0.92, 0.9, 1])
    visual = {"contype": 0, "conaffinity": 0, "mass": 0}
    base.add_geom(name="top_plate", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[CHASSIS_R - 0.01, 0.003],
                  pos=[0, 0, 2 * h + 0.003], rgba=[0.15, 0.15, 0.16, 1], **visual)
    for i, a in enumerate(WHEEL_ANGLES):  # a is its drive direction, so the wheel sits at a - 90 degrees, its axle
        phi = a - math.pi / 2             # pointing at the centre
        base.add_geom(name=f"wheel{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[WHEEL_R_TRUE, 0.012],
                      pos=[BASE_R * math.cos(phi), BASE_R * math.sin(phi), WHEEL_R_TRUE - CHASSIS_Z0],
                      zaxis=[math.cos(phi), math.sin(phi), 0], rgba=[0.1, 0.1, 0.1, 1], **visual)
    for i, a in enumerate(WHEEL_ANGLES - math.pi / 2):
        base.add_geom(name=f"skid{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012],
                      pos=[BASE_R * math.cos(a), BASE_R * math.sin(a), -CHASSIS_Z0 + 0.012], friction=[0, 0, 0],
                      condim=1, priority=1, mass=WHEEL_MASS, rgba=[0.3, 0.3, 0.3, 1])
    base.add_site(name="drive", pos=[0, 0, -CHASSIS_Z0])
    for name, gear in (("drive_x", [1, 0, 0, 0, 0, 0]), ("drive_y", [0, 1, 0, 0, 0, 0]),
                       ("drive_yaw", [0, 0, 0, 0, 0, 1])):
        s.add_actuator(name=name, target="drive", trntype=mujoco.mjtTrn.mjTRN_SITE, gear=gear)
    base.add_geom(name="lens", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.016, 0.012],
                  pos=[CHASSIS_R - 0.004, 0, 0.08], rgba=[0.03, 0.03, 0.04, 1], **visual)
    s.attach(arm, prefix="arm/", frame=base.add_frame(pos=[ARM_X, 0, CHASSIS_Z1 - CHASSIS_Z0 + 0.006]))
    return s


class Kit(so101_arm.Kit):
    sheet = SHEET
    REALTIME = REALTIME
    ARM = "arm/"
    SERVOS = (*so101_arm.Kit.SERVOS, *WHEEL_IDS)
    SEALED = "a sealed solver drives LeKiwi with LeKiwiClient"
    radius = CHASSIS_R + 0.02
    half_height = 0.35
    root = "base"
    foot_material = "omni_roller"  # its wheels drive it by `_step_base`

    # The balloon duel's, in the base's frame (0.03 m above the floor): the balloon leans back from the plate's rear,
    # and the needle's mast is on its front right, clear of the arm at rest, the tip 0.28 m ahead, beyond the jaws' 0.23
    ATTACHMENTS = duel_kit("base", stalk_from=(-0.10, 0.0, 0.09), balloon_at=(-0.16, 0.0, 0.32),
                           mast_from=(0.08, -0.11, 0.09), needle_tip=(0.28, -0.11, 0.32))

    def build(self, scene, prefix, pos, yaw):
        child = self.fitted(lekiwi_spec())
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.drive = np.array([model.actuator(prefix + n).id for n in ("drive_x", "drive_y", "drive_yaw")])
        data.ctrl[self.drive] = 0.0
        self.wheel_speed = np.zeros(3)  # shaft speeds in encoder ticks/s
        self._wheel_pos = [0.0] * 3
        self._skids = {model.geom(prefix + f"skid{i}").id: i for i in range(3)}
        self._cf_buf = np.zeros(6)
        self.wheel_slipping = [False] * 3
        self._laws = [sts3215_law.Law(0.0) for _ in WHEEL_IDS]
        # The impulse that may cancel a wheel's slip in a step, for three contacts that share one chassis, with pitch
        # and roll lever h. The chassis's inertia alone is a conservative bound, whatever the arm does
        root = self.view.root
        inertia = min(model.body_inertia[root])
        height = model.body_ipos[root, 2] + CHASSIS_Z0
        translation = 1 / model.body_mass[root] + height**2 / inertia
        turning = BASE_R**2 / inertia
        self._contact_mass = float(1 / (3 * max(translation, turning) + WHEEL_R_TRUE**2 / WHEEL_INERTIA))
        self.read_rng = rng.spawn(1)[0]
        self._sample_time = None

    def booted(self, host) -> bool:
        """LeRobot's loop runs, and the arm, which falls while LeRobot sets its servos up, is up again and still."""
        if not self.looping:
            self._set_up_s = self.data.time
        return self.data.time - self._set_up_s > ARM_UP_S

    def ring_pictures(self, crossing):
        """On the renderer's thread."""
        cam_opt = self.options.get("camera")
        q = int(cam_opt["quality"]) if isinstance(cam_opt, dict) and "quality" in cam_opt else lr.FEED_QUALITY
        return Pictures(crossing, lr.PARTS, lambda rgb, views: lr.jpeg_pair(rgb, views, quality=q))

    def calibration(self) -> dict:
        """LeRobot's file, as `LeKiwi.calibrate` writes it: the wheels a full turn."""
        cal = so101_arm.calibration(self.joint_range, [f"arm_{n}" for n in (*ARM, GRIP)])
        for sid, wheel in zip(WHEEL_IDS, ("left", "back", "right")):
            cal[f"base_{wheel}_wheel"] = so101_arm.entry(sid, 0, 0, 4095)
        return cal

    def sense_body(self) -> None:
        """The arm's positions in whole encoder steps, and the wheels' speeds (ticks/s) with read noise."""
        super().sense_body()
        if self._sample_time != self.data.time:
            self._noise = (SERVO_NOISE + SERVO_NOISE_FRAC * np.abs(self.wheel_speed)) * self.read_rng.standard_normal(3)
            self._sample_time = self.data.time
        for i, sid in enumerate(WHEEL_IDS):
            self.servos[sid].sense(round(self._wheel_pos[i]) % 4096, round(float(self.wheel_speed[i] + self._noise[i])),
                                   self._laws[i])

    def _wheel_loads(self) -> list[float]:
        """Each wheel's normal load (N) in the last solve."""
        loads = [0.0] * 3
        # columns, without a Python object for each MjContact
        contacts = self.data.contact
        for ci, (g1, g2) in enumerate(zip(contacts.geom1, contacts.geom2)):
            if g1 in self._skids:
                wheel, other, up = self._skids[g1], g2, -contacts.frame[ci, 2]
            elif g2 in self._skids:
                wheel, other, up = self._skids[g2], g1, contacts.frame[ci, 2]
            else:
                continue
            if up <= 0 or self.model.geom_bodyid[other] in self.view.bodies:
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, self._cf_buf)
            loads[wheel] += max(0.0, float(up * self._cf_buf[0]))
        return loads

    def step_body(self, moment) -> None:
        super().step_body(moment)
        self._step_base(self.control_dt)

    def _step_base(self, dt: float) -> None:
        """Each shaft takes its motor's torque and the tire's reaction. MuJoCo integrates the base."""
        loads = self._wheel_loads()
        lin, ang = body_twist(self.view)
        vx = float(lin[0] - CHASSIS_Z0 * ang[1])
        vy = float(lin[1] + CHASSIS_Z0 * ang[0])
        wz = float(ang[2])
        volts = self.arm_servos.supply_v
        fx = fy = yaw = 0.0
        for gid, i in self._skids.items():
            sv, law = self.servos[WHEEL_IDS[i]].snapshot(), self._laws[i]
            omega = float(self.wheel_speed[i]) / STEPS_PER_RAD
            goal = sv.goal_velocity() / STEPS_PER_RAD
            limits = sv.limits
            active = sts3215_law.powered(sv.torque and sv.velocity_mode, limits, volts)
            dv = sv.acceleration_steps_s2 * dt / STEPS_PER_RAD
            if not active:
                law.target_speed = omega
            elif dv:
                law.target_speed += min(dv, max(-dv, goal - law.target_speed))
            else:
                law.target_speed = goal
            duty = (sts3215_law.KT * law.target_speed / volts + WHEEL_KV * (law.target_speed - omega)) if active else 0.0
            torque = law.drive(duty, omega, active, dt, limits, volts)

            load = loads[i]
            self.wheel_slipping[i] = False
            if load:
                x, y = self.data.geom_xpos[gid, :2]
                floor = self.underfoot.made_of(float(x), float(y))
                mu = contact_pair(self.foot_material, floor).mu_slide * self.underfoot.scale
                c_rr = rolling_resistance(self.foot_material, floor)
                tx, ty, r = _WHEEL_AXES[i]
                # Along the rolling direction, shear brakes the faster side. Across it the rollers turn freely but for
                # rolling drag. The friction cone and the slip left to cancel limit both impulses
                rim = omega * WHEEL_R_TRUE
                along = vx * tx + vy * ty + wz * r
                across = -vx * ty + vy * tx
                speed = math.hypot(rim, across)
                drag = min(min(c_rr, mu) * load / speed, self._contact_mass / dt) if speed else 0.0
                limit = mu * load
                lateral = -drag * across
                available = math.sqrt(max(0., limit**2 - lateral**2))
                stick = self._contact_mass * (rim - along) / dt
                traction = min(available, max(-available, stick))
                self.wheel_slipping[i] = abs(stick) > available
                torque -= (traction + drag * rim) * WHEEL_R_TRUE
                fx += tx * traction - ty * lateral
                fy += ty * traction + tx * lateral
                yaw += r * traction

            # implicit Coulomb and viscous losses, even with power off. Friction cannot reverse rotation
            momentum = WHEEL_INERTIA * omega + dt * torque
            moving = max(0.0, abs(momentum) - dt * sts3215_law.FRICTION)
            speed_new = math.copysign(moving, momentum) / (WHEEL_INERTIA + dt * sts3215_law.VISCOUS)
            self.wheel_speed[i] = speed_new * STEPS_PER_RAD
            self._wheel_pos[i] += (omega + speed_new) * (0.5 * dt * STEPS_PER_RAD)
        self.data.ctrl[self.drive] = (fx, fy, yaw)

    def senses_index(self):
        names = [n for n, c in sorted(self.calibration().items(), key=lambda kv: kv[1]["id"])]
        bus = "the STS3215s' registers on the serial bus, read by lekiwi_host and sent in its observation"
        return [{"name": "servos", "kind": "joints", "names": names, "fields": {"position": "steps"},
                 "carried_by": "Present_Position: " + bus},
                {"name": "wheels", "kind": "joints", "names": names[-len(WHEEL_IDS):], "fields": {"speed": "steps/s"},
                 "carried_by": "Present_Velocity: " + bus}]

    def senses(self):
        s = self.servos
        return {"servos": {"position": [s[i].present()[0] for i in sorted(s)]},
                "wheels": {"speed": [s[i].present()[1] for i in WHEEL_IDS]}}

    def fallen(self):
        return self.view.up_z() < 0.3


class Pilot(ArmPilot):
    """Drives the base with send_action velocities, sent again before the host's 0.5 s watchdog, and the arm with joint
    targets from the SO-101's IK (privileged). Every action holds all six of the arm's: the host drops one with none.

    `move_hand_to` may give `tilt` (degrees outward from straight down), taken exactly, and `line: true` for a straight
    line: the joints' own path bows 5 to 7 cm off it. A point the IK can't reach leaves a move under way going."""
    VMAX, WMAX, VY_MAX = 0.25, 1.2, 0.25
    HOLONOMIC = True  # three omniwheels: it drives in any direction
    ARRIVE_M, ARRIVE_YAW = 0.03, 0.03
    PASS_M = 0.12
    TURN_IN_PLACE = 0.4
    ARRIVE_HAND = 0.01

    def reset(self, case, world, obs):
        self.base_v = np.zeros(3)
        self.entity = case.robot.entity  # the side's kit, in a match, before the base's reset reads it
        self._arm_at(self.kit.joints())
        self.jaw = so101_arm.Grip(self.kit.arm)
        self.sag = np.zeros(len(ARM))
        super().reset(case, world, obs)

    def velocity(self, vx, vy, vz, wz):
        self.base_v = np.array([vx, vy, math.degrees(wz)])
        return [self._action()]

    def _action(self) -> dict:
        return {"verb": "send_action", "x.vel": float(self.base_v[0]), "y.vel": float(self.base_v[1]),
                "theta.vel": float(self.base_v[2]), **self.joint_cmd, f"arm_{GRIP}.pos": self.jaw.pos}

    def arm(self, cmd):
        if cmd["verb"] == "grip":
            self.jaw.take(cmd)
            return [self._action()]
        p, arm, here = point(cmd), self.kit.arm, self.kit.hand_pos()
        arm.sync()  # the arm's base moves with the chassis
        tilts = {} if cmd.get("tilt") is None else {"tilts": (float(cmd["tilt"]),)}
        qs = way(lambda at, q: arm.solve(at, cmd.get("yaw"), q, **tilts), self.kit.joints(), here, p,
                 bool(cmd.get("line")))
        if qs is not None:
            self.goal = self.reach("move_hand_to", qs, p, float(np.linalg.norm(p - here)))
        elif self.goal.arrived:
            self.goal = Refused("move_hand_to")
        return []

    def drive(self):
        self.jaw.follow()
        goal = self.goal
        if not isinstance(goal, Reach):  # with nothing to send, the servos hold the last targets
            return super().drive() or ([self._action()] if self.jaw.shutting else [])
        s, _, q, _ = goal.at(self.t)
        if s >= 1.0:
            self.sag = sag(self.sag, q, self.kit.joints())
        self._arm_at(q + self.sag)
        self.base_v = np.zeros(3)
        if s >= 1.0 and np.linalg.norm(self.kit.hand_pos() - goal.p) < self.ARRIVE_HAND:
            self.goal = Arrived(goal.verb)
        return [self._action()]

    def _arm_at(self, q) -> None:
        self.joint_cmd = {f"arm_{n}.pos": float(math.degrees(v)) for n, v in zip(ARM, q)}

    def accept(self, cmd):
        verb = cmd.get("verb")
        if verb == "send_action":  # passed on as it is: the arm holds the targets it sets
            self.joint_cmd.update({k: float(v) for k, v in cmd.items() if k in self.joint_cmd})
            if cmd.get(f"arm_{GRIP}.pos") is not None:
                self.jaw.set(cmd[f"arm_{GRIP}.pos"])
        if verb in ("stop", "hold") and self.verb == "move_hand_to":
            self._arm_at(self.kit.joints())
        return super().accept(cmd)

    def halt(self):
        self.last_sent = None
        self.base_v = np.zeros(3)
        return [self._action()]
