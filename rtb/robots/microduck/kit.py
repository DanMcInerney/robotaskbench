"""Pollen Robotics' Microduck (the beta): a 25 cm, 0.8 kg biped, its own daemons in the loop on the real-time host.

The robot's container runs the daemons 0.18.3, unmodified (os.py's `UNITS`), and the devices process answers their
buses, chips and system bus (devices.py). Here are the servos' law on the body the walking policy was trained on
(body.py), the IMUs' samples, the ToF's ray-casts and the camera.

The duck is set down seated with its servos unpowered, settles for `SETTLE_NS`, and then powers on. It comes up limp:
only a client's `robot.init` or `robot.enable` powers the joints. A reboot or power-off is refused.

The camera is the MJCF's `head_camera` site, the real image's frame (the maker's kinematics/src/head.rs), upright as the
beta's is (`Board::camera_mount_degrees`), at the 45 degrees vertical that `mediad --sim-camera` publishes."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from rtb.hosts.realtime import RELAY_SOCKET, I2c, Limits, Realtime, Serial, Spi, Unit
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.kits import lsm6dsv16x as lsm
from rtb.kits.base import rounded
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet
from rtb.kits.surfaces import Floors
from rtb.kits.vl53l8cx import SPI_DT_HZ, SPI_PATH, Caster, RayFrames
from rtb.kits.vl53l8cx import VALID as TOF_VALID
from rtb.kits.xl330 import XL330, XL330_M6
from rtb.mujoco import diverged
from rtb.mujoco.assets import attach, copy_options
from rtb.mujoco.attachments import duel_kit

from . import body as mb
from . import camera as cam
from . import devices as md
from . import os as mos
from .camera import RawPictures
from .devices import BUS_DIR, BUS_PORT, EMPTY_I2C_BUSES, HEAD_IMU_BUS

STEP_NS = round(mb.STEP_S * 1e9)  # the physics' step: 5 ms
SETTLE_NS = 2_000_000_000  # the physics alone before power-on (assumed)
PACK_V = 7.4  # an NP-F550's nominal 2S
IMU_PERIOD_NS = 10_000_000  # 100 Hz (assumed: the board's rate is not published)
IMU_STEPS = IMU_PERIOD_NS // STEP_NS
# robotd's log once its start-up check has passed. "motor registers already correct" can be missing, after a late ping
LOOP_RUNNING = "control loop running"
HEAD_IMU_FOUND = "head IMU found"  # robotd's log when its bring-up of the chip has passed
I2C_HZ = 100_000  # the beta's i2c3 has no clock-frequency: the kernel's default (derived)
ENXIO = 6  # Linux's: the RK3566's NACK
RK3566_I2C_CHUNK = 32  # bytes a hardware transaction
# How high the trunk stands over the feet: about 100 mm with the legs extended and 20 in REST_POSITION. Upright alone
# doesn't tell, since the seat's tilt overlaps the walk's
STOOD_UP_Z = 0.9
STAND_RISE_M = 0.07
STAND_STEPS = round(0.05 / mb.STEP_S)
FEED ="/opt/rtb/microduck/feed.py"  # in the robot's image
PRODUCER = b"registered as [Producer]"  # mediad's signalling server, once webrtcsink has a frame
BOOT_CHECK_EVERY = 50  # steps between looks at the units' logs in the boot
MEMORY = "2g"  # the board's (assumed)
# new pictures a second: the stream's own rate, so each of mediad's frames is new
CAMERA_HZ = 30.0
ROBOTD_SOCKET = "/run/robotd.sock"  # in the robot's container: robotd's own

ENV = {"PATH": mos.PATH, "HOME": "/root", "LANG": "C.UTF-8"}  # root's, as the units run (`User=root`)
UNITS = (Unit("feed", ("python3", "-I", FEED), "root"),
         *(Unit(spec.name, spec.argv, "root", dict(spec.env)) for spec in mos.UNITS if spec.runs))
NODES = (Serial(BUS_PORT, "dialout"),
         Spi(SPI_PATH, "root", device_tree_hz=SPI_DT_HZ),
         *(I2c(path, "root", bus_hz=I2C_HZ, nack_errno=ENXIO, chunk_bytes=RK3566_I2C_CHUNK)
           for path in (HEAD_IMU_BUS, *EMPTY_I2C_BUSES)))
# RTB's relay, in unsealed runs only: it passes the kit's JSON-RPC lines to robotd's socket, as a client there would,
# and ends once the kit closes its link. robotd's answers go only in the relay's log: the sheet doesn't give them
RELAY_UNIT = r"""
import selectors, socket, sys
listener = socket.socket(socket.AF_UNIX)
listener.bind(sys.argv[1])
listener.listen(1)
print("relay: listening", flush=True)
kit, _ = listener.accept()
listener.close()
robotd, sel = None, selectors.DefaultSelector()
sel.register(kit, selectors.EVENT_READ)
while True:
    for key, _ in sel.select():
        data = key.fileobj.recv(65536)
        if key.fileobj is kit:
            if not data:
                print("relay: the kit closed its link", flush=True)
                sys.exit(0)
            if robotd is None:
                robotd = socket.socket(socket.AF_UNIX)
                try:
                    robotd.connect(sys.argv[2])
                except OSError as e:
                    print(f"relay: robotd isn't there ({e}); lost {data!r}", flush=True)
                    robotd = None
                    continue
                sel.register(robotd, selectors.EVENT_READ)
            robotd.sendall(data)
        elif data:
            print("robotd: " + data.decode("utf-8", "replace").rstrip("\n"), flush=True)
        else:
            sel.unregister(robotd)
            robotd.close()
            robotd = None
"""
RELAY = Unit("relay", ("python3", "-I", "-c", RELAY_UNIT, RELAY_SOCKET, ROBOTD_SOCKET), "root", ends=True)
# `loop_hz`: a healthy robotd writes its bus 100 times a second, and walks that stood stayed over 75 (measured).
# `wait_ms`: its 30 ms `READ_TIMEOUT` (duck-control/src/bus.rs at daemon-v0.18.3), less 2 ms for what the world's clock
# doesn't see. `late_run`: at most 2 answers in a row were over 27 ms in those walks
LIMITS = Limits(lag_ms=75.0, loop=BUS_PORT, loop_hz=75, wait_ms=28.0, late_run=4)
# A reference's time against its baseline's, for tests, as a share: 2.5 times the worst of 12 reruns, 7.2 s of 83.35
TIME_BAND_REL = 0.22
# A solver reaches these daemons with no login and can end one, so their death on a healthy host counts against it
API_DAEMONS = ("robotd", "configd", "mediad", "tofd", "updaterd")
# the devices process's share of a CPU: 0.06 (measured), rounded up
DEVICES_CPUS = 0.1
REALTIME = Realtime("microduck", cpus=mos.CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV,
                    reference_units=(RELAY,), limits=LIMITS, time_band_rel=TIME_BAND_REL, docker_args=cam.DOCKER_ARGS,
                    scored_deaths=API_DAEMONS, world_cpus=DEVICES_CPUS)

SHEET = Sheet(
    id="microduck",
    # Its reference's time over a way (rtb/core/estimate.py), fitted to tests/baselines/ by `python -m rtb dev pace
    # --robot microduck`. `find_s` is negative because the wait for a moving thing is counted in full
    pace=Pace(start_s=4.04, speed_mps=0.1921, dock_s=-1.93, leg_s=0.73, find_s=-2.33, margin=1.32),
    product="Microduck (beta)",
    maker="Pollen Robotics",
    category="open-source bipedal companion robot, a walking duck",
    price="Not on sale yet (the beta ships to testers; RTB has read no price)",
    sold="Pollen Robotics' beta programme",
    interface="The robot's own daemons on its Seeed RK3566 board, which an owner reaches through mediad on the robot's "
              "network: a WebRTC session (signalling on 8443, one H.264 track, and the `control` data channel the "
              "robot creates, JSON-RPC 2.0, API 47) and the console and GET /frame on 8080 (the console page, "
              "mediad/webclient/index.html, and duck-ipc-proto are the source). On the robot itself, robotd's and "
              "tofd's JSON-RPC on Unix sockets, which no network reaches. Local",
    body="A 25 cm, about 0.8 kg duck on two 5-joint legs, with a 4-joint neck and head and a beak: 15 XL330-M288-T "
         "servos on one Dynamixel bus at 1 Mbps, an LSM6DSV16X IMU board on the same bus, a 2S pack",
    pose="robotd's own estimate in robot.state, from the legs and the IMU, from where it was switched on",
    capabilities=frozenset({"base.planar"}),
    commands=(
        Command("robot.init", "system", (),
                "robotd's call: the joints get power and go to the home pose; it stays on its seat until robot.enable."),
        Command("robot.enable", "system", (Arg("on", type="bool", doc="true: the policy runs"),),
                "robotd's call: with on true the policy takes the joints: it stands up from its seat, and then walks."),
        Command("robot.move", "velocity",
                (Arg("vx", unit="m/s", doc="forward"), Arg("vy", unit="m/s", doc="left"),
                 Arg("vyaw", unit="rad/s", doc="counter-clockwise")),
                "robotd's velocity twist, a JSON-RPC notification its client sends at 20-50 Hz; robotd stops the "
                "robot 500 ms after the last one. In RTB's physics the walking policy makes about 0.12 m/s of a "
                "0.3 m/s command, 0.2 of 0.4, 0.32 of 0.6, 0.41 of 0.8 and 0.49 of 1.0, stands still at 0.2, and "
                "turns left about 0.2 rad/s at vyaw 0 (the maker's own simulation: 0.17 m/s of 0.4; the maker's "
                "gamepad stops at 0.4, what the policy follows well, and past 0.8 it has fallen here)."),
    ),
    sensors=(
        Sensor("joints", "encoders", "XL330-M288-T: 4096-step encoders, velocity, current, voltage", 50.0,
               "the joints' angles through each servo's gear play and their speeds, in register units "
               "(rtb/kits/xl330.py)", "V/M"),
        Sensor("imu", "imu", "LSM6DSV16X on the imu_to_dxl board at bus ID 200: gyro and game rotation", 100.0,
               "the trunk's rate with the gyro's typical noise and its orientation, through the board's registers "
               "(rtb/robots/microduck/body.py, rtb/kits/lsm6dsv16x.py)", "V/M"),
        Sensor("head_imu", "imu", "LSM6DSV16X on the face board, read by robotd over I2C: gyro, accelerometer and "
               "game rotation, served as head_imu.stream", 60.0,
               "the head's rate and specific force with the datasheet's typical noise and its orientation, through "
               "the chip's registers and FIFO (rtb/kits/lsm6dsv16x.py)", "V/M"),
        Sensor("tof", "ToF", "VL53L8CX in the head, read by tofd over SPI: 8 x 8 zones over 45 x 45 degrees, to 4 m, "
               "served as tof.stream", 15.0,
               "ray-casts into the scene from the MJCF's tof site with the datasheet's noise, through the chip's "
               "registers (rtb/kits/vl53l8cx.py)", "V/M"),
    ),
    cameras=(Camera("head", "the head camera's video: H.264 at 1280 x 720, 30 frames a second, from mediad over "
                    "WebRTC, and a PNG of the next frame at GET /frame; on the beta, about 85 x 55 degrees with "
                    "strong barrel distortion. Once it stands, the lens is 0.21 m over the floor and looks 15 degrees below level", 45.0, "jaw_soft", (0.0, 0.0, 0.0), 0.0, cam.WIDTH, cam.HEIGHT,
                    ev="V/M", hz=CAMERA_HZ),),
    notes=(
        ("A fall, to RTB's referee: the trunk tips past the profile's limit after the first supported stand. "
         "The seat and the stand-up motion do not count as falls. robot.rest after that does."),
        "The servos are BAM's identified XL330 model (Rhoban/bam 62bd8ce), the body the walking policy v8 trained "
        "on (microduck_rl bae39f5), at the nominal 7.4 V with no command delay.",
        "The servo bus is answered by the simulation on the wall clock, where a real bus answers within microseconds. "
        "A read the simulation answers after robotd's 30 ms timeout is lost, as robotd logs, and a reply that late can "
        "be read as the next transaction's (robotd: \"Incorrect id\"): once in three test walks, which failed "
        "robot.init's torque-on, and robot.enable then turned the torque on. Four answers in a row that take "
        "more than 28 ms from their request, 2 ms inside the timeout, void the run.",
        "Over the API, a real duck differs here. system.services: the five daemons that run are "
        "active, and btd, padd, netpadd and nfcd inactive. system.logs: \"could not run journalctl\", as there is no "
        "journal. net.status and net.scan: JSON-RPC error -32603, NetworkManager not provided. policy.fetch, "
        "policy.install, update.*, account.* and detector.install: updaterd's own errors for a robot with no internet. "
        "robot.sound and robot.theremin: refused, \"this robot has no voice\", as its bank is not built. "
        "system.reboot and robot.shutdown: not modelled; logind refuses them, and the robot neither reboots nor "
        "powers off. A daemon "
        "that exits is not started again.",
        "The video is H.264 from x264, not the RK3566's VPU, at the same caps. The producer's meta may give no name (`unknown`), and says simulated: "
        "\"true\", and media.video's intrinsics are mediad's 45 degree `sim` geometry, not a beta's calibration. "
        "On this GStreamer the robot's own media.video notification at the channel's opening is lost (mediad logs a "
        "CRITICAL), so a client asks for it. The DTLS key is P-256, one per process, as GStreamer 1.28's on the board, "
        "by a preload over noble's 1.24.2.",
        "As on a real beta: head_imu.stream does not reach the head's IMU over WebRTC, as the maker's route sends it "
        "to tofd, which answers `unavailable`; a second stream on that lane (tof.stream after it, or it after "
        "tof.stream) gets no answer at all.",
        "RTB's own program on the robot's computer, which passes robot.init, robot.enable and robot.move to robotd's "
        "socket where RTB itself drives the robot, is not on the robot while a solver has it: the solver uses the "
        "robot's own interfaces, mediad's WebRTC session and its console.",
    ),
    sources=("https://github.com/pollen-robotics/microduck", "https://github.com/pollen-robotics/microduck_rl",
             "https://github.com/Rhoban/bam", "https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/"),
)


def friction_forces(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Each DOF's force from its own frictionloss in the last solve, which BAM's law doesn't count as external."""
    out = np.zeros(model.nv)
    n = data.nefc
    rows = np.flatnonzero(data.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
    np.add.at(out, data.efc_id[rows], data.efc_force[rows])
    return out


class Kit(RealtimeKit):
    sheet = SHEET
    PICTURES_FIXED_SIZE = True
    REALTIME = REALTIME
    STEP_NS = STEP_NS
    KIT_OPTIONS = RealtimeKit.KIT_OPTIONS | {"pack_v"}
    RELAY_REPORTS_SENT = True
    radius = 0.12
    half_height = 0.13
    root = "trunk_base"
    feet, own_contacts = ("ankle_left", "ankle_right"), True
    # The camera sees its own body and feet. The head's shell and lens are inside the render's 3 cm near clip

    # The balloon duel's, in the trunk's frame: the balloon leans back from behind the neck, and the needle's mast is
    # beside the head, off its shell. With their 8 g it walks at 93% of its speed. Past 24 g it can't stand (measured)
    ATTACHMENTS = duel_kit("trunk_base", stalk_from=(-0.03, 0.0, 0.07), balloon_at=(-0.10, 0.0, 0.31),
                           mast_from=(0.0, 0.06, 0.07), needle_tip=(0.11, 0.06, 0.31))

    def build(self, scene, prefix, pos, yaw):
        child = self.fitted(mb.duck_spec())
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def set_supply(self, fraction: float) -> None:
        self.pack_v = self.nominal_v * fraction

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        self.prefix = prefix
        self.nominal_v = self.pack_v = float(self.options.get("pack_v", PACK_V))
        joints = [model.joint(prefix + n) for n in mb.JOINT_NAMES]
        play = [None if n == mb.MOUTH else model.joint(f"{prefix}passive_{n}_backlash") for n in mb.JOINT_NAMES]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dadr = np.array([j.dofadr[0] for j in joints])
        self.play_q = [None if p is None else int(p.qposadr[0]) for p in play]
        self.play_d = [None if p is None else int(p.dofadr[0]) for p in play]
        self.act = [model.actuator(prefix + n).id for n in mb.JOINT_NAMES]
        self.free = int(model.joint(prefix + "trunk_base_freejoint").qposadr[0])
        self.body_imu = lsm.SiteImu(model, data, prefix + "imu", prefix + "imu_ang_vel", prefix + "imu_accel",
                                    1e9 / IMU_PERIOD_NS, rng.spawn(1)[0])
        self.head = lsm.Sampler(lsm.SiteImu(model, data, prefix + mb.HEAD_CHIP, prefix + mb.HEAD_CHIP_GYRO,
                                            prefix + mb.HEAD_CHIP_ACCEL, lsm.ODR_HZ, rng.spawn(1)[0]),
                                self.tables.sample(md.HEAD_FIFO), self.tables.stream(md.HEAD_SAMPLES))
        site, tof_rng = model.site(prefix + "tof").id, rng.spawn(1)[0]
        self.tof = Caster(RayFrames(model, data, site, tof_rng, Floors(self.place)),
                          self.tables.sample(md.TOF_RANGING), self.tables.sample(md.TOF_FRAME))
        # set up before the devices process exists: from then only the Present items are the physics'
        self.servos = [md.Servo(sid, mem=self.tables.registers(md.servo_file(sid)), RETURN_DELAY_TIME=0, BAUD_RATE=3,
                                PWM_SLOPE=255, SHUTDOWN=52, HOMING_OFFSET=mb.BUILT_HOMING.get(sid, 0)) for sid in mb.JOINT_IDS]
        self.laws = [XL330(built=mb.BUILT_HOMING.get(sid, 0)) for sid in mb.JOINT_IDS]
        self.board = md.ImuBoard(mem=self.tables.registers(md.IMU_BOARD))
        self.powered = False  # the servos' supply: the devices process's bus has power from power-on
        self.rpc_ids = itertools.count(1)
        self.feet = {model.geom(prefix + name).id for name in mb.FEET}
        self.stance_steps = 0
        self.stood = False
        self._seat()

    def _seat(self) -> None:
        """Its lowest collision point is on the floor."""
        m, d = self.model, self.data
        d.qpos[self.qadr] = mb.REST_POSITION
        for q in self.play_q:
            if q is not None:
                d.qpos[q] = 0.0
        mujoco.mj_kinematics(m, d)
        lowest = math.inf
        root = m.body(self.prefix + self.root).id
        for g in range(m.ngeom):
            if m.body_rootid[m.geom_bodyid[g]] != root or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                z = (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2]
                lowest = min(lowest, float(z.min()))
            else:
                lowest = min(lowest, float(d.geom_xpos[g][2] - m.geom_rbound[g]))
        d.qpos[self.free + 2] += 0.001 - lowest
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

    PICTURES_RAW = True  # `mediad`'s frames are made from the renderer's RGB, and the plant keeps no JPEG

    def ring_pictures(self, crossing):
        return RawPictures(crossing)

    DEVICES = md.__name__
    SEALED = "call robotd through mediad's `control` channel"

    def layout(self):
        return md.layout(mb.JOINT_IDS)

    def devices_config(self, seed):
        return {"system_bus": str(Path(self.volume) / BUS_DIR / "system_bus_socket"),
                "units": [u.name for u in self.REALTIME.units]}

    def set_down(self) -> None:
        for _ in range(SETTLE_NS // STEP_NS):  # set down, unpowered
            self._drive()
            diverged.step(self.model, self.data)
        self.powered = True
        self.data.time = 0.0
        self._sense()  # the registers hold the body at rest before any program reads them

    def booted(self, host) -> bool:
        if self.steps % BOOT_CHECK_EVERY:
            return False
        robotd = host.log("robotd")
        return (LOOP_RUNNING.encode() in robotd and HEAD_IMU_FOUND.encode() in robotd and self.tof.cast_n > 0
                and PRODUCER in host.log("mediad"))

    def step_body(self, moment) -> None:
        self._sense()
        if self.steps % IMU_STEPS == 0:
            self.board.sample(self.body_imu.rate(), self.body_imu.game())
        self.head.catch_up(moment.t_ns)  # the chips' grids are on the host's clock
        self.tof.cast(moment.t_ns)
        self._drive()
        if not self.stood:
            self.stance_steps = self.stance_steps + 1 if self._standing() else 0
            self.stood = self.stance_steps >= STAND_STEPS

    def _standing(self) -> bool:
        """Upright on an extended supporting leg, relative to its contact, even on raised terrain."""
        if self.view.up_z() < STOOD_UP_Z:
            return False
        z = self.data.qpos[self.free + 2]
        for contact in self.data.contact:
            if contact.efc_address < 0 or z - contact.pos[2] < STAND_RISE_M:
                continue
            a, b = contact.geom
            if ((a in self.feet and self.model.geom_bodyid[b] not in self.view.bodies)
                    or (b in self.feet and self.model.geom_bodyid[a] not in self.view.bodies)):
                return True
        return False

    def _encoder(self, i: int) -> tuple[float, float]:
        """Servo `i`'s encoder reads its hinge's angle and speed plus its play's."""
        d, q, v = self.data, self.play_q[i], self.play_d[i]
        angle = float(d.qpos[self.qadr[i]]) + (0.0 if q is None else float(d.qpos[q]))
        speed = float(d.qvel[self.dadr[i]]) + (0.0 if v is None else float(d.qvel[v]))
        return angle, speed

    def _sense(self) -> None:
        for i, (servo, phys) in enumerate(zip(self.servos, self.laws)):
            angle, speed = self._encoder(i)
            with servo.group():  # a SYNC READ sees one step's Present items
                phys.sense(servo, angle, speed, self.pack_v)

    def _drive(self) -> None:
        m, d = self.model, self.data
        powered = self.powered
        fric = friction_forces(m, d)
        for i, (servo, phys) in enumerate(zip(self.servos, self.laws)):
            dof = self.dadr[i]
            angle, _ = self._encoder(i)
            omega = float(d.qvel[dof])
            d.ctrl[self.act[i]] = phys.torque(servo, angle, omega, self.pack_v if powered else 0.0)
            external = -d.qfrc_bias[dof] + d.qfrc_constraint[dof] - fric[dof]
            m.dof_frictionloss[dof] = phys.friction(float(d.qfrc_actuator[dof]), float(external), omega)
            m.dof_damping[dof] = XL330_M6.friction_viscous

    def fallen(self):
        """The base's rule, once it has stood: the seat and the stand-up both tilt past it. A later sit is a fall."""
        return self.stood and bool(super().fallen())

    def _relayed(self, method: str, args: dict | None, notify: bool) -> dict | None:
        message = {"jsonrpc": "2.0", "method": method, **({"params": args} if args else {})}
        return self.relayed(json.dumps({**message, **({} if notify else {"id": next(self.rpc_ids)})}).encode() + b"\n")

    def camera_frame(self, *, data=None) -> tuple[np.ndarray, np.ndarray]:
        """The site's axes are x forward and z up."""
        site = (self.data if data is None else data).site(self.view.prefix + "head_camera")
        return site.xpos, site.xmat.reshape(3, 3)

    def senses_index(self):
        return [{"name": "tof", "kind": "zones", "unit": "mm", "rows": RayFrames.ZONES, "cols": RayFrames.ZONES,
                 "field_deg": RayFrames.FIELD_DEG, "carried_by": "tof.stream, from tofd (VL53L8CX over SPI, 15 Hz)"},
                {"name": "imu", "kind": "imu", "fields": {"gyro": "rad/s", "game": "x y z"},
                 "carried_by": "the imu_to_dxl board at bus ID 200, read by robotd"},
                {"name": "head_imu", "kind": "imu", "fields": {"gyro": "rad/s", "accel": "m/s²", "game": "x y z"},
                 "carried_by": "head_imu.stream, from robotd (LSM6DSV16X over I2C)"},
                {"name": "joints", "kind": "joints", "names": list(mb.JOINT_NAMES),
                 "fields": {"position": "steps", "speed": "0.229 rpm"},
                 "carried_by": "the XL330s' Present_Position and Present_Velocity, read by robotd"}]

    def senses(self):
        mem = self.board.mem
        out = {"imu": {"gyro": rounded(lsm.from_counts(mem[md.BLOCK:md.BLOCK + 6], lsm.GYRO_UNIT), 4),
                       "game": rounded(lsm.from_game(mem[md.BLOCK + 6:md.BLOCK + 12]), 4)},
               "joints": {"position": [s.value("PRESENT_POSITION") for s in self.servos],
                          "speed": [s.value("PRESENT_VELOCITY") for s in self.servos]}}
        head = self.head.newest
        if head:
            units = {lsm.TAG_GYRO: ("gyro", lsm.GYRO_UNIT), lsm.TAG_ACCEL: ("accel", lsm.ACCEL_UNIT)}
            out["head_imu"] = {name: rounded(lsm.from_counts(head[tag], unit), 4)
                               for tag, (name, unit) in units.items() if tag in head}
            if lsm.TAG_GAME in head:
                out["head_imu"]["game"] = rounded(lsm.from_game(head[lsm.TAG_GAME]), 4)
        if self.tof.newest is not None:
            quarters, status = self.tof.newest
            out["tof"] = [round(q / 4) if s == TOF_VALID else None for q, s in zip(quarters, status)]
        return out

    def trunk(self) -> tuple[np.ndarray, np.ndarray]:
        """The trunk's true position and orientation (w, x, y, z): for a bench, never for the agent."""
        q = self.data.qpos[self.free:self.free + 7]
        return q[:3].copy(), q[3:].copy()

    def own_report(self):
        """A devices process that failed leaves its keys out."""
        out = {**RealtimeKit.own_report(self), "boot": {"boot_s": self.boot_steps * STEP_NS / 1e9},
               "pack_v": self.pack_v, "stood": self.stood}
        if self.host is not None:
            out.update(self.host.ask_kit({"report": True}) or {})
        if dropped := self.tables.stream(md.HEAD_SAMPLES).dropped:  # head samples the devices process had no room for
            out["head_imu"] = {"dropped": dropped}
        return out


for _method, _notify in (("robot.init", False), ("robot.enable", False), ("robot.move", True)):
    # these names have a dot, and the handler's name is the sheet's
    setattr(Kit, f"on_{_method}", lambda self, a, t, m=_method, n=_notify: self._relayed(m, a, n))


class Pilot(_Pilot):
    """Stands the duck up and walks it with robot.move, as its console does, against the walk's drift to the left.
    robotd stops the robot 500 ms after the last twist, so it is resent at 20 Hz.

    `VMAX`, the maker's gamepad's default, walks about 0.2 m/s and `FOLLOW_VMAX` 0.41. 0.9 and 1.0 have fallen."""

    VMAX, WMAX = 0.4, 1.0
    FOLLOW_VMAX = 0.8
    ARRIVE_M, ARRIVE_YAW, PASS_M = 0.25, 0.2, 0.2
    RESEND_S = 0.05
    ENABLE_AFTER_S, WALK_AFTER_S = 3.0, 6.0

    def reset(self, case, world, obs):
        super().reset(case, world, obs)
        self._limit_for(case)
        self.enable_at, self.walk_at = self.t + self.ENABLE_AFTER_S, self.t + self.WALK_AFTER_S
        self.pending.append({"verb": "robot.init"})

    def next_task(self, case, world, obs):
        self._limit_for(case)
        super().next_task(case, world, obs)

    def _limit_for(self, case) -> None:
        """Each task of a chain has its own limit."""
        self.VMAX = (self.FOLLOW_VMAX if self.inner.escort_for(case)
                     else self.inner.pace * type(self).VMAX)

    def drive(self) -> list[dict]:
        if self.enable_at is not None and self.t >= self.enable_at:
            self.enable_at = None
            return [{"verb": "robot.enable", "on": True}]
        return super().drive() if self.t >= self.walk_at else []

    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        return [{"verb": "robot.move", "vx": vx, "vy": vy, "vyaw": wz}]
