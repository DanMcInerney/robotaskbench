"""Pollen Robotics' Microduck (the beta): a 25 cm, 0.8 kg bipedal duck, its own daemons in the loop on the real-time
host.

**What runs**: the robot's own daemons 0.18.3, unmodified, `configd`, `updaterd`, `robotd`, `tofd` and `mediad`
(rtb/robots/microduck/os.py's `UNITS`), on the real clock in the robot's own container (docker/microduck.Dockerfile),
started by RTB's launcher in their units' order; the world, paced to the wall, answers their devices
(rtb/hosts/realtime/kit.py's `RealtimeKit`), in the devices process (rtb/hosts/realtime/devices.py), which answers from the
tables the physics and it share and so answers on time whatever a physics step is doing. The device side is
rtb/robots/microduck/devices.py's (its text has the tables); this kit is the physics' side of them:
- the Dynamixel bus at `/dev/ttyS2` is a real pty, which `robotd` opens and sets as it does the board's UART; the devices
  process holds its master and answers at the wire's times (`TtyBus` through `PtyLink`): the 15 XL330-M288-Ts at IDs 20 to
  24, 30 to 34 and 10 to 14 (rtb/kits/xseries.py's register files, with the EEPROM a built robot has) and the IMU board at
  ID 200 (rtb/robots/microduck/devices.py's `ImuBoard`). Below the bus, this kit: BAM's law of each servo
  (rtb/kits/xl330.py) on the body as v8's walking policy was trained on it (rtb/robots/microduck/body.py's `duck_spec`),
  writing each servo's Present items into its register file and reading its goals out;
- the ToF's spidev and the head IMU's i2c-dev are nodes of the device layer, served by the devices process (`Spi`, `I2c`):
  `tofd` on `/dev/spidev3.0` at the device tree's 8 MHz to the VL53L8CX model (rtb/kits/vl53l8cx.py), whose optics
  ray-cast the whole scene from the MJCF's `tof` site, here in each frame's first physics step (`Caster`), and `robotd`'s
  head-IMU thread on `/dev/i2c-3` at the RK3566's figures (100 kHz, a NACK's ENXIO, 32 bytes a hardware transaction) to
  the LSM6DSV16X model (rtb/kits/lsm6dsv16x.py) at 0x6A (assumed: the first address `robotd` tries), whose samples this
  kit takes at 60 Hz (`Sampler`). `/dev/i2c-0` and `-1` are there with nothing answering (§1.5);
- the system bus, which `configd` asks about the units it manages, is a socket on the volume that the devices process serves
  (`RealtimeBus`), reached by a symlink the image makes at `/run/dbus/system_bus_socket`.

**The camera**: the plant's renderer draws the head camera in the world's process, at
30 new pictures a second in every case (`CAMERA_HZ`, the stream's own rate, where other robots take the case's 5),
asked at the physics step each is due (rtb/mujoco/eye.py), not only at the plant's 50 ms ticks. It draws raw: each picture
goes to `RawPictures` on the renderer's thread, which turns it into `mediad`'s UYVY and writes it into a ring in the
volume (rtb/robots/microduck/camera.py). The robot's container's own unit, `feed` (rtb/robots/microduck/feed.py), sends
the newest each 1/30 s on loopback, where `mediad --sim-camera`, the handoff's stated change, reads it. With no camera
(a run that doesn't render) it sends a still grey frame: `webrtcsink` registers the robot as a producer only once it has
a frame, and a solver with no producer has no session, so no `control` channel and no robot. The camera's first picture,
of the scene as it's built, is in the ring before power-on, so the robot boots on a picture; the boot asks for no more,
and the episode asks from its first step. The render's view is the MJCF's `head_camera` *site*: +x forward, +y left, +z
up, which the maker's own `kinematics/src/head.rs` states as the real image's frame; the beta's camera is upright
(`Board::camera_mount_degrees`), so RTB draws that, at the 45 degrees vertical `mediad` publishes under the flag.

**The episode's start**: the duck is placed seated at
`REST_POSITION`, its servos unpowered, and the physics runs `SETTLE_NS` before power-on, so it comes to rest. At
power-on the servos and the IMU board have power and the units start; the world steps on the wall until the robot has
booted (the devices process is made once the settle is over, and answers from the first instant), and the physics' time
starts again at 0 at the ready line. `robotd` comes up limp, as on the robot: only a client's `robot.init` or `robot.enable`
powers the joints. **Booted** means what a solver needs: `robotd`'s control loop runs, its start-up register check passed,
and it found the head's chip, the ToF has ranged (its first frame is cast), and `mediad`'s signalling server has its
producer (its own log says so, so the world needs no network to know).

**Each physics step** (`control`): the host's wait for its moment on the wall, then the servos' Present values from the
joints, the IMU board's sample when one
is due (100 Hz, assumed: the board's rate and any bias it leaves are not published), the head chip's samples that have
fallen due and the ToF's frame if one has, then each servo's torque and its joint's friction for the step; and a picture
asked for when one is due. The system bus is turned by the devices process.

**RTB's relay** (`relay: true`, which only `kits.wire.relayed` sets, on every unsealed run: a pilot's, a tools-mode
solver's, a replay's or a cheater's): RTB's own small program on the robot's computer (`RELAY_UNIT`, the kit's
reference unit), which takes the robot's commands from RTB's tools, `robot.init`, `robot.enable` and `robot.move`, over
its socket in the volume (`Relay`) and passes each line to `robotd`'s own JSON-RPC socket, `/run/robotd.sock`, as a
client on the robot's computer speaks it (the maker's console reaches it through `mediad`). It sends nothing back, so an
agent driving it learns nothing the sheet doesn't give: `robotd`'s answers go in the relay's own log. A sealed run never
has it, so the tools' commands are refused there: a sealed solver calls `robotd` through `mediad`'s `control` channel,
as an owner does.

**The pack voltage** is the robot option `pack_v`, the
servos' supply.

**Not modelled yet:** systemd's restarts (the launcher starts each unit once), and the reboot and power-off: logind's
stand-in refuses them with a D-Bus error (`microduck.os.POWER`), so `configd`'s connection stays up and nothing dies.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from rtb.hosts.realtime import REFERENCE, ROOT, I2c, Limits, Realtime, Serial, Spi, Unit
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.kits import lsm6dsv16x as lsm
from rtb.kits.base import refuse, rounded
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet, StateField
from rtb.kits.surfaces import floors_of
from rtb.kits.vl53l8cx import SPI_DT_HZ, SPI_PATH, Caster, RayFrames, ReturnFrames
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
SETTLE_NS = 2_000_000_000  # the physics alone before power-on (assumed: the module's text)
PACK_V = 7.4
IMU_PERIOD_NS = 10_000_000  # 100 Hz
IMU_STEPS = IMU_PERIOD_NS // STEP_NS
# robotd's log once its start-up check has passed. Not its "motor registers already correct", which a start that came round
# again never says: a first ping answered late has it call the servos missing, ping them all again a second later and go on
# as ever, and the world had stood 120 s waiting for those words (4 of 7 camera boots on a Linux machine, 9 November).
LOOP_RUNNING = "control loop running"
HEAD_IMU_FOUND = "head IMU found"  # robotd's log when its bring-up of the chip has passed
I2C_HZ = 100_000  # the beta's i2c3 has no clock-frequency: the kernel's default
ENXIO = 6  # Linux's: the RK3566's NACK
RK3566_I2C_CHUNK = 32  # bytes a hardware transaction
# Upright seats overlap the walking tilt. The model's trunk is ~100 mm above the feet
# with extended legs and only ~20 mm above them in REST_POSITION.
STOOD_UP_Z = 0.9
STAND_RISE_M = 0.07
STAND_STEPS = round(0.05 / mb.STEP_S)
FEED ="/opt/rtb/microduck/feed.py"  # in the robot's image
PRODUCER = b"registered as [Producer]"  # mediad's signalling server, once webrtcsink has a frame
BOOT_CHECK_EVERY = 50  # steps between looks at the units' logs in the boot
MEMORY = "2g"  # the board's (assumed)
# New pictures a second, in every case (`Camera.hz`): the stream's own rate, so each of mediad's frames is a new
# picture. Measured with four stacks at once on MuJoCo's classic renderer: 0.94 to 0.95 of the
# rate drawn, 1.03 to 1.08 CPU-s/s a stack against 0.64 to 0.66 at 5, no void and no second over 75 ms late. The case's camera stays at its 5 for every other robot.
CAMERA_HZ = 30.0
ROBOTD_SOCKET = "/run/robotd.sock"  # in the robot's container: robotd's own (rtb/robots/microduck/os.py's UNITS)
RELAY_SOCKET = f"{ROOT}/{REFERENCE}/relay.sock"  # in the volume: RTB's relay's (the module's text)

ENV = {"PATH": mos.PATH, "HOME": "/root", "LANG": "C.UTF-8"}  # root's, as the units run (`User=root`)
UNITS = (Unit("feed", ("python3", "-I", FEED), "root"),
         *(Unit(spec.name, spec.argv, "root", dict(spec.env)) for spec in mos.UNITS if spec.runs))
NODES = (Serial(BUS_PORT, "dialout"),
         Spi(SPI_PATH, "root", device_tree_hz=SPI_DT_HZ),
         *(I2c(path, "root", bus_hz=I2C_HZ, nack_errno=ENXIO, chunk_bytes=RK3566_I2C_CHUNK)
           for path in (HEAD_IMU_BUS, *EMPTY_I2C_BUSES)))
# RTB's relay, an unsealed run's own program on the robot's computer (the module's text): it takes the kit's link on
# its socket in the volume and passes each byte to robotd's socket, connecting again when robotd has gone; what robotd
# answers goes in its own log, and nothing goes back. It ends, 0, once the kit closes its link at the run's end. A
# sealed run never starts it, and its source is here, so the robot's image has no such file.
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
# The gate's (rtb/hosts/realtime/gate.py), calibrated on the spike's 166 walks, judged as the gate judges them. `robotd`
# writes its bus 100 to 102 times a second when well. Of 65 walks that stood with no second over 75 ms late, the most
# answers in a row later than 27 ms was 2; the two that fell with none had 72 and 30 writes in their worst second, and
# of the 65 only a robot held to 0.2 CPU (59) went under 75. `wait_ms` is robotd's own 30 ms read timeout, less 2 ms for what the
# world's clock doesn't see. The sync read's status, 2.64 ms on the wire (§2.5), is inside it.
LIMITS = Limits(lag_ms=75.0, loop=BUS_PORT, loop_hz=75, wait_ms=28.0, late_run=4)
# A reference's time to success against its baseline's (`Realtime.time_band_rel`, rtb/testing/baselines.py's `time_band`), as a
# share of the baseline's own time, since the reruns spread with the time the robot walks. Measured with 12 reruns of h1-go and h1-dock (seeds 0, 1, 2, 100, 101 and 102; 0 voids, worst lag 8.4 to 19.6 ms,
# success and every count equal), on the real-time host beside other stacks. Time to success (s), rerun / baseline:
#   seed      0            1            2            100          101          102
#   h1-go     43.25/45.6   46.2/43.9    43.1/42.85   45.9/42.45   45.9/45.9    45.75/45.35
#   h1-dock   76.55/78.85  80.6/77.25   76.4/81.15   81.55/81.35  76.15/83.35  77.2/76.25
# h1-go's worst difference is 3.45 s of about 45 s (seed 100), h1-dock's 7.2 s of about 83 s (seed 101). An absolute band by
# the usual rule (2.5 x the worst difference, 18.0 s) would be loose on h1-go and could flake on the 300 s Cover cases; the
# same rule applied relatively, 2.5 x the worst relative difference, 7.2 / 83.35 = 8.64%, is 21.6%, rounded up to 22%. A
# test tolerance, not a validity limit: success and the safety counts still match exactly. The other robots keep theirs.
TIME_BAND_REL = 0.22
# The daemons the robot's own API reaches (API 47: robotd's and tofd's JSON-RPC, configd's and updaterd's calls through
# robotd, mediad's WebRTC session), which the robot has no login to reach otherwise. A solver's call can end one, so its
# death on a healthy host counts against the solver as a login's would (same policy as the Burger's;
# rtb/hosts/realtime/gate.py). RTB's own units, `feed` and the relay, are not in it.
API_DAEMONS = ("robotd", "configd", "mediad", "tofd", "updaterd")
# The devices process's share of a CPU, which a trial of a kind never measured is counted at with its world (`world_cpus`): it used 0.06
# of one walking the duck for 82 s (3.58 CPU s in the last 60 s of a quiet run, 4.98 in all with its start's imports, 12
# November), rounded up to 0.1
DEVICES_CPUS = 0.1
REALTIME = Realtime("microduck", cpus=mos.CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV,
                    reference_units=(RELAY,), limits=LIMITS, time_band_rel=TIME_BAND_REL, docker_args=cam.DOCKER_ARGS,
                    scored_deaths=API_DAEMONS, world_cpus=DEVICES_CPUS)

SHEET = Sheet(
    id="microduck",
    # Its reference's time over a way (rtb/core/estimate.py): least squares over the 221 Go, Dock and Find tasks
    # recorded for it in tests/baselines/ on 27 November 2026 whose ways the case's people keep clear of, and the
    # `margin` that puts the estimate over every one of them with a tenth to spare. A `find_s` under nothing is what
    # the fit takes back of the reference's wait for a thing that is a mover, counted in full (`estimate._wait_s`).
    # `python -m rtb dev pace --robot microduck` gives these numbers again from the baselines in the tree, and how they
    # stand.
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
               "(rtb/kits/xl330.py)", "V/M", tools=False),
        Sensor("imu", "imu", "LSM6DSV16X on the imu_to_dxl board at bus ID 200: gyro and game rotation", 100.0,
               "the trunk's rate with the gyro's typical noise and its orientation, through the board's registers "
               "(rtb/robots/microduck/body.py, rtb/kits/lsm6dsv16x.py)", "V/M", tools=False),
        Sensor("head_imu", "imu", "LSM6DSV16X on the face board, read by robotd over I2C: gyro, accelerometer and "
               "game rotation, served as head_imu.stream", 60.0,
               "the head's rate and specific force with the datasheet's typical noise and its orientation, through "
               "the chip's registers and FIFO (rtb/kits/lsm6dsv16x.py)", "V/M", tools=False),
        Sensor("tof", "ToF", "VL53L8CX in the head, read by tofd over SPI: 8 x 8 zones over 45 x 45 degrees, to 4 m, "
               "served as tof.stream", 15.0,
               "ray-casts into the scene from the MJCF's tof site with the datasheet's noise, through the chip's "
               "registers (rtb/kits/vl53l8cx.py)", "V/M", tools=False),
    ),
    state=(
        StateField("robot.state", "robotd's state stream: joints, IMU, odometry, health", "SI", 50.0, wire=False,
                   tools=False),
    ),
    cameras=(Camera("head", "the head camera's video: H.264 at 1280 x 720, 30 frames a second, from mediad over "
                    "WebRTC, and a PNG of the next frame at GET /frame; on the beta, about 85 x 55 degrees with "
                    "strong barrel distortion", 45.0, "jaw_soft", (0.0, 0.0, 0.0), 0.0, cam.WIDTH, cam.HEIGHT,
                    ev="V/M", hz=CAMERA_HZ, real_hz=CAMERA_HZ),),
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
    """Each DOF's force from its own frictionloss constraint in the last solve (BAM's mjlab backend strips it from
    the external torque: rtb/kits/xl330.py)."""
    out = np.zeros(model.nv)
    n = data.nefc
    rows = np.flatnonzero(data.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
    np.add.at(out, data.efc_id[rows], data.efc_force[rows])
    return out


class Kit(RealtimeKit):
    sheet = SHEET
    PICTURES_FIXED_SIZE = True
    REALTIME = REALTIME
    KIT_OPTIONS = RealtimeKit.KIT_OPTIONS | {"pack_v"}
    RELAY_SOCKET = RELAY_SOCKET  # robotd's JSON-RPC lines, as its client sends them
    RELAY_REPORTS_SENT = True
    radius = 0.12
    half_height = 0.13
    root = "trunk_base"
    # looking down, its own body and feet. The head's shell and lens, whose mesh a ray along the site's +x meets at 8.5
    # mm, are inside the render's 3 cm near clip, so it leaves out no `camera_housing`: they stay in the light's way, as
    # the real head does
    camera_sees_self = True
    PHYSICS_CALIBRATED = ("ToF returns",)  # vl53l8cx.py's `ReturnFrames`: through glass met askew, a dark target seen nearer

    # The balloon duel's (rtb/mujoco/attachments.py), in the trunk's frame (its top 0.07 m up), as probed: the balloon on a
    # 15 cm stalk leaning back from the trunk's top behind the neck, its centre 0.43 m above the floor standing; the
    # needle's mast beside the head, off the centre line, where the head's shell does not meet it, the tip 0.11 m ahead.
    # 8 g; it stands up and walks with them, at about 93% of its bare speed, and past 24 g it stops standing up.
    ATTACHMENTS = duel_kit("trunk_base", stalk_from=(-0.03, 0.0, 0.07), balloon_at=(-0.10, 0.0, 0.31),
                           mast_from=(0.0, 0.06, 0.07), needle_tip=(0.11, 0.06, 0.31))

    def build(self, scene, prefix, pos, yaw):
        child = self.fitted(mb.duck_spec(physics=self.physics))
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def set_supply(self, fraction: float) -> None:
        self.pack_v = self.nominal_v * fraction

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        if round(self.control_dt * 1e9) != STEP_NS:
            raise ValueError(f"the Microduck steps at {STEP_NS / 1e6:g} ms, not {self.control_dt * 1e3:g} ms")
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
        # the head chip's samples and the ToF's frames are taken here and handed over in the tables, to the chips in the
        # devices process (the module's text)
        self.head = lsm.Sampler(lsm.SiteImu(model, data, prefix + mb.HEAD_CHIP, prefix + mb.HEAD_CHIP_GYRO,
                                            prefix + mb.HEAD_CHIP_ACCEL, lsm.ODR_HZ, rng.spawn(1)[0]),
                                self.tables.sample(md.HEAD_FIFO), self.tables.stream(md.HEAD_SAMPLES))
        site, tof_rng = model.site(prefix + "tof").id, rng.spawn(1)[0]
        frames = (ReturnFrames(model, data, site, tof_rng, floors_of(self.world.name)) if self.physics == "calibrated"
                  else RayFrames(model, data, site, tof_rng))
        self.tof = Caster(frames,
                          self.tables.sample(md.TOF_RANGING), self.tables.sample(md.TOF_FRAME))
        self.camera_site = model.site(prefix + "head_camera").id
        # the servos' and the IMU board's register files are the tables', set up here, before the devices process exists, and
        # then the physics' Present items and the program's writes over the bus
        self.servos = [md.Servo(sid, mem=self.tables.registers(md.servo_file(sid)), RETURN_DELAY_TIME=0, BAUD_RATE=3,
                                PWM_SLOPE=255, SHUTDOWN=52, HOMING_OFFSET=mb.BUILT_HOMING.get(sid, 0)) for sid in mb.JOINT_IDS]
        self.laws = [XL330(built=mb.BUILT_HOMING.get(sid, 0)) for sid in mb.JOINT_IDS]
        self.board = md.ImuBoard(mem=self.tables.registers(md.IMU_BOARD))
        self.powered = False  # the servos' supply: the devices process's bus is powered from its making, at power-on
        self.boot_record: dict = {}
        self.rpc_ids = itertools.count(1)
        self.feet = {model.geom(prefix + name).id for name in mb.FEET}
        self.stance_steps = 0
        self.stood = False
        self._seat()

    def _seat(self) -> None:
        """The duck as a person sets it down: seated at `REST_POSITION`, its lowest collision point on the floor."""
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

    PICTURES_RAW = True  # drawn raw: `mediad`'s frames are made from the renderer's RGB, and the plant keeps no JPEG of its own

    def ring_pictures(self, crossing):
        """The head camera's pictures, raw into the ring as `mediad`'s UYVY (the module's text; the base owns the rest)."""
        return RawPictures(crossing)

    # ---------------------------------------------------------------- the boot
    DEVICES = md.__name__  # the buses, the chips and the system bus are the devices process's (the module's text)

    def layout(self):
        return md.layout(mb.JOINT_IDS)

    def devices_config(self, seed):
        """What the devices process is made with (rtb/robots/microduck/devices.py's `make`): the system bus's socket in the volume, and the
        units it answers for."""
        return {"system_bus": str(Path(self.volume) / BUS_DIR / "system_bus_socket"),
                "units": [u.name for u in self.REALTIME.units]}

    def start(self, case, seed):
        for _ in range(SETTLE_NS // STEP_NS):  # set down, unpowered
            self._drive()
            diverged.step(self.model, self.data)
        self.powered = True
        self.data.time = 0.0
        self._sense()  # the registers hold the body as it rests, before any program reads them
        super().start(case, seed)
        self.boot_record = {"settle_s": SETTLE_NS / 1e9, "boot_s": self.steps * STEP_NS / 1e9, "seed": seed}

    def booted(self, host) -> bool:
        if self.steps % BOOT_CHECK_EVERY:
            return False
        robotd = host.log("robotd")
        return (LOOP_RUNNING.encode() in robotd and HEAD_IMU_FOUND.encode() in robotd and self.tof.cast_n > 0
                and PRODUCER in host.log("mediad"))

    # ---------------------------------------------------------------- each physics step
    def step_body(self, moment) -> None:
        self._sense()
        if self.steps % IMU_STEPS == 0:  # the robot's own steps, from power-on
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
        """Servo `i`'s encoder: its hinge's angle and speed plus its play's."""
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
        """Each servo's torque for the coming step, and its joint's friction (rtb/kits/xl330.py)."""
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
        """For the referee's falls: the base's rule, from the first time it has stood. The seat can be upright or
        tipped, and its own stand-up passes through a tilt past level. Neither is a fall. A
        sit after that (`robot.rest`) counts as one."""
        return self.stood and bool(super().fallen())

    # ---------------------------------------------------------------- RTB's relay (the module's text)
    def _relayed(self, method: str, args: dict | None, notify: bool) -> dict | None:
        if not self.options.get("relay"):
            return refuse(f"{method} goes through RTB's relay on the robot, which only an unsealed run has: a sealed "
                          "solver calls robotd through mediad's `control` channel")
        if why := self.relay.reach():  # before an id is drawn: a line that can't go takes none
            return refuse(why)
        message = {"jsonrpc": "2.0", "method": method, **({"params": args} if args else {})}
        why = self.relay.send(json.dumps({**message, **({} if notify else {"id": next(self.rpc_ids)})}).encode() + b"\n")
        return refuse(why) if why else None

    # ---------------------------------------------------------------- reads
    def camera_frame(self, *, data=None) -> tuple[np.ndarray, np.ndarray]:
        """The MJCF's `head_camera` site, whose axes are the camera's, x forward and z up (the module's text)."""
        d = self.data if data is None else data
        return d.site_xpos[self.camera_site], d.site_xmat[self.camera_site].reshape(3, 3)

    def senses_index(self):
        """The ToF's newest frame, the trunk board's and the head chip's newest samples and the servos' registers, as
        robotd and tofd read them (rtb/record/senses.py)."""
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
        """The trunk's true position and orientation (w, x, y, z): a bench's truth, never the agent's."""
        q = self.data.qpos[self.free:self.free + 7]
        return q[:3].copy(), q[3:].copy()

    def own_report(self):
        """The plant's side and the devices process's, which `ask_kit` fetches (rtb/robots/microduck/devices.py's `asked`): a process that has
        failed leaves out its keys, and the gate says so."""
        out = {**RealtimeKit.own_report(self), "boot": self.boot_record, "pack_v": self.pack_v, "stood": self.stood}
        if self.host is not None:
            out.update(self.host.ask_kit({"report": True}) or {})
        if dropped := self.tables.stream(md.HEAD_SAMPLES).dropped:  # head samples the devices process had no room for
            out["head_imu"] = {"dropped": dropped}
        return out

    def save(self, out_dir) -> None:
        RealtimeKit.save(self, out_dir)
        if self.pictures is not None:  # the newest picture as drawn, which `GET /frame` is held to (`RawPictures`)
            self.pictures.save_last(out_dir)



for _method, _notify in (("robot.init", False), ("robot.enable", False), ("robot.move", True)):
    # the sheet's name is the handler's (`KitAdapter.command`), and these names have a dot
    setattr(Kit, f"on_{_method}", lambda self, a, t, m=_method, n=_notify: self._relayed(m, a, n))


class Pilot(_Pilot):
    """Stands the duck up and walks it with robot.move, as its console does: `robot.init` at once, `robot.enable` when
    the stand-up has settled and the twist from `WALK_AFTER_S`, resent at 20 Hz (robotd stops the robot 500 ms after the
    last one). What it closes the loop on is the truth, and the walk's own drift to the left is what it steers against.

    `VMAX` is the 0.4 m/s the maker's gamepad default calls what the policy follows well, and it walks about 0.2 m/s
    there. An agent that follows someone (its `escort_for` the task: the track reference's `escort`) keeps up with a 0.45 m/s walker, so it asks
    for `FOLLOW_VMAX`, which walks 0.41 m/s. Commands of 0.9 and 1.0 have fallen on Follow's seeds. The limit is each task's, as it is given: a chain's later Follow is walked at `FOLLOW_VMAX`, and the
    task after a Follow at `VMAX` again. A chain whose Follow came after a Cover kept the Cover's on two DGX Sparks
    (29 November 2026): 0.2 m/s behind a 0.45 m/s walker, on every seed."""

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
        """The walk's limit for `case`'s task (its first, for a whole chain): `FOLLOW_VMAX` where the agent follows
        someone, else the pace's share of `VMAX`, as the pilot's reset sets it (the class's text)."""
        self.VMAX = (self.FOLLOW_VMAX if self.inner.escort_for(case)
                     else getattr(self.inner, "pace", 1.0) * type(self).VMAX)

    def drive(self) -> list[dict]:
        if self.enable_at is not None and self.t >= self.enable_at:
            self.enable_at = None
            return [{"verb": "robot.enable", "on": True}]
        return super().drive() if self.t >= self.walk_at else []

    def velocity(self, vx, vy, vz, wz) -> list[dict]:
        return [{"verb": "robot.move", "vx": vx, "vy": vy, "vyaw": wz}]
