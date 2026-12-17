"""The Pupper v3 on the real-time host: the maker's whole stack, unmodified and on the real
clock, in the robot's own container, and in the world's its boards, motors and body (rtb/robots/pupper/board.py), in a
case's house, stepped on the wall; the hub is the devices process's (rtb/robots/pupper/devices.py). An episode runs it
through the kit (rtb/robots/pupper/kit.py's `Kit`, on `RealtimeKit`) and the seal.

**The boards are mailboxes.** A frame of the maker's 520 Hz loop never waits on the world, so `publish` is `Board._reply` at the
step's start, and `command` is `Board.message`'s work on a frame, less the reply: a command takes effect at the step that sees
it. The settings no maker's code sends are refused where the mailbox is, in rtdev.c, as `Board`'s own transfer does. A value no
motor can act on is `Board.apply`'s to refuse (`bad_commands`), so it can't raise inside a physics step. The memory is the
physics process's (rtb/hosts/realtime/mailbox.py), and `Boards` is its plant side.

**The hub is a round trip** at `PI5_I2C_1`'s address and figures, answered by the devices process from the truth `ScenePupper`
writes at each step's start (`pupper.devices.IMU`), so a step that is late makes its reports old and never late. Its queues are
bounded there, against a login's flood.

**The login** is the distribution's `sshd`, started after the maker's programs (`SSHD`), and `pi` has `sudo`, as on the robot. Where RTB drives the robot itself it adds its own node, the drive's relay
(rtb/kits/drive.py, from the manifest's `drive`), which switches the walking policy on at the first velocity and
publishes each on /cmd_vel.

**The camera**. The robot's
is an IMX296 behind a 222 degree fisheye, read by `camera_ros`'s `camera_node` at 1400 x 1050, 5 frames a second, which needs
the Raspberry Pi's libcamera and a camera. Here the world draws it, from the body's `camera` site (`body`), and RTB's own
node stands in `camera_node`'s place in the launch's order (`CAMERA`, rtb/kits/ros_camera_feed.py): it publishes
`camera_node`'s /camera/image_raw, /camera/image_raw/compressed and /camera/camera_info from the pictures the world writes
into the ring in the camera's volume, which the robot's container reads and cannot write (rtb/hosts/realtime's `PICTURES`;
rtb/kits/picture_ring.py), each stamped with the robot's clock at the instant it shows. On a run
with no camera it publishes nothing.
- **The lens is the deviation.** MuJoCo draws a pinhole, and no pinhole sees 222 degrees. RTB draws the one whose centre has
  the real lens's scale, the maker's own calibration's 228.81 pixels a radian (`CAMERA_FOCAL_PX`): 132.9 degrees high and
  143.8 wide (`CAMERA_FOVY_DEG`), so a thing ahead is as many pixels across as on the robot, and what the real lens sees
  past that, to the sides, behind and of its own legs, is not drawn. Away from the centre a pinhole stretches what a fisheye
  squeezes. /camera/camera_info says what was drawn: a pinhole of that focal length, with no distortion. That is look basic's,
  every case's by default. **Under a case's look calibrated** the world draws the fisheye itself, by the maker's calibration
  (`CAMERA_LENS`, rtb/mujoco/lens.py), all 222 degrees of it, and camera_info says so: the double-sphere model, its D the
  model's xi and alpha (rtb/kits/ros_camera_feed.py). The robot's own body is still not drawn, so at the circle's rim,
  where the real lens would see the body's front and the forelegs, the world beyond them is drawn: the lens is 4 mm ahead
  of the body's face, inside the render's 3 cm near clip (rtb/render/model.py's `NEAR_M`), which would cut holes in it.
- **The mount is assumed**: the middle of the body's front face, 4 mm ahead of it, level (`CAMERA_POS`, in `base_link`'s
  frame). The maker's description has no camera frame (read at the pin: no camera in pupper_v3_description but the MJCF's
  `tracking_cam`), and the frame id is `camera_node`'s default, `camera` (read in camera_ros at `ac71910`: rtb/kits/ros_camera_feed.py's text).
- **Not modelled**: the sensor's exposure, noise and readout time (a frame is the world at one instant, published when
  drawn), and `camera_node`'s /diagnostics.

**What boots is the launch table's whole set**, in the table's order, as the robot's service starts it (`FULL_SET`). The boot's
end, the episode's 0 (the design's §1): every spawner has exited 0 and a second has gone by, with the boards' frames arriving and
the body at rest as it was set down. A spawner's exit says nothing of the buses: a controller manager that couldn't open one
says so in its log and goes on.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

from rtb.core.world import REPO
from rtb.hosts.realtime import PICTURES, REFERENCE, ROOT, BootFailed, I2c, Limits, Mailbox, Realtime, Unit
from rtb.kits import bno08x, drive, ros_camera_feed
from rtb.mujoco.lens import DoubleSphere
from rtb.robots import robot

from . import board as pb

if TYPE_CHECKING:
    from rtb.hosts.realtime.kit import Moment

TABLE = REPO / "docker" / "pupper" / "launch" / "launch.json"
FULL_SET = (  # the table's rows RTB runs, in the order the launch starts them; hailo has no device behind it, and camera_ros's row is `CAMERA`'s
    "robot_state_publisher-1", "ros2_control_node-2", "spawner-3", "spawner-8", "spawner-9", "spawner-4", "spawner-5",
    "spawner-6", "spawner-7", "foxglove_bridge-10", "estop_controller-11", "joy_linux_node-12", "teleop_node-13",
    "cmd_vel_mux_node-15", "bag_recorder_node-16", "imu_to_tf_node-17", "animation_controller_py-18", "throttle-19",
)
SETUP = (". /opt/ros/jazzy/setup.sh && . /opt/rtb/ros2_control/install/local_setup.sh && "
         ". /home/pi/pupperv3-monorepo/ros2_ws/install/local_setup.sh")
ENV = {"HOME": "/home/pi", "USER": "pi", "LANG": "C.UTF-8", "PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "ROS_LOCALHOST_ONLY": "1"}
HOME = "/home/pi"
# The camera (the module's text). The picture is camera_ros's, by the launch's parameters (docker/pupper/launch/params:
# `camera`'s width, height and FrameDurationLimits of 200000 us)
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_HZ = 1400, 1050, 5.0
CAMERA_FOCAL_PX = 228.81  # the real lens at its centre: fx = fy of the maker's double-sphere calibration
# The real lens whole, as its maker calibrated it, which a case's look calibrated draws
# (rtb/mujoco/lens.py): its whole 222 degrees, the circle's radius 442 pixels, all of it within the picture
CAMERA_LENS = DoubleSphere(fx=CAMERA_FOCAL_PX, fy=CAMERA_FOCAL_PX, cx=680.0, cy=479.0, xi=-0.00092, alpha=0.62007,
                           field_deg=222.0, width=CAMERA_WIDTH, height=CAMERA_HEIGHT)
CAMERA_FOVY_DEG = round(math.degrees(2 * math.atan(CAMERA_HEIGHT / 2 / CAMERA_FOCAL_PX)), 1)  # the pinhole of that scale: 132.9
CAMERA_SITE, CAMERA_POS = "camera", (0.155, 0.0, 0.06)  # on base_link, whose mesh's front face is at x 0.151 (assumed mount)
CAMERA_LOOKS_HZ = 100.0  # the node's looks at the ring a second: a picture waits 10 ms at most to be published
CAMERA_NAMESPACE, CAMERA_FRAME = "/camera", "camera"
CAMERA_BEFORE = "cmd_vel_mux_node-15"  # the table's row after its absent `camera_node-14`, whose place RTB's node takes
CAMERA = Unit("camera", ros_camera_feed.argv(PICTURES, CAMERA_NAMESPACE, CAMERA_FRAME, CAMERA_WIDTH, CAMERA_HEIGHT,
                                            CAMERA_LOOKS_HZ, CAMERA_FOVY_DEG), "pi", cwd=HOME)
NODES = (*(Mailbox(path, "spi", pb.FRAME_BYTES, pb.FRAME_NS, pb.SPI_HZ, pb.SPI_MODE, pb.SPI_BITS) for path in pb.SPI_NODES),
         I2c(group="i2c", **bno08x.PI5_I2C_1))
# The login: the distribution's sshd, as root, started last as the robot's systemd starts ssh.service beside
# robot.service. It makes this episode's host key and the solver's key in the robot's own /run (docker/pupper/sshd.sh), where the world
# can't see them, for the seal to hand on. The cut is the network's, so it and its logins run on after it, with no way out.
SSHD = Unit("sshd", ("/bin/sh", "/etc/rtb/pupper/sshd.sh"), "root")
# In the robot's container: `id_ed25519`, the solver's key, `host_key.pub`, and `ready` once both keys are written, just
# before sshd starts
LOGIN_DIR = "/run/rtb-login"
REFERENCE_SOCKET = f"{ROOT}/{REFERENCE}/pilot.sock"
LIMITS = Limits(loop=pb.SPI_NODES[0], loop_hz=450)  # the gate's: board 0's frames, at least 493 a second in every healthy run (H)
# The devices process's share of a CPU, which a trial of a kind never measured is counted at with its world (`world_cpus`): it used 0.066
# of one walking the Pupper (3.93 CPU s in the last 60 s of a quiet 76 s walk, the driver reading the hub 725 times a second,
# 12 November), rounded up to 0.1
DEVICES_CPUS = 0.1
# Of its stacks whose world draws the camera (every sealed run, since 27 November 2026), one at a time is all that
# has been run (until 1 December 2026 a machine was held to that). Measured so, on a Spark, one stack at a time: 5.0
# pictures a second of 1400 x 1050 drawn in 10 to 18 ms each, the world's worst second 7 ms late against the gate's 75, the
# reference's time within 0.25 s of its baseline, the world 0.06 to 0.11 CPU and 1.9 GiB over a stack that draws none.
# Not measured: two or more at once. LeKiwi's four camera stacks at once voided two (its kit's text). How many run
# at once is the machine's keeper's to say now, from what its trials used (rtb/keeper/room.py); four at once of the
# stacks that draw none (a reference's, a baseline's) is the number every Pupper run was counted at before it.
# A reference's time to success against its baseline's, either way (`Realtime.time_band_s`): on 5 November, 12 reruns of the
# baselines' seeds on h1-go and h1-dock, at two stacks at once beside other work, came 0 to 0.4 s off (h1-dock test seed 100, 52.9 s
# against 52.5 s), and 1.0 s is 2.5 times that.
TIME_BAND_S = 1.0

FREE_JOINT, DROP_Z, PREFIX = "world_to_body", 0.28, "robot/"  # set down from there, in the scene
REST_Z, REST_TOLERANCE = 0.073, 0.006  # where the unpowered body settles, folded on the floor (basic ~0.072, calibrated ~0.0756)
SUBSTEPS = pb.STEP_NS // pb.SUBSTEP_NS  # the physics' substeps in a step, at whose start the IMU's truth is written
SETTLED_NS = 1_000_000_000  # from the last spawner's exit to the boot's end
BOOT_BOARD_HZ = 100  # each board's frames in the boot's last whole second, of its 520: they're talking, however loaded the host
FRAME_PAD = bytes(pb.FRAME_BYTES - pb._REPLY.size)


def realtime() -> Realtime:
    """What the kit declares (the contract's `REALTIME`), on the host: the launch table isn't in the world's image."""
    rows = {row["name"]: row for row in json.loads(TABLE.read_text(encoding="utf-8"))["processes"]}
    units = tuple(unit for name in FULL_SET for unit in (
        *((CAMERA,) if name == CAMERA_BEFORE else ()),
        Unit(name, tuple(rows[name]["cmd"]), "pi", cwd=HOME, ends=name.startswith("spawner-"))))
    # it ends by itself, 0, once the kit closes its link at the run's end: the gate's `died` is for a program that shouldn't
    reference = drive.unit(robot("pupper").drive, REFERENCE_SOCKET, "pi", HOME)
    return Realtime("pupper", cpus=4, memory="8g", nodes=NODES, units=(*units, SSHD), env=ENV, setup=SETUP, reference_units=(reference,),
                    login=LOGIN_DIR, limits=LIMITS, time_band_s=TIME_BAND_S, world_cpus=DEVICES_CPUS)


def body():
    """The maker's model as RTB runs it (`pupper.board.body_spec`), without its own floor, light, camera and keyframe, for a
    case's scene, and with the robot's camera's place on it, a site with the camera's axes, x forward and z up (the
    module's text): a site weighs nothing."""
    child = pb.body_spec()
    for element in (child.geom("floor"), child.geom("floor_visual"), child.light("spotlight"), child.camera("tracking_cam"),
                    child.key("home")):
        child.delete(element)
    child.body("base_link").add_site(name=CAMERA_SITE, pos=CAMERA_POS)
    return child


class ScenePupper(pb.Pupper):
    """`pupper.board.Pupper` in a case's scene, its names under `prefix`. It writes the IMU's truth to `imu` (a `Sample` of the
    tables, rtb/robots/pupper/devices.py) at each step's start; the hub that reads it is the devices process's."""

    def __init__(self, model, data, prefix: str = PREFIX, *, imu):
        import mujoco

        self.model, self.data = model, data
        self._imu = imu
        self.free = int(model.joint(prefix + FREE_JOINT).qposadr[0])
        self._joint = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0]).removeprefix(prefix): a
                       for a in range(model.nu) if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a).startswith(prefix)}
        self._qpos = {name: int(model.jnt_qposadr[model.actuator_trnid[a, 0]]) for name, a in self._joint.items()}
        self._dof = {name: int(model.jnt_dofadr[model.actuator_trnid[a, 0]]) for name, a in self._joint.items()}
        self._sensors = tuple(int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, prefix + s)])
                              for s in ("body_quat", "body_gyro", "body_acc"))
        self.boards = pb.boards(self.joint)
        self.motors = [m for board in self.boards for leg in board.motors for m in leg]
        self._drive = [(m, self._qpos[m.joint], self._dof[m.joint], self._joint[m.joint]) for m in self.motors]
        self._newest = 0  # the step whose start `imu` holds
        self._power_on()

    def _power_on(self) -> None:
        import mujoco

        self.data.qpos[self.free + 2] = DROP_Z
        self.data.ctrl[:] = 0.0
        for _ in range(round(pb.SETTLE_S * 1e9 / pb.SUBSTEP_NS)):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        for m in self.motors:
            m.theta0 = float(self.data.qpos[self._qpos[m.joint]])
        mujoco.mj_forward(self.model, self.data)
        self._write_truth()

    def _write_truth(self) -> None:
        truth = self._sensed()
        self._imu.write(*truth.orientation, *truth.rate, *truth.specific_force)

    def drive(self, moment: Moment) -> None:
        """Before the substep that starts at `moment` (a substep is the physics' step): the boards' commands in force by
        then, the motors' torques in `ctrl`, and, at the start of a millisecond of substeps, what the hub's sensors feel.
        A jump in the clock (the boot's end to the episode's first step) holds the newest truth across it."""
        import mujoco

        t_ns = moment.t_ns
        if moment.step % SUBSTEPS == 0:
            k = t_ns // pb.STEP_NS
            if k > self._newest:
                mujoco.mj_forward(self.model, self.data)
                self._write_truth()
                self._newest = k
        for board in self.boards:
            board.apply(t_ns)
        qpos, qvel, ctrl = self.data.qpos, self.data.qvel, self.data.ctrl
        for m, q, d, a in self._drive:
            ctrl[a] = m.torque(qpos[q], qvel[d])


class Boards:
    """The kit's side of the mailboxes (rtb/hosts/realtime/mailbox.py's `Boxes`), and the boot's end."""

    def __init__(self, robot: Realtime, pupper: ScenePupper):
        self.robot, self.pupper = robot, pupper
        self._boards = dict(zip(pb.SPI_NODES, pupper.boards))
        self._spawned_ns: int | None = None

    def publish(self, path: str, t_ns: int) -> bytes:
        return pb.swap16(self._boards[path]._reply()) + FRAME_PAD

    def command(self, path: str, frame: bytes, t_ns: int) -> None:
        board = self._boards[path]
        raw = pb.swap16(frame)
        *words, checksum = pb._COMMAND.unpack(raw)
        if pb._xor(raw, 32) != checksum:
            board.bad_checksums += 1  # as `Board.message`: dropped, and the last good one holds
            return
        if words[30] not in (0, pb.ENABLE) or words[31] not in (0, pb.ENABLE):
            raise ValueError(f"a frame's flags {words[30]:#x}, {words[31]:#x}: only bit 0 is modelled")
        board._pending.append((t_ns, tuple(words)))

    def booted(self, host) -> bool:
        """True at the boot's end, False while it goes on (the design's §2)."""
        if not all(unit.name in host.exits for unit in self.robot.units if unit.ends):  # the spawners, each with 0
            return False
        t_ns = self.pupper._newest * pb.STEP_NS
        if self._spawned_ns is None:
            self._spawned_ns = t_ns
        if t_ns - self._spawned_ns < SETTLED_NS:
            return False
        frames = host.last_frames()
        if frames is None:
            return False
        if min(frames) < BOOT_BOARD_HZ:
            raise BootFailed(f"the boards' frames in the last second: {frames}, where each is 520 a second")
        z = float(self.pupper.data.qpos[self.pupper.free + 2])
        if abs(z - REST_Z) > REST_TOLERANCE:
            raise BootFailed(f"the body rests at z {z:.3f}, where it settles at {REST_Z}")
        return True
