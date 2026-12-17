"""The Pupper v3's two control boards, its twelve motors and its IMU hub, with the body behind them: what the world answers on `/dev/spidev0.0`, `/dev/spidev0.1` and `/dev/i2c-1`. The
maker's own code talks to it unmodified (`rt_spi.cpp`, `rt_bno055.cpp`, under the controller manager).

**The frame** (read: `rt_spi.h`, `rt_spi.cpp`, §2.1). A full-duplex SPI message of 132 bytes, mode 0, 8 bits a word, 6 MHz,
with every 16-bit word's two bytes swapped both ways.
- A command is 33 little-endian words: five float arrays of `[2]` per joint kind, `q_des`, `qd_des`, `kp`, `kd` and
  `tau_ff`, each as abad, hip, knee; `flags[2]`; and the XOR of words 0 to 31.
- A reply is 15 words, the first 60 bytes of the 132: `q` and `qd`, each as abad, hip, knee; `flags[2]`; and the XOR of
  words 0 to 13. The host reads no more of it.
- `[2]` is the two legs on a board: board 0 carries `can_channel` 1 and 2 (front left, front right), board 1 carries 3 and
  4 (back left, back right), and the `can_channel` of a joint is read from `components.xacro`.

**The board's firmware is a closed binary** (`SPIneV1.elf`), so each choice here is RTB's, the plainest a full-duplex SPI
slave forwarding to CAN motors would make (assumed: §2.2, each one):
- It runs at the transfer's end. It builds the reply from the motors' state then, before the incoming command applies, and
  that command is in force from then (`Board.message`), with no CAN time.
- A command with a bad checksum is dropped and the last good one holds (one third-party fork's code does so: §2.2); with no
  command it holds the last until the host sends flags 0. The firmware's behaviour on silence is unconfirmed (web §1, web2 §2).
- Reply flags are 0, and the reply's checksum is always right.
- The reply's position and velocity are the body's exact floats, with no quantisation and no noise (`Motor.wire`). The
  Pupper's own ranges are unknown and its firmware closed; §2.2 says what the related code's widths would change (inferred).
- Flags bit 0 clear means no torque (the host's `disabled_torque`), which is the power-on state.
- Anything else on the wire is refused by name, since no maker code sends it: another mode, word size, speed or length,
  more than one transfer in a message, `cs_change`, a delay, a transfer not clocked both ways, a flag other than bit 0 (the host's own torque estimate reads a "wimp"
  bit 1; nothing sets it). The reader of the failure is the one who changed the program.

**The motors**: the servo law the walking policy trained on, an ideal PD clipped at 3 Nm,

    τ = clamp(kp (θ_des − θ) + kd (θ̇_des − θ̇) + τ_ff, ±3 Nm)

evaluated at every physics substep from the last command in force, in the joint's frame. Every side sign in the host is
−1 and every offset 0, so the wire carries the negated joint: position −(θ − θ0), velocity −θ̇, and likewise the command's
`q_des`, `qd_des` and `tau_ff`; `kp` and `kd` pass unchanged. θ0 is the joint's angle at power-on, since the encoders are
relative (§3.3). A torque that is not a number ends the episode by name, where MuJoCo would quietly reset the robot.

**The chip selects** (decided in P2: §2.3, the decision's reasons). The two boards share the Pi's one SPI controller, whose
real driver would serialise them. `SpiLink` holds a lock per chip select only, and nothing here adds a shared one: the
maker's `spi_send_receive` clocks board 0 and then board 1 on one thread under `spi_mutex`, so the two never overlap
(measured in the base set). Only the IMU's thread overlaps a board. `SpiController` is the check on that: two chip selects
in flight at once would end the episode by name, instead of running on a timing the robot would not have.

**The hub** is the shared `rtb.kits.bno08x.Bno08x`, a second instance, at `PUPPER_ADDRESS` on `PI5_I2C_1`, the Pi 5's bus
1 (§4). The ADC at 0x48 is absent, as §1.5 decides: only the battery monitor reads it, and a read of 0x48 NACKs.

**The body** (`body_spec`, `Pupper`; §9): `pupper_v3_description`'s `pupper_v3_complete.xml` and its meshes at the monorepo's
pin, fetched into assets/cache on first use and each checked by its sha256 (`model_dir`), with:
- the training model's joints: frictionloss 0.125 where the file has 0.01, with its armature and damping (§3.1);
- `body_imu_site` carrying the mount, the host's `q_off`, tf2's `setRPY(0, −2.35619, 0)`: the site's frame is the chip's,
  as `Bno08x`'s `Truth` asks, so `body_quat` reads `q_body ⊗ q_off` and `body_gyro` and `body_acc` read in the chip's axes
  (§4.5, derived from the host's correction);
- RTB's 0.5 ms substep and the file's own solver, in steps of 1 ms for the clock, as P2 measured it.

What the world answers at τ in [t, t + 1 ms) is the physics at t, at most 1 ms old: a board's reply is made from the motors'
state at the step's start (`Boards.publish`, rtb/robots/pupper/realtime.py), and the hub's `sense` holds `Truth` for
every step's start, since it asks for past instants too. (On the real-time host the hub is the devices process's, which
samples the newest step's `Truth` when a report falls due: rtb/robots/pupper/devices.py.) A command is in force from the
first substep that starts at or after its arrival (`Board.apply`), so it never acts before it arrived. The sensors after
`mj_step` hold the instant before the step, so `advance` runs `mj_forward` once a step for the new instant's, and leaves
the trajectory as it was.

Power-on (§3.3): the robot is set down unpowered at the file's `home` keyframe and settles for 1 s, and that resting pose is
each motor's zero and the episode's start.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from rtb.core import cachefile
from rtb.core.world import REPO
from rtb.hosts.links import I2cLink, SpiLink, SpiSettings, SpiTransfer
from rtb.kits import bno08x

# ---------------------------------------------------------------- the model's pin
MODEL_COMMIT = "6f96c5e79faa05492992c19918f8cd90b9243281"  # docker/pupper/pins.txt's monorepo row
MODEL_URL = f"https://raw.githubusercontent.com/Nate711/pupperv3-monorepo/{MODEL_COMMIT}"
# Git LFS holds the meshes: the address above serves only a pointer to each, and this one serves their bytes and no others
MODEL_LFS_URL = f"https://media.githubusercontent.com/media/Nate711/pupperv3-monorepo/{MODEL_COMMIT}"
_DESCRIPTION = "ros2_ws/src/pupper_v3_description/description"
_MESHES = f"{_DESCRIPTION}/meshes/stl"
MODEL_CACHE = REPO / "assets" / "cache" / "pupper_v3" / MODEL_COMMIT[:7]
MODEL_XML = f"{_DESCRIPTION}/mujoco_xml/pupper_v3_complete.xml"
_ABAD_LINK, _HIP_LINK, _KNEE_LINK = (
    "ef36b14858126b237f15c43d9176ffb9da25d98bdb903c49cf3623234bb79a0a",  # 512 KB
    "83d9b19ac0fb616cf2619228f851b01f3adac08b52344cf47080687f451fc474",  # 594 KB
    "175081bce9491118bedde36677989dee7c274a1c37022ffad33a70488cbcd835",  # 348 KB
)
MODEL_FILES = {  # repository path: its sha256 at the pin, as the robot's image holds it (7.3 MB)
    MODEL_XML: "23838ebdb04128fa0c411daecf6fbee43916c42790355313ab28cb237d3cb23d",
    f"{_MESHES}/BodyV4v70_001.stl": "703137e327683555c1f6d12d39b99fd721479af0e0785e61805ad755a8f782a8",
    **{f"{_MESHES}/LegAssemblyForFlangedv26_{k}.stl": sha
       for ks, sha in (
           (("001", "005", "010", "013"), _ABAD_LINK),
           (("002", "006", "011", "014"), _HIP_LINK),
           (("003", "007", "012", "015"), _KNEE_LINK))
       for k in ks},
}


def model_dir() -> Path:
    """The monorepo's model files at the pin (`cachefile.fetch_pinned`)."""
    return cachefile.fetch_pinned(MODEL_CACHE, MODEL_FILES,
                                  lambda name: f"{MODEL_LFS_URL if name.endswith('.stl') else MODEL_URL}/{name}",
                                  "the Pupper's model", f"monorepo {MODEL_COMMIT[:7]}", "rtb.robots.pupper.board.model_dir()")


# ---------------------------------------------------------------- the frame
SPI_NODES = ("/dev/spidev0.0", "/dev/spidev0.1")  # board 0, board 1
FRAME_BYTES = 132
SPI_MODE, SPI_BITS, SPI_HZ = 0, 8, 6_000_000
FRAME_NS = 186_000  # 132 × 8 bits at 6 MHz, 176 µs, and a transfer's 10 µs (rtb/hosts/links.py's SPI_TRANSFER_NS)
_COMMAND = struct.Struct("<30f2iI")  # spine_cmd_t: 33 words
_REPLY = struct.Struct("<12f2iI")  # spine_data_t: 15 words
ENABLE = 1  # the flag the host sets; the board reads no other
CHANNELS = (("front_l", "front_r"), ("back_l", "back_r"))  # each board's two legs, by components.xacro's can_channel
JOINT_NUMBERS = (1, 2, 3)  # abad, hip, knee: leg_<leg>_<n>
TORQUE_LIMIT_NM = 3.0  # the training's clip, the hardware interface's effort_max and the maker's software limit (§3.1)


def swap16(data: bytes) -> bytes:
    """Each 16-bit word's two bytes swapped, the host's struct to the wire and back."""
    out = bytearray(len(data))
    out[0::2], out[1::2] = data[1::2], data[0::2]
    return bytes(out)


def _xor(data: bytes, words: int) -> int:
    """`xor_checksum`: the XOR of the first `words` 32-bit words."""
    total = 0
    for (word,) in struct.iter_unpack("<I", data[:4 * words]):
        total ^= word
    return total


@dataclass
class Motor:
    """One motor behind a board, at the wire's values: `q_des`, `qd_des` and `tau_ff` as the frame carries them, negated
    from the joint's (the module's text). Disabled at power-on. `theta0` is the joint's angle at power-on."""

    joint: str
    theta0: float = 0.0
    enabled: bool = False
    q_des: float = 0.0
    qd_des: float = 0.0
    kp: float = 0.0
    kd: float = 0.0
    tau_ff: float = 0.0

    def torque(self, theta: float, omega: float) -> float:
        """The law at the joint's angle and velocity, in the joint's frame: zero if disabled."""
        if not self.enabled:
            return 0.0
        t = self.kp * (self.theta0 - self.q_des - theta) + self.kd * (-self.qd_des - omega) - self.tau_ff
        if not math.isfinite(t):
            raise ValueError(f"{self.joint}: a torque of {t} (kp {self.kp}, kd {self.kd}, q_des {self.q_des}, qd_des "
                             f"{self.qd_des}, tau_ff {self.tau_ff}, θ {theta}, θ̇ {omega}): the frame carried what no "
                             "motor can act on")
        return max(-TORQUE_LIMIT_NM, min(TORQUE_LIMIT_NM, t))

    def wire(self, theta: float, omega: float) -> tuple[float, float]:
        """What the board reports: position and velocity, on the wire's signs and the motor's zero, exact (the module's
        text)."""
        return -(theta - self.theta0), -omega


class SpiController:
    """The Pi's one SPI controller, as far as RTB models it: it fails by name if the two chip selects are ever in flight
    at once, which `SpiLink`'s per-chip-select lock would let through (the module's text)."""

    def __init__(self) -> None:
        self.last_done_ns: int | None = None

    def frame_done(self, board: int, t_ns: int) -> None:
        if self.last_done_ns is not None and t_ns - self.last_done_ns < FRAME_NS:
            raise NotImplementedError(
                f"board {board}'s frame ended at {t_ns} ns, {t_ns - self.last_done_ns} ns after another's, less than "
                f"a frame's {FRAME_NS} ns: two chip selects were in flight at once, which the maker's spi_mutex rules "
                "out and the links, whose lock is per chip select, do not model")
        self.last_done_ns = t_ns


@dataclass
class Board:
    """One control board on one chip select, an `rtb.hosts.links.SpiDevice`. `motors` is [leg][abad, hip, knee];
    `state(joint)` is the joint's (θ, θ̇) as the world holds it now. `frames` holds each frame's end, `newest` the last
    reply's positions and velocities, and `bad_checksums` counts commands dropped. A motor's command with a value no
    motor can act on, a solver's NaN through
    `forward_position_controller`, leaves that motor on its last good one and is counted in
    `bad_commands`: a solver's mistake is the robot's, not the world's, and what the SPIne's firmware does with one is unconfirmed
    (assumed)."""

    index: int
    motors: list[list[Motor]]
    state: Callable[[str], tuple[float, float]]
    controller: SpiController
    frames: list[int] = field(default_factory=list)
    bad_checksums: int = 0
    bad_commands: int = 0
    newest: list[list[tuple[float, float]]] = field(default_factory=list)  # the last reply's, as `motors`: (q, q̇)
    _pending: list[tuple[int, tuple]] = field(default_factory=list)  # commands not yet reached by a substep

    def message(self, t_ns: int, settings: SpiSettings, transfers: list[SpiTransfer]) -> list[bytes]:
        self._refuse_what_no_maker_code_sends(settings, transfers)
        self.controller.frame_done(self.index, t_ns)
        self.frames.append(t_ns)
        reply = self._reply()  # before this frame's command: a slave's transmit buffer is loaded before the clock runs
        raw = swap16(transfers[0].tx)
        *words, checksum = _COMMAND.unpack(raw)
        if _xor(raw, 32) != checksum:
            self.bad_checksums += 1
        else:
            for leg in (0, 1):
                if words[30 + leg] not in (0, ENABLE):
                    raise NotImplementedError(f"board {self.index}, leg {leg}: flags {words[30 + leg]:#x}, where the "
                                              f"host sends only 0 and {ENABLE}, and the firmware's other bits are "
                                              "not modelled")
            self._pending.append((t_ns, tuple(words)))
        return [swap16(reply) + bytes(FRAME_BYTES - _REPLY.size)]

    def _refuse_what_no_maker_code_sends(self, settings: SpiSettings, transfers: list[SpiTransfer]) -> None:
        name = f"board {self.index}"
        if settings.mode != SPI_MODE or (settings.bits_per_word or SPI_BITS) != SPI_BITS:
            raise NotImplementedError(f"{name}: SPI mode {settings.mode}, {settings.bits_per_word}-bit words, where "
                                      f"it speaks mode {SPI_MODE} and {SPI_BITS}-bit words")
        if len(transfers) != 1:
            raise NotImplementedError(f"{name}: a message of {len(transfers)} transfers, where a frame is one")
        x = transfers[0]
        if len(x.tx) != FRAME_BYTES:
            raise NotImplementedError(f"{name}: a transfer of {len(x.tx)} bytes, where a frame is {FRAME_BYTES}")
        if (x.bits_per_word or SPI_BITS) != SPI_BITS or x.cs_change or (x.speed_hz or settings.max_speed_hz) != SPI_HZ:
            raise NotImplementedError(f"{name}: a transfer of {x.bits_per_word}-bit words, cs_change {x.cs_change}, at "
                                      f"{x.speed_hz or settings.max_speed_hz} Hz, where a frame is {SPI_BITS}-bit "
                                      f"words, cs_change 0, at {SPI_HZ} Hz")
        if x.delay_usecs or x.word_delay_usecs or not x.has_tx or not x.wants_rx:
            raise NotImplementedError(f"{name}: a transfer with delay_usecs {x.delay_usecs}, word_delay_usecs "
                                      f"{x.word_delay_usecs}, has_tx {x.has_tx}, wants_rx {x.wants_rx}, where a frame has "
                                      "no delay and is clocked both ways")

    def _reply(self) -> bytes:
        wires = self.newest = [[m.wire(*self.state(m.joint)) for m in leg] for leg in self.motors]
        values = [wires[leg][kind][which] for which in (0, 1) for kind in (0, 1, 2) for leg in (0, 1)]
        body = struct.pack("<12f2i", *values, 0, 0)
        return body + struct.pack("<I", _xor(body, 14))

    def apply(self, t_ns: int) -> None:
        """Every command that has arrived by `t_ns`, a substep's start, in force on the motors."""
        while self._pending and self._pending[0][0] <= t_ns:
            _, w = self._pending.pop(0)
            for leg, motors in enumerate(self.motors):
                for kind, m in enumerate(motors):
                    at = kind * 2 + leg
                    values = (w[at], w[6 + at], w[12 + at], w[18 + at], w[24 + at])
                    if all(map(math.isfinite, values)):
                        m.q_des, m.qd_des, m.kp, m.kd, m.tau_ff = values
                    else:
                        self.bad_commands += 1
                    m.enabled = bool(w[30 + leg] & ENABLE)


def boards(state: Callable[[str], tuple[float, float]]) -> tuple[Board, Board]:
    """The robot's two boards, their motors at the wire's zero, disabled."""
    controller = SpiController()
    return tuple(Board(index, [[Motor(f"leg_{leg}_{n}") for n in JOINT_NUMBERS] for leg in legs], state, controller)
                 for index, legs in enumerate(CHANNELS))


# ---------------------------------------------------------------- the body
SUBSTEP_NS = 500_000  # RTB's substep (assumed, §3.1)
STEP_NS = 1_000_000  # the clock's physics step, as P2 measured it
SETTLE_S = 1.0  # set down unpowered before it is switched on (§3.3)
IMU_SITE = "body_imu_site"
IMU_PITCH = -2.35619  # components.xacro's imu_sensor pitch
JOINT_FRICTION = 0.125  # the training model's frictionloss (§3.1); its armature and damping are the file's
TRUTH_S = 1.0  # how far back `sense` answers: the hub asks up to 16 report intervals back, 160 ms at the driver's 10 ms


def chip_mount() -> tuple[float, float, float, float]:
    """`q_off`, tf2's `setRPY(0, IMU_PITCH, 0)`, (w, x, y, z)."""
    half = IMU_PITCH / 2
    return math.cos(half), 0.0, math.sin(half), 0.0


def body_spec() -> mujoco.MjSpec:
    """The maker's model as RTB runs it (the module's text)."""
    spec = mujoco.MjSpec.from_file(str(model_dir() / MODEL_XML))
    spec.option.timestep = SUBSTEP_NS / 1e9
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_HINGE:
            joint.frictionloss = JOINT_FRICTION
    spec.site(IMU_SITE).quat = chip_mount()
    return spec


class Pupper:
    """The robot as the world holds it: the body powered on and settled, the boards and motors, and the hub. `noise` is
    the hub's seeded stream (`Bno08x`); `t0_ns` is the clock's origin. Each physics step, after the clock's wakes over it:
    `advance`."""

    def __init__(self, noise: np.random.Generator | None = None, t0_ns: int = 0):
        self.model = body_spec().compile()
        self.data = mujoco.MjData(self.model)
        self.t0_ns = t0_ns
        self._joint = {mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, self.model.actuator_trnid[a, 0]): a
                       for a in range(self.model.nu)}
        self._qpos = {name: int(self.model.jnt_qposadr[self.model.actuator_trnid[a, 0]])
                      for name, a in self._joint.items()}
        self._dof = {name: int(self.model.jnt_dofadr[self.model.actuator_trnid[a, 0]])
                     for name, a in self._joint.items()}
        self._sensors = tuple(int(self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, s)])
                              for s in ("body_quat", "body_gyro", "body_acc"))
        self.boards = boards(self.joint)
        self.motors = [m for board in self.boards for leg in board.motors for m in leg]
        self._drive = [(m, self._qpos[m.joint], self._dof[m.joint], self._joint[m.joint]) for m in self.motors]
        self._truth: list[bno08x.Truth | None] = [None] * round(TRUTH_S * 1e9 / STEP_NS)
        self._newest = 0  # the step whose start `_truth` holds last
        self.hub = bno08x.Bno08x(self.sense, noise)
        self._power_on()

    def _power_on(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.ctrl[:] = 0.0
        for _ in range(round(SETTLE_S * 1e9 / SUBSTEP_NS)):
            mujoco.mj_step(self.model, self.data)
        self.data.time = 0.0
        for m in self.motors:
            m.theta0 = float(self.data.qpos[self._qpos[m.joint]])
        mujoco.mj_forward(self.model, self.data)
        self._truth[0] = self._sensed()

    def joint(self, name: str) -> tuple[float, float]:
        """The joint's (θ, θ̇) now."""
        return float(self.data.qpos[self._qpos[name]]), float(self.data.qvel[self._dof[name]])

    def _sensed(self) -> bno08x.Truth:
        q, gyro, acc = self._sensors
        s = self.data.sensordata
        return bno08x.Truth(tuple(s[q:q + 4].tolist()), tuple(s[gyro:gyro + 3].tolist()), tuple(s[acc:acc + 3].tolist()))

    def sense(self, t_ns: int) -> bno08x.Truth:
        """What the hub's sensors feel at `t_ns`: the physics at that step's start (the module's text), the same whenever
        it is asked, as the hub needs."""
        k = (t_ns - self.t0_ns) // STEP_NS
        if not max(0, self._newest - len(self._truth) + 1) <= k <= self._newest:
            raise RuntimeError(f"the hub asked for its sensors at {t_ns} ns, step {k}, where the body holds steps "
                               f"{max(0, self._newest - len(self._truth) + 1)} to {self._newest}")
        return self._truth[k % len(self._truth)]

    def advance(self, t_ns: int) -> None:
        """The physics of the step from `t_ns`: each substep with the commands in force at its start and the motors' law."""
        for k in range(STEP_NS // SUBSTEP_NS):
            now = t_ns + k * SUBSTEP_NS
            for board in self.boards:
                board.apply(now)
            qpos, qvel, ctrl = self.data.qpos, self.data.qvel, self.data.ctrl
            for m, q, d, a in self._drive:
                ctrl[a] = m.torque(qpos[q], qvel[d])
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._newest += 1
        self._truth[self._newest % len(self._truth)] = self._sensed()

    def links(self, where: Callable[[str], object] = str) -> list:
        """The kit's three device links, in `RTB_LINKS` order: the boards' and the hub's. `where(path)` is what a link
        takes for a node's path: the path, for a pty the world makes, or what a robot's own container handed over."""
        i2c = {**bno08x.PI5_I2C_1, "path": where(bno08x.PI5_I2C_1["path"])}
        return [*(SpiLink(board, where(path)) for board, path in zip(self.boards, SPI_NODES)),
                I2cLink({bno08x.PUPPER_ADDRESS: self.hub}, **i2c)]
