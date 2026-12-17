"""Damiao's motors on a CAN bus behind Damiao's USB-CAN serial bridge, as motorbridge reaches them: the reBot B601-DM's
bus, which LeRobot's `RebotB601Follower` drives. The world answers it in the devices
process (rtb/robots/b601/devices.py); a program on the arm's PC writes and reads `/dev/ttyACM0` as on the real arm.

Read from motorbridge at c652ce4 (its v0.5.6, the wheel LeRobot 0.7.0's `rebot` extra installs): `motor_core/src/
dm_serial.rs` (the bridge's frames), `motor_vendors/damiao/src/protocol.rs` (the motors' frames), `motor.rs` (what a
motor answers, and the model catalogue's mapping ranges) and `registers.rs` (the register table).

**The bridge** (`Bridge`) is a USB CDC ACM device. Each CAN frame the program sends is 30 bytes, `55 AA 1E 03`, then a
send count and an interval (u32 each, 1 and 10 from motorbridge, which the bridge's own repeat would use: a count other
than 1 is refused, as its repeats are not modelled), the id type (0 standard, 1 extended), the CAN id (u32), the frame
type (0 data), the length, two acceptance bytes, the eight data bytes and a check byte the bridge ignores. Each frame
it receives from the bus it sends to the program as 16 bytes: `AA 11`, flags (the length, 0x40 extended, 0x80 remote),
the CAN id (u32), the eight data bytes, `55`. Bytes before a frame's head are skipped, as the bridge's parser skips
them; a 30-byte frame with another command byte than 0x03 is refused (the bridge's other commands are not modelled).
Each 30-byte frame is one result (`Bridge.command`, links.py's `Taken`): what the bridge or a motor refuses loses
nothing behind it.
The baud a program sets is USB's to ignore: a CDC ACM device takes any.

**The timing** (`Bridge.command`): a frame from the program crosses USB (`usb_ns`, links.py's full-speed figures, one
transfer at a time), waits for the CAN bus to be free and takes its bits there at 1 Mbit/s (`can_bits`: its fields and
the stuff bits its contents need, and the 3-bit intermission). The motor it addresses puts its reply on the bus
`REPLY_NS` after its last bit; the reply's bits on the bus, then USB the other way, and the program has it. `REPLY_NS`
and the bridge's own processing (none) are RTB's assumptions.
- **This times the answers alone.** A motor acts on a frame, and takes the reading in its answer, as soon as the bridge
  has the frame, before its last bit. How much sooner: by 2.2 ms at the most for LeRobot's `send_action` read at once
  (its seventh frame's last bit), and 4.6 ms for a pass of its loop with the seven requests; the physics' step is 2 ms.
  With a program that fills the bus, it is as far ahead as the host lets the bus get, 71 ms at the most (world.py's
  `AHEAD_NS`, 20 ms, and the frames of the one read past it, 137 of at most 0.37 ms). Acting at the last bit would be
  truer, and would move every command of the recorded references, so it waits for their next recording.
- **How far ahead the bus gets** is the host's to bound: it reads no more while `busy_ns` is past `AHEAD_NS`. `busy_ns`
  counts every byte the bridge has had, at USB's speed, those it skips and the frames it refuses among them.

**The motors** (`Motor`): each answers on its MST_ID (`feedback_id`, LeRobot's DM profile's id + 0x10) and is
addressed on its id. As motorbridge's `motor.rs` sends them:
- on the id, an MIT frame (position 16 bits over +-PMAX, velocity 12 bits over +-VMAX, kp 12 bits over 0..500, kd
  12 bits over 0..5, torque 12 bits over +-TMAX), or eight bytes `FF .. FF` and `FC` enable, `FD` disable, `FB` clear
  the error, `FE` set the zero (taken only while disabled, as the motor's manual says);
- on 0x100 + id POS_VEL (position and speed limit, f32 each), on 0x200 + id VEL (speed, f32), on 0x300 + id FORCE_POS
  (position f32, speed limit u16 in 0.01 rad/s, torque limit u16 in 1/10000 of the TMAX mapping);
- on 0x7FF, addressed by the first two bytes: `33 rid` reads a register, `55 rid v0..v3` writes one, `AA 01` stores the
  registers (nothing is kept from an episode to the next, so it only answers nothing), `CC` asks for feedback.
A motor obeys the frames of its mode (register 10, CTRL_MODE: MIT at power-on) and answers each with its feedback, as
it answers enable, disable, clear, zero and a feedback request: `[id | status << 4, position 16 bits, velocity 12, torque
12, MOS temperature, rotor temperature]` on its own mapping. A frame of another mode is ignored, unanswered. A register
read answers `[id lo, id hi, 33, rid, value]`, a write `[.., 55, rid, value]` once applied.
- **Modelled registers** (`REGISTERS`): MST_ID and ESC_ID (read: a write is refused, as moving a motor's ids is not
  modelled), TIMEOUT (0 alone: the motor's alarm when commands stop is not modelled), CTRL_MODE, PMAX, VMAX and TMAX
  (the mappings every frame uses), and p_m and xout (the output's angle). A read or write of any other is refused: the
  world doesn't know the value a real motor holds.
- **A number no motor can act on**, one that is not finite or is past `MOST` either way, in a POS_VEL, VEL or
  FORCE_POS frame (an MIT frame's codes can't hold one): the motor stays on its last good command, answers with its
  feedback, and counts the frame in `bad_commands`, as the Pupper's boards do. A mapping register given one is refused.
  That a motor does so, and the bound, are RTB's: Damiao's firmware is closed, and no source says what it does.
- **Not modelled**: errors (over-voltage, over-current, overheating, lost communication: the status is 0 disabled or 1
  enabled), the temperatures (`T_MOS`, `T_ROTOR`, constant), the CAN bus's arbitration by id (frames go in the order
  they are ready), and a frame lost on the bus.

**The motor's phase** (`Phase`) is `Disabled`, `Enabled` (or in a new mode) with no command of its mode since, or
`Following` one it has had since, each with the mode. `Motor._to` is the one place a motor's state changes, by `_NEXT`.
Each move to `Enabled` raises the state's `epoch`, so the plant, which reads the newest state each step, starts the
motor's own loop again however quickly a disable and an enable, or a mode change and back, came between two steps. An
enable of a motor that is enabled, and a write of the mode it is in, change nothing (RTB's assumption). A motor keeps
its last command of each kind through all of them.

**The motor's command** (`Command`) is what the plant acts on (rtb/robots/b601/kit.py): its phase and epoch, and the
newest command of each kind, decoded on the motor's mappings, its position on the raw angle (the zero's offset added).
The devices process writes it into the motor's register file of the tables, and the plant writes its angle, speed and
torque there (`Feedback`), which every answer reads, so a slow physics step makes a reading old and never an answer
late.

This module imports nothing of Linux or MuJoCo: the devices process and the tests import it on any host.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field, replace

from ..hosts.links import Arrivals, Refused, Taken, taken, usb_ns
from ..moves import no_move

# ---------------------------------------------------------------- the bridge's frames (dm_serial.rs)
TX_LEN, RX_LEN = 30, 16
TX_HEAD = b"\x55\xaa\x1e"
FORWARD = 0x03  # "non-feedback CAN forwarding": the one command motorbridge sends
RX_HEAD, RX_KIND, RX_TAIL = 0xAA, 0x11, 0x55
_TX = struct.Struct("<4sIIBIBBBB8sB")  # head + command, sends, interval, id type, id, frame type, dlc, two acc., data, crc
_RX = struct.Struct("<BBBI8sB")

# ---------------------------------------------------------------- the motors' frames (protocol.rs, motor.rs)
CAN_BPS = 1_000_000  # the arm's CAN bus
BROADCAST = 0x7FF
POS_VEL_ID, VEL_ID, FORCE_POS_ID = 0x100, 0x200, 0x300  # + the motor's id
MIT, POS_VEL, VEL, FORCE_POS = 1, 2, 3, 4  # CTRL_MODE's values
MODES = {MIT: "MIT", POS_VEL: "POS_VEL", VEL: "VEL", FORCE_POS: "FORCE_POS"}
DISABLED, ENABLED = 0x0, 0x1  # the feedback's status
KP_MAX, KD_MAX = 500.0, 5.0
# PMAX, VMAX, TMAX as a motor of each model maps them (motorbridge's catalogue, motor.rs `DAMIAO_MODELS`)
MAPPINGS = {"4340P": (12.5, 10.0, 28.0), "4310": (12.5, 30.0, 10.0)}
ENABLE, DISABLE, CLEAR, ZERO = 0xFC, 0xFD, 0xFB, 0xFE
READ, WRITE, STORE, REQUEST = 0x33, 0x55, 0xAA, 0xCC  # on 0x7FF: a register read, a write, store, a feedback request
T_MOS, T_ROTOR = 30, 28  # degrees C: a motor at rest in a room (RTB's assumption; heat is not modelled)
REPLY_NS = 100_000  # a motor's reply on the bus after the last bit of the frame it answers (RTB's assumption)
INTERMISSION_BITS = 3
# The most a frame's position, speed or mapping may be, rad, rad/s or N m (RTB's bound, the module's text): so far past
# every mapping the arm's motors have that only garbage is over it, and far under the 1e10 past which MuJoCo takes no
# control (rtb/mujoco/diverged.py).
MOST = 1e6

# register id: (name, f32 or u32, writable); those `Motor` holds (the module's text)
REGISTERS = {7: ("MST_ID", "u", False), 8: ("ESC_ID", "u", False), 9: ("TIMEOUT", "u", True),
             10: ("CTRL_MODE", "u", True), 21: ("PMAX", "f", True), 22: ("VMAX", "f", True), 23: ("TMAX", "f", True),
             80: ("p_m", "f", False), 81: ("xout", "f", False)}
# What a program on the bus doesn't get, as a solver is told it (the B601's sheet, and its link's text in
# rtb/robots/b601/wire.py)
MISSING = (
    "The emulated motors lack some of what Damiao's have. Their alarm for when commands stop isn't modelled: TIMEOUT "
    "(register 9) takes only 0, so a motor keeps its last command when the program that sent it ends. Nor are faults or "
    "heat: a motor's status is only disabled or enabled, and its temperatures never change. A motor answers a read of "
    f"only {', '.join(f'{name} ({rid})' for rid, (name, _, _) in REGISTERS.items())}, and a write of only "
    f"{', '.join(name for name, _, writable in REGISTERS.values() if writable)}. Any other read or write, or a value it "
    "doesn't take, gets no answer and changes nothing. The USB-CAN bridge only forwards standard data frames, each "
    f"sent once. A command frame with a number that isn't finite, or is past {MOST:,.0f} either way, leaves the motor on "
    "its last good command. That rule and the bound are RTB's: Damiao's firmware isn't public.")


# ---------------------------------------------------------------- codecs
def to_uint(x: float, lo: float, hi: float, bits: int) -> int:
    """protocol.rs's `float_to_uint`: clamped, then truncated."""
    x = min(max(x, lo), hi)
    return int((x - lo) * ((1 << bits) - 1) / (hi - lo))


def to_float(u: int, lo: float, hi: float, bits: int) -> float:
    """protocol.rs's `uint_to_float`."""
    return u * (hi - lo) / ((1 << bits) - 1) + lo


def encode_tx(can_id: int, data: bytes, extended: bool = False) -> bytes:
    """A CAN frame as motorbridge's `DmSerialBus::encode_tx` sends it to the bridge."""
    return _TX.pack(TX_HEAD + bytes([FORWARD]), 1, 10, int(extended), can_id, 0, len(data), 0, 0,
                    bytes(data).ljust(8, b"\0"), 0)


def encode_rx(can_id: int, data: bytes, extended: bool = False) -> bytes:
    """A CAN frame from the bus as the bridge sends it to the program (`try_parse_rx`'s format)."""
    return _RX.pack(RX_HEAD, RX_KIND, len(data) | (0x40 if extended else 0), can_id, bytes(data).ljust(8, b"\0"),
                    RX_TAIL)


def decode_rx(raw: bytes) -> tuple[int, bytes]:
    """A 16-byte frame as motorbridge parses it: (CAN id, data)."""
    head, kind, flags, can_id, data, tail = _RX.unpack(raw)
    if head != RX_HEAD or kind != RX_KIND or tail != RX_TAIL:
        raise ValueError(f"not a received frame: {raw.hex()}")
    return can_id, data[:flags & 0x3F]


def encode_mit(p: float, v: float, kp: float, kd: float, t: float, pmax: float, vmax: float, tmax: float) -> bytes:
    """protocol.rs's `encode_mit_cmd`, as motorbridge packs it."""
    pu, vu = to_uint(p, -pmax, pmax, 16), to_uint(v, -vmax, vmax, 12)
    kpu, kdu, tu = to_uint(kp, 0.0, KP_MAX, 12), to_uint(kd, 0.0, KD_MAX, 12), to_uint(t, -tmax, tmax, 12)
    return bytes([pu >> 8, pu & 0xFF, vu >> 4, ((vu & 0xF) << 4) | (kpu >> 8), kpu & 0xFF, kdu >> 4,
                  ((kdu & 0xF) << 4) | (tu >> 8), tu & 0xFF])


def decode_mit(data: bytes, pmax: float, vmax: float, tmax: float) -> tuple[float, float, float, float, float]:
    """An MIT frame as the motor reads it: position, velocity, kp, kd, torque."""
    pu = data[0] << 8 | data[1]
    vu = data[2] << 4 | data[3] >> 4
    kpu = (data[3] & 0xF) << 8 | data[4]
    kdu = data[5] << 4 | data[6] >> 4
    tu = (data[6] & 0xF) << 8 | data[7]
    return (to_float(pu, -pmax, pmax, 16), to_float(vu, -vmax, vmax, 12), to_float(kpu, 0.0, KP_MAX, 12),
            to_float(kdu, 0.0, KD_MAX, 12), to_float(tu, -tmax, tmax, 12))


def encode_feedback(motor_id: int, status: int, p: float, v: float, t: float, pmax: float, vmax: float,
                    tmax: float) -> bytes:
    """A motor's feedback frame on its mappings (`decode_sensor_feedback`'s inverse)."""
    pu, vu, tu = to_uint(p, -pmax, pmax, 16), to_uint(v, -vmax, vmax, 12), to_uint(t, -tmax, tmax, 12)
    return bytes([(motor_id & 0x0F) | (status << 4), pu >> 8, pu & 0xFF, vu >> 4, ((vu & 0xF) << 4) | (tu >> 8),
                  tu & 0xFF, T_MOS, T_ROTOR])


def decode_feedback(data: bytes, pmax: float, vmax: float, tmax: float) -> tuple[int, int, float, float, float]:
    """protocol.rs's `decode_sensor_feedback`: (id's low bits, status, position, velocity, torque)."""
    pu = data[1] << 8 | data[2]
    vu = data[3] << 4 | data[4] >> 4
    tu = (data[4] & 0xF) << 8 | data[5]
    return (data[0] & 0x0F, data[0] >> 4, to_float(pu, -pmax, pmax, 16), to_float(vu, -vmax, vmax, 12),
            to_float(tu, -tmax, tmax, 12))


def crc15(bits: list[int]) -> int:
    """CRC-15/CAN (polynomial 0x4599, from 0, the bits as they go on the bus)."""
    crc = 0
    for b in bits:
        top = ((crc >> 14) & 1) ^ b
        crc = (crc << 1) & 0x7FFF
        if top:
            crc ^= 0x4599
    return crc


def can_bits(can_id: int, data: bytes) -> int:
    """A standard CAN data frame's bits on the bus: SOF to the end of frame, the stuff bits its SOF-to-CRC part needs
    (a bit of the other level after five alike), and the intermission."""
    bits = [0]  # SOF
    bits += [(can_id >> i) & 1 for i in range(10, -1, -1)]  # 11-bit id
    bits += [0, 0, 0]  # RTR, IDE, r0
    bits += [(len(data) >> i) & 1 for i in range(3, -1, -1)]
    for byte in data:
        bits += [(byte >> i) & 1 for i in range(7, -1, -1)]
    crc = crc15(bits)
    bits += [(crc >> i) & 1 for i in range(14, -1, -1)]
    stuffed, run, last = 0, 0, None
    for b in bits:
        if b == last:
            run += 1
            if run == 5:
                stuffed += 1
                last, run = 1 - b, 1  # the stuff bit starts a run of its own level
                continue
        else:
            last, run = b, 1
    return len(bits) + stuffed + 1 + 2 + 7 + INTERMISSION_BITS  # CRC delimiter, ACK slot and delimiter, EOF


def can_ns(can_id: int, data: bytes) -> int:
    return -(-can_bits(can_id, data) * 1_000_000_000 // CAN_BPS)


# ---------------------------------------------------------------- what the plant acts on and gives back
# The phase (its place in `PHASES`), mode, epoch, count; MIT p v kp kd t; POS_VEL p v; VEL v; FORCE_POS p v limit
COMMAND = struct.Struct("<BBHI5f2ff3f")
SENSED = struct.Struct("<3f")  # the raw angle (rad), speed (rad/s), torque (N m), as the plant has them
SENSED_AT = 64
FILE_BYTES = SENSED_AT + SENSED.size + 4  # a motor's register file in the tables


@dataclass(frozen=True)
class Disabled:
    """No torque. The motor still takes its mode's frames, and keeps the last."""

    mode: int = MIT


@dataclass(frozen=True)
class Enabled:
    """Enabled, or in a new mode, with no command of the mode since: on the one it kept."""

    mode: int


@dataclass(frozen=True)
class Following:
    """Enabled, on a command of its mode it has had since it was enabled or took the mode."""

    mode: int


Phase = Disabled | Enabled | Following
PHASES = (Disabled, Enabled, Following)
_NEXT: dict[type, frozenset[type]] = {
    Disabled: frozenset({Disabled, Enabled}),  # a new mode or a kept command, an enable
    Enabled: frozenset({Enabled, Following, Disabled}),  # a new mode, a command, a disable
    Following: frozenset({Following, Enabled, Disabled}),  # a command, a new mode, a disable
}


@dataclass(frozen=True)
class Command:
    """A motor's state as the plant acts on it (the module's text): positions are raw, the zero's offset added."""

    phase: Phase = Disabled()
    epoch: int = 0  # raised at each move to `Enabled`, in 16 bits
    count: int = 0  # commands it has acted on: a test's
    mit: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)  # p, v, kp, kd, t
    pos_vel: tuple[float, float] = (0.0, 0.0)  # p, speed limit
    vel: float = 0.0
    force_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)  # p, speed limit (rad/s), torque limit (N m)

    @property
    def enabled(self) -> bool:
        return not isinstance(self.phase, Disabled)

    @property
    def mode(self) -> int:
        return self.phase.mode

    def pack(self) -> bytes:
        return COMMAND.pack(PHASES.index(type(self.phase)), self.mode, self.epoch, self.count, *self.mit, *self.pos_vel,
                            self.vel, *self.force_pos)

    @classmethod
    def unpack(cls, raw: bytes) -> Command:
        f = COMMAND.unpack(raw[:COMMAND.size])
        return cls(PHASES[f[0]](f[1]), f[2], f[3], tuple(f[4:9]), tuple(f[9:11]), f[11], tuple(f[12:15]))


@dataclass
class Motor:
    """One Damiao motor on the bus (the module's text). `mem` is its register file (the tables', or a bytearray in a
    test): `command` written there whole, `feedback` read from there."""

    motor_id: int
    feedback_id: int
    model: str
    mem: object = None
    state: Command = field(default_factory=Command)
    zero: float = 0.0  # the raw angle the motor reads as 0 (set zero)
    timeout: int = 0
    bad_commands: int = 0  # frames of its mode whose numbers no motor can act on (the module's text)

    def __post_init__(self) -> None:
        if self.model not in MAPPINGS:
            raise ValueError(f"no Damiao {self.model} is modelled: {sorted(MAPPINGS)}")
        self.pmax, self.vmax, self.tmax = MAPPINGS[self.model]
        if self.mem is None:
            self.mem = bytearray(FILE_BYTES)
        self._write()

    # the tables
    def _write(self) -> None:
        raw = self.state.pack()
        group = getattr(self.mem, "group", None)
        if group is None:
            self.mem[0:len(raw)] = raw
            return
        with group():
            self.mem[0:len(raw)] = raw

    def feedback(self) -> tuple[float, float, float]:
        """The angle (from the zero), speed and torque the plant last wrote."""
        p, v, t = SENSED.unpack(bytes(self.mem[SENSED_AT:SENSED_AT + SENSED.size]))
        return p - self.zero, v, t

    def _to(self, phase: Phase, **command) -> None:
        """The state moved to `phase`, with `command`'s changes, as its register file holds it (in f32), so the plant
        acts on the state itself."""
        old = self.state
        if type(phase) not in _NEXT[type(old.phase)]:
            raise no_move(f"motor {self.motor_id}", old.phase, phase)
        epoch = (old.epoch + isinstance(phase, Enabled)) & 0xFFFF
        self.state = Command.unpack(replace(old, phase=phase, epoch=epoch, **command).pack())
        self._write()

    def _status(self) -> bytes:
        p, v, t = self.feedback()
        return encode_feedback(self.motor_id, ENABLED if self.state.enabled else DISABLED, p, v, t, self.pmax,
                               self.vmax, self.tmax)

    # the frames
    def addresses(self, can_id: int, data: bytes) -> bool:
        return (can_id in (self.motor_id, POS_VEL_ID + self.motor_id, VEL_ID + self.motor_id,
                           FORCE_POS_ID + self.motor_id)
                or (can_id == BROADCAST and len(data) >= 2 and data[0] | data[1] << 8 == self.motor_id))

    def handle(self, can_id: int, data: bytes) -> bytes | None:
        """A frame addressed to this motor: acted on, and its answer's data (on `feedback_id`), or None."""
        if len(data) != 8:
            raise Refused(f"motor {self.motor_id}: a frame of {len(data)} bytes on {can_id:#x}, not 8")
        if can_id == BROADCAST:
            return self._broadcast(data)
        if can_id == self.motor_id and data[:7] == b"\xff" * 7 and data[7] in (ENABLE, DISABLE, CLEAR, ZERO):
            return self._special(data[7])
        mode = {self.motor_id: MIT, POS_VEL_ID + self.motor_id: POS_VEL, VEL_ID + self.motor_id: VEL,
                FORCE_POS_ID + self.motor_id: FORCE_POS}[can_id]
        if mode != self.state.mode:
            return None  # another mode's frame: ignored, unanswered (the module's text)
        if mode == MIT:
            p, v, kp, kd, t = decode_mit(data, self.pmax, self.vmax, self.tmax)
            self._act((p, v, kp, kd, t), mit=(p + self.zero, v, kp, kd, t))
        elif mode == POS_VEL:
            p, v = struct.unpack("<ff", data)
            self._act((p, v), pos_vel=(p + self.zero, v))
        elif mode == VEL:
            v = struct.unpack("<f", data[:4])[0]
            self._act((v,), vel=v)
        else:
            p, v_des, i_des = struct.unpack("<fHH", data)
            self._act((p,), force_pos=(p + self.zero, v_des / 100.0, i_des / 10_000.0 * self.tmax))
        return self._status()

    def _act(self, numbers: tuple[float, ...], **command) -> None:
        """A frame of the motor's mode, whose `numbers` make `command`: acted on and counted, unless one of them is one no
        motor can act on (the module's text), and then counted as bad."""
        if all(map(_usable, numbers)):
            phase = Following(self.state.mode) if self.state.enabled else self.state.phase
            self._to(phase, **command, count=self.state.count + 1)
        else:
            self.bad_commands += 1

    def _special(self, code: int) -> bytes:
        if code == ENABLE and not self.state.enabled:
            self._to(Enabled(self.state.mode))
        elif code == DISABLE:
            self._to(Disabled(self.state.mode))
        elif code == ZERO and not self.state.enabled:  # taken only while disabled (the module's text)
            p, _, _ = self.feedback()
            self.zero += p
        return self._status()

    def _broadcast(self, data: bytes) -> bytes | None:
        kind, rid = data[2], data[3]
        if kind == REQUEST:
            return self._status()
        if kind == STORE:
            return None
        if kind not in (READ, WRITE):
            raise Refused(f"motor {self.motor_id}: a frame on 0x7FF of kind {kind:#04x}, not modelled")
        if rid not in REGISTERS:
            raise Refused(f"motor {self.motor_id}: register {rid} is not modelled (the module's text)")
        name, kind_of, writable = REGISTERS[rid]
        if kind == WRITE:
            if not writable:
                raise Refused(f"motor {self.motor_id}: a write of register {rid} ({name}) is not modelled")
            value = struct.unpack("<f" if kind_of == "f" else "<I", data[4:8])[0]
            self._write_register(rid, value)
        value = self._read_register(rid)
        return bytes([data[0], data[1], kind, rid]) + struct.pack("<f" if kind_of == "f" else "<I", value)

    def _read_register(self, rid: int):
        if rid in (80, 81):
            return self.feedback()[0]
        return {7: self.feedback_id, 8: self.motor_id, 9: self.timeout, 10: self.state.mode, 21: self.pmax,
                22: self.vmax, 23: self.tmax}[rid]

    def _write_register(self, rid: int, value) -> None:
        if rid == 9:
            if value != 0:
                raise Refused(f"motor {self.motor_id}: TIMEOUT {value}: the motor's alarm when commands stop is not "
                              "modelled")
            self.timeout = 0
        elif rid == 10:
            if value not in MODES:
                raise Refused(f"motor {self.motor_id}: CTRL_MODE {value}, not one of {sorted(MODES)}")
            if value != self.state.mode:
                self._to((Enabled if self.state.enabled else Disabled)(int(value)))
        elif not (_usable(value) and value > 0):
            raise Refused(f"motor {self.motor_id}: register {rid} set to {value}: a mapping is above 0 and at most "
                          f"{MOST:g}")
        else:
            self.pmax, self.vmax, self.tmax = (value if rid == r else old for r, old in
                                               zip((21, 22, 23), (self.pmax, self.vmax, self.tmax)))
            self._write()


def _usable(x: float) -> bool:
    return math.isfinite(x) and abs(x) <= MOST


class Bridge:
    """Damiao's USB-CAN serial bridge with the motors on its bus, behind a program's tty (links.py's `PtyLink`, the
    device it serves): the program's bytes in at `command`, the frames for it out at `due`, each stamped on the host's
    clock (the module's text). `log`, given, is called with each frame either way: ("h2m" or "m2h", stamp, CAN id,
    data)."""

    def __init__(self, motors: list[Motor], log=None):
        self.motors = motors
        self.log = log
        self.port = None
        self._in = bytearray()  # the program's bytes not yet a whole frame
        self._usb_out = self._usb_in = self._can = 0  # when each is free again
        self._read = 0  # when USB has carried every byte the bridge has had, those it skips or refuses too
        self._frames_in = Arrivals()  # frames for the program
        self.frames = 0  # the program's frames, whole

    def link(self, tty):
        from ..hosts.links import PtyLink

        self.port = PtyLink(self, tty)
        return self.port

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + usb_ns(len(data))
        self._in += data
        results: list[Taken] = []
        while True:
            at = self._in.find(TX_HEAD)
            if at < 0:  # no head in sight: keep a byte that may start one
                del self._in[:max(0, len(self._in) - 2)]
                return results
            del self._in[:at]
            if len(self._in) < TX_LEN:
                return results
            raw = bytes(self._in[:TX_LEN])
            del self._in[:TX_LEN]
            results.append(taken(self._frame, t_ns, raw))

    def _frame(self, t_ns: int, raw: bytes) -> None:
        head, sends, _, id_type, can_id, frame_type, dlc, _, _, data, _ = _TX.unpack(raw)
        if head[3] != FORWARD:
            raise Refused(f"the bridge's command {head[3]:#04x} is not modelled: only 0x03, forwarding")
        if sends != 1 or id_type != 0 or frame_type != 0 or dlc > 8:
            raise Refused(f"a frame the bridge's forwarding doesn't model: {sends} sends, id type {id_type}, frame type "
                          f"{frame_type}, length {dlc}")
        self.frames += 1
        data = data[:dlc]
        self._usb_out = max(t_ns, self._usb_out) + usb_ns(TX_LEN)
        self._can = max(self._usb_out, self._can) + can_ns(can_id, data)
        if self.log is not None:
            self.log("h2m", self._can, can_id, data)
        for motor in self.motors:
            if motor.addresses(can_id, data):
                reply = motor.handle(can_id, data)
                if reply is not None:
                    self._can = self._can + REPLY_NS + can_ns(motor.feedback_id, reply)
                    self._usb_in = max(self._can, self._usb_in) + usb_ns(RX_LEN)
                    self._frames_in.put(self._usb_in, encode_rx(motor.feedback_id, reply))
                    if self.log is not None:
                        self.log("m2h", self._can, motor.feedback_id, reply)
                break

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        return self._frames_in.due(t_ns)

    def next_ns(self) -> int | None:
        return self._frames_in.next_ns()

    def busy_ns(self) -> int:
        return max(self._read, self._can)
