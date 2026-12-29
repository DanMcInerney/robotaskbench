"""Damiao's motors on a CAN bus behind Damiao's USB-CAN serial bridge, as LeRobot's `RebotB601Follower` drives the reBot
B601-DM's. Read from motorbridge at c652ce4 (v0.5.6): `motor_core/src/dm_serial.rs` for the bridge,
`motor_vendors/damiao/src/` for the motors.

A motor answers on its MST_ID (id + 0x10) and acts only on the frames of its CTRL_MODE. It takes eight bytes:
- on its id, an MIT frame, or `FF` x 7 and `FC` enable, `FD` disable, `FB` clear, `FE` set zero;
- on 0x100 + id POS_VEL (f32 each), on 0x200 + id VEL (f32), on 0x300 + id FORCE_POS (position f32, speed limit u16 in
  0.01 rad/s, torque limit u16 in 1/10000 of TMAX);
- on 0x7FF, the id, then `33 rid` read, `55 rid v0..v3` write, `AA 01` store or `CC` ask for feedback.

Not modelled: errors, heat, arbitration by id, lost frames. Nothing here imports Linux's modules or MuJoCo.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace

from ..hosts.links import Arrivals, Refused, Taken, taken, usb_ns

TX_LEN, RX_LEN = 30, 16
TX_HEAD = b"\x55\xaa\x1e"
FORWARD = 0x03  # the one command motorbridge sends
RX_HEAD, RX_KIND, RX_TAIL = 0xAA, 0x11, 0x55
_TX = struct.Struct("<4sIIBIBBBB8sB")  # head + command, sends, interval, id type, id, frame type, dlc, two acc., data, crc
_RX = struct.Struct("<BBBI8sB")

CAN_BPS = 1_000_000
BROADCAST = 0x7FF
POS_VEL_ID, VEL_ID, FORCE_POS_ID = 0x100, 0x200, 0x300  # + the motor's id
MIT, POS_VEL, VEL, FORCE_POS = 1, 2, 3, 4  # CTRL_MODE's values
MODES = {MIT: "MIT", POS_VEL: "POS_VEL", VEL: "VEL", FORCE_POS: "FORCE_POS"}
DISABLED, ENABLED = 0x0, 0x1  # the feedback's status; a real motor's errors are others
KP_MAX, KD_MAX = 500.0, 5.0
# PMAX, VMAX, TMAX by model (motor.rs's `DAMIAO_MODELS`)
MAPPINGS = {"4340P": (12.5, 10.0, 28.0), "4310": (12.5, 30.0, 10.0)}
ENABLE, DISABLE, CLEAR, ZERO = 0xFC, 0xFD, 0xFB, 0xFE
READ, WRITE, STORE, REQUEST = 0x33, 0x55, 0xAA, 0xCC  # on 0x7FF
T_MOS, T_ROTOR = 30, 28  # degrees C, constant (assumed: a motor at rest in a room)
REPLY_NS = 100_000  # from the last bit of a frame to its reply on the bus (assumed)
INTERMISSION_BITS = 3
MOST = 1e6  # of a position, speed or mapping (RTB's): far under the 1e10 at which MuJoCo refuses a control

# id: (name, f32 or u32, writable). Any other is refused.
REGISTERS = {7: ("MST_ID", "u", False), 8: ("ESC_ID", "u", False), 9: ("TIMEOUT", "u", True),
             10: ("CTRL_MODE", "u", True), 21: ("PMAX", "f", True), 22: ("VMAX", "f", True), 23: ("TMAX", "f", True),
             80: ("p_m", "f", False), 81: ("xout", "f", False)}
MISSING = (  # told to a solver
    "The emulated motors lack some of what Damiao's have. Their alarm for when commands stop isn't modelled: TIMEOUT "
    "(register 9) takes only 0, so a motor keeps its last command when the program that sent it ends. Nor are faults or "
    "heat: a motor's status is only disabled or enabled, and its temperatures never change. A motor answers a read of "
    f"only {', '.join(f'{name} ({rid})' for rid, (name, _, _) in REGISTERS.items())}, and a write of only "
    f"{', '.join(name for name, _, writable in REGISTERS.values() if writable)}. Any other read or write, or a value it "
    "doesn't take, gets no answer and changes nothing. The USB-CAN bridge only forwards standard data frames, each "
    f"sent once. A command frame with a number that isn't finite, or is past {MOST:,.0f} either way, leaves the motor on "
    "its last good command. That rule and the bound are RTB's: Damiao's firmware isn't public.")


def to_uint(x: float, lo: float, hi: float, bits: int) -> int:
    """protocol.rs's `float_to_uint`: clamped, then truncated."""
    x = min(max(x, lo), hi)
    return int((x - lo) * ((1 << bits) - 1) / (hi - lo))


def to_float(u: int, lo: float, hi: float, bits: int) -> float:
    return u * (hi - lo) / ((1 << bits) - 1) + lo


def encode_rx(can_id: int, data: bytes) -> bytes:
    """A CAN frame from the bus as the bridge sends it on (`try_parse_rx`'s format)."""
    return _RX.pack(RX_HEAD, RX_KIND, len(data), can_id, data.ljust(8, b"\0"), RX_TAIL)


def decode_mit(data: bytes, pmax: float, vmax: float, tmax: float) -> tuple[float, float, float, float, float]:
    """Position, velocity, kp, kd, torque."""
    pu = data[0] << 8 | data[1]
    vu = data[2] << 4 | data[3] >> 4
    kpu = (data[3] & 0xF) << 8 | data[4]
    kdu = data[5] << 4 | data[6] >> 4
    tu = (data[6] & 0xF) << 8 | data[7]
    return (to_float(pu, -pmax, pmax, 16), to_float(vu, -vmax, vmax, 12), to_float(kpu, 0.0, KP_MAX, 12),
            to_float(kdu, 0.0, KD_MAX, 12), to_float(tu, -tmax, tmax, 12))


def encode_feedback(motor_id: int, status: int, p: float, v: float, t: float, pmax: float, vmax: float,
                    tmax: float) -> bytes:
    pu, vu, tu = to_uint(p, -pmax, pmax, 16), to_uint(v, -vmax, vmax, 12), to_uint(t, -tmax, tmax, 12)
    return bytes([(motor_id & 0x0F) | (status << 4), pu >> 8, pu & 0xFF, vu >> 4, ((vu & 0xF) << 4) | (tu >> 8),
                  tu & 0xFF, T_MOS, T_ROTOR])


def crc15(bits: list[int]) -> int:
    """CRC-15/CAN: polynomial 0x4599, from 0, the bits in bus order."""
    crc = 0
    for b in bits:
        top = ((crc >> 14) & 1) ^ b
        crc = (crc << 1) & 0x7FFF
        if top:
            crc ^= 0x4599
    return crc


def can_bits(can_id: int, data: bytes) -> int:
    """A standard data frame's bits on the bus, its stuff bits and the intermission included."""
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
                stuffed += 1  # a bit of the other level after five alike, which starts a run of its own
                last, run = 1 - b, 1
                continue
        else:
            last, run = b, 1
    return len(bits) + stuffed + 1 + 2 + 7 + INTERMISSION_BITS  # CRC delimiter, ACK slot and delimiter, EOF


def can_ns(can_id: int, data: bytes) -> int:
    return -(-can_bits(can_id, data) * 1_000_000_000 // CAN_BPS)


# enabled, mode, epoch, count; MIT p v kp kd t; POS_VEL p v; VEL v; FORCE_POS p v limit
COMMAND = struct.Struct("<?BHI5f2ff3f")
SENSED = struct.Struct("<3f")  # the raw angle (rad), speed (rad/s), torque (N m)
SENSED_AT = 64
FILE_BYTES = SENSED_AT + SENSED.size + 4


@dataclass(frozen=True)
class Command:
    """What the plant acts on: the newest command of each kind, positions on the raw angle. A new `epoch` starts the
    motor's loop again, so the plant misses no disable and enable between two of its steps."""

    enabled: bool = False  # while it isn't, the motor gives no torque, takes its mode's frames and keeps the last
    mode: int = MIT
    epoch: int = 0  # raised when it is enabled, and at a new mode while it is
    count: int = 0  # commands acted on
    mit: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)  # p, v, kp, kd, t
    pos_vel: tuple[float, float] = (0.0, 0.0)  # p, speed limit
    vel: float = 0.0
    force_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)  # p, speed limit (rad/s), torque limit (N m)

    def pack(self) -> bytes:
        return COMMAND.pack(self.enabled, self.mode, self.epoch & 0xFFFF, self.count, *self.mit, *self.pos_vel,
                            self.vel, *self.force_pos)

    @classmethod
    def unpack(cls, raw: bytes) -> Command:
        f = COMMAND.unpack(raw[:COMMAND.size])
        return cls(*f[:4], f[4:9], f[9:11], f[11], f[12:15])


class Motor:
    """One motor. `mem` is its register file, where the plant reads `state` and writes the feedback."""

    def __init__(self, motor_id: int, feedback_id: int, model: str, mem=None):
        self.motor_id, self.feedback_id = motor_id, feedback_id
        self.pmax, self.vmax, self.tmax = MAPPINGS[model]
        self.mem = bytearray(FILE_BYTES) if mem is None else mem
        self.zero = 0.0  # the raw angle it reads as 0
        self.following = False  # on a command it has had since it was enabled or took its mode
        self.bad_commands = 0  # frames of its mode with a number no motor can act on (`MOST`)
        self._set(Command())

    def _set(self, state: Command) -> None:
        """Rounded to f32, as the plant reads it."""
        raw = state.pack()
        self.mem[0:len(raw)] = raw
        self.state = Command.unpack(raw)

    def feedback(self) -> tuple[float, float, float]:
        """The angle from the zero, speed and torque, as the plant last wrote them."""
        p, v, t = SENSED.unpack(bytes(self.mem[SENSED_AT:SENSED_AT + SENSED.size]))
        return p - self.zero, v, t

    def _status(self) -> bytes:
        p, v, t = self.feedback()
        return encode_feedback(self.motor_id, ENABLED if self.state.enabled else DISABLED, p, v, t, self.pmax,
                               self.vmax, self.tmax)

    def addresses(self, can_id: int, data: bytes) -> bool:
        return (can_id in (self.motor_id, POS_VEL_ID + self.motor_id, VEL_ID + self.motor_id,
                           FORCE_POS_ID + self.motor_id)
                or (can_id == BROADCAST and len(data) >= 2 and data[0] | data[1] << 8 == self.motor_id))

    def handle(self, can_id: int, data: bytes) -> bytes | None:
        """Act on a frame addressed to this motor, and give its answer's data."""
        if len(data) != 8:
            raise Refused(f"motor {self.motor_id}: a frame of {len(data)} bytes on {can_id:#x}, not 8")
        if can_id == BROADCAST:
            return self._broadcast(data)
        if can_id == self.motor_id and data[:7] == b"\xff" * 7 and data[7] in (ENABLE, DISABLE, CLEAR, ZERO):
            return self._special(data[7])
        mode = {self.motor_id: MIT, POS_VEL_ID + self.motor_id: POS_VEL, VEL_ID + self.motor_id: VEL,
                FORCE_POS_ID + self.motor_id: FORCE_POS}[can_id]
        if mode != self.state.mode:
            return None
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
        """Follow a command, unless one of its `numbers` is past `MOST`: it then stays on the last (RTB's rule)."""
        if all(map(_usable, numbers)):
            self._set(replace(self.state, **command, count=self.state.count + 1))
            self.following = self.state.enabled
        else:
            self.bad_commands += 1

    def _special(self, code: int) -> bytes:
        if code == ENABLE and not self.state.enabled:  # a second changes nothing (assumed)
            self._set(replace(self.state, enabled=True, epoch=self.state.epoch + 1))
        elif code == DISABLE:
            self._set(replace(self.state, enabled=False))
            self.following = False
        elif code == ZERO and not self.state.enabled:  # only while disabled (the motor's manual)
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
            raise Refused(f"motor {self.motor_id}: register {rid} is not modelled")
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
        return {7: self.feedback_id, 8: self.motor_id, 9: 0, 10: self.state.mode, 21: self.pmax,
                22: self.vmax, 23: self.tmax}[rid]

    def _write_register(self, rid: int, value) -> None:
        if rid == 9:
            if value != 0:
                raise Refused(f"motor {self.motor_id}: TIMEOUT {value}: the motor's alarm when commands stop is not "
                              "modelled")
        elif rid == 10:
            if value not in MODES:
                raise Refused(f"motor {self.motor_id}: CTRL_MODE {value}, not one of {sorted(MODES)}")
            if value != self.state.mode:
                self._set(replace(self.state, mode=value, epoch=self.state.epoch + self.state.enabled))
                self.following = False
        elif not (_usable(value) and value > 0):
            raise Refused(f"motor {self.motor_id}: register {rid} set to {value}: a mapping is above 0 and at most "
                          f"{MOST:g}")
        else:
            self.pmax, self.vmax, self.tmax = (value if rid == r else old for r, old in
                                               zip((21, 22, 23), (self.pmax, self.vmax, self.tmax)))


def _usable(x: float) -> bool:
    return math.isfinite(x) and abs(x) <= MOST


class Bridge:
    """The bridge and the motors on its bus, behind a program's tty (links.py's `PtyLink`). It takes no time of its own
    (assumed). Only the answers are timed: a motor acts on a frame as soon as the bridge has it, up to 71 ms early where
    a program fills the bus, for later would move every command of the recorded references."""

    def __init__(self, motors: list[Motor], log=None):
        self.motors = motors
        self.log = log
        self._in = bytearray()  # not yet a whole frame
        self._usb_out = self._usb_in = self._can = 0  # when each is free
        self._read = 0  # when USB has carried every byte so far, those skipped or refused too
        self._frames_in = Arrivals()
        self.due, self.next_ns = self._frames_in.due, self._frames_in.next_ns
        self.frames = 0

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + usb_ns(len(data))
        self._in += data
        results: list[Taken] = []
        while True:
            at = self._in.find(TX_HEAD)
            if at < 0:  # keep a tail that may start a head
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

    def busy_ns(self) -> int:
        return max(self._read, self._can)
