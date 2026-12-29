"""A bus of Feetech STS3215 servos, as register files that answer protocol 0 as `scservo_sdk` 1.0.0 speaks it, which
LeRobot 0.6.1's `FeetechMotorsBus` uses.

An instruction is FF FF ID LEN INST PARAMS CHK, a status FF FF ID LEN ERR PARAMS CHK, words little-endian. Positions and
velocities are sign and magnitude, the sign in bit 15 (bit 11 for the homing offset). Positions and limits are in
LeRobot's frame, the encoder less the homing offset, so the physics works in it and the offset is only a register. Not
modelled: EPROM persistence, register locking, REG WRITE, ACTION, response levels other than 1, and the I and D gains.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, NamedTuple

from ..hosts.links import Refused, Taken, taken, wire_ns
from .servobus import Faults, Registers, no_log

if TYPE_CHECKING:
    from .sts3215_law import Law

PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
BROADCAST = 0xFE
MODEL_STS3215 = 777
FIRMWARE = (3, 10)  # assumed: LeRobot checks only that a bus's servos agree

# from LeRobot's STS_SMS_SERIES_CONTROL_TABLE
MIN_LIMIT, MAX_LIMIT, MAX_TORQUE_LIMIT, PHASE, P_COEFFICIENT = 9, 11, 16, 18, 21
PROTECTION_CURRENT, HOMING, MODE, PROTECTIVE_TORQUE, PROTECTION_TIME, OVERLOAD_TORQUE = 28, 31, 33, 34, 35, 36
ACCELERATION, MAX_ACCELERATION, ACCELERATION_MULTIPLIER = 41, 85, 86
TORQUE, GOAL_POS, GOAL_VEL, TORQUE_LIMIT, LOCK = 40, 42, 46, 48, 55
PRESENT_POS, PRESENT_VEL, PRESENT_LOAD, PRESENT_VOLTAGE, PRESENT_TEMP, STATUS, PRESENT_CURRENT = (
    56, 58, 60, 62, 63, 65, 69
)
ERR_OVERLOAD = 1 << 5  # a bit of the Status register and of a status packet's error
BAUD = 1_000_000  # Baud_Rate 0, which LeRobot keeps
DELAY_UNIT_NS = 2_000  # Return_Delay_Time's
CURRENT_UNIT_A = 0.0065  # of Protection_Current and Present_Current
FILE_BYTES = 128
MISSING = (  # told to a solver that drives the servos itself
    "The emulated servos lack some of what Feetech's STS3215s have. REG WRITE and ACTION get no answer, and nothing "
    "written to the EPROM outlasts the episode. Torque limits, load, current, temperature and "
    "overload trips are modelled.")


def sign_magnitude(value: int, bit: int) -> int:
    return (1 << bit) | -value if value < 0 else value


def from_sign_magnitude(raw: int, bit: int) -> int:
    magnitude = raw & ((1 << bit) - 1)
    return -magnitude if raw >> bit & 1 else magnitude


def checksum(body: bytes) -> int:
    return ~sum(body) & 0xFF


def status(servo_id: int, params: bytes = b"", error: int = 0) -> bytes:
    body = bytes([servo_id, len(params) + 2, error]) + params
    return b"\xff\xff" + body + bytes([checksum(body)])


class Limits(NamedTuple):
    """What bounds a servo's motor. A share is of full load; `current_a` and `overload` at 0 don't."""

    torque: float = 1.0  # a share
    current_a: float = 0.0
    overload: float = 0.0  # the share asked for at a stall that, held for `protection_s`, trips the servo
    protective: float = 0.2  # the share it has while tripped
    protection_s: float = 2.0


class Servo(Registers):
    def __init__(self, servo_id: int, homing_offset: int, range_min: int, range_max: int, mem=None):
        self.id, self.range_min, self.range_max = servo_id, range_min, range_max
        self.mem = m = bytearray(FILE_BYTES) if mem is None else mem
        m[0], m[1] = FIRMWARE
        self.put(3, 2, MODEL_STS3215)
        m[5], m[6], m[7], m[8] = servo_id, 0, 250, 1  # ID, 1 Mbaud, 500 us return delay, answer every packet
        self.put(MIN_LIMIT, 2, range_min)
        self.put(MAX_LIMIT, 2, range_max)
        m[13], m[14], m[15] = 70, 140, 40
        self.put(MAX_TORQUE_LIMIT, 2, 1000)
        m[PHASE] = 0x1C  # assumed: bit 4 is set, which LeRobot's configure_motors clears
        m[P_COEFFICIENT], m[22], m[23] = 32, 32, 0  # P, D and I from the factory
        self.put(PROTECTION_CURRENT, 2, 500)  # factory: 3.25 A
        self.put(HOMING, 2, sign_magnitude(homing_offset, 11))
        m[PROTECTIVE_TORQUE] = 20  # factory: %, once overloaded
        m[PROTECTION_TIME] = 200  # factory: 2.0 s of overload before that
        m[OVERLOAD_TORQUE] = 80  # factory: % of load
        self.put(TORQUE_LIMIT, 2, 1000)
        m[MAX_ACCELERATION], m[ACCELERATION_MULTIPLIER] = 50, 1
        m[LOCK], m[PRESENT_VOLTAGE], m[PRESENT_TEMP] = 1, 120, 30

    @classmethod
    def over(cls, servo_id: int, mem) -> Servo:
        """Over a register file that is already set up."""
        servo = object.__new__(cls)
        servo.id, servo.mem = servo_id, mem
        return servo

    def snapshot(self) -> Servo:
        """One coherent set of controls: a WRITE can replace a goal and its limits in one packet."""
        return Servo.over(self.id, self.mem[:])

    @property
    def torque(self) -> bool:
        return self.mem[TORQUE] == 1

    @property
    def velocity_mode(self) -> bool:
        return self.mem[MODE] == 1

    @property
    def p_gain(self) -> int:
        return self.mem[P_COEFFICIENT]

    def write(self, addr: int, payload: bytes) -> None:
        """Store it. Firmware 3.10 caps register 41 (acceleration) as it is written."""
        end = addr + len(payload)
        if addr <= ACCELERATION < end and (cap := self.mem[MAX_ACCELERATION]):
            data = bytearray(payload)
            data[ACCELERATION - addr] = min(data[ACCELERATION - addr], cap)
            payload = bytes(data)
        self.mem[addr:end] = payload

    @property
    def acceleration_steps_s2(self) -> int:
        units = self.mem[ACCELERATION] or self.mem[MAX_ACCELERATION] * self.mem[ACCELERATION_MULTIPLIER]
        return 100 * units

    @property
    def limits(self) -> Limits:
        """As the registers set them."""
        torque = min(1000, self.get(MAX_TORQUE_LIMIT, 2), self.get(TORQUE_LIMIT, 2)) / 1000
        return Limits(torque, self.get(PROTECTION_CURRENT, 2) * CURRENT_UNIT_A,
                      min(100, self.mem[OVERLOAD_TORQUE]) / 100, min(100, self.mem[PROTECTIVE_TORQUE]) / 100,
                      max(0.05, self.mem[PROTECTION_TIME] * 0.01))

    def goal_steps(self) -> int:
        """Held to the servo's limits, as the firmware holds it."""
        goal = from_sign_magnitude(self.get(GOAL_POS, 2), 15)
        return min(max(goal, self.get(MIN_LIMIT, 2)), self.get(MAX_LIMIT, 2))

    def goal_velocity(self) -> int:
        """Steps/s."""
        return from_sign_magnitude(self.get(GOAL_VEL, 2), 15)

    def present(self) -> tuple[int, int]:
        """Present_Position and Present_Velocity: steps, steps/s."""
        return from_sign_magnitude(self.get(PRESENT_POS, 2), 15), from_sign_magnitude(self.get(PRESENT_VEL, 2), 15)

    def sense(self, position_steps: int, velocity_steps: int, law: Law | None = None) -> None:
        """Publish one sample. A bus read sees the old or the new one whole."""
        pos = sign_magnitude(int(position_steps), 15)
        vel = sign_magnitude(int(velocity_steps), 15)
        if law is None:
            self.mem[PRESENT_POS:PRESENT_LOAD] = struct.pack("<HH", pos, vel)
            return
        load = sign_magnitude(min(1000, max(-1000, round(law.load_frac * 1000))), 10)
        current = min(65535, round(abs(law.current_a) / CURRENT_UNIT_A))
        volts = min(255, max(0, round(law.volts * 10)))
        temp = min(255, max(0, round(law.temp_c)))
        # bytes 64 and 66-68 are left alone: the host may be writing there
        fields = struct.pack("<HHHBB", pos, vel, load, volts, temp)
        with self.group():
            self.mem[PRESENT_POS:PRESENT_TEMP + 1] = fields
            self.mem[STATUS] = ERR_OVERLOAD if law.overloaded else 0
            self.put(PRESENT_CURRENT, 2, current)

    def telemetry(self) -> dict[str, float | int]:
        """In SI units."""
        return {
            "load": from_sign_magnitude(self.get(PRESENT_LOAD, 2), 10) / 1000.0,
            "current_a": self.get(PRESENT_CURRENT, 2) * CURRENT_UNIT_A,
            "volts": self.mem[PRESENT_VOLTAGE] / 10.0,
            "temp_c": int(self.mem[PRESENT_TEMP]),
            "status": int(self.mem[STATUS]),
        }

    def hold(self) -> None:
        """At power-up the goal is where the servo is."""
        self.mem[GOAL_POS:GOAL_POS + 2] = self.mem[PRESENT_POS:PRESENT_POS + 2]


class Bus(Faults):
    """Servos on one wire, which answer in order."""

    baud = BAUD

    def __init__(self, servos: list[Servo], log=None):
        super().__init__()
        self.servos = {s.id: s for s in servos}
        self.buf = bytearray()
        self.log = log or no_log

    def take(self, t_ns: int, data: bytes) -> tuple[list[tuple[int, bytes]], list[Taken]]:
        """What `TtyBus` asks. A servo answers its Return_Delay_Time after the instruction, or the status before."""
        statuses, results = self.feed(data)
        at = t_ns + wire_ns(len(data), BAUD)
        out = []
        for packet in statuses:
            at += self.servos[packet[2]].mem[7] * DELAY_UNIT_NS + wire_ns(len(packet), BAUD)
            out.append((at, packet))
        return out, results

    def feed(self, data: bytes) -> tuple[list[bytes], list[Taken]]:
        """The statuses, and a result a packet."""
        self.buf += data
        out: list[bytes] = []
        results: list[Taken] = []
        while True:
            start = self.buf.find(b"\xff\xff")
            if start < 0:
                del self.buf[:max(len(self.buf) - 1, 0)]
                return out, results
            del self.buf[:start]
            if len(self.buf) < 4 or len(self.buf) < self.buf[3] + 4:
                return out, results
            packet = bytes(self.buf[:self.buf[3] + 4])
            del self.buf[:len(packet)]
            results.append(taken(self._packet, packet, out))

    def _packet(self, packet: bytes, out: list[bytes]) -> None:
        if len(packet) < 6 or checksum(packet[2:-1]) != packet[-1]:
            raise Refused(f"the host sent a packet too short or with a bad checksum: {packet.hex()}")
        self.log("h2s", packet)
        servo_id, inst, params = packet[2], packet[4], packet[5:-1]
        addr = n = 0  # of the registers that the statuses carry
        if inst == SYNC_WRITE:
            addr, n = _span(inst, params, params[1:2])
            if (len(params) - 2) % (n + 1):
                raise Refused(f"a SYNC WRITE whose data does not split into {n}-byte slices: {params.hex()}")
            for i in range(2, len(params), n + 1):
                if params[i] in self.servos:
                    self.servos[params[i]].write(addr, params[i + 1:i + 1 + n])
            return
        if inst == SYNC_READ:
            addr, n = _span(inst, params, params[1:2])
            answer = [self.servos[i] for i in params[2:] if i in self.servos]
        elif inst in (PING, READ, WRITE):
            answer = [s for s in self.servos.values() if servo_id in (s.id, BROADCAST)]
            if inst == READ:
                addr, n = _span(inst, params, params[1:2])
            elif inst == WRITE:
                to, _ = _span(inst, params, bytes([max(0, len(params) - 1)]))
                for s in answer:
                    s.write(to, params[1:])
            if servo_id == BROADCAST and inst != PING:
                return
        else:
            raise Refused(f"instruction {inst:#x} is not emulated")
        for servo in answer:
            sample = servo.mem[:]  # the error byte and the data from one update of the servo
            reply = self.faulted(inst, servo.id, status(servo.id, bytes(sample[addr:addr + n]), sample[STATUS]))
            if reply is not None:
                self.log("s2h", reply)
                out.append(reply)


def _span(inst: int, params: bytes, count: bytes) -> tuple[int, int]:
    """(address, length) of an instruction's registers, refused where they aren't all in the file."""
    if not params or not count or params[0] + count[0] > FILE_BYTES:
        raise Refused(f"instruction {inst:#x} names no registers of a servo's {FILE_BYTES}: {params.hex()}")
    return params[0], count[0]
