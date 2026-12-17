"""A bus of Feetech STS3215 servos, as register files that answer protocol 0 the way `scservo_sdk` 1.0.0 speaks it.

LeKiwi's host (LeRobot's `lekiwi_host`, rtb/robots/lekiwi/realtime.py) talks to its nine servos through this bus,
unmodified: `FeetechMotorsBus` over `scservo_sdk` over pyserial. Read from LeRobot 0.6.1 (`motors/feetech/tables.py`,
`feetech.py`, `motors_bus.py`, `encoding_utils.py`) and `scservo_sdk` 1.0.0 (`protocol_packet_handler.py`,
`group_sync_read.py`, `group_sync_write.py`):

- **Packets.** An instruction is FF FF ID LEN INST PARAMS CHK, with LEN = params + 2 and CHK = ~(ID + LEN + INST +
  params) & 0xFF; a status is FF FF ID LEN ERR PARAMS CHK. Words are little-endian. Instructions: PING, READ, WRITE,
  SYNC READ (one status per listed servo, in the list's order) and SYNC WRITE (no status), to one servo or to all
  (broadcast 0xFE: every servo answers a PING, none a READ or WRITE).
- **Registers** (`STS_SMS_SERIES_CONTROL_TABLE`): each servo stores what it is written, reports model 777 and
  firmware 3.10, and holds the homing offset and position limits it is made with, so LeRobot finds it calibrated and
  never asks to calibrate. The plant samples each servo's controls as a unit and publishes its readings together.
  A READ or SYNC READ returns its status byte and data from the same update of that servo.
- **Signs.** Positions and velocities are sign and magnitude, bit 15 the sign; the homing offset's sign is bit 11.
- **Frames.** A servo works in the frame LeRobot reads and writes: Present_Position is the encoder less the homing
  offset (the firmware's subtraction), and Goal_Position and the limits are in the same frame. So the offset is only a
  register here: the physics reads goals and writes presents in LeRobot's frame (`goal_steps`, `sense`).
- **Goals.** A goal position beyond the servo's limits is held at the nearer limit, as the firmware holds it.

**On a tty** (`TtyBus`, the real-time host's): the bytes take their time on the wire at 1 Mbaud, and each status its
servo's Return_Delay_Time after the instruction's last byte.

Protocol gaps include EPROM persistence, register locking, REG WRITE/ACTION and response levels other than 1.
The standalone parser answers immediately. TtyBus models wire timing. Under physics calibrated, the arm uses the P gain,
speed and acceleration settings, live telemetry, torque/current limits and estimated overload protection. Firmware
3.10 acceleration semantics are extrapolated from BAM's 12 V measurements to this 7.4 V model. I and D are stored
only. Basic physics uses MuJoCo position actuators and constant telemetry.

Faults are injected by name, never at a guessed rate (rtb/kits/servobus.py's `Faults`): `drop` withholds the status of
an (instruction, servo, occurrence), `corrupt` spoils its checksum (LeRobot issue 4282: a corrupted Present_Velocity,
which 0.6.1 reads again up to twice). The register file's words, the faults and the log's hook are servobus.py's,
shared with the Dynamixel bus; the codec, the signs and the registers here are Feetech's.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..hosts.links import Arrivals, Refusal, Refused, Taken, taken, wire_ns
from .servobus import Faults, Registers, no_log

if TYPE_CHECKING:
    from .sts3215_law import Law

PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
BROADCAST = 0xFE
MODEL_STS3215 = 777
FIRMWARE = (3, 10)  # RTB's assumption: LeRobot checks only that all the servos on a bus agree

# addresses, from LeRobot's STS_SMS_SERIES_CONTROL_TABLE
MIN_LIMIT, MAX_LIMIT, MAX_TORQUE_LIMIT, PHASE, P_COEFFICIENT = 9, 11, 16, 18, 21
PROTECTION_CURRENT, HOMING, MODE, PROTECTIVE_TORQUE, PROTECTION_TIME, OVERLOAD_TORQUE = 28, 31, 33, 34, 35, 36
ACCELERATION, MAX_ACCELERATION, ACCELERATION_MULTIPLIER = 41, 85, 86
TORQUE, GOAL_POS, GOAL_VEL, TORQUE_LIMIT, LOCK = 40, 42, 46, 48, 55
PRESENT_POS, PRESENT_VEL, PRESENT_LOAD, PRESENT_VOLTAGE, PRESENT_TEMP, STATUS, PRESENT_CURRENT = (
    56, 58, 60, 62, 63, 65, 69
)
# Feetech STS3215 hardware error bits (Status register addr 65 & status-packet error byte)
ERR_VOLTAGE, ERR_TEMP, ERR_CURRENT, ERR_OVERLOAD = 1 << 0, 1 << 2, 1 << 3, 1 << 5
CURRENT_UNIT_A = 0.0065  # 6.5 mA per register unit (`Protection_Current`, `Present_Current`)
FILE_BYTES = 128  # a servo's register file, as RTB keeps it
# What a solver that drives the servos itself is told they lack (rtb/robots/so101/wire.py): the module's "not modelled"
MISSING = (
    "The emulated servos lack some of what Feetech's STS3215s have. REG WRITE and ACTION get no answer, and nothing "
    "written to the EPROM outlasts the episode. Under physics basic, an arm servo holds its goal by the simulation's own "
    "position servo (P/I/D, Acceleration and Lock are stored without effect, and load/voltage/current/temperature stay "
    "constant with no overload trip); under physics calibrated, torque limits, load, current, temperature and overload trips "
    "are modelled.")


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


@dataclass
class Servo(Registers):
    id: int
    homing_offset: int
    range_min: int
    range_max: int
    mem: bytearray = field(default_factory=lambda: bytearray(FILE_BYTES))

    def __post_init__(self):
        m = self.mem
        m[0], m[1] = FIRMWARE
        self.put(3, 2, MODEL_STS3215)
        m[5], m[6], m[7], m[8] = self.id, 0, 250, 1  # ID, 1 Mbaud, 500 us return delay, answer every packet
        self.put(MIN_LIMIT, 2, self.range_min)
        self.put(MAX_LIMIT, 2, self.range_max)
        m[13], m[14], m[15] = 70, 140, 40
        self.put(MAX_TORQUE_LIMIT, 2, 1000)
        m[PHASE] = 0x1C  # bit 4 set, so LeRobot's configure_motors clears it (RTB's assumption of the factory value)
        m[P_COEFFICIENT], m[22], m[23] = 32, 32, 0  # P, D and I as the factory leaves them
        self.put(PROTECTION_CURRENT, 2, 500)  # factory 500 * 6.5 mA = 3.25 A (LeRobot sets gripper to 250 = 1.625 A)
        self.put(HOMING, 2, sign_magnitude(self.homing_offset, 11))
        m[PROTECTIVE_TORQUE] = 20  # factory 20% foldback torque after overload trips
        m[PROTECTION_TIME] = 200  # factory 200 * 10 ms = 2.0 s continuous overload before foldback
        m[OVERLOAD_TORQUE] = 80  # factory 80% load threshold (LeRobot sets gripper to 25%)
        self.put(TORQUE_LIMIT, 2, 1000)
        m[MAX_ACCELERATION], m[ACCELERATION_MULTIPLIER] = 50, 1
        m[LOCK], m[PRESENT_VOLTAGE], m[PRESENT_TEMP] = 1, 120, 30

    @classmethod
    def over(cls, servo_id: int, mem) -> Servo:
        """A servo over a register file that has been set up already, with no factory values written: the devices
        process's, over the tables' file the plant made it in (rtb/hosts/realtime/tables.py)."""
        servo = object.__new__(cls)
        servo.id, servo.mem = servo_id, mem
        servo.homing_offset = from_sign_magnitude(servo.get(HOMING, 2), 11)
        servo.range_min, servo.range_max = servo.get(MIN_LIMIT, 2), servo.get(MAX_LIMIT, 2)
        return servo

    def snapshot(self) -> Servo:
        """One coherent set of controls. A WRITE can replace a goal and its limits in the same packet."""
        return Servo.over(self.id, self.mem[:])

    # ---------------------------------------------------------------- what the physics reads and writes
    @property
    def torque(self) -> bool:
        return self.mem[TORQUE] == 1

    @property
    def velocity_mode(self) -> bool:
        return self.mem[MODE] == 1

    @property
    def p_gain(self) -> int:
        """P_Coefficient, which physics calibrated's law reads (rtb/kits/sts3215_law.py); basic's servo ignores it."""
        return self.mem[P_COEFFICIENT]

    def write(self, addr: int, payload: bytes) -> None:
        """On firmware 3.10 the cap is applied when register 41 is written, including sync writes."""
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
    def max_torque_ratio(self) -> float:
        """Effective torque limit fraction in [0, 1] from min(Max_Torque_Limit, Torque_Limit) / 1000."""
        m_lim = min(1000, self.get(MAX_TORQUE_LIMIT, 2))
        t_lim = min(1000, self.get(TORQUE_LIMIT, 2))
        return min(m_lim, t_lim) / 1000.0

    @property
    def protection_current_a(self) -> float | None:
        """Protection_Current register in amps (6.5 mA/unit), or None when disabled (0)."""
        raw = self.get(PROTECTION_CURRENT, 2)
        return None if raw <= 0 else raw * CURRENT_UNIT_A

    @property
    def overload_threshold(self) -> float | None:
        """Overload_Torque load-fraction threshold in (0, 1], or None when disabled (0)."""
        raw = self.mem[OVERLOAD_TORQUE]
        return None if raw <= 0 else min(100, raw) / 100.0

    @property
    def protective_torque_ratio(self) -> float:
        """Protective_Torque foldback ratio in [0, 1] held after overload trips."""
        return min(100, self.mem[PROTECTIVE_TORQUE]) / 100.0

    @property
    def protection_time_s(self) -> float:
        """Protection_Time continuous overload window in seconds (10 ms/unit)."""
        return max(0.05, self.mem[PROTECTION_TIME] * 0.01)

    @property
    def status_error(self) -> int:
        """Current hardware status error bitmask (addr 65): 0 under basic, ERR_OVERLOAD etc. under calibrated."""
        return int(self.mem[STATUS])

    def goal_steps(self) -> int:
        """Goal_Position in LeRobot's frame, held to the servo's limits."""
        goal = from_sign_magnitude(self.get(GOAL_POS, 2), 15)
        return min(max(goal, self.get(MIN_LIMIT, 2)), self.get(MAX_LIMIT, 2))

    def goal_velocity(self) -> int:
        """Goal_Velocity, steps/s."""
        return from_sign_magnitude(self.get(GOAL_VEL, 2), 15)

    def present(self) -> tuple[int, int]:
        """Present_Position and Present_Velocity as the bus gives them (steps, steps/s)."""
        return from_sign_magnitude(self.get(PRESENT_POS, 2), 15), from_sign_magnitude(self.get(PRESENT_VEL, 2), 15)

    def sense(self, position_steps: int, velocity_steps: int, law: Law | None = None) -> None:
        """Publish one encoder sample, including its effort in calibrated. A bus read sees the old or new sample whole."""
        pos = sign_magnitude(int(position_steps), 15)
        vel = sign_magnitude(int(velocity_steps), 15)
        if law is None:
            self.mem[PRESENT_POS:PRESENT_LOAD] = struct.pack("<HH", pos, vel)
            return
        load = sign_magnitude(min(1000, max(-1000, round(law.load_frac * 1000))), 10)
        current = min(65535, round(abs(law.current_a) / CURRENT_UNIT_A))
        volts = min(255, max(0, round(law.volts * 10)))
        temp = min(255, max(0, round(law.temp_c)))
        # Leave unrelated bytes at 64 and 66–68 alone, including a concurrent host write.
        fields = struct.pack("<HHHBB", pos, vel, load, volts, temp)
        with self.group():
            self.mem[PRESENT_POS:PRESENT_TEMP + 1] = fields
            self.mem[STATUS] = ERR_OVERLOAD if law.overloaded else 0
            self.put(PRESENT_CURRENT, 2, current)

    def telemetry(self) -> dict[str, float | int]:
        """Read back live telemetry registers in SI units (`load`, `current_a`, `volts`, `temp_c`, `status`)."""
        return {
            "load": from_sign_magnitude(self.get(PRESENT_LOAD, 2), 10) / 1000.0,
            "current_a": self.get(PRESENT_CURRENT, 2) * CURRENT_UNIT_A,
            "volts": self.mem[PRESENT_VOLTAGE] / 10.0,
            "temp_c": int(self.mem[PRESENT_TEMP]),
            "status": int(self.mem[STATUS]),
        }

    def hold(self) -> None:
        """At power-up a servo's goal is where it is."""
        self.mem[GOAL_POS:GOAL_POS + 2] = self.mem[PRESENT_POS:PRESENT_POS + 2]


class Bus(Faults):
    """Servos on one wire. `feed` takes the bytes the host wrote and returns the servos' answers, in order, and each
    packet's result (links.py's `Taken`): one refused (malformed, or not modelled) loses none behind it. `log` gets every
    packet both ways, as ("h2s" | "s2h", packet)."""

    def __init__(self, servos: list[Servo], log=None):
        super().__init__()
        self.servos = {s.id: s for s in servos}
        self.buf = bytearray()
        self.log = log or no_log

    def feed(self, data: bytes) -> tuple[bytes, list[Taken]]:
        self.buf += data
        out, results = bytearray(), []
        while True:
            start = self.buf.find(b"\xff\xff")
            if start < 0:
                del self.buf[:max(len(self.buf) - 1, 0)]
                return bytes(out), results
            del self.buf[:start]
            if len(self.buf) < 4 or len(self.buf) < self.buf[3] + 4:
                return bytes(out), results
            packet = bytes(self.buf[:self.buf[3] + 4])
            del self.buf[:len(packet)]
            results.append(taken(self._packet, packet, out))

    def _packet(self, packet: bytes, out: bytearray) -> None:
        if len(packet) < 6 or checksum(packet[2:-1]) != packet[-1]:
            raise Refused(f"the host sent a packet too short or with a bad checksum: {packet.hex()}")
        self.log("h2s", packet)
        for reply in self._answer(packet[2], packet[4], packet[5:-1]):
            self.log("s2h", reply)
            out += reply

    def _status(self, inst: int, servo: Servo, addr: int = 0, n: int = 0) -> list[bytes]:
        # Read the packet's error byte and payload from the same register generation.
        sample = servo.mem[:]
        packet = self.faulted(inst, servo.id, status(servo.id, bytes(sample[addr:addr + n]), error=sample[STATUS]))
        return [] if packet is None else [packet]

    def _answer(self, servo_id: int, inst: int, params: bytes) -> list[bytes]:
        """The statuses. Every servo answers a broadcast PING, which LeRobot's `_broadcast_ping` reads until its timeout.
        No servo answers a broadcast READ or WRITE (`scservo_sdk` refuses to send a broadcast READ, and waits for no
        status after a broadcast)."""
        if inst == SYNC_WRITE:
            addr, n = _span(inst, params, params[1:2])
            if (len(params) - 2) % (n + 1):
                raise Refused(f"a SYNC WRITE whose data does not split into {n}-byte slices: {params.hex()}")
            for i in range(2, len(params), n + 1):
                if params[i] in self.servos:
                    self.servos[params[i]].write(addr, params[i + 1:i + 1 + n])
            return []
        if inst == SYNC_READ:
            addr, n = _span(inst, params, params[1:2])
            return [r for sid in params[2:] if sid in self.servos
                    for r in self._status(inst, self.servos[sid], addr, n)]
        if inst not in (PING, READ, WRITE):
            raise Refused(f"instruction {inst:#x} is not emulated")
        to_all = servo_id == BROADCAST
        servos = [s for sid, s in self.servos.items() if to_all or sid == servo_id]
        if inst == PING:
            return [r for s in servos for r in self._status(inst, s)]
        if inst == WRITE:
            addr, n = _span(inst, params, bytes([max(0, len(params) - 1)]))
            for s in servos:
                s.write(addr, params[1:])
            return [] if to_all else [r for s in servos for r in self._status(inst, s)]
        addr, n = _span(inst, params, params[1:2])
        return [] if to_all else [r for s in servos for r in self._status(inst, s, addr, n)]


def _span(inst: int, params: bytes, count: bytes) -> tuple[int, int]:
    """(address, length) of an instruction's registers, all in the file: refused when its parameters don't say, or say
    past the file's end, which RTB doesn't model."""
    if not params or not count or params[0] + count[0] > FILE_BYTES:
        raise Refused(f"instruction {inst:#x} names no registers of a servo's {FILE_BYTES}: {params.hex()}")
    return params[0], count[0]


BAUD = 1_000_000  # Baud_Rate 0, the servos' as made and as LeRobot's FeetechMotorsBus keeps them
DELAY_UNIT_NS = 2_000  # Return_Delay_Time counts 2 µs


class TtyBus:
    """The bus behind a Linux program's tty (rtb/hosts/links.py's `PtyLink`, the device it serves): LeKiwi's /dev/ttyACM0
    on the real-time host, which LeRobot's FeetechMotorsBus drives through pyserial. The program's writes go on the wire
    back to back (half duplex: a write made while earlier bytes are still on the wire starts when they end); each servo
    answers its Return_Delay_Time after the instruction's last byte, or after the status before its own in a SYNC READ,
    and a status reaches the program at its last byte. The tty's baud is the program's (termios); bytes at a baud other
    than the servos' are refused, since what a servo makes of them is not modelled. `link(tty)` makes the link."""

    def __init__(self, bus: Bus):
        self.bus = bus
        self.port = None
        self._free = 0  # when the bus is quiet again: the program's last bytes and the statuses they asked for
        self._read = 0  # when the wire has carried every byte the program wrote, at the servos' baud: the refused ones too
        self._statuses = Arrivals()  # on their way
        self.t_ns = 0  # when the bytes being fed reached the tty, on the host's clock: the bus's log's time

    def link(self, tty):
        from ..hosts.links import PtyLink

        self.port = PtyLink(self, tty)
        return self.port

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + wire_ns(len(data), BAUD)
        baud = self.port.tty.termios2()[1]
        if baud != BAUD:
            return [Refusal(f"the program sent {len(data)} bytes at {baud} baud on a bus at {BAUD}: what the servos make "
                            "of them is not modelled")]
        at = max(t_ns, self._free) + wire_ns(len(data), baud)
        self.t_ns = t_ns
        replies, results = self.bus.feed(data)
        while replies:
            packet, replies = replies[:replies[3] + 4], replies[replies[3] + 4:]
            servo = self.bus.servos.get(packet[2])
            at += (servo.mem[7] * DELAY_UNIT_NS if servo is not None else 0) + wire_ns(len(packet), baud)
            self._statuses.put(at, packet)
        self._free = at
        return results

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        return self._statuses.due(t_ns)

    def next_ns(self) -> int | None:
        return self._statuses.next_ns()

    def busy_ns(self) -> int:
        return max(self._read, self._free)
