"""The Crazyflie's CRTP: its constants and encodings, and RTB's own client of the firmware.

CRTP is Bitcraze's radio protocol: a packet is a header byte (the port in the high 4 bits, the channel in the low 2,
and two bits cflib sets, which the radio's safelink reuses) and up to 30 bytes of data. Sources (read 2 November
2026): crazyflie-firmware 2026.08's `crtp.h`, `param_logic.c`, `log.c`, `crtp_commander_generic.c`,
`crtp_commander_high_level.c`, `console.c`, and cflib's `crazyflie/` modules (`param.py`, `log.py`, `toc.py`,
`commander.py`, `high_level_commander.py`), whose bytes the client sends as they are.

`Client` is the firmware's CRTP client for the world's own drivers (references, gates, the bridge and tests, design
§4): deterministic, threadless and on the world's clock. It queues the packets a cflib call would send (`out`, which the
world's radio, rtb/robots/crazyflie/radio.py, sends one per tick) and reads what comes back (`receive`): the console's
text, parameter values, log blocks' rows and the tables' sizes and CRCs. Ids come from the firmware's `toc.json`, as
cflib takes them from a TOC it has cached by CRC (`check_toc` compares the firmware's CRCs with the file's). It waits
for nothing: its owner steps the world until what it needs has arrived.
"""

from __future__ import annotations

import math
import struct
from collections import defaultdict, deque
from dataclasses import dataclass

# ports (crtp.h)
CONSOLE, PARAM, COMMANDER, MEM, LOG, LOCALIZATION, GENERIC, HL, SUPERVISOR, PLATFORM, LINK = (
    0, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15)
PROTOCOL = 12  # CRTP_PROTOCOL_VERSION; cflib speaks to the supervisor port only from 12
NULL = 0xFF  # the null packet: port 15, channel 3 (with cflib's two bits)
RESERVED = 0x0C  # the header's two bits cflib sets on every packet (the radio's safelink counters replace them)
# errors the firmware answers with (newlib's errno values)
ENOENT, E2BIG, ENOEXEC, ENOMEM, EEXIST = 2, 7, 8, 12, 17
PARAM_NOT_FOUND = 2  # param_logic.c: a write to an id it does not have
# the tables of contents (version 2), the same in the parameters' and the log's (channel 0)
TOC_ITEM, TOC_INFO = 2, 3
# parameters: channels and type bits (param.h)
PARAM_TOC, PARAM_READ, PARAM_WRITE, PARAM_MISC = 0, 1, 2, 3
PARAM_UINT8 = 0x08  # one byte, an integer, unsigned
PARAM_FLOAT, PARAM_UNSIGNED, PARAM_CORE, PARAM_RONLY, PARAM_GROUP = 0x04, 0x08, 0x20, 0x40, 0x80
# log: channels, variable types (log.h: the code, and how it is packed), control commands (log.c)
LOG_TOC, LOG_CONTROL, LOG_DATA = 0, 1, 2
SIZE = {1: 1, 2: 2, 3: 4, 4: 1, 5: 2, 6: 4, 7: 4, 8: 2}
UINT8, UINT16, UINT32, INT8, INT16, INT32, FLOAT, FP16 = 1, 2, 3, 4, 5, 6, 7, 8
LOG_FORMAT = {UINT8: "B", UINT16: "H", UINT32: "I", INT8: "b", INT16: "h", INT32: "i", FLOAT: "f", FP16: "e"}
LOG_MAX_BLOCKS, LOG_MAX_OPS, LOG_MAX_LEN = 16, 128, 26
CREATE_MAX = 9  # variables a version-2 CREATE packet holds: the command, the block, then 3 bytes each, in 30
DELETE, START, STOP, RESET, CREATE, APPEND, START_V2 = 2, 3, 4, 5, 6, 7, 8
# the supervisor's (crtp_supervisor.c): channel 0 asks, channel 1 commands; the response sets the top bit of the command
SUPERVISOR_INFO, SUPERVISOR_COMMAND = 0, 1
GET_BITFIELD, ARM, RECOVER, EMERGENCY_STOP, RESPONSE = 0x0C, 1, 2, 3, 0x80
# the high-level commander's commands (port 8, crtp_commander_high_level.c)
HL_STOP, HL_TAKEOFF_2, HL_LAND_2, HL_SPIRAL, HL_GO_TO_2 = 3, 7, 8, 11, 12
ALL_GROUPS = 0
# the generic commander (port 7): channel 0 setpoint types, channel 1 meta commands
SETPOINT, META = 0, 1
STOP_SETPOINT, FULL_STATE, POSITION, VELOCITY_WORLD, ZDISTANCE, HOVER, MANUAL = 0, 6, 7, 8, 9, 10, 11
NOTIFY_SETPOINT_STOP = 0


def header(port: int, channel: int) -> int:
    """A packet's header as cflib makes it: port, channel and its two reserved bits."""
    return (port & 0x0F) << 4 | RESERVED | channel & 0x03


def packet(port: int, channel: int, data: bytes = b"") -> bytes:
    if len(data) > 30:
        raise ValueError(f"a CRTP packet carries at most 30 bytes of data, not {len(data)}")
    return bytes([header(port, channel)]) + data


def split(raw: bytes) -> tuple[int, int, bytes]:
    """(port, channel, data) of a packet."""
    return raw[0] >> 4, raw[0] & 0x03, raw[1:]


def is_null(raw: bytes) -> bool:
    """A link-control null (port 15, channel 3), which cflib ignores."""
    return raw[0] & 0xF3 == 0xF3


def pack(kind: int, value) -> bytes:
    """A log value as the type a client fetches it as (the firmware converts as C does)."""
    if kind == FLOAT:
        return struct.pack("<f", float(value))
    if kind == FP16:
        return struct.pack("<e", float(value))
    size = SIZE[kind]
    return (int(value) & ((1 << 8 * size) - 1)).to_bytes(size, "little")


def compress_quaternion(q) -> int:
    """A unit quaternion (x, y, z, w) in 32 bits, as cflib's `utils.encoding.compress_quaternion` makes it (the
    firmware's quatcompress.h): the largest component's index, then the other three in 10 bits each, a sign (relative
    to the largest's) and a 9-bit magnitude."""
    n = math.sqrt(sum(float(x) * float(x) for x in q))
    q = [float(x) / n for x in q]
    big = 0
    for i in range(1, 4):
        if abs(q[i]) > abs(q[big]):
            big = i
    negate = q[big] < 0
    comp = big
    for i in range(4):
        if i != big:
            comp = comp << 10 | int((q[i] < 0) ^ negate) << 9 | int(511 * (abs(q[i]) / math.sqrt(0.5)) + 0.5)
    return comp


def param_format(kind: int) -> str:
    """The struct format of a parameter's value, from its type byte (param.h)."""
    size = 1 << (kind & 0x03)
    if kind & PARAM_FLOAT:
        return {4: "<f", 8: "<d"}[size]
    fmt = {1: "b", 2: "h", 4: "i", 8: "q"}[size]
    return "<" + (fmt.upper() if kind & PARAM_UNSIGNED else fmt)


@dataclass
class Asked:
    """A parameter's read or write, and the firmware's answer to it once it comes: `{"name", "value"}`, or for a read
    that failed `{"name", "error"}`."""
    name: str
    answer: dict | None = None


class Client:
    """RTB's CRTP client of one drone's firmware (see the module's text). `toc`: the firmware's toc.json; `rows`: what
    each log block brings down, kept when one is given (the bench's), for an episode has no use for a log that grows
    with it."""

    def __init__(self, toc: dict, rows: dict[int, list[tuple[int, dict]]] | None = None):
        self.params = {f"{v['group']}.{v['name']}": (v["id"], v["type"]) for v in toc["param"]["variables"]}
        self.log_vars = {f"{v['group']}.{v['name']}": (v["id"], v["type"] & 0x0F) for v in toc["log"]["variables"]}
        self.expected_toc = {PARAM: (len(toc["param"]["variables"]), int(toc["param"]["crc"], 16)),
                             LOG: (len(toc["log"]["variables"]), int(toc["log"]["crc"], 16))}
        self.by_param_id = {ident: name for name, (ident, _) in self.params.items()}
        self.out: deque[bytes] = deque()  # what the radio sends next, one packet a tick
        self.console = ""  # everything the firmware printed on its console
        self.values: dict[str, float | int] = {}  # parameters as last read
        self.errors: dict[str, int] = {}  # parameters whose last read failed: the error
        # each parameter's reads and writes with no answer yet, oldest first, by (channel, name): the firmware answers
        # each in its turn (param_task.c takes one packet at a time), so an answer is the oldest's
        self.unanswered: defaultdict[tuple[int, str], deque[Asked]] = defaultdict(deque)
        self.toc_info: dict[int, tuple[int, int]] = {}  # port: (count, CRC) as the firmware reports them
        self.blocks: dict[int, list[tuple[str, int]]] = {}  # log block id: its variables (name, type)
        self.control: list[tuple[int, int, int]] = []  # the log's control replies: (command, block, result)
        self.rows = rows  # log block id: (firmware ms, {name: value}) as received
        self.latest: dict[str, float | int] = {}  # every logged variable's latest value

    def _send(self, port: int, channel: int, data: bytes = b"") -> None:
        self.out.append(packet(port, channel, data))

    # ---------------------------------------------------------------- the tables
    def request_toc_info(self, port: int) -> None:
        self._send(port, 0, bytes([TOC_INFO]))

    def check_toc(self) -> None:
        """The firmware's tables, as it reported them, are toc.json's (cflib's cache would be valid)."""
        for port, want in self.expected_toc.items():
            if self.toc_info.get(port) != want:
                raise AssertionError(f"port {port}'s TOC is {self.toc_info.get(port)}, toc.json says {want}")

    # ---------------------------------------------------------------- parameters
    def _ask(self, channel: int, name: str, data: bytes) -> Asked:
        self._send(PARAM, channel, data)
        asked = Asked(name)
        self.unanswered[channel, name].append(asked)
        return asked

    def _answer(self, channel: int, name: str, answer: dict) -> None:
        waiting = self.unanswered[channel, name]
        if waiting:  # else it was asked of an earlier boot
            waiting.popleft().answer = {"name": name, **answer}

    def read_param(self, name: str) -> Asked:
        self.values.pop(name, None)
        self.errors.pop(name, None)
        return self._ask(PARAM_READ, name, struct.pack("<H", self.params[name][0]))

    def write_param(self, name: str, value) -> Asked:
        """cflib's `param.set_value`: the value made the parameter's type (a float, or an integer as cflib's `int()`
        makes it) and packed. A name the table lacks raises KeyError, a read-only one ValueError and a value its type
        cannot hold struct.error, all before anything is sent."""
        ident, kind = self.params[name]
        if kind & PARAM_RONLY:
            raise ValueError(f"{name} is read-only")
        fmt = param_format(kind)
        data = struct.pack("<H", ident) + struct.pack(fmt, float(value) if fmt[1] in "fd" else int(value))
        return self._ask(PARAM_WRITE, name, data)

    # ---------------------------------------------------------------- log blocks
    def log_block(self, block: int, names: list[str], period_ms: int) -> None:
        """Create block `block` of these variables (fetched as their own types) and start it at this period, as
        cflib's LogConfig does (create version 2, then start with the period in tens of ms)."""
        if period_ms % 10 or not 10 <= period_ms <= 2550:
            raise ValueError(f"a log period is 10 to 2550 ms in steps of 10, not {period_ms}")
        variables = [(name, self.log_vars[name][1]) for name in names]
        if sum(SIZE[k] for _, k in variables) > LOG_MAX_LEN:
            raise ValueError(f"a log block carries at most {LOG_MAX_LEN} bytes")
        if len(variables) > CREATE_MAX:  # cflib sends the rest in APPEND packets; no caller of this client needs that
            raise ValueError(f"one CREATE packet holds {CREATE_MAX} variables, not {len(variables)}: make two blocks")
        self.blocks[block] = variables
        if self.rows is not None:
            self.rows[block] = []
        ops = b"".join(struct.pack("<BH", kind, self.log_vars[name][0]) for name, kind in variables)
        self._send(LOG, LOG_CONTROL, bytes([CREATE, block]) + ops)
        self._send(LOG, LOG_CONTROL, bytes([START, block, period_ms // 10]))

    def reset_logging(self) -> None:
        """Delete every log block, as cflib's `Log.refresh_toc` does first on each connection (CMD_RESET_LOGGING)."""
        self.blocks.clear()
        self._send(LOG, LOG_CONTROL, bytes([RESET]))

    # ---------------------------------------------------------------- the high-level commander (port 8)
    def takeoff(self, height_m: float, duration_s: float, yaw: float | None = None) -> None:
        self._send(HL, 0, struct.pack("<BBff?f", HL_TAKEOFF_2, ALL_GROUPS, height_m, 0.0 if yaw is None else yaw,
                                      yaw is None, duration_s))

    def land(self, height_m: float, duration_s: float, yaw: float | None = None) -> None:
        self._send(HL, 0, struct.pack("<BBff?f", HL_LAND_2, ALL_GROUPS, height_m, 0.0 if yaw is None else yaw,
                                      yaw is None, duration_s))

    def go_to(self, x: float, y: float, z: float, yaw: float, duration_s: float, relative: bool = False,
              linear: bool = False) -> None:
        self._send(HL, 0, struct.pack("<BBBBfffff", HL_GO_TO_2, ALL_GROUPS, relative, linear, x, y, z, yaw,
                                      duration_s))

    def spiral(self, angle: float, r0: float, rF: float, ascent: float, duration_s: float, sideways: bool = False,
               clockwise: bool = False) -> None:
        """cflib saturates the angle at 2 pi either way and the radii at 0 before it sends."""
        angle = max(-2 * math.pi, min(2 * math.pi, angle))
        self._send(HL, 0, struct.pack("<BBBBfffff", HL_SPIRAL, ALL_GROUPS, sideways, clockwise, angle, max(r0, 0.0),
                                      max(rF, 0.0), ascent, duration_s))

    def hl_stop(self) -> None:
        self._send(HL, 0, struct.pack("<BB", HL_STOP, ALL_GROUPS))

    # ---------------------------------------------------------------- the generic commander (port 7)
    def velocity_world(self, vx: float, vy: float, vz: float, yawrate_deg: float) -> None:
        self._send(GENERIC, SETPOINT, struct.pack("<Bffff", VELOCITY_WORLD, vx, vy, vz, yawrate_deg))

    def hover(self, vx: float, vy: float, yawrate_deg: float, z: float) -> None:
        self._send(GENERIC, SETPOINT, struct.pack("<Bffff", HOVER, vx, vy, yawrate_deg, z))

    def position(self, x: float, y: float, z: float, yaw_deg: float) -> None:
        self._send(GENERIC, SETPOINT, struct.pack("<Bffff", POSITION, x, y, z, yaw_deg))

    def stop_setpoint(self) -> None:
        self._send(GENERIC, SETPOINT, struct.pack("<B", STOP_SETPOINT))

    def notify_setpoint_stop(self, remain_valid_ms: int = 0) -> None:
        self._send(GENERIC, META, struct.pack("<BI", NOTIFY_SETPOINT_STOP, remain_valid_ms))

    def zdistance(self, roll: float, pitch: float, yawrate_deg: float, z: float) -> None:
        self._send(GENERIC, SETPOINT, struct.pack("<Bffff", ZDISTANCE, roll, pitch, yawrate_deg, z))

    def full_state(self, pos, vel, acc, quat, rates_rad) -> None:
        """cflib's `send_full_state_setpoint`: the position, velocity and acceleration in mm, mm/s and mm/s^2, and the
        body rates (rad/s) sent as milliradians a second, each as cflib's `int(v * 1000)` truncates it to an int16 (its
        docstring says the rates are degrees a second; the firmware reads them as milliradians); the attitude
        quaternion (x, y, z, w) compressed."""
        ints = [int(v * 1000) for v in (*pos, *vel, *acc, *rates_rad)]
        self._send(GENERIC, SETPOINT, struct.pack("<BhhhhhhhhhIhhh", FULL_STATE, *ints[:9], compress_quaternion(quat),
                                                  *ints[9:]))

    def manual(self, roll: float, pitch: float, yawrate_deg: float, thrust_pct: float, rate: bool) -> None:
        """cflib's `send_setpoint_manual`: the thrust from its percentage, 10001 to 60000, and the pitch negated."""
        thrust = int(10001 + 0.01 * thrust_pct * (60000 - 10001))
        self._send(GENERIC, SETPOINT, struct.pack("<BfffHB", MANUAL, roll, -pitch, yawrate_deg, thrust, rate))

    # ---------------------------------------------------------------- the legacy commander (port 3)
    def setpoint(self, roll: float, pitch: float, yawrate_deg: float, thrust: int) -> None:
        """cflib's `send_setpoint`: roll and pitch in degrees (the pitch negated), the yaw rate, thrust 0 to 0xFFFF."""
        self._send(COMMANDER, 0, struct.pack("<fffH", roll, -pitch, yawrate_deg, thrust))

    # ---------------------------------------------------------------- the supervisor (port 9)
    def arm(self, do_arm: bool) -> None:
        self._send(SUPERVISOR, SUPERVISOR_COMMAND, bytes([ARM, bool(do_arm)]))

    def recover(self) -> None:
        self._send(SUPERVISOR, SUPERVISOR_COMMAND, bytes([RECOVER]))

    def emergency_stop(self) -> None:
        self._send(SUPERVISOR, SUPERVISOR_COMMAND, bytes([EMERGENCY_STOP]))

    # ---------------------------------------------------------------- what comes back
    def receive(self, raw: bytes) -> None:
        """One packet from the drone: the firmware's, or the nRF51's (its null ACKs and replies, port 15's channel 3,
        are passed over, as cflib passes them)."""
        port, channel, data = split(raw)
        if port == CONSOLE:
            self.console += data.decode("ascii", errors="replace")
        elif port in (PARAM, LOG) and channel == 0 and data[:1] == bytes([TOC_INFO]):
            count, crc = struct.unpack_from("<HI", data, 1)
            self.toc_info[port] = (count, crc)
        elif port == PARAM and channel == PARAM_READ:
            ident, status = struct.unpack_from("<HB", data)
            name = self.by_param_id[ident]
            if status:
                self.errors[name] = status
                self._answer(channel, name, {"error": status})
            else:
                self.values[name] = struct.unpack(param_format(self.params[name][1]), data[3:])[0]
                self._answer(channel, name, {"value": self.values[name]})
        elif port == PARAM and channel == PARAM_WRITE:  # the write echoed: the parameter has the value
            ident = struct.unpack_from("<H", data)[0]
            name = self.by_param_id[ident]
            value = struct.unpack(param_format(self.params[name][1]), data[2:])[0]
            self._answer(channel, name, {"value": value})
        elif port == LOG and channel == LOG_CONTROL:
            self.control.append((data[0], data[1], data[2]))
        elif port == LOG and channel == LOG_DATA:
            self._log_row(data)

    def _log_row(self, data: bytes) -> None:
        block = data[0]
        variables = self.blocks.get(block)
        if variables is None:
            return  # a block this client did not make (a previous boot's): ignored, as cflib does
        ms = int.from_bytes(data[1:4], "little")
        values = struct.unpack_from("<" + "".join(LOG_FORMAT[k] for _, k in variables), data, 4)
        row = dict(zip((n for n, _ in variables), values))
        if self.rows is not None:
            self.rows[block].append((ms, row))
        self.latest.update(row)
