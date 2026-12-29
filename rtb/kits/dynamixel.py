"""DYNAMIXEL protocol 2.0: its codec, a servo as a register file (`Device`) and a bus of them (`DynamixelBus`).

A packet (the protocol 2.0 page; Dynamixel2Arduino 0.6.2's `dxl_c/protocol.c`) is `FF FF FD 00 ID LEN INST BODY CRC`,
little-endian. A status's BODY starts with its error. `FF FF FD` in INST and BODY gains an `FD`. LEN counts INST, the
stuffed BODY and the CRC. The CRC (polynomial 0x8005, unreflected, from 0) covers all before it as sent. What the host
does wrong, and what no source settles, is refused loudly, never guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..hosts.links import Failure, Refusal, Refused, Taken, taken, wire_ns
from .servobus import Faults, Registers, no_log

HEADER = b"\xff\xff\xfd\x00"
BROADCAST = 0xFE
PING, READ, WRITE, REBOOT, STATUS = 0x01, 0x02, 0x03, 0x08, 0x55
SYNC_READ, SYNC_WRITE, FAST_SYNC_READ = 0x82, 0x83, 0x8A
NAMES = {PING: "PING", READ: "READ", WRITE: "WRITE", REBOOT: "REBOOT", SYNC_READ: "SYNC READ",
         SYNC_WRITE: "SYNC WRITE", FAST_SYNC_READ: "FAST SYNC READ"}
NOT_EMULATED = {0x04: "REG WRITE", 0x05: "ACTION", 0x06: "FACTORY RESET", 0x10: "CLEAR", 0x20: "CONTROL TABLE BACKUP",
                0x92: "BULK READ", 0x93: "BULK WRITE", 0x9A: "FAST BULK READ"}
DATA_RANGE, DATA_LENGTH, DATA_LIMIT, ACCESS = 4, 5, 6, 7  # a status's errors
ALERT = 0x80  # with any error code, while Hardware Error Status is not 0
# the Baud Rate register's values (e-Manual)
BAUDS = {0: 9_600, 1: 57_600, 2: 115_200, 3: 1_000_000, 4: 2_000_000, 5: 3_000_000, 6: 4_000_000, 7: 4_500_000}
RETURN_DELAY_UNIT_NS = 2_000
# Assumed: a servo is deaf this long after a REBOOT's status. `robotd` waits as long (duck-control/src/bus.rs's
# REBOOT_SETTLE), pings once and gives up.
REBOOT_NS = 500_000_000
EEPROM_END = 64  # the X series: EEPROM below, RAM from here


def _crc_table() -> tuple[int, ...]:
    table = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            crc = (crc << 1) ^ 0x8005 if crc & 0x8000 else crc << 1
        table.append(crc & 0xFFFF)
    return tuple(table)


CRC_TABLE = _crc_table()


def crc16(data: bytes, crc: int = 0) -> int:
    for b in data:
        crc = ((crc << 8) ^ CRC_TABLE[(crc >> 8) ^ b]) & 0xFFFF
    return crc


def stuff(body: bytes) -> bytes:
    return body.replace(b"\xff\xff\xfd", b"\xff\xff\xfd\xfd")


def unstuff(body: bytes) -> bytes:
    return body.replace(b"\xff\xff\xfd\xfd", b"\xff\xff\xfd")


def packet(dev_id: int, inst: int, body: bytes = b"") -> bytes:
    stuffed = stuff(bytes([inst]) + body)
    head = HEADER + bytes([dev_id]) + (len(stuffed) + 2).to_bytes(2, "little")
    sent = head + stuffed
    return sent + crc16(sent).to_bytes(2, "little")


def status(dev_id: int, error: int = 0, params: bytes = b"") -> bytes:
    return packet(dev_id, STATUS, bytes([error]) + params)


def fast_sync_status(blocks: list[tuple[int, int, bytes]], listed: int, sent) -> bytes:
    """FAST SYNC READ's one status (the protocol page; rustypot 1.8.0's `v2.rs`): never stuffed, each block's CRC the
    running one, LEN for all `listed` IDs. `sent(id, block)` gives the block as it goes out, None where a fault cuts."""
    if not blocks:
        return b""
    n = len(blocks[0][2])
    out = bytearray(HEADER + bytes([BROADCAST]) + (1 + listed * (n + 4)).to_bytes(2, "little") + bytes([STATUS]))
    head = len(out)
    crc = crc16(out)  # the running CRC over the packet as sent so far
    for error, dev_id, data in blocks:
        block = bytes([error, dev_id]) + data
        block = sent(dev_id, block + crc16(block, crc).to_bytes(2, "little"))
        if block is None:
            break
        out += block
        crc = crc16(block, crc)
    return bytes(out) if len(out) > head else b""


def decode(raw: bytes) -> tuple[int, int, bytes]:
    """(id, instruction, body unstuffed) of one whole packet."""
    if raw[:4] != HEADER or len(raw) < 10 or int.from_bytes(raw[5:7], "little") != len(raw) - 7:
        raise Refused(f"not one whole protocol 2.0 packet: {raw.hex()}")
    if crc16(raw[:-2]) != int.from_bytes(raw[-2:], "little"):
        raise Refused(f"a packet with a bad CRC: {raw.hex()}")
    return raw[4], raw[7], unstuff(raw[8:-2])


R, RW = "R", "RW"


@dataclass(frozen=True)
class Item:
    """One control-table item, by Dynamixel2Arduino's `ControlTableItem` name."""
    name: str
    addr: int
    size: int
    access: str
    initial: int = 0
    signed: bool = False

    @property
    def eeprom(self) -> bool:
        return self.addr < EEPROM_END


class Device(Registers):
    """`TABLE` lays it out: the EEPROM, set by item name (`Device(1, OPERATING_MODE=1)`), and from 64 the RAM."""

    TABLE: tuple[Item, ...]
    NOT_MODELLED: tuple[tuple[int, int, str], ...] = ()  # (first, end, what): the model has them, RTB refuses them
    SIZE: int  # the modelled table's end: the last item's
    # RAM items the physics writes, from its own side of the shared register file: a power-up leaves them alone
    PHYSICS: frozenset[str] = frozenset()
    HIDDEN: tuple[Item, ...] = ()  # past the table's end, between the model's two sides: reserved to the bus
    COUNTS_PACKETS = False  # whether `heard` is called
    ITEMS: dict[str, Item]
    _OWNER: tuple[Item | None, ...]  # by address, None where reserved
    back_ns = 0  # the bus's time from which it hears again after a REBOOT

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if "TABLE" in cls.__dict__:
            cls.ITEMS = {item.name: item for item in (*cls.TABLE, *cls.HIDDEN)}
            cls.SIZE = max(item.addr + item.size for item in cls.ITEMS.values())
            owner: list[Item | None] = [None] * cls.SIZE
            for item in cls.TABLE:
                if any(owner[a] for a in range(item.addr, item.addr + item.size)):
                    raise ValueError(f"{cls.__name__}: {item.name} overlaps another item")
                owner[item.addr:item.addr + item.size] = [item] * item.size
            cls._OWNER = tuple(owner)

    def __init__(self, dev_id: int, mem=None, **eeprom: int):
        if not 0 <= dev_id <= 252:
            raise ValueError(f"a device's ID is 0-252, not {dev_id}")
        if mem is not None and len(mem) != self.SIZE:
            raise ValueError(f"{type(self).__name__}: a register file of {len(mem)} bytes for a table of {self.SIZE}")
        self.mem = bytearray(self.SIZE) if mem is None else mem
        for item in self.TABLE:
            if item.eeprom:
                self.put(item.addr, item.size, item.initial, item.signed)
        self.set("ID", dev_id)
        for name, value in eeprom.items():
            item = self.ITEMS.get(name)
            if item is None or not item.eeprom or item.access != RW:
                raise ValueError(f"{type(self).__name__}: {name} is not a writable EEPROM item")
            self.set(name, value)
        self.power_up()

    @classmethod
    def over(cls, mem):
        """Over a register file that is already set up."""
        if len(mem) != cls.SIZE:
            raise ValueError(f"{cls.__name__}: a register file of {len(mem)} bytes for a table of {cls.SIZE}")
        device = object.__new__(cls)
        device.mem = mem
        return device

    @property
    def id(self) -> int:
        return self.mem[self.ITEMS["ID"].addr]

    def value(self, name: str) -> int:
        item = self.ITEMS[name]
        return self.get(item.addr, item.size, item.signed)

    def set(self, name: str, value: int) -> None:
        """As the physics or RTB's configuration does. The host's writes go through `write`."""
        item = self.ITEMS[name]
        self.put(item.addr, item.size, value, item.signed)

    @property
    def torque(self) -> bool:
        return self.value("TORQUE_ENABLE") == 1

    @property
    def return_delay_ns(self) -> int:
        return self.value("RETURN_DELAY_TIME") * RETURN_DELAY_UNIT_NS

    @property
    def baud(self) -> int:
        return BAUDS[self.value("BAUD_RATE")]

    def power_up(self) -> None:
        """The RAM to its initial values. It hears at once (assumed: no source gives a boot time)."""
        for item in self.TABLE:
            if not item.eeprom and item.name not in self.PHYSICS:
                self.put(item.addr, item.size, item.initial, item.signed)
        self.back_ns = 0

    def reboot(self, back_ns: int) -> None:
        self.power_up()
        self.back_ns = back_ns

    def follows(self, dev_id: int) -> bool:
        """Whether `dev_id` is its Secondary ID: it writes what is written there, with no status."""
        return False

    def follow(self, addr: int, data: bytes) -> None:
        """A write by the Secondary ID, which reaches the RAM only (e-Manual)."""
        if addr >= EEPROM_END:
            self.write(addr, data)

    def heard(self) -> None:
        """A packet has reached the device, whoever it is for."""

    def error(self, code: int = 0) -> int:
        return code | (ALERT if self.value("HARDWARE_ERROR_STATUS") else 0)

    def ping(self) -> bytes:
        """The model number, then the firmware version."""
        model, firmware = self.ITEMS["MODEL_NUMBER"], self.ITEMS["FIRMWARE_VERSION"]
        return bytes(self.mem[model.addr:model.addr + model.size]
                     + self.mem[firmware.addr:firmware.addr + firmware.size])

    def read(self, addr: int, n: int) -> tuple[int, bytes]:
        """(error, data). A reserved address in the span is Access error 7 with no data (the protocol page)."""
        if self._reserved(addr, n):
            return ACCESS, b""
        return 0, bytes(self.mem[addr:addr + n])

    def write(self, addr: int, data: bytes) -> int:
        """Whole items, or nothing. Returns 0 or the error: 7 for a reserved address (the protocol page), a read-only
        item or the EEPROM under torque, 5 for part of an item (by the errors' definitions: assumed)."""
        n = len(data)
        if n == 0:
            return DATA_LENGTH
        if self._reserved(addr, n):
            return ACCESS
        first, last = self._OWNER[addr], self._OWNER[addr + n - 1]
        if first.addr != addr or last.addr + last.size != addr + n:
            return DATA_LENGTH
        items = list(dict.fromkeys(self._OWNER[addr:addr + n]))
        if any(i.access != RW for i in items) or (self.torque and any(i.eeprom for i in items)):
            return ACCESS
        old = self.mem[addr:addr + n]
        with self.group():  # the other side of the tables never sees a value the model refuses
            self.mem[addr:addr + n] = data
            code = self.refuse(items)
            if code:
                self.mem[addr:addr + n] = old
        return code

    def refuse(self, items: list[Item]) -> int:
        """The model's own rules on the values just written: 0, or the error that undoes them."""
        return 0

    def _reserved(self, addr: int, n: int) -> bool:
        end = addr + n
        for first, stop, what in self.NOT_MODELLED:
            if addr < stop and first < end:
                raise Refused(f"{type(self).__name__}: addresses {addr}-{end - 1} touch {what} "
                              f"({first}-{stop - 1}), which is not modelled")
        return end > self.SIZE or None in self._OWNER[addr:end]


class DynamixelBus(Faults):
    """`take(t_ns, data)` takes the bytes the host began sending at `t_ns` and returns the statuses, each stamped at its
    last byte's arrival, and one result a packet. `feed` returns the statuses alone, and raises the first fault. The bus
    starts unpowered, and then answers nothing."""

    def __init__(self, devices: list[Device], baud: int, log=None, on: bool = False):
        super().__init__()
        ids = [d.id for d in devices]
        if len(set(ids)) != len(ids):
            raise ValueError(f"two devices share an ID: {ids}")
        self.devices = devices
        self._counting = [d for d in devices if d.COUNTS_PACKETS]
        self.baud = baud
        self.log = log or no_log
        self.buf = bytearray()
        self._powered = on

    @property
    def powered(self) -> bool:
        return self._powered

    @powered.setter
    def powered(self, on: bool) -> None:
        if on and not self._powered:
            for d in self.devices:
                d.power_up()
        self._powered = bool(on)

    def feed(self, t_ns: int, data: bytes) -> list[tuple[int, bytes]]:
        out, results = self.take(t_ns, data)
        for r in results:
            if isinstance(r, Refusal):
                raise Refused(r.why)
            if isinstance(r, Failure):
                raise r.error
        return out

    def take(self, t_ns: int, data: bytes) -> tuple[list[tuple[int, bytes]], list[Taken]]:
        buf = self.buf
        held = len(buf)  # bytes of a packet begun in an earlier write
        buf += data
        out: list[tuple[int, bytes]] = []
        results: list[Taken] = []
        while buf:
            if n := _protocol1(buf):  # the ALOHA's driver pings so first: time on the wire, and no answer
                raw = bytes(buf[:n])
                del buf[:n]
                results.append(taken(self.log, "h2s", raw))
                held -= n
                continue
            if skip := _begins(buf):
                results.append(Refusal(f"the host sent bytes that are not a packet: {bytes(buf[:skip]).hex()}"))
                del buf[:skip]
                held -= skip
                continue
            if len(buf) < 7:
                break
            end = 7 + int.from_bytes(buf[5:7], "little")
            if len(buf) < end:
                break
            raw = bytes(buf[:end])
            del buf[:end]
            results.append(taken(self._packet, raw, t_ns + wire_ns(end - held, self.baud), out))
            held -= end
        return out, results

    def _packet(self, raw: bytes, sent_ns: int, out: list) -> None:
        dev_id, inst, params = decode(raw)
        self.log("h2s", raw)
        if self._powered:
            for d in self._counting:
                if self._hears(d, sent_ns):
                    d.heard()
            self._answer(dev_id, inst, params, sent_ns, out)

    def _hears(self, d: Device, t_ns: int) -> bool:
        """Whether it hears an instruction that ends at `t_ns`: on the bus's baud, and not rebooting."""
        return d.baud == self.baud and t_ns >= d.back_ns

    def _hearing(self, dev_id: int, t_ns: int) -> Device | None:
        for d in self.devices:
            if d.id == dev_id and self._hears(d, t_ns):
                return d
        return None

    def _answer(self, dev_id: int, inst: int, params: bytes, sent_ns: int, out: list) -> None:
        if inst == SYNC_READ:
            self._reads(*_span(params), _listed(params), sent_ns, out)
        elif inst == FAST_SYNC_READ:
            if dev_id != BROADCAST:
                raise Refused(f"a FAST SYNC READ to ID {dev_id}, not the broadcast ID")
            self._fast_read(*_span(params), _listed(params), sent_ns, out)
        elif inst == SYNC_WRITE:
            addr, n = _span(params)
            if n == 0 or len(params[4:]) % (n + 1):
                raise Refused(f"a SYNC WRITE whose data does not split into {n}-byte slices: {params.hex()}")
            for i in range(4, len(params), n + 1):
                d = self._hearing(params[i], sent_ns)
                if d is not None:
                    d.write(addr, params[i + 1:i + 1 + n])
                self._follow(params[i], addr, params[i + 1:i + 1 + n], sent_ns)
        elif inst not in (PING, READ, WRITE, REBOOT):
            raise Refused(f"instruction {NOT_EMULATED.get(inst, hex(inst))} is not emulated")
        elif dev_id != BROADCAST:
            self._answer_one(dev_id, inst, params, sent_ns, out)
        elif inst != WRITE:
            raise Refused(f"a broadcast {NAMES[inst]} is not emulated")
        else:
            addr, data = _addressed(params)
            for d in self.devices:
                if self._hears(d, sent_ns):
                    d.write(addr, data)

    def _answer_one(self, dev_id: int, inst: int, params: bytes, sent_ns: int, out: list) -> None:
        if inst == WRITE and len(params) >= 2:
            self._follow(dev_id, *_addressed(params), sent_ns)
        d = self._hearing(dev_id, sent_ns)
        if d is None:
            return
        level, least = d.value("STATUS_RETURN_LEVEL"), 2  # the level from which it answers
        code, data = 0, b""
        if inst == PING:
            data, least = d.ping(), 0
        elif inst == READ:
            if len(params) != 4:
                raise Refused(f"a READ whose parameters are not an address and a length: {params.hex()}")
            code, data = d.read(*_span(params))
            least = 1
        elif inst == WRITE:
            code = d.write(*_addressed(params))
        elif params:
            raise Refused(f"a REBOOT with parameters: {params.hex()}")
        stamp = None
        if level >= least:
            stamp = self._send(d, inst, status(dev_id, d.error(code), data), sent_ns, None, out)
        if inst == REBOOT:
            d.reboot((stamp if stamp is not None else sent_ns) + REBOOT_NS)

    def _follow(self, dev_id: int, addr: int, data: bytes, t_ns: int) -> None:
        for d in self.devices:
            if d.follows(dev_id) and self._hears(d, t_ns):
                d.follow(addr, data)

    def _reads(self, addr: int, n: int, ids: bytes, sent_ns: int, out: list) -> None:
        """The statuses in the order listed, back to back (assumed: the page says only "in order")."""
        last = None
        for sid in ids:
            d = self._hearing(sid, sent_ns)
            if d is not None and d.value("STATUS_RETURN_LEVEL") >= 1:
                code, data = d.read(addr, n)
                last = self._send(d, SYNC_READ, status(sid, d.error(code), data), sent_ns, last, out)

    def _fast_read(self, addr: int, n: int, ids: bytes, sent_ns: int, out: list) -> None:
        """One status, cut at the first silent device (inferred: the page doesn't say)."""
        blocks, first = [], None
        for sid in ids:
            d = self._hearing(sid, sent_ns)
            if d is None or d.value("STATUS_RETURN_LEVEL") < 1:
                break
            code, data = d.read(addr, n)
            if code:
                raise Refused(f"a FAST SYNC READ that ID {sid} refuses with error {code} is not emulated")
            blocks.append((d.error(), sid, data))
            if first is None:
                first = d
        reply = fast_sync_status(blocks, len(ids), lambda sid, block: self.faulted(FAST_SYNC_READ, sid, block))
        if reply:
            stamp = sent_ns + first.return_delay_ns + wire_ns(len(reply), self.baud)
            self.log("s2h", reply)
            out.append((stamp, reply))

    def _send(self, d: Device, inst: int, reply: bytes, sent_ns: int, last: int | None, out: list) -> int | None:
        """Send a status after the servo's Return Delay, or right after `last`, the end of the status before. Returns
        its own end. One a fault withholds takes no time on the wire (assumed)."""
        reply = self.faulted(inst, d.id, reply)
        if reply is None:
            return last
        begin = last if last is not None else sent_ns + d.return_delay_ns
        stamp = begin + wire_ns(len(reply), self.baud)
        self.log("s2h", reply)
        out.append((stamp, reply))
        return stamp


def _protocol1(buf: bytearray) -> int:
    """The length of the whole protocol 1.0 packet `buf` starts with, or 0: `FF FF ID LEN`, then LEN bytes."""
    if len(buf) < 6 or buf[:2] != b"\xff\xff" or buf[2] in (0xFD, 0xFF):
        return 0
    end = 4 + buf[3]
    return end if 6 <= end <= len(buf) and ~sum(buf[2:end - 1]) & 0xFF == buf[end - 1] else 0


def _begins(buf: bytearray) -> int:
    """Where in `buf` a packet may begin, or its end."""
    at = buf.find(HEADER)
    if at >= 0:
        return at
    tails = range(max(0, len(buf) - len(HEADER) + 1), len(buf))
    return next((i for i in tails if HEADER.startswith(bytes(buf[i:]))), len(buf))


def _addressed(params: bytes) -> tuple[int, bytes]:
    if len(params) < 2:
        raise Refused(f"a WRITE with no address: {params.hex()}")
    return int.from_bytes(params[:2], "little"), params[2:]


def _span(params: bytes) -> tuple[int, int]:
    if len(params) < 4:
        raise Refused(f"no address and length: {params.hex()}")
    return int.from_bytes(params[0:2], "little"), int.from_bytes(params[2:4], "little")


def _listed(params: bytes) -> bytes:
    """The IDs a SYNC READ lists."""
    if not params[4:]:
        raise Refused("a SYNC READ that lists no ID")
    return params[4:]
