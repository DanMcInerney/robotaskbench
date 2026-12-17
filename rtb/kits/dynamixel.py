"""DYNAMIXEL protocol 2.0: one codec, a servo as a register file (`Device`) and a bus of them (`DynamixelBus`). The
servos RTB's robots carry, the X series' two models, are rtb/kits/xseries.py's. The TurtleBot3's OpenCR firmware (Dynamixel2Arduino 0.6.2, unmodified) talks to its
two wheels through `DynamixelBus`; the Microduck's bus adds devices and dispatch entries, not a second codec. The faults, the log's hook and the register words are
rtb/kits/servobus.py's, shared with LeKiwi's Feetech bus; the wire's time is rtb/hosts/links.py's. This text is the one
place for what the instructions do as built; the design's documents point here.

**Packets** (read: the protocol 2.0 page; Dynamixel2Arduino 0.6.2's `dxl_c/protocol.c`): `FF FF FD 00 ID LEN_L LEN_H
INST BODY CRC_L CRC_H`. BODY is an instruction's parameters, or a status's error byte and parameters (INST 0x55).
`FF FF FD` inside INST and BODY gains a `FD` (stuffing), both ways; LEN counts INST, the stuffed BODY and the CRC. The
CRC is CRC-16, polynomial 0x8005, unreflected, initial value 0, over everything before it as sent. Words are
little-endian, signed items two's complement. Error codes: 1 result fail, 2 instruction, 3 CRC, 4 data range, 5 data
length, 6 data limit, 7 access; bit 7 is the alert (Hardware Error Status not 0).

**Instructions:** PING, READ, WRITE, SYNC READ and SYNC WRITE; FAST SYNC READ and REBOOT. Every other one raises
`NotImplementedError` by name (`NOT_EMULATED`), and so do a broadcast PING, READ or REBOOT (no caller sends one, and
what they do is not settled here). A broadcast WRITE or SYNC WRITE writes and gets no status. A packet to an ID that is
not on the bus gets none. A packet with a bad CRC, a packet that does not start at its header, or an instruction whose
parameters do not parse is the host's fault, never the servo's: it raises, loudly.
- **FAST SYNC READ (0x8A)**, a SYNC READ's parameters to the broadcast ID, answered with one status that is never
  stuffed: `FF FF FD 00 FE LEN 55`, then a block a
  device, `ERR ID DATA CRC`, each CRC the running CRC-16 over the packet up to it, so the last is the packet's own
  (read: rustypot 1.8.0's parser, `v2.rs`, and the page's example). The first listed device sends the header with its
  block, and LEN counts a block for every ID listed. A silent device (missing, deaf, Status Return Level 0, rebooting
  or its status a fault withholds) cuts the packet after the block before it, and a silent first device means nothing
  is sent. A device whose read is refused (an error
  status carries no data, which would break the blocks' fixed stride) raises `NotImplementedError`.
- **REBOOT (0x08)**, no parameters: the device sends its status, as a WRITE's (Status Return Level 2; the page's
  example), then powers up (`Device.reboot`: its RAM to initial values) and hears nothing until its status's last byte
  plus `REBOOT_NS`, or the instruction's end plus it when no status goes. That the status always goes is assumed:
  `robotd` calls it "a courtesy the servo may not manage before it resets" and takes only a failure to send as an error
  (`duck-control/src/bus.rs:586-587`). The 500 ms is assumed, at `REBOOT_NS`.

**A device** (`Device`) is a register file with its model's control table (`Item`s: name, address, size, access,
initial value, sign), its EEPROM below address 64 and its RAM above. An address no item holds is reserved: the gaps
between items, and everything past the table.
- It answers PING with its model number and firmware version, whatever its Status Return Level (68), which decides
  what else gets a status: 0 PING only, 1 PING and reads, 2 everything (broadcasts never).
- **A READ** returns its span's bytes. One that touches a reserved address gets Access error 7 and no data (stated:
  the protocol page's error 7, "read from ... undefined address", and its read outside the control table, answered
  with Access error and no parameters; an error status carries none).
- **A WRITE** covers whole items, one or several in a row. One that touches a reserved address is Access error 7
  (stated: error 7 covers a write to an undefined address), and so is one with a read-only item; one that starts or
  ends inside an item is Data Length error 5. The EEPROM refuses writes with Access error 7 while torque is on (the X
  series' rule). A write with an error writes nothing. The model's own rules on a write's values are its `refuse`.
- A READ or WRITE that touches an area the model has and RTB does not model (`NOT_MODELLED`: the indirect addresses and
  data) raises `NotImplementedError`.
- **Power** (`DynamixelBus.powered`, the board's DXL power pin): an unpowered bus answers nothing and writes nothing,
  and power-up sets every RAM item to its initial value. The EEPROM is RTB's configuration of the servo, given when
  it is made, and keeps across power. A device hears at once after power-up but not for 500 ms after a REBOOT
  (assumed: no source gives a servo's boot time for either; the REBOOT's is `robotd`'s own wait, `REBOOT_NS`, and none
  is modelled at power-up, T2's choice, so the two differ by RTB's choice alone).
- A device on a baud other than the bus's hears nothing (Baud Rate, 8: 0 9,600, 1 57,600, 2 115,200, 3 1 M, 4 2 M,
  5 3 M, 6 4 M, 7 4.5 M bit/s; the e-Manual's mapping).

**The bus's time** (`DynamixelBus.feed(t_ns, data)`): `t_ns` is when the host began sending `data`, whose bytes go back
to back at the bus's baud (`links.wire_ns`, 10 bits a byte). Each status is returned stamped at its last byte's arrival
(the design's decision 12: Dynamixel2Arduino acts on whole packets, with millisecond timeouts).
- A status's first byte leaves at the instruction's end plus the servo's Return Delay Time (9, 2 µs units: the
  factory 250 is 500 µs).
- **A SYNC READ's later statuses follow the previous one back to back**, in the instruction's order,
  with no Return Delay of their own. A FAST SYNC READ's blocks are one packet,
  its first byte after the first device's Return Delay.
- A status a fault withholds, or that a missing servo never sends, takes no time on the wire: the next one follows the
  last one sent, or its own Return Delay after the instruction if none was (assumed; no caller depends on it: the
  firmware's sync reads list ID 1 then ID 2, and a missing status ends Dynamixel2Arduino's read).

**What the host sends is one result a packet** (`DynamixelBus.take`, links.py's `Taken`): a packet the bus refuses
(malformed, or not modelled) is a `Refusal`, with the statuses made before it kept and every packet behind it served;
bytes that begin no packet are one `Refusal`, skipped to the next that may. `feed`, for a host that is RTB's own (the
OpenCR's firmware, a bench, a test), raises the first that wasn't accepted, once every packet is served.

Not modelled here (each a gap, not a claim): the instructions in `NOT_EMULATED` and a servo's boot time after power-up;
what the registers do beyond their bytes is the models' (rtb/kits/xseries.py).

**Bus behavior**
1. What the host does wrong is refused (a bad CRC, bytes before a header, parameters that do not parse), as LeKiwi's
   bus does: the firmware is ROBOTIS's and sends none of them, so one means RTB's port is at fault, which must not pass
   quietly as a servo's answer.
2. What no source settles and no caller exercises is refused instead of guessed: the instructions not listed, a broadcast
   PING or READ, the indirect area. A real servo answers them; RTB's answer would be invented.
3. Reserved addresses answer Access error 7 with no data, read or written (the protocol page's error 7; repaired after
   T2's review, which found the build's "reserved bytes read 0 and writes skip them" contrary to it). Where the page
   is silent, the protocol's error definitions apply literally (assumed): all or nothing, whole items, a write's
   reserved bytes checked before its item boundaries.
4. A withheld status takes no time on the wire (**The bus's time**, above).
5. The bus starts unpowered: the board's pin 32 powers it, as on the robot, so a board that never does fails visibly.
Decisions 6-8 are the models' (rtb/kits/xseries.py).

**Additional instructions**
11. The new instructions' unsettled corners are refused, as decision 2 has it: **Instructions**, above (a broadcast REBOOT,
    a refused read in a FAST SYNC READ).
12. FAST SYNC READ's one status and its LEN: **FAST SYNC READ**, above.
13. REBOOT's status first, then 500 ms deaf: **REBOOT**, above, and `REBOOT_NS`.
Decisions 10 and 14 are the X series' (rtb/kits/xseries.py).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..hosts.links import Arrivals, Failure, Refusal, Refused, Taken, taken, wire_ns
from .servobus import Faults, Registers, no_log

HEADER = b"\xff\xff\xfd\x00"
BROADCAST = 0xFE
PING, READ, WRITE, REBOOT, STATUS = 0x01, 0x02, 0x03, 0x08, 0x55
SYNC_READ, SYNC_WRITE, FAST_SYNC_READ = 0x82, 0x83, 0x8A
NAMES = {PING: "PING", READ: "READ", WRITE: "WRITE", REBOOT: "REBOOT", SYNC_READ: "SYNC READ",
         SYNC_WRITE: "SYNC WRITE", FAST_SYNC_READ: "FAST SYNC READ"}
# each joins the dispatch when a design finds a caller
NOT_EMULATED = {0x04: "REG WRITE", 0x05: "ACTION", 0x06: "FACTORY RESET", 0x10: "CLEAR", 0x20: "CONTROL TABLE BACKUP",
                0x92: "BULK READ", 0x93: "BULK WRITE", 0x9A: "FAST BULK READ"}
RESULT_FAIL, INSTRUCTION_ERROR, CRC_ERROR, DATA_RANGE, DATA_LENGTH, DATA_LIMIT, ACCESS = 1, 2, 3, 4, 5, 6, 7
ALERT = 0x80
BAUDS = {0: 9_600, 1: 57_600, 2: 115_200, 3: 1_000_000, 4: 2_000_000, 5: 3_000_000, 6: 4_000_000, 7: 4_500_000}
RETURN_DELAY_UNIT_NS = 2_000
# Off the bus after a REBOOT's status (assumed: no source times a servo's reboot). It is `robotd`'s REBOOT_SETTLE, the
# 500 ms it sleeps after a REBOOT before it pings the servo once and fails the swap if that goes unanswered ("did not
# come back from its reboot", duck-control/src/bus.rs:70, 337-347): raising it would break robotd's adoption.
REBOOT_NS = 500_000_000
EEPROM_END = 64  # the X series: EEPROM below, RAM from here


# ---------------------------------------------------------------------------------------------------------- codec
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
    """One packet: an instruction's parameters, or (inst STATUS) a status's error byte and parameters."""
    stuffed = stuff(bytes([inst]) + body)
    head = HEADER + bytes([dev_id]) + (len(stuffed) + 2).to_bytes(2, "little")
    sent = head + stuffed
    return sent + crc16(sent).to_bytes(2, "little")


def status(dev_id: int, error: int = 0, params: bytes = b"") -> bytes:
    return packet(dev_id, STATUS, bytes([error]) + params)


def fast_sync_status(blocks: list[tuple[int, int, bytes]], listed: int, sent) -> bytes:
    """FAST SYNC READ's one status, never stuffed: `FF FF FD 00 FE LEN 55`, then each (error, id, data) block as `ERR
    ID DATA CRC`, its CRC the running CRC-16 over the packet up to it. LEN counts `listed` blocks (every ID the
    instruction lists) of the data's length. `sent(id, block)` takes each block with its CRC as it goes out and returns
    it as sent, or None where the packet stops (a withheld status); the next block's CRC runs over what was sent. With
    no block sent, nothing is: the header rides with the first device's block."""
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
    """(id, instruction, body unstuffed) of one whole packet; refuses a bad header, length or CRC."""
    if raw[:4] != HEADER or len(raw) < 10 or int.from_bytes(raw[5:7], "little") != len(raw) - 7:
        raise Refused(f"not one whole protocol 2.0 packet: {raw.hex()}")
    if crc16(raw[:-2]) != int.from_bytes(raw[-2:], "little"):
        raise Refused(f"a packet with a bad CRC: {raw.hex()}")
    return raw[4], raw[7], unstuff(raw[8:-2])


# -------------------------------------------------------------------------------------------------------- devices
R, RW = "R", "RW"


@dataclass(frozen=True)
class Item:
    """One control-table item: its name (Dynamixel2Arduino's `ControlTableItem` name), address, size in bytes, access
    ("R" or "RW"), initial value, and whether it is two's complement."""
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
    """A servo at one ID: a register file laid out by its model's `TABLE`, made with its EEPROM configuration
    (`Device(1, OPERATING_MODE=1, BAUD_RATE=3)`, by item name), its RAM at the initial values."""

    TABLE: tuple[Item, ...]
    NOT_MODELLED: tuple[tuple[int, int, str], ...] = ()  # (first, end, what): areas the model has and RTB does not
    SIZE: int  # the modelled table's end: the last item's
    # Items the physics writes from its own side of the tables' shared register file (rtb/hosts/realtime/tables.py), which a
    # power-up on the other side leaves alone: the physics isn't the servo's to reset, and its writes aren't the devices'.
    PHYSICS: frozenset[str] = frozenset()
    ITEMS: dict[str, Item]
    _OWNER: tuple[Item | None, ...]  # the item each address belongs to, None where reserved
    back_ns = 0  # the bus's time from which it hears again after a REBOOT

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if "TABLE" in cls.__dict__:
            cls.ITEMS = {item.name: item for item in cls.TABLE}
            cls.SIZE = max(item.addr + item.size for item in cls.TABLE)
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
        self.mem = bytearray(self.SIZE) if mem is None else mem  # or the tables' (rtb/hosts/realtime/tables.py): set up here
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
        """A device over a register file that has been set up already, with nothing written: the devices process's, over the
        tables' file the plant made it in (as sts3215's `Servo.over`)."""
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
        """Store an item's value directly, as the physics or RTB's configuration does (never the host: its writes go
        through `write` and the model's rules)."""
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
        """Every RAM item to its initial value, as at power-on, but the items the physics keeps (`PHYSICS`); hearing at
        once, whatever a REBOOT before it left."""
        for item in self.TABLE:
            if not item.eeprom and item.name not in self.PHYSICS:
                self.put(item.addr, item.size, item.initial, item.signed)
        self.back_ns = 0

    def reboot(self, back_ns: int) -> None:
        """REBOOT, after its status: powered up again, and deaf until `back_ns` on the bus's time."""
        self.power_up()
        self.back_ns = back_ns

    def error(self, code: int = 0) -> int:
        return code | (ALERT if self.value("HARDWARE_ERROR_STATUS") else 0)

    # ------------------------------------------------------------------------------------- the instructions
    def ping(self) -> bytes:
        """PING's parameters: the model number, then the firmware version."""
        model, firmware = self.ITEMS["MODEL_NUMBER"], self.ITEMS["FIRMWARE_VERSION"]
        return bytes(self.mem[model.addr:model.addr + model.size]
                     + self.mem[firmware.addr:firmware.addr + firmware.size])

    def read(self, addr: int, n: int) -> tuple[int, bytes]:
        """READ as the servo answers it: (0, the span's bytes), or (Access error 7, no data) when the span touches a
        reserved address."""
        if self._reserved(addr, n):
            return ACCESS, b""
        return 0, bytes(self.mem[addr:addr + n])

    def write(self, addr: int, data: bytes) -> int:
        """Write `data` at `addr` as the servo would: 0, or the error code it refused the whole write with."""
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
        with self.group():  # a value the model refuses is never seen by the other side of the tables
            self.mem[addr:addr + n] = data
            code = self.refuse(items)
            if code:
                self.mem[addr:addr + n] = old
        return code

    def refuse(self, items: list[Item]) -> int:
        """The model's own rules on a write's values, read from the register file with the write in it: 0, or the
        error that undoes it."""
        return 0

    def _reserved(self, addr: int, n: int) -> bool:
        """Whether a span touches an address no item holds (a gap, or past the table). One that touches an area the
        model has and RTB does not model is refused."""
        end = addr + n
        for first, stop, what in self.NOT_MODELLED:
            if addr < stop and first < end:
                raise Refused(f"{type(self).__name__}: addresses {addr}-{end - 1} touch {what} "
                              f"({first}-{stop - 1}), which is not modelled")
        return end > self.SIZE or None in self._OWNER[addr:end]


# ------------------------------------------------------------------------------------------------------------ bus
class DynamixelBus(Faults):
    """Devices on one protocol 2.0 bus at one baud. `take(t_ns, data)` takes the bytes the host began sending at
    `t_ns` and returns the devices' statuses, each stamped at its last byte's arrival, in the order they arrive, and
    each packet's result (the module's text); `feed` returns the statuses alone, or raises. The bus knows no ticks: a host that hands a write over at its end, as the OpenCR's WAIT does, gives a `t_ns` that can
    be in the tick before. `powered` is the bus's supply (off when it is made). `log` gets every packet both ways, as
    ("h2s" | "s2h", packet)."""

    def __init__(self, devices: list[Device], baud: int, log=None):
        super().__init__()
        ids = [d.id for d in devices]
        if len(set(ids)) != len(ids):
            raise ValueError(f"two devices share an ID: {ids}")
        self.devices = devices
        self.baud = baud
        self.log = log or no_log
        self.buf = bytearray()
        self._powered = False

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
            results.append(taken(self._packet, raw, t_ns + wire_ns(end - held, self.baud), out))  # at its last byte
            held -= end
        return out, results

    def _packet(self, raw: bytes, sent_ns: int, out: list) -> None:
        dev_id, inst, params = decode(raw)
        self.log("h2s", raw)
        if self._powered:
            self._answer(dev_id, inst, params, sent_ns, out)

    def _hears(self, d: Device, t_ns: int) -> bool:
        """Whether a device hears an instruction that ends at `t_ns`: on the bus's baud, and not rebooting."""
        return d.baud == self.baud and t_ns >= d.back_ns

    def _hearing(self, dev_id: int, t_ns: int) -> Device | None:
        for d in self.devices:
            if d.id == dev_id and self._hears(d, t_ns):
                return d
        return None

    def _answer(self, dev_id: int, inst: int, params: bytes, sent_ns: int, out: list) -> None:
        if inst in (SYNC_READ, FAST_SYNC_READ):
            if inst != SYNC_READ and dev_id != BROADCAST:
                raise Refused(f"a {NAMES[inst]} to ID {dev_id}, not the broadcast ID")
            spans = _sync_spans(params)
            if inst == FAST_SYNC_READ:
                self._fast_read(spans, sent_ns, out)
            else:
                self._reads(inst, spans, sent_ns, out)
            return
        if inst == SYNC_WRITE:
            addr, n = _span(params[:4])
            body = params[4:]
            if n == 0 or len(body) % (n + 1):
                raise Refused(f"a SYNC WRITE whose data does not split into {n}-byte slices: {params.hex()}")
            for i in range(0, len(body), n + 1):
                d = self._hearing(body[i], sent_ns)
                if d is not None:
                    d.write(addr, body[i + 1:i + 1 + n])
            return
        if inst not in (PING, READ, WRITE, REBOOT):
            raise Refused(f"instruction {NOT_EMULATED.get(inst, hex(inst))} is not emulated")
        if dev_id == BROADCAST:
            if inst != WRITE:
                raise Refused(f"a broadcast {NAMES[inst]} is not emulated")
            if len(params) < 2:
                raise Refused(f"a WRITE with no address: {params.hex()}")
            addr = int.from_bytes(params[:2], "little")
            for d in self.devices:
                if self._hears(d, sent_ns):
                    d.write(addr, params[2:])
            return
        d = self._hearing(dev_id, sent_ns)
        if d is None:
            return
        level = d.value("STATUS_RETURN_LEVEL")
        if inst == PING:
            reply = status(dev_id, d.error(), d.ping())
        elif inst == READ:
            if len(params) != 4:
                raise Refused(f"a READ whose parameters are not an address and a length: {params.hex()}")
            code, data = d.read(*_span(params))
            reply = status(dev_id, d.error(code), data) if level >= 1 else None
        elif inst == WRITE:
            if len(params) < 2:
                raise Refused(f"a WRITE with no address: {params.hex()}")
            code = d.write(int.from_bytes(params[:2], "little"), params[2:])
            reply = status(dev_id, d.error(code)) if level >= 2 else None
        else:
            if params:
                raise Refused(f"a REBOOT with parameters: {params.hex()}")
            reply = status(dev_id, d.error()) if level >= 2 else None
        stamp = self._send(d, inst, reply, sent_ns, None, out) if reply is not None else None
        if inst == REBOOT:
            d.reboot((stamp if stamp is not None else sent_ns) + REBOOT_NS)

    def _reads(self, inst: int, spans: list[tuple[int, int, int]], sent_ns: int, out: list) -> None:
        """A SYNC READ's statuses, one a listed device that hears and answers reads, in order."""
        last = None
        for sid, addr, n in spans:
            d = self._hearing(sid, sent_ns)
            if d is not None and d.value("STATUS_RETURN_LEVEL") >= 1:
                code, data = d.read(addr, n)
                last = self._send(d, inst, status(sid, d.error(code), data), sent_ns, last, out)

    def _fast_read(self, spans: list[tuple[int, int, int]], sent_ns: int, out: list) -> None:
        """A FAST SYNC READ's one status, its blocks up to the first silent device (the module's text)."""
        blocks, first = [], None
        for sid, addr, n in spans:
            d = self._hearing(sid, sent_ns)
            if d is None or d.value("STATUS_RETURN_LEVEL") < 1:
                break
            code, data = d.read(addr, n)
            if code:
                raise Refused(f"a FAST SYNC READ that ID {sid} refuses with error {code} is not emulated")
            blocks.append((d.error(), sid, data))
            if first is None:
                first = d
        reply = fast_sync_status(blocks, len(spans), lambda sid, block: self.faulted(FAST_SYNC_READ, sid, block))
        if reply:
            stamp = sent_ns + first.return_delay_ns + wire_ns(len(reply), self.baud)
            self.log("s2h", reply)
            out.append((stamp, reply))

    def _send(self, d: Device, inst: int, reply: bytes, sent_ns: int, last: int | None, out: list) -> int | None:
        """Put one status on the wire after the instruction (or back to back after `last`, the previous status's last
        byte); the time its last byte arrives, or `last` when a fault withholds it."""
        reply = self.faulted(inst, d.id, reply)
        if reply is None:
            return last
        begin = last if last is not None else sent_ns + d.return_delay_ns
        stamp = begin + wire_ns(len(reply), self.baud)
        self.log("s2h", reply)
        out.append((stamp, reply))
        return stamp


class TtyBus:
    """A bus behind a Linux program's tty (rtb/hosts/links.py's `PtyLink`, the device it serves): the Microduck's
    `/dev/ttyS2` (PR D2), the bus a program on the robot's own computer drives directly. The program's writes go on
    the wire back to back (half duplex: a write the program makes while its earlier bytes are still going out starts
    when they end), and the statuses reach the program at their stamps (`DynamixelBus.take`). The tty's baud is the
    program's (termios); bytes sent at a baud other than the bus's are refused, since what a servo makes of them is not
    modelled (no caller does it with every servo present: `robotd` changes the port's baud only to adopt a servo
    missing at start). `link(path)` makes the link."""

    def __init__(self, bus: DynamixelBus):
        self.bus = bus
        self.port = None
        self._free = 0  # when the host's last bytes finish going out
        self._read = 0  # when the wire has carried every byte the program wrote, at the bus's baud: the refused ones too
        self._last = 0  # when the last of the statuses arrives
        self._statuses = Arrivals()  # on their way: a servo slow to answer, and a faster one's after it, in any order

    def link(self, path: str):
        from ..hosts.links import PtyLink

        self.port = PtyLink(self, path)
        return self.port

    def command(self, t_ns: int, data: bytes) -> list[Taken]:
        self._read = max(t_ns, self._read) + wire_ns(len(data), self.bus.baud)
        baud = self.port.tty.termios2()[1]
        if baud != self.bus.baud:
            return [Refusal(f"the program sent {len(data)} bytes at {baud} baud on a bus at {self.bus.baud}: what the "
                            "servos make of them is not modelled")]
        start = max(t_ns, self._free)
        self._free = start + wire_ns(len(data), self.bus.baud)
        statuses, results = self.bus.take(start, data)
        for at, packet in statuses:
            self._statuses.put(at, packet)
            self._last = max(self._last, at)
        return results

    def due(self, t_ns: int) -> list[tuple[int, bytes]]:
        return self._statuses.due(t_ns)

    def next_ns(self) -> int | None:
        return self._statuses.next_ns()

    def busy_ns(self) -> int:
        return max(self._read, self._free, self._last)


def _begins(buf: bytearray) -> int:
    """Where in `buf` a packet may begin: the first place its bytes agree with the header's as far as they go, or its
    end."""
    at = buf.find(HEADER)
    if at >= 0:
        return at
    tails = range(max(0, len(buf) - len(HEADER) + 1), len(buf))
    return next((i for i in tails if HEADER.startswith(bytes(buf[i:]))), len(buf))


def _span(params: bytes) -> tuple[int, int]:
    """(address, length) from an instruction's first four parameter bytes."""
    if len(params) != 4:
        raise Refused(f"no address and length: {params.hex()}")
    return int.from_bytes(params[0:2], "little"), int.from_bytes(params[2:4], "little")


def _sync_spans(params: bytes) -> list[tuple[int, int, int]]:
    """A SYNC READ's (or FAST SYNC READ's) (id, address, length) for each ID it lists."""
    addr, n = _span(params[:4])
    if not params[4:]:
        raise Refused("a SYNC READ that lists no ID")
    return [(sid, addr, n) for sid in params[4:]]
