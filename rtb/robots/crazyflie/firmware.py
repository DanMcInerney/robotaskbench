"""The Crazyflie 2.1+'s firmware as RTB runs it: Bitcraze's release 2026.08, unmodified, as a native 32-bit program in
the loop, with RTB emulating only what lies below the STM32's peripherals, but for one change of RTB's to how it behaves: a flying drone's setpoint 2 s
old makes it hover, where 2026.08 locks it (firmware/crazyflie/deviation/hover.c; rtb/robots/crazyflie/kit.py, "A drone
left without setpoints hovers"). The process, its exchange, its guard and its restarts are every such firmware's
(rtb/hosts/firmware.py), and the build (which program, from which sources) is rtb/robots/crazyflie/build.py's; this
module holds the Crazyflie's exchange and what runs over it:

- **The exchange's mirror** (firmware/crazyflie/bsp/exchange.h): GO, DONE, the persist area and the header as
  `Record`s, field by field, with the statuses; tests/test_crazyflie_firmware.py checks them against the C header's
  declarations and static asserts (tests/c_header.py).
- **`Board`**: one drone's firmware in the loop. Each tick it packs the world's readings and the tick's ESB uplink
  into GO(n), runs the firmware to DONE(n) and returns its outputs (`Done`: the motors' timer channels and their duty,
  the LEDs, the ESB ACK, the VL53L1x chips due next tick, the status, the power word). A firmware fault (an assert,
  the watchdog, a reset) or the nRF51 switching the STM32's power stops the motors at once and powers the program on
  again from the next tick, the EEPROM, cfassert's snapshot and the nRF51 kept; the bootloader and the drone switched
  off (OFF) leave it off for good; each is recorded with its tick (decision 1). After a start that fails, the program
  powered on is the nRF51 alone, with the STM32 held in reset (RTB's, firmware/crazyflie/chips/nrf51.c's hold): its
  end (RELEASED) starts the STM32 and is no fault. On Linux a bad memory
  access in the firmware's own code is its hard fault, which its watchdog ends (firmware/crazyflie/bsp/faults.c).
  `hung` and `crashed` raise `FirmwareFailure`: the run is invalid.
- **`fw.log` and `fw-report.json`** (§5): every tick's hardware line, both ways, as a `TickLog` of these fields, each
  written only when it changes. Into the firmware: `g.<field>` for each of GO's fields but its seq (`g.tick`,
  `g.specific_force`, ..., `g.esb`, `g.faults`), the field's bytes as the firmware read them (hex), so the log holds
  the firmware's whole input; and `u`, the tick's uplink as the radio gave it (hex, `-` none). Out of it: `b` the
  boot, `c1`..`c4` each motor channel's compare value, `t1`..`t4` its reload, prescaler and enable bits, `l` the LEDs,
  `a` the ACK (hex, `-` none), `v` the VL53L1x chips due, `s` the status, `m` its message (hex) and `p` the power
  word. The report holds the log's sha16, the firmware's key, the platform it ran on, the program's hash, the boot,
  the drone's number (two drones in one world have two: `Robot.unit`) and every fault.
- **The replays** (§5): `MotorReplay` gives a run's outputs from its fw.log alone, with no firmware: the physics it
  drives reproduces the run on the platform it ran on (MuJoCo's and NumPy's last bits differ between platforms).
  `FirmwareReplay` runs the firmware again on the log's own GO records and stops at the first tick whose outputs are not
  the log's, bit for bit, on any platform; on the recording's own, it also checks that the readings the physics
  regenerates give the log's GO, bit for bit.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path

from rtb.hosts import FROM_LOG
from rtb.hosts.firmware import STOP_SEQ, Firmware, Layout, Record, TickLog
from rtb.kits.firmware_build import FirmwareBuild
from rtb.moves import refused

from .build import BUILD, LAUNCHER, RELEASE, key, program_sha16

# T_boot: simulated seconds from power-on by which the drone is ready to fly (design §8): it told the nRF51 RADIO_READY,
# passed its self-test with both decks found, calibrated its sensors and started the stabilizer loop, and its
# supervisor says it can fly (`sys.canfly`; a takeoff sent before that is dropped). The kit runs this long at rest
# before an episode's 0. Measured on the bench (tests/test_crazyflie_firmware.py's boot test), the same in all 48 boots
# of seeds 0-23 at rest and on the flight bench: RADIO_READY at 2.542 s, the self-test at 2.599 s, the stabilizer loop
# at 3.055 s and canfly at 3.217 s; T_boot is that last plus about 0.3 s.
T_BOOT_S = 3.5

# The EEPROM as the drone's owner left it: blank but for the parameters they saved, as cflib's
# `cf.param.persistent_store` (or the client's) saves one. With the WiFi camera deck the drone weighs 37.9 g
# (rtb/robots/crazyflie/plant.py), which hovers on about 51,000 of `stabilizer.thrust` where the 32.9 g one hovered on
# 44,000 (the firmware's own log, a 10 s hover at 1 m on the high-level commander, seeds 0-2, 16 November 2026), against
# the height loop's default base of 36,000 (platform_defaults_cf2.h). posCtlPid.thrustBase is the "approximate throttle
# needed when in perfect hover. More weight/older battery can use a higher value" (position_controller_pid.c), and is
# persistent, so an owner who fits a deck raises it once and saves it: 51,000, the measured hover rounded. Without it,
# velocity setpoints from a hover sink the drone to the floor in about 4 s. The firmware formats its config block (the
# EEPROM's first 1 KiB) at boot, as on a new board, and reads the saved parameters from its key-value store (storage.c:
# from byte 1024, version 1, then items, kve_storage.c) into the parameter table (param_logic.c).
SAVED_PARAMS = (("posCtlPid.thrustBase", "<H", 51000),)
# With the launcher deck (rtb/robots/crazyflie/kit.py's `launcher` option) the drone weighs 42.9 g and hovers on about
# 58,000, and its owner saves that the same way.
SAVED_PARAMS_LAUNCHER = (("posCtlPid.thrustBase", "<H", 58000),)
# With the marker as well (rtb/robots/crazyflie/kit.py's `marker` option, versus only), 43.9 g, it hovers on 59,206 to
# 59,361 by the same hover, seeds 0-2, flown on the launcher's base, and its owner saves 59,300.
SAVED_PARAMS_MARKED = (("posCtlPid.thrustBase", "<H", 59300),)
KVE_START, KVE_VERSION, KVE_PREFIX = 1024, 1, "prm/"


def owner_eeprom(saved=SAVED_PARAMS) -> bytes:
    """The EEPROM's image: blank (0xFF) but for a key-value store holding `saved` ((name, struct format, value)
    each), as the firmware's own `persistent_store` writes it: a version byte, then per item its full length (uint16),
    its key's length, the key `prm/<group>.<name>` and the value's bytes; the blank 0xFFFF after the last is the end
    tag."""
    image = bytearray(b"\xff" * PERSIST_EEPROM)
    at = KVE_START
    image[at] = KVE_VERSION
    at += 1
    for name, fmt, value in saved:
        key_bytes, data = (KVE_PREFIX + name).encode(), struct.pack(fmt, value)
        item = struct.pack("<HB", 3 + len(key_bytes) + len(data), len(key_bytes)) + key_bytes + data
        image[at:at + len(item)] = item
        at += len(item)
    return bytes(image)


# ---------------------------------------------------------------- the exchange (bsp/exchange.h), mirrored

MAGIC = 0x46434252  # "RBCF"
ESB_MAX, VL53_COUNT, MOTOR_COUNT, MESSAGE_MAX = 32, 6, 4, 120
PERSIST_EEPROM, PERSIST_NZDS, PERSIST_NRF51 = 8192, 256, 4096
# enum rtb_status: anything but running ends the process with exit code 40 + status (RTB_EXIT_CODE). After BOOTLOADER
# and OFF the drone is off for the rest of the episode; after the others the world starts the program again.
RUNNING, ASSERT, WATCHDOG, RESET, BOOTLOADER, POWER, OFF, RELEASED = 0, 1, 2, 3, 4, 5, 6, 7
STATUS = {RUNNING: "running", ASSERT: "assert", WATCHDOG: "watchdog", RESET: "reset", BOOTLOADER: "bootloader",
          POWER: "power", OFF: "off", RELEASED: "released"}
POWER_STM32 = 1  # DONE's power: the STM32 runs the firmware (clear: the program is the nRF51 alone)
FAULT_INT3_CHATTER = 1  # GO's faults: the BMI088 gyro's INT3 line chatters (chips/bmi088.c)
DECK_LAUNCHER = 1  # the header's decks: the launcher deck is fitted (chips/launcher.c)
LAUNCHER_COCKED, LAUNCHER_CHAMBERED = 1, 2  # GO's launcher: the deck's switches that are closed (IO2, IO4)
EXIT_BASE, EXIT_STOPPED = 40, 0  # RTB_EXIT_CODE(status) = 40 + status; RTB_EXIT_STOPPED, after RTB_GO_STOP
GO_STOP = STOP_SEQ  # RTB_GO_STOP: the transport's stop
# enum rtb_vl53: the six VL53L1x by their place
VL53_FLOW, VL53_FRONT, VL53_BACK, VL53_UP, VL53_LEFT, VL53_RIGHT = range(6)
VL53_NAMES = ("down", "front", "back", "up", "left", "right")
# RTB_VL53_VALID, RTB_VL53_NO_TARGET: an answer's status, as the API's RangeStatus (no target: SIGNAL_FAIL; exchange.h
# holds the rule and what the chip's range register then holds)
VL53_VALID, VL53_NO_TARGET = 0, 2
# the timer channel's enable bits (RTB_TIM_*): duty is ccr / (arr + 1) while all three are set
TIM_COUNTING, TIM_OUTPUT, TIM_MAIN_OUTPUT = 1, 2, 4
TIM_ON = TIM_COUNTING | TIM_OUTPUT | TIM_MAIN_OUTPUT
# enum rtb_led_bit
LED_BLUE_L, LED_GREEN_L, LED_RED_L, LED_GREEN_R, LED_RED_R = 1, 2, 4, 8, 16


VL53_ANSWER = Record("rtb_vl53_answer", [("distance_m", "float", 1), ("signal_mcps", "float", 1),
                                         ("ambient_mcps", "float", 1), ("sigma_mm", "float", 1),
                                         ("status", "uint32_t", 1)])
MOTOR_CHANNEL = Record("rtb_motor_channel", [("ccr", "uint32_t", 1), ("arr", "uint32_t", 1), ("psc", "uint32_t", 1),
                                             ("enable", "uint32_t", 1)])
GO = Record("rtb_go", [
    ("seq", "uint32_t", 1), ("tick", "uint32_t", 1), ("specific_force", "float", 3), ("angular_rate", "float", 3),
    ("pressure_pa", "float", 1), ("temperature_c", "float", 1), ("vbat_v", "float", 1), ("flow_counts", "float", 2),
    ("squal", "uint32_t", 1), ("shutter", "uint32_t", 1), ("vl53_valid", "uint32_t", 1),
    ("vl53", "rtb_vl53_answer", VL53_COUNT), ("esb_len", "uint32_t", 1), ("esb_flags", "uint32_t", 1),
    ("esb", "uint8_t", ESB_MAX), ("faults", "uint32_t", 1), ("launcher", "uint32_t", 1)],
    {"rtb_vl53_answer": VL53_ANSWER})
DONE = Record("rtb_done", [
    ("seq", "uint32_t", 1), ("tick", "uint32_t", 1), ("now_ns", "uint64_t", 1),
    ("motor", "rtb_motor_channel", MOTOR_COUNT), ("leds", "uint32_t", 1), ("ack_present", "uint32_t", 1),
    ("ack_len", "uint32_t", 1), ("ack", "uint8_t", ESB_MAX), ("vl53_due", "uint32_t", 1), ("status", "uint32_t", 1),
    ("message", "char", MESSAGE_MAX), ("power", "uint32_t", 1), ("launcher", "uint32_t", 1),
    ("reserved1", "uint32_t", 1)],
    {"rtb_motor_channel": MOTOR_CHANNEL})
PERSIST = Record("rtb_persist", [
    ("valid", "uint32_t", 1), ("reset_cause", "uint32_t", 1), ("reserved", "uint32_t", 14),
    ("eeprom", "uint8_t", PERSIST_EEPROM), ("nzds", "uint8_t", PERSIST_NZDS), ("nrf51", "uint8_t", PERSIST_NRF51)])
HEADER = Record("rtb_exchange header", [
    ("magic", "uint32_t", 1), ("size_region", "uint32_t", 1), ("size_go", "uint32_t", 1), ("size_done", "uint32_t", 1),
    ("size_persist", "uint32_t", 1), ("drone", "uint32_t", 1), ("boots", "uint32_t", 1), ("decks", "uint32_t", 1),
    ("reserved0", "uint32_t", 8)])
GO_LINE = 320  # go and its padding fill the region's first cache lines: done starts at 320 (pad_go)
EXCHANGE = Record("rtb_exchange", [*HEADER.fields, ("go", "rtb_go", 1), ("pad_go", "uint8_t", GO_LINE - 64 - GO.size),
                                   ("done", "rtb_done", 1), ("persist", "rtb_persist", 1)],
                  {"rtb_go": GO, "rtb_done": DONE, "rtb_persist": PERSIST})
GO_AT, DONE_AT, PERSIST_AT = (EXCHANGE.offset[k] for k in ("go", "done", "persist"))
_GO_BODY = struct.Struct("<" + GO.fmt[2:])  # GO but its seq, which the host writes last
_GO_LOGGED = [(name, GO.span[name]) for name, _, _ in GO.fields if name != "seq"]  # GO's fields after seq, in order
_EEPROM_AT = PERSIST_AT + PERSIST.offset["eeprom"]


def _header(drone: int, decks: int):
    def header(boots: int) -> bytes:
        return HEADER.struct.pack(MAGIC, EXCHANGE.size, GO.size, DONE.size, PERSIST.size, drone, boots, decks, *[0] * 8)
    return header


def layout(drone: int, decks: int = 0) -> Layout:
    return Layout(size=EXCHANGE.size, go=GO_AT, done=DONE_AT, status=DONE_AT + DONE.offset["status"],
                  header=_header(drone, decks), exit_base=EXIT_BASE, exit_stopped=EXIT_STOPPED)


# ---------------------------------------------------------------- what crosses the line each tick


@dataclass
class Readings:
    """GO(n)'s physical readings, in the body frame (x forward, y left, z up), sampled at tick n."""
    specific_force: tuple[float, float, float]  # m/s^2: an ideal accelerometer's reading (1 g up at rest)
    angular_rate: tuple[float, float, float]  # rad/s
    pressure_pa: float
    temperature_c: float
    vbat_v: float  # the battery's terminal voltage
    flow_counts: tuple[float, float] = (0.0, 0.0)  # PMW3901 motion this ms, in its counts, along its own x and y
    squal: int = 0
    shutter: int = 0
    vl53: dict[int, tuple[float, float, float, float, int]] = field(default_factory=dict)
    # answers for the chips DONE(n - 1) said finish now: (distance m, signal Mcps, ambient Mcps, sigma mm, status)
    faults: int = 0  # FAULT_* bits: hardware faults injected this tick
    launcher: int = 0  # LAUNCHER_* bits: the launcher deck's switches that are closed (0 without the deck)


@dataclass
class Done:
    """DONE(n), and the duty each motor runs at for physics step [n, n + 1): 0 for a channel not fully enabled, and
    for every motor once the firmware has ended (a fault stops them at once)."""
    channels: tuple[tuple[int, int, int, int], ...]  # (ccr, arr, psc, enable) of M1..M4
    leds: int
    ack: bytes | None  # the ESB ACK's payload for this tick's uplink (b"" an empty ACK), None: no ACK
    vl53_due: int
    status: int
    message: str
    boots: int
    power: int = 0  # POWER_* bits; 0 once the drone is off
    launcher: int = 0  # 1: the launcher's cam motor ran during the tick (IO1)

    @property
    def duty(self) -> tuple[float, ...]:
        return duties(self.channels, self.status)


def duties(channels, status: int) -> tuple[float, ...]:
    """Each motor's duty, ccr / (arr + 1), while its channel is fully enabled and the firmware runs."""
    if status != RUNNING:
        return (0.0,) * MOTOR_COUNT
    return tuple(min(1.0, ccr / (arr + 1)) if en & TIM_ON == TIM_ON else 0.0 for ccr, arr, psc, en in channels)


def _fields(uplink: bytes | None, d: Done) -> dict[str, str]:
    """A tick's record in fw.log."""
    f = {"b": str(d.boots), "u": "-" if uplink is None else uplink.hex()}
    for i, (ccr, arr, psc, en) in enumerate(d.channels):
        f[f"c{i + 1}"] = str(ccr)
        f[f"t{i + 1}"] = f"{arr},{psc},{en}"
    f.update({"l": str(d.leds), "a": "-" if d.ack is None else d.ack.hex(), "v": str(d.vl53_due),
              "s": str(d.status), "m": d.message.encode().hex(), "p": str(d.power), "f": str(d.launcher)})
    return f


def _done_of(f: dict[str, str]) -> Done:
    """A tick's outputs from its record in fw.log."""
    channels = tuple((int(f[f"c{i}"]), *(int(x) for x in f[f"t{i}"].split(","))) for i in range(1, MOTOR_COUNT + 1))
    return Done(channels, int(f["l"]), None if f["a"] == "-" else bytes.fromhex(f["a"]), int(f["v"]), int(f["s"]),
                bytes.fromhex(f["m"]).decode(), int(f["b"]), int(f["p"]), int(f["f"]))


def uplink_of(f: dict[str, str]) -> bytes | None:
    return None if f["u"] == "-" else bytes.fromhex(f["u"])


def _go_fields(region) -> dict[str, str]:
    """GO as the firmware reads it, for fw.log: each field but the seq, its bytes in hex."""
    body = bytes(region[GO_AT:GO_AT + GO.size]).hex()
    return {f"g.{name}": body[2 * at:2 * (at + size)] for name, (at, size) in _GO_LOGGED}


def _go_body(f: dict[str, str]) -> bytes:
    """GO's bytes after its seq, from a tick's record in fw.log (its fields lie end to end: exchange.h pads none)."""
    return b"".join(bytes.fromhex(f[f"g.{name}"]) for name, _ in _GO_LOGGED)


# ---------------------------------------------------------------- one drone's firmware in the loop


class Fit(Enum):
    """What a drone carries besides the three decks every one has: nothing, the launcher deck (rtb/robots/crazyflie/kit.py's
    `launcher` option), or that deck and the marker (`marker`). The marker is fitted with the launcher deck only, so
    there is no fourth. What follows from it has one owner each: here the firmware's build, the header's decks and what
    its owner saved; the mass and the body are rtb/robots/crazyflie/plant.py's, the sheet and the log blocks
    rtb/robots/crazyflie/kit.py's."""
    STOCK = "stock"
    LAUNCHER = "launcher"
    MARKED = "marked"

    @property
    def launcher(self) -> bool:
        return self is not Fit.STOCK

    @property
    def marker(self) -> bool:
        return self is Fit.MARKED

    @property
    def build(self) -> FirmwareBuild:
        return LAUNCHER if self.launcher else BUILD

    @property
    def decks(self) -> int:
        """The header's DECK_* bits: the decks fitted besides the two every drone's firmware finds."""
        return DECK_LAUNCHER if self.launcher else 0

    @property
    def saved(self) -> tuple:
        """The parameters its owner saved in its EEPROM."""
        return {Fit.STOCK: SAVED_PARAMS, Fit.LAUNCHER: SAVED_PARAMS_LAUNCHER, Fit.MARKED: SAVED_PARAMS_MARKED}[self]


class TickHalf(Enum):
    """Where a `Board` is in its tick (the class's text): BETWEEN two ticks, or SENT, its GO's DONE owed."""

    BETWEEN = auto()
    SENT = auto()


_BETWEEN, _SENT = TickHalf.BETWEEN, TickHalf.SENT  # read by each half's check, one global load


class Board:
    """The firmware of drone `drone` in the loop (see the module's text). `tick(readings, uplink)` is one world tick;
    `boot_ticks`, set by its owner, is how many ticks it ran at rest before the episode's 0 (T_boot). `fit` gives its
    program, decks and saved parameters, unless `program_path` or `saved` says otherwise. A tick is in two halves
    (`send`, `receive`), so another drone's firmware runs between them: `half` (`TickHalf`) is BETWEEN, SENT at `send`,
    and BETWEEN again at `receive`, each a plain assignment on the tick's path; `send` is refused while SENT, `receive`
    while BETWEEN. What a send carried, its GO's fields and its uplink, is `_go` and `_uplink`, written with
    the move to SENT and read only by `receive`: two attributes, not a state of their own, since an object made each
    tick would cost the tick a call."""

    def __init__(self, drone: int = 0, program_path: Path | None = None, fit: Fit = Fit.STOCK, saved=None):
        self.program, self.drone = Path(program_path or fit.build.program()), drone
        self.log = TickLog()
        self.faults: list[dict] = []
        self.t = 0  # world ticks served
        self.boot_ticks = 0
        self.off = False  # the bootloader, or the drone switched off: the firmware never runs again this episode
        self.last: Done | None = None
        self.half = _BETWEEN  # the class's text
        self._go: dict = {}
        self._uplink: bytes | None = None
        self.fw = Firmware(self.program, layout(drone, fit.decks), [])  # the header names the drone and its extra decks
        try:  # its exchange and log file are let go if the power-on fails: no one holds a board that was never made
            eeprom = owner_eeprom(fit.saved if saved is None else saved)  # blank but its owner's params
            self.fw.region[_EEPROM_AT:_EEPROM_AT + PERSIST_EEPROM] = eeprom
            self.fw.start()
        except BaseException:
            self.close()
            raise

    def tick(self, readings: Readings, uplink: bytes | None) -> Done:
        """GO(n) from the readings and the uplink (at most ESB_MAX bytes), DONE(n) back."""
        self.send(readings, uplink)
        return self.receive()

    def send(self, readings: Readings, uplink: bytes | None) -> None:
        """The first half of `tick`: GO(n) packed and published, the firmware running (`Firmware.publish`), so another
        drone's can run beside it before `receive` waits for this one's DONE."""
        if self.half is not _BETWEEN:
            raise refused("Board", "send", self.half)
        go = {}  # the firmware's input this tick: none once it is off
        if not self.off:
            self._pack(readings, uplink)
            go = _go_fields(self.fw.region)
            self.fw.publish()
        self._go, self._uplink, self.half = go, uplink, _SENT

    def receive(self) -> Done:
        """The second half of `tick`: DONE(n), logged, and a fault's restart."""
        if self.half is not _SENT:
            raise refused("Board", "receive", self.half)
        go, uplink, self.half = self._go, self._uplink, _BETWEEN
        if self.off:
            d = Done(self.last.channels, self.last.leds, None, 0, self.last.status, self.last.message, self.fw.boots)
        else:
            self.fw.collect()
            d = self._unpack()
        self.log.write(self.t, {**go, **_fields(uplink, d)})
        self.t += 1
        self.last = d
        if d.status != RUNNING and not self.off:
            if d.status != RELEASED:  # the end of RTB's hold, which is no fault
                self.faults.append({"tick": self.t - 1, "boot": d.boots,
                                    "status": STATUS.get(d.status, str(d.status)), "message": d.message})
            self.fw.finish()
            if d.status in (BOOTLOADER, OFF):
                self.off = True
            else:
                self.fw.start()  # the MCU resets: power-on again, its tick 0 the next world tick
        return d

    def _pack(self, r: Readings, uplink: bytes | None) -> None:
        answers, valid = [], 0
        for i in range(VL53_COUNT):
            a = r.vl53.get(i)
            if a is None:
                answers += (0.0, 0.0, 0.0, 0.0, 0)
            else:
                answers += a
                valid |= 1 << i
        esb = uplink or b""
        if len(esb) > ESB_MAX:
            raise ValueError(f"an ESB uplink is at most {ESB_MAX} bytes, not {len(esb)}")
        _GO_BODY.pack_into(self.fw.region, GO_AT + 4, self.fw.n, *r.specific_force, *r.angular_rate, r.pressure_pa,
                           r.temperature_c, r.vbat_v, *r.flow_counts, r.squal, r.shutter, valid, *answers,
                           0 if uplink is None else len(esb), 0, esb, r.faults, r.launcher)

    def _unpack(self) -> Done:
        v = DONE.struct.unpack_from(self.fw.region, DONE_AT)
        channels = (v[3:7], v[7:11], v[11:15], v[15:19])
        leds, ack_present, ack_len, ack, due, status, message, power, launcher = v[19:28]
        return Done(channels, leds, ack[:ack_len] if ack_present else None, due, status,
                    message.split(b"\0", 1)[0].decode("utf-8", errors="replace"), self.fw.boots, power, launcher)

    # ---- the record
    def report(self) -> dict:
        from rtb.core.episode import platform_name

        return {"release": RELEASE, "key": key(), "platform": platform_name(), "program": self.program.name,
                "program_sha16": program_sha16(self.program), "log_sha16": self.log.sha16, "ticks": self.t,
                "boot_ticks": self.boot_ticks, "boots": self.fw.boots, "drone": self.drone, "faults": self.faults,
                "exchange": {"ticks": self.fw.ticks, "blocked": self.fw.blocked,
                             "wall_s": round(self.fw.wall_ns / 1e9, 3)}}

    def save(self, out_dir: Path) -> None:
        self.log.save(out_dir / "fw.log")
        (out_dir / "fw-report.json").write_text(json.dumps(self.report(), indent=1), encoding="utf-8")

    def output(self) -> str:
        """What the firmware printed on its stderr (RTB's own lines), every boot."""
        return self.fw.output()

    def stop(self) -> None:
        """The episode's end: the firmware stops cleanly (or the run is hung or crashed)."""
        self.fw.stop()

    def close(self) -> None:
        self.fw.close()
        self.log.close()


class MotorReplay:
    """A run's outputs from its fw.log, tick by tick, with no firmware: the physics they drive reproduces the run (on
    the platform it ran on)."""

    def __init__(self, log_path: Path):
        self.records = TickLog.read(Path(log_path))
        self.boot_ticks = 0

    def tick(self, readings: Readings | None = None, uplink: bytes | None = None) -> Done:
        try:
            _, f = next(self.records)
        except StopIteration:
            raise EOFError("the run's fw.log has no more ticks") from None
        return _done_of(f)

    def send(self, readings: Readings | None = None, uplink: bytes | None = None) -> None:
        """`tick` in two halves, as a `Board`'s: nothing runs, so the second gives the log's outputs."""

    def receive(self) -> Done:
        return self.tick()

    def report(self) -> dict:
        return {"release": RELEASE, "link": FROM_LOG}

    def save(self, out_dir: Path) -> None:
        pass

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


class ReplayMismatch(AssertionError):
    """A replay parted from its log: the firmware's outputs at a tick, or the readings the physics regenerated."""


class FirmwareReplay(Board):
    """The firmware again, fed the log's own GO records: each tick's outputs must be the log's, bit for bit, faults
    and restarts at their ticks included. The outputs returned are the log's, so the physics is the run's whatever
    happens. `check_readings`: the readings the physics regenerates (driven by those outputs), packed with the log's
    uplink, must also give the log's GO, bit for bit. That holds on the platform the run was recorded on; across
    platforms MuJoCo's and NumPy's last bits differ (§5), so a replay there leaves it off and compares only what the
    firmware gives."""

    def __init__(self, log_path: Path, check_readings: bool = True, **kw):
        super().__init__(**kw)
        self.records = TickLog.read(Path(log_path))
        self.check_readings = check_readings
        self.want: dict[str, str] = {}

    def send(self, readings: Readings, uplink: bytes | None = None) -> None:
        try:
            self.n_want, self.want = next(self.records)
        except StopIteration:
            raise EOFError("the run's fw.log has no more ticks") from None
        super().send(readings, uplink_of(self.want))

    def receive(self) -> Done:
        super().receive()
        got = self.log.last
        diff = {k: (got.get(k), v) for k, v in self.want.items() if got.get(k) != v}
        if diff:
            raise ReplayMismatch(f"tick {self.n_want}: the firmware's outputs differ from the log's (got, logged): {diff}")
        return _done_of(self.want)

    def _pack(self, r: Readings, uplink: bytes | None) -> None:
        if self.check_readings:
            super()._pack(r, uplink)
            regenerated = _go_fields(self.fw.region)
            diff = {k: (v, self.want[k]) for k, v in regenerated.items() if v != self.want[k]}
            if diff:
                raise ReplayMismatch(f"tick {self.t}: the regenerated readings differ from the log's GO (regenerated, "
                                     f"logged): {diff}; a replay on another platform than the run's compares only the "
                                     "firmware's outputs (check_readings=False)")
        self.fw.region[GO_AT + 4:GO_AT + GO.size] = _go_body(self.want)
