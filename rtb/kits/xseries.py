"""The DYNAMIXEL X series as register files on dynamixel.py's bus: one control table (`X_SERIES`) and each model's own
items.

The Microduck's `XL330M288` and the Burger's `XL430W250` have what their robots' programs use. ALOHA's and Stretch's
servos have the firmware in full (`Firmware`), but for indirect addresses, overheating, Startup Configuration, Drive
Mode's bits 1 and 3, the external port's pins and a change of Protocol Version.

Values are the e-Manual's (at its commit 0807b1b5), which "stated" means. Layouts also match Dynamixel2Arduino 0.6.2's
`actuator.h` and DynamixelSDK 4.0.3's tables. The XL330-M288's factory values have no code source.
"""

from __future__ import annotations

from dataclasses import replace

from .dynamixel import DATA_LIMIT, DATA_RANGE, R, RW, Device, Item

INPUT_VOLTAGE_ERROR, OVERLOAD_ERROR = 0x01, 0x20  # Hardware Error Status's bits, and Shutdown's
CURRENT_MODE, VELOCITY_MODE, POSITION_MODE, EXTENDED_MODE, CURRENT_POSITION_MODE, PWM_MODE = 0, 1, 3, 4, 5, 16
REVERSE, TIME_PROFILE = 0x01, 0x04  # Drive Mode's bits
WATCHDOG_ERROR = 0xFF  # Bus Watchdog's -1
PULSES_PER_REV = 4096  # Present Position's pulses a turn, every model here


# --------------------------------------------------------------------------------------------------- the X series
PER_MODEL = None  # each model gives its own (`x_table`)
X_SERIES = (  # the items every model here has
    Item("MODEL_NUMBER", 0, 2, R, PER_MODEL),
    Item("MODEL_INFORMATION", 2, 4, R),  # not stated: 0
    Item("FIRMWARE_VERSION", 6, 1, R, 46),  # assumed; FAST SYNC READ needs 46 on the X330s
    Item("ID", 7, 1, RW, 1),
    Item("BAUD_RATE", 8, 1, RW, 1),
    Item("RETURN_DELAY_TIME", 9, 1, RW, 250),
    Item("DRIVE_MODE", 10, 1, RW, 0),
    Item("OPERATING_MODE", 11, 1, RW, 3),
    Item("SECONDARY_ID", 12, 1, RW, 255),
    Item("PROTOCOL_VERSION", 13, 1, RW, 2),
    Item("HOMING_OFFSET", 20, 4, RW, 0, signed=True),
    Item("MOVING_THRESHOLD", 24, 4, RW, 10),
    Item("TEMPERATURE_LIMIT", 31, 1, RW, PER_MODEL),
    Item("MAX_VOLTAGE_LIMIT", 32, 2, RW, PER_MODEL),
    Item("MIN_VOLTAGE_LIMIT", 34, 2, RW, PER_MODEL),
    Item("PWM_LIMIT", 36, 2, RW, 885),
    Item("VELOCITY_LIMIT", 44, 4, RW, PER_MODEL),
    Item("MAX_POSITION_LIMIT", 48, 4, RW, 4095),
    Item("MIN_POSITION_LIMIT", 52, 4, RW, 0),
    Item("STARTUP_CONFIGURATION", 60, 1, RW, 0),
    Item("SHUTDOWN", 63, 1, RW, PER_MODEL),
    Item("TORQUE_ENABLE", 64, 1, RW, 0),
    Item("LED", 65, 1, RW, 0),
    Item("STATUS_RETURN_LEVEL", 68, 1, RW, 2),
    Item("REGISTERED_INSTRUCTION", 69, 1, R, 0),
    Item("HARDWARE_ERROR_STATUS", 70, 1, R, 0),
    Item("VELOCITY_I_GAIN", 76, 2, RW, PER_MODEL),
    Item("VELOCITY_P_GAIN", 78, 2, RW, PER_MODEL),
    Item("POSITION_D_GAIN", 80, 2, RW, PER_MODEL),
    Item("POSITION_I_GAIN", 82, 2, RW, 0),
    Item("POSITION_P_GAIN", 84, 2, RW, PER_MODEL),
    Item("FEEDFORWARD_2ND_GAIN", 88, 2, RW, 0),
    Item("FEEDFORWARD_1ST_GAIN", 90, 2, RW, 0),
    Item("BUS_WATCHDOG", 98, 1, RW, 0),
    Item("GOAL_PWM", 100, 2, RW, 0, signed=True),  # at power-up the PWM Limit
    Item("GOAL_VELOCITY", 104, 4, RW, 0, signed=True),  # not stated: 0, still
    Item("PROFILE_ACCELERATION", 108, 4, RW, 0),
    Item("PROFILE_VELOCITY", 112, 4, RW, 0),
    Item("GOAL_POSITION", 116, 4, RW, 0, signed=True),  # not stated: 0
    Item("REALTIME_TICK", 120, 2, R, 0),
    Item("MOVING", 122, 1, R, 0),
    Item("MOVING_STATUS", 123, 1, R, 0),
    Item("PRESENT_PWM", 124, 2, R, 0, signed=True),
    Item("PRESENT_VELOCITY", 128, 4, R, 0, signed=True),
    Item("PRESENT_POSITION", 132, 4, R, 0, signed=True),
    Item("VELOCITY_TRAJECTORY", 136, 4, R, 0, signed=True),
    Item("POSITION_TRAJECTORY", 140, 4, R, 0, signed=True),
    Item("PRESENT_INPUT_VOLTAGE", 144, 2, R, 0),
    Item("PRESENT_TEMPERATURE", 146, 1, R, 0),
    Item("BACKUP_READY", 147, 1, R, 0),
)
CURRENT = (  # Present Current at 126: 1 mA on the X330s, 2.69 mA on the XMs
    Item("CURRENT_LIMIT", 38, 2, RW, PER_MODEL),
    Item("GOAL_CURRENT", 102, 2, RW, 0, signed=True),  # at power-up the Current Limit
    Item("PRESENT_CURRENT", 126, 2, R, 0, signed=True),
)
LOAD = (Item("PRESENT_LOAD", 126, 2, R, 0, signed=True),)  # the XL430's and XC430's, 0.1 %
PWM_SLOPE = (Item("PWM_SLOPE", 62, 1, RW, PER_MODEL),)  # the X330s'
EXTERNAL_PORT = (*(Item(f"EXTERNAL_PORT_MODE_{i}", 55 + i, 1, RW, 3) for i in (1, 2, 3)),  # the X540s'
                 *(Item(f"EXTERNAL_PORT_DATA_{i}", 150 + 2 * i, 2, RW, 0) for i in (1, 2, 3)))
SPARE = (Item("INDIRECT_DATA_56", 661, 1, RW, 0),)  # stretch_body keeps a flag of its own there
X430_INDIRECT = ((168, 252, "Indirect Address and Data 1-28"), (578, 661, "Indirect Address and Data 29-56"))
X330_INDIRECT = ((168, 228, "Indirect Address and Data 1-20"),)  # 28 pairs from firmware V53 (e-Manual)


def x_table(*groups: tuple[Item, ...], **factory: int) -> tuple[Item, ...]:
    """One model's control table in address order: `X_SERIES`, its own `groups`, and its factory values by item name."""
    items = sorted((*X_SERIES, *(item for group in groups for item in group)), key=lambda item: item.addr)
    unknown = factory.keys() - {item.name for item in items}
    missing = {item.name for item in items if item.initial is PER_MODEL} - factory.keys()
    if unknown or missing:
        raise ValueError(f"a model's factory values: {sorted(unknown)} are not its items, {sorted(missing)} missing")
    return tuple(replace(item, initial=factory[item.name]) if item.name in factory else item for item in items)


class XSeries(Device):
    turn_resets = 0  # power-ups and REBOOTs so far, at each of which the encoder starts again within one turn (stated)

    @property
    def sign(self) -> int:
        """Register = sign × physics."""
        return -1 if self.value("DRIVE_MODE") & REVERSE else 1

    def power_up(self) -> None:
        """Goal PWM and Goal Current start at the servo's limits (assumed: the e-Manual lists no default)."""
        super().power_up()
        self.set("GOAL_PWM", self.value("PWM_LIMIT"))
        if "GOAL_CURRENT" in self.ITEMS:
            self.set("GOAL_CURRENT", self.value("CURRENT_LIMIT"))
        self.turn_resets += 1

    def refuse(self, items: list[Item]) -> int:
        """Goal Velocity beyond the limit is refused (inferred from error 6). After a shutdown the torque stays off
        until a REBOOT or power-up (stated), and the write is still answered (assumed)."""
        if self.value("HARDWARE_ERROR_STATUS"):
            self.set("TORQUE_ENABLE", 0)
        if self.ITEMS["GOAL_VELOCITY"] in items and abs(self.value("GOAL_VELOCITY")) > self.value("VELOCITY_LIMIT"):
            return DATA_LIMIT
        return 0

    def supply(self, volts: int) -> None:
        """0.1 V. Outside the limits, with its bit in Shutdown, the error latches and the torque goes off. Without the
        bit nothing latches, though the e-Manual says it does: `robotd` clears it that way (duck-control/src/bus.rs),
        and the Microduck's 7.4 V pack is above the XL330's 7.0 V limit."""
        self.set("PRESENT_INPUT_VOLTAGE", volts)
        inside = self.value("MIN_VOLTAGE_LIMIT") <= volts <= self.value("MAX_VOLTAGE_LIMIT")
        if not inside and self.value("SHUTDOWN") & INPUT_VOLTAGE_ERROR:
            self.set("HARDWARE_ERROR_STATUS", self.value("HARDWARE_ERROR_STATUS") | INPUT_VOLTAGE_ERROR)
            self.set("TORQUE_ENABLE", 0)


HIDDEN = (  # past the last item, at 662
    Item("ENCODER", 664, 4, R, signed=True),  # its count, over turns: the physics'
    Item("TURNS", 668, 4, R, signed=True),  # what has been taken off it
    Item("TORQUE_ONS", 672, 4, R),  # times torque came on: a quick off and on would pass between two physics steps
    Item("PACKETS", 676, 4, R),  # instruction packets heard, for the Bus Watchdog
)
RANGES = {  # on every model; each adds its own
    "ID": (0, 252), "BAUD_RATE": (0, 7), "RETURN_DELAY_TIME": (0, 254), "DRIVE_MODE": (0, 13), "PROTOCOL_VERSION": (1, 2),
    "HOMING_OFFSET": (-1_044_479, 1_044_479), "MOVING_THRESHOLD": (0, 1023), "TEMPERATURE_LIMIT": (0, 100),
    "PWM_LIMIT": (0, 885), "VELOCITY_LIMIT": (0, 1023), "MAX_POSITION_LIMIT": (0, 4095), "MIN_POSITION_LIMIT": (0, 4095),
    "STARTUP_CONFIGURATION": (0, 3), "TORQUE_ENABLE": (0, 1), "LED": (0, 1), "STATUS_RETURN_LEVEL": (0, 2),
    **{f"{loop}_GAIN": (0, 16383) for loop in ("VELOCITY_I", "VELOCITY_P", "POSITION_D", "POSITION_I", "POSITION_P",
                                              "FEEDFORWARD_2ND", "FEEDFORWARD_1ST")},
    "BUS_WATCHDOG": (0, 127), "PROFILE_ACCELERATION": (0, 32767), "PROFILE_VELOCITY": (0, 32767),
    "GOAL_POSITION": (-1_048_575, 1_048_575),
}
GOALS = ("GOAL_PWM", "GOAL_CURRENT", "GOAL_VELOCITY", "GOAL_POSITION")
GAINS = ("VELOCITY_I_GAIN", "VELOCITY_P_GAIN", "POSITION_D_GAIN", "POSITION_I_GAIN", "POSITION_P_GAIN",
         "FEEDFORWARD_2ND_GAIN", "FEEDFORWARD_1ST_GAIN")


def homing(offset: int, mode: int) -> int:
    """Homing Offset as `mode` applies it: position mode ignores one beyond 1,024 (stated)."""
    return 0 if mode == POSITION_MODE and abs(offset) > 1024 else offset


class Firmware(XSeries):
    """The firmware in full, over the present registers that xservo.py's physics writes.

    A value outside an item's range is Data Range error 4, one beyond a limit it was given Data Limit error 6 (the
    protocol page's definitions). When no packet comes for the Bus Watchdog's time with torque on, the servo stops and
    the register holds -1, which refuses goals until 0 is written (stated)."""

    HIDDEN = HIDDEN
    NOT_MODELLED = X430_INDIRECT
    COUNTS_PACKETS = True
    PHYSICS = frozenset({"REALTIME_TICK", "MOVING", "MOVING_STATUS", "PRESENT_PWM", "PRESENT_CURRENT", "PRESENT_LOAD",
                         "PRESENT_VELOCITY", "PRESENT_POSITION", "VELOCITY_TRAJECTORY", "POSITION_TRAJECTORY",
                         "PRESENT_INPUT_VOLTAGE", "PRESENT_TEMPERATURE"})
    MODES = frozenset({VELOCITY_MODE, POSITION_MODE, EXTENDED_MODE, PWM_MODE})
    RANGES = RANGES
    CURRENT_POSITION_GAINS: dict[str, int] = {}  # where current-based position's differ from the table's (not stated)

    @property
    def mode(self) -> int:
        return self.value("OPERATING_MODE")

    @property
    def present_position(self) -> int:
        """In the order of Interbotix's driver (xs_driver.cpp). Worked out when read, so a new offset shows at once."""
        return self.sign * (self.value("ENCODER") - self.value("TURNS") + homing(self.value("HOMING_OFFSET"), self.mode))

    def power_up(self) -> None:
        super().power_up()
        self._mode_gains()
        self.single_turn()

    def single_turn(self) -> None:
        """Take whole turns off: at power-up, REBOOT, a change to position mode and torque on in it (stated)."""
        count, sign = self.value("ENCODER"), self.sign
        self.set("TURNS", count - sign * (sign * count % PULSES_PER_REV))

    def stay(self) -> None:
        """Goals that hold it where it is. Inferred: stretch_body stops a joint by turning its torque off and on."""
        self.set("GOAL_POSITION", self.present_position)
        self.set("GOAL_VELOCITY", 0)
        if self.mode == PWM_MODE:
            self.set("GOAL_PWM", 0)
        if self.mode == CURRENT_MODE:
            self.set("GOAL_CURRENT", 0)

    def shut_down(self, error: int) -> None:
        """A hardware error the physics found latches, and takes the torque off if Shutdown has its bit."""
        if self.value("SHUTDOWN") & error:
            with self.group():
                self.set("HARDWARE_ERROR_STATUS", self.value("HARDWARE_ERROR_STATUS") | error)
                self.set("TORQUE_ENABLE", 0)

    def _mode_gains(self) -> None:
        own = self.CURRENT_POSITION_GAINS if self.mode == CURRENT_POSITION_MODE else {}
        for name in GAINS:
            self.set(name, own.get(name, self.ITEMS[name].initial))

    def follows(self, dev_id: int) -> bool:
        return dev_id == self.value("SECONDARY_ID") <= 252 and dev_id != self.id

    def heard(self) -> None:
        self.set("PACKETS", (self.value("PACKETS") + 1) & 0xFFFFFFFF)

    def read(self, addr: int, n: int) -> tuple[int, bytes]:
        code, data = super().read(addr, n)
        position = self.ITEMS["PRESENT_POSITION"].addr
        if code or addr >= position + 4 or addr + n <= position:
            return code, data
        now = bytearray(self.mem[:])
        now[position:position + 4] = self.present_position.to_bytes(4, "little", signed=True)
        return 0, bytes(now[addr:addr + n])

    def write(self, addr: int, data: bytes) -> int:
        with self.group():
            torque, mode = self.torque, self.mode
            code = super().write(addr, data)
            if code:
                return code
            if self.mode != mode:
                self._mode_changed()
            if self.torque and not torque:
                if self.mode == POSITION_MODE:
                    self.single_turn()
                self.stay()
                self.set("TORQUE_ONS", (self.value("TORQUE_ONS") + 1) & 0xFFFFFFFF)
        return 0

    def _mode_changed(self) -> None:  # all of it stated
        self._mode_gains()
        self.set("PROFILE_VELOCITY", 0)
        self.set("PROFILE_ACCELERATION", 0)
        if self.mode == CURRENT_POSITION_MODE:
            self.set("PWM_LIMIT", self.ITEMS["PWM_LIMIT"].initial)
        self.set("GOAL_PWM", self.value("PWM_LIMIT"))
        if "GOAL_CURRENT" in self.ITEMS:
            self.set("GOAL_CURRENT", self.value("CURRENT_LIMIT"))
        if self.mode == POSITION_MODE:
            self.single_turn()

    def refuse(self, items: list[Item]) -> int:
        names = {item.name for item in items}
        for name in names & self.RANGES.keys():
            low, high = self.RANGES[name]
            if not low <= self.value(name) <= high:
                return DATA_RANGE
        if "OPERATING_MODE" in names and self.mode not in self.MODES:
            return DATA_RANGE
        if self.value("BUS_WATCHDOG") == WATCHDOG_ERROR and not names.isdisjoint(GOALS):
            return DATA_RANGE
        for goal, limit in (("GOAL_PWM", "PWM_LIMIT"), ("GOAL_CURRENT", "CURRENT_LIMIT")):
            if goal in names and abs(self.value(goal)) > self.value(limit):
                return DATA_LIMIT
        if "GOAL_POSITION" in names and self.mode == POSITION_MODE and not (
                self.value("MIN_POSITION_LIMIT") <= self.value("GOAL_POSITION") <= self.value("MAX_POSITION_LIMIT")):
            return DATA_LIMIT
        return super().refuse(items)


class XM540W270(Firmware):
    """Model 1120 (emanual.robotis.com/docs/en/dxl/x/xm540-w270/): ALOHA's arm and Stretch 3's wrist pitch."""

    MODES = Firmware.MODES | {CURRENT_MODE, CURRENT_POSITION_MODE}
    RANGES = {**RANGES, "DRIVE_MODE": (0, 15), "MAX_VOLTAGE_LIMIT": (95, 160), "MIN_VOLTAGE_LIMIT": (95, 160),
              "CURRENT_LIMIT": (0, 2047), **{f"EXTERNAL_PORT_MODE_{i}": (0, 3) for i in (1, 2, 3)}}
    TABLE = x_table(CURRENT, SPARE, EXTERNAL_PORT, MODEL_NUMBER=1120, TEMPERATURE_LIMIT=80, MAX_VOLTAGE_LIMIT=160,
                    MIN_VOLTAGE_LIMIT=95, CURRENT_LIMIT=2047, VELOCITY_LIMIT=128, SHUTDOWN=52, VELOCITY_I_GAIN=1920,
                    VELOCITY_P_GAIN=100, POSITION_D_GAIN=0, POSITION_P_GAIN=800)


class XM430W350(Firmware):
    """Model 1020 (emanual.robotis.com/docs/en/dxl/x/xm430-w350/): ALOHA's last joints and Stretch 3's wrist roll."""

    MODES = XM540W270.MODES
    RANGES = {**RANGES, "MAX_VOLTAGE_LIMIT": (95, 160), "MIN_VOLTAGE_LIMIT": (95, 160), "CURRENT_LIMIT": (0, 1193)}
    CURRENT_POSITION_GAINS = {"POSITION_D_GAIN": 4700}  # a comment in stretch_body 0.7.31's wrist_roll.py
    TABLE = x_table(CURRENT, SPARE, MODEL_NUMBER=1020, TEMPERATURE_LIMIT=80, MAX_VOLTAGE_LIMIT=160,
                    MIN_VOLTAGE_LIMIT=95, CURRENT_LIMIT=1193, VELOCITY_LIMIT=200, SHUTDOWN=52, VELOCITY_I_GAIN=1920,
                    VELOCITY_P_GAIN=100, POSITION_D_GAIN=0, POSITION_P_GAIN=800)


class XC430W240(Firmware):
    """Model 1080 (emanual.robotis.com/docs/en/dxl/x/xc430-w240/): Stretch 3's wrist yaw and one of its head's two."""

    RANGES = {**RANGES, "MAX_VOLTAGE_LIMIT": (60, 160), "MIN_VOLTAGE_LIMIT": (60, 160)}
    TABLE = x_table(LOAD, SPARE, MODEL_NUMBER=1080, TEMPERATURE_LIMIT=80, MAX_VOLTAGE_LIMIT=160, MIN_VOLTAGE_LIMIT=60,
                    VELOCITY_LIMIT=306, SHUTDOWN=52, VELOCITY_I_GAIN=1920, VELOCITY_P_GAIN=100, POSITION_D_GAIN=0,
                    POSITION_P_GAIN=700)


XL430_FACTORY = dict(MODEL_NUMBER=1060, TEMPERATURE_LIMIT=72, MAX_VOLTAGE_LIMIT=140, MIN_VOLTAGE_LIMIT=60, VELOCITY_LIMIT=265,
                     SHUTDOWN=52, VELOCITY_I_GAIN=1000, VELOCITY_P_GAIN=100, POSITION_D_GAIN=4000, POSITION_P_GAIN=640)


class XL430W250Full(Firmware):
    """Model 1060 (emanual.robotis.com/docs/en/dxl/x/xl430-w250/): Stretch 3's. The Burger's is `XL430W250`."""

    RANGES = {**RANGES, "MAX_VOLTAGE_LIMIT": (60, 140), "MIN_VOLTAGE_LIMIT": (60, 140)}
    TABLE = x_table(LOAD, SPARE, **XL430_FACTORY)


class XL330M288(XSeries):
    """Model 1200: the Microduck's 15 servos."""

    NOT_MODELLED = X330_INDIRECT
    # Position D Gain 0 is the e-Manual's (assumed: robotd says "the factory D gain is not zero")
    TABLE = x_table(CURRENT, PWM_SLOPE, MODEL_NUMBER=1200, TEMPERATURE_LIMIT=70, MAX_VOLTAGE_LIMIT=70,
                    MIN_VOLTAGE_LIMIT=35, CURRENT_LIMIT=1750, VELOCITY_LIMIT=445, PWM_SLOPE=140, SHUTDOWN=53,
                    VELOCITY_I_GAIN=1600, VELOCITY_P_GAIN=180, POSITION_D_GAIN=0, POSITION_P_GAIN=400)


class XL430W250(XSeries):
    """Model 1060: the Burger's wheels, with what their physics reads and writes."""

    NOT_MODELLED = X430_INDIRECT
    TABLE = x_table(LOAD, **XL430_FACTORY)

    @property
    def goal_velocity(self) -> int:
        """In the physics' direction, 0.229 rpm units."""
        return self.sign * self.value("GOAL_VELOCITY")

    def sense(self, position: int, velocity: int, load: int, voltage: int, temperature: int) -> None:
        """From the physics, in its direction: pulses over turns, 0.229 rpm, 0.1 % of stall, 0.1 V and °C."""
        s = self.sign
        self.set("PRESENT_LOAD", s * load)
        self.set("PRESENT_VELOCITY", s * velocity)
        self.set("PRESENT_POSITION", s * position)
        self.supply(voltage)
        self.set("PRESENT_TEMPERATURE", temperature)
