"""The DYNAMIXEL X series as register files: the two models RTB's robots carry, built from one control table, and
the firmware's rules they share. Each model is a
`Device` on rtb/kits/dynamixel.py's bus, which holds the codec, the instructions and the bus's time. This text is the
one place for what the models do as built; the design's documents point here.

**The X series** (`XSeries`): one control table (`X_SERIES`, the e-Manual's, the items every model here has) with each
model's own items and factory values (`x_table`), and the firmware's rules every model shares:
- **Velocity Limit (44):** a write of Goal Velocity (104) with |goal| beyond the limit is refused with Data Limit error
  6, and the old goal stays. In a SYNC WRITE the refusal is invisible: a broadcast gets
  no status.
- **Goal PWM (100) at power-up is the servo's PWM Limit (36)** (assumed: the e-Manual lists no default and gives the
  range ±PWM Limit; a change of Operating Mode resets it to the limit, the OpenCR note §6), and Goal Current (102),
  where the model has it, its Current Limit (38) (assumed, by the same reading).
- **The supply** (`supply`, where the physics writes Present Input Voltage, 144): outside the Min and Max Voltage
  Limits (34, 32) with the Input Voltage bit (0) in Shutdown (63), the Input Voltage Error latches in Hardware Error
  Status (70) and the torque goes off, held off (a Torque Enable write is answered, with the alert, and changes nothing;
  assumed) until a REBOOT or power-up (stated: the e-Manual's Shutdown). Outside the mask nothing happens, Hardware
  Error Status included. The e-Manual's text sets the bit
  whatever the mask (both research notes), but the maker's code says otherwise: `robotd` writes Shutdown 52 to a
  factory-fresh XL330 and reboots it, a reboot it says "exists to clear" the servo's hardware-error alert, and logs an
  error if the servo still reports one afterwards (`duck-control/src/bus.rs:348-371`); its vet book reads the latched
  alerts every 10 s ("a latch holds until a reboot", `robotd/src/main.rs:4031`) and counts the trips between reads
  (`robotd/src/vetbook.rs:567-571`). Every beta runs its 7.4 V pack above the XL330's 7.0 V Max Voltage Limit, so a
  bit set outside the mask would log that error at every swap and keep an alert on every servo; the code wins.
- **Multi-turn**: the firmware takes Present Position afresh from its absolute encoder, within one turn, at every
  power-up and REBOOT (stated: the e-Manual and the protocol page). `turn_resets` counts them, and the physics' half of
  a model rebases its turn count when it changes (rtb/kits/xl430.py's `XL430.sense`).

**The models**, each the e-Manual's control table and factory values. ROBOTIS's code
(Dynamixel2Arduino 0.6.2's `actuator.h`, DynamixelSDK 4.0.3's `dynamixel.model` and tables) confirms the model numbers
and the layouts, which tests/test_dynamixel.py checks against both; **no code source confirms the XL330-M288's factory
values** (PR X1 added it). They rest on the e-Manual alone, as the two notes read it, but for its ID 1, Baud Rate 1
(57,600) and Return Delay 250, which `robotd`'s handling of a factory-fresh servo confirms
(`duck-control/src/bus.rs:162-163, 272-274`), and its Shutdown, which `robotd`'s code implies holds the Input Voltage
bit (above). Firmware Version 46 on both (assumed; FAST SYNC READ needs v46 on the X330s). v52 and v53 are both in the
field on the X330s, and nothing found settles which ships now.
- `XL330M288` (1200, the Microduck's): Present Current (126) in 1 mA, Goal Current (102) and Current Limit (38); PWM
  Slope (62); at firmware 46 the X330s' 20 indirect entries (168-227; 28 from V53, the e-Manual). Its supply as the
  e-Manual says, but for the 4 November
  exception (**The supply**, above): rated 3.7-6.0 V, Min and Max Voltage Limits 3.5 and 7.0 V, Shutdown 53 with the
  Input Voltage bit in it. Its Position D Gain is the e-Manual's 0 (assumed).
- `XL430W250` (1060): Present Load (126) in 0.1 %, no Goal Current or Current Limit.
- **The XL430-W250-T** (`XL430W250`, the Burger's wheels) also carries what its physics reads and writes:
  - **Drive Mode (10), bit 0 reverses the direction** (stated): goals, present position, velocity and load are
    sign-flipped between the register file and the physics, which reads and writes the physics' frame through the
    properties and `sense`.
  - **What the physics reads** (its properties): `torque`, `mode`, `drive_mode`, `goal_velocity`,
    `profile_acceleration`, `velocity_gains`, `pwm_limit`, `goal_pwm`, `velocity_limit` and `turn_resets`; **what it
    writes** (`sense`): present position (multi-turn in velocity mode), velocity, load, input voltage and temperature,
    in register units. The servo's own dynamics (its profile, PI loop and motor) are the kit's (§6.2), not this
    module's.
  The XL330-M288's physics half is rtb/kits/xl330.py's (PR D2).

Not modelled (each a gap, not a claim): the indirect addresses and data (they raise), Shadow (Secondary) ID, Bus
Watchdog's timeout, Hardware Error Status's other causes (overload, overheating, electrical shock, encoder), Realtime
Tick, the Moving and Moving Status registers, Present PWM and the trajectories (they read 0), Homing Offset's effect
(the XL330's Present PWM and Homing Offset are its physics half's, rtb/kits/xl330.py, PR D2), what changing
Operating Mode resets, and every value's range check but Goal Velocity's limit.

**Servo model assumptions**
6. Goal PWM starts at the servo's own PWM Limit and is among what the physics reads: the OpenCR note has both capping
   velocity mode's PWM (the design's §2.1 list names only PWM Limit).
7. Bus Watchdog is the e-Manual's 1 byte, not Dynamixel2Arduino's 2: the servo's table is the e-Manual's, the firmware
   never touches the item, and tests/test_dynamixel.py declares the difference.
8. Firmware version 46 and Model Information 0: not stated; only PING's answer carries the first, and nothing reads it.

**Register behavior**
10. One table for the series, each model its own items and values, the XL430's T2's to the item: **The X series**
    and **The models**, above.
14. The input-voltage rule after `robotd`'s code, the only cause of Hardware Error Status modelled: **The supply**,
    above.
"""

from __future__ import annotations

from dataclasses import replace

from .dynamixel import DATA_LIMIT, R, RW, Device, Item

INPUT_VOLTAGE_ERROR = 0x01  # Hardware Error Status's bit, and Shutdown's
PULSES_PER_REV = 4096  # Present Position's pulses a turn, every model here


# --------------------------------------------------------------------------------------------------- the X series
PER_MODEL = None  # an initial value each model gives (`x_table`)
X_SERIES = (  # the e-Manual's items every model here has, with the factory values they share
    Item("MODEL_NUMBER", 0, 2, R, PER_MODEL),
    Item("MODEL_INFORMATION", 2, 4, R),  # not stated: 0
    Item("FIRMWARE_VERSION", 6, 1, R, 46),  # not stated; RTB's assumption (only PING's answer carries it)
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
    Item("GOAL_PWM", 100, 2, RW, 0, signed=True),  # at power-up the PWM Limit (`XSeries.power_up`; assumed)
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
CURRENT = (  # the X330s': Present Current at 126, 1 mA
    Item("CURRENT_LIMIT", 38, 2, RW, PER_MODEL),
    Item("GOAL_CURRENT", 102, 2, RW, 0, signed=True),  # at power-up the Current Limit (`XSeries.power_up`; assumed)
    Item("PRESENT_CURRENT", 126, 2, R, 0, signed=True),
)
LOAD = (Item("PRESENT_LOAD", 126, 2, R, 0, signed=True),)  # the 430s': Present Load at 126, 0.1 %
PWM_SLOPE = (Item("PWM_SLOPE", 62, 1, RW, PER_MODEL),)  # the X330s'
X430_INDIRECT = ((168, 252, "Indirect Address and Data 1-28"), (578, 662, "Indirect Address and Data 29-56"))
X330_INDIRECT = ((168, 228, "Indirect Address and Data 1-20"),)  # firmware before V53 (the e-Manual)


def x_table(*groups: tuple[Item, ...], **factory: int) -> tuple[Item, ...]:
    """One model's control table: `X_SERIES` with its own `groups` of items, in address order, and its factory values
    by item name, which must give every value `PER_MODEL` leaves to it and name no item it does not have."""
    items = sorted((*X_SERIES, *(item for group in groups for item in group)), key=lambda item: item.addr)
    unknown = factory.keys() - {item.name for item in items}
    missing = {item.name for item in items if item.initial is PER_MODEL} - factory.keys()
    if unknown or missing:
        raise ValueError(f"a model's factory values: {sorted(unknown)} are not its items, {sorted(missing)} missing")
    return tuple(replace(item, initial=factory[item.name]) if item.name in factory else item for item in items)


class XSeries(Device):
    """The X series' firmware rules, which every model here shares (the module's text): the Velocity Limit, Goal PWM
    and Goal Current at power-up, and the supply's shutdown."""

    turn_resets = 0  # power-ups and REBOOTs so far: the physics rebases its turns at each change

    def power_up(self) -> None:
        """Every RAM item to its initial value, Goal PWM to the servo's own PWM Limit and Goal Current to its Current
        Limit (assumed: the e-Manual lists no default for either and gives each range as ± the limit); the encoder
        read afresh, within one turn."""
        super().power_up()
        self.set("GOAL_PWM", self.value("PWM_LIMIT"))
        if "GOAL_CURRENT" in self.ITEMS:
            self.set("GOAL_CURRENT", self.value("CURRENT_LIMIT"))
        self.turn_resets += 1

    def refuse(self, items: list[Item]) -> int:
        """The Velocity Limit's refusal. After a shutdown the torque stays off, whatever the write (until a REBOOT or
        power-up: the e-Manual; that the write is answered, with only the alert, is assumed), held here, inside the
        write's group, so the other side of the tables never sees it on."""
        if self.value("HARDWARE_ERROR_STATUS"):
            self.set("TORQUE_ENABLE", 0)
        if self.ITEMS["GOAL_VELOCITY"] in items and abs(self.value("GOAL_VELOCITY")) > self.value("VELOCITY_LIMIT"):
            return DATA_LIMIT
        return 0

    def supply(self, volts: int) -> None:
        """Present Input Voltage (0.1 V units) as the physics reads the supply. Outside the voltage limits with the
        Input Voltage bit in Shutdown, the error latches and the torque goes off; outside the mask nothing happens
        (the module's text)."""
        self.set("PRESENT_INPUT_VOLTAGE", volts)
        inside = self.value("MIN_VOLTAGE_LIMIT") <= volts <= self.value("MAX_VOLTAGE_LIMIT")
        if not inside and self.value("SHUTDOWN") & INPUT_VOLTAGE_ERROR:
            self.set("HARDWARE_ERROR_STATUS", self.value("HARDWARE_ERROR_STATUS") | INPUT_VOLTAGE_ERROR)
            self.set("TORQUE_ENABLE", 0)


class XL330M288(XSeries):
    """The XL330-M288-T, model 1200: the Microduck's 15 servos."""

    NOT_MODELLED = X330_INDIRECT
    # the e-Manual's factory values; Position D Gain 0 against robotd's "the factory D gain is not zero" (assumed)
    TABLE = x_table(CURRENT, PWM_SLOPE, MODEL_NUMBER=1200, TEMPERATURE_LIMIT=70, MAX_VOLTAGE_LIMIT=70,
                    MIN_VOLTAGE_LIMIT=35, CURRENT_LIMIT=1750, VELOCITY_LIMIT=445, PWM_SLOPE=140, SHUTDOWN=53,
                    VELOCITY_I_GAIN=1600, VELOCITY_P_GAIN=180, POSITION_D_GAIN=0, POSITION_P_GAIN=400)


class XL430W250(XSeries):
    """The XL430-W250-T, model 1060 (the e-Manual's control table and factory values, from the OpenCR note): the
    Burger's wheels, with what their physics reads and writes."""

    PULSES_PER_REV = PULSES_PER_REV
    RPM_PER_UNIT = 0.229  # Goal and Present Velocity, and Velocity Limit
    NOT_MODELLED = X430_INDIRECT
    TABLE = x_table(LOAD, MODEL_NUMBER=1060, TEMPERATURE_LIMIT=72, MAX_VOLTAGE_LIMIT=140, MIN_VOLTAGE_LIMIT=60,
                    VELOCITY_LIMIT=265, SHUTDOWN=52, VELOCITY_I_GAIN=1000, VELOCITY_P_GAIN=100, POSITION_D_GAIN=4000,
                    POSITION_P_GAIN=640)

    # ------------------------------------------------------------------------- what the physics reads and writes
    @property
    def sign(self) -> int:
        """-1 in reverse Drive Mode (bit 0), else 1: register = sign × physics."""
        return -1 if self.value("DRIVE_MODE") & 1 else 1

    @property
    def mode(self) -> int:
        return self.value("OPERATING_MODE")

    @property
    def drive_mode(self) -> int:
        return self.value("DRIVE_MODE")

    @property
    def goal_velocity(self) -> int:
        """Goal Velocity in the physics' direction, 0.229 rpm units."""
        return self.sign * self.value("GOAL_VELOCITY")

    @property
    def profile_acceleration(self) -> int:
        return self.value("PROFILE_ACCELERATION")

    @property
    def velocity_gains(self) -> tuple[int, int]:
        """(P, I) as the registers hold them: KVP = P / 128, KVI = I / 65,536."""
        return self.value("VELOCITY_P_GAIN"), self.value("VELOCITY_I_GAIN")

    @property
    def pwm_limit(self) -> int:
        return self.value("PWM_LIMIT")

    @property
    def goal_pwm(self) -> int:
        return self.value("GOAL_PWM")

    @property
    def velocity_limit(self) -> int:
        return self.value("VELOCITY_LIMIT")

    def sense(self, position: int, velocity: int, load: int, voltage: int, temperature: int) -> None:
        """The physics' reading, in register units and the physics' direction: position in pulses (multi-turn),
        velocity in 0.229 rpm, load in 0.1 % of stall, input voltage in 0.1 V, temperature in °C."""
        s = self.sign
        self.set("PRESENT_LOAD", s * load)
        self.set("PRESENT_VELOCITY", s * velocity)
        self.set("PRESENT_POSITION", s * position)
        self.supply(voltage)
        self.set("PRESENT_TEMPERATURE", temperature)
