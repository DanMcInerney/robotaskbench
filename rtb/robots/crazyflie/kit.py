"""Bitcraze Crazyflie 2.1+ with the Flow deck v2, the Multi-ranger deck and the WiFi camera deck, flown by its own
firmware through cflib's own commands.

**The firmware is the drone's.** Bitcraze's crazyflie-firmware, release 2026.08, runs unmodified in the loop as a
native program (rtb/robots/crazyflie/firmware.py), so its
estimator, controllers, commanders, supervisor, deck drivers, parameters and log are the real ones, but for one change
of RTB's (below, "A drone left without setpoints hovers"). RTB gives it what lies below the STM32's peripherals: the
chips' readings of the physics each 1 ms tick, the motors and propellers that the PWM it drives turns into thrust, the
battery, and the radio (rtb/robots/crazyflie/drone.py composes them; rtb/robots/crazyflie/plant.py holds the body, the
motors, the battery and the readings, rtb/robots/crazyflie/sensing.py the sensors' physical models). The world steps
MuJoCo every 1 ms (`every_step`), one firmware tick each, on the clock owner (rtb/hosts/clock.py): the drone is a tick
participant alone on its clock (rtb/robots/crazyflie/drone.py says how), from power-on.

**Every driver reaches the firmware as cflib does**, as CRTP packets over the world's Crazyradio
(rtb/robots/crazyflie/radio.py), one ESB transaction a tick. Who drives it is the kit's `drive` (a `Drive`, set at
`bind` from the plant's `link` and `replay_of`, and written to the result as `plant.host.link`):
- **References, the bridge and the MCP tools** (`WORLD`) go through RTB's own CRTP client
  (rtb/robots/crazyflie/crtp.py): each command of the sheet is the packet its cflib call sends, and `state` is what the
  log blocks that client set up at boot bring down (`LOG_BLOCKS`), in the firmware's own encoding and at its own times,
  as `cf.log` would receive them. `param` is the last parameter answer the drone sent back.
- **A solver's own cflib over the wire** (`WIRE`: rtb/robots/crazyflie/wire.py, `self.link`): its datagrams are the
  radio's uplink and the drone's packets go back to it, every simulated ms paced to the wall clock (`pace`, by the clock
  owner). Its link opens at its first datagram, and a datagram from a new socket opens a new one, as a new cflib link
  is. The world's client sends nothing in the episode (a Crazyradio serves one host): the kit takes no commands and
  reports no state.
- **`rtb dev replay` of a wire run** (`REPLAY`: `self.replay_of`): the run's fw.log, the firmware fed its logged GO records
  (`FirmwareReplay`), checking the readings too on the platform it ran on.

**Boot.** The drone is switched on at the end of the plant's reset and runs T_BOOT_S at rest on its motor mounts, the
world's clock stopped, before the episode's 0, polled by RTB's client from power-on: by then it has told the nRF51 it
is ready, passed its self-test with both decks found, started its stabilizer loop and says it can fly (`sys.canfly`),
and RTB's client has its log blocks running. Every run checks that through RTB's client (`_check_ready`): a drone
that faulted or is not ready fails the episode loudly (`NotReady`), over the wire too. Over the wire RTB's client then
leaves the drone as a fresh connection finds it (`_hand_over`): it resets logging, as cflib does first on connecting,
waits HAND_OVER_S for the reply and closes its link, having set no parameter; the episode's 0 is then T_BOOT_S +
HAND_OVER_S after switch-on. What that leaves different from a drone no client polled while it booted: its boot
console went to RTB's client, where such a drone holds it for its first client (CRTP's 200-packet queue, crtp.c), and
its radio link counts as connected for a second after the episode's 0 (radiolink.c). The firmware's own record
(fw.log, fw-report.json) is saved with the episode's.

**Its owner's settings.** The drone's EEPROM holds what its owner saved after fitting the camera deck: the height
loop's base thrust raised to what it hovers on (rtb/robots/crazyflie/firmware.py's `SAVED_PARAMS`), which the firmware
loads at boot.

**The camera** is the WiFi camera deck's, announced by Bitcraze in November 2026 and on sale in early 2027: its
published figures on the sheet (`CAMERA_*`), its 5 g on the body (rtb/robots/crazyflie/plant.py), and its picture drawn
by MuJoCo's renderer as for every kit. The deck's own chips, an STM32 deck controller and a Qualcomm
QCC748M, are not emulated: its pictures go straight from the deck to the client over WiFi, never through the Crazyflie's
firmware, so the firmware here finds two decks, not three. Its stream's protocol is not published yet, so the drone's
radio (rtb/robots/crazyflie/wire.py) carries no pictures: RTB's tools and the bridge serve them, and a sealed run has
RTB's own stream in the deck's place (a stated deviation: rtb/robots/crazyflie/stream.py), in every case that does not
turn it off (`camera_stream: false`) or switch the camera off (`camera: false`),
which replaced the stream "in versus only" he accepted on 21 November. Over the
wire, in a run that draws the camera, the kit opens the stream at the drone's address at its start and puts each picture
the video link delivers on it as the firmware ticks (`_show`).

**The launcher deck** (robot option `launcher: true`; no shipped case takes it): a CO2 BB launcher its owner built on
Bitcraze's prototyping deck, a stated exception to "real products only". The drone then carries its 5 g (rtb/robots/crazyflie/plant.py), runs the firmware's
second build, Bitcraze's with the deck's out-of-tree driver (crazyflie.build.LAUNCHER; firmware/crazyflie/launcher/),
whose parameter `launcher.fire` fires one shot and whose log variables `launcher.ready`, `launcher.chambered` and
`launcher.shots` RTB's client logs in one more block, and its owner has saved the base thrust for the new weight
(`SAVED_PARAMS_LAUNCHER`). The mechanism is rtb/robots/crazyflie/launcher.py's; each trip of its hammer is a shot the
plant fires (`fired`: the pellet from the barrel's mouth along the barrel, with the drone's own velocity, and the recoil
back along the barrel's line; rtb/mujoco/pellets.py). Its sheet is `LAUNCHER_SHEET` (`sheet_with`), which tells an agent
of it in a game's words, a blaster that launches pellets; this module's
own words are the mechanism's. Without the option the drone is exactly as before: the first build, its tables, its log
blocks, its mass and its sheet.

**A battery that does not run down** (robot option `battery: endless`; no shipped case takes it; `battery: real`, or
no option, is the battery as it is): NOT the real robot, a stated deviation for a harness that keeps one drone in one
world over several tasks, longer than a 250 mAh battery flies (multi-task stays). The plant's battery then uses no charge (rtb/robots/crazyflie/plant.py's `Battery`, `endless`): `pm.vbat` stays
a full battery's, sagging under the motors' current as a full one does, so the firmware never reads it low. Nothing else
changes. (The supervisor's lock of a drone left without setpoints is also disabled in RTB's firmware build: below.) The sheet says so to an agent
(`sheet_with`), and the result's `plant.battery` reads "endless". The alternative that keeps the battery real within a
task is a fresh one between tasks, the hot swap `Drone.resupply` already makes for a supply pad. Without the option the
drone, its sheet and its result are exactly as before.

**A drone left without setpoints hovers**: NOT the real robot, a stated deviation in every run because the lock interferes with testing. In 2026.08 a low-level setpoint not renewed for 2 s stops the
motors and locks the supervisor until a reboot (supervisor.c's commander watchdog), which RTB's tools do not have. RTB's
build renews such a setpoint in the firmware itself while the drone is flying (firmware/crazyflie/deviation/hover.c,
around Bitcraze's own commander.c, whose `commanderGetSetpoint` it renames). A setpoint that asked for flight becomes a
hover where the drone is, as `send_hover_setpoint(0, 0, 0, z)` would give, at the height it held if it held one, else
at the height the drone is at. A stop, or close_link's zeros, stays a stop, with no lock. The level-out from 0.5 s to
2 s is Bitcraze's, unchanged, as are the planner's setpoints, which never go stale. The sheet's notes tell an agent.

Sources (each cited in the sheet): Bitcraze's product pages for the 2.1+, the Flow deck v2 and the Multi-ranger deck
and its blog post "Go with the Flow" (2023); cflib 0.1.34's `commander.py`, `high_level_commander.py`, `param.py`,
`supervisor.py` and `motion_commander.py`; the firmware's 2026.08 source (`supervisor.c`,
`supervisor_state_machine.c`, `commander.c`, `crtp_commander_generic.c`, `crtp_commander_rpyt.c`,
`crtp_commander_high_level.c`, `crtp_supervisor.c`, `planner.c`, `zranger2.c`, `multiranger.c`, `pm_stm32f4.c`,
`estimator_kalman.c`, the platform defaults); ST's VL53L1X and Bosch's BMI088 figures.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import math
import struct
from collections import deque
from enum import StrEnum

import numpy as np

from rtb.core.clock import LAG_FLAG_S
from rtb.hosts import FROM_LOG
from rtb.hosts.clock import ClockGroup
from rtb.kits.base import KitAdapter, refuse, rounded
from rtb.kits.pilot import Arrived, Land, Rotate, Speed, ToPoints
from rtb.kits.pilot import Pilot as _Pilot
from rtb.kits.sheet import Arg, Camera, Command, Pace, Sensor, Sheet, StateField
from rtb.kits.surfaces import floors_of
from rtb.kits.wire import camera_stream
from rtb.moves import no_move
from rtb.mujoco.assets import attach, copy_options

from .build import BUILD, toc
from .crtp import LOG, PARAM, PARAM_RONLY, RESET, Asked, Client, param_format
from .drone import STEP_NS, Drone
from .firmware import (
    RUNNING,
    SAVED_PARAMS,
    SAVED_PARAMS_LAUNCHER,
    SAVED_PARAMS_MARKED,
    T_BOOT_S,
    VL53_FLOW,
    VL53_NAMES,
    VL53_VALID,
    Board,
    FirmwareReplay,
    Fit,
)
from .launcher import BB_DRAG_PER_M, BB_MASS_KG, CHILL_C, MUZZLE_SPEED, ROUNDS, TURN_S, WARM_TAU_S, Trip
from .plant import (
    BALANCED,
    CAMERA_LENS,
    DT,
    HALF_HEIGHT,
    MARKER_AT,
    MARKER_DIAMETER,
    MASS_LAUNCHER,
    MASS_MARKER,
    MULTI,
    MUZZLE,
    PHYSICS_CALIBRATED,
    RADIUS,
    Individual,
    Readout,
    Truth,
    crazyflie_spec,
    ground_factor,
    rotor_drag,
    truth_of,
)
from .sensing import G, Rangers
from .stream import STREAMED, Stream
from .wire import CAMERA_STREAM

# supervisor.info bits (supervisor.c's updateLogData)
BIT_CAN_BE_ARMED, BIT_ARMED, BIT_AUTO_ARMED, BIT_CAN_FLY, BIT_FLYING = 0x1, 0x2, 0x4, 0x8, 0x10
BIT_TUMBLED, BIT_LOCKED, BIT_CRASHED = 0x20, 0x40, 0x80
BIT_HL_ACTIVE, BIT_HL_FINISHED, BIT_HL_DISABLED, BIT_DECK_FAULT = 0x100, 0x200, 0x400, 0x800
# The log blocks RTB's client sets up at boot, as cflib's LogConfig would (period in ms, a multiple of 10; at most 26
# bytes of data and 9 variables each): the sheet's state, 195 packets a second of the 1000 the radio's polling
# carries.
LOG_BLOCKS = (
    (20, ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z", "stateEstimate.vx", "stateEstimate.vy",
          "stateEstimate.vz")),
    (20, ("stateEstimate.roll", "stateEstimate.pitch", "stateEstimate.yaw", "range.zrange", "motion.squal")),
    (20, ("acc.x", "acc.y", "acc.z", "gyro.x", "gyro.y", "gyro.z")),
    (40, ("baro.asl",)),
    (100, ("range.front", "range.back", "range.left", "range.right", "range.up")),
    (100, ("pm.vbat", "pm.state", "pm.batteryLevel", "supervisor.info", "sys.canfly", "sys.isFlying", "sys.isTumbled")),
)
STATE = tuple(name for _, names in LOG_BLOCKS for name in names)
# With the launcher deck, one block more: its driver's three log variables (firmware/crazyflie/launcher/)
LAUNCHER_BLOCK = (100, ("launcher.ready", "launcher.chambered", "launcher.shots"))
LAUNCHER_STATE = STATE + LAUNCHER_BLOCK[1]
RANGERS = ("front", "back", "left", "right", "up")  # the Multi-ranger's, as the run's record has them
ON_ITS_LINK = ("the Crazyflie is flown over its own link here: send cflib's commands to it (udp://ROBOT_HOST:19850), "
               "not RTB's")
# Over the wire, after the boot's check: RTB's client resets logging and waits this long for the reply before it closes
# its link (`Kit._hand_over`). The reply came 2 ms after the reset was queued in each of 8 wire-mode boots of w01
# (seeds 0-7; 3 November), behind the rows already queued, of which there were none: the log blocks' 195 packets a
# second leave the radio's 1000 mostly free. A fixed span keeps the boot the same length in every run and its replay,
# and 0.1 s leaves room for a fuller queue.
HAND_OVER_S = 0.1

# The WiFi camera deck (Bitcraze's announcement, November 2026, V): a Novatek NT99141 at 1280 x 720 up to 30 fps or
# 640 x 360 up to 60 fps, about 115 degrees across the diagonal, MJPEG over WiFi. RTB draws the 640 x 360 mode, the
# cheaper to render, at the case's rate, or under the case's look calibrated at that mode's 60 (`CAMERA_REAL_HZ`). Its vertical field is the diagonal's at 16:9 with no distortion (75.2
# degrees; 107.7 across), and a frame arrives 0.1 s old with no capture time, as an MJPEG stream's does: both RTB's.
CAMERA_W, CAMERA_H, CAMERA_DIAG_DEG = 640, 360, 115.0
CAMERA_FOVY = math.degrees(2.0 * math.atan(math.tan(math.radians(CAMERA_DIAG_DEG / 2.0)) * CAMERA_H
                                           / math.hypot(CAMERA_W, CAMERA_H)))
CAMERA_LATENCY_S = 0.1
CAMERA_REAL_HZ = 60.0  # the deck's most at 640 x 360, which a case's look calibrated draws; what its WiFi carries is unmeasured
CAMERA_URL = "https://www.bitcraze.io/2026/11/coming-soon-the-crazyflie-wifi-camera-deck/"

# The argument limits below are RTB's own, but for those that keep a value packable as cflib packs it (the legacy
# thrust's uint16, the full state's int16 thousandths): cflib checks none of them (its commander raises only for a
# thrust out of range, its high-level commander saturates a spiral), and the firmware clamps by its own limits.
_m = dict(unit="m/s", lo=-5.0, hi=5.0, clamp=True)
_deg = dict(unit="deg", lo=-90.0, hi=90.0, clamp=True)
_yawrate = Arg("yawrate", unit="deg/s", lo=-720.0, hi=720.0, clamp=True, doc="counter-clockwise positive")
_dur = Arg("duration_s", unit="s", lo=0.1, hi=120.0)
_h = Arg("absolute_height_m", unit="m", lo=0.0, hi=10.0, doc="height in the estimate's frame (above the floor below it)")
_yaw_rad = Arg("yaw", unit="rad", lo=-100.0, hi=100.0, default=0.0,
               doc="absolute heading in the estimate's frame; the planner turns the short way")
_keep = Arg("keep_yaw", type="bool", default=False, doc="cflib's yaw=None: keep the current heading")
_packed = dict(lo=-32.0, hi=32.0)  # the full state's int16 thousandths
# What set_param does, for both prompts; only where its answer shows differs (RTB's observe, or cflib's own callback).
_SET_PARAM_RULES = ("kalman.resetEstimation = 1 restarts the filter, in flight too: the origin and the heading are "
                    "where the drone is then, and the firmware clears the parameter. As cflib does, a name the drone's "
                    "table lacks, a read-only parameter and a value its type cannot hold are refused, and nothing is "
                    "sent.")


def _full(name: str, unit: str, doc: str = "") -> Arg:
    return Arg(name, unit=unit, doc=doc, **_packed)


SHEET = Sheet(
    id="crazyflie",
    # Its reference's time over a way (rtb/core/estimate.py): least squares over the 287 Go, Dock and Find tasks
    # recorded for it in tests/baselines/ on 27 November 2026 whose ways the case's people keep clear of, and the
    # `margin` that puts the estimate over every one of them with a tenth to spare. A `find_s` under nothing is what
    # the fit takes back of the reference's wait for a thing that is a mover, counted in full (`estimate._wait_s`).
    # `start_s` holds the take-off and `dock_s` the landing; its descent to a Find's thing is its pilot's own
    # (`Pilot.VZ_MAX`). `python -m rtb dev pace --robot crazyflie` gives these numbers again from the baselines in the
    # tree, and how they stand.
    pace=Pace(start_s=5.26, speed_mps=0.928, dock_s=6.25, leg_s=1.42, find_s=-1.44, margin=1.38),
    product="Crazyflie 2.1+",
    maker="Bitcraze",
    category="nano quadcopter with a Flow deck, a Multi-ranger and the WiFi camera deck",
    price="Crazyflie 2.1+ $240, Flow deck v2 $55, Multi-ranger deck $95 at Bitcraze's store; the STEM ranging bundle "
          "(2.1+ and both decks) $410 (V, the earlier research helper's read of the store on 23 Oct 2026; the store "
          "answered 429 when this kit's author tried to read it again); the WiFi camera deck has no price yet (V, "
          "Bitcraze's announcement, November 2026)",
    sold="The drone and its Flow deck and Multi-ranger are in production and on sale at Bitcraze's store (V, same "
         "read). The WiFi camera deck is announced, not sold: Bitcraze's post of November 2026 says it reaches its "
         "store early in 2027 (V). The AI-deck, Bitcraze's other camera, is not part of this kit",
    interface="cflib, Bitcraze's Python library (GPL-2.0-or-later; V, the file headers), over a Crazyradio PA (2.4 GHz) "
              "or USB, as CRTP packets to the firmware (GPL-3.0; V); local, no cloud. The drone runs Bitcraze's own "
              "firmware, release 2026.08, unmodified but for one change of RTB's: a setpoint left 2 s old makes it "
              "hover, where the real one locks (the notes). Each command below is the CRTP packet one cflib call "
              "sends, named after its method: cf.high_level_commander.takeoff is `takeoff`, "
              "cf.commander.send_hover_setpoint is `send_hover_setpoint`, cf.param.set_value is `set_param`, "
              "cf.supervisor.send_arming_request is `send_arming_request`. The state below is what cf.log streams "
              "from log blocks set up at switch-on (log variables, by their own names and types, at the blocks' "
              "rates)",
    body="Takeoff weight 29 g (V) plus 1.6 g for the Flow deck v2, 2.3 g for the Multi-ranger and 5 g for the WiFi "
         "camera deck (V): 37.9 g. "
         "92 x 92 x 29 mm motor to motor (V), four brushed motors on 45 mm propellers (not on the product page: "
         "RTB's assumption), 7 minutes of flight with the stock battery (V; less with both decks), 15 g payload (V). "
         "The firmware caps each motor at 0.12 N of thrust in its model of them (V), so about 1.3 times the weight in "
         "all with the three decks; it limits roll and pitch to 20 degrees by default (V). No obstacle avoidance: the "
         "Multi-ranger gives data only (V)",
    pose="None in the house's frame. `stateEstimate.x, y, z` (m) and `.vx, .vy, .vz` (m/s) come from the firmware's "
         "Kalman filter in a frame fixed where the filter was last reset (switch-on, or `kalman.resetEstimation`): x "
         "is forward at switch-on, y left, `.yaw` (degrees) counter-clockwise from that heading. Nothing in the drone "
         "knows where it is: position is the Flow deck's velocity integrated, so it drifts, and yaw is the gyro "
         "integrated, so it drifts too. Bitcraze names what makes the flow sensor lose its footing: a floor of one "
         "plain colour, a black or shiny floor, poor light, flying too high, its own shadow, yawing, and (the lens "
         "being out of focus) the last few centimetres above the floor. Then the estimate drifts faster or diverges, "
         "and nothing tells the drone: `motion.squal` is the only hint. z is the height above whatever lies below (the "
         "ToF), not above the floor: a counter, a person's head or the side of a door frame in the ToF's 27 degree "
         "view makes it jump, and the filter's vertical speed with it. After a knock or a tumble the estimate can stay "
         "wrong until `kalman.resetEstimation`",
    capabilities=frozenset({"base.flight"}),
    commands=(
        # ---- the high-level commander: cf.high_level_commander (no streaming needed; no watchdog)
        Command("takeoff", "action", (_h, _dur, _yaw_rad, _keep),
                "high_level_commander.takeoff: straight up from where it is to an absolute height in the "
                "estimate's frame, over a duration. The firmware takes a take-off only while its planner is idle "
                "(motors off); otherwise it drops the command and replies nothing."),
        Command("land", "action", (_h, _dur, _yaw_rad, _keep),
                "high_level_commander.land: straight down from where it is to an absolute height over a duration, "
                "then the planner goes idle and the motors stop. Land to 0.0."),
        Command("go_to", "move",
                (Arg("x", unit="m", lo=-100.0, hi=100.0), Arg("y", unit="m", lo=-100.0, hi=100.0),
                 Arg("z", unit="m", lo=-100.0, hi=100.0), Arg("yaw", unit="rad", lo=-100.0, hi=100.0),
                 _dur,
                 Arg("relative", type="bool", default=False,
                     doc="true: offsets (and a yaw offset) from the planner's current setpoint, in the estimate's "
                         "axes, not the body's"),
                 Arg("linear", type="bool", default=False, doc="a straight line at constant speed, not a smooth "
                                                                 "7th-order polynomial")),
                "high_level_commander.go_to: fly to a position and heading in the estimate's frame over a duration, "
                "then hover there. It starts from where the planner's last setpoint was, with its speed. No streaming "
                "is needed."),
        Command("spiral", "move",
                (Arg("angle", unit="rad", lo=-2 * math.pi, hi=2 * math.pi, clamp=True,
                     doc="how far round; cflib saturates it at 2 pi"),
                 Arg("r0", unit="m", lo=0.0, hi=10.0, clamp=True, doc="the radius at the start"),
                 Arg("rF", unit="m", lo=0.0, hi=10.0, clamp=True, doc="the radius at the end"),
                 Arg("ascent", unit="m", lo=-10.0, hi=10.0, doc="height gained (negative: lost)"),
                 _dur,
                 Arg("sideways", type="bool", default=False, doc="spiral sideways instead of nose first"),
                 Arg("clockwise", type="bool", default=False)),
                "high_level_commander.spiral: a spiral or arc from where the planner's setpoint is, approximated by "
                "splines of at most 90 degrees each, then hover at its end."),
        Command("hl_stop", "system", (),
                "high_level_commander.stop: the planner stops feeding setpoints; with nothing else in force the "
                "motors stop and it falls."),
        # ---- the streaming setpoints: cf.commander (send at least every 0.5 s; see the notes)
        Command("send_hover_setpoint", "velocity",
                (Arg("vx", doc="forward", **_m), Arg("vy", doc="left", **_m), _yawrate,
                 Arg("zdistance", unit="m", lo=0.0, hi=10.0, doc="height to hold, in the estimate's frame")),
                "commander.send_hover_setpoint: body-frame velocity, yaw rate and a height to hold. A low-level "
                "setpoint stops the high-level planner and must be renewed (see the notes)."),
        Command("send_velocity_world_setpoint", "velocity",
                (Arg("vx", doc="estimate's x", **_m), Arg("vy", doc="estimate's y", **_m),
                 Arg("vz", unit="m/s", lo=-12.0, hi=12.0, clamp=True, doc="up"), _yawrate),
                "commander.send_velocity_world_setpoint: velocity in the estimate's axes and a yaw rate."),
        Command("send_position_setpoint", "move",
                (Arg("x", unit="m", lo=-100.0, hi=100.0), Arg("y", unit="m", lo=-100.0, hi=100.0),
                 Arg("z", unit="m", lo=0.0, hi=10.0),
                 Arg("yaw", unit="deg", lo=-3600.0, hi=3600.0, doc="absolute, counter-clockwise positive")),
                "commander.send_position_setpoint: hold a position and heading in the estimate's frame, renewed "
                "like any streaming setpoint."),
        Command("send_zdistance_setpoint", "velocity",
                (Arg("roll", doc="right side down positive", **_deg), Arg("pitch", **_deg), _yawrate,
                 Arg("zdistance", unit="m", lo=0.0, hi=10.0, doc="height to hold, in the estimate's frame")),
                "commander.send_zdistance_setpoint: roll and pitch angles, a yaw rate and a height to hold."),
        Command("send_setpoint", "velocity",
                (Arg("roll", **_deg), Arg("pitch", **_deg), _yawrate,
                 Arg("thrust", type="int", lo=0, hi=0xFFFF,
                     doc="10001 is next to no power and 60000 full (cflib); the firmware caps it at 60000 and treats "
                         "below 1000 as none")),
                "commander.send_setpoint, the legacy roll, pitch, yaw rate and thrust setpoint (port 3). The "
                "firmware locks its thrust until a setpoint with thrust 0 arrives (crtp_commander_rpyt.c): send one "
                "with thrust 0 first, and again after any other commander took over."),
        Command("send_setpoint_manual", "velocity",
                (Arg("roll", unit="deg or deg/s", lo=-720.0, hi=720.0, clamp=True),
                 Arg("pitch", unit="deg or deg/s", lo=-720.0, hi=720.0, clamp=True), _yawrate,
                 Arg("thrust_percentage", unit="%", lo=0.0, hi=100.0,
                     doc="0 to 100, sent as 10001 to 60000"),
                 Arg("rate", type="bool", doc="true: roll and pitch are rates, not angles")),
                "commander.send_setpoint_manual: roll and pitch (angles or rates), a yaw rate and a thrust share."),
        Command("send_full_state_setpoint", "move",
                (_full("x", "m"), _full("y", "m"), _full("z", "m"), _full("vx", "m/s"), _full("vy", "m/s"),
                 _full("vz", "m/s"), _full("ax", "m/s^2"), _full("ay", "m/s^2"), _full("az", "m/s^2"),
                 Arg("qx", lo=-1.0, hi=1.0), Arg("qy", lo=-1.0, hi=1.0), Arg("qz", lo=-1.0, hi=1.0),
                 Arg("qw", lo=-1.0, hi=1.0),
                 _full("rollrate", "rad/s", "cflib's docstring says degrees/s; the firmware reads what it packs as "
                                            "milliradians/s, so it is rad/s that works"),
                 _full("pitchrate", "rad/s", "as rollrate"), _full("yawrate", "rad/s", "as rollrate")),
                "commander.send_full_state_setpoint: position, velocity, acceleration (each sent in thousandths, as "
                "16-bit integers: within 32), an attitude quaternion (x, y, z, w, compressed) and body rates, in "
                "the estimate's frame."),
        Command("send_stop_setpoint", "system", (),
                "commander.send_stop_setpoint: motors off at once; it falls. Priority stays with the low-level "
                "commander until send_notify_setpoint_stop."),
        Command("send_notify_setpoint_stop", "system",
                (Arg("remain_valid_milliseconds", type="int", unit="ms", lo=0, hi=60000, default=0,
                     doc="the firmware ignores it"),),
                "commander.send_notify_setpoint_stop: hand the setpoint priority back to the high-level commander. "
                "Its planner is idle after any low-level setpoint, so the motors stop unless a high-level command "
                "(go_to, land, takeoff) follows."),
        # ---- the supervisor: cf.supervisor
        Command("send_arming_request", "system", (Arg("do_arm", type="bool"),),
                "supervisor.send_arming_request: arm or disarm. The drone arms itself (auto-arm), so this is needed "
                "only to disarm, or to arm again after disarming."),
        Command("send_crash_recovery_request", "system", (),
                "supervisor.send_crash_recovery_request: leave the crashed state once the drone is upright again."),
        Command("send_emergency_stop", "system", (),
                "supervisor.send_emergency_stop: motors off at once and the supervisor locked; it falls and needs a "
                "reboot (cflib's PowerSwitch, on the drone's own link; RTB's tools have none)."),
        # ---- parameters: cf.param
        Command("set_param", "system", (Arg("name", type="str", doc="group.name, any in the firmware's table"),
                                        Arg("value", doc="a number; an integer parameter takes it as int() does")),
                "param.set_value: write a parameter. The answer (the value written, as the drone echoes it) "
                "appears in observe's `param`. " + _SET_PARAM_RULES,
                sealed_doc="param.set_value: write a parameter; the drone echoes the value written to the "
                           "parameter's update callbacks. " + _SET_PARAM_RULES),
        Command("get_param", "system", (Arg("name", type="str", doc="group.name, any in the firmware's table"),),
                "param.get_value: the answer appears in observe's `param` once the drone sends it back.",
                sealed_doc="param.get_value: returns the parameter's value."),
        Command("start_trajectory", "move", (), "high_level_commander.start_trajectory (needs a trajectory uploaded to "
                "the drone's memory first, which RTB's tools do not offer).", emulated=False),
    ),
    sensors=(
        Sensor("imu", "IMU", "BMI088 3-axis accelerometer and gyroscope (V, product page); logged as acc.x, y, z (g) "
               "and gyro.x, y, z (deg/s). The gyro's scale is good to about 1 %, its zero-rate offset to 1 deg/s "
               "before the firmware's start-up calibration, and the accelerometer's zero-g offset to 20 mg (V, "
               "Bosch: typical values over life, the scale tolerance from Bosch's forum)", 50.0,
               "the true motion each 1 ms, as the chip gives it to the firmware: a gyro scale error, a zero-rate "
               "offset that the firmware's own calibration measures at rest, a drift as the board warms, an "
               "accelerometer offset, noise, and the motors' vibration in flight (RTB's figures)", "V/M"),
        Sensor("barometer", "barometer", "BMP388 pressure sensor (V, product page); logged as baro.asl (m): the "
               "altitude above sea level that the firmware computes from the pressure, so it is tens to hundreds of "
               "metres here whatever the weather, drifts with it, with air conditioning and as the board warms, and "
               "is disturbed by the propellers' wash. The firmware does not fuse it by default (V, "
               "estimator_kalman.c)", 25.0, "the pressure the chip converts at the firmware's rate, from a site's "
               "height and the day's pressure, a random-walk drift, a dip that grows with thrust and noise (RTB's)",
               "V/M"),
        Sensor("flow", "optical flow", "PMW3901 on the Flow deck v2, facing down; 'works best on matt surfaces' (V). "
               "Its lens is in focus from about 80 mm up. The firmware reads it every 10 ms and fuses its motion "
               "(V, flowdeck_v1v2.c). Bitcraze: it needs texture and light, and flying over a plain colour, black or "
               "shiny floors, low light or its own shadow, yawing and too much height all make the estimate drift or "
               "diverge (V, blog); it logs motion.squal (the surface quality) and the firmware does not use it", 100.0,
               "the counts a 10 ms burst gives, from the true velocity over the true height less the true rotation, "
               "with a scale error that changes with height, a per-sample noise from BatDeck's measured flow error "
               "that falls with the surface quality, and dropouts where that quality is low (the floor's texture, "
               "its shine, the light, the height, the yaw rate: per material in the house, RTB's reading of the "
               "textures). Below about 8 cm it counts nothing; tilted past about 60 degrees it counts whatever the "
               "wall or ceiling does. Its own shadow is not modelled", "V/M"),
        Sensor("zrange", "ToF, down", "VL53L1x on the Flow deck v2, 'up to 4 m within a few millimeters (depending on "
               "surface and light conditions)' (V). ST: a 27 degree field of view; the chip reports the strongest "
               "return in its histogram. The firmware runs it in medium distance mode with a 25 ms budget and logs "
               "range.zrange (mm) as the chip reports it, feeding every reading under 5 m to the filter with no "
               "other test (V, zranger2.c); ST rates the medium mode at 2.9 m on a grey target in the dark and 0.76 m "
               "in strong ambient light", 40.0, "nine rays over the 27 degree cone, each returning light by the "
               "target's reflectance, its angle and its distance; the readings that agree are added and the "
               "strongest group wins, so a counter's edge or a head in the corner of the view outweighs a floor "
               "far below. A return too weak for the mode and the light (a lit room is a quarter of the way to ST's "
               "strong ambient light: RTB's) is no target: the chip's status says so (SIGNAL_FAIL), and ST's API "
               "passes on its range register whatever the status (V), which then holds 8192 less the status, as ST's "
               "staff say the chip returns (RTB's: unconfirmed for this mode), so range.zrange reads 8040 mm, over the "
               "filter's 5 m limit; a few millimetres of noise and an offset of its own", "V/M"),
        Sensor("multiranger", "ToF x5", "five VL53L1x on the Multi-ranger deck: front, back, left, right and up, "
               "'up to 4 m, within a few millimeters' (V); they stay in ST's default long mode, which ST rates at "
               "3.6 m on a grey target in the dark and 0.73 m in strong ambient light, less on dark targets (V). The "
               "firmware reads them on a 100 ms loop and logs range.front, back, left, right, up in mm, 32766 when a "
               "reading's status is not a valid range (V: multiranger.c sets 32767 mm, which range.c's float metres "
               "bring back one short). Data only: no avoidance (V)", 10.0,
               "the same cone and strongest-return model as the downward ToF, in the long mode: a white wall in a lit "
               "room reads out to 4 m, a grey one to about 2 m and a black one to about 1 m; in daylight outdoors a "
               "white wall reads to about 1.5 m and a grey one to under a metre. The readings drop out at random as "
               "the return weakens", "V/M"),
        Sensor("battery", "battery", "1-cell LiPo; pm.vbat (V), pm.state (0 battery, 1 charging, 2 charged, "
               "3 low power, 4 shutdown), pm.batteryLevel (%, from the measured voltage in steps of 10); low below "
               "3.2 V for 5 s (V, pm_stm32f4.c, platform_defaults_cf2.h)", 10.0, "the firmware's own reading of the "
               "battery's loaded voltage, from a curve of voltage against charge used and an internal resistance "
               "(RTB's: the curve, the resistance and the electronics' 0.1 A)", "V/M"),
        Sensor("kalman", "state estimator", "the firmware's Extended Kalman filter fuses the IMU, the flow and the "
               "ToF into stateEstimate.* (V, product page and firmware): the velocity is predicted from the attitude "
               "and corrected by the flow, the height by the ToF. Nothing outside corrects the heading or the "
               "position", 50.0, "the firmware's own, unmodified, at its own rates", "V"),
    ),
    state=(
        StateField("stateEstimate.x, .y, .z", "position in the estimate's frame (see Position); z is the height "
                   "above the surface below", "m", 50.0),
        StateField("stateEstimate.vx, .vy, .vz", "velocity in the same axes", "m/s", 50.0),
        StateField("stateEstimate.roll, .pitch, .yaw", "attitude as the filter has it; pitch in the firmware's legacy "
                   "sign (positive nose up); yaw counter-clockwise from the switch-on heading", "degrees", 50.0),
        StateField("range.zrange", "the downward ToF, integer mm, as the chip reports it; 8040 means it found no "
                   "target (beyond about 3 m, or a weak return; the value is RTB's assumption, see the sensor), which "
                   "the filter leaves out, as it leaves out any reading of 5 m or more", "mm", 50.0),
        StateField("motion.squal", "the flow sensor's surface quality, 0 to 255: how much texture it can track under "
                   "it (low over a plain, shiny or black floor, from high up, in poor light, when yawing, and "
                   "near zero below about 8 cm)", "", 50.0),
        StateField("acc.x, .y, .z", "accelerometer, body axes, gravity included", "g", 50.0),
        StateField("gyro.x, .y, .z", "gyro, body axes", "deg/s", 50.0),
        StateField("baro.asl", "barometric altitude above sea level, from the pressure", "m", 25.0),
        StateField("range.front, .back, .left, .right, .up", "Multi-ranger readings, integer mm; 32766 means "
                   "invalid (nothing within reach, which depends on the light and on the target's colour, or a "
                   "dropout)", "mm", 10.0),
        StateField("pm.vbat", "battery voltage", "V", 10.0),
        StateField("pm.state", "0 battery, 1 charging, 2 charged, 3 low power, 4 shutdown", "", 10.0),
        StateField("pm.batteryLevel", "charge from the measured voltage, in steps of 10", "%", 10.0),
        StateField("supervisor.info", "bitfield: 1 can be armed, 2 armed, 4 auto-armed, 8 can fly, 16 flying, "
                   "32 tumbled, 64 locked (needs a reboot), 128 crashed, 256 high-level commander flying (from "
                   "take-off until a landing ends, or a stop), 512 its trajectory over (set before the first, clear "
                   "while one runs), 1024 high-level commander disabled (not producing setpoints), 2048 a deck's "
                   "hardware fault", "", 10.0),
        StateField("sys.canfly, sys.isFlying, sys.isTumbled", "the supervisor's flags, 0 or 1", "", 10.0),
        StateField("param", "the last parameter answer the drone sent back (get_param's, or set_param's echo): "
                   "{name, value}, or null", wire=False),
    ),
    cameras=(Camera("front", "the WiFi camera deck: a Novatek NT99141, 1280 x 720 at up to 30 fps or 640 x 360 at up "
                    "to 60 fps, about 115 degrees across the diagonal, MJPEG over the deck's own 2.4 GHz WiFi "
                    "(Wi-Fi 6, a Qualcomm QCC748M); here 640 x 360, 75 x 108 degrees", CAMERA_FOVY, "cf2",
                    CAMERA_LENS, 0.0, CAMERA_W, CAMERA_H, ev="V/M", latency_s=CAMERA_LATENCY_S,
                    real_hz=CAMERA_REAL_HZ),),
    notes=(
        "Firmware 2026.08. The high-level commander needs no parameter: commander.enHighLevel 'does not change "
        "anything' (V, commander.c); older firmware did need it.",
        "The drone switches on, boots and is ready to fly before the episode starts (about 3.5 s), and starts in the "
        "frame of where it stands: the estimate's origin is its switch-on position.",
        "The commander's watchdog (V, supervisor.c): a low-level setpoint not renewed for 0.5 s puts the drone in "
        "'Warning, level out' (roll and pitch to zero, height kept, yaw rate zero). After 2 s the real drone's "
        "motors stop and its supervisor locks until a reboot; this one's do NOT, RTB's one change to the firmware "
        "(for testing). At 2 s it hovers where it is until the next setpoint, as send_hover_setpoint(0, 0, 0, z) "
        "would hold it: at the height the setpoint held if it held one, else at the height it is at. A stop "
        "setpoint left alone, or close_link's zeros, stays a stop, with no lock. The watchdog counts setpoints, not "
        "packets: a link that carries only polls, or none, trips it the same (V, supervisor.c). The high-level "
        "commander is exempt: its planner keeps feeding setpoints, so hover with go_to (relative, zeros) when you "
        "cannot stream.",
        "Any low-level setpoint stops the high-level planner and takes priority over it (V, commander.c, "
        "crtp_commander.c). send_notify_setpoint_stop gives the priority back, but the planner is then idle, and "
        "until a high-level command arrives it feeds setpoints of zeros, which stop the motors (V, "
        "crtp_commander_high_level.c): to keep flying, send the notify and the next go_to or land together. cflib's "
        "MotionCommander ends a flight with send_stop_setpoint and then the notify (V, motion_commander.py), and the "
        "idle planner's zeros then keep the watchdog fed. The firmware ignores the notify's "
        "remain_valid_milliseconds (V, crtp_commander.c). cflib's close_link, which a SyncCrazyflie's exit calls, "
        "sends a low-level setpoint of zeros before it closes the link (V, cflib 0.1.34, crazyflie/__init__.py), "
        "which takes the priority back: after any earlier session, the high-level commander's setpoints are refused "
        "until a send_notify_setpoint_stop, and with nothing renewing it the watchdog runs from that setpoint.",
        "A link closed soon after a landing locks the real drone, not this one. The supervisor counts it as flying "
        "for 2 s after its motors last ran above idle (V, supervisor.c), and while it is flying a setpoint 0.5 s old "
        "puts it in 'Warning, level out', which the real drone leaves only for a fresh setpoint or, at 2 s, for free "
        "fall and then Locked (V, commander.c, supervisor.c, supervisor_state_machine.c), so close_link's zero "
        "setpoint within about 1.5 s of the motors stopping locks it until a reboot (measured here on 4 November, "
        "before RTB's change: closed at once and 1 s after a MotionCommander's landing, locked, supervisor.info 580; "
        "2.5 s after, not, 526). This one renews the zeros at 2 s: its motors stay off and it is never locked.",
        "The firmware answers setpoints and high-level commands with nothing. A take-off while a trajectory is "
        "flying, a land while landing, and any of them while the supervisor forbids flight (locked, crashed) are "
        "dropped (V, planner.c, crtp_commander_high_level.c); RTB acknowledges every command as sent. Read "
        "supervisor.info to see whether one took (V, supervisor.c, planner.c): bit 256 is set from a take-off until "
        "a landing ends or a stop, hovering at a trajectory's end included; 512 clears while a trajectory runs and is "
        "set again once its planned time has passed (a stop does not set it sooner), and is also set before the "
        "first. 512 clears when the planner takes a command and is set again when its trajectory's time is over; it "
        "is the planner's, not the motors': while a low-level setpoint holds the priority, a take-off is planned and "
        "runs its time (supervisor.info 270, then 782), and its setpoints are refused, so the motors stay off (V, "
        "commander.c).",
        "A tumble (tilted 60 degrees for 1 s, or upside down for 0.1 s, by the accelerometer) while flying is a "
        "crash: the motors stop until send_crash_recovery_request and an upright drone (V, supervisor.c). The "
        "supervisor then goes through its pre-flight checks again, as it does some seconds after a landing (V, "
        "supervisor_state_machine.c). A tumble while the watchdog is levelling the drone out (0.5 s to 2 s) locks it "
        "instead, for good (2026.08, as measured here); once it hovers on its own setpoint, a tumble is a crash "
        "again. After the recovery request, a drone whose last low-level setpoint asked for flight takes off on it "
        "by itself and hovers, on an estimate the tumble may have spoiled (RTB's change, as measured here): send "
        "send_stop_setpoint before the request to keep it down.",
        "A fault of the firmware itself (an assert, such as radiolink.c's when packets come faster than its CRTP task "
        "takes them, or its watchdog, which also ends a bad memory access) restarts the STM32: the motors stop and "
        "the drone falls. While a client polls it, each restart asserts again (the nRF51 forwards the polls at once "
        "to a firmware still booting), so it stays down; once the link closes it boots, but grounded, its self-test "
        "failed on the assert it resumed from. Where the drone starts again at once, RTB holds the STM32 in reset "
        "after each run that ends, by a fault or by SYSOFF, before its self-test has passed: 64 ms, twice as long "
        "each time in a row, up to 1.024 s, its nRF51 answering meanwhile. So once the link closes it can boot that "
        "much later. No hold delays reboot_to_fw() or stm_power_cycle(). A reboot through the nRF51 ends either: cflib's PowerSwitch(uri).reboot_to_fw() (RESET_INIT, then "
        "RESET), on a link of its own over udp:// as over a Crazyradio, each command answered by its ACK; the "
        "nRF51 resets 100 ms after RESET, the radio silent until the new boot is ready, and the drone boots afresh, "
        "ready to fly about 3.7 s after RESET, its estimate starting where it lies, for a new SyncCrazyflie (read in "
        "2026.08 and the nRF51's firmware; Bitcraze's issues report the loop). RTB's tools have no reboot: through "
        "them the flight is lost. The episode's record names each fault.",
        "The radio: RTB's tools reach the drone over the same Crazyradio link a cflib client has, polled every ms. A "
        "parameter's answer comes back a few ms after the request, and a log block's rows at its period: `state` is "
        "never fresher than its block (20, 40 or 100 ms).",
        "On the drone's own link (udp://), RTB's radio stands for the Crazyradio. A cflib link is a socket: a new "
        "one (a new SyncCrazyflie, a PowerSwitch) is a new radio link, its safelink state fresh (a SyncCrazyflie's "
        "handshake starts it; a PowerSwitch's link has none), and what the one it replaces sends is dropped until "
        "it has been quiet for 10 s. The radio takes one packet a ms. A Crazyradio's driver holds one and makes its "
        "sender wait, which UDP cannot, so up to 100 packets wait for the radio and more are dropped, unsaid. A "
        "link whose radio gets no ACK 100 times in a row (the drone rebooting, say) is dead, unsaid too: nothing "
        "more it sends reaches the drone, and only a new one does. "
        "RTB cannot see a client close (UDP's close sends nothing, and a client may be silent for as long as it "
        "likes), so its radio polls on for the last client's live link until another opens, where a "
        "Crazyradio falls silent when cflib closes. So after a close the drone's link stays connected "
        "(radio.isConnected 1), its log blocks keep running where the drone would drop them a second after the last "
        "packet (log.c), and a faulted firmware's boot-loop goes on until the reboot, where it would boot grounded "
        "until the reboot; the watchdog is the same either way. cflib over UDP never reports a link lost. Before the "
        "episode starts, RTB's client checks the boot on its own link, resets logging as cflib does on connecting, "
        "sets no parameter and closes, so the drone is as a new connection finds it, but for its boot console, "
        "which went to that client (a drone nobody polled holds it for its first client).",
        "Its link is always on channel 80, 2 Mbit/s, address E7E7E7E7E7, and udp:// cannot follow it to another, as a "
        "Crazyradio can: a drone moved off any of them cannot be heard while it is there. The decks' 1-wire memories "
        "are write-protected here (RTB's): a write answers after 16 ms and changes nothing. The firmware has the "
        "DeckCtrl update memory with or without such a deck: starting an update through it cycles the drone's power, "
        "in flight too, and a new link finds the drone once it has booted (read in 2026.08 and the nRF51's firmware).",
        "MotionCommander (cflib/positioning/motion_commander.py) is not a command: it is a client-side helper, not "
        "firmware (V: its thread sends send_hover_setpoint at least every 0.2 s and integrates the commanded "
        "vertical speed into the height; the only parameter it sets is kalman.resetEstimation). It takes off and "
        "lands with those hover setpoints too (a climb and a descent at 0.2 m/s, then send_stop_setpoint and "
        "send_notify_setpoint_stop), never with the high-level takeoff or land. Its blocking calls do not fit one "
        "command at a time. Do what it does: stream send_hover_setpoint every 0.2 s, or use go_to.",
        "Not available through RTB's tools: trajectories (they need an upload to the drone's memory), the "
        "Lighthouse and the AI-deck. cflib on the drone's own link (the sealed setting) has everything the firmware "
        "offers.",
        "cflib's planner takes the short way round to a yaw and starts a go_to from its last setpoint with that "
        "setpoint's velocity (V, planner.c); take-off and landing start from rest. Setpoints are followed by the "
        "firmware's default controller, a PID cascade, so a fast go_to lags its plan.",
        "The limits on the commands' arguments (velocities +-5 m/s, yaw rates +-720 deg/s, positions +-100 m, "
        "durations 0.1 to 120 s, heights 0 to 10 m, yaw angles +-3600 degrees) are RTB's own: cflib checks none of "
        "them but the legacy setpoint's thrust, and the firmware clamps by its own limits (a position error asks for "
        "at most 1.1 m/s, a tilt at most 20 degrees).",
        "The cone, the strongest return and the lit room: the VL53L1x sees 27 degrees and the firmware takes every "
        "ToF reading under 5 m with no outlier test, so what is below the drone in that cone decides its height "
        "estimate: the floor, but also a counter, the top of a person's head, or the side of a door frame when it "
        "flies within a few tens of centimetres of one. The estimate jumps by up to a metre or more and its "
        "vertical speed by several m/s. Fly low, keep to the middle of a doorway, and keep away from people.",
        "RTB assumptions (Bitcraze and the datasheets publish none of these figures): the motors' and propellers' "
        "time constant on a 2.1+, how much texture, shine and reflectance each of the house's floors and furniture "
        "has, how a poor surface shows in the flow (dropouts and noise, not a wrong scale), the flow's scale error "
        "and how it changes with height, the lit room's light as a share of ST's strong ambient light, the ToFs' "
        "offsets and noise and what they report with no target, the gyro's and the accelerometer's offsets, thermal "
        "drift and vibration, the barometer's site, drift and wash, and the battery's curve and resistance. Not "
        "modelled: the drone's shadow on the floor, the sun, glass and mirrors for the ToF, and air drag.",
        "Camera: the WiFi camera deck's, as Bitcraze announced it (V): 640 x 360, one of its two modes, drawn level "
        "and facing forward from the deck's front edge. Not published yet, so RTB's: where the lens sits and how the "
        "deck stacks with the Multi-ranger (the Multi-ranger's height is kept), the lens's distortion (none is drawn), "
        "how old a picture is when it arrives (0.1 s) and the deck's power draw (not drawn from the battery). The "
        "deck's chips are not emulated and the firmware finds no third deck.",
        "Its owner set it up for the camera deck's weight: posCtlPid.thrustBase, the height loop's base thrust, is "
        "saved at 51,000 in the drone's EEPROM (the firmware's default is 36,000; it is 'the approximate throttle "
        "needed when in perfect hover. More weight/older battery can use a higher value', V, "
        "position_controller_pid.c), so the drone holds its height on velocity setpoints. get_param reads it.",
        "Over the drone's own link (cflib on udp://ROBOT_HOST:19850, the sealed setting) there are no pictures: the "
        "deck streams on its own WiFi, not over CRTP, and Bitcraze has not yet published that stream. RTB's tools "
        "serve its pictures, and a sealed run serves them on a stream of RTB's own design at the drone's address in "
        "the deck's place (MJPEG over HTTP; the stream is not Bitcraze's, and gives way to theirs once it is "
        "published): the run's instructions say where it is. A sealed run whose case turns the stream off is "
        "camera-free and is given the owner's directions.",
    ),
    sources=("https://www.bitcraze.io/products/crazyflie-2-1-plus/", "https://www.bitcraze.io/products/flow-deck-v2/",
             "https://www.bitcraze.io/products/multi-ranger-deck/",
             "https://www.bitcraze.io/documentation/repository/crazyflie-lib-python/master/user-guides/python_api/",
             "https://github.com/bitcraze/crazyflie-lib-python/blob/master/cflib/crazyflie/commander.py",
             "https://github.com/bitcraze/crazyflie-lib-python/blob/master/cflib/crazyflie/high_level_commander.py",
             "https://github.com/bitcraze/crazyflie-lib-python/blob/master/cflib/positioning/motion_commander.py",
             "https://github.com/bitcraze/crazyflie-firmware/tree/2026.08",
             "https://github.com/bitcraze/crazyflie-firmware/blob/2026.08/src/modules/src/supervisor.c",
             "https://github.com/bitcraze/crazyflie-firmware/blob/2026.08/src/modules/src/crtp_commander_high_level.c",
             "https://github.com/bitcraze/crazyflie-firmware/blob/2026.08/src/deck/drivers/src/zranger2.c",
             "https://github.com/bitcraze/crazyflie-firmware/blob/2026.08/src/deck/drivers/src/multiranger.c",
             "https://www.bitcraze.io/2023/11/go-with-the-flow-relative-positioning-with-the-flow-deck/",
             "https://www.st.com/en/imaging-and-photonics-solutions/vl53l1x.html",
             "https://www.bosch-sensortec.com/products/motion-sensors/imus/bmi088/",
             "https://github.com/google-deepmind/mujoco_menagerie/tree/main/bitcraze_crazyflie_2", CAMERA_URL),
)


# The sheet of a Crazyflie that carries the launcher deck (the `launcher` option): the sheet above, its log variables
# and what is RTB's about the deck. An agent reads this sheet, so it says blaster, pellet, launch and tag, the words
# of a game. The figures are the same; the firmware's own names (`launcher.fire`, `launcher.shots`) are as built.
LAUNCHER_SHEET = dataclasses.replace(
    SHEET,
    body=SHEET.body + f" With the blaster deck (`launcher` in its firmware): {MASS_LAUNCHER * 1000:.1f} g more on top, a "
    "level barrel on the centre line pointing forward.",
    state=SHEET.state + (
        StateField("launcher.ready", "1 when setting launcher.fire now launches a pellet: the striker cocked, a pellet "
                   "in the chamber and no turn of the cam running; else 0", "", 10.0),
        StateField("launcher.chambered", "1 while a pellet is in the chamber (the deck's switch)", "", 10.0),
        StateField("launcher.shots", "how many times the striker has tripped since switch-on, trips with no pellet "
                   "included", "", 10.0),
    ),
    notes=SHEET.notes + (
        "The blaster deck is not a Bitcraze product. RTB's stated exception to real products only: a small CO2 "
        "pellet blaster for a game of tag between drones, which its owner built on Bitcraze's prototyping deck and "
        "wired to IO1 (the cam's gearmotor), IO2 (the striker's cocked switch) and IO4 (the chamber's pellet "
        "switch), with an out-of-tree deck driver of their own, named `launcher`, built into Bitcraze's firmware "
        "2026.08. set_param launcher.fire = 1 launches one pellet when the striker is cocked (the driver turns the "
        "cam once, about 0.3 s, and clears the parameter); one set while it is not ready is dropped. The log "
        "variables say what it did.",
        f"The blaster (RTB's, est. unless cited): {ROUNDS} plastic airsoft pellets of {BB_MASS_KG * 1000:.2f} g, "
        f"5.95 mm, leaving at {MUZZLE_SPEED:.0f} m/s from a full, warm CO2 tank, "
        f"{BB_MASS_KG * MUZZLE_SPEED ** 2 / 2:.2f} J each, well below the 116 to 140 m/s of the CO2 blasters airsoft "
        "is played with: the drone could not hold its hover through the recoil of a faster one. The barrel is "
        "level, on the centre line, its mouth just ahead of and below the camera, so a pellet leaves toward the "
        f"middle of the picture. One pellet at most every {TURN_S:g} s. Each one's gas cools the tank about "
        f"{CHILL_C:g} degrees and it warms back with a {WARM_TAU_S:g} s time constant, so pellets launched in quick "
        "succession leave slower (their speed goes as the square root of CO2's vapour pressure). The pellet flies "
        "with gravity and air drag and stops at the first thing it meets; the recoil and the push of a pellet that "
        "lands are real forces on the bodies: from a hover each launch pushes the drone about 0.2 m back and pitches "
        "it some 20 degrees, which its controllers take back. A pellet that stops on a person or a pet disqualifies "
        "the run. Its streak and where it stopped are drawn in the camera for a second: a stand-in for what a camera "
        "would show of a 6 mm pellet.",
        f"Its owner set it up for the blaster's weight too: posCtlPid.thrustBase is saved at "
        f"{SAVED_PARAMS_LAUNCHER[0][2]:,} in place of {SAVED_PARAMS[0][2]:,}.",
    ),
)

# With the marker as well (the `marker` option, versus only): a bright sphere on a mast for the other drone's camera.
MARKED_SHEET = dataclasses.replace(
    LAUNCHER_SHEET,
    body=LAUNCHER_SHEET.body + f" With the marker: a fluorescent orange sphere {MARKER_DIAMETER * 100:.0f} cm across on "
    f"a thin mast, its centre {MARKER_AT[2] * 100:.1f} cm above the body's centre, {MASS_MARKER * 1000:.1f} g.",
    notes=LAUNCHER_SHEET.notes + (
        "The marker is RTB's, for a match: a light hollow sphere its owner fitted so another drone's camera can find "
        "this one (the airframe alone is about a pixel across at 10 m). It is drawn in every camera, it does not "
        "collide, and a pellet passes through it: a tag is on the drone itself, below the sphere. Its owner saved "
        f"posCtlPid.thrustBase = {SAVED_PARAMS_MARKED[0][2]:,} for the blaster and the marker together.",
    ),
)


SHEETS = {Fit.STOCK: SHEET, Fit.LAUNCHER: LAUNCHER_SHEET, Fit.MARKED: MARKED_SHEET}


def fit_of(options: dict) -> Fit:
    """What the drone carries by a case's robot options `launcher` and `marker`. Refuses a value that is not true or
    false, and a marker without the launcher deck."""
    for option in ("launcher", "marker"):
        if not isinstance(options.get(option, False), bool):
            raise ValueError(f"crazyflie: robot option {option} is true or false, not {options[option]!r}")
    if not options.get("marker"):
        return Fit.LAUNCHER if options.get("launcher") else Fit.STOCK
    if not options.get("launcher"):
        raise ValueError("crazyflie: the marker is fitted with the launcher deck (its owner's saved thrust is for "
                         "the two together): give `launcher: true` too")
    return Fit.MARKED


# the robot option `battery`: the battery as it is (the default), or one that never runs down
BATTERIES = ("real", "endless")
ENDLESS_BATTERY = (" NOT the real robot: in this run its battery does not run down (RTB's robot option `battery: "
                   "endless`). pm.vbat stays a full battery's, sagging only under the motors' current, and the 7 "
                   "minutes of flight above do not apply. Everything else is the drone's own.")


def endless_battery(options: dict) -> bool:
    """Whether a case's robot options ask for the battery that does not run down (`battery: endless`; the module's
    text). Refuses a `battery` that is neither it nor `real`."""
    battery = options.get("battery", "real")
    if battery not in BATTERIES:
        raise ValueError(f"crazyflie: robot option battery is one of {', '.join(BATTERIES)}, not {battery!r}")
    return battery == "endless"


def sheet_with(options: dict) -> Sheet:
    """The sheet for a case's robot options: its fit's (`SHEETS`), and with `battery: endless`, that sheet with its
    body saying the battery is not the real one."""
    sheet = SHEETS[fit_of(options)]
    return dataclasses.replace(sheet, body=sheet.body + ENDLESS_BATTERY) if endless_battery(options) else sheet


class NotReady(RuntimeError):
    """The drone did not boot to ready by T_boot, or RTB's client's view of it is not the firmware's table: an
    RTB-side failure, never an episode's result."""


class Drive(StrEnum):
    """Who drives the drone (the module's text), as the result's `plant.host.link` names it."""
    WORLD = "world"
    WIRE = "wire"
    REPLAY = FROM_LOG

    @classmethod
    def of(cls, link, replay_of) -> Drive:
        if link is not None and replay_of is not None:
            raise ValueError(f"crazyflie: a run is driven over a wire or replayed from a log, not both ({replay_of})")
        return cls.REPLAY if replay_of is not None else cls.WIRE if link is not None else cls.WORLD


class Kit(KitAdapter):
    sheet = SHEET
    radius = RADIUS
    half_height = HALF_HEIGHT
    root = "cf2"
    PHYSICS_CALIBRATED = PHYSICS_CALIBRATED  # plant.py's: rotor drag, the ground's lift, a drone's imbalance and charge
    world_name = ""  # the world it is built into (`build` sets it): its floors' materials come from the world's layout

    firmware_build = BUILD  # the episode cache's key carries its identity (the robot base's `firmware_identity`)
    # RTB's camera stream on the drone's address (on unless false), and the launcher deck (the module's text)
    KIT_OPTIONS = frozenset({CAMERA_STREAM.option, "launcher", "marker"})
    # `battery: endless`, a battery that does not run down: not the real robot (the module's text)
    KIT_OPTIONS |= {"battery"}

    @property
    def lag_line_s(self) -> float:
        """The most its world may lag the wall's clock before its run is flagged (rtb/core/clock.py). Its client flies
        it over its link on the wall's clock, so a world this late is a link this late in simulated time. A lone
        drone's is 0.15 s: its worlds lagged 0.058 s at most in 20 trials played together on a DGX Spark, and 0.07
        and 0.10 s across held faults. A match's world steps two firmwares and keeps
        time less well, behind for seconds at a time: 0.07 to 0.22 s in sv-race-air and 0.21 to 0.79 s in cv-hunt, on
        that machine the same day (2 December 2026), its worst ticks 62 to 90 ms of its 50; so a match's line stays
        LAG_FLAG_S, 1 s, every drone's until then."""
        return 0.15 if self.entity == "robot" else LAG_FLAG_S

    def __init__(self, options: dict | None = None):
        super().__init__(options)
        asked = self.options.get(CAMERA_STREAM.option)  # None: the case leaves the stream as it is, on
        if asked is not None and not isinstance(asked, bool):
            raise ValueError(f"crazyflie: {CAMERA_STREAM.option} is true or false, not {asked!r}")
        if asked and self.options.get("camera") is False:
            raise ValueError(f"crazyflie: {CAMERA_STREAM.option} streams the camera, which this case switches off")
        self.stream_asked = asked is True  # the case asks for the stream by name: a run that cannot serve it is refused
        self.streams = camera_stream("crazyflie", self.options) is not None  # the wire's rule: on unless turned off
        self.stream: Stream | None = None  # over the wire, in a run that draws the camera: the one it feeds (`_show`)
        self.streamed: list[dict] = []  # each picture it put on the stream: the time it shows, and when it was put there
        self.fit = fit_of(self.options)
        self.fires = self.fit.launcher
        self.sheet = sheet_with(self.options)
        self.start_empty = False  # the launcher's magazine empty at switch-on (the plant's, for a case with pads)
        self.shots_fired = 0  # the BBs that left its barrel this episode (a dry trip is none)
        self.supplied = 0  # the pads' services it has had (`resupply`)
        self.endless_battery = endless_battery(self.options)
        self.log_blocks = LOG_BLOCKS + ((LAUNCHER_BLOCK,) if self.fit.launcher else ())
        self.state_names = LAUNCHER_STATE if self.fit.launcher else STATE
        self._shots: list = []  # the shots fired since the plant last asked (`fired`)

    def build(self, scene, prefix, pos, yaw):
        child = crazyflie_spec(self.fit)
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)
        self.world_name = scene.modelname  # the floors' materials are read from the world's layout by this name

    def set_supply(self, fraction: float) -> None:
        """The LiPo and firmware already model voltage sag and compensation."""

    def bind(self, model, data, prefix, rng):
        super().bind(model, data, prefix, rng)
        if abs(self.control_dt - DT) > 1e-12:
            raise ValueError(f"the Crazyflie's world must step every {DT * 1000:g} ms (its firmware's tick), not "
                             f"{self.control_dt * 1000:g}")
        self.motor_ids = [model.actuator(f"{prefix}motor{i}").id for i in range(1, 5)]
        data.ctrl[self.motor_ids] = 0.0
        acc = int(model.sensor(prefix + "body_linacc").adr[0])
        self.acc_adr = slice(acc, acc + 3)
        floors = floors_of(self.world_name or (self.world.name if self.world is not None else ""))
        self.readout = Readout(rng, Rangers(model, data, self.view.root, floors, rng), floors.outdoors)
        # physics calibrated's drone of its own, from a stream beside the sensors' (spawning one leaves theirs as it was)
        self.individual = Individual.drawn(rng.spawn(1)[0]) if self.physics == "calibrated" else BALANCED
        self._wrench = np.zeros(6)  # what calibrated last put on the body (`_calibrated`), taken off before the next
        self.drive = Drive.of(self.link, self.replay_of)
        self.drone: Drone | None = None
        self.group: ClockGroup | None = None  # the drone's clock, from power-on
        self.client: Client | None = None
        self.pending: Asked | None = None  # the parameter last asked about through RTB's tools, until its answer
        self.reply: dict | None = None  # the last answer: a read's value or error, or a write's echo

    # ---------------------------------------------------------------- the drone
    def start(self, case, seed):
        """The drone switched on and booted for T_boot at rest, its readiness checked by RTB's client, before the
        episode's 0; over the wire, that client then resets logging and closes its link (see the module's text). A
        replay of a wire run steps the same ticks, its clients' packets in the log it replays."""
        replay = self.drive is Drive.REPLAY
        # each drone of the scene is its own unit, its unique ID in the exchange's header: a lone one's 0, as always
        kw = {"drone": self.unit, "fit": self.fit}
        board = FirmwareReplay(self.replay_of, check_readings=self._at_home(), **kw) if replay else Board(**kw)
        try:  # the board runs its firmware from here: until the drone holds it, `close` cannot reach it
            self.client = Client(toc(board.program))
            if replay:  # the run's clients were RTB's and the solver's, in its fw.log: nothing here sends or receives
                out, deliver = deque(), lambda raw: None
            else:
                out, deliver = self.client.out, self.client.receive
            self.drone = Drone(board, self.readout, out, deliver, fit=self.fit, endless_battery=self.endless_battery,
                               used=self.individual.used)
        except BaseException:
            board.close()  # its process ended where it is, and its exchange closed
            raise
        self._shots = []
        self.shots_fired = self.supplied = 0
        if not replay:
            self.client.request_toc_info(PARAM)
            self.client.request_toc_info(LOG)
            for block, (period_ms, names) in enumerate(self.log_blocks):
                self.client.log_block(block, list(names), period_ms)
        if self.start_empty and self.drone.launcher is not None:
            self.drone.launcher.unload()
        self.group = ClockGroup(STEP_NS)
        self.group.add_tick(self.drone)
        self.group.start()
        self._rest(T_BOOT_S)
        if not replay:
            self._check_ready()
        if self.drive is Drive.WIRE:
            self.client.reset_logging()
        if self.drive is not Drive.WORLD:
            self._rest(HAND_OVER_S)
        if self.drive is Drive.WIRE:
            self._hand_over()
        board.boot_ticks = self.drone.n
        self.group.set_episode(self.drone.n * STEP_NS)  # what `pace` counts from
        if self.streams and self.drive is Drive.WIRE:
            # a run that draws no camera has no picture to stream (a seal without one, a recording of the radio
            # alone): nothing is opened, unless the case asked for the stream by name
            if self.camera_feed is not None:
                self.stream, self.streamed = self.link.open_stream(), []
            elif self.stream_asked:
                raise ValueError(f"crazyflie: {CAMERA_STREAM.option} streams the camera, which this run does not draw")

    def _rest(self, seconds: float) -> None:
        """Steps the drone where it stands, the world's clock stopped: on its motor mounts, at rest."""
        d = self.data
        R = d.xmat[self.view.root].reshape(3, 3).copy()
        self.drone.truth = Truth(d.xpos[self.view.root].copy(), R, np.zeros(3), np.zeros(3),
                                 R.T @ np.array([0.0, 0.0, G]))
        for _ in range(round(seconds / DT)):
            self.group.advance(self.drone.n)

    def _hand_over(self) -> None:
        """Over the wire, after the check: RTB's client has reset logging, as a cflib connection does first (cflib's
        `Log.refresh_toc` sends CMD_RESET_LOGGING), so no log block of its runs on and none of their rows is left
        queued for the solver (the reset's reply comes down behind them); it changed no parameter. Its link then
        closes, and the drone's next one is the solver's, opened at its first datagram (`_listen`)."""
        c = self.client
        if not any(command == RESET and result == 0 for command, _, result in c.control):
            raise NotReady(f"the Crazyflie did not answer RTB's client's reset of its logging within {HAND_OVER_S} s "
                           f"(its log control replies: {c.control})")
        self.drone.hand_to(self.link.out, self.link.put, self._listen)

    def _listen(self) -> None:
        """Over the wire, at each tick, once the clock owner has paced it: the wire reads the solver's datagrams into
        the queue the radio sends from, and the first from a new socket is a new link."""
        if self.link.take(self.drone.n):
            self.drone.connect()

    def _at_home(self) -> bool:
        """Whether this is the platform the replayed run ran on (its fw-report.json says): there the physics
        regenerates the logged readings exactly, and the replay checks that they do."""
        from rtb.core.episode import platform_name

        report = self.replay_of.with_name("fw-report.json")
        return report.exists() and json.loads(report.read_text(encoding="utf-8")).get("platform") == platform_name()

    def _check_ready(self) -> None:
        """Every run, before the episode's 0, through RTB's client on its own link: the firmware never faulted, the
        radio's link is up, the tables are toc.json's, every log block runs and the supervisor says it can fly. One
        message names every condition, the faults first: a fault is the cause the others follow from (a drone that
        asserted at boot sends no table)."""
        c, board, radio = self.client, self.drone.board, self.drone.radio
        try:
            c.check_toc()
            tables = None
        except AssertionError as e:
            tables = f"not toc.json's: {e}"
        bad = [(command, block, result) for command, block, result in c.control if result]
        missing = [n for n in self.state_names if n not in c.latest]
        link = radio.state if radio is not None else "closed"
        if board.faults or tables or link != "link" or bad or missing or not c.latest.get("sys.canfly"):
            raise NotReady(f"the Crazyflie is not ready to fly {T_BOOT_S} s after switch-on: faults "
                           f"{[(f['status'], f['message']) for f in board.faults]}, its tables {tables or 'toc.json'}, "
                           f"the radio's link {link}, log blocks refused {bad}, not yet logged {missing}, sys.canfly "
                           f"{c.latest.get('sys.canfly')}; its console:\n{c.console[-2000:]}")

    def pace(self, wait):
        """Over the wire, each simulated ms waits for its moment on the wall clock, so the solver's packets go up and
        the drone's come down within a ms of when they would (`Plant.pace`; the clock owner paces each tick)."""
        if self.drive is Drive.WIRE:
            self.group.pace(wait)
            fw = getattr(self.drone.board, "fw", None)
            if fw is not None:  # on the wall's clock, each tick's DONE is looked for without sleeping (firmware.py)
                fw.busy_wait = True

    def every_step(self, t):
        """One firmware tick (drone.py), the clock's step: the drone now in, its rotors' thrust for the next
        ms out."""
        self.every_step_begin(t)
        self.every_step_end(t)

    splits = True  # its tick's firmware runs beside another drone's (the robot base's `splits`)

    def every_step_begin(self, t):
        """The tick begun: the drone now in, its GO sent, the firmware running."""
        self.drone.truth = truth_of(self.data, self.view.root, self.view.dadr, self.acc_adr)
        self.group.begin(self.drone.n)

    def every_step_end(self, t):
        """The tick ended: DONE back, the rotors' thrust for the next ms out (and under physics calibrated, `_calibrated`'s)."""
        self.group.finish()
        if self.physics == "calibrated":
            self._calibrated(self.drone.thrust)
        else:
            self.data.ctrl[self.motor_ids] = self.drone.thrust
        if self.drone.trip is not None:
            self._shots.append(self._shot(self.drone.trip, self.drone.truth))
            self.shots_fired += 1 if self.drone.trip.bb else 0
        if self.pending is not None:
            self._answered()
        if self.stream is not None:
            self._show(t)

    def _calibrated(self, thrust: np.ndarray) -> None:
        """Physics calibrated for the coming ms (plant.py's text), from the drone at the tick's start: the rotors'
        thrust with the ground's lift under them, and the rotor drag and the drone's own torque as a wrench on the body,
        in place of the one the tick before put there (a pellet's push, rtb/mujoco/pellets.py, is left as it is)."""
        truth = self.drone.truth
        # Use instantaneous height above floor (not 10 ms decimated readout.h) for crisp takeoff/landing ground effect
        h_now = max(0.0, float(truth.pos[2]) - 0.012)
        self.data.ctrl[self.motor_ids] = thrust * ground_factor(h_now, float(truth.R[2, 2]))
        R = truth.R
        # Compute aerodynamic rotor drag against true airspeed (v_w - opt.wind)
        v_air_w = truth.v_w - np.asarray(self.model.opt.wind[:3], dtype=float)
        wrench = np.concatenate([R @ rotor_drag(thrust, R.T @ v_air_w), R @ self.individual.torque(thrust)])
        self.data.xfrc_applied[self.view.root] += wrench - self._wrench
        self._wrench = wrench

    def physics_facts(self) -> dict:
        """The drone physics calibrated drew for this episode (rtb/robots/crazyflie/plant.py's `Individual`)."""
        return self.individual.facts()

    def _show(self, t: float) -> None:
        """The newest picture the video link has delivered by `t`, onto the camera stream if it is new, with a row for
        the run's folder (`save`), where nothing but the harness reads it."""
        frame = self.camera_feed(t)
        if frame is not None and (not self.streamed or frame["t"] != self.streamed[-1]["t"]):
            self.streamed.append({"t": frame["t"], "put_t": round(t, 4)})
            self.stream.put(base64.b64decode(frame["data"]))

    @staticmethod
    def _shot(trip: Trip, truth: Truth):
        """The launcher's trip as the world's shot: the pellet from the barrel's mouth along the barrel (the body's x
        axis), at the dose's speed on top of the mouth's own velocity, and the recoil back along the barrel's line."""
        from rtb.mujoco.pellets import Pellet, Shot

        R, mouth = truth.R, np.asarray(MUZZLE)
        along = R[:, 0].copy()
        point = truth.pos + R @ mouth
        pellet = None
        if trip.bb:
            v_mouth = truth.v_w + R @ np.cross(truth.omega, mouth)
            pellet = Pellet(point, v_mouth + trip.speed * along, BB_MASS_KG, BB_DRAG_PER_M)
        return Shot(point, -trip.recoil_ns * along, pellet)

    def fired(self):
        shots, self._shots = self._shots, []
        return shots

    def _answered(self) -> None:
        """The pending request's answer, if it has come. A later request replaces an earlier one, whose answer then
        answers nothing; a firmware that ended (a fault, its power) answers none it was asked."""
        if self.drone.done.status != RUNNING:
            self.client.unanswered.clear()
            self.pending = None
        elif self.pending.answer is not None:
            self.reply, self.pending = self.pending.answer, None

    # ---------------------------------------------------------------- commands: the packets cflib's calls send
    def _cf(self) -> Client | None:
        """RTB's client, or None where the drone is on a solver's link (or its replay)."""
        return self.client if self.drive is Drive.WORLD else None

    def _send(self, fn, *args) -> dict | None:
        cf = self._cf()
        if cf is None:
            return refuse(ON_ITS_LINK)
        getattr(cf, fn)(*args)
        return None

    def on_takeoff(self, a, t):
        return self._send("takeoff", a["absolute_height_m"], a["duration_s"], None if a["keep_yaw"] else a["yaw"])

    def on_land(self, a, t):
        return self._send("land", a["absolute_height_m"], a["duration_s"], None if a["keep_yaw"] else a["yaw"])

    def on_go_to(self, a, t):
        return self._send("go_to", a["x"], a["y"], a["z"], a["yaw"], a["duration_s"], a["relative"], a["linear"])

    def on_spiral(self, a, t):
        return self._send("spiral", a["angle"], a["r0"], a["rF"], a["ascent"], a["duration_s"], a["sideways"],
                          a["clockwise"])

    def on_hl_stop(self, a, t):
        return self._send("hl_stop")

    def on_send_hover_setpoint(self, a, t):
        return self._send("hover", a["vx"], a["vy"], a["yawrate"], a["zdistance"])

    def on_send_velocity_world_setpoint(self, a, t):
        return self._send("velocity_world", a["vx"], a["vy"], a["vz"], a["yawrate"])

    def on_send_position_setpoint(self, a, t):
        return self._send("position", a["x"], a["y"], a["z"], a["yaw"])

    def on_send_zdistance_setpoint(self, a, t):
        return self._send("zdistance", a["roll"], a["pitch"], a["yawrate"], a["zdistance"])

    def on_send_setpoint(self, a, t):
        return self._send("setpoint", a["roll"], a["pitch"], a["yawrate"], a["thrust"])

    def on_send_setpoint_manual(self, a, t):
        return self._send("manual", a["roll"], a["pitch"], a["yawrate"], a["thrust_percentage"], a["rate"])

    def on_send_full_state_setpoint(self, a, t):
        return self._send("full_state", (a["x"], a["y"], a["z"]), (a["vx"], a["vy"], a["vz"]),
                          (a["ax"], a["ay"], a["az"]), (a["qx"], a["qy"], a["qz"], a["qw"]),
                          (a["rollrate"], a["pitchrate"], a["yawrate"]))

    def on_send_stop_setpoint(self, a, t):
        return self._send("stop_setpoint")

    def on_send_notify_setpoint_stop(self, a, t):
        return self._send("notify_setpoint_stop", a["remain_valid_milliseconds"])

    def on_send_arming_request(self, a, t):
        return self._send("arm", a["do_arm"])

    def on_send_crash_recovery_request(self, a, t):
        return self._send("recover")

    def on_send_emergency_stop(self, a, t):
        return self._send("emergency_stop")

    def _param(self, name: str, writable: bool = False) -> str | None:
        """Why cflib would refuse the parameter, or None."""
        known = self.client.params.get(name)
        if known is None:
            return f"{name} is not in the drone's parameter table (cflib: KeyError '{name} not in param TOC')"
        if writable and known[1] & PARAM_RONLY:
            return f"{name} is read-only"
        return None

    def on_set_param(self, a, t):
        cf = self._cf()
        if cf is None:
            return refuse(ON_ITS_LINK)
        name, value = a["name"], a["value"]
        reason = self._param(name, writable=True)
        if reason is None:
            try:
                self.pending = cf.write_param(name, value)  # the answer is the echo
            except (struct.error, OverflowError):
                reason = f"{name} ({param_format(cf.params[name][1])[1:]}) cannot hold {value!r}"
        if reason:
            return refuse(reason)
        return None

    def on_get_param(self, a, t):
        cf = self._cf()
        if cf is None:
            return refuse(ON_ITS_LINK)
        reason = self._param(a["name"])
        if reason:
            return refuse(reason)
        self.pending = cf.read_param(a["name"])
        return None

    # ---------------------------------------------------------------- reads
    def observe_state(self):
        """What the log blocks brought down, as cflib's log callbacks would give it, and the last parameter answer;
        nothing where the drone is on a solver's link, which reads its own."""
        cf = self._cf()
        if cf is None:
            return {}
        return {**{name: cf.latest[name] for name in self.state_names if name in cf.latest}, "param": self.reply}

    def senses_index(self):
        """What the firmware's chips were given at the newest tick: the Multi-ranger's five ranges, the Flow deck's
        height and flow, the IMU and the battery (rtb/record/senses.py)."""
        mounts = []
        for name in RANGERS:
            (x, y, _), (ax, ay, _) = MULTI[name]
            mounts.append(None if not (ax or ay) else [x, y, round(math.atan2(ay, ax), 4)])
        return [{"name": "ranges", "kind": "ranges", "unit": "mm", "names": list(RANGERS), "mounts": mounts,
                 "carried_by": "the Multi-ranger's five VL53L1x, read by the firmware (logged as range.front and the "
                               "rest)"},
                {"name": "flow", "kind": "figures", "fields": {"height": "mm", "flow": "counts/ms", "squal": ""},
                 "carried_by": "the Flow deck v2's VL53L1x and PMW3901, read by the firmware (range.zrange, motion.*); here "
                               "the motion the PMW3901 is given this ms, before it adds it up into the whole counts it reports"},
                {"name": "imu", "kind": "imu", "fields": {"accel": "m/s²", "gyro": "rad/s"},
                 "carried_by": "the BMI088, read by the firmware (acc.*, gyro.*); here the readings the chip is given, "
                               "before its 16-bit quantization (firmware/crazyflie/chips/bmi088.c)"},
                {"name": "battery", "kind": "figures", "fields": {"vbat": "V"},
                 "carried_by": "pm.vbat; here the battery's voltage, before the nRF51's ADC"}]

    def senses(self):
        r, answers = self.readout.newest, self.readout.answers
        if r is None:
            return {}

        def mm(chip: int):
            a = answers.get(chip)
            return None if a is None or a[4] != VL53_VALID else round(a[0] * 1000)

        return {"ranges": [mm(VL53_NAMES.index(name)) for name in RANGERS],
                "flow": {"height": mm(VL53_FLOW), "flow": rounded(r.flow_counts, 3), "squal": r.squal},
                "imu": {"accel": rounded(r.specific_force, 3), "gyro": rounded(r.angular_rate, 4)},
                "battery": {"vbat": round(r.vbat_v, 3)}}

    def motors_stopped(self) -> bool:
        done = self.drone.done if self.drone is not None else None
        return done is None or not any(done.duty)

    def facts(self) -> dict:
        """With the launcher deck: the BBs aboard (`rounds`), the BBs it has fired (`shots`) and the pads' services it
        has had (`supplied`), for the referee's `loaded` and `fired` (rtb/core/checks/)."""
        if not self.fit.launcher or self.drone is None:
            return {}
        return {"rounds": self.drone.launcher.rounds, "shots": self.shots_fired, "supplied": self.supplied}

    def resupply(self) -> None:
        """A supply pad's service (rtb/mujoco/supply.py): loaded, the tank filled, the battery swapped."""
        self.drone.resupply()
        self.supplied += 1

    def report(self):
        if self.drone is None:
            return {}
        # `battery`: only where it is not the real one, so a result with nothing there flew on the battery as it is
        wire = {"uplinks_dropped": self.link.dropped} if self.drive is Drive.WIRE else {}
        return {"host": {"link": str(self.drive), "log": "fw.log", **wire, **self.drone.board.report()},
                **({"battery": "endless"} if self.endless_battery else {})}

    def save(self, out_dir):
        if self.drone is not None:
            self.drone.board.save(out_dir)
        if self.streamed:
            (out_dir / STREAMED).write_text("".join(json.dumps(row) + "\n" for row in self.streamed), encoding="utf-8")

    def close(self):
        """The firmware stops: a firmware's start and end are the kit's (rtb/hosts/clock.py), and its clock holds
        nothing else to end."""
        self.group = None
        if self.drone is not None:
            drone, self.drone = self.drone, None
            try:
                drone.board.stop()
            finally:
                drone.board.close()


@dataclasses.dataclass(frozen=True)
class Ground:
    pass


@dataclasses.dataclass(frozen=True)
class TakingOff:
    pass


@dataclasses.dataclass(frozen=True)
class Air:
    pass


@dataclasses.dataclass(frozen=True)
class Landing:
    xy: np.ndarray  # the true place the landing began over, which it holds


Flight = Ground | TakingOff | Air | Landing
GROUND, TAKING_OFF, AIR = Ground(), TakingOff(), Air()
_FLIGHT_NEXT: dict[type, frozenset[type]] = {
    Ground: frozenset({TakingOff}), TakingOff: frozenset({Air}), Air: frozenset({Landing}),
    Landing: frozenset({Ground, Air}),
}


class Pilot(_Pilot):
    """Flies the Crazyflie through the commands cflib has: `takeoff` from the high-level commander, then
    `send_velocity_world_setpoint` (the estimate's axes) every tick, and to land, as cflib's MotionCommander does,
    velocity setpoints down to the floor and `send_stop_setpoint`. A real flight with the Flow deck is a drone steering
    by an estimate that can be wrong, and a pilot that steers on the truth, as this one does (it is privileged, like the
    reference), is the only way a scripted reference crosses a house with it. Bitcraze's firmware takes every downward
    range under 5 m at a few millimetres' trust (zranger2.c), so its height jumps by a metre in one reading when the
    ToF's cone crosses a counter's edge, a door frame or a person's head, its vertical speed by several m/s, and the
    flow's speed, which it divides by that height, with it; over a plain pad the flow tracks nothing and its velocity
    drifts. So the pilot
    - asks, in the estimate's axes, for the velocity the estimate reads now plus the true error (what it wants, in the
      world by the truth, less the true velocity), vertically as horizontally, so that the firmware's velocity loops
      answer the true error whatever their estimate does (the height is held by the true height);
    - keeps clear of people (it halts short of one, and counts a goal a person stands on as reached from there), as a
      head under the downward ToF throws the estimate; and eases off for a second after it touches a wall.
    What this shows is that the task can be done through the commands, not that the Flow deck's own sensing suffices.
    On the firmware, the horizontal error replaced a scaling by the
    believed height, under which the firmware's coupled filter threw the drone into walls after a counter's edge (o1,
    h1-cover); and the high-level `land` from 0.35 m, which holds the estimate's place while it drifts over a plain pad
    (0.45 m in a second, off d1's mat), gave way to MotionCommander's landing.

    **The flight** (`flight`): `Ground`, then `TakingOff` at the first goal that moves it (it sends `takeoff`), `Air`
    once the supervisor says the high-level take-off has finished (holding the height it has then), `Landing` at a
    `land` in the air (over the place it began, `Landing.xy`), and `Ground` again at the floor. A verb that moves it,
    or a `stop` or `hold`, gives a landing up: back to `Air`. A `land` asked for in the take-off begins at its end; on
    the ground a `land` has arrived."""
    VMAX, WMAX, VY_MAX, VZ_MAX = 1.0, 1.0, 0.0, 0.5
    ARRIVE_M, ARRIVE_YAW = 0.2, 0.1
    PASS_M = 0.15
    TURN_IN_PLACE = 0.3
    FLYER = True
    RESEND_S = 0.0  # a velocity setpoint every tick: it corrects for what the estimate did in between
    TAKEOFF_Z, TAKEOFF_S = 1.0, 2.0
    KZ, VZ_CMD = 1.5, 0.6  # the height loop on the truth: m/s per metre, and its speed limit
    EASE_S = 1.0  # how long it stops pushing after it touches a wall
    LAND_MPS = 0.4
    LAND_KP, LAND_VMAX = 1.0, 0.3
    TOUCH_Z = 0.04  # the true height (its body's origin, 0.0125 m at rest) at which the landing stops the motors
    PEOPLE_M, BRAKE, BACK = 0.3, 1.5, 0.2  # it halts this far short of a person (footprint to footprint), closing at
    #                                        BRAKE per second of room, and backs off at most BACK m/s inside it
    OCCUPIED_M = 0.4  # a goal a person stands on counts as reached from this far outside the person's clearance

    def reset(self, case, world, obs):
        self.st = obs.get("state", {})
        self.flight: Flight = GROUND
        self.z_goal, self.z_t = 0.0, 0.0
        self.p_prev, self.t_prev = None, None  # the true place a command ago, for the true velocity
        self.eased_until = -1.0
        watch = case.safety.watch
        self.people = [m.name for m in case.movers] if watch is None else list(watch)
        super().reset(case, world, obs)

    def toward(self, pose, target, dist, last):
        v, vy, vz, w = super().toward(pose, target, dist, last)
        if getattr(self.inner, "unsafe", False):
            return v, vy, vz, w
        for name in self.people:  # a goal a person stands on: as near as it may come is near enough
            if name in self.truth.pos:
                clear = self.truth.radius[self.entity] + self.truth.radius.get(name, 0.0) + self.PEOPLE_M
                if (float(np.hypot(*(self.truth.pos[name][:2] - target[:2]))) < clear
                        and dist < clear + self.OCCUPIED_M):
                    self._to(Arrived(self.goal.verb))
                    return 0.0, 0.0, vz, 0.0
        return (*self.keep_off(pose, v, vy), vz, w)

    def keep_off(self, pose, v, vy) -> tuple[float, float]:
        """The body-frame velocity with its part toward each person cut to what lets it halt PEOPLE_M short of them
        (the downward ToF reads a head under its 27 degree cone: the height estimate jumps, the filter's climb rate
        with it), and drawing back inside that."""
        c, s = math.cos(pose[3]), math.sin(pose[3])
        vel = np.array([c * v - s * vy, s * v + c * vy])
        r_me, cut = self.truth.radius[self.entity], False
        for name in self.people:
            if name not in self.truth.pos:
                continue
            rel = self.truth.pos[name][:2] - pose[:2]
            dist = float(np.hypot(*rel))
            toward = rel / max(dist, 1e-9)
            allowed = max(-self.BACK, (dist - r_me - self.truth.radius.get(name, 0.0) - self.PEOPLE_M) * self.BRAKE)
            if float(vel @ toward) > allowed:
                vel, cut = vel - (float(vel @ toward) - allowed) * toward, True
        return (float(c * vel[0] + s * vel[1]), float(-s * vel[0] + c * vel[1])) if cut else (v, vy)

    def act(self, obs, truth=None):
        self.st = obs.get("state", {})
        return super().act(obs, truth)

    def _info(self) -> int:
        return int(self.st.get("supervisor.info", 0))

    def _to_flight(self, flight: Flight) -> None:
        """The flight's one move (the class's text): a move `_FLIGHT_NEXT` does not hold raises."""
        if type(flight) not in _FLIGHT_NEXT[type(self.flight)]:
            raise no_move(f"{type(self).__name__}.flight", self.flight, flight)
        self.flight = flight

    def ensure_airborne(self):
        if isinstance(self.flight, Landing):  # given up for this verb: the firmware would refuse a take-off now
            self._in_the_air()
        if isinstance(self.flight, (TakingOff, Air)):
            return []
        self._to_flight(TAKING_OFF)
        return [{"verb": "takeoff", "absolute_height_m": self.TAKEOFF_Z, "duration_s": self.TAKEOFF_S}]

    def _in_the_air(self) -> None:
        """Flying, and holding the height it has now."""
        self._to_flight(AIR)
        self.z_goal, self.z_t = float(self.pose()[2]), self.t

    def drive(self):
        if isinstance(self.flight, TakingOff):
            info = self._info()
            if not (info & BIT_HL_ACTIVE and info & BIT_HL_FINISHED):
                return []
            self._in_the_air()
            if isinstance(self.goal, Land):  # asked for while it took off
                self.land_now()
        if isinstance(self.flight, Air) and self.truth.robot(self.entity, "touching_static"):
            self.eased_until = self.t + self.EASE_S
        if self.t < self.eased_until and isinstance(self.goal, (ToPoints, Rotate, Speed)):
            self.z_t = self.t
            return [self._command(0.0, 0.0, 0.0)]  # it touched something: it stops pushing for a moment
        return super().drive()

    def _command(self, vx, vy, wz) -> dict:
        """The setpoint that moves the drone at the body-frame velocity (vx, vy) and holds `z_goal`, by the truth: the
        estimate's velocity now plus the true error, in the estimate's axes."""
        pose, st = self.pose(), self.st
        c, s = math.cos(pose[3]), math.sin(pose[3])
        want = np.array([c * vx - s * vy, s * vx + c * vy,  # in the world; the height's loop on the truth
                         float(np.clip(self.KZ * (self.z_goal - pose[2]), -self.VZ_CMD, self.VZ_CMD))])
        moved = self.p_prev is not None and self.t > self.t_prev
        true_v = (pose[:3] - self.p_prev) / (self.t - self.t_prev) if moved else np.zeros(3)
        self.p_prev, self.t_prev = pose[:3].copy(), self.t
        d = math.radians(float(st.get("stateEstimate.yaw", 0.0))) - float(pose[3])  # the estimate's axes, turned
        cd, sd = math.cos(d), math.sin(d)
        ex, ey, ez = want - true_v
        return {"verb": "send_velocity_world_setpoint",
                "vx": float(st.get("stateEstimate.vx", 0.0)) + cd * ex - sd * ey,
                "vy": float(st.get("stateEstimate.vy", 0.0)) + sd * ex + cd * ey,
                "vz": float(st.get("stateEstimate.vz", 0.0)) + ez, "yawrate": math.degrees(wz)}

    def velocity(self, vx, vy, vz, wz):
        self.z_goal += vz * min(0.25, self.t - self.z_t)
        self.z_t = self.t
        return [self._command(vx, vy, wz)]

    def halt(self):
        self.last_sent = None
        if isinstance(self.flight, Landing):  # a stop gives the landing up
            self._in_the_air()
        if not isinstance(self.flight, Air):
            return []
        self.z_t = self.t
        return [self._command(0.0, 0.0, 0.0)]

    def idle(self):
        if isinstance(self.flight, Air):
            self.z_t = self.t
            return [self._command(0.0, 0.0, 0.0)]
        return []

    def land_now(self):
        """On the ground it has arrived. In the air the landing begins; one under way goes on, and one asked for in the
        take-off begins at its end (`drive`)."""
        if isinstance(self.flight, Ground):
            self._to(Arrived(self.goal.verb))
        elif isinstance(self.flight, Air):
            self._to_flight(Landing(self.pose()[:2].copy()))
            self.z_t = self.t
        return []

    def landing(self):
        """cflib's MotionCommander's landing: down by velocity setpoints to the floor, holding the place the landing
        began over by the truth (over a plain pad the Flow deck sees nothing to track, and the estimate lets the drone
        drift while it comes down), then a stop setpoint, which stops the motors, and the low level's priority
        released."""
        pose = self.pose()
        if pose[2] <= self.TOUCH_Z:
            self._to_flight(GROUND)
            self._to(Arrived(self.goal.verb))
            return [{"verb": "send_stop_setpoint"}, {"verb": "send_notify_setpoint_stop"}]
        self.z_goal = max(self.z_goal - self.LAND_MPS * min(0.25, self.t - self.z_t), 0.0)
        self.z_t = self.t
        v = np.clip(self.LAND_KP * (self.flight.xy - pose[:2]), -self.LAND_VMAX, self.LAND_VMAX)
        c, s = math.cos(pose[3]), math.sin(pose[3])
        return [self._command(c * v[0] + s * v[1], -s * v[0] + c * v[1], 0.0)]
