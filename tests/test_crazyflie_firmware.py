"""The Crazyflie's firmware in the loop, PR 1's tests, in four parts:
the program on its own (the lockstep port), the world's side (the exchange's mirror, the bench: boot, determinism,
hover and faults), the chips, and the drone's libm.

The build: every test that runs the firmware or reads its tables takes the `firmware_build` fixture, which makes the
current key's build (rtb/robots/crazyflie/build.py's `build`: Docker, about two minutes, once per key; test workers that
ask at once take turns) when the cache does not have it. That holds at every level of `rtb dev test` and in a plain
pytest: a build that cannot be made (no Docker, a failing stage) fails each of those tests with its reason, never a
skip.

Kinds: the contracts (`pytest.mark.contract`) are the tables, the exchange's mirror, the transport and libm; the rest
are end-to-end tests at firmware level, at every level of `rtb dev test` (rtb/testing/suite.py: none boots a stack),
parallel and a few seconds each. The file's engine marker is `mujoco` (tests/conftest.py): the bench steps MuJoCo, and the suite counts a skip
there as broken.

The tables: the host builds carry the drone's own (design §1, step 3). The parameters and logs (names, groups, type
bytes with their flags, order, TOC CRCs and defaults), the deck drivers, the deck discovery backends and the event
triggers of the static Linux and Windows programs equal those of Bitcraze's ARM build. firmware/crazyflie/build.sh
checks this when it builds, and fails the stage otherwise; this test reads the tables the build wrote for the current
key."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import signal
import struct
import subprocess
import sys
import tracemalloc
from pathlib import Path

import c_header
import pytest

from rtb.hosts import firmware as host
from rtb.hosts.firmware import FirmwareFailure
from rtb.robots.crazyflie import build as crazyflie_build
from rtb.robots.crazyflie import firmware as cf
from rtb.robots.crazyflie.bench import Bench

BUILDS = ("arm", "linux", "windows")
TABLES = ("param", "log", "deck_drivers", "deck_backends", "event_triggers")


@pytest.fixture(scope="session")
def firmware_build() -> Path:
    """The current key's build, made now if the cache does not have it (the module's text): its directory."""
    return crazyflie_build.build()


def _toc_module():
    spec = importlib.util.spec_from_file_location("rtb_cf_toc", crazyflie_build.FIRMWARE / "tools" / "toc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.contract
def test_host_tables_equal_the_arm_build(firmware_build):
    t = {b: json.loads((firmware_build / f"toc-{b}.json").read_text(encoding="utf-8")) for b in BUILDS}
    diff = _toc_module().first_difference
    for b in ("linux", "windows"):
        for k in TABLES:
            d = diff(t["arm"][k], t[b][k], k)
            assert d is None, f"the {b} build's tables differ from the ARM build's at {d}"
    assert t["arm"]["param"]["variables"] and t["arm"]["log"]["variables"], "the ARM build has no tables"


# ---- The program on its own: the lockstep port, the clock and the exchange's standalone mode ----
#
# Started with no exchange arguments and --ticks N, the program boots, runs its FreeRTOS scheduler in lockstep to tick
# boundary N (N ms of simulated time) and stops with exit code 0, printing a hash of every DONE record it wrote
# (bsp/exchange.h). Two runs give the same line. Alone, GO stays all zero and DONE goes nowhere: the chips read zeros and
# no VL53L1x measurement is answered, so the drone never gets to fly. That is enough to check the port with; the flight
# loop's own checks belong to the bench.

ALONE_TICKS = 10_000  # 10 s of simulated time
STOPPED = re.compile(r"^cf2-rtb stopped at tick (\d+): done-hash ([0-9a-f]{16}), (\d+) task switches$", re.M)


def test_the_scheduler_runs_alone_to_a_given_time_the_same_every_time(firmware_build):
    program = firmware_build / ("cf2-rtb.exe" if sys.platform == "win32" else "cf2-rtb")
    from rtb.hosts.x86 import command

    runs = [subprocess.Popen([*command(program), "--ticks", str(ALONE_TICKS)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True) for _ in range(2)]
    try:
        ended = [r.communicate(timeout=60) for r in runs]  # a firmware that stops moving its clock never ends: hung
    finally:
        for r in runs:
            if r.poll() is None:
                r.kill()
                r.wait()
    lines = []
    for r, (out, err) in zip(runs, ended):
        assert r.returncode == 0, f"exit {r.returncode}: {err[-2000:]}"
        assert "scheduler starts at 0 ns" in err, err[-2000:]
        m = STOPPED.search(out)
        assert m, out
        assert int(m.group(1)) == ALONE_TICKS
        assert int(m.group(3)) > 0, "no task ever switched"
        lines.append(m.group(0))
    assert lines[0] == lines[1], f"two runs differ: {lines}"


# ---- The world's side: the exchange's mirror, the bench, determinism, hover and faults ----
#
# The bench (rtb/robots/crazyflie/bench.py) runs the firmware of the current key (rtb dev assets --only
# crazyflie-firmware; the world image's own on Linux) with the models and the replays the kit will use, through the
# world's radio and RTB's CRTP client. Limits are the design's (§8); they are never loosened.

EXCHANGE_H = crazyflie_build.FIRMWARE / "bsp" / "exchange.h"
TRANSPORT_H = crazyflie_build.COMMON / "rtb_transport.h"
RECORDS = {"rtb_vl53_answer": cf.VL53_ANSWER, "rtb_go": cf.GO, "rtb_motor_channel": cf.MOTOR_CHANNEL,
           "rtb_done": cf.DONE, "rtb_persist": cf.PERSIST, "rtb_exchange": cf.EXCHANGE}
HOVER_Z, HOLD_M, HOLD_S = 0.5, 0.05, 5.0  # design §8: a takeoff to 0.5 m holds its height within +-5 cm for 5 s
# When the hold starts, from the takeoff command: 2026.08's z position integrator ends the 2 s takeoff
# wound up to about 0.16 m/s and unwinds by about 0.02 m/s each second (16 seeds, PR 1's repair), so the drone settles
# in some 10 s; the hold measures it after that, with the firmware's defaults untouched.
SETTLE_S = 15.0
# The sensors' noise: each seed one drone. One drone is the test; flying every seed is a sweep (rtb/testing/suite.py).
# Seed 4 is the one whose place wandered most on the old configuration (below).
HOVER_SEED = 4
# How far the drone may wander from where the hold starts. Its place is 2026.08's own Kalman filter integrating the Flow
# deck's count noise (now BatDeck's measurement, rtb/robots/crazyflie/sensing.py) into an xy random walk that nothing
# corrects: flow gives velocity only, and posCtl's x and y Ki are 0. No measured hover drift of a real Flow-deck
# Crazyflie is published; the one real flight that shows its place, Bitcraze's Discussion #2118 (a 2.1 Brushless on a
# Flow deck), held within about +-10 cm, so the 5 s hold must stay within 10 cm of where it began.
PLACE_M = 0.10
# With the camera deck's 5 g and its owner's saved thrust base (crazyflie.firmware.SAVED_PARAMS; 16 November 2026) the
# 16 drones of seeds 0-15 wandered 3.1 to 7.2 cm (mean 5.7 cm); at 32.9 g on the default base, seed 4 wandered
# 10.16 cm (mean 6.2 cm), the tail of that random walk. BatDeck's figure is an upper bound on the noise, so a real
# drone may wander less; the noise is not tuned to pass.
YAW_HOLD_DEG = 5.0  # RTB's: a yaw torque mixed the wrong way runs away by tens of degrees in a second
ROLL_STEP_DEG = 2.0  # a roll past this is the manoeuvre's: the hover's own stays under 1 degree
# cflib's reboot to the firmware, as the nRF51's main.c handleBootloaderCmd takes it: RESET_INIT, then RESET (to the
# firmware, not the bootloader)
RESET_INIT, RESET_TO_FIRMWARE = bytes([0xFF, 0xFE, 0xFF]), bytes([0xFF, 0xFE, 0xF0, 0x01])
# The rest of cflib's PowerSwitch (cflib/utils/power_switch.py), as it sends them on a link, CRTPPacket(0xFF, [0xFE,
# cmd] + data): reboot_to_bootloader's RESET (data 0), stm_power_down's SYSOFF, stm_power_up's SYSON and
# platform_power_down's ALLOFF. stm_power_cycle is SYSOFF, 1 s, SYSON.
RESET_TO_BOOTLOADER = bytes([0xFF, 0xFE, 0xF0, 0x00])
ALLOFF, SYSOFF, SYSON = bytes([0xFF, 0xFE, 0x01]), bytes([0xFF, 0xFE, 0x02]), bytes([0xFF, 0xFE, 0x03])
POWER_CYCLE_S = 1.0  # stm_power_cycle's time.sleep(1)
# chips/nrf51.c's messages for its power steps (the fault's message): the STM32 held in reset, and released
STM32_STOPS, STM32_STARTS = "nRF51: SysRunning -> SysBootSetup", "nRF51: SysBootSetup -> SysRunning"
NRF_RESETS = "nRF51: reset (ESB bootloader RESET)"


@pytest.mark.contract
def test_the_exchange_mirror_is_the_header():
    """The world's records (rtb/robots/crazyflie/firmware.py) are exchange.h's, field by field and offset by offset,
    with its constants: the contract between the world and the firmware's board layer (tests/c_header.py)."""
    header = c_header.read(EXCHANGE_H, RECORDS)
    differ = c_header.mirror_differences(header, RECORDS)
    assert not differ, "the mirror is not exchange.h's:\n  " + "\n  ".join(differ)
    names = header.names
    same = {"RTB_EXCHANGE_MAGIC": cf.MAGIC, "RTB_ESB_MAX": cf.ESB_MAX,
            "RTB_VL53_COUNT": cf.VL53_COUNT, "RTB_MOTOR_COUNT": cf.MOTOR_COUNT, "RTB_MESSAGE_MAX": cf.MESSAGE_MAX,
            "RTB_TIM_COUNTING": cf.TIM_COUNTING, "RTB_TIM_OUTPUT": cf.TIM_OUTPUT,
            "RTB_TIM_MAIN_OUTPUT": cf.TIM_MAIN_OUTPUT, "RTB_PERSIST_EEPROM": cf.PERSIST_EEPROM,
            "RTB_PERSIST_NZDS": cf.PERSIST_NZDS, "RTB_PERSIST_NRF51": cf.PERSIST_NRF51,
            "RTB_STATUS_RUNNING": cf.RUNNING, "RTB_STATUS_ASSERT": cf.ASSERT, "RTB_STATUS_WATCHDOG": cf.WATCHDOG,
            "RTB_STATUS_RESET": cf.RESET, "RTB_STATUS_BOOTLOADER": cf.BOOTLOADER, "RTB_STATUS_POWER": cf.POWER,
            "RTB_STATUS_OFF": cf.OFF, "RTB_STATUS_RELEASED": cf.RELEASED, "RTB_POWER_STM32": cf.POWER_STM32,
            "RTB_FAULT_INT3_CHATTER": cf.FAULT_INT3_CHATTER, "RTB_VL53_FLOW": cf.VL53_FLOW,
            "RTB_VL53_FRONT": cf.VL53_FRONT, "RTB_VL53_BACK": cf.VL53_BACK, "RTB_VL53_UP": cf.VL53_UP,
            "RTB_VL53_LEFT": cf.VL53_LEFT, "RTB_VL53_RIGHT": cf.VL53_RIGHT, "RTB_VL53_VALID": cf.VL53_VALID,
            "RTB_VL53_NO_TARGET": cf.VL53_NO_TARGET, "RTB_LED_BLUE_L": cf.LED_BLUE_L,
            "RTB_LED_GREEN_L": cf.LED_GREEN_L, "RTB_LED_RED_L": cf.LED_RED_L, "RTB_LED_GREEN_R": cf.LED_GREEN_R,
            "RTB_LED_RED_R": cf.LED_RED_R, "RTB_EXIT_STOPPED": cf.EXIT_STOPPED, "RTB_GO_STOP": cf.GO_STOP,
            "RTB_LAUNCHER_COCKED": cf.LAUNCHER_COCKED, "RTB_LAUNCHER_CHAMBERED": cf.LAUNCHER_CHAMBERED,
            "RTB_DECK_LAUNCHER": cf.DECK_LAUNCHER}
    assert {k: names.get(k) for k in same} == same
    code = re.search(r"#define\s+RTB_EXIT_CODE\(status\)\s+\((\d+) \+ \(status\)\)",
                      EXCHANGE_H.read_text(encoding="utf-8"))
    assert code and int(code.group(1)) == cf.EXIT_BASE, "RTB_EXIT_CODE(status) is EXIT_BASE + status"
    from rtb.robots.crazyflie import launcher as crazyflie_launcher

    assert (crazyflie_launcher.COCKED, crazyflie_launcher.CHAMBERED) == (cf.LAUNCHER_COCKED, cf.LAUNCHER_CHAMBERED)
    assert cf.HEADER.struct.unpack(cf.layout(0, cf.DECK_LAUNCHER).header(1))[7] == cf.DECK_LAUNCHER
    lay = cf.layout(0)
    assert (lay.size, lay.go, lay.done, lay.status, lay.exit_base, lay.exit_stopped) == (
        cf.EXCHANGE.size, cf.GO_AT, cf.DONE_AT, cf.DONE_AT + cf.DONE.offset["status"], cf.EXIT_BASE, cf.EXIT_STOPPED)
    assert len(lay.header(1)) == cf.GO_AT
    assert cf.HEADER.struct.unpack(lay.header(1))[1] == lay.size


def test_a_tick_log_reads_back_as_written_and_its_memory_does_not_grow_with_the_run(tmp_path):
    """The log compresses each record as it comes, into a file: 20,000 ticks of 300 bytes that do not compress take
    the memory of a few, where the log kept every line's text to the end. It saves what is written so far, and goes
    on; what is saved reads back record by record, and `sha16` is its text's."""
    rng = random.Random(0)
    records = [(n, {"i": rng.randbytes(150).hex(), "p": "const"}) for n in range(20_000)]
    log = host.TickLog()
    try:
        for n, fields in records[:100]:
            log.write(n, fields)
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        for n, fields in records[100:10_000]:
            log.write(n, fields)
        grown = tracemalloc.get_traced_memory()[0] - before
        tracemalloc.stop()
        half, whole = tmp_path / "half.log", tmp_path / "whole.log"
        log.save(half)
        for n, fields in records[10_000:]:
            log.write(n, fields)
        log.save(whole)
        sha16 = log.sha16
    finally:
        log.close()
    assert grown < 100_000, f"{grown} bytes more after 9,900 records of 300 bytes"
    assert list(host.TickLog.read(half)) == records[:10_000] and list(host.TickLog.read(whole)) == records
    assert hashlib.sha256(gzip.decompress(whole.read_bytes())).hexdigest()[:16] == sha16


@pytest.mark.contract
def test_the_host_speaks_the_transport_header():
    """rtb/hosts/firmware.py is firmware/common/rtb_transport.h's world side, for any robot's records: its stop, and
    the command line it starts a program with on this platform."""
    text = TRANSPORT_H.read_text(encoding="utf-8")
    stop = re.search(r"^#define\s+RTB_TRANSPORT_STOP\s+(\S+)\s*$", text, re.M)
    assert stop and c_header.c_int(stop.group(1), {}) == host.STOP_SEQ, "RTB_TRANSPORT_STOP is the host's STOP_SEQ"
    ex = (host._LinuxExchange if os.name == "posix" else host._WindowsExchange)(64)
    try:
        flags = [a for a in ex.argv() if a.startswith("--")]
    finally:
        ex.close()
    assert flags and all(f"{f} " in text for f in flags), f"rtb_transport.h's command line has not {flags}"


def _bench(firmware_build: Path, **kw) -> Bench:
    """A bench on the current key's build (the fixture's directory)."""
    return Bench(program_path=firmware_build / ("cf2-rtb.exe" if os.name == "nt" else "cf2-rtb"), **kw)


BOOT_BLOCK = 7  # the log block _booted watches sys.canfly in
BOOT_PARAMS = ("deck.bcFlow2", "deck.bcMultiranger", "system.selftestPassed")


def _booted(b, since: int = 0) -> int:
    """Steps a bench from the power-on at tick `since` until the drone is ready to fly (design §8's boot), every
    condition by T_boot: its first ACK on the link (RADIO_READY), the self-test passed on its console with both decks
    found (the parameters, over CRTP), its sensors calibrated (the stabilizer loop starts) and its supervisor's
    `sys.canfly` (a log block). The parameters and the block are asked for once the self-test has passed: the firmware
    tells the nRF51 RADIO_READY only after it (system.c systemTask), and the nRF51 forwards nothing before, which a
    link that stayed up through a SYSON meets (a link opened at an nRF51 power-on meets it at its first ACK). Returns
    the tick it was ready at."""
    end = since + round(cf.T_BOOT_S * 1000)
    console = b.client.console
    passed, started = console.count("Self test passed!"), console.count("Starting stabilizer loop")

    def left() -> float:
        return (end - b.n) / 1000

    b.until(lambda: b.radio.state == "link", left())
    b.until(lambda: b.client.console.count("Self test passed!") > passed, left())
    b.client.latest.pop("sys.canfly", None)
    b.client.log_block(BOOT_BLOCK, ["sys.canfly"], 10)
    for name in BOOT_PARAMS:
        b.client.values.pop(name, None)  # a previous boot's
        b.client.read_param(name)
    ready = b.until(lambda: all(n in b.client.values for n in BOOT_PARAMS) and b.client.latest.get("sys.canfly") == 1
                    and b.client.console.count("Starting stabilizer loop") > started, left())
    assert {n: b.client.values[n] for n in BOOT_PARAMS} == dict.fromkeys(BOOT_PARAMS, 1), b.client.values
    return ready


def test_the_drone_boots_by_t_boot(firmware_build):
    with _bench(firmware_build, seed=0) as b:
        ready = _booted(b)
        b.client.request_toc_info(2)
        b.client.request_toc_info(5)
        b.until(lambda: len(b.client.toc_info) == 2, 0.5)
        b.client.check_toc()
        b.stop()
    print(f"RADIO_READY at tick {b.radio.contact}, ready to fly at tick {ready}; T_boot {cf.T_BOOT_S} s")


def _takeoff(b) -> None:
    """Boot, then take off to HOVER_Z in 2 s and wait 1 s more, logging the estimate's position at 50 Hz."""
    _booted(b)
    b.client.log_block(1, ["stateEstimate.x", "stateEstimate.y", "stateEstimate.z"], 20)
    b.client.takeoff(HOVER_Z, 2.0)
    b.run(3.0)


def _hold(b, seconds: float) -> list:
    """Steps for `seconds`: each tick's (true position, true roll, pitch and yaw)."""
    trace = []
    for _ in range(round(seconds * 1000)):
        b.step()
        trace.append((b.position(), b.rpy()))
    return trace


def test_two_runs_are_equal_and_both_replays_reproduce_one(firmware_build, tmp_path):
    runs = []
    for i in range(2):
        with _bench(firmware_build, seed=4, flight=True) as b:
            _takeoff(b)
            start = b.n
            b.client.land(0.0, 2.0)
            trace = _hold(b, 3.0)
            b.stop()
            out = tmp_path / str(i)
            out.mkdir()
            b.save(out)
        runs.append((json.loads((out / "fw-report.json").read_text())["log_sha16"], start, trace))
    assert runs[0][0] == runs[1][0], "two runs' fw.log differ"
    start, want = runs[0][1], [p for p, _ in runs[0][2]]
    assert all((a == w).all() for (a, _), w in zip(runs[1][2], want)), "two runs' trajectories differ"
    for mode in ("motor", "firmware"):
        with _bench(firmware_build, seed=4, flight=True, replay=mode, log=tmp_path / "0" / "fw.log") as b:
            b.run(start / 1000)
            got = [p for p, _ in _hold(b, len(want) / 1000)]
            if mode == "firmware":
                b.stop()
        assert all((g == w).all() for g, w in zip(got, want)), f"the {mode} replay's trajectory differs"


def test_a_takeoff_holds_its_height_and_place_and_a_roll_step_goes_the_mixed_way_with_yaw_held(firmware_build):
    """One flight. The true body's height and place over the hold, which starts SETTLE_S after the takeoff command. A
    failure also says where the firmware's own height estimate and target were over it, and its z position integrator
    (the velocity it adds) at the hold's start and end.

    Then sideways to the left (+y): the drone first rolls left side down (a negative roll, with x forward, y left and z
    up) to speed up that way, before it rolls back to stop, and gets there with its heading held: M1..M4's places and
    turns as the firmware's mixer has them. Seen in the first roll past ROLL_STEP_DEG of the whole manoeuvre."""
    with _bench(firmware_build, seed=HOVER_SEED, flight=True) as b:
        _booted(b)
        b.client.log_block(1, ["stateEstimate.x", "stateEstimate.y", "stateEstimate.z"], 20)
        b.client.log_block(2, ["ctrltarget.z", "posCtl.Zi"], 20)
        b.client.takeoff(HOVER_Z, 2.0)
        b.run(SETTLE_S)
        start = b.n
        trace = _hold(b, HOLD_S)
        held = [row for ms, row in b.client.rows[2] if ms >= start]
        estimates = [row["stateEstimate.z"] for ms, row in b.client.rows[1] if ms >= start]
        y0, yaw0 = b.position()[1], b.rpy()[2]
        b.client.go_to(0.0, 0.5, 0.0, 0.0, 1.5, relative=True)
        step = _hold(b, 2.5)
        b.stop()
    x0, y0_hold = trace[0][0][:2]
    z = [p[2] for p, _ in trace]
    drift = max(math.hypot(p[0] - x0, p[1] - y0_hold) for p, _ in trace)
    firmware = (f"the firmware's estimate {sum(estimates) / len(estimates):.4f} m on average against its target "
                f"{sum(r['ctrltarget.z'] for r in held) / len(held):.4f} m, its z integrator "
                f"{held[0]['posCtl.Zi']:.3f} to {held[-1]['posCtl.Zi']:.3f} m/s")
    print(f"seed {HOVER_SEED}: height {min(z):.4f} to {max(z):.4f} m, drift {drift:.4f} m over {HOLD_S} s; {firmware}")
    assert max(abs(v - HOVER_Z) for v in z) <= HOLD_M, (
        f"height {min(z):.4f} to {max(z):.4f} m over {HOLD_S} s, drift {drift:.4f} m; {firmware}")
    assert drift <= PLACE_M, f"drifted {drift:.4f} m over {HOLD_S} s; {firmware}"
    rolls = [math.degrees(r[0]) for _, r in step]
    first = next((v for v in rolls if abs(v) > ROLL_STEP_DEG), None)
    assert first is not None and first < 0, (
        f"the first roll past {ROLL_STEP_DEG} deg was {first}; roll {min(rolls):.1f}..{max(rolls):.1f} deg")
    assert step[-1][0][1] - y0 > 0.4, f"went {step[-1][0][1] - y0:.3f} m to the left"
    yaws = [math.degrees(r[2] - yaw0) for _, r in step]
    assert max(abs(v) for v in yaws) <= YAW_HOLD_DEG, f"yaw {min(yaws):.1f}..{max(yaws):.1f} deg"


ENDLESS_HOVER_S = 10.0  # how long each battery is flown: the real one's reading falls by tenths of a volt in it


def test_the_firmware_reads_an_endless_battery_as_full_through_a_hover_and_the_real_one_falling(firmware_build):
    """The robot option `battery: endless` at the firmware's own reading (`pm.vbat`, from the nRF51's ADC): one hover
    on each battery, the same seed. The real one's voltage falls through it as its charge is used; the endless one's is
    at the hover's end what it was at its start, to the ADC's step (5.3 mV), and the drone flies the same."""
    ends = {}
    for endless in (False, True):
        with _bench(firmware_build, seed=HOVER_SEED, flight=True, endless_battery=endless) as b:
            _takeoff(b)
            b.client.log_block(2, ["pm.vbat"], 100)
            b.run(1.0)
            start = b.client.latest["pm.vbat"]
            b.run(ENDLESS_HOVER_S)
            ends[endless] = (start, b.client.latest["pm.vbat"], b.position()[2], b.drone.battery.used)
            b.stop()
    (real0, real1, real_z, real_used), (endless0, endless1, endless_z, endless_used) = ends[False], ends[True]
    print(f"over {ENDLESS_HOVER_S} s of hover: the real battery {real0:.3f} to {real1:.3f} V ({real_used:.3f} of its "
          f"charge used), the endless one {endless0:.3f} to {endless1:.3f} V")
    assert real0 - real1 > 0.03 and real_used > 0.025, ends
    assert abs(endless1 - endless0) < 0.012 and endless_used == 0.0, ends  # two steps of the ADC
    assert abs(real_z - HOVER_Z) <= HOLD_M and abs(endless_z - HOVER_Z) <= HOLD_M, ends


POLLED_S = 0.5  # how long the boot-loop is watched: the drone is down from 0.5 m in about 0.32 s


def test_an_assert_drops_the_drone_and_it_stays_down_while_polled(firmware_build):
    """An assert in flight (system.doAssert) stops the motors and the drone falls. The firmware restarts, but the nRF51
    keeps forwarding every poll at once to the STM32 it did not see reset (nRF firmware 36f2845), and each boot's
    5-deep delivery queue fills before its CRTP task drains it: every boot asserts again at radiolink.c:171 while the
    client polls (design §3, faults). Once the client closes its link, the next boot comes up, reports the assert it
    resumed from and fails its self-test on it (2026.08's cfAssertNormalStart: grounded, as on the drone). A reboot
    through the nRF51, as cflib makes one, clears that: the nRF51 resets and takes the STM32's supply with it, so the
    boot after is a power-on, the snapshot lost, ready to fly by T_boot."""
    with _bench(firmware_build, seed=3, flight=True) as b:
        _takeoff(b)
        b.client.write_param("system.doAssert", 1)
        b.until(lambda: b.board.faults, 0.5)
        first = b.board.faults[0]
        assert first["status"] == "assert" and first["message"].endswith("system.c:438"), first  # doAssertCallback
        duty = max(b.done.duty)
        for _ in range(round(POLLED_S * 1000)):
            b.step()
            duty = max(duty, *b.done.duty)
        assert duty == 0.0, f"a motor ran at duty {duty} after the assert"
        assert b.position()[2] < 0.05, f"still at {b.position()[2]:.3f} m"
        loop = b.board.faults[1:]
        assert len(loop) > 2, loop
        assert all(f["status"] == "assert" and f["message"].endswith("radiolink.c:171") for f in loop), loop

        b.disconnect()
        faults, heard = len(b.board.faults), len(b.client.console)
        b.run(cf.T_BOOT_S)
        assert len(b.board.faults) == faults, b.board.faults[faults:]
        b.reconnect()
        b.until(lambda: b.radio.state == "link", 0.5)
        b.client.read_param("system.selftestPassed")
        b.until(lambda: "system.selftestPassed" in b.client.values, 0.5)
        assert b.client.values["system.selftestPassed"] == 0
        assert "SYS: cfAssertNormalStart [FAIL]" in b.client.console[heard:], b.client.console[heard:]

        b.client.out.extend([RESET_INIT, RESET_TO_FIRMWARE])
        on = _rebooted(b, faults)
        b.reconnect()
        _booted(b, since=on)
        b.stop()
    assert len(b.board.faults) == faults + 2, b.board.faults[faults:]


HOLDS_MS = (64, 128, 256, 512, 1024, 1024)  # chips/nrf51.c's hold after each failed start in a row


def test_each_failed_start_in_a_row_holds_the_stm32_twice_as_long_up_to_a_limit(firmware_build):
    """A drone that asserts while polled starts again at once, as a drone that had booted does, and each start after it
    fails 9 ms in. From there RTB holds the STM32 in reset for HOLDS_MS in turn: the nRF51 alone answers the radio, the
    motors are off and nothing more is listed as a fault, so a client can't have the world start a program every few
    ms (main started one every 9 ms, which a wall-clock run could not keep up with: `world_lag`, the run void for the
    solver's own fault). cflib's stm_power_cycle, sent as the longest hold starts, finds the drone as ever: the STM32
    starts 350 ms after SYSON and is ready to fly by T_boot from there. That run counts as a good start: the next
    fault's restart is at once again."""
    with _bench(firmware_build, seed=0) as b:
        _booted(b)
        b.client.write_param("system.doAssert", 1)
        held = []
        while len(b.board.faults) < len(HOLDS_MS) + 2:
            d = b.step()
            if b.board.faults and d.power == 0 and d.status == cf.RUNNING:
                held.append(d)
            assert b.n < 10_000, b.board.faults
        ticks = [f["tick"] for f in b.board.faults]
        boot, *after = (y - x for x, y in zip(ticks, ticks[1:]))
        assert after == [hold + 1 + boot for hold in HOLDS_MS], (boot, after)  # it starts at the tick after the hold's
        assert b.board.fw.boots == 1 + len(ticks) + len(HOLDS_MS), b.board.fw.boots
        assert len(held) == sum(HOLDS_MS) and all(max(d.duty) == 0.0 and d.ack is not None for d in held), len(held)
        assert b.radio.state == "link"

        b.client.out.append(SYSOFF)
        b.run(POWER_CYCLE_S)
        b.client.out.append(SYSON)
        asked = b.n
        on = _powered_on(b, len(ticks), 0.5)
        assert 350 <= on - asked <= 360, f"the STM32 powered on {on - asked} ms after SYSON"
        _booted(b, since=on)
        b.client.write_param("system.doAssert", 1)
        b.until(lambda: len(b.board.faults) == len(ticks) + 3, 0.5)
        again = [f["tick"] for f in b.board.faults[-2:]]
        assert again[1] - again[0] == boot, b.board.faults[-3:]
        b.stop()


def test_syson_and_sysoff_in_turn_start_the_stm32_no_oftener_than_a_boot_loop_does(firmware_build):
    """A client that switches the STM32 off and on again and again, each before the other's next step (SYSOFF and SYSON
    every 3 ms): the drone's first stop and start are at once, and from there each run, too short to pass its
    self-test, is followed by the hold above. During one the nRF51 steps its power state with no program ended, so the
    second of it starts few (main started one at every switch)."""
    with _bench(firmware_build, seed=0) as b:
        _booted(b)
        for k in range(330):
            b.client.out.append((SYSOFF, SYSON)[k % 2])
            b.run(0.003)
        b.stop()
        assert b.board.fw.boots <= 12, (b.board.fw.boots, b.board.faults[:6])  # a hold's and the STM32's, 6 times at most
        assert len(b.board.faults) >= 3 and all(f["status"] == "power" for f in b.board.faults), b.board.faults


def _powered_on(b, faults: int, timeout_s: float) -> int:
    """Steps until the nRF51 releases the STM32's reset (a `power` fault after the first `faults`), within
    `timeout_s`; returns the STM32's power-on, the world tick its program starts at."""
    b.until(lambda: any(f["message"].startswith(STM32_STARTS) for f in b.board.faults[faults:]), timeout_s)
    return b.board.faults[-1]["tick"] + 1


def _rebooted(b, faults: int) -> int:
    """After cflib's reboot to the firmware (the first `faults` before it): the nRF51 resets 100 ms after RESET,
    taking the STM32's supply with it (`power`), and runs alone until its state machine powers the STM32 at its 357th
    ms (`power` again: chips/nrf51.c's Power). Returns that power-on's tick, which T_boot counts from."""
    on = _powered_on(b, faults, 1.0)
    reset, start = b.board.faults[-2:]
    assert (reset["status"], start["status"]) == ("power", "power"), b.board.faults[faults:]
    assert reset["message"].startswith(NRF_RESETS), reset
    assert start["tick"] - reset["tick"] == 357, (reset, start)
    return on


def _suspend(pid: int) -> None:
    """Freezes a process where it is: to the world, a firmware whose task spins without reading the clock."""
    if os.name == "nt":
        import ctypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = ctypes.c_void_p
        h = k.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
        assert h, f"OpenProcess {pid} failed"
        assert ctypes.WinDLL("ntdll").NtSuspendProcess(ctypes.c_void_p(h)) == 0
        k.CloseHandle(ctypes.c_void_p(h))
    else:
        os.kill(pid, signal.SIGSTOP)


@pytest.mark.parametrize("how", ["stopped", "hung", "crashed", "ended before the stop"])
def test_a_stopped_frozen_or_killed_firmware_ends_the_run(firmware_build, how):
    """The world's STOP ends the program at once with RTB_EXIT_STOPPED; a program that never answers is `hung`, one
    that exits on its own without a status `crashed`, either an invalid run with its process ended. A program found
    already ended when the world stops it is `crashed` too, with its exit code."""
    with _bench(firmware_build, seed=0) as b:
        b.run(0.2)
        proc = b.board.fw.proc
        if how == "stopped":
            b.stop()
            assert proc.returncode == cf.EXIT_STOPPED
            return
        if how == "ended before the stop":
            proc.kill()
            proc.wait()
            with pytest.raises(FirmwareFailure) as e:
                b.stop()
            assert e.value.status == "crashed" and f"({proc.returncode})" in str(e.value), e.value
            return
        if how == "hung":
            _suspend(proc.pid)
        else:
            proc.kill()
        with pytest.raises(FirmwareFailure) as e:
            b.run(0.1)
        assert e.value.status == how
        assert proc.poll() is not None, "the firmware's process outlived the failure"


# A world of its own process: it boots the firmware in a thread that then ends, as a served episode's thread does, steps
# it from another, says the program's process, and never stops or closes it
WORLD = r"""
import sys, threading
from pathlib import Path
from rtb.robots.crazyflie.bench import Bench

made = []
boot = threading.Thread(target=lambda: made.append(Bench(program_path=Path(sys.argv[1]), seed=0)))
boot.start()
boot.join()
made[0].run(0.05)
print(made[0].board.fw.proc.pid, flush=True)
sys.stdin.read()
"""
ENDS_WITH_ITS_WORLD_S = 20.0


class _Watched:
    """Another process's process, held from while it runs (so its number names no other): `ended` waits for its end."""

    def __init__(self, pid: int):
        if os.name == "nt":
            import ctypes

            self.k = ctypes.WinDLL("kernel32", use_last_error=True)
            self.k.OpenProcess.restype = ctypes.c_void_p
            self.k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            self.k.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            self.k.CloseHandle.argtypes = [ctypes.c_void_p]
            self.handle = self.k.OpenProcess(0x00100000 | 0x0001, False, pid)  # SYNCHRONIZE | PROCESS_TERMINATE
            assert self.handle, f"OpenProcess {pid} failed"
        else:
            self.fd = os.pidfd_open(pid)

    def ended(self, timeout_s: float) -> bool:
        if os.name == "nt":
            return self.k.WaitForSingleObject(self.handle, int(timeout_s * 1000)) == 0
        import select

        return bool(select.select([self.fd], [], [], timeout_s)[0])

    def close(self) -> None:
        """Ends it if it still runs, and lets go of it."""
        if os.name == "nt":
            self.k.TerminateProcess(self.handle, 1)
            self.k.CloseHandle(self.handle)
        else:
            if not self.ended(0):
                signal.pidfd_send_signal(self.fd, signal.SIGKILL)
            os.close(self.fd)


def test_a_boards_tick_is_sent_once_and_received_once_and_out_of_turn_is_refused_by_name(firmware_build):
    """A tick is in two halves (`Board.send`, `receive`), so another drone's firmware runs between them: a DONE asked
    before its GO is sent, or a second GO before the first's DONE, is refused by name, and the tick goes on as though
    neither was asked."""
    board = cf.Board(program_path=firmware_build / ("cf2-rtb.exe" if os.name == "nt" else "cf2-rtb"))
    rest = cf.Readings((0.0, 0.0, 9.81), (0.0, 0.0, 0.0), 101325.0, 25.0, 4.0)
    try:
        with pytest.raises(RuntimeError, match="^Board.receive: refused while BETWEEN$"):
            board.receive()
        board.send(rest, None)
        with pytest.raises(RuntimeError, match="^Board.send: refused while SENT$"):
            board.send(rest, None)
        done = board.receive()
        assert board.t == 1 and done.status == cf.RUNNING, (board.t, done)
        board.tick(rest, None)
        assert board.t == 2
    finally:
        board.close()


def test_a_power_on_whose_watch_fails_leaves_no_program_running(firmware_build, monkeypatch):
    """A power-on whose watch of the program it started fails (on Linux the kernel refuses the pidfd when the world's
    descriptors are all taken, EMFILE in pidfd_open(2); on Windows `OpenProcess` or the job's assignment) raises, and
    leaves no program running with the power off, where neither a kill nor a close of the firmware reaches it. The next
    power-on starts one afresh."""
    import errno

    def refused(*args):
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    program = firmware_build / ("cf2-rtb.exe" if os.name == "nt" else "cf2-rtb")
    fw, started = host.Firmware(program, cf.layout(0), []), []
    try:
        with monkeypatch.context() as m:
            m.setattr(*((host, "_job_assign") if os.name == "nt" else (host.os, "pidfd_open")), refused)
            with pytest.raises(OSError, match=os.strerror(errno.EMFILE)):
                fw.start()
        started.append(fw.proc)
        fw.kill()
        assert started[0].poll() is not None, "the program outlived its failed power-on and the firmware's kill"
        fw.start()
        assert fw.proc is not started[0] and fw.proc.poll() is None
    finally:
        fw.close()
        for proc in started:  # what a failed test left
            proc.kill()
            proc.wait()


def test_a_board_whose_first_power_on_fails_closes_its_firmware(firmware_build, monkeypatch, tmp_path):
    """A board whose first power-on fails (its watch of the program refused, as in the test above) raises from its
    making, so no one holds it to close: it closes its firmware itself, the exchange let go and the firmware's log file
    removed. Main left both for the rest of the process."""
    import errno
    import tempfile

    def refused(*args):
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # the firmware's log file, where this test sees it
    with monkeypatch.context() as m:
        m.setattr(*((host, "_job_assign") if os.name == "nt" else (host.os, "pidfd_open")), refused)
        with pytest.raises(OSError, match=os.strerror(errno.EMFILE)) as failed:
            cf.Board(program_path=firmware_build / ("cf2-rtb.exe" if os.name == "nt" else "cf2-rtb"))
    assert list(tmp_path.glob("rtb-firmware-*.log")) == [], f"its firmware's log outlived the board: {failed.value}"


def test_a_bench_whose_making_fails_once_its_board_runs_closes_the_board(firmware_build, monkeypatch, tmp_path):
    """A bench whose making fails after its board's firmware is running (here a program with no tables beside it, which
    the bench's client reads) closes the board itself, since no one holds the bench to close: its program ended and
    its firmware's log file removed. Main left the program running for the rest of the process."""
    import shutil
    import tempfile

    name = "cf2-rtb.exe" if os.name == "nt" else "cf2-rtb"
    lone, logs = tmp_path / "lone", tmp_path / "logs"
    lone.mkdir()
    logs.mkdir()
    shutil.copy2(firmware_build / name, lone / name)  # the program, and no tables beside it
    monkeypatch.setattr(tempfile, "tempdir", str(logs))  # the firmware's log file, where this test sees it
    with pytest.raises(FileNotFoundError, match="toc") as failed:
        Bench(program_path=lone / name)
    assert list(logs.glob("rtb-firmware-*.log")) == [], f"the board outlived its bench: {failed.value}"


@pytest.mark.parametrize("how", ["exits", "killed"])
def test_a_firmware_ends_with_its_world_however_the_world_ends(firmware_build, how):
    """A world's process that ends with its firmware running, never stopped or closed, leaves no program behind: one
    that returns from its main (an episode's owner that never closed its plant: two tests' worlds left a program each,
    asleep on its exchange, in every run of the suite until 23 November 2026) and one that is killed where it is. The
    program outlives the thread that started it, for as long as its world's process runs."""
    program = firmware_build / ("cf2-rtb.exe" if os.name == "nt" else "cf2-rtb")
    world = subprocess.Popen([sys.executable, "-c", WORLD, str(program)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, cwd=Path(__file__).resolve().parents[1])
    try:
        said = world.stdout.readline()
        assert said.strip().isdigit(), f"the world booted no firmware: {world.stderr.read()[-2000:] if not said else said}"
        firmware = _Watched(int(said))
        try:
            assert not firmware.ended(0), "the firmware ended while its world ran"
            if how == "exits":
                world.stdin.close()
            else:
                world.kill()
            world.wait(timeout=30)
            assert firmware.ended(ENDS_WITH_ITS_WORLD_S), f"the firmware's process outlived its world, which {how}"
        finally:
            firmware.close()
    finally:
        world.kill()
        world.wait()
        for pipe in (world.stdin, world.stdout, world.stderr):
            pipe.close()


# What a client can send in one packet, and what 2026.08 does with it. Each ended the program as RTB's failure (its
# exit 2, a signal, or a hang), and so voided the run.
WRITES = {
    "a 1-wire write": ("4e0300000000dedbb579bc32", []),  # the nRF51 answers it (chips/nrf51.c)
    "the deck controllers' update": ("4e060300000001", ["power", "power"]),  # the nRF51 cycles the power
    "a trajectory's offset that wraps": ("4e01ffffffff0e25662c86da5c", []),
    "a deck memory that is not there": ("4e050e9f7c7c3bc5aabb", ["watchdog"]),  # deckInfo() is NULL: a hard fault
    # capAngle's loop: it takes simulated time, so packets the STM32 does not take fill its syslink queue
    "a yaw too large to bring down": ("38bd93f575aef63c50940228781456f2ca20eea3b1", ["assert"]),
}


@pytest.mark.parametrize("name", WRITES)
def test_no_packet_of_a_clients_ends_the_program_as_rtbs_failure(firmware_build, name):
    """Each of WRITES, sent to a booted drone, leaves its program running or restarts the drone with the status the
    real one's end has; its client then closes its link, so a drone that faulted boots (a polled one loops). One
    whose power was cycled is ready to fly by T_boot from its power-on, for a new link."""
    packet, statuses = WRITES[name]
    with _bench(firmware_build, seed=0) as b:
        _booted(b)
        b.client.out.append(bytes.fromhex(packet))
        b.run(0.5)
        b.disconnect()
        b.run(0.1)
        seen = [f["status"] for f in b.board.faults]
        assert seen[:len(statuses)] == statuses and not b.board.off, b.board.faults[:4]
        assert statuses or not seen, b.board.faults[:4]
        if "power" in statuses:
            b.reconnect()
            _booted(b, since=b.board.faults[-1]["tick"] + 1)
            assert len(b.board.faults) == 2, b.board.faults
        b.stop()


# ---- The board's power and the nRF51's resets (design §3): cflib's PowerSwitch, the watchdog, the bootloader ----


def test_a_reboot_while_polled_ends_the_boot_loop_and_the_drone_comes_up_clean(firmware_build):
    """An assert in flight puts the drone in its boot-loop while the client polls (the assert test above). cflib's
    reboot to the firmware, sent through that link while it polls, reaches the nRF51 between boots: its main loop
    blocks for RESET's 100 ms, forwarding nothing, then it resets with the STM32's supply, runs alone, and powers the
    STM32 at its 357th ms. That boot is a power-on (PORRST, the assert's snapshot lost) behind a closed radio gate,
    which opens at its RADIO_READY: no poll reaches it early, so it neither asserts nor reports the old assert, and is
    ready to fly by T_boot from its power-on."""
    with _bench(firmware_build, seed=5, flight=True) as b:
        _takeoff(b)
        b.client.write_param("system.doAssert", 1)
        b.until(lambda: len(b.board.faults) == 5, 2 * POLLED_S)
        assert b.radio.state == "link", "the nRF51 stopped answering the boot-loop's polls"
        faults = len(b.board.faults)
        b.client.out.extend([RESET_INIT, RESET_TO_FIRMWARE])
        on = _rebooted(b, faults)
        between = b.board.faults[faults:-2]
        assert all(f["status"] == "assert" and f["message"].endswith("radiolink.c:171") for f in between), between
        heard = len(b.client.console)
        b.reconnect()
        _booted(b, since=on)
        b.stop()
    assert len(b.board.faults) == faults + len(between) + 2, b.board.faults[faults:]
    assert "cfAssertNormalStart [FAIL]" not in b.client.console[heard:], b.client.console[heard:]


@pytest.mark.parametrize("off_s", [POWER_CYCLE_S, 2.0], ids=["stm_power_cycle", "stm_power_down_then_up"])
def test_the_stm32_powered_down_and_up_boots_again(firmware_build, off_s):
    """cflib's stm_power_down (SYSOFF) holds the STM32 in reset and then cuts its supply (nRF pm.c, a step every
    3 ms), ending its program (`power`); the nRF51 alone keeps answering the radio, the link stays up, the motors are
    off and DONE says the STM32 is not powered. stm_power_up (SYSON) powers it again once the state machine has waited
    out SysOff's 350 ms (`power`), a power-on boot that is ready to fly by T_boot from it, on the same link (the nRF51
    kept its safelink state)."""
    with _bench(firmware_build, seed=0) as b:
        _booted(b)
        b.client.out.append(SYSOFF)
        b.until(lambda: b.board.faults, 0.1)
        assert b.board.faults[0]["status"] == "power" and b.board.faults[0]["message"].startswith(STM32_STOPS), (
            b.board.faults)
        down = []
        for _ in range(round(off_s * 1000)):
            down.append(b.step())
        assert len(b.board.faults) == 1, b.board.faults
        assert b.radio.state == "link", "the nRF51 alone stopped answering the radio"
        assert all(d.power == 0 and max(d.duty) == 0.0 and d.status == cf.RUNNING for d in down), down[0]
        b.client.out.append(SYSON)
        asked = b.n
        on = _powered_on(b, 1, 0.5)
        assert 350 <= on - asked <= 360, f"the STM32 powered on {on - asked} ms after SYSON"
        ready = _booted(b, since=on)
        assert b.done.power == cf.POWER_STM32
        b.stop()
    assert [f["status"] for f in b.board.faults] == ["power", "power"], b.board.faults
    print(f"SYSON at tick {asked}, the STM32 powered on at {on}, ready to fly at {ready}")


def test_platform_power_down_switches_the_drone_off(firmware_build):
    """cflib's platform_power_down (ALLOFF), as the power button: the nRF51 steps its state machine down, the STM32's
    program ending at the first step (`power`), then system-offs itself (`off`). The drone is off for the rest of the
    episode, which stays valid: no ACK, so the client's link is lost, the motors stay off, and the run stops cleanly."""
    with _bench(firmware_build, seed=0) as b:
        _booted(b)
        b.client.out.append(ALLOFF)
        b.until(lambda: b.board.off, 0.1)
        b.run(0.2)
        assert b.radio.state == "lost" and b.done.ack is None, b.radio.state
        assert max(b.done.duty) == 0.0 and b.done.power == 0, b.done
        b.stop()
    assert [f["status"] for f in b.board.faults] == ["power", "off"], b.board.faults
    assert b.board.faults[1]["tick"] - b.board.faults[0]["tick"] == 9, b.board.faults  # 3 steps, 3 ms apart


def test_reboot_to_bootloader_leaves_the_board_off(firmware_build):
    """cflib's reboot_to_bootloader (RESET_INIT, RESET with 0): the nRF51 resets into its bootloader 100 ms after RESET,
    and the firmware never runs again this episode (`bootloader`, the board off)."""
    with _bench(firmware_build, seed=0) as b:
        _booted(b)
        b.client.out.extend([RESET_INIT, RESET_TO_BOOTLOADER])
        b.until(lambda: b.board.off, 0.5)
        boots = b.board.fw.boots
        b.run(0.2)
        assert b.board.fw.boots == boots and max(b.done.duty) == 0.0
        b.stop()
    assert [(f["status"], f["message"]) for f in b.board.faults] == [
        ("bootloader", "nRF51: reset into its bootloader (ESB bootloader RESET)")], b.board.faults


class _Faults:
    """The bench's readout with GO's fault bits (cf.FAULT_*) set to `bits` from the next tick on."""

    def __init__(self, readout):
        self.readout, self.bits = readout, 0

    def readings(self, *args):
        r = self.readout.readings(*args)
        r.faults = self.bits
        return r


IWDG_MS = 189  # watchdog.c:58-72: the LSI / 32, reload 188: 189 counts of 1 ms at the LSI's 32 kHz (bsp/stdperiph.c)


def test_a_chattering_gyro_interrupt_ends_in_the_syslink_assert_before_the_watchdog(firmware_build):
    """The BMI088's INT3 line chatters (GO's FAULT_INT3_CHATTER, as a broken or noisy line would: chips/bmi088.c). Its
    EXTI interrupt (EXTI15_10_PRI, NVIC_MID_PRI) runs back to back and no task runs again, the idle task that feeds the
    IWDG (system.c vApplicationIdleHook) among them. The syslink UART's interrupt outranks it (NVIC_SYSLINK_UART_PRI)
    and keeps queueing the nRF51's frames (its battery state and RSSI every 10 ms) for the syslink task, which never
    takes them: the 8-deep delivery queue overflows and the UART's interrupt asserts (2026.08's uart_syslink.c:549,
    RTB's bsp/uart_syslink.c:204), well inside the IWDG's 189 ms. So on 2026.08 a fault on a line below the syslink
    UART's priority ends in that assert, not in the watchdog (design §3). The line is quiet after it; the client, whose
    link was closed, opens a new one into the boot-loop of the assert test, and a reboot through the nRF51 brings the
    drone back ready to fly."""
    with _bench(firmware_build, seed=6) as b:
        b.drone.readout = _Faults(b.drone.readout)
        _booted(b)
        b.disconnect()
        b.readout.bits = cf.FAULT_INT3_CHATTER
        chatter = b.n
        b.until(lambda: b.board.faults, IWDG_MS / 1000)
        b.readout.bits = 0
        fault = b.board.faults[0]
        assert fault["status"] == "assert" and fault["message"].endswith("bsp/uart_syslink.c:204"), fault
        assert fault["tick"] - chatter < IWDG_MS, fault

        b.reconnect()
        b.until(lambda: b.radio.state == "link", 0.5)
        b.client.out.extend([RESET_INIT, RESET_TO_FIRMWARE])
        on = _rebooted(b, 1)
        between = b.board.faults[1:-2]
        assert all(f["status"] == "assert" and f["message"].endswith("radiolink.c:171") for f in between), between
        b.reconnect()
        _booted(b, since=on)
        b.stop()
    assert len(b.board.faults) == 1 + len(between) + 2, b.board.faults
    print(f"the INT3 fault at tick {chatter}, the syslink assert at {fault['tick']}; ready again at power-on {on}")


# ---- The chips: every part found, the VL53L1x timing, the EEPROM and a ranger that never readies ----
#
# firmware/crazyflie/chips/ answers 2026.08's unmodified drivers at register level from GO's readings (design §2).
# These tests run on the bench above. Each says what it observes: the console and parameters over CRTP through the
# world's radio, the program's own lines (`Board.output()`), DONE's vl53_due mask, or the persist area the world keeps
# between boots.

FOUND = ("ZR2: Z-down sensor [OK]", "PMW: Motion chip id: 0x49:0xB6", "IMU: BMI088 Gyro connection [OK].",
         "IMU: BMI088 Accel connection [OK]", "IMU: BMP388 I2C connection [OK]", "SYS: NRF51 version: ",
         "EEPROM: I2C connection [OK].", "IMU: BMI088 gyro self-test [OK]", "DECK_CORE: Deck 0 test [OK].",
         *(f"MR: Init {p} sensor [OK]" for p in ("front", "back", "up", "left", "right")),
         "DECK_CORE: Deck 1 test [OK].", "SYS: Self test passed!")
RANGERS = ("flow", "front", "back", "up", "left", "right")  # chips/vl53l1x.c's names, in exchange.h's rtb_vl53 order
RANGE_LOGS = ("range.zrange", *(f"range.{p}" for p in RANGERS[1:]))  # the log variables of the six rangers' tasks
# The API's timing budgets: zranger2.c:125 sets 25 ms; multiranger.c keeps VL53L1_SetPresetMode's 41 ms
# (vl53l1_api.c:1006). The API splits a budget less its 4528 us guard into two range timeouts and encodes each as whole
# macro periods (vl53l1_core.c), each under 90 us at the VCSEL periods it programs: the duration lands within 0.2 ms.
BUDGET_MS = {"flow": 25.0, **{p: 41.0 for p in RANGERS[1:]}}
BUDGET_TOLERANCE_MS = 0.2
DURATION = re.compile(r"VL53L1x (\w+) at 0x([0-9A-F]{2}): a measurement takes (\d+\.\d{3}) ms")
MR_PERIOD_S = 0.1  # multiranger.c's mrTask reads and restarts each of its five rangers every 100 ms
CONFIG_BLOCK = struct.Struct("<IBBBffBIB")  # configblockeeprom.c's configblock_v1_s, at EEPROM address 0
EEPROM_AT = cf.PERSIST_AT + cf.PERSIST.offset["eeprom"]


def _self_tested(b, boots: int = 1) -> int:
    """Steps until the console says the self-test passed for the `boots`-th time, within T_boot of this boot."""
    return b.until(lambda: b.client.console.count("Self test passed!") == boots, cf.T_BOOT_S)


def test_every_chip_is_found_and_passes_its_self_test(firmware_build):
    """2026.08's drivers find every part and pass their tests (the console, over CRTP): the BMI088's gyro and
    accelerometer and the BMP388 on I2C3, the EEPROM, the nRF51, both decks through the nRF51's 1-wire memories, the
    Flow's VL53L1x and PMW3901, the Multi-ranger's five VL53L1x behind the PCA9534; and the deck parameters read 1."""
    with _bench(firmware_build, seed=0) as b:
        _self_tested(b)
        for name in ("deck.bcFlow2", "deck.bcMultiranger", "system.selftestPassed"):
            b.client.read_param(name)
        b.until(lambda: len(b.client.values) == 3, 0.5)
        b.stop()
    missing = [line for line in FOUND if line not in b.client.console]
    assert not missing, f"not on the console: {missing}\n{b.client.console}"
    assert b.client.values == {"deck.bcFlow2": 1, "deck.bcMultiranger": 1, "system.selftestPassed": 1}


def test_the_vl53l1x_derive_their_durations_from_the_api_timing(firmware_build):
    """Each VL53L1x times its measurement from the timeouts and VCSEL periods ST's API programmed into it, not from a
    figure of RTB's: 25 ms for the Flow's, 41 ms for the Multi-ranger's five, each at its own address after the
    drivers' address moves (the program's own lines, as each chip logs a new duration)."""
    with _bench(firmware_build, seed=0) as b:
        _self_tested(b)
        b.until(lambda: {m[0] for m in DURATION.findall(b.board.output())} == set(RANGERS), 0.1)
        found = {place: (address, float(ms)) for place, address, ms in DURATION.findall(b.board.output())}
        b.stop()
    off = {p: ms for p, (_, ms) in found.items() if abs(ms - BUDGET_MS[p]) > BUDGET_TOLERANCE_MS}
    assert not off, f"durations off the API's budgets {BUDGET_MS}: {off}"
    addresses = [a for a, _ in found.values()]
    assert len(set(addresses)) == len(RANGERS) and "29" not in addresses, f"addresses {found}"


def test_the_eeprom_keeps_what_the_firmware_wrote_through_its_ack_polls(firmware_build):
    """The EEPROM starts as its owner left it (`crazyflie.firmware.owner_eeprom`): blank but for the parameters saved in
    its storage. The first boot writes the config block, each write followed by eeprom.c's ACK poll (polls that held
    the chip busy would fail those writes and the self-test, design §2), finds the storage intact and loads the saved
    parameters from it. The drone is then rebooted as cflib reboots it (the nRF51's RESET_INIT and RESET to the
    firmware: the nRF51 resets, the STM32 unpowered with it, and powers it again) and linked again, and the second
    boot finds both intact. Observed on the console over CRTP, and in the persist area the world keeps between boots."""
    with _bench(firmware_build, seed=0) as b:
        _self_tested(b)
        b.client.out.extend([RESET_INIT, RESET_TO_FIRMWARE])
        b.until(lambda: b.board.faults, 0.5)
        eeprom = bytes(b.board.fw.region[EEPROM_AT:EEPROM_AT + cf.PERSIST_EEPROM])
        b.reconnect()  # a new link, as cflib opens one: the nRF51 rebooted with the STM32
        _self_tested(b, boots=2)
        b.stop()
    assert [f["status"] for f in b.board.faults] == ["power", "power"], b.board.faults
    first, second = b.client.console.split("is up and running!")[1:]
    assert "Storage check [OK]." in first and "Reformatting" not in first, first  # the owner's storage, kept
    saved = cf.owner_eeprom()[cf.KVE_START:]
    assert eeprom[cf.KVE_START:] == saved, "the first boot changed the owner's storage"
    block = CONFIG_BLOCK.unpack_from(eeprom)
    assert block == (0x43427830, 1, 80, 2, 0.0, 0.0, 0xE7, 0xE7E7E7E7, sum(eeprom[:CONFIG_BLOCK.size - 1]) & 0xFF), (
        f"the config block in the EEPROM: {eeprom[:CONFIG_BLOCK.size].hex()}")
    assert "CFGBLK: v1, verification [OK]" in second and "Storage check [OK]." in second, second
    assert "[FAIL]" not in second and "Reformatting" not in second, second


def _longest_gap(ticks, start: int, end: int) -> int:
    """The longest stretch of [start, end) that none of `ticks` falls in."""
    edges = [start, *sorted(t for t in ticks if start <= t < end), end]
    return max(b - a for a, b in zip(edges, edges[1:]))


def test_a_vl53l1x_that_never_readies_stalls_only_its_own_task(firmware_build):
    """The world leaves every measurement of the Flow's VL53L1x unanswered in GO, as a part whose range never comes:
    the chip never readies, zranger2.c's task polls it for ever, and everything else runs on. Observed in DONE's
    vl53_due mask (each ranger's measurements ending, by tick), a log block over CRTP (stamped in the firmware's ms,
    which are the bench's ticks in a first boot), the console and the board's faults."""
    period = round(MR_PERIOD_S * 1000)
    with _bench(firmware_build, seed=0) as b:
        dues = []  # DONE(n - 1)'s vl53_due at tick n
        readings = b.readout.readings

        def unanswered(n, truth, due, *rest):  # the world's readout, the Flow ranger's answers left out
            dues.append(due)
            return readings(n, truth, due & ~(1 << cf.VL53_FLOW), *rest)

        b.readout.readings = unanswered
        _self_tested(b)
        b.client.log_block(1, list(RANGE_LOGS), period)
        start = b.n
        b.run(10 * MR_PERIOD_S)
        end, rows = b.n, b.client.rows[1]
        b.stop()
    ends = {RANGERS[i]: [n for n, d in enumerate(dues) if d >> i & 1] for i in range(cf.VL53_COUNT)}
    assert len(ends["flow"]) == 1, f"the unanswered ranger's measurements ended at {ends['flow']}: one, then no other"
    gaps = {p: _longest_gap(ticks, start, end) for p, ticks in ends.items() if p != "flow"}
    assert all(g < 2 * period for g in gaps.values()), f"the Multi-ranger's longest gaps between measurements: {gaps}"
    assert _longest_gap([ms for ms, _ in rows], start, end) < 2 * period, f"log rows at {[ms for ms, _ in rows]}"
    assert all(row["range.zrange"] == 0 for _, row in rows), rows
    assert all(row[name] > 0 for _, row in rows[1:] for name in RANGE_LOGS[1:]), rows
    assert "Starting stabilizer loop" in b.client.console and not b.board.faults, b.board.faults


# What exchange.h's rule makes of a measurement with no target, through ST's API in the firmware: the range register
# holds 8192 minus the device status (4, MSRCNOTARGET), and the API's gain (2011, rounding: (raw * 2011 + 0x400) >> 11)
# gives the driver 8040 mm. multiranger.c sets 32767 mm for any status but valid, which range.c's float metres log one
# short.
NO_TARGET_ZRANGE_MM = ((8192 - 4) * 2011 + 0x400) >> 11
NO_TARGET_MULTI_MM = 32766


def test_a_vl53l1x_with_no_target_reads_its_empty_range_and_the_filter_leaves_it_out(firmware_build):
    """Once the drone has booted on the floor, the world answers every measurement of the Flow's VL53L1x and the
    Multi-ranger's front one with no target (exchange.h's RTB_VL53_NO_TARGET); before that, the Flow's reads the floor
    a few millimetres below and the front's the floor its cone meets some 22 cm ahead. zranger2.c logs the range ST's
    API makes of the chip's registers, 8040 mm (`NO_TARGET_ZRANGE_MM`), and its 5000 mm limit keeps it from the Kalman
    filter, whose height stays on the floor (an 8 m range taken would pull it up by metres); multiranger.c logs the
    front's status as invalid. Observed in a log block over CRTP. Left out: the first row (the Multi-ranger's first
    range after power-on is "no wrap check", which its filter drops) and the two after the change, which may carry a
    range measured before it."""
    with _bench(firmware_build, seed=0) as b:
        readings, empty = b.readout.readings, set()

        def answered(*args):  # the world's readout, the chips in `empty` finding nothing
            r = readings(*args)
            for i in empty & set(r.vl53):
                r.vl53[i] = (0.0, 0.0, r.vl53[i][2], 0.0, cf.VL53_NO_TARGET)
            return r

        b.readout.readings = answered
        _self_tested(b)
        b.client.log_block(1, ["range.zrange", "range.front", "stateEstimate.z"], 100)
        b.run(0.5)
        before = [row for _, row in b.client.rows[1][1:]]
        empty.update({cf.VL53_FLOW, cf.VL53_FRONT})
        start = len(b.client.rows[1])
        b.run(2.0)
        rows = [row for _, row in b.client.rows[1][start + 2:]]
        b.stop()
    assert before and all(row["range.zrange"] < 200 and row["range.front"] < 1000 for row in before), before
    assert rows and all(row["range.zrange"] == NO_TARGET_ZRANGE_MM and row["range.front"] == NO_TARGET_MULTI_MM
                        for row in rows), rows
    print(f"heights while empty: {[round(row['stateEstimate.z'], 3) for row in rows]}")
    assert all(abs(row["stateEstimate.z"]) < 0.1 for row in rows), rows


# ---- The drone's libm in both programs ----
#
# cf2-rtb and cf2-rtb.exe link newlib's libm, compiled for the hosts from the drone's own newlib
# (firmware/crazyflie/tools/libm.py). The builder stage runs libm's contract test (libm/check.c) on the drone's libm
# under QEMU's Cortex-M4 and on the Linux build, and fails on any difference. This runs the host build of the same
# program as this machine runs it (rtb/hosts/x86.py: natively, or under QEMU on ARM64), libm-check.exe on Windows and
# libm-check on Linux, and compares its results with the drone's, which
# libm-arm.json holds as hashes per block of records (any NaN equal to any NaN: the two FPUs' default NaNs differ in
# sign).


def _libmcheck_module():
    spec = importlib.util.spec_from_file_location("rtb_cf_libmcheck",
                                                  crazyflie_build.FIRMWARE / "tools" / "libmcheck.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.contract
def test_the_hosts_libm_gives_the_drones_bits(firmware_build, tmp_path):
    name = "libm-check.exe" if sys.platform == "win32" else "libm-check"
    program, digest = firmware_build / name, firmware_build / "libm-arm.json"
    table = tmp_path / "libm-host.bin"
    from rtb.hosts.x86 import command

    r = subprocess.run([*command(program), str(table)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"{name} exited {r.returncode}: {r.stderr[-2000:]}"
    lm = _libmcheck_module()
    arm = json.loads(digest.read_text(encoding="utf-8"))
    assert len(arm["functions"]) >= 17, f"libm-arm.json holds {len(arm['functions'])} functions"
    differ = lm.digest_differences(arm, lm.parse(table.read_bytes(), name))
    assert not differ, "this host's libm differs from the drone's:\n  " + "\n  ".join(differ)


# ---- The launcher deck: the second build, its driver, its pins and the drone holding through its shots ----
#
# The second build is Bitcraze's firmware with the launcher deck's out-of-tree driver (firmware/crazyflie/launcher/),
# made in the same stage as the first (build.sh step 7). The first is untouched by it: its tables are the ARM build's
# (above), and the second's are the first's plus the driver's group and deck driver alone.

def _launcher_bench(firmware_build: Path, **kw) -> Bench:
    name = "cf2-rtb-launcher.exe" if os.name == "nt" else "cf2-rtb-launcher"
    return Bench(**{"program_path": firmware_build / name, "fit": cf.Fit.LAUNCHER, **kw})


@pytest.mark.contract
def test_the_launcher_build_is_the_first_plus_its_driver_alone(firmware_build):
    toc = _toc_module()
    first = json.loads((firmware_build / "toc.json").read_text(encoding="utf-8"))
    second = {b: json.loads((firmware_build / f"toc-launcher-{b}.json").read_text(encoding="utf-8")) for b in BUILDS}
    for b in ("linux", "windows"):
        for k in TABLES:
            d = toc.first_difference(second["arm"][k], second[b][k], k)
            assert d is None, f"the {b} launcher build's tables differ from its ARM build's at {d}"
    assert toc.adds("launcher", "rtbLauncher", first, second["arm"]) is None
    params = {(v["group"], v["name"]) for v in second["arm"]["param"]["variables"]}
    logs = {(v["group"], v["name"]) for v in second["arm"]["log"]["variables"]}
    assert ("launcher", "fire") in params
    assert {("launcher", "ready"), ("launcher", "chambered"), ("launcher", "shots")} <= logs
    assert json.loads((firmware_build / "toc-launcher.json").read_text(encoding="utf-8")) == second["arm"]


def test_the_first_build_finds_the_launcher_deck_and_leaves_it_alone(firmware_build):
    """A drone with the deck fitted but the first build: the firmware finds a third deck it has no driver for, as
    Bitcraze's does, and boots and passes its self-test all the same; its tables are the first build's."""
    with Bench(program_path=firmware_build / ("cf2-rtb.exe" if os.name == "nt" else "cf2-rtb"), seed=0,
               fit=cf.Fit.LAUNCHER) as b:
        _booted(b)
        b.client.request_toc_info(2)
        b.client.request_toc_info(5)
        b.until(lambda: len(b.client.toc_info) == 2, 0.5)
        b.client.check_toc()
        b.stop()
    console = b.client.console
    assert "DECK_CORE: 3 deck(s) found" in console and "DECK_INFO: Warning! No driver found for deck." in console
    assert "Deck 2 test" not in console and "launcher" not in {k.split(".")[0] for k in b.client.params}


def test_a_marked_drone_boots_on_the_thrust_its_owner_saved_for_what_it_carries(firmware_build):
    """The bench's drone with the launcher deck and the marker hovers on the base thrust its owner saved for both, as
    the kit's does: the bench gave it the launcher's alone."""
    with _launcher_bench(firmware_build, seed=0, fit=cf.Fit.MARKED) as b:
        _booted(b)
        b.client.read_param("posCtlPid.thrustBase")
        b.until(lambda: "posCtlPid.thrustBase" in b.client.values, 0.5)
        b.stop()
    assert b.client.values["posCtlPid.thrustBase"] == cf.SAVED_PARAMS_MARKED[0][2] != cf.SAVED_PARAMS_LAUNCHER[0][2]


LAUNCHER_LOGS = ["launcher.ready", "launcher.chambered", "launcher.shots"]


def _fire(b, block: int = 6) -> tuple[int, dict]:
    """Fires once through the parameter, as cflib's set_value does, and steps past the driver's poll, one turn of the
    cam and the log's next row: the shots that tripped, and the log's last row."""
    before = len(b.shots)
    b.client.write_param("launcher.fire", 1)
    b.run(0.4)
    assert not b.board.last.launcher, "the cam still turns"
    return len(b.shots) - before, b.client.rows[block][-1][1]


def test_the_launcher_fires_through_its_parameter_and_logs_what_it_did(firmware_build):
    """At rest: the deck found and its driver started; each launcher.fire turns the cam once (IO1 high for about
    TURN_S) and trips the hammer once; six BBs leave, then the chamber is empty and a fire does nothing; the parameter
    reads 0 again after each. A supply pad's service then chambers a BB at once, and the next fire shoots it."""
    from rtb.robots.crazyflie.launcher import ROUNDS, TURN_S

    with _launcher_bench(firmware_build, seed=0) as b:
        _booted(b)
        assert "DECK_CORE: Calling INIT on driver rtbLauncher for deck 2" in b.client.console
        assert "DECK_CORE: Deck 2 test [OK]." in b.client.console
        b.client.log_block(6, LAUNCHER_LOGS, 10)
        b.run(0.1)
        assert b.client.rows[6][-1][1] == {"launcher.ready": 1, "launcher.chambered": 1, "launcher.shots": 0}
        shots, row = _fire(b)
        assert shots == 1 and row == {"launcher.ready": 1, "launcher.chambered": 1, "launcher.shots": 1}
        for i in range(2, ROUNDS + 1):
            shots, row = _fire(b)
            assert shots == 1 and row["launcher.shots"] == i, (i, row)
        assert row == {"launcher.ready": 0, "launcher.chambered": 0, "launcher.shots": ROUNDS}
        assert all(t.bb for _, t in b.shots)
        shots, row = _fire(b)
        assert shots == 0 and row["launcher.shots"] == ROUNDS  # not ready: dropped
        b.client.read_param("launcher.fire")
        b.until(lambda: "launcher.fire" in b.client.values, 0.2)
        assert b.client.values["launcher.fire"] == 0
        gaps = [(n1 - n0) / 1000 for (n0, _), (n1, _) in zip(b.shots, b.shots[1:])]
        b.drone.resupply()  # a supply pad's service after the cam has turned: chambered at once, and it fires again
        b.run(0.1)
        assert b.client.rows[6][-1][1] == {"launcher.ready": 1, "launcher.chambered": 1, "launcher.shots": ROUNDS}
        shots, row = _fire(b)
        assert shots == 1 and row == {"launcher.ready": 1, "launcher.chambered": 1, "launcher.shots": ROUNDS + 1}
        b.stop()
    assert all(g >= TURN_S for g in gaps), gaps
    assert "jammed" not in b.client.console


# How the drone must hold through its own shots: no tumble, still flying, and back within this of
# its height within a second.
SHOT_HOLD_M = 0.10


def test_the_drone_holds_its_hover_through_a_burst_of_its_own_shots(firmware_build):
    """Flying at 42.9 g on its owner's saved base thrust: a take-off to 1 m, ten seconds to settle, then the whole
    magazine as fast as the driver turns the cam. The recoil pitches it (the barrel lies above the centre of mass), the
    estimator and the controllers take it back: the supervisor never reports a tumble, it stays flying, and it is back
    within SHOT_HOLD_M of its height a second after the last shot."""
    from rtb.robots.crazyflie.kit import BIT_FLYING, BIT_TUMBLED
    from rtb.robots.crazyflie.launcher import ROUNDS

    with _launcher_bench(firmware_build, seed=0, flight=True) as b:
        _booted(b)
        b.client.log_block(6, LAUNCHER_LOGS, 10)
        b.client.log_block(1, ["supervisor.info", "stateEstimate.z"], 10)
        b.client.takeoff(1.0, 2.0)
        b.run(10.0)
        z0, start = b.position()[2], b.n
        for _ in range(ROUNDS):
            _fire(b)
        b.run(1.0)
        z1 = b.position()[2]
        info = [row["supervisor.info"] for ms, row in b.client.rows[1] if ms >= start]
        b.stop()
    assert len(b.shots) == ROUNDS and all(t.bb for _, t in b.shots)
    assert not any(i & BIT_TUMBLED for i in info) and all(i & BIT_FLYING for i in info), sorted(set(info))
    assert abs(z1 - z0) <= SHOT_HOLD_M, (z0, z1)
