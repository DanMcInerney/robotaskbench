"""The TurtleBot3 Burger's OpenCR firmware in the loop, PR T4a's tests: the
firmware alone, on its Dynamixel bus, with no physics and no robot computer.

The build: every test that runs the firmware or reads its reports takes the `opencr_build` fixture, which makes the
current key's build (rtb/robots/turtlebot3/build.py's `build`: Docker, once per key; test workers that ask at once take
turns) when the cache does not have it. A build that cannot be made fails each of those tests with its reason, never a
skip. The program is a Linux program: on Linux it runs here; on Windows each run is one container of the build stage's
image (`turtlebot3.build.linux`, the design's §4.4), about a second each.

Tiers: the contracts (`pytest.mark.contract`) are the exchange's mirror, the vendored sources' pins, the surface and
the type identities; the rest are end-to-end runs of the firmware, a few seconds each, parallel."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import c_header
import pytest

from rtb.hosts.firmware import STOP_SEQ
from rtb.robots.turtlebot3 import build
from rtb.robots.turtlebot3 import firmware as tb

EXCHANGE_H = build.FIRMWARE / "bsp" / "exchange.h"
RECORDS = {"rtb_segment": tb.SEGMENT, "rtb_header": tb.HEADER, "rtb_go": tb.GO, "rtb_done": tb.DONE,
           "rtb_exchange": tb.EXCHANGE}
CONTROL_PERIOD_S = 0.020  # INTERVAL_MS_TO_UPDATE_CONTROL_ITEM and _CONTROL_MOTOR (turtlebot3.cpp)

# What ROBOTIS's kept objects leave to RTB (tools/surface.py), by owner: measured on the pinned sources, 3 November.
# The design's §3.2 counted 71 before the variant's drivers were all kept; a change here is a change of what RTB
# provides, for review.
SURFACE = {
    "USB device stack and CDC interface": "CDC_Itf_Available CDC_Itf_Getch CDC_Itf_IsTxTransmitted CDC_Itf_Peek "
        "CDC_Itf_Write USBD_CDC USBD_CDC_RegisterInterface USBD_CDC_fops USBD_Init USBD_RegisterClass USBD_Start "
        "VCP_Desc usb_cdc_debug_cnt",
    "ST HAL": "HAL_ADC_ConfigChannel HAL_ADC_GetValue HAL_ADC_Init HAL_ADC_PollForConversion HAL_ADC_Start "
        "HAL_CAN_GetRxMessage HAL_CAN_IRQHandler HAL_DMA_IRQHandler HAL_DMA_Init HAL_Delay HAL_FLASHEx_Erase "
        "HAL_FLASH_Program HAL_FLASH_Unlock HAL_GPIO_DeInit HAL_GPIO_EXTI_IRQHandler HAL_GPIO_Init HAL_GPIO_ReadPin "
        "HAL_GPIO_WritePin HAL_GetTick HAL_I2C_ER_IRQHandler HAL_I2C_EV_IRQHandler HAL_Init HAL_MPU_ConfigRegion "
        "HAL_MPU_Disable HAL_MPU_Enable HAL_NVIC_DisableIRQ HAL_NVIC_EnableIRQ HAL_NVIC_SetPriority "
        "HAL_PWR_DisableBkUpAccess HAL_PWR_EnableBkUpAccess HAL_RCCEx_PeriphCLKConfig HAL_RCC_OscConfig "
        "HAL_RTCEx_BKUPRead HAL_RTCEx_BKUPWrite HAL_RTC_Init HAL_RTC_SetDate HAL_RTC_SetTime HAL_SPI_Init "
        "HAL_SPI_Receive HAL_SPI_Transmit HAL_SPI_TransmitReceive HAL_SPI_TransmitReceive_DMA HAL_TIM_Base_DeInit "
        "HAL_TIM_Base_Init HAL_TIM_Base_Start_IT HAL_TIM_IRQHandler HAL_UART_IRQHandler HAL_UART_Init "
        "HAL_UART_Receive_DMA HAL_UART_Transmit_DMA HAL_UART_Transmit_IT",
    "RTB's replacements (fileset.py)": "SystemClock_Config drv_micros drv_micros_init",
    "CMSIS": "SystemCoreClock __DSB __ISB",
    "libc and the C++ runtime": "__cxa_atexit __cxa_guard_acquire __cxa_guard_release free malloc memcpy memset "
        "strcmp strlen vsnprintf",
    "libm": "asinf atan2f",
}
# The ARM image's fused multiply-adds by function (armbuild.py, objdump of burger.elf; measured 3 November, as the
# review counted): a known difference, since the host computes each a * b + c in two roundings. A source or
# toolchain change that moves them is noticed here.
FUSED = {"Madgwick::computeAngles()": 7, "Madgwick::updateIMU(float, float, float, float, float, float)": 48,
         "Turtlebot3MotorDriver::control_motors(float, float, float)": 2, "cIMU::computeIMU()": 1}
# The host build's effective flags (hostbuild.py; the Crazyflie's HOST_FLAGS as read from its hostbuild.py, -g for
# the layouts): its -DARM_MATH_DSP=1, -D__fp16=_Float16 and -fno-builtin-fmodf are the Crazyflie's and inert here. A change to them, the Crazyflie's included, is noticed here.
HOST_FLAGS = ["-O2", "-g", "-msse2", "-mfpmath=sse", "-ffp-contract=off", "-malign-data=abi", "-fno-strict-aliasing",
              "-fno-math-errno", "-D__fp16=_Float16", "-funsigned-char", "-fshort-enums", "-malign-double",
              "-DARM_MATH_DSP=1", "-Werror=implicit-function-declaration", "-fno-fp-int-builtin-inexact",
              "-fno-builtin-fmodf"]
OPENCR_FLAGS = ["-m32", "-fno-pie", "-fno-stack-protector", "-U_FORTIFY_SOURCE"]


@pytest.fixture(scope="session")
def opencr_build() -> Path:
    """The current key's build, made now if the cache does not have it: its directory."""
    return build.build()


def _linux(args: list[str], work: Path | None = None) -> dict:
    r = build.linux(args, work=work)
    assert r.returncode == 0, f"{' '.join(args)} failed in {build.platform_name()}:\n{(r.stdout + r.stderr)[-6000:]}"
    return json.loads(r.stdout)


# ---- contracts


@pytest.mark.contract
def test_the_exchange_mirror_is_the_header():
    """The world's records (rtb/robots/turtlebot3/firmware.py) are exchange.h's, field by field and offset by offset,
    with its constants and the layout the host runs it by (turn_kind is DONE's kind)."""
    header = c_header.read(EXCHANGE_H, RECORDS)
    differ = c_header.mirror_differences(header, RECORDS)
    assert not differ, "the mirror is not exchange.h's:\n  " + "\n  ".join(differ)
    same = {"RTB_EXCHANGE_MAGIC": tb.MAGIC, "RTB_SEGMENTS_MAX": tb.SEGMENTS_MAX,
            "RTB_SEGMENT_BYTES": tb.SEGMENT_BYTES, "RTB_MESSAGE_MAX": tb.MESSAGE_MAX, "RTB_LINK_DXL": tb.LINK_DXL,
            "RTB_LINK_USB": tb.LINK_USB, "RTB_LINK_USB_CONTROL": tb.LINK_USB_CONTROL, "RTB_GO_TICK": tb.GO_TICK, "RTB_GO_RESUME": tb.GO_RESUME,
            "RTB_DONE_TICK": tb.DONE_TICK, "RTB_DONE_WAIT": tb.DONE_WAIT, "RTB_STATUS_RUNNING": tb.RUNNING,
            "RTB_EXIT_STOPPED": tb.EXIT_STOPPED, "RTB_GO_STOP": STOP_SEQ, "RTB_BUTTON_1": tb.BUTTON_1,
            "RTB_BUTTON_2": tb.BUTTON_2, "RTB_LED_STATUS": tb.LED_STATUS}
    assert {k: header.names.get(k) for k in same} == same
    assert [header.names.get(f"RTB_LED_USER_{i}") for i in range(1, 5)] == list(tb.LED_USER)
    code = re.search(r"#define\s+RTB_EXIT_CODE\(status\)\s+\((\d+) \+ \(status\)\)", EXCHANGE_H.read_text("utf-8"))
    assert code and int(code.group(1)) == tb.EXIT_BASE
    lay = tb.LAYOUT
    assert (lay.size, lay.go, lay.done, lay.status, lay.turn_kind) == (
        tb.EXCHANGE.size, tb.GO_AT, tb.DONE_AT, tb.DONE_AT + tb.DONE.offset["status"],
        tb.DONE_AT + tb.DONE.offset["kind"])
    assert len(lay.header(1)) == tb.GO_AT
    assert tb.HEADER.struct.unpack(lay.header(1))[1] == lay.size


@pytest.mark.contract
def test_the_usb_links_timing_is_links_pys_on_the_board_too():
    """port/usb_cdc.c stamps an IN transfer's arrival as rtb/hosts/links.py stamps an OUT one's: `usb_ns` from the same
    bit rate and packet overhead, which links.py owns, in the same formula (PR T4b's repair, L5)."""
    from rtb.hosts import links

    src = (build.FIRMWARE / "port" / "usb_cdc.c").read_text(encoding="utf-8")
    defines = {k: int(v) for k, v in re.findall(r"^#define (USB_BITS_PER_S|USB_PACKET_NS) (\d+)ull\b", src, re.M)}
    assert defines == {"USB_BITS_PER_S": links.USB_BITS_PER_S, "USB_PACKET_NS": links.USB_PACKET_NS}
    body = re.search(r"static rtb_ns usb_ns\(uint32_t n\)\s*\{(.*?)\}", src, re.S).group(1)
    assert "n ? (n + PACKET - 1) / PACKET : 1" in body  # links.py's max(1, ceil(n / USB_PACKET))
    assert ("(n * 8ull * 1000000000ull + USB_BITS_PER_S - 1) / USB_BITS_PER_S + packets * USB_PACKET_NS" in body)
    assert "#define PACKET CDC_DATA_FS_MAX_PACKET_SIZE /* 64 */" in src and links.USB_PACKET == 64


@pytest.mark.contract
def test_the_vendored_robotis_sources_are_the_builds_pins():
    """third_party/robotis/ (the control-table contract's copies) is pinned to the commits the OpenCR's build stage
    fetches (docker/world.Dockerfile's ARGs), so the two cannot drift (the design's §9, T4a)."""
    readme = (build.REPO / "third_party" / "robotis" / "README.md").read_text(encoding="utf-8")
    stage = build.stage_text()
    args = dict(re.findall(r"^ARG (\w+)=(\S+)$", stage, re.M))
    pins = {repo: (tag, commit) for repo, tag, commit in
            re.findall(r"\[ROBOTIS-GIT/(\w+)\]\([^)]*\) `([^`]+)` \(`([0-9a-f]+)`\)", readme)}
    assert pins["OpenCR"][0] == args["OPENCR_TAG"] and args["OPENCR_COMMIT"].startswith(pins["OpenCR"][1]), pins
    assert pins["Dynamixel2Arduino"][0] == args["D2A_TAG"] and args["D2A_COMMIT"].startswith(
        pins["Dynamixel2Arduino"][1]), pins


def _key_as_written(stage: str, files: dict[str, Path], each: list[list[str]]) -> str:
    h = hashlib.sha256(stage.encode())
    for names in each:
        for name in sorted(names):
            h.update(name.encode() + b"\0" + files[name].read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()[:16]


def _tree(prefix: str, root: Path) -> dict[str, Path]:
    return {prefix + p.relative_to(root).as_posix(): p for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}


@pytest.mark.contract
def test_both_firmware_keys_are_the_ones_their_modules_wrote():
    """firmware_build.py's key is each kit's key as its own module computed it before the shared helper (T4a's
    repair): the Crazyflie's root by root (its own tree, then common/), the OpenCR's every file sorted together. So
    every build in assets/cache, which every worktree shares, keeps its key (3cf488553cae5e49 and 94bd21b78b4a1019
    at the move)."""
    from rtb.robots.crazyflie import build as cf

    own, common = _tree("", cf.FIRMWARE), _tree("common/", cf.COMMON)
    assert cf.key() == _key_as_written(cf.stage_text(), {**own, **common}, [list(own), list(common)])
    files = {**_tree("opencr/", build.FIRMWARE), **_tree("common/", build.COMMON),
             **{"crazyflie/tools/" + n: build.CRAZYFLIE_TOOLS / n for n in build.BORROWED}}
    assert build.key() == _key_as_written(build.stage_text(), files, [list(files)])


@pytest.mark.contract
def test_the_surface_rtb_provides_is_the_measured_one(opencr_build):
    """What ROBOTIS's kept objects need of RTB, by owner (tools/surface.py on the build): the 82 symbols above. The
    libm calls are exactly asinf and atan2f, both in Madgwick::computeAngles, whose Euler angles nothing outside the
    board reads, so D3 (the board's libm on the host) is not built for the OpenCR: a re-pin that adds
    a libm call fails here until D3 covers it. The ARM image's fused multiply-adds are the 58 declared, by function."""
    got = json.loads((opencr_build / "surface.json").read_text(encoding="utf-8"))
    want = {k: sorted(v.split()) for k, v in SURFACE.items()}
    assert sorted(got["by_owner"]["libm"]) == ["asinf", "atan2f"], "a libm call D3 does not cover"
    assert {k: sorted(v) for k, v in got["by_owner"].items()} == want
    assert got["count"] == sum(len(v) for v in want.values()) == 82
    fused = json.loads((opencr_build / "report.json").read_text(encoding="utf-8"))["arm"]["fused"]
    assert fused == FUSED and sum(fused.values()) == 58, fused


@pytest.mark.contract
def test_the_hosts_types_are_the_boards(opencr_build):
    """Type identities (abi/): abi/check.cpp compiled in the host build with the firmware's own C++ flags, and every
    struct, union and enum both builds define has the ARM build's layout, member by member (layoutparity.py on the
    ARM build's DWARF and the host's)."""
    report = json.loads((opencr_build / "report.json").read_text(encoding="utf-8"))
    assert [o["kind"] for o in report["objects"]].count("abi check") == 1 and not report["failed"]
    assert report["flags"] == {"host": HOST_FLAGS, "opencr": OPENCR_FLAGS, "rtb_warnings": ["-Wall", "-Werror"]}
    assert report["compiler"]["gcc"].startswith("gcc ") and report["compiler"]["g++"].startswith("g++ "), report
    assert "5.4.1 20160609" in report["arm"]["compiler"], report["arm"]  # the pinned gcc-arm-none-eabi-5_4-2016q2
    parity = json.loads((opencr_build / "layoutparity.json").read_text(encoding="utf-8"))
    assert parity["mismatched"] == [], parity["mismatched"][:3]
    assert parity["compared"] >= 140, parity  # 147 on the pinned sources


# ---- the firmware alone


def test_the_program_runs_alone_to_a_given_tick_the_same_every_time(opencr_build):
    """Standalone (no world: every WAIT answered with nothing), the program boots through begin() to loop() (about
    8.7 s), and stops cleanly at tick boundary N with the same line every time: its pings found no motors. It found
    the IMU (WHO_AM_I) and reads it on in loop(): between ticks 9,500 and 10,500, a second of loop(), 400 data reads
    (the driver's 200 Hz update, accelerometer and gyroscope apart; measured 3 November), the last within 5 ms."""
    runs = [_linux(["rtb.robots.turtlebot3.firmware", "alone", "--ticks", str(n)]) for n in (9500, 9500, 10500)]
    assert runs[0]["exit"] == 0 and runs[2]["exit"] == 0, runs
    assert runs[0]["stdout"] == runs[1]["stdout"]
    end, later = runs[0]["end"], runs[2]["end"]
    assert end["tick"] == 9500 and end["waits"] == 2, end  # the torque-on SYNC WRITE and the first ping, unanswered
    assert end["itcm"] > 0, end  # loop() ran: serialEventRun reads un-begun UARTs' DMA through ITCM
    assert end["imu_who_am_i"] == later["imu_who_am_i"] == 2, (end, later)  # cIMU's probe, at begin()
    assert abs(later["imu_data"] - end["imu_data"] - 400) <= 4, (end, later)
    assert later["imu_last_data_tick"] >= 10495 and end["imu_last_data_tick"] >= 9495, (end, later)


def test_the_bus_cadence_is_the_traced_one_and_a_replay_reproduces_the_run_bit_for_bit(opencr_build, tmp_path):
    """On the Burger's bus, the firmware boots (torque on, a ping to each wheel, torque on again) and its loop()
    keeps the traced cadence (§3.3): every 20 ms one SYNC READ each of velocity (128/4) and current (126/2), two
    READs of Torque Enable and a SYNC WRITE of Goal Velocity; Present Position (132/4) read about once a pass; about
    1,100 bus transactions a second (derived; 1,050 measured on 3 November). Each WAIT comes at its write's last byte
    with τ its first byte's time, so a write that crosses a tick boundary is served in the next tick (396 of 3,480 on
    3 November): the design's §1.4. The run's record names its binary.

    FirmwareReplay runs the firmware again on fw.log's own GO records, with no bus: every DONE, the WAITs' bytes
    among them, is the log's, so its log is the run's (§5's replay, for the OpenCR)."""
    out = _linux(["rtb.robots.turtlebot3.firmware", "run", "--seconds", "12", "--log", "{work}/fw.log"], work=tmp_path)
    report = out["report"]
    assert 0 < report["crossed"] < report["exchange"]["waits"], report
    assert report["program_sha16"] == hashlib.sha256(build.program().read_bytes()).hexdigest()[:16], report
    assert report["end"]["waits"] == report["exchange"]["waits"] and report["end"]["imu_last_data_tick"] >= 11995
    assert out["first"][:4] == ["SYNC WRITE 64/1", "PING", "PING", "SYNC WRITE 64/1"], out["first"]
    assert 8.0 < out["loop_from_s"] < 9.5, out
    loop, span = out["loop"], out["seconds"] - out["loop_from_s"]
    periods = loop["SYNC READ 128/4"]
    assert abs(periods - span / CONTROL_PERIOD_S) <= 2, out
    assert loop["SYNC READ 126/2"] == loop["SYNC WRITE 104/4"] == periods and loop["READ 64/1"] == 2 * periods, loop
    assert 14 * periods <= loop["SYNC READ 132/4"] <= 18 * periods, loop
    assert set(loop) == {"SYNC READ 132/4", "SYNC READ 128/4", "SYNC READ 126/2", "READ 64/1", "SYNC WRITE 104/4"}
    assert 900 <= out["waits_per_s"] <= 1300, out

    again = _linux(["rtb.robots.turtlebot3.firmware", "replay", "--log", "{work}/fw.log"], work=tmp_path)
    assert (again["turns"], again["ticks"], again["log_sha16"]) == (out["turns"], out["ticks"], out["log_sha16"])
    assert out["waits"] > 1000
