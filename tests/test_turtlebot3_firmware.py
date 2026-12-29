"""The TurtleBot3 Burger's OpenCR firmware in the loop (rtb/robots/turtlebot3/firmware.py): that what the world and the
firmware say to each other means the same on both sides, and the firmware alone on its Dynamixel bus, with no physics
and no robot computer. A build that can't be made fails each of these with its reason. On Windows each run is a
container's."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import c_header
import pytest
from opencr_alone import segments

from rtb.hosts import links
from rtb.hosts.firmware import STOP_SEQ, TickLog
from rtb.kits.dynamixel import decode
from rtb.robots.turtlebot3 import build
from rtb.robots.turtlebot3 import firmware as tb

EXCHANGE_H = build.FIRMWARE / "bsp" / "exchange.h"
RECORDS = {"rtb_segment": tb.SEGMENT, "rtb_header": tb.HEADER, "rtb_go": tb.GO, "rtb_done": tb.DONE,
           "rtb_exchange": tb.EXCHANGE}
CONTROL_PERIOD_S = 0.020  # INTERVAL_MS_TO_UPDATE_CONTROL_ITEM and _CONTROL_MOTOR (turtlebot3.cpp)


@pytest.fixture(scope="session")
def opencr_build() -> Path:
    """The current sources' build, made now if the cache lacks it: its directory."""
    return build.BUILD.build()


def _linux(args: list[str], work: Path | None = None) -> dict:
    r = build.BUILD.linux(args, work=work)
    assert r.returncode == 0, f"{' '.join(args)} failed:\n{(r.stdout + r.stderr)[-6000:]}"
    return json.loads(r.stdout)


NAMES = {0x01: "PING", 0x02: "READ", 0x03: "WRITE", 0x82: "SYNC READ", 0x83: "SYNC WRITE"}


def instructions(writes) -> list[tuple[int, str]]:
    """The packets in the firmware's writes to its bus: (the first byte's time, `SYNC READ 132/4`). One that crosses the
    end of UARTClass's ring is written in two."""
    out, pending, at = [], b"", 0
    for t, data in writes:
        at = at if pending else t
        pending += data
        while len(pending) >= 7 and len(pending) >= (n := 7 + int.from_bytes(pending[5:7], "little")):
            _, inst, params = decode(pending[:n])
            address, size = int.from_bytes(params[0:2], "little"), int.from_bytes(params[2:4], "little")
            out.append((at, NAMES[inst] + ("" if inst == 0x01 else f" {address}/{size}")))
            pending, at = pending[n:], t
    return out


def test_the_exchange_mirror_is_the_header():
    """The world's records are exchange.h's, field by field and offset by offset, with its constants."""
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
    lay = tb.LAYOUT
    assert (lay.size, lay.go, lay.done, lay.status, lay.turn_kind) == (
        tb.EXCHANGE.size, tb.GO_AT, tb.DONE_AT, tb.DONE_AT + tb.DONE.offset["status"],
        tb.DONE_AT + tb.DONE.offset["kind"])
    assert len(lay.header) == tb.GO_AT
    assert tb.HEADER.struct.unpack(lay.header)[1] == lay.size


def test_the_usb_links_timing_is_links_pys_on_the_board_too():
    """port/usb_cdc.c stamps an IN transfer's arrival by the figures that rtb/hosts/links.py stamps an OUT one's by."""
    src = (build.FIRMWARE / "port" / "usb_cdc.c").read_text(encoding="utf-8")
    defines = {k: int(v) for k, v in re.findall(r"^#define (USB_BITS_PER_S|USB_PACKET_NS) (\d+)ull\b", src, re.M)}
    assert defines == {"USB_BITS_PER_S": links.USB_BITS_PER_S, "USB_PACKET_NS": links.USB_PACKET_NS}


def test_the_vendored_robotis_sources_are_the_builds_pins():
    """third_party/robotis/, which the control tables are held to, is of the commits that docker/world.Dockerfile's
    stage fetches."""
    readme = (build.REPO / "third_party" / "robotis" / "README.md").read_text(encoding="utf-8")
    stage = build.BUILD.stage_text()
    args = dict(re.findall(r"^ARG (\w+)=(\S+)$", stage, re.M))
    pins = {repo: (tag, commit) for repo, tag, commit in
            re.findall(r"\[ROBOTIS-GIT/(\w+)\]\([^)]*\) `([^`]+)` \(`([0-9a-f]+)`\)", readme)}
    assert pins["OpenCR"][0] == args["OPENCR_TAG"] and args["OPENCR_COMMIT"].startswith(pins["OpenCR"][1]), pins
    assert pins["Dynamixel2Arduino"][0] == args["D2A_TAG"] and args["D2A_COMMIT"].startswith(
        pins["Dynamixel2Arduino"][1]), pins


def test_the_firmware_takes_nothing_from_libm_that_a_solver_could_see_differ_from_the_board(opencr_build):
    """The host's libm isn't the board's. ROBOTIS's code calls it only for Euler angles that nothing outside the board
    reads."""
    got = json.loads((opencr_build / "surface.json").read_text(encoding="utf-8"))
    assert sorted(got["by_owner"]["libm"]) == ["asinf", "atan2f"]


def test_every_type_the_two_builds_share_has_the_boards_layout(opencr_build):
    """Every struct, union and enum, member by member, by both builds' DWARF; the board's build is the pinned
    compiler's."""
    report = json.loads((opencr_build / "report.json").read_text(encoding="utf-8"))
    assert not report["failed"] and "5.4.1 20160609" in report["arm"]["compiler"], report["arm"]
    parity = json.loads((opencr_build / "layoutparity.json").read_text(encoding="utf-8"))
    assert parity["mismatched"] == [] and parity["compared"] >= 140, parity


def test_the_program_runs_alone_to_a_given_tick_the_same_every_time(opencr_build):
    """With no world, every WAIT answered with nothing, it boots to loop() in about 8.7 s, its pings finding no motors,
    and reads the IMU at the driver's 200 Hz, the accelerometer and the gyroscope apart."""
    runs = [_linux(["tests.opencr_alone", "alone", "--ticks", str(n)]) for n in (9500, 9500, 10500)]
    assert runs[0]["exit"] == 0 and runs[2]["exit"] == 0, runs
    assert runs[0]["stdout"] == runs[1]["stdout"]
    end, later = runs[0]["end"], runs[2]["end"]
    assert end["tick"] == 9500 and end["waits"] == 2, end  # the torque-on SYNC WRITE and the first ping, unanswered
    assert end["itcm"] > 0, end  # loop() ran: serialEventRun reads un-begun UARTs' DMA through ITCM
    assert end["imu_who_am_i"] == later["imu_who_am_i"] == 2, (end, later)  # cIMU's probe, at begin()
    assert abs(later["imu_data"] - end["imu_data"] - 400) <= 4, (end, later)
    assert later["imu_last_data_tick"] >= 10495 and end["imu_last_data_tick"] >= 9495, (end, later)


def test_the_bus_cadence_is_the_traced_one_and_a_replay_reproduces_the_run_bit_for_bit(opencr_build, tmp_path):
    """On the Burger's bus it boots (torque on, a ping to each wheel, torque on again), and its loop() keeps the cadence
    traced on the board: every 20 ms one SYNC READ each of velocity and current, two READs of Torque Enable and a SYNC
    WRITE of Goal Velocity, with Present Position read about once a pass. A write that crosses a tick's end is served in
    the next tick. Run again on the log's own GO records, with no bus, it writes the same log."""
    report = _linux(["tests.opencr_alone", "run", "--seconds", "12", "--log", "{work}/fw.log"], work=tmp_path)
    assert 0 < report["crossed"] < report["exchange"]["waits"], report
    assert report["program_sha16"] == hashlib.sha256(build.BUILD.program().read_bytes()).hexdigest()[:16], report
    assert report["end"]["waits"] == report["exchange"]["waits"] > 1000 and report["end"]["imu_last_data_tick"] >= 11995
    sent = instructions(write for _, turn in TickLog.read(tmp_path / "fw.log") for write in segments(turn["w"]))
    assert [name for _, name in sent[:4]] == ["SYNC WRITE 64/1", "PING", "PING", "SYNC WRITE 64/1"], sent[:6]
    from_s = next(at for at, name in sent if name.startswith("SYNC READ")) / 1e9
    assert 8.0 < from_s < 9.5, from_s
    loop, span = Counter(name for at, name in sent if at / 1e9 >= from_s), 12.0 - from_s
    periods = loop["SYNC READ 128/4"]
    assert abs(periods - span / CONTROL_PERIOD_S) <= 2, loop
    assert loop["SYNC READ 126/2"] == loop["SYNC WRITE 104/4"] == periods and loop["READ 64/1"] == 2 * periods, loop
    assert 14 * periods <= loop["SYNC READ 132/4"] <= 18 * periods, loop
    assert set(loop) == {"SYNC READ 132/4", "SYNC READ 128/4", "SYNC READ 126/2", "READ 64/1", "SYNC WRITE 104/4"}
    assert 900 <= loop.total() / span <= 1300, loop

    again = _linux(["tests.opencr_alone", "replay", "--log", "{work}/fw.log"], work=tmp_path)
    assert [again[k] for k in ("turns", "ticks", "log_sha16")] == [report[k] for k in ("turns", "ticks", "log_sha16")]
