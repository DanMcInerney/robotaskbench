"""The Microduck (rtb/robots/microduck): what its servos' bus and its system bus answer the maker's daemons, and, in
stacks of its own, the daemons through a late world and a fall. tests/test_command_solver.py walks it sealed, from a
stock WebRTC client."""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from jeepney.bus_messages import message_bus
from jeepney.low_level import Parser
from realtime_stall import Stall
from test_kits import held_is_only_lag, house_case, ticks

from rtb.core.case import load_case
from rtb.core.episode import Episode
from rtb.core.runner import refuse_void
from rtb.hosts.realtime.tables import DEVICES, PLANT, Tables
from rtb.kits.dynamixel import BROADCAST, READ, SYNC_READ, WRITE, decode, packet
from rtb.kits.wire import relayed
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.microduck import body as mb
from rtb.robots.microduck import devices as md
from rtb.robots.microduck import os as mos
from rtb.robots.microduck.kit import LIMITS

REPO = Path(__file__).resolve().parents[1]
HELD_S = 0.2  # the physics thread's hold; the gate's limit is 75 ms
SYNC_READ_MS = 2.64  # the sync read's statuses on the wire, in a second's longest answer (rtb/robots/microduck/kit.py's LIMITS)
# the words of robotd's log (0.18.3) that mean a lost read or a servo it cannot find
ROBOTD_TROUBLE = (b"bus read failed", b"Incorrect id", b"missing", b"did not come back")
WALKS_ON_M = 0.2  # after the hold, at the 0.4 m/s asked; it goes 0.2 m/s there
WALKS_ON_S = 12.0  # to have done so: one time in twelve the hold brings it to its knees, and it gets up by itself first


def test_the_servos_bus_reads_what_the_physics_wrote_and_what_it_writes_is_the_physics_goal():
    layout = md.layout(mb.JOINT_IDS)
    memory = bytearray(layout.size)
    plant_side = Tables(layout, memory, PLANT)
    servos = {sid: md.Servo(sid, mem=plant_side.registers(md.servo_file(sid)), RETURN_DELAY_TIME=0, BAUD_RATE=3,
                            HOMING_OFFSET=mb.BUILT_HOMING.get(sid, 0)) for sid in mb.JOINT_IDS}
    board = md.ImuBoard(mem=plant_side.registers(md.IMU_BOARD))
    for sid, servo in servos.items():
        servo.set("PRESENT_POSITION", 2000 + sid)
    board.sample(np.array([0.1, -0.2, 0.3]), np.array([1.0, 0.0, 0.0, 0.0]))
    devices = md.Devices(Tables(layout, memory, DEVICES), layout, {})  # its power-up leaves what the physics wrote

    def asked(raw):  # (error, parameters) of each status, in order
        return [decode(status)[2] for _, status in devices.bus.feed(0, raw)]

    sync = (132).to_bytes(2, "little") + (4).to_bytes(2, "little") + bytes([20, 34, 10])
    assert [int.from_bytes(p[1:5], "little") for p in asked(packet(BROADCAST, SYNC_READ, sync))] == [2020, 2034, 2010]
    block = asked(packet(md.IMU_ID, READ, md.BLOCK.to_bytes(2, "little") + (12).to_bytes(2, "little")))[0]
    assert block[1:] == bytes(board.mem[md.BLOCK:md.BLOCK + 12]), "the board's sample, as the physics latched it"

    assert asked(packet(22, WRITE, (64).to_bytes(2, "little") + b"\x01"))[0][0] == 0  # Torque Enable on
    assert asked(packet(22, WRITE, (116).to_bytes(2, "little") + (1234).to_bytes(4, "little", signed=True)))[0][0] == 0
    assert servos[22].torque and servos[22].value("GOAL_POSITION") == 1234
    assert servos[22].value("PRESENT_POSITION") == 2022, "the physics' item is the physics' alone"
    # the head's IMU takes its samples every 10 ms though nobody reads, so its FIFO overflows by its own rule
    assert [devices.tick(t) for t in (0, md.TURN_NS - 1, md.TURN_NS + 7)] == [md.TURN_NS, md.TURN_NS, 2 * md.TURN_NS]


def test_the_ducks_system_bus_answers_each_peers_auth_lines_in_the_specifications_order_and_drops_one_out_of_it(tmp_path):
    """The system bus's stand-in: a peer that sends everything at once, as zbus does, then `Hello`, one that waits to be
    asked for its identity, and one that begins before it authenticates."""
    bus = mos.SystemBus(tmp_path / "bus.sock", [], dict)
    peers = [socket.socket(socket.AF_UNIX) for _ in range(3)]
    try:
        for peer in peers:
            peer.connect(str(tmp_path / "bus.sock"))
            peer.settimeout(2.0)
        bus.turn()  # each connection taken
        hello = message_bus.Hello().serialise(serial=1)
        peers[0].sendall(b"\0AUTH EXTERNAL 30\r\nNEGOTIATE_UNIX_FD\r\nBEGIN\r\n" + hello)
        peers[1].sendall(b"\0AUTH EXTERNAL\r\n")
        peers[2].sendall(b"\0BEGIN\r\n")
        bus.turn()
        ok = f"OK {mos.GUID}\r\n".encode()
        got = peers[0].recv(4096)
        assert got.startswith(ok + b"AGREE_UNIX_FD\r\n"), got
        (answer,) = Parser().feed(got[len(ok + b"AGREE_UNIX_FD\r\n"):])
        assert answer.body == (":1.2",), answer
        assert peers[1].recv(4096) == b"DATA\r\n"
        peers[1].sendall(b"DATA\r\nBEGIN\r\n")
        bus.turn()
        assert peers[1].recv(4096) == ok
        assert peers[2].recv(4096) == b"" and bus.dropped == 1 and len(bus.peers) == 2, "BEGIN before AUTH: dropped"
    finally:
        for peer in peers:
            peer.close()
        bus.close()


def test_the_devices_process_imports_neither_the_physics_nor_the_kit():
    """It starts beside the world, and answers in milliseconds from its first tick."""
    code = ("import sys, rtb.robots.microduck.devices\n"
            "print([m for m in ('mujoco', 'rtb.robots.microduck.kit', 'rtb.robots.microduck.body', 'rtb.kits.xl330')"
            " if m in sys.modules])")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["microduck"])  # no `host` or `linux` mark: the world lane runs it, a stack of its own
def test_a_physics_thread_held_200_ms_leaves_every_answer_on_time_and_the_duck_walking(robot):
    """Held mid-walk: `robotd` logs no lost read and no missing servo, `tofd` keeps its sensor, the duck walks on, and
    the run's only mark is the lag."""
    plant = MujocoPlant()
    try:
        ep = Episode(plant, relayed(house_case(robot)), 0)
        kit = ep.plant.adapter

        def trouble() -> int:
            return sum(any(w in line for w in ROBOTD_TROUBLE) for line in kit.host.log("robotd").splitlines())

        move = [{"verb": "robot.move", "vx": 0.4, "vy": 0.0, "vyaw": 0.0}]
        ep.solver.command({"verb": "robot.init"})
        ticks(ep, 3.0)  # the pilot's ENABLE_AFTER_S and WALK_AFTER_S
        ep.solver.command({"verb": "robot.enable", "on": True})
        ticks(ep, 3.0)
        ticks(ep, 3.0, move)
        before = trouble()
        stall = Stall(kit, HELD_S * 1000, kit.data.time)
        at = kit.trunk()[0]
        ticks(ep, 4.0, move)
        until = stall.at_s + WALKS_ON_S
        while (gone := float(np.linalg.norm(kit.trunk()[0][:2] - at[:2]))) < WALKS_ON_M and kit.data.time < until:
            ticks(ep, 1.0, move)
        report = held_is_only_lag(kit, stall, answer_ms=min(SYNC_READ_MS + 5.0, LIMITS.wait_ms), writes=LIMITS.loop_hz)
        assert report["refused"] == {}, report["first_refusals"]
        assert trouble() == before, kit.host.log("robotd")[-2000:].decode("utf-8", "replace")
        assert kit.tof.starts == 1, "tofd took the sensor for lost and started it again"
        assert kit.stood and not kit.fallen() and gone >= WALKS_ON_M, (at, kit.trunk()[0])
    finally:
        plant.close()


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["microduck"])
@pytest.mark.parametrize("number,seed", [(20, 0), (22, 1)])
def test_seated_duck_can_initialize_but_a_fall_after_standing_disqualifies(robot, number, seed):
    """On the case's own floor and seat, through the maker's own home ramp."""
    case = load_case(next((REPO / "suites/standard/cases").glob(f"task-{number}-*.yaml")))
    plant = MujocoPlant()
    try:
        ep = Episode(plant, relayed(case), seed)
        kit = plant.adapter
        ticks(ep, 1.0)
        assert not kit.stood and ep.running
        assert ep.solver.command({"verb": "robot.init"})["ok"]
        ticks(ep, 3.0)
        assert not kit.stood and ep.running
        assert ep.solver.command({"verb": "robot.enable", "on": True})["ok"]
        ticks(ep, 4.0)
        assert kit.stood and ep.running and kit.view.up_z() > .9
        # A physical tip after standing must still end the entire chain.
        kit.data.qvel[kit.view.dadr + 3] = 25.
        for _ in range(round(1.0 / ep.control_dt)):
            ep.tick()
            if not ep.running:
                break
        assert not ep.running
        result = refuse_void(ep.result("test"))
        assert result["safety"]["disqualified_by"]["event"] == "fall"
        assert not result["success"] and result["score"]["value"] == 0
    finally:
        plant.close()
