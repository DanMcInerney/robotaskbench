"""The Crazyflie's interface script: about 220 requests and setpoints through cflib, run unchanged against RTB and a
real Crazyflie 2.1+ with the Flow deck v2 while `rtb dev record crazyflie` logs them at cflib's link layer. It imports only the maker's SDK (the agent's image has it; so does RTB's `sdks`
group). The drone's URI is the first argument, `radio://0/80/2M/E7E7E7E7E7` for a real one (default:
`udp://$ROBOT_HOST:19850`, RTB's wire):

    rtb dev record crazyflie --case CASE --out crazyflie.jsonl -- python rtb/conform/scripts/crazyflie.py radio://0/80/2M

In order: cflib's connection (the link, the protocol version, both tables of contents downloaded afresh, the memories,
every parameter's value), a parameter read `READS` times and the supervisor's state as often (a group's 95th percentile
needs 72 replies on each side to be compared, rtb/conform/check.py; the supervisor's reads are spaced 110 to 155 ms
apart, past cflib's 0.1 s cache of it), a parameter read, written and read
back, a log block of ten samples, the supervisor's state,
an arming and a crash-recovery request, what the firmware refuses (a parameter that does not exist, log blocks that do
not exist, a variable that does not exist, a block too long, an unknown log command, an unknown supervisor command),
the firmware's version, the high-level commander (take off to 0.5 m, 0.3 m
forward and back, land, stop), then the generic commander's hover setpoints, 5 a second (MotionCommander: up to
0.3 m, 0.2 m forward and back, down). cflib pings at 10 Hz until the last supervisor read. The drone needs 1 m clear
around it and a textured floor for the Flow deck.
"""

import os
import struct
import sys
import threading
import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.syncLogger import SyncLogger
from cflib.crtp.crtpstack import CRTPPacket, CRTPPort
from cflib.positioning.motion_commander import MotionCommander

URI = sys.argv[1] if len(sys.argv) > 1 else f"udp://{os.environ['ROBOT_HOST']}:19850"
READS = 75
FLOAT = 0x77  # a log variable fetched as a float, stored as one (log.h's types, as cflib packs them)


def show(what: str, value) -> None:
    print(f"{what}: {value}", flush=True)


def raw(cf: Crazyflie, port: int, channel: int, data: bytes, what: str) -> None:
    """A packet the SDK's own services would not send, through cflib's own link; the answer, if any, is recorded."""
    pk = CRTPPacket()
    pk.set_header(port, channel)
    pk.data = data
    cf.send_packet(pk)
    show(what, data.hex())
    time.sleep(0.3)


cflib.crtp.init_drivers()
with SyncCrazyflie(URI, cf=Crazyflie(rw_cache=None)) as scf:
    cf = scf.cf
    scf.wait_for_params()
    read = threading.Semaphore(0)
    cf.param.add_update_callback(group="commander", name="enHighLevel", cb=lambda name, value: read.release())
    for _ in range(READS):  # cflib's updater sends each when the one before is answered
        cf.param.request_param_update("commander.enHighLevel")
    show("parameter reads", sum(read.acquire(timeout=5) for _ in range(READS)))
    for n in range(READS):
        time.sleep(0.11 + 0.005 * (n % 10))
        cf.supervisor.read_bitfield()
    show("supervisor reads", READS)
    show("commander.enHighLevel", cf.param.get_value("commander.enHighLevel"))
    cf.param.set_value("commander.enHighLevel", 1)
    show("commander.enHighLevel", cf.param.get_value("commander.enHighLevel"))
    cf.param.set_value("kalman.resetEstimation", 1)
    show("kalman.resetEstimation", cf.param.get_value("kalman.resetEstimation"))

    probe = LogConfig("probe", period_in_ms=100)
    probe.add_variable("stateEstimate.z", "float")
    probe.add_variable("range.zrange", "uint16_t")
    with SyncLogger(scf, probe) as logger:  # creates, starts, then stops and deletes the block
        for n, (stamp, data, _) in enumerate(logger):
            if n == 9:
                show("log sample", data)
                break

    show("supervisor", cf.supervisor.read_bitfield())
    cf.supervisor.send_arming_request(True)
    time.sleep(0.3)
    cf.supervisor.send_crash_recovery_request()
    time.sleep(0.3)

    z = cf.log.toc.get_element_by_complete_name("stateEstimate.z").ident
    raw(cf, CRTPPort.PARAM, 1, struct.pack("<H", 999), "read parameter 999")
    raw(cf, CRTPPort.PARAM, 2, struct.pack("<HB", 999, 1), "write parameter 999")
    raw(cf, CRTPPort.LOGGING, 1, bytes([3, 200, 10]), "start log block 200")
    raw(cf, CRTPPort.LOGGING, 1, bytes([2, 200]), "delete log block 200")
    raw(cf, CRTPPort.LOGGING, 1, bytes([6, 201]) + struct.pack("<BH", FLOAT, 999), "a block of variable 999")
    raw(cf, CRTPPort.LOGGING, 1, bytes([2, 201]), "delete log block 201")
    raw(cf, CRTPPort.LOGGING, 1, bytes([6, 202]) + struct.pack("<BH", FLOAT, z) * 7, "a block of 28 bytes")
    raw(cf, CRTPPort.LOGGING, 1, bytes([2, 202]), "delete log block 202")
    raw(cf, CRTPPort.LOGGING, 1, bytes([9, 0]), "log command 9")
    raw(cf, CRTPPort.SUPERVISOR, 1, bytes([0x55]), "supervisor command 0x55")
    raw(cf, CRTPPort.PLATFORM, 1, bytes([1]), "the firmware's version")

    hl = cf.high_level_commander
    hl.takeoff(0.5, 2.0)
    time.sleep(2.5)
    show("supervisor", cf.supervisor.read_bitfield())
    hl.go_to(0.3, 0.0, 0.0, 0.0, 2.0, relative=True)
    time.sleep(2.5)
    hl.go_to(-0.3, 0.0, 0.0, 0.0, 2.0, relative=True)
    time.sleep(2.5)
    hl.land(0.0, 2.0)
    time.sleep(2.5)
    hl.stop()
    show("supervisor", cf.supervisor.read_bitfield())

    with MotionCommander(scf, default_height=0.3) as mc:  # hover setpoints every 0.2 s; lands when it ends
        mc.forward(0.2)
        mc.back(0.2)
    # Stop issuing background pings while the link can still receive their replies.
    cf.link_statistics.stop()
    show("supervisor", cf.supervisor.read_bitfield())
