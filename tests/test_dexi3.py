"""The DEXI 3 (rtb/robots/dexi3/): DroneBlocks' own programs on its Raspberry Pi, and PX4 at the other end of two serial
ports."""

from __future__ import annotations

import json
import os
import re
import select
import socket
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import drop_in
import lerobot_stack as stack
import pytest
from drop_in import Program
from pymavlink.dialects.v20 import common as mav

from rtb.core.root import REPO
from rtb.hosts import docker_cli
from rtb.hosts.child import Child
from rtb.hosts.px4 import Autopilot
from rtb.robots.dexi3 import realtime, router, uarts
from rtb.robots.dexi3.camera import bgra
from rtb.robots.dexi3.devices import Devices
from rtb.trial import trial as seal

SIMPLE_FLIGHT = Program(
    "dexi/simple_flight.py",
    "https://github.com/DroneBlocks/dexi_offboard/blob/c4227f68ea4f215cb2fbf0061a7006fdf6191a48/examples/python/simple_flight.py",
    "0695c2b647fd86d9539a77b44273cfdd6b9da2caf480ddd573208e9633d41079")


@pytest.fixture
def ports():
    """PX4's two ports and the Pi's, joined as in a trial."""
    link = uarts.Uarts()
    pi = Devices(str(link.folder), {uarts.MAVLINK: 500_000, uarts.DDS: 921_600})
    link.met()
    pairs = [socket.socketpair() for _ in range(2)]
    for far, near in pairs:
        far.setblocking(False)
        near.setblocking(False)
    px4 = SimpleNamespace(serial=pairs[0][0].fileno(), dds=pairs[1][0].fileno())
    with closing(link):
        yield link, dict(zip((uarts.MAVLINK, uarts.DDS), pi.uarts)), px4, pairs[0][1], pairs[1][1]
    for s in (*(s for pair in pairs for s in pair), *(u.far for u in pi.uarts)):
        s.close()


def test_a_serial_port_carries_every_byte_either_way_in_the_time_its_wire_takes(ports):
    link, pi, px4, _, dds = ports
    said, port, second = bytes(range(256)) * 4, pi[uarts.DDS], 1_000_000_000
    takes = len(said) * 10 * second // 921_600
    port.command(0, said)
    port.look(takes - 1000)
    link.pump(px4, 0.)
    with pytest.raises(BlockingIOError):
        dds.recv(4096)
    port.look(takes + 1000)
    link.pump(px4, 0.)
    assert dds.recv(4096) == said

    dds.send(said[::-1])
    link.pump(px4, 0.)
    port.look(second)
    assert not port.due(second + takes - 1000)
    assert b"".join(data for _, data in port.due(second + takes + 1000)) == said[::-1] and link.lost == 0


def test_the_mavlink_port_refuses_the_pi_what_would_restart_px4_or_feed_its_sensors(ports):
    link, pi, px4, serial, _ = ports
    gcs, port = mav.MAVLink(None, srcSystem=255, srcComponent=190), pi[uarts.MAVLINK]
    arm = gcs.command_long_encode(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0).pack(gcs)
    reboot = gcs.command_long_encode(1, 1, mav.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, 0, 1, 0, 0, 0, 0, 0, 0).pack(gcs)
    pose = gcs.hil_gps_encode(1, 3, *([0] * 11), 9).pack(gcs)
    port.command(0, reboot + pose + arm)
    port.look(1_000_000_000)
    link.pump(px4, 0.)
    assert serial.recv(4096) == arm
    port.look(1_000_000_000)
    answer, = mav.MAVLink(None).parse_buffer(b"".join(d for _, d in port.due(2_000_000_000)))
    assert (answer.command, answer.result) == (mav.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, mav.MAV_RESULT_DENIED)


def test_the_router_gives_each_port_s_newest_program_whole_messages_and_px4_what_they_say():
    uart, tty = os.openpty()
    free = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2)]
    for s in free:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in free]
    for s in free:
        s.close()
    run = subprocess.Popen([sys.executable, "-u", router.__file__, os.ttyname(tty), *map(str, ports)], stdout=subprocess.PIPE)
    fcu = mav.MAVLink(None, srcSystem=1, srcComponent=1)
    beat = fcu.heartbeat_encode(2, 12, 0, 0, 4).pack(fcu)
    programs = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(3)]
    try:
        assert b"routing" in run.stdout.readline()
        for program, port in zip(programs, (ports[0], ports[0], ports[1])):
            program.settimeout(5)
            program.sendto(b"hello", ("127.0.0.1", port))
            assert os.read(uart, 100) == b"hello"
        os.write(uart, beat[:9])
        os.write(uart, beat[9:] + beat)
        for program in programs[1:]:
            assert program.recv(500) == beat and program.recv(500) == beat
        assert not select.select([programs[0]], [], [], 0.2)[0]  # another took its port
    finally:
        run.kill()
        run.wait()
        run.stdout.close()
        for s in programs:
            s.close()
        os.close(uart)
        os.close(tty)


def test_a_px4_told_to_power_off_stills_the_motors():
    hil, px4 = socket.socketpair()
    fc = Autopilot.__new__(Autopilot)
    fc.hil, fc.protocol, fc.streaming, fc.armed, fc.off = hil, mav.MAVLink(None), True, True, False
    fc.child = Child([sys.executable, "-c", "pass"])
    px4.close()
    try:
        assert [fc.exchange(fc.protocol.heartbeat_encode(6, 8, 0, 0, 4)) for _ in range(3)] == [(0., 0., 0., 0.)] * 3
        assert fc.off and not fc.armed
    finally:
        fc.child.end()
        hil.close()


# rosbridge needs no message packages: PX4's own topics are read and written through it
OWNER = r"""
import json, os, time
import rclpy
from dexi_interfaces.srv import FlightCommand
from websockets.sync.client import connect
rclpy.init()
node = rclpy.create_node("owner")
service = node.create_client(FlightCommand, "/dexi/flight/command")
assert service.wait_for_service(timeout_sec=15)
bridge = connect("ws://" + os.environ["ROBOT_HOST"] + ":9090", max_size=None)
def fly(command, value=0.0, timeout=30.0):
    asked = service.call_async(FlightCommand.Request(command=command, value=value, timeout=timeout))
    rclpy.spin_until_future_complete(node, asked)
    return [asked.result().success, asked.result().message]
def say(name, *what):
    print("SAID " + json.dumps([name, *what]), flush=True)
def ask(**message):
    bridge.send(json.dumps(message))
def heard():
    return json.loads(bridge.recv(timeout=10))["msg"]
"""
REFUSED = OWNER + r"""
say("unknown", *fly("fly_to_the_moon"))
say("not_armed", *fly("offboard_takeoff", 1.0, 6.0))
"""
LOST = OWNER + r"""
say("up", fly("arm"), fly("offboard_takeoff", 1.0))
say("disarm", *fly("disarm"))
ask(op="subscribe", topic="/fmu/out/vehicle_status_v1", type="px4_msgs/msg/VehicleStatus")
ask(op="subscribe", topic="/fmu/out/vehicle_local_position", type="px4_msgs/msg/VehicleLocalPosition", throttle_rate=200)
def told(seconds, until=lambda: False):  # the modes, each once and with when it began, and the heights PX4 tells of
    began, modes, heights = time.monotonic(), [], []
    while time.monotonic() < began + seconds and not until():
        message = heard()
        if "nav_state" not in message:
            heights.append(-message["z"])
        else:
            last["armed"] = message["arming_state"] == 2
            if not modes or modes[-1][0] != message["nav_state"]:
                modes.append([message["nav_state"], time.monotonic() - began])
    return modes, heights
last = {"armed": True}
fly("stop_offboard_heartbeat")
modes, heights = told(8)
say("lost", modes, min(heights), max(heights), last["armed"])
say("land", *fly("land", timeout=20.0))
told(15, until=lambda: not last["armed"])
say("landed", last["armed"])
"""
CAMERA = OWNER + r"""
from io import BytesIO
import numpy as np
from PIL import Image as Picture
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage
got = {"jpeg": [], "info": []}
for name, kind, topic in (("jpeg", CompressedImage, "image_raw/compressed"), ("info", CameraInfo, "camera_info")):
    node.create_subscription(kind, "/cam0/" + topic, lambda m, name=name: got[name].append((time.time(), m)),
                             qos_profile_sensor_data)
end = time.monotonic() + 6
while time.monotonic() < end:
    rclpy.spin_once(node, timeout_sec=0.1)
stamp = lambda m: m.header.stamp.sec + m.header.stamp.nanosec / 1e9
picture = got["jpeg"][-1][1]
jpeg = np.asarray(Picture.open(BytesIO(bytes(picture.data))).convert("RGB")).astype(int)
info = got["info"][-1][1]
times = [stamp(m) for _, m in got["jpeg"]]
names, counts = (line.split() for line in open("/proc/net/snmp") if line.startswith("Ip:"))
say("fragments", int(dict(zip(names, counts))["ReasmReqds"]))
say("camera", list(jpeg.shape), float(jpeg.std()), (len(times) - 1) / (times[-1] - times[0]),
    sorted(t - stamp(m) for t, m in got["jpeg"])[len(times) // 2],
    [info.width, info.height, info.k[0], info.k[2], info.k[5]], picture.header.frame_id,
    [i.topic_type for i in node.get_publishers_info_by_topic("/cam0/image_raw")])
"""
MAVLINK = r"""
import os, time
from mavsdk import Mavsdk, Configuration, ComponentType
from mavsdk.plugins.action import Action
from mavsdk.plugins.offboard import Offboard, VelocityBodyYawspeed
from mavsdk.plugins.telemetry import Telemetry
sdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
sdk.add_any_connection("udpout://" + os.environ["ROBOT_HOST"] + ":14550")
drone = sdk.first_autopilot(10)
telemetry, action, control = Telemetry(drone), Action(drone), Offboard(drone)
telemetry.set_rate_position_velocity_ned(5.0)
def wait_for(met, seconds=20):
    end = time.monotonic() + seconds
    while not met():
        assert time.monotonic() < end, telemetry.position_velocity_ned()
        time.sleep(0.05)
place = lambda: telemetry.position_velocity_ned().position
wait_for(lambda: 11 < telemetry.battery().voltage_v < 13)
control.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
time.sleep(1.5)
control.start()
action.arm()
control.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, -0.5, 0.0))
wait_for(lambda: telemetry.in_air() and place().down_m < -0.6)
control.set_velocity_body(VelocityBodyYawspeed(0.0, 0.0, 0.0, 0.0))
action.land()
wait_for(lambda: not telemetry.armed() and not telemetry.in_air())
print("LANDED", flush=True)
os._exit(0)  # MAVSDK's threads outlast its objects
"""
POWER_OFF = OWNER + r"""
topic = "/fmu/in/vehicle_command"
ask(op="advertise", topic=topic, type="px4_msgs/msg/VehicleCommand")
ask(op="subscribe", topic="/fmu/out/vehicle_status_v1", type="px4_msgs/msg/VehicleStatus")
heard()
off = {"command": 246, "param1": 2.0, "target_system": 1, "target_component": 1, "source_system": 1, "source_component": 1,
       "from_external": True}
end = time.monotonic() + 20
quiet = False
while not quiet and time.monotonic() < end:
    ask(op="publish", topic=topic, msg=off)
    try:
        bridge.recv(timeout=3)
    except TimeoutError:
        quiet = True
say("quiet", quiet)
"""


def test_the_raw_picture_is_camera_ross_with_the_colours_in_their_places():
    assert bgra(bytes([1, 2, 3, 4, 5, 6]), 2, 1).tolist() == [1, 2, 3, 255, 4, 5, 6, 255]


def flown(tmp_path, *steps) -> tuple[dict[str, dict], dict, list[float], dict]:
    """The steps from a computer beside the drone's: each one's outcome, what they said, the drone's heights and the
    trial's result."""
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    seal.build("world", "agent", "proxy")
    seal.build("dexi3")
    text, result, run = stack.counted_episode(tmp_path, "dexi3", drop_in.operator(None, "true", steps),
                                              case=REPO / "cases" / "h1-go.yaml", camera=True, limit_s=150.0)
    ran = drop_in.outcomes(text)
    assert list(ran) == [s.name if isinstance(s, Program) else s[0] for s in steps], text[-3000:]
    assert not [n for n, r in ran.items() if r["timed_out"] or r["exit"]], ran
    said = {name: what for r in ran.values()
            for name, *what in map(json.loads, re.findall(r"^SAID (.*?)\r?$", r["said"], re.M))}
    heights = [row["robot"][2] for row in map(json.loads, (Path(run) / "world" / "poses.jsonl").read_text().splitlines())
               if "robot" in row]
    return ran, said, heights, result


@pytest.mark.manual
@pytest.mark.stack
def test_droneblocks_program_flies_the_dexi_3_and_what_it_refuses_is_refused(tmp_path):
    """dexi_offboard's simple_flight.py, unedited and the first thing said to the drone, arms, takes off, holds and
    lands."""
    ran, said, heights, _ = flown(tmp_path, SIMPLE_FLIGHT, ("refused.py", REFUSED), ("camera.py", CAMERA))
    assert said["unknown"] == [False, "Unknown command: fly_to_the_moon"]
    assert said["not_armed"] == [False, "Command timed out"]
    assert "Flight sequence completed successfully!" in ran["simple_flight.py"]["said"]
    assert 1.3 < max(heights) < 1.8 and heights[-1] < 0.08, (max(heights), heights[-1])

    jpeg, varied, hz, age, info, frame, raw = said["camera"]
    assert (jpeg, frame, raw) == ([realtime.HEIGHT, realtime.WIDTH, 3], "camera", ["sensor_msgs/msg/Image"]), said["camera"]
    assert varied > 10 and 27 < hz < 31 and 0 < age < 0.1, said["camera"]
    assert info[:2] == [realtime.WIDTH, realtime.HEIGHT] and abs(info[2] - 577.7) < 0.1, info
    assert info[3:] == [realtime.WIDTH / 2, realtime.HEIGHT / 2], info
    assert said["fragments"] == [0], "the drone's messages were cut into IP fragments"


@pytest.mark.manual
@pytest.mark.stack
def test_the_dexi_3_holds_and_lands_when_its_setpoints_stop_and_flies_by_mavlink_until_it_is_off(tmp_path):
    """PX4 won't disarm in the air. When its setpoints stop it goes to Position by itself, holds its height, and lands
    when told. MAVSDK flies it on the MAVLink port as a ground station does, and PX4 told to power off does, with the
    trial going on to its end."""
    ran, said, heights, result = flown(tmp_path, ("lost.py", LOST), ("mavlink.py", MAVLINK), ("power_off.py", POWER_OFF))
    assert said["up"] == [[True, "Command completed"], [True, "Target reached"]]
    assert not said["disarm"][0] and "Disarm rejected by PX4" in said["disarm"][1]
    modes, lowest, highest, armed = said["lost"]
    assert [m for m, _ in modes] in ([14, 2], [2]) and modes[-1][1] < 2.0 and armed, said["lost"]  # Offboard, then Position
    assert 0.7 < lowest < highest < 1.3 and said["land"][0] and said["landed"] == [False], said

    assert "LANDED" in ran["mavlink.py"]["said"] and said["quiet"] == [True] and heights[-1] < 0.08, heights[-1]
    assert result["plant"]["px4"] == {**result["plant"]["px4"], "off": True, "serial_bytes_lost": 0}
