"""The Holybro X500 on PX4: its link, its motors and its camera (rtb/bridges/px4_wire.py, rtb/mujoco/robots/px4.py)."""
import base64
import itertools
import json
import math
import os
import socket
import sys
import threading
import time
import urllib.request
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pymavlink.dialects.v20 import common as mav

from rtb.box.solver import Solver
from rtb.bridges.px4_wire import CAMERA, Px4Wire, permitted, read
from rtb.core.case import load_case
from rtb.core.ending import Stopped, telling
from rtb.hosts import gpus
from rtb.hosts.px4 import Autopilot
from rtb.hosts.room import MachineUnready
from rtb.install import needs
from rtb.kits.wire import kit_link
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.traits import traits_for
from rtb.testing.replay import differences, first_trace_difference, replay
from rtb.trial import trial as seal
from rtb.trial.play import play


def mission(n):
    return next(Path("suites/standard/cases").glob(f"task-{n}-*.yaml"))


def test_a_solver_is_told_what_its_drone_has_outdoors_and_in_the_storm():
    about = kit_link("holybro_x500").about
    assert "has a global position and a home" in about({}) and "snapshot.jpg" in about({})
    storm = about(load_case(mission(29)).robot.options)
    assert "No GPS" in storm and "compass" in storm and "magnetic north" in storm
    assert needs.sdks(["holybro_x500"]) == ["mavsdk"]  # which `rtb setup` installs


@pytest.mark.parametrize("fails", ["raise SystemExit(139)", "motors(); time.sleep(60)"], ids=["dies", "hangs"])
def test_a_px4_that_fails_as_it_starts_did_not_boot_and_the_trial_is_played_again(tmp_path, monkeypatch, fails):
    etc, died = tmp_path / "px4/etc", tmp_path / "px4/bin/px4"
    (etc / "init.d-posix/airframes").mkdir(parents=True)
    (etc / "init.d-posix/airframes/4001_gz_x500").touch()
    (etc / "init.d-posix/rcS").write_text(
        "param select-backup $PARAM_BACKUP_FILE\nfor f in ${R}etc/init.d-posix/airframes/\n. px4-rc.simulator\n"
        ". px4-rc.mavlink\nuxrce_dds_client start -t udp -p $uxrce_dds_port $uxrce_dds_ns\n")
    died.parent.mkdir()
    died.write_text(f"""#!{sys.executable}
import re, socket, time
from pymavlink.dialects.v20 import common as mav
link = socket.create_connection(("127.0.0.1", int(re.search(r"127.0.0.1 (\\d+)", open("init").read())[1])))
def motors(): link.sendall(mav.MAVLink(None).hil_actuator_controls_encode(0, [0.0] * 16, 0, 0).pack(mav.MAVLink(None)))
link.recv(1)
print("its last words", flush=True)
{fails}
""")
    died.chmod(0o755)
    monkeypatch.setenv("PATH", str(died.parent), prepend=os.pathsep)
    with pytest.raises(RuntimeError), telling(tmp_path / "world"):
        with closing(Autopilot("4001_gz_x500", {})) as fc:
            for _ in range(100):
                fc.exchange(mav.MAVLink_heartbeat_message(2, 12, 0, 0, 4, 3))
                time.sleep(0.01)
    failed = Stopped.of(tmp_path / "world", 2).start_error("")
    assert isinstance(failed, MachineUnready) and "its last words" in str(failed), failed


def test_the_link_passes_what_a_ground_station_sends_and_nothing_that_feeds_the_simulated_sensors():
    gcs = mav.MAVLink(None, srcSystem=255, srcComponent=190)

    def passes(packet):
        return permitted(read(gcs, packet))

    heartbeat = gcs.heartbeat_encode(6, 8, 0, 0, 4).pack(gcs)
    arm = gcs.command_long_encode(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0).pack(gcs)
    assert passes(heartbeat) and passes(arm)
    assert not passes(heartbeat + arm)
    assert not passes(arm[:-1] + bytes([arm[-1] ^ 1]))
    assert passes(gcs.param_set_encode(1, 1, b"MPC_XY_VEL_MAX", 5, 9).pack(gcs))
    assert passes(gcs.mission_count_encode(1, 1, 3, 0).pack(gcs))
    for name in (b"SIM_BAT_DRAIN", b"SYS_FAILURE_EN", b"SYS_HITL"):
        assert not passes(gcs.param_set_encode(1, 1, name, 0, 6).pack(gcs))
    for command in (mav.MAV_CMD_PREFLIGHT_REBOOT_SHUTDOWN, mav.MAV_CMD_INJECT_FAILURE):
        assert not passes(gcs.command_long_encode(1, 1, command, 0, 1, 0, 0, 0, 0, 0, 0).pack(gcs))
        assert not passes(gcs.command_int_encode(1, 1, 0, command, 0, 0, 1, 0, 0, 0, 0, 0, 0).pack(gcs))
    for fed in (gcs.hil_sensor_encode(1, *([0.] * 13), 0), gcs.hil_gps_encode(1, 3, *([0] * 11), 9),
                gcs.serial_control_encode(10, 0, 0, 0, 0, [0] * 70), gcs.file_transfer_protocol_encode(0, 1, 1, [0] * 251),
                gcs.battery_status_encode(0, 2, 1, 2500, [4000] * 10, 0, 0, 0, 100)):
        assert not passes(fed.pack(gcs))


def test_a_program_run_again_and_again_always_finds_the_drone():
    """The link serves four programs at once, and one that ended makes room."""
    gcs = mav.MAVLink(None, srcSystem=255, srcComponent=190)
    fcu = mav.MAVLink(None, srcSystem=1, srcComponent=1)
    adapter = SimpleNamespace(traits=traits_for("holybro_x500"), options={"camera": False})
    with closing(Px4Wire("127.0.0.1", port=0)) as link, ExitStack() as opened:
        px4, serial = map(opened.enter_context, socket.socketpair())
        serial.setblocking(False)
        link.attach(SimpleNamespace(add_link=lambda robot, link: None))
        link.start(adapter, 0)

        def program(t):
            """A new one, which says it is there at `t`: whether it hears the drone."""
            udp = opened.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            udp.settimeout(.2)
            udp.sendto(gcs.heartbeat_encode(6, 8, 0, 0, 4).pack(gcs), (link.host, link.port))
            px4.sendall(fcu.heartbeat_encode(2, 12, 0, 0, 4).pack(fcu))
            link.pump(SimpleNamespace(serial=serial.fileno()), t)
            try:
                return len(udp.recv(512)) > 0
            except TimeoutError:
                return False

        # One after another, then four at once and a fifth
        assert all(program(5. * n) for n in range(8))
        assert all(program(100. + n / 10) for n in range(4)) and not program(100.5)
        assert program(104.)


def test_a_drones_camera_server_sends_each_picture_once_and_whole():
    """The world holds a picture up at every tick until the next one, and a program asks whenever it likes."""
    adapter = SimpleNamespace(traits=traits_for("holybro_x500"), options={})
    taken = [bytes([65 + n % 26]) * (200_000 if n % 2 else 20) for n in range(60)]
    done, ep = threading.Event(), SimpleNamespace(sides={"robot": SimpleNamespace(obs={})})

    def fly(link):
        while not done.is_set():
            for n, picture in enumerate(taken):
                shown = {"t": n / 10, "data": base64.b64encode(picture).decode()}
                for _ in range(5):
                    ep.sides["robot"].obs = {"camera": dict(shown)}
                    link.send(ep, None)
                    time.sleep(0.004)

    with closing(Px4Wire("127.0.0.1", port=0)) as link:
        link.attach(SimpleNamespace(add_link=lambda robot, link: None))
        link.start(adapter, 0)
        threading.Thread(target=fly, args=(link,), daemon=True).start()
        about = f"http://{link.host}:{CAMERA}"
        try:
            with urllib.request.urlopen(f"{about}/stream.mjpeg", timeout=5) as stream:
                seen = []
                while len(seen) < 40:
                    while not (line := stream.readline()).startswith(b"Content-Length"):
                        assert line
                    stream.readline()
                    seen.append(stream.read(int(line.split(b":")[1])))
            assert all(a != b for a, b in itertools.pairwise(seen))
            for _ in range(300):
                with urllib.request.urlopen(f"{about}/snapshot.jpg", timeout=5) as answer:
                    assert answer.read() in taken
        finally:
            done.set()


def test_replay_drives_individual_rotors_and_rejects_a_missing_tick(tmp_path):
    case = load_case(mission(29))
    path = tmp_path / "outputs.npy"
    np.save(path, [[0.] * 4] * 25 + [[8.] * 4] * 100)
    plant = MujocoPlant()
    plant.add_replay("robot", path)
    try:
        plant.reset(case, 0)
        body = plant.body("robot")
        ground = body.view.pos()[2]
        assert plant.lag_line_s() == .15
        assert body.motors_stopped()
        assert not plant.command({"verb": "move_to_point", "x": 2., "y": 2.})["ok"]
        plant.step(.1)
        assert body.motors_stopped() and abs(body.view.pos()[2] - ground) < .03
        plant.step(.4)
        assert not body.motors_stopped() and body.view.pos()[2] > ground + .3
        with pytest.raises(RuntimeError, match="motor log ends"):
            plant.step(.004)
    finally:
        plant.close()


def test_plant_pace_skips_local_adapters_when_wall_clock_host_paces_the_world():
    """Paced twice, a world with a robot on the wall clock would run 50 ms behind that robot's host."""

    wait = object()
    for wall_clocks, paced in (((False, True), []), ((False, False), [wait, wait])):
        plant, waits = MujocoPlant.__new__(MujocoPlant), []
        plant.adapters = {f"robot{i}": SimpleNamespace(on_wall_clock=on, pace=waits.append) for i, on in enumerate(wall_clocks)}
        plant.pace(wait)
        assert waits == paced


# This program runs inside the standard offline agent image, over the solver's normal network.
FLIGHT = r"""
import math, os, time, urllib.request
from mavsdk import Mavsdk, Configuration, ComponentType
from mavsdk.plugins.action import Action
from mavsdk.plugins.offboard import Offboard, VelocityBodyYawspeed
from mavsdk.plugins.telemetry import Telemetry

host = os.environ["ROBOT_HOST"]
sdk = Mavsdk(Configuration.create_with_component_type(ComponentType.GROUND_STATION))
sdk.add_any_connection("udpout://" + host + ":14550")
drone = sdk.first_autopilot(5)
assert drone is not None
telemetry, action, control = Telemetry(drone), Action(drone), Offboard(drone)
def wait_for(pred, seconds):
    end = time.monotonic() + seconds
    while not pred():
        assert time.monotonic() < end, telemetry.health()
        time.sleep(.05)
def frame():
    image = urllib.request.urlopen("http://" + host + ":19860/snapshot.jpg", timeout=3).read()
    assert image.startswith(b"\xff\xd8") and len(image) > 3000
    return image
def velocity(x, down):
    control.set_velocity_body(VelocityBodyYawspeed(x, 0., down, 0.))
def position():
    return telemetry.position_velocity_ned().position
wait_for(lambda: telemetry.health().is_local_position_ok and telemetry.health().is_global_position_ok, 6)
wait_for(lambda: 14 < telemetry.battery().voltage_v < 17, 4)  # four cells
initial_voltage = telemetry.battery().voltage_v
start = frame()
velocity(0., 0.)
time.sleep(1.3)
control.start()
time.sleep(.3)
action.arm()
velocity(0., -.5)
ground = position()
wait_for(lambda: telemetry.in_air() and position().down_m < ground.down_m - .55, 9)
velocity(0., 0.)
assert frame() != start
velocity(.35, 0.)
wait_for(lambda: math.hypot(position().north_m - ground.north_m, position().east_m - ground.east_m) > .4, 5)
velocity(0., 0.)
time.sleep(6)
assert telemetry.in_air() and 14 < telemetry.battery().voltage_v < initial_voltage
action.land()
wait_for(lambda: not telemetry.armed() and not telemetry.in_air(), 13)
"""


@pytest.mark.manual
@pytest.mark.stack
def test_sealed_px4_mavsdk_flight_and_replay(tmp_path):
    seal.build()
    if gpus.chosen() == gpus.CPU:
        pytest.skip("requires a container GPU")
    path = tmp_path / "trail.yaml"
    case = load_case(mission(30)).legs()[0]
    case.limit_s = 60.
    path.write_text(case.model_dump_json(exclude_none=True, exclude={"part"}), encoding="utf-8")
    out = tmp_path / "flight"
    player = Solver(name="flight", internet=False, command=["python", "-c", FLIGHT])
    run = play(path, 0, player, out, robot="holybro_x500")
    assert run["valid"] and run["agent_exit"] == 0, run["problems"]
    result = run["result"]
    assert result["clock"]["mode"] == "realtime" and not result["clock"]["lag_flagged"]
    assert result["plant"]["host"]["firmware"] == "PX4 v1.16.1"
    assert 0 < result["score"]["value"] < 1 and not result["success"]
    poses = [json.loads(line)["robot"] for line in (out / "world/poses.jsonl").read_text().splitlines()[:-1]]
    height = [p[2] - poses[0][2] for p in poses]
    assert max(height) > .4 and abs(height[-1]) < .05
    assert max(math.dist(p[:2], poses[0][:2]) for p in poses) > .25
    assert sum(z > .15 for z in height) >= 5 * 20  # sustained flight at 20 pose samples per second
    log = (out / "robot/px4.log").read_text()
    assert "Battery unhealthy" not in log and "Failsafe activated" not in log
    assert np.max(np.load(out / "robot/motors.npy")[-1]) < .001
    got, trace, expected = replay(out)
    assert not differences(got, expected)
    recorded = [json.loads(line) for line in (out / "world/trace.jsonl").read_text().splitlines()]
    assert first_trace_difference(trace, recorded) is None
