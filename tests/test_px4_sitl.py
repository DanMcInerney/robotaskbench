"""The indoor quad's evidence must come from PX4, its motors and its own camera."""
import json
from pathlib import Path

import numpy as np
import pytest
from pymavlink.dialects.v20 import common as mav

from rtb.bridges.px4_wire import Px4Wire, permitted
from rtb.core.case import load_case
from rtb.install import needs
from rtb.kits.wire import kit_link
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.traits import traits_for


def mission(n):
    return next(Path("suites/standard/cases").glob(f"task-{n}-*.yaml"))


def test_native_px4_is_a_distinct_wire_and_describes_the_equipment():
    link = kit_link("dexi3")
    assert issubclass(link.wire, Px4Wire) and not link.wire.logs_commands
    assert "native PX4" in link.about({})
    assert "snapshot.jpg" in link.about({})
    assert "19860" not in link.about(load_case(mission(26)).robot.options)
    assert {"sensor.rangefinder", "sensor.optical_flow", "sensor.imu"} <= traits_for("dexi3").capabilities()
    assert "sensor.gps" not in traits_for("dexi3").capabilities()
    assert needs.sdks(["dexi3"]) == ["mavsdk"]
    assert not needs.firmware_builds(["dexi3"])
    assert not issubclass(kit_link("scout_drone").wire, Px4Wire)


def test_serial_link_only_accepts_intact_operator_messages():
    gcs = mav.MAVLink(None, srcSystem=255, srcComponent=190)
    heartbeat = gcs.heartbeat_encode(6, 8, 0, 0, 4).pack(gcs)
    arm = gcs.command_long_encode(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0).pack(gcs)
    assert permitted(gcs, heartbeat) and permitted(gcs, arm)
    assert not permitted(gcs, heartbeat + arm)
    assert not permitted(gcs, arm[:-1] + bytes([arm[-1] ^ 1]))
    for force in (21196, 21195.75):
        assert not permitted(gcs, gcs.command_long_encode(1, 1, 400, 0, 1, force, 0, 0, 0, 0, 0).pack(gcs))
    assert not permitted(gcs, gcs.param_set_encode(1, 1, b"SYS_AUTOSTART", 0, 6).pack(gcs))
    assert not permitted(gcs, gcs.hil_sensor_encode(1, *([0.] * 13), 0).pack(gcs))
    assert not permitted(gcs, gcs.battery_status_encode(0, 2, 1, 2500, [4000] * 10, 0, 0, 0, 100).pack(gcs))


def test_replay_drives_individual_rotors_and_rejects_a_missing_tick(tmp_path):
    case = load_case(mission(26))
    path = tmp_path / "outputs.npy"
    np.save(path, [[0.] * 4] * 25 + [[1.5] * 4] * 100)
    plant = MujocoPlant()
    plant.add_replay("robot", path)
    try:
        plant.reset(case, 0)
        body = plant.body("robot")
        assert plant.lag_line_s() == .15
        assert body.motors_stopped()
        assert not plant.command({"verb": "move_to_point", "x": 2., "y": 2.})["ok"]
        plant.step(.1)
        assert body.motors_stopped() and body.view.pos()[2] < .06
        plant.step(.4)
        assert not body.motors_stopped() and body.view.pos()[2] > .3
        with pytest.raises(RuntimeError, match="motor log ends"):
            plant.step(.004)
    finally:
        plant.close()


def test_plant_pace_skips_local_adapters_when_wall_clock_host_paces_the_world():
    """In mixed wall-clock + local-adapter trials (`task-33`: `dexi3 + lekiwi`), `JointBoot` already paces every
    physics step; wiring `ep.pacer.sync(..., lead_s=control_dt)` onto `Px4Quad` would double-pace and shift the whole
    world 50 ms behind the wall-clock host. Worlds without a wall-clock host still pace their local adapters."""

    class FakeAdapter:
        def __init__(self, *, wall_clock: bool = False):
            self.on_wall_clock = wall_clock
            self.wait = None

        def pace(self, wait):
            self.wait = wait

    wait = object()
    mixed = MujocoPlant.__new__(MujocoPlant)
    scout, carrier = FakeAdapter(wall_clock=False), FakeAdapter(wall_clock=True)
    mixed.adapters = {"scout": scout, "carrier": carrier}
    mixed.pace(wait)
    assert scout.wait is None and carrier.wait is None

    local_only = MujocoPlant.__new__(MujocoPlant)
    drone, rover = FakeAdapter(wall_clock=False), FakeAdapter(wall_clock=False)
    local_only.adapters = {"eagle": drone, "rover": rover}
    local_only.pace(wait)
    assert drone.wait is wait and rover.wait is wait


# This program runs inside the standard offline agent image, over the solver's normal network.
FLIGHT = r"""
import os, time, urllib.request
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
wait_for(lambda: telemetry.health().is_local_position_ok, 6)
assert not telemetry.health().is_global_position_ok
wait_for(lambda: 11 < telemetry.battery().voltage_v < 13, 4)
initial_voltage = telemetry.battery().voltage_v
start = frame()
velocity(0., 0.)
time.sleep(1.3)
control.start()
time.sleep(.3)
action.arm()
velocity(0., -.5)
wait_for(lambda: telemetry.in_air() and position().down_m < -.55, 9)
velocity(0., 0.)
assert frame() != start
velocity(.35, 0.)
wait_for(lambda: position().north_m > .4, 5)
velocity(0., 0.)
time.sleep(17)
assert telemetry.in_air() and 11 < telemetry.battery().voltage_v < initial_voltage
action.land()
wait_for(lambda: not telemetry.armed() and not telemetry.in_air(), 13)
assert telemetry.battery().voltage_v < initial_voltage
"""


@pytest.mark.manual
@pytest.mark.stack(lane="sealhost", robots=())
def test_sealed_px4_mavsdk_flight_and_replay(tmp_path):
    from rtb.box.solver import Solver
    from rtb.testing.replay import differences, first_trace_difference, replay
    from rtb.trial import trial as seal
    from rtb.trial.play import play

    seal.build()
    if not seal.gpu_ready():
        pytest.skip("requires a container GPU")
    path = tmp_path / "depot.yaml"
    case = load_case(mission(25)).model_copy(update={"limit_s": 40.})
    path.write_text(case.model_dump_json(exclude_none=True))
    out = tmp_path / "flight"
    player = Solver(name="flight", internet=False, command=["python", "-c", FLIGHT])
    run = play(path, "dexi3", 0, player, out)
    assert run["valid"] and run["agent_exit"] == 0, run["problems"]
    result = run["result"]
    assert result["clock"]["mode"] == "realtime" and not result["clock"]["lag_flagged"]
    assert result["plant"]["host"]["firmware"] == "PX4 v1.16.1"
    assert 0 < result["score"]["value"] < 1 and not result["success"]
    poses = [json.loads(line)["robot"] for line in (out / "world/poses.jsonl").read_text().splitlines()[:-1]]
    assert max(p[2] for p in poses) > .4 and poses[-1][2] < .07
    assert max(p[0] for p in poses) - poses[0][0] > .25
    assert sum(p[2] > .15 for p in poses) >= 15 * 20  # sustained flight at 20 pose samples per second
    log = (out / "robot/px4.log").read_text()
    assert "Battery unhealthy" not in log and "Failsafe activated" not in log
    assert np.max(np.load(out / "robot/motors.npy")[-1]) < .001
    got, trace, expected = replay(out)
    assert not differences(got, expected)
    recorded = [json.loads(line) for line in (out / "world/trace.jsonl").read_text().splitlines()]
    assert first_trace_difference(trace, recorded) is None
