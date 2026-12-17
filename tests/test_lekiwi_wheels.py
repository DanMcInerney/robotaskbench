"""LeKiwi calibrated through the Feetech wire, physical base and encoder. No host or renderer required."""

import math
from contextlib import contextmanager

import mujoco as mj
import numpy as np
import pytest

from rtb.kits import sts3215 as st, sts3215_law as motor
from rtb.robots.lekiwi.kit import Kit


def _write(bus, sid, address, *data):
    body = bytes([sid, len(data) + 3, st.WRITE, address, *data])
    reply, _ = bus.feed(b"\xff\xff" + body + bytes([st.checksum(body)]))
    assert reply == st.status(sid)


def _base(*, floor=True, wall=False, dt=0.005, limit=1000, speed=1800):
    spec = mj.MjSpec()
    if floor:
        spec.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[2, 2, .01])
    if wall:
        spec.worldbody.add_geom(name="wall", type=mj.mjtGeom.mjGEOM_BOX, size=[.02, .5, .05], pos=[.25, 0, .05])
    kit = Kit({"camera": False})
    kit.physics = "calibrated"
    kit.build(spec, "r/", (0, 0, 0), 0)
    spec.option.timestep = dt
    m = spec.compile()
    d = mj.MjData(m)
    kit.bind(m, d, "r/", np.random.default_rng(0))
    mj.mj_forward(m, d)
    bus = st.Bus(list(kit.servos.values()))
    for sid, target in zip((7, 8, 9), (-speed, 0, speed)):
        _write(bus, sid, st.MODE, 1)
        _write(bus, sid, st.MAX_ACCELERATION, 254)  # LeRobot 0.6.1 Maximum_Acceleration
        _write(bus, sid, st.ACCELERATION, 254)  # Acceleration
        _write(bus, sid, st.TORQUE, 1)
        _write(bus, sid, st.TORQUE_LIMIT, limit % 256, limit // 256)
        raw = st.sign_magnitude(target, 15)
        _write(bus, sid, st.GOAL_VEL, raw % 256, raw // 256)
    return kit, bus


def _advance(kit, seconds):
    for _ in range(round(seconds / kit.control_dt)):
        kit.step_body(0)
        mj.mj_step(kit.model, kit.data)
        kit.sense_body()


def test_airborne_velocity_needs_current_and_spinning_wheels_coast():
    """The same signed goal with zero and normal effort. With power off, drag cannot reverse a wheel."""
    kit, bus = _base(floor=False, limit=0)
    for _ in range(40):
        _advance(kit, .005)
        sv = kit.servos[9]
        assert kit.data.ncon == 0
        assert not np.any(kit.data.ctrl[kit.drive])
        assert sv.telemetry()["current_a"] == 0
        assert abs(kit.wheel_speed[2]) < 1e-8, f"{kit.data.time:.3f} s, {kit.wheel_speed[2]:.2f} ticks/s at 0 A"
        assert abs(sv.present()[1]) < 20
    _write(bus, 9, st.TORQUE_LIMIT, 232, 3)
    _advance(kit, .2)
    assert sv.telemetry()["current_a"] > 0
    assert 1400 < sv.present()[1] < 1900
    assert sv.present()[0] > 0
    assert not np.any(kit.data.ctrl[kit.drive])
    _write(bus, 9, st.TORQUE, 0)
    speed = kit.wheel_speed[2]
    # Independent analytical solution for free decay with Coulomb and viscous losses.
    omega0 = speed * math.tau / 4096
    tau = (motor.ARMATURE + .5 * .05 * .0508**2) / motor.VISCOUS
    offset = motor.FRICTION / motor.VISCOUS
    for step in range(1, 41):
        _advance(kit, .005)
        assert sv.telemetry()["current_a"] == 0
        assert 0 < kit.wheel_speed[2] < speed, f"{kit.data.time:.3f} s, {kit.wheel_speed[2]:.2f} ticks/s"
        speed = kit.wheel_speed[2]
        expected = (omega0 + offset) * math.exp(-step * .005 / tau) - offset
        assert speed * math.tau / 4096 == pytest.approx(expected, rel=.01)


@pytest.mark.parametrize(("volts", "rpm"), [(6.0, 42), (7.4, 52)])
def test_unloaded_speed_against_c001_datasheet(volts, rpm):
    # Feetech C001 A/0 pp. 3–4. Force PWM saturation using the wire, above LeRobot's SDK cap.
    kit, _ = _base(floor=False, speed=5000)
    kit.set_supply(volts / 7.4)
    _advance(kit, .5)
    assert kit.servos[9].telemetry()["volts"] == volts
    assert kit.wheel_speed[2] * 60 / 4096 == pytest.approx(rpm, rel=.10)
    sample = kit.senses()
    kit.sense_body()
    assert kit.senses() == sample


def test_supported_unpowered_wheels_are_backdriven_by_the_ground():
    pulled, _ = _base(limit=0)
    pulled.data.qvel[0] = .35
    _advance(pulled, .05)
    assert pulled.data.qvel[0] < .30  # reaction must slow the body
    assert pulled.servos[7].present()[1] < -50 and pulled.servos[9].present()[1] > 50
    assert all(pulled.servos[i].telemetry()["current_a"] == 0 for i in (7, 8, 9))


def test_a_wall_blocks_the_chassis_while_the_wheels_slip():
    open_floor, _ = _base()
    blocked, _ = _base(wall=True)
    _advance(open_floor, 1.0)
    _advance(blocked, 1.0)
    assert open_floor.view.pos()[0] > .13
    assert .07 < blocked.view.pos()[0] < .09 and abs(blocked.data.qvel[0]) < .01
    assert blocked.wheel_slipping[2] and blocked.servos[9].present()[1] > 1000
    assert blocked.servos[9].telemetry()["current_a"] > open_floor.servos[9].telemetry()["current_a"]


def test_limited_airborne_acceleration_obeys_the_motor_impulse_bound():
    """Even with no losses or wheel inertia, 20 current units cannot spin up the reflected rotor any faster."""
    kit, bus = _base(floor=False)
    _write(bus, 9, st.PROTECTION_CURRENT, 20, 0)
    for _ in range(40):
        _advance(kit, .005)
        amps = kit.servos[9].telemetry()["current_a"]
        assert amps <= .13
        omega = kit.wheel_speed[2] * math.tau / 4096
        assert 0 <= omega <= motor.KT * .13 * kit.data.time / motor.ARMATURE, f"{kit.data.time:.3f} s, {omega:.3f} rad/s"
    assert omega > .1


def test_wall_approach_is_stable_at_half_timestep():
    coarse, _ = _base(wall=True)
    fine, _ = _base(wall=True, dt=.0025)
    for _ in range(20):
        _advance(coarse, .05)
        _advance(fine, .05)
        assert coarse.view.pos()[0] == pytest.approx(fine.view.pos()[0], abs=.005), f"{coarse.data.time:.3f} s"
        assert coarse.wheel_speed[2] == pytest.approx(fine.wheel_speed[2], abs=100), f"{coarse.data.time:.3f} s"


def test_reenable_after_a_disabled_goal_starts_the_arm_and_wheel_at_their_actual_positions():
    kit, bus = _base(floor=False, speed=1800)
    _write(bus, 1, st.MAX_ACCELERATION, 254)
    _write(bus, 1, st.GOAL_POS, 0, 12)  # +1025 steps. The arm starts unpowered.
    _write(bus, 9, st.TORQUE_LIMIT, 0, 0)
    for _ in range(100):
        kit.step_body(0)  # no movement, as on a bench with both shafts clamped
    _write(bus, 1, st.TORQUE, 1)
    _write(bus, 9, st.TORQUE_LIMIT, 232, 3)
    kit.step_body(0)
    kit.sense_body()
    # First tick after re-enabling should be identical to issuing the same goal at startup.
    fresh, fresh_bus = _base(floor=False, speed=1800)
    _write(fresh_bus, 1, st.MAX_ACCELERATION, 254)
    _write(fresh_bus, 1, st.GOAL_POS, 0, 12)
    _write(fresh_bus, 1, st.TORQUE, 1)
    fresh.step_body(0)
    fresh.sense_body()
    for sid in (9, 1):
        start = fresh.servos[sid].telemetry()["current_a"]
        assert 0 < start < 1
        assert kit.servos[sid].telemetry()["current_a"] == start, f"servo {sid}, 5 ms after enabling"


def test_a_bus_write_cannot_enable_a_superseded_wheel_goal(monkeypatch):
    kit, bus = _base(floor=False, limit=0)
    memory = kit.servos[9].mem
    read = type(memory).__getitem__
    sent = False

    def switch(registers, addr):
        nonlocal sent
        value = read(registers, addr)
        if registers is memory and isinstance(addr, slice) and not sent:
            sent = True
            # The host replaces (move, zero effort) with (stop, full effort) in ONE packet.
            _write(bus, 9, st.GOAL_VEL, 0, 0, 232, 3)
        return value

    monkeypatch.setattr(type(memory), "__getitem__", switch)
    _advance(kit, .01)
    assert sent
    assert kit.wheel_speed[2] == 0, f"spurious impulse to {kit.wheel_speed[2]:.1f} ticks/s"


@pytest.mark.parametrize("sid", (1, 9))
def test_one_bus_read_can_only_see_a_complete_sample(monkeypatch, sid):
    kit, bus = _base(floor=False)
    _write(bus, 1, st.TORQUE, 1)
    _write(bus, 1, st.GOAL_POS, 0, 12)
    _advance(kit, .05)
    memory = kit.servos[sid].mem
    group = type(memory).group
    depth = 0
    seen = []
    request = bytes((sid, 4, st.READ, 56, 15))

    def sample():
        return bus.feed(b"\xff\xff" + request + bytes([st.checksum(request)]))[0]

    @contextmanager
    def observe(registers):
        nonlocal depth
        with group(registers):
            depth += 1
            yield
            depth -= 1
        # Insert a whole 56–70 read at every point that the devices process could see a commit.
        if registers is memory and depth == 0:
            seen.append(sample())

    before = sample()
    monkeypatch.setattr(type(memory), "group", observe)
    _advance(kit, .005)
    after = sample()
    assert before != after and after in seen
    assert all(reply in (before, after) for reply in seen), f"servo {sid} returned a partial sample"


@pytest.mark.parametrize("sync", (False, True))
def test_bus_status_and_payload_describe_the_same_stall(monkeypatch, sync):
    kit, bus = _base(floor=False)
    memory = kit.servos[9].mem
    read = type(memory).__getitem__

    def trip(registers, addr):
        value = read(registers, addr)
        if registers is memory and isinstance(addr, slice):
            registers[st.STATUS] = st.ERR_OVERLOAD
        return value

    monkeypatch.setattr(type(memory), "__getitem__", trip)
    packet = bytes([254, 5, st.SYNC_READ, 65, 1, 9] if sync else [9, 4, st.READ, 65, 1])
    reply, _ = bus.feed(b"\xff\xff" + packet + bytes([st.checksum(packet)]))
    assert reply[4] == reply[5] == 0
    assert memory[st.STATUS] == st.ERR_OVERLOAD


@pytest.mark.parametrize("arm_busy", [False, True])
def test_direct_watchdog_stops_every_wheel_without_changing_acceleration(arm_busy):
    from rtb.mujoco.robots.direct_relays import DirectLeKiwiRelay

    kit, bus = _base()
    try:
        relay = DirectLeKiwiRelay(kit)
        relay.connect()
        relay.send(b'{"theta.vel": 45}')
        relay.tick(0)
        for sid in (7, 8, 9):
            assert kit.servos[sid].goal_velocity()
            _write(bus, sid, st.ACCELERATION, 30)
        for frame in range(1, 17):
            if arm_busy:
                relay.send(b'{"arm_shoulder_pan.pos": 5}')
            relay.tick(frame / 30)
            for sid in (7, 8, 9):
                assert bool(kit.servos[sid].goal_velocity()) == (frame <= 15), (sid, frame)
                assert kit.servos[sid].mem[st.ACCELERATION] == 30
    finally:
        kit.close()
