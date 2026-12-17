"""Drive the follower's real register file through protocol 0, including LeRobot's startup writes."""

from pathlib import Path

import pytest

from rtb.kits import sts3215 as st
from rtb.kits.so101_arm import STEPS_PER_RAD
from rtb.kits.sts3215_law import Law


def write(bus, addr, value, *, sync=False):
    packet = [254, 6, st.SYNC_WRITE, addr, 1, 1, value] if sync else [1, 4, st.WRITE, addr, value]
    reply, _ = bus.feed(b"\xff\xff" + bytes(packet) + bytes([st.checksum(bytes(packet))]))
    assert reply == (b"" if sync else st.status(1))


def test_acceleration_limit_is_latched_at_write_on_both_bus_paths():
    sv = st.Servo(1, 0, 0, 4095)
    bus = st.Bus([sv])
    write(bus, 41, 254)
    write(bus, 85, 254)
    assert sv.mem[41] == 50  # increasing the maximum alone does not restore the earlier request
    write(bus, 41, 254, sync=True)
    assert sv.acceleration_steps_s2 == 25400
    write(bus, 41, 0)
    write(bus, 86, 2)
    assert sv.acceleration_steps_s2 == 50800
    write(bus, 85, 0)
    assert sv.acceleration_steps_s2 == 0
    write(bus, 41, 25)
    assert sv.acceleration_steps_s2 == 2500


def test_follower_wire_settings():
    servos = [st.Servo(i, 0, 0, 4095) for i in range(1, 7)]
    bus = st.Bus(servos)
    for line in (Path(__file__).parent / "fixtures/lerobot_so101.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        bus.feed(bytes.fromhex(line.split()[1]))
    assert all(s.p_gain == 16 and s.acceleration_steps_s2 == 25400 for s in servos)
    assert servos[-1].max_torque_ratio == 0.5
    assert servos[-1].protection_current_a == 1.625


def test_acceleration_cruise_braking_and_reversal_are_target_constraints_only():
    law = Law(0)
    dt = 0.005
    # 0.1 s acceleration to 500 steps/s, 0.3 s cruise, 0.1 s braking over 200 steps.
    for k in range(1, 121):
        tau = law.torque(200 / STEPS_PER_RAD, 0, 0, 16, True, dt,
                         acceleration=5000 / STEPS_PER_RAD, max_speed=500 / STEPS_PER_RAD)
        t = k * dt
        expected = (2500*t*t if t < 0.1 else 500*t - 25 if t < 0.4 else 200 - 2500*max(0, 0.5-t)**2)
        assert law.target * STEPS_PER_RAD == pytest.approx(expected, abs=0.05), f"t={t} s"
        assert tau >= 0  # stalled shaft still delivers torque
    for _ in range(20):
        law.torque(-1, 0, 0, 16, True, dt, acceleration=10)
    at = law.target
    law.torque(1, 0, 0, 16, True, dt, acceleration=10)
    assert law.target < at  # cannot reverse instantly


@pytest.mark.parametrize("volts,kgf_cm,rpm", [(6.0, 16.5, 42), (7.4, 19.5, 52)])
def test_c001_voltage_speed_and_stall_envelope(volts, kgf_cm, rpm):
    # FEETECH STS3215-C001 A/1, p. 3. Compare locked shaft and running free as distinct experiments.
    from math import pi
    from rtb.kits.sts3215_law import VISCOUS, FRICTION

    motor = Law(2)
    stall = motor.torque(2, 0, 0, 32, True, .005, volts=volts)
    assert stall == pytest.approx(kgf_cm * .0980665, rel=.1), f"{volts} V, {stall} N m at rest"
    assert motor.current_a == pytest.approx(2.5 if volts == 7.4 else 2.0, rel=.1)
    for share in (.9, 1.1):
        speed = share * rpm * pi / 30
        drive = motor.torque(2, 0, speed, 32, True, .005, volts=volts)
        net = drive - VISCOUS * speed - FRICTION
        assert (share - 1) * net < 0, f"{volts} V, {net} N m at {speed} rad/s"


def swing(kg, reach_m, volts, speed, angle=1.571):
    """Raise a known point mass from hanging. Return t, angle, shaft speed and delivered effort in SI."""
    from types import SimpleNamespace

    import mujoco as mj
    import numpy as np

    from rtb.kits import sts3215_law as motor
    from rtb.validate.servos import pendulum

    rod = .080
    spec, hinge = pendulum(SimpleNamespace(mass=kg, rod_mass=rod, length=reach_m))
    motor.joint_setup(hinge)
    motor.actuator_setup(spec.add_actuator(target="servo", trntype=mj.mjtTrn.mjTRN_JOINT))
    m = spec.compile()
    d = mj.MjData(m)
    law = Law(0.)
    dt = m.opt.timestep
    gravity = (kg + rod / 2) * 9.81 * reach_m
    inertia = (kg + rod / 3) * reach_m**2 + motor.ARMATURE
    trajectory = []
    for i in range(round(3 / dt)):
        q, v = float(d.qpos[0]), float(d.qvel[0])
        d.ctrl[0] = law.torque(angle, q, v, 16, True, dt, acceleration=25400 / STEPS_PER_RAD,
                               max_speed=speed, volts=volts)
        mj.mj_step(m, d)
        assert abs(d.qfrc_bias[0] - gravity * np.sin(q)) < 1e-6, f"gravity at {i * dt} s"
        assert abs(d.M[0] - inertia) < 1e-8, f"inertia at {i * dt} s"
        tau = float(d.actuator_force[0])
        assert tau * v <= volts * abs(law.current_a) + 1e-7, f"power at {i * dt} s"
        trajectory.append((i * dt, q, v, tau))
    return np.array(trajectory).T


def test_loaded_trajectory_under_changes_of_reach_mass_pose_voltage_and_speed():
    light, loaded, low, slow, extended, inclined = [
        swing(*args) for args in ((.25, .1, 7.4, 5), (1., .1, 7.4, 5), (1., .1, 6., 5),
                                  (1., .1, 7.4, 1), (1., .25, 7.4, 5), (1., .25, 7.4, 5, .5))
    ]

    def rise(trial):
        t, q, _, _ = trial
        return t[q >= 1.2][0]

    assert rise(light) < rise(loaded) < rise(low) < rise(slow)
    assert max(light[2]) > max(loaded[2]) > max(low[2]) > max(slow[2])
    assert light[1, -1] > loaded[1, -1] > low[1, -1] > extended[1, -1]
    assert max(abs(loaded[1, -40:] - slow[1, -40:])) < .015  # speed changes rise, little static sag
    # Horizontal needs 2.55 N m at full reach. It overshoots equilibrium and falls back
    # under gravity despite full power. The very same payload is within reach at 0.5 rad.
    assert max(extended[1]) > extended[1, -1] + .2
    assert extended[3, -1] == pytest.approx(19.5 * .0980665, rel=.03)
    assert .35 < inclined[1, -1] < .5 and inclined[3, -1] < 1.3
    for t, _, speed, _ in (light, loaded, low, slow, extended, inclined):
        for at, v in zip(t[-40:], speed[-40:], strict=True):
            assert abs(v) < .01, f"unsettled at {at} s, {v} rad/s"
