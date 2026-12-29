"""ALOHA's and Stretch 3's DYNAMIXEL servos (rtb/kits/xseries.py's full models, rtb/kits/xservo.py) from outside:
ROBOTIS's own client (third_party/robotis/dynamixel_sdk/) makes the calls the two robots' drivers make, in their
order, while each servo turns a real joint of a MuJoCo body. The drivers are interbotix_xs_driver v0.3.7's
xs_driver.cpp, with the ALOHA follower's aloha_vx300s.yaml, and stretch_body 0.7.31's DynamixelXL430 and
DynamixelHelloXL430, with the Stretch 3's parameters. What they must see is the e-Manual's."""

import math
import sys
from pathlib import Path

import mujoco
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "robotis"))

from dynamixel_sdk.group_sync_read import GroupSyncRead  # noqa: E402
from dynamixel_sdk.group_sync_write import GroupSyncWrite  # noqa: E402
from dynamixel_sdk.packet_handler import PacketHandler  # noqa: E402

from rtb.hosts.links import Accepted  # noqa: E402
from rtb.hosts.realtime.tables import DEVICES, PLANT, Layout, Registers, Tables  # noqa: E402
from rtb.kits import xservo as xs  # noqa: E402
from rtb.kits.dynamixel import ACCESS, ALERT, DATA_LIMIT, DATA_RANGE, DynamixelBus  # noqa: E402
from rtb.kits.xl330 import joint_setup  # noqa: E402
from rtb.kits.xseries import XC430W240, XL430W250Full, XM430W350, XM540W270  # noqa: E402


DT = 0.002  # s, a physics step
OK, TIMED_OUT = 0, -3001  # the client's COMM_SUCCESS and COMM_RX_TIMEOUT
RPM = 60.0 / (2.0 * math.pi)


class Joint:
    """A link on a hinge about a vertical axis, driven by its `servos` (each a (register file, XServo))."""

    def __init__(self, *servos, inertia=0.02, stop=None):
        reach = "" if stop is None else f'limited="true" range="-20 {stop}"'
        spec = mujoco.MjSpec.from_string(f"""<mujoco><compiler angle="radian"/><option timestep="{DT}" integrator="implicitfast"/>
            <worldbody><body><joint name="j" axis="0 0 1" {reach}/><inertial pos="0 0 0" mass="1" diaginertia="{inertia} {inertia}
            {inertia}"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>""")
        joint_setup(spec.joints[0], 0.0)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.servos = servos
        self.load = 0.0  # N·m on the link

    def step(self, volts, powered):
        d = self.data
        d.qfrc_applied[0] = self.load
        xs.apply(self.model, d, 0, 0, *(law.step(s, d.qpos[0], d.qvel[0], volts, powered) for s, law in self.servos))
        mujoco.mj_step(self.model, d)

    @property
    def angle(self):
        return self.data.qpos[0]

    @property
    def rpm(self):
        return self.data.qvel[0] * RPM


class Port:
    """The client's PortHandler, with the servos' bus and the physics behind it: time passes while the client waits."""

    def __init__(self, *joints, volts=12.0, baud=1_000_000, devices=None):
        self.joints, self.volts, self.is_using = joints, volts, False
        self.bus = DynamixelBus(devices or [s for j in joints for s, _ in j.servos], baud)
        self.t = self.stepped = 0  # ns
        self.rx, self.results = [], []
        self.wait(3 * DT)
        self.bus.powered = True

    def wait(self, seconds):
        until = self.t + round(seconds * 1e9)
        while self.stepped <= until:
            for joint in self.joints:
                joint.step(self.volts, self.bus.powered)
            self.stepped += round(DT * 1e9)
        self.t = until

    def getBaudRate(self):
        return self.bus.baud

    def clearPort(self):
        pass

    def writePort(self, packet):
        out, results = self.bus.take(self.t, bytes(packet))
        self.results += results
        self.rx += [(at, b) for at, raw in out for b in raw]
        self.wait(len(packet) * 10 / self.bus.baud)
        return len(packet)

    def readPort(self, n):
        if not self.rx or self.rx[0][0] > self.t:
            self.wait(50e-6)
        got = []
        while self.rx and self.rx[0][0] <= self.t and len(got) < n:
            got.append(self.rx.pop(0)[1])
        return got

    def setPacketTimeout(self, n):
        self.setPacketTimeoutMillis(n * 10e3 / self.bus.baud + 34.0)

    def setPacketTimeoutMillis(self, ms):
        self.until = self.t + ms * 1e6

    def isPacketTimeout(self):
        return self.t > self.until


class Client:
    """ROBOTIS's packet handlers on a `Port`."""

    def __init__(self, port):
        self.port, self.v1, self.v2 = port, PacketHandler(1.0), PacketHandler(2.0)

    def write(self, dev_id, addr, n, value, error=0):
        """A register's write, which must be answered with `error`."""
        call = {1: self.v2.write1ByteTxRx, 2: self.v2.write2ByteTxRx, 4: self.v2.write4ByteTxRx}[n]
        assert call(self.port, dev_id, addr, value & (1 << 8 * n) - 1) == (OK, error), (dev_id, addr, value)

    def read(self, dev_id, addr, n, error=0):
        call = {1: self.v2.read1ByteTxRx, 2: self.v2.read2ByteTxRx, 4: self.v2.read4ByteTxRx}[n]
        value, comm, got = call(self.port, dev_id, addr)
        assert (comm, got) == (OK, error), (dev_id, addr)
        return value - (1 << 8 * n) if value >> 8 * n - 1 else value


class Interbotix(Client):
    """xs_driver.cpp's calls."""

    def ping_motors(self, ids):
        """`ping_motors`: the workbench tries protocol 1.0 on each before 2.0, then the driver turns its torque off."""
        models = {}
        for i in ids:
            assert self.v1.ping(self.port, i)[1] == TIMED_OUT
            models[i], comm, error = self.v2.ping(self.port, i)
            assert (comm, error) == (OK, 0)
            self.write(i, 64, 1, 0)
        return models

    def load_motor_configs(self, configs):
        for i, registers in configs.items():
            for addr, n, value in registers:
                self.write(i, addr, n, value)

    def calibrate(self, master, shadow):
        """`init_operating_modes`' pairing of a shadow with its master."""
        at = self.read(master, 132, 4)
        self.write(shadow, 20, 4, 0)
        theirs = self.read(shadow, 132, 4)
        reverse = self.read(shadow, 10, 1) & 1
        self.write(shadow, 20, 4, theirs - at if reverse else at - theirs)

    def set_joint_operating_mode(self, motors, mode, time_profile=False, velocity=0, acceleration=0):
        """`set_joint_operating_mode` for one joint: `motors`, its own first and then its shadows."""
        for i in motors:
            drive = self.read(i, 10, 1)
            if bool(drive & 4) != time_profile:
                self.write(i, 64, 1, 0)
                self.write(i, 10, 1, drive ^ 4)
            if self.read(i, 11, 1) != mode:
                self.write(i, 64, 1, 0)
                self.write(i, 11, 1, mode)
            self.write(i, 112, 4, velocity)
            self.write(i, 108, 4, acceleration)
            self.write(i, 64, 1, 1)

    def command(self, addr, n, values):
        group = GroupSyncWrite(self.port, self.v2, addr, n)
        for i, value in values.items():
            assert group.addParam(i, list((value & (1 << 8 * n) - 1).to_bytes(n, "little")))
        assert group.txPacket() == OK

    def states(self, ids):
        """`read_joint_states`: 12 bytes at 126 of each joint, as (current mA, velocity rad/s, position)."""
        group = GroupSyncRead(self.port, self.v2, 126, 12)
        for i in ids:
            assert group.addParam(i)
        assert group.txRxPacket() == OK

        def signed(i, addr, n):
            value = group.getData(i, addr, n)
            return value - (1 << 8 * n) if value >> 8 * n - 1 else value
        return {i: (signed(i, 126, 2) * 2.69, signed(i, 128, 4) * 0.229 / RPM, signed(i, 132, 4)) for i in ids}


def servo(model, dev_id=1, ratio=1.0, zero=2048.0, **eeprom):
    """A servo at the drivers' 1 Mbaud, and what turns the joint."""
    return model(dev_id, BAUD_RATE=3, RETURN_DELAY_TIME=0, **eeprom), xs.XServo(model, DT, ratio, zero)


def goal(angle):
    """The driver's Goal Position for a joint's angle."""
    return round(angle / (2.0 * math.pi) * 4096.0) + 2048


# Read off each model's performance graph (the e-Manual's page): torque N·m, speed rpm, current A.
GRAPHS = {
    XM540W270: (12.0, [(1.0, 27.3, 0.50), (3.0, 21.9, 1.26), (5.0, 15.9, 2.14), (7.0, 8.9, 3.15), (8.0, 4.9, 3.72)]),
    XM430W350: (12.0, [(0.35, 41.2, 0.33), (1.05, 33.7, 0.73), (1.75, 25.3, 1.12), (2.45, 15.6, 1.50)]),
    XC430W240: (12.0, [(0.12, 65.0, 0.19), (0.42, 50.3, 0.47), (0.72, 33.9, 0.79), (1.02, 14.0, 1.15)]),
    XL430W250Full: (11.1, [(0.12, 47.0, 0.29), (0.36, 33.1, 0.54), (0.60, 18.1, 0.82), (0.78, 6.8, 1.03)]),
}


def at_full_duty(model, volts, load=0.0, stop=None):
    """A servo in PWM mode at full duty against `load`, settled, and its client."""
    joint = Joint(servo(model), stop=stop)
    client = Client(Port(joint, volts=volts))
    client.write(1, 11, 1, 16)
    client.write(1, 64, 1, 1)
    client.write(1, 100, 2, 885)
    client.port.wait(0.3)
    joint.load = -load
    client.port.wait(0.5)
    return joint, client


@pytest.mark.parametrize("model", GRAPHS, ids=lambda m: m.__name__)
def test_speed_falls_and_current_rises_with_load_as_the_performance_graph_has_them(model):
    volts, points = GRAPHS[model]
    full = {XM540W270: 30.0, XM430W350: 46.0, XC430W240: 70.0, XL430W250Full: 57.0}[model]
    for load, rpm, amps in points:
        joint, client = at_full_duty(model, volts, load)
        assert client.read(1, 128, 4) * 0.229 == pytest.approx(rpm, abs=0.04 * full), load
        assert joint.rpm == pytest.approx(client.read(1, 128, 4) * 0.229, abs=0.12)
        share = client.read(1, 126, 2)
        current = share * 2.69e-3 if model in (XM540W270, XM430W350) else share / 1000.0 * RATED_STALL[model][volts]
        assert current == pytest.approx(amps, rel=0.13, abs=0.02), load


# The e-Manual's rated figures, none of them fitted: the current at stall (A) and the speed at no load (rpm), by voltage.
RATED_STALL = {XM540W270: {11.1: 4.2, 12.0: 4.4, 14.8: 5.5}, XM430W350: {11.1: 2.1, 12.0: 2.3, 14.8: 2.7},
               XC430W240: {9.0: 1.1, 11.1: 1.3, 12.0: 1.4}, XL430W250Full: {9.0: 1.0, 11.1: 1.3, 12.0: 1.4}}
RATED_SPEED = {XM540W270: {11.1: 28, 12.0: 30, 14.8: 37}, XM430W350: {11.1: 43, 12.0: 46, 14.8: 57},
               XC430W240: {9.0: 52, 11.1: 65, 12.0: 70}, XL430W250Full: {9.0: 47, 11.1: 57, 12.0: 61}}


@pytest.mark.parametrize("model", GRAPHS, ids=lambda m: m.__name__)
def test_rated_speed_and_stall_current_hold_at_each_voltage(model):
    for volts, rpm in RATED_SPEED[model].items():
        joint, _ = at_full_duty(model, volts)
        assert joint.rpm == pytest.approx(rpm, rel=0.12), volts
        joint, client = at_full_duty(model, volts, stop=0.3)
        assert joint.servos[0][1].current == pytest.approx(RATED_STALL[model][volts], rel=0.13), volts
        client.port.wait(1.0)
        assert client.read(1, 70, 1, error=ALERT) == 0x20 and client.read(1, 64, 1, error=ALERT) == 0  # it saves itself


SHOULDER = {  # aloha_vx300s.yaml, in its order: Return Delay, Drive Mode, Velocity Limit, the position limits, Secondary ID
    2: [(9, 1, 0), (10, 1, 1), (44, 4, 131), (52, 4, 841), (48, 4, 2867), (12, 1, 255)],
    3: [(9, 1, 0), (10, 1, 0), (44, 4, 131), (52, 4, 841), (48, 4, 2867), (12, 1, 2)],
}


def test_alohas_driver_brings_up_a_shoulder_whose_shadow_follows_and_shares_its_load():
    """Two XM540s face each other on one joint, the second put on 60 counts askew. The driver lines it up with its
    Homing Offset, and from then on commands ID 2 alone. The bus and the physics hold the servos over the two
    processes' tables."""
    layout = Layout(Registers("2", XM540W270.SIZE), Registers("3", XM540W270.SIZE))
    shared = bytearray(layout.size)
    plant, devices = Tables(layout, shared, PLANT), Tables(layout, shared, DEVICES)
    joint = Joint(servo(XM540W270, 2, ratio=-1.0, DRIVE_MODE=1, mem=plant.registers("2")),
                  servo(XM540W270, 3, zero=2048.0 + 60.0, mem=plant.registers("3")), inertia=0.3)
    driver = Interbotix(Port(joint, devices=[XM540W270.over(devices.registers(i)) for i in "23"]))
    assert driver.ping_motors([2, 3]) == {2: 1120, 3: 1120}
    driver.load_motor_configs(SHOULDER)
    assert (driver.read(2, 132, 4), driver.read(3, 132, 4)) == (2048, 2108)
    driver.calibrate(2, 3)
    assert driver.read(3, 132, 4) == driver.read(2, 132, 4) == 2048
    driver.set_joint_operating_mode([2, 3], 3, time_profile=True, velocity=1500, acceleration=300)

    joint.load = -8.0  # N·m, near what one servo alone can lift
    driver.command(116, 4, {2: goal(0.6)})
    driver.port.wait(0.75)
    assert driver.read(2, 140, 4) == pytest.approx(goal(0.3), abs=4)  # halfway at half its time
    assert driver.read(3, 140, 4) == pytest.approx(driver.read(2, 140, 4), abs=2)
    driver.port.wait(1.25)
    states = driver.states([2, 3])
    assert 0.5 < joint.angle < 0.6  # a proportional loop (I is 0) sags under a load
    assert abs(states[2][2] - states[3][2]) <= 1
    assert states[2][0] == pytest.approx(states[3][0], rel=0.05) and states[2][0] > 500.0
    assert all(isinstance(r, Accepted) for r in driver.port.results)  # protocol 1.0's pings too

    driver.write(2, 64, 1, 0)  # torque off reaches the shadow by its Secondary ID; an EEPROM write must not
    driver.write(2, 44, 4, 100)
    assert (driver.read(3, 64, 1), driver.read(3, 44, 4), driver.read(2, 44, 4)) == (0, 131, 100)


def test_alohas_gripper_closes_on_its_current_limit_and_reboots_out_of_an_overload():
    """An XM430 at Current Limit 200 (0.54 A), in current-based position mode, driven against a stop."""
    joint = Joint(servo(XM430W350, 9), stop=0.5)
    driver = Interbotix(Port(joint))
    driver.ping_motors([9])
    driver.load_motor_configs({9: [(38, 2, 200)]})
    driver.set_joint_operating_mode([9], 5)
    driver.command(116, 4, {9: goal(1.5)})
    driver.port.wait(2.0)
    current, _, _ = driver.states([9])[9]
    assert joint.angle == pytest.approx(0.5, abs=0.01) and current == pytest.approx(538.0, abs=3.0)
    grip = -joint.data.qfrc_constraint[0] - joint.model.dof_frictionloss[0]
    assert 0.4 < grip < 0.8  # the graph has 0.70 N·m at 0.54 A; the gears hold the rest
    driver.command(102, 2, {9: 150})
    driver.port.wait(0.1)
    assert driver.states([9])[9][0] == pytest.approx(150 * 2.69, abs=3.0)
    driver.write(9, 102, 2, 201, error=DATA_LIMIT)

    driver.set_joint_operating_mode([9], 3)  # by voltage, nothing holds the current down
    driver.command(116, 4, {9: goal(1.5)})
    driver.port.wait(2.0)
    assert driver.read(9, 70, 1, error=ALERT) == 0x20 and driver.states([9])[9][0] == 0.0
    driver.write(9, 64, 1, 1, error=ALERT)
    assert driver.read(9, 64, 1, error=ALERT) == 0
    assert driver.v2.reboot(driver.port, 9) == (OK, ALERT)
    driver.port.wait(1.0)
    assert driver.read(9, 70, 1) == 0 and driver.read(9, 11, 1) == 3 and driver.read(9, 38, 2) == 200
    driver.write(9, 64, 1, 1)


def test_stretchs_wrist_pitch_holds_by_a_current_no_more_than_its_limit():
    """`startup`, then `enable_pos_current_ctrl` at 2.5 A. It writes its voltage limits as 11 and 15, which are 1.1
    and 1.5 V to the servo: refused, and stretch_body looks only at whether an answer came."""
    joint = Joint(servo(XM540W270, 15))
    body = Client(Port(joint, baud=1_000_000))
    body.write(15, 64, 1, 1)
    assert body.v2.ping(body.port, 15) == (1120, OK, 0)
    body.write(15, 64, 1, 0)
    assert body.read(15, 98, 1) == 0
    for addr, n, value, error in ((11, 1, 3, 0), (36, 2, 885, 0), (31, 1, 72, 0), (34, 2, 11, DATA_RANGE), (32, 2, 15, DATA_RANGE),
                                  (84, 2, 400, 0), (82, 2, 0, 0), (80, 2, 200, 0), (9, 1, 0, 0), (112, 4, 83, 0), (108, 4, 96, 0)):
        body.write(15, addr, n, value, error)
    assert body.read(15, 661, 1) == 0  # its flag, kept in Indirect Data 56
    body.write(15, 661, 1, 1)
    assert body.read(15, 661, 1) == 1
    body.write(15, 64, 1, 1)
    body.write(15, 64, 1, 0)
    body.write(15, 38, 2, 929)
    body.write(15, 11, 1, 5)
    assert (body.read(15, 112, 4), body.read(15, 102, 2)) == (0, 929)  # the change of mode reset them
    body.write(15, 64, 1, 1)
    body.write(15, 112, 4, 83)
    body.write(15, 108, 4, 96)

    body.write(15, 116, 4, 2700)
    began = body.port.t
    body.port.wait(2 * DT)
    while body.read(15, 123, 1) & 2:  # `is_moving_filtered`: the profile's bit
        pass
    # 652 counts at 83 units of 0.229 rpm take 0.50 s, and speeding up 64 x 83 / 96 = 55 ms more
    assert (body.port.t - began) / 1e9 == pytest.approx(0.56, abs=0.01)
    body.port.wait(0.3)
    assert body.read(15, 132, 4) == pytest.approx(2700, abs=20)
    for joint.load in (5.0, 9.0, 12.0):  # N·m
        body.port.wait(0.3)
        assert abs(body.read(15, 126, 2)) <= 929 and joint.rpm == pytest.approx(0.0, abs=0.1)
    joint.load = 13.0  # 2.5 A makes 9.3 at 3.73 N·m an ampere, and the gears' friction holds 3.6 more
    body.port.wait(0.3)
    assert joint.rpm > 5.0 and body.read(15, 126, 2) == -929


def test_stretchs_yaw_homes_on_its_stop_and_zeroes_there():
    """`home`: PWM mode, whose torque comes on with no push, -300 until Moving falls, then `zero_position` and
    multi-turn mode. The joint turns once for the XC430's 2.4 turns."""
    joint = Joint(servo(XC430W240, 13, ratio=-2.4), stop=0.7)
    body = Client(Port(joint))
    body.write(13, 11, 1, 16)
    body.write(13, 64, 1, 1)
    body.port.wait(0.1)
    assert abs(joint.angle) < 1e-3
    body.write(13, 100, 2, -300)
    body.port.wait(0.1)
    while body.read(13, 122, 1):
        body.port.wait(0.05)
    assert joint.angle == pytest.approx(0.7, abs=0.02)
    body.write(13, 100, 2, 0)
    body.write(13, 64, 1, 0)
    body.write(13, 20, 4, 0)
    body.write(13, 20, 4, -body.read(13, 132, 4))
    assert body.read(13, 132, 4) == 0
    body.write(13, 11, 1, 4)
    body.write(13, 64, 1, 1)
    body.write(13, 112, 4, 200)
    body.write(13, 116, 4, 6000)  # past a turn
    body.port.wait(3.0)
    assert body.read(13, 132, 4) == pytest.approx(6000, abs=60)
    assert 0.7 - joint.angle == pytest.approx(6000 / 4096 * 2 * math.pi / 2.4, abs=0.04)


def test_the_bus_watchdog_stops_stretchs_head_and_its_quick_stop_holds_it():
    """When the program dies the joint stops, and takes no goal until the watchdog is written 0. `quick_stop` is
    torque off and on."""
    joint = Joint(servo(XL430W250Full, 11))
    body = Client(Port(joint))
    body.write(11, 11, 1, 1)
    body.write(11, 64, 1, 1)
    body.write(11, 98, 1, 50)
    body.write(11, 104, 4, 100)
    for _ in range(30):
        body.port.wait(0.05)
        body.read(11, 132, 4)
    assert joint.rpm == pytest.approx(22.9, abs=0.6)
    body.port.wait(0.9)
    assert joint.rpm == pytest.approx(22.9, abs=0.6)
    body.port.wait(0.4)
    assert abs(joint.rpm) < 0.05 and body.read(11, 98, 1) == -1
    body.write(11, 104, 4, 100, error=DATA_RANGE)
    body.write(11, 98, 1, 0)
    body.write(11, 104, 4, 100)
    body.port.wait(1.0)
    assert joint.rpm == pytest.approx(22.9, abs=0.6)
    body.write(11, 64, 1, 0)
    body.write(11, 64, 1, 1)
    body.port.wait(0.2)
    was = joint.angle
    body.port.wait(0.5)
    assert abs(joint.rpm) < 0.05 and joint.angle == pytest.approx(was, abs=0.002)


@pytest.mark.parametrize("velocity, acceleration, by_time, kind", [
    (131, 0, False, 1), (100, 40, False, 3), (200, 20, False, 2), (800, 200, True, 3), (0, 50, False, 0)])
def test_a_move_takes_the_time_the_profiles_formulas_give(velocity, acceleration, by_time, kind):
    """The e-Manual's figure: t1 = 64 V/A ms, t2 = 64 dP/V, t3 = t1 + t2; or, by time, t3 = V and t1 = A."""
    joint = Joint(servo(XM430W350, DRIVE_MODE=4 if by_time else 0), inertia=0.005)
    client = Client(Port(joint))
    client.write(1, 64, 1, 1)
    client.write(1, 112, 4, velocity)
    client.write(1, 108, 4, acceleration)
    client.write(1, 116, 4, 3048)
    began, top = client.port.t, 0
    client.port.wait(2 * DT)
    assert client.read(1, 123, 1) >> 4 & 3 == kind
    while client.read(1, 123, 1) & 2:
        top = max(top, client.read(1, 136, 4))
    took = (client.port.t - began) / 1e6
    if kind == 0:
        assert took < 1e3 * 3 * DT
        return
    if by_time:
        expected = velocity
    elif kind == 2:  # never at its speed: up and down at A over 1,000 counts
        expected = 2.0 * math.sqrt(1000 / (acceleration * 214.577 / 3600 * 4096)) * 1000
        assert top < velocity
    else:
        expected = 64 * 1000 / velocity + (64 * velocity / acceleration if acceleration else 0)
        assert top == velocity
    assert took == pytest.approx(expected, rel=0.03)
    client.port.wait(0.3)
    assert client.read(1, 132, 4) == pytest.approx(3048, abs=20) and client.read(1, 123, 1) & 1


def test_a_servo_refuses_what_its_manual_rules_out_and_keeps_what_it_had():
    joint = Joint(servo(XM430W350, MIN_POSITION_LIMIT=1000, MAX_POSITION_LIMIT=3000), servo(XC430W240, 2))
    client = Client(Port(joint))
    for dev_id, addr, n, value, error in (
            (1, 11, 1, 2, DATA_RANGE), (2, 11, 1, 5, DATA_RANGE), (2, 11, 1, 0, DATA_RANGE), (1, 38, 2, 1194, DATA_RANGE),
            (1, 44, 4, 1024, DATA_RANGE), (1, 32, 2, 161, DATA_RANGE), (1, 116, 4, 999, DATA_LIMIT), (1, 116, 4, 3001, DATA_LIMIT),
            (1, 104, 4, 201, DATA_LIMIT), (1, 104, 4, -201, DATA_LIMIT), (1, 84, 2, 16384, DATA_RANGE), (1, 132, 4, 0, ACCESS),
            (2, 102, 2, 0, ACCESS), (1, 664, 4, 0, ACCESS)):
        was = client.read(dev_id, addr, n) if error != ACCESS else None
        client.write(dev_id, addr, n, value, error)
        assert was is None or client.read(dev_id, addr, n) == was
    client.write(1, 64, 1, 1)
    client.write(1, 11, 1, 4, ACCESS)
    client.write(1, 64, 1, 0)
    client.write(1, 11, 1, 4)
    client.write(1, 116, 4, 5000)  # multi-turn: the position limits no longer hold
    client.write(1, 116, 4, 1_048_576, DATA_RANGE)
