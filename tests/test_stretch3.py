"""The Stretch 3's boards, body and quick mode without its computer (rtb/robots/stretch3/). What Hello Robot's own
driver does with them is in test_stretch3_stack.py and test_drop_in.py."""

from __future__ import annotations

import math
import struct

import pytest
import yaml

from rtb.core.case import load_case
from rtb.core.root import REPO
from rtb.hosts.links import Refused
from rtb.kits import rplidar_a1
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.stretch3 import body, ports, stepper
from rtb.robots.stretch3.realtime import WHEELS_APART_M

MAKERS = {  # data: its frame, from Hello Robot's cobbs_framing.CobbsFraming.encode_data
    "ce03": "05ce03d11500",
    "ca010000a0400000c03f00000000000000400000803f000000000000803f00":
        "03ca010103a0400103c03f01010101010102400103803f010101010103803f03702100",
    "00" * 20: "01" * 20 + "031b2400",
}


@pytest.mark.parametrize("data", MAKERS)
def test_a_board_frames_its_bytes_as_hello_robots_code_does(data):
    """A frame with a wrong check is refused."""
    frame = bytes.fromhex(MAKERS[data])
    assert ports.framed(bytes.fromhex(data)) == frame
    assert ports.unframed(frame[:-1]) == bytes.fromhex(data)
    with pytest.raises(Refused, match="CRC"):
        ports.unframed(frame[:-2] + bytes([frame[-2] ^ 1]))


def test_the_robots_own_parameters_and_its_body_agree():
    """`stretch_body` reads the first, and RTB moves the second."""
    params = yaml.safe_load((REPO / "rtb/robots/stretch3/config/stretch_configuration_params.yaml").read_text())
    assert params["base"]["wheel_separation_m"] == WHEELS_APART_M
    for name in ("head_pan", "head_tilt", "wrist_yaw", "stretch_gripper"):
        assert (params[name]["zero_t"], tuple(params[name]["range_t"])) == (body.SERVOS[name].zero, body.SERVOS[name].range), name


class Joint:
    """The arm's board on a mass that slides with friction, and a stop at `end` metres."""

    KG, FRICTION_N = 4.0, 10.0

    def __init__(self, end: float):
        self.x = self.v = 0.0
        self.end, self.motor = end, stepper.MOTOR["arm"]
        self.board = stepper.Board(self.motor, stepper.FLASH["arm"], 0.0)
        config, amps = stepper.FLASH["arm"]
        gains = stepper.Gains(p=8.0, i=0.1, d=60.0, lpf=60.0, i_most=150.0, vp=0.2, vi=0.005, vd=0.0, vlpf=30.0, vi_most=200.0,
                              behind=50.0, most_pos=4.4, most_neg=-4.4, advance=1.8, near_deg=1.0, near_deg_s=3.6, speed_lpf=10.0,
                              effort_lpf=10.0, safety_stiffness=1.0, safety_amps=amps, config=config, voltage_lpf=1.0)
        self.board.order(ports.GAINS, struct.pack("<20fBf", *gains))

    def order(self, mode: int, x: float = 0.0, v: float = 0.14, contact_a: float = 2.4) -> None:
        r = self.motor.ratio
        self.board.order(ports.COMMAND, struct.pack("<B7fB", mode, x / r, v / r, 0.14 / r, 1.0, 0.0, contact_a, -contact_a, 0))
        self.board.order(ports.SYNC, b"")

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds * 1000)):
            force = self.board.cycle(self.x / self.motor.ratio) * self.motor.nm_per_a / self.motor.ratio
            held = max(-self.FRICTION_N, min(self.FRICTION_N, force + self.KG * self.v / 1e-3))
            self.v += (force - held) / self.KG * 1e-3
            self.x += self.v * 1e-3
            if self.x > self.end:
                self.x, self.v = self.end, 0.0


def test_a_stepper_board_reaches_stops_on_a_contact_and_obeys_the_runstop():
    joint = Joint(end=0.3)
    joint.order(stepper.TO_POSITION, 0.2)
    joint.run(1.0)
    assert 0.03 < joint.x < 0.09  # half the way of 0.14 m/s², in its first second
    joint.run(2.0)
    assert joint.x == pytest.approx(0.2, abs=0.001) and not joint.board.contacts
    joint.order(stepper.TO_POSITION, 0.45)
    joint.run(3.0)
    assert joint.board.contacts and joint.board.command.mode == stepper.SAFETY  # it let go by itself
    joint.order(stepper.TO_POSITION, 0.1)
    joint.run(0.5)
    joint.board.order(ports.RUNSTOP_LINE, b"\1")
    joint.run(1.0)
    stopped = joint.x
    joint.order(stepper.TO_POSITION, 0.2)
    joint.run(1.0)
    assert 0.1 < stopped < 0.3 and joint.x == pytest.approx(stopped, abs=0.001)
    joint.board.order(ports.RUNSTOP_LINE, b"\0")
    joint.order(stepper.TO_POSITION, 0.2)
    joint.run(3.0)
    assert joint.x == pytest.approx(0.2, abs=0.001)


def test_a_wheels_board_lets_go_a_second_after_the_last_velocity():
    board = stepper.Board(stepper.MOTOR["right_wheel"], stepper.FLASH["right_wheel"], 0.0)
    board.order(ports.COMMAND, struct.pack("<B7fB", stepper.VELOCITY, 0.0, 5.0, 5.0, 1.0, 0.0, 2.0, -2.0, 0))
    board.order(ports.SYNC, b"")
    modes = []
    for _ in range(1100):
        board.cycle(0.0)
        modes.append(board.command.mode)
    assert modes[500] == stepper.VELOCITY and 950 < modes.index(stepper.SAFETY) < 1050


def slamtecs(word: int, following: int) -> list[int]:
    """The three distances (mm) of one of a capsule's words, given the next, as Slamtec's SDK takes them out (`ultra
    capsule`)."""
    def major(word):
        for code, least, level in ((3328, 1 << 14, 4), (1792, 1 << 12, 3), (1280, 1 << 11, 2), (512, 1 << 9, 1), (0, 0, 0)):
            if (word & 0xFFF) >= code:
                return least + ((word & 0xFFF) - code << level), level

    (mm, level), (mm2, level2) = major(word), major(following)
    base, level = (mm, level) if mm or not mm2 else (mm2, level2)
    near = [(word >> at & 0x3FF) - (0x400 if word >> at & 0x200 else 0) for at in (12, 22)]
    return [mm, *(0 if n in (-512, 511) else (n << by) + to for n, by, to in zip(near, (level, level2), (base, mm2)))]


def test_slamtecs_reading_of_a_capsule_gives_back_its_distances():
    mms = [round(700 + 40 * i + 25 * math.sin(i)) for i in range(97)]
    mms[29:36] = [0] * 7  # no return
    data = rplidar_a1.capsule(90 * 64, True, mms[:96], mms[96])
    check = 0
    for b in data[2:]:
        check ^= b
    assert data[0] >> 4 == 0xA and data[1] >> 4 == 0x5 and (data[0] & 0xF | (data[1] & 0xF) << 4) == check
    start, *words = struct.unpack("<H32I", data[2:])
    assert start == 90 * 64 | 1 << 15
    read = [mm for word, after in zip(words, (*words[1:], rplidar_a1.scaled(mms[96])[0])) for mm in slamtecs(word, after)]
    assert read[29:36] == [0] * 7
    assert all(0 <= mm - got < (16 if mm > 4096 else 8) for mm, got in zip(mms, read)), list(zip(mms, read))


@pytest.fixture
def quick():
    case = load_case("suites/standard/cases/task-10-hospital-pharmacy-loop.yaml").model_copy(update={"movers": []})
    case.robot.options["camera"] = False
    plant = MujocoPlant(direct_dev=True)
    try:
        plant.build(case, 0)
        plant.reset(case, 0)
        yield plant
    finally:
        plant.close()


def run(plant, seconds, **command):
    for i in range(round(seconds / 0.05)):
        if command and (i == 0 or command["verb"] == "drive"):
            assert plant.command(command)["ok"]
        plant.step(0.05)


def joint(plant, name):
    return float(plant.data.joint(f"robot/{name}").qpos[0])


def test_the_wrist_pitch_comes_as_near_a_goal_as_hello_robots_driver_asks(quick):
    """By the gains that `stretch_body` gives it."""
    run(quick, 3.0, verb="joints", joint_lift=0.6)
    servo = quick.adapters["robot"].robot.servos["wrist_pitch"][0]

    def write(**registers):
        for name, value in registers.items():
            item = servo.ITEMS[name]
            servo.write(item.addr, (value & (1 << 8 * item.size) - 1).to_bytes(item.size, "little"))

    write(TORQUE_ENABLE=0, OPERATING_MODE=5, GOAL_CURRENT=round(2.5 / 2.69e-3))
    write(TORQUE_ENABLE=1, POSITION_P_GAIN=400, POSITION_D_GAIN=200, PROFILE_ACCELERATION=16, PROFILE_VELOCITY=83)
    for goal in (-0.4, 0.0, 0.3, -1.57, -0.62):
        write(GOAL_POSITION=round(1024 - goal * 4096 / (2 * math.pi)))
        run(quick, 2.5)
        assert joint(quick, "joint_wrist_pitch") == pytest.approx(goal, abs=0.03)


def test_the_quick_mode_reaches_and_drives_as_the_driver_would(quick):
    """It takes 2.5 s to the real robot's 0.3 m/s, and stops by itself."""
    view = quick.adapters["robot"].view
    run(quick, 5.0, verb="joints", joint_lift=0.6, wrist_extension=0.3, joint_wrist_yaw=0.5, joint_wrist_pitch=-1.0)
    assert joint(quick, "joint_lift") == pytest.approx(0.6, abs=0.01)
    assert sum(joint(quick, j) for j in body.ARM_JOINTS) == pytest.approx(0.3, abs=0.01)
    assert joint(quick, "joint_wrist_yaw") == pytest.approx(0.5, abs=0.03)
    assert joint(quick, "joint_wrist_pitch") == pytest.approx(-1.0, abs=0.03)
    start = view.pos().copy()
    run(quick, 3.5, verb="drive", linear=0.3)
    assert math.hypot(*view.lin_vel()[:2]) == pytest.approx(0.3, abs=0.01)
    run(quick, 4.0)
    assert math.hypot(*view.lin_vel()[:2]) < 0.01 and 1.0 < math.dist(start[:2], view.pos()[:2]) < 1.4
