"""The SO-101's kit (rtb/robots/so101/kit.py) on a bare table, LeRobot's follower and RTB's relay played in this
process (tests/so101_follower.py): what the arm does as the real one does under LeRobot, and its pilot's verbs through
`send_action` alone. Its picks and puts are the stations' cases' (tests/test_stations.py).

- At power-on the servos are off: the arm lies limp where its owner set it down (the kit's `limp`), its gripper on the
  board against the shoulder, and stays there with no program. LeRobot's `connect` and the relay's first hold keep it
  where it lay, every servo holding.
- `look_at` puts the wrist camera over the point, looking at it, so that the point is at the middle of the picture:
  from the limp arm (by REST, the elbow unfolded first) and from where a look left it.
- `move_hand_to` turns the moving jaw toward the yaw asked, the fingers down, also when the wrist's roll goes half a
  turn for it.
- A point out of the arm's reach is refused: never `arrived`, the arm held where it was. A base's verbs raise: the arm
  is bolted down.
- On the real clock (a kit with a host) a move's joints are solved off the world's thread, the arm held and not arrived
  meanwhile, and the move then made ends where the same move solved at once does.
"""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from so101_follower import HeldKit

from rtb.kits import sts3215
from rtb.robots.so101 import kit as so101

TOP = 0.75  # the table's top, where the arm is bolted
LIMP_DEG = 0.5  # each joint, a second after power-on, from where its owner set it down
HOLD_DEG = 1.0  # and two seconds after connect, from where it lay then
LOOK_AXIS_DEG = 2.0  # the camera's axis from the point: the point's offset from the picture's middle, as an angle
YAW_DEG, TILT_DEG = 5.0, 3.0  # the jaws' heading from the one asked, and the fingers' from straight down


class Run:
    """The arm bolted at the origin of a table's top, facing +x, stepped as the plant steps it (the follower's loop
    with the servos' every physics step), its pilot every 20 ms; LeRobot's follower connected unless `connect` is
    False. The test gives the verbs (`ask`)."""

    def __init__(self, connect: bool = True):
        spec = mujoco.MjSpec()
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.3, 0, TOP / 2], size=[0.6, 0.6, TOP / 2])
        self.kit = HeldKit()
        self.kit.build(spec, "robot/", (0.0, 0.0, TOP), 0.0)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.kit.bind(self.model, self.data, "robot/", np.random.default_rng(0))
        mujoco.mj_forward(self.model, self.data)
        if connect:
            self.kit.start(None, 0)
        self.t = 0.0
        quiet = SimpleNamespace(name="test", privileged=True, pace=1.0, reset=lambda *a: None,
                                act=lambda obs, truth=None: [])
        self.pilot = so101.Pilot(quiet, SimpleNamespace(body=lambda e: self.kit, truth=self.truth))
        self.pilot.reset(SimpleNamespace(robot=SimpleNamespace(entity="robot", name="so101", options={})), None,
                         {"t": 0.0})

    def truth(self):
        return SimpleNamespace(pos={"robot": self.kit.view.pos(), "hand": self.kit.hand_pos()},
                               robot=lambda e, k, d: d)

    def ask(self, **cmd) -> None:
        for out in self.pilot.accept(cmd):
            self.kit.command(out, self.t)

    def arrived(self) -> bool:
        return bool(self.pilot.inner_obs({"t": self.t})["arrived"])

    def run(self, seconds: float, until_arrived: bool = False) -> None:
        end = self.t + seconds
        while self.t < end - 1e-9 and not (until_arrived and self.arrived()):
            for out in self.pilot.act({"t": self.t}, self.truth()):
                self.kit.command(out, self.t)
            for _ in range(10):
                self.kit.control(self.t)
                mujoco.mj_step(self.model, self.data)
                self.t += self.model.opt.timestep


@pytest.fixture
def run():
    r = Run()
    yield r
    r.kit.close()


def test_the_arm_lies_limp_until_connect_then_every_servo_holds_it_where_it_lay():
    r = Run(connect=False)
    try:
        set_down = r.kit.joints()
        r.run(1.0)
        assert not any(s.mem[sts3215.TORQUE] for s in r.kit.servos.values())  # off, as at power-on
        assert np.degrees(np.abs(r.kit.joints() - set_down)).max() < LIMP_DEG  # the limp pose is where it rests
        r.kit.start(None, 0)  # LeRobot's connect, then the relay's first hold
        lay = r.kit.joints()
        r.run(2.0)
        assert all(s.mem[sts3215.TORQUE] for s in r.kit.servos.values())
        assert np.degrees(np.abs(r.kit.joints() - lay)).max() < HOLD_DEG
    finally:
        r.kit.close()


def test_look_at_centres_the_point_in_the_wrist_cameras_picture_from_the_limp_arm_and_from_a_look(run):
    for point in ((0.22, 0.06, TOP), (0.30, -0.10, TOP + 0.03)):
        run.ask(verb="look_at", x=point[0], y=point[1], z=point[2])
        run.run(8.0, until_arrived=True)
        assert run.arrived(), (point, run.pilot.goal)
        lens, axis = run.kit.arm.camera()
        to_point = np.asarray(point) - lens
        assert abs(float(np.linalg.norm(to_point)) - run.pilot.LOOK_DIST) < run.pilot.ARRIVE_M + 0.04, point
        off = math.degrees(math.acos(float(np.clip(axis @ to_point / np.linalg.norm(to_point), -1.0, 1.0))))
        assert off < LOOK_AXIS_DEG, (point, off)


def test_move_hand_to_turns_the_moving_jaw_toward_the_yaw_asked_also_half_a_turn_round(run):
    point = (0.22, 0.0, TOP + 0.06)
    for yaw in (math.pi / 2, -math.pi / 2, 0.3):  # the second turns the wrist's roll half a turn from the first
        run.ask(verb="move_hand_to", x=point[0], y=point[1], z=point[2], yaw=yaw)
        run.run(8.0, until_arrived=True)
        assert run.arrived(), (yaw, run.pilot.goal)
        hand = run.kit.hand_pose()
        assert np.linalg.norm(np.array([hand["x"], hand["y"], hand["z"]]) - point) < run.pilot.ARRIVE_M
        turn = math.degrees(abs(math.remainder(hand["yaw"] - yaw, 2 * math.pi)))
        assert turn < YAW_DEG and math.degrees(hand["tilt"]) < TILT_DEG, (yaw, hand)


def test_a_point_out_of_reach_is_refused_never_arrived_and_a_base_verb_raises(run):
    run.ask(verb="move_hand_to", x=0.22, y=0.0, z=TOP + 0.06)
    run.run(8.0, until_arrived=True)
    held = run.kit.joints()
    run.ask(verb="move_hand_to", x=0.60, y=0.0, z=TOP + 0.02)  # 60 cm out: the arm reaches about 45
    run.run(2.0)
    assert isinstance(run.pilot.goal, so101.Refused) and not run.arrived()
    assert np.degrees(np.abs(run.kit.joints() - held)).max() < HOLD_DEG  # held where it was
    for verb in ("move_to_point", "rotate", "move_by_speed"):
        with pytest.raises(ValueError, match="bolted to its station"):
            run.ask(verb=verb, x=1.0, y=0.0)


def test_on_the_real_clock_a_move_is_solved_off_the_worlds_thread_and_ends_where_one_solved_at_once_does(monkeypatch):
    """A pick's way down at a station's reach, the slowest of the IK's work (each centimetre's point tries every start
    at the tilt that fails before the one that works), given in process and then on the real clock."""
    above, down = (0.32, -0.10, TOP + 0.08), (0.32, -0.10, TOP + 0.02)
    ended = {}
    for clock in ("in process", "real"):
        if clock == "real":
            host = SimpleNamespace(close=lambda: None)  # a stack's world's kit has one
            monkeypatch.setattr(HeldKit, "host", property(lambda kit: host))
        r = Run()
        try:
            solved_on = set()
            solve = r.kit.arm.solve

            def solving(*args, solve=solve, solved_on=solved_on, **kwargs):
                solved_on.add(threading.get_ident())
                return solve(*args, **kwargs)

            monkeypatch.setattr(r.kit.arm, "solve", solving)
            for point, line in ((above, False), (down, True)):
                r.ask(verb="move_hand_to", x=point[0], y=point[1], z=point[2], line=line)
                if clock == "real":
                    goal = r.pilot.goal
                    assert isinstance(goal, so101.ArmPlanning) and not r.arrived(), goal
                    goal.plan.result()  # the world goes on meanwhile: here it waits, so the run's ticks are the same
                r.run(8.0, until_arrived=True)
                assert r.arrived(), (clock, point, r.pilot.goal)
            r.run(1.0)
            on_this_thread = threading.get_ident() in solved_on
            assert on_this_thread == (clock == "in process") and solved_on, (clock, solved_on)
            ended[clock] = r.kit.joints()
        finally:
            r.kit.close()
    assert np.degrees(np.abs(ended["real"] - ended["in process"])).max() < 0.1, ended
