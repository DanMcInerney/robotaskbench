"""The reBot Arm B601-DM's kit (rtb/robots/b601/kit.py) on a bare table, LeRobot's follower and RTB's relay played in
this process (tests/b601_follower.py; tests/test_b601_stack.py runs LeRobot's own): what the arm does as the real one
does under LeRobot, and its pilot carrying RTB's verbs through `send_action` alone.

- At power-on the motors are off: the arm lies limp where its sit-down pose lets it fall (rtb/robots/b601/arm.py's
  `limp`) and stays there with no program. LeRobot's `connect` enables every motor and the relay's first hold keeps the
  arm where it lay, every motor holding: the bus's word, which the kit's boot waits for.
- The joints run MIT mode's springs with no gravity compensated: a raw action reaching out leaves the shoulder short of
  its target, and the pilot's targets (gravity's pull over kp added) bring the hand to its point.
- The gripper moves at FORCE_POS's 900 degrees a second, and what LeRobot reads is a feedback frame's: each angle on
  its 16-bit grid.
- The pilot picks a cube and puts it on a tray, every SDK command it sends a `send_action` the sheet accepts; it points
  the wrist camera at a point with `look_at`, the point at the middle of the picture; it refuses a base's verbs.
"""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from b601_follower import HeldKit, held_b601  # noqa: F401  (a fixture: the arm's follower in this process)

from rtb.core.case import load_case
from rtb.kits import damiao as dm
from rtb.robots.b601 import kit as b601
from rtb.robots.b601 import devices as dev
from rtb.robots.b601.body import JOINTS, MOTORS
from rtb.mujoco import diverged
from rtb.mujoco.plant import MujocoPlant

TOP = 0.75  # the table's top, where the arm is bolted
TRAY = (0.28, -0.18)
HOLD_DEG = 2.0  # the first hold: each joint within this of where it lay, MIT's sag and all


def bare(cube=None, connect=True):
    """The arm bolted at the origin of a table's top, facing +x, LeRobot's follower connected unless `connect` is False;
    a 4 cm cube at `cube` (x, y) on the table and a tray (an 8 mm plate with 3 cm rims) at TRAY."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.3, 0, TOP / 2], size=[0.6, 0.6, TOP / 2])
    kit = HeldKit()
    kit.build(spec, "robot/", (0.0, 0.0, TOP), 0.0)
    if cube is not None:
        b = spec.worldbody.add_body(name="cube", pos=[*cube, TOP + 0.02])
        b.add_freejoint()
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02] * 3, mass=0.05)
    tray = spec.worldbody.add_body(name="tray", pos=[*TRAY, TOP])
    tray.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.004], size=[0.07, 0.07, 0.004])
    for dx, dy, sx, sy in ((0.068, 0, 0.002, 0.07), (-0.068, 0, 0.002, 0.07), (0, 0.068, 0.07, 0.002),
                           (0, -0.068, 0.07, 0.002)):
        tray.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[dx, dy, 0.015], size=[sx, sy, 0.011])
    model = spec.compile()
    data = mujoco.MjData(model)
    kit.bind(model, data, "robot/", np.random.default_rng(0))
    mujoco.mj_forward(model, data)
    if connect:
        kit.start(None, 0)
    return kit, model, data


class Run:
    """The kit stepped as the plant steps it: control before every physics step, the pilot (if any) every 20 ms."""

    def __init__(self, kit, model, data, inner=None):
        self.kit, self.model, self.data, self.t, self.sent = kit, model, data, 0.0, []
        self.pilot = None
        if inner is not None:
            truth = SimpleNamespace(pos=None, robot=lambda e, k, d: d)
            self.truth = truth
            plant = SimpleNamespace(body=lambda e: kit, truth=lambda: self._truth())
            self.pilot = b601.Pilot(inner, plant)
            self.pilot.reset(SimpleNamespace(robot=SimpleNamespace(entity="robot", name="b601", options={})), None,
                             {"t": 0.0})

    def _truth(self):
        return SimpleNamespace(pos={"robot": self.kit.view.pos(), "hand": self.kit.hand_pos()},
                               robot=lambda e, k, d: d)

    def send(self, cmd):
        out = self.kit.command(cmd, self.t)
        self.sent.append((cmd, out))
        return out

    def run(self, seconds: float):
        end = self.t + seconds
        while self.t < end - 1e-9:
            if self.pilot is not None:
                for cmd in self.pilot.act({"t": self.t}, self._truth()):
                    self.send(cmd)
            for _ in range(10):
                self.kit.control(self.t)
                mujoco.mj_step(self.model, self.data)
                self.t += self.model.opt.timestep


class Script:
    """An inner agent that gives its verbs one at a time: a move once the last has arrived, a grip after 0.6 s."""
    name, privileged, pace = "script", True, 1.0

    def __init__(self, steps):
        self.steps, self.since = list(steps), None

    def reset(self, case, world, obs):
        pass

    def act(self, obs, truth=None):
        if not self.steps:
            return []
        kind, make = self.steps[0]
        t = float(obs["t"])
        if self.since is None:
            self.since = t
            return [make() if callable(make) else make]
        if (kind == "move" and obs["arrived"]) or (kind == "grip" and t - self.since >= 0.6):
            self.steps.pop(0)
            self.since = None
        return []


def test_the_pilot_picks_a_cube_and_puts_it_on_a_tray_through_send_action_alone():
    kit, model, data = bare(cube=(0.30, 0.12))
    cube = model.body("cube").id
    at = lambda: data.xpos[cube].copy()  # noqa: E731
    hand = lambda: kit.hand_pos()  # noqa: E731
    up = lambda p, dz: {"verb": "move_hand_to", "x": float(p[0]), "y": float(p[1]), "z": float(p[2]) + dz}  # noqa: E731
    steps = [("grip", {"verb": "grip", "close": False}),
             ("move", lambda: up(at(), 0.10)),
             ("move", lambda: {**up(at(), 0.0), "line": True}),
             ("grip", {"verb": "grip", "close": True}),
             ("move", lambda: {**up(hand(), 0.10), "line": True}),
             ("move", up((*TRAY, TOP), 0.13)),
             ("move", {**up((*TRAY, TOP), 0.035), "line": True}),
             ("grip", {"verb": "grip", "close": False}),
             ("move", lambda: {**up(hand(), 0.10), "line": True})]
    inner = Script(steps)
    run = Run(kit, model, data, inner)
    run.run(20.0)
    assert not inner.steps, f"stuck at {inner.steps[0]} (goal {run.pilot.goal})"
    assert run.sent and all(c["verb"] == "send_action" and out["ok"] for c, out in run.sent)
    x, y, z = at()
    assert abs(x - TRAY[0]) < 0.04 and abs(y - TRAY[1]) < 0.04  # inside the rims
    assert abs(z - (TOP + 0.008 + 0.02)) < 0.004  # resting on the plate


def test_the_arm_lies_limp_at_power_on_until_lerobot_connects_and_then_every_motor_holds_it_where_it_lay():
    kit, model, data = bare(connect=False)
    lay = kit.joints()
    Run(kit, model, data).run(0.5)  # no program on the PC yet
    assert kit.bus() == (0, 0, 0, 0) and np.abs(kit.joints() - lay).max() < math.radians(0.5), np.degrees(kit.joints() - lay)
    kit.start(None, 0)
    frames, enabled, held, _ = kit.bus()
    assert frames > 0 and enabled == held == dev.ALL
    Run(kit, model, data).run(1.0)
    assert np.abs(kit.joints() - lay).max() < math.radians(HOLD_DEG), np.degrees(kit.joints() - lay)


def test_the_motors_sag_under_the_arm_and_the_pilots_targets_hold_the_hand_where_it_is_sent():
    kit, model, data = bare()
    run = Run(kit, model, data)
    reach = {"shoulder_pan.pos": 0.0, "shoulder_lift.pos": -120.0, "elbow_flex.pos": -150.0, "wrist_flex.pos": 0.0,
             "wrist_yaw.pos": 0.0, "wrist_roll.pos": 0.0}  # the arm out ahead, clear of the table
    assert run.send({"verb": "send_action", **reach})["ok"]
    run.run(3.0)
    assert data.ncon == 0
    # the upper arm hangs short of its target, no gravity compensated
    assert kit.observe_state()["shoulder_lift.pos"] < reach["shoulder_lift.pos"] - 10.0

    kit, model, data = bare()
    point = (0.38, 0.05, TOP + 0.03)
    inner = Script([("move", {"verb": "move_hand_to", "x": point[0], "y": point[1], "z": point[2]})])
    run = Run(kit, model, data, inner)
    run.run(6.0)
    assert not inner.steps and isinstance(run.pilot.goal, b601.ArmHeld)
    assert np.linalg.norm(kit.hand_pos() - point) < b601.Pilot.ARRIVE_M


@pytest.mark.parametrize("degrees", [(0, -67.39, -74.32, 76.93, 0, 0), (0, -120, -150, 0, 0, 0)],
                         ids=["over_table", "extended"])
def test_pos_vel_settles_and_stays_on_target_with_the_whole_arm_attached(degrees):
    """A single set of motor commands, from rest. A joint on its own misses the inertia of the other links."""
    kit, model, data = bare(connect=False)
    target = np.radians(degrees)
    for name, angle in zip(JOINTS, target, strict=True):
        cmd = dm.Command(dm.Following(dm.POS_VEL), pos_vel=(angle, math.radians(150)))
        kit.tables.registers(dev.motor_file(name))[:dm.COMMAND.size] = cmd.pack()
    run = Run(kit, model, data)
    run.run(5.0)
    lens = data.site_xpos[kit.lens].copy()
    for _ in range(50):  # an entire second of holding, so passing through the target cannot pass
        run.run(0.02)
        assert data.ncon == 0
        assert np.max(np.abs(kit.joints() - target)) < math.radians(0.5)
        assert np.linalg.norm(data.site_xpos[kit.lens] - lens) < 0.005


def test_the_gripper_moves_at_force_pos_speed_and_lerobot_and_the_tools_read_angles_as_feedback_frames_carry_them():
    kit, model, data = bare()
    run = Run(kit, model, data)
    finger = model.joint("robot/finger_left").qposadr[0]
    run.send({"verb": "send_action", "gripper.pos": -270.0})
    run.run(0.2)
    assert 0.02 < data.qpos[finger] < 0.04  # 900 degrees a second: 2/3 of the way after 0.2 s of 0.3
    run.run(0.3)
    assert data.qpos[finger] > 0.048
    state = kit.observe_state()
    assert set(state) == {f"{n}.pos" for n in (*JOINTS, "gripper")}
    sensed = dict(zip(b601.NAMES, kit.senses()["motors"]["position"]))  # RTB's tools' reading, of the same frames
    for name in JOINTS:
        for deg in (state[f"{name}.pos"], sensed[name]):
            steps = (math.radians(deg) + dm.MAPPINGS[MOTORS[name]][0]) / b601.POS_STEP_RAD
            assert abs(steps - round(steps)) < 0.01, (name, deg)


def test_fixed_intermediate_grip_after_full_opening_does_not_rebound():
    kit, model, data = bare()
    run = Run(kit, model, data)
    fingers = [model.joint("robot/finger_" + side).qposadr[0] for side in ("left", "right")]
    run.send({"verb": "send_action", "gripper.pos": -270.0})
    run.run(1.8)
    assert data.qpos[fingers[0]] - data.qpos[fingers[1]] > 0.098
    run.send({"verb": "send_action", "gripper.pos": -80.0})
    gaps = []
    for _ in range(90):
        run.run(0.02)
        gaps.append(data.qpos[fingers[0]] - data.qpos[fingers[1]])
    target = 0.1 * 80 / 270
    assert min(gaps) > target - 0.003
    assert max(abs(gap - target) for gap in gaps[24:]) < 0.003


def test_two_actions_for_different_motors_between_two_passes_of_the_relay_both_reach_the_arm():
    """The sheet: "targets for any of the seven motors (the others keep theirs)" and "every action reaches the motors".
    RTB's tools can send two before the relay's next 1/30 s pass, and each answers ok: the pan turns and the gripper
    opens, as after two calls of LeRobot's `send_action`. Until 30 November 2026 the relay (and this stand-in) sent the
    later line alone, and the pan stayed where it lay."""
    kit, model, data = bare()
    run = Run(kit, model, data)
    finger = model.joint("robot/finger_left").qposadr[0]
    lift = {"shoulder_lift.pos": -40.0, "elbow_flex.pos": -60.0}  # up off the board first, so the pan turns freely
    assert run.send({"verb": "send_action", **lift})["ok"]
    run.run(1.5)
    pan = kit.observe_state()["shoulder_pan.pos"]
    assert run.send({"verb": "send_action", "shoulder_pan.pos": pan + 20.0})["ok"]
    assert run.send({"verb": "send_action", "gripper.pos": -270.0})["ok"]
    run.run(1.5)
    assert abs(kit.observe_state()["shoulder_pan.pos"] - (pan + 20.0)) < 3.0, kit.observe_state()
    assert data.qpos[finger] > 0.048


def test_look_at_puts_the_point_in_the_middle_of_the_wrist_picture_and_a_base_verb_is_refused():
    kit, model, data = bare()
    point = (0.25, 0.25, TOP)
    inner = Script([("move", {"verb": "look_at", "x": point[0], "y": point[1], "z": point[2]})])
    run = Run(kit, model, data, inner)
    run.run(5.0)
    assert not inner.steps
    cam = model.body("robot/" + b601.SHEET.cameras[0].link).id
    v = data.xmat[cam].reshape(3, 3).T @ (np.array(point) - data.xpos[cam])  # x ahead, y left, z up
    f = 240 / math.tan(math.radians(b601.WRIST_FOVY) / 2)
    assert v[0] > 0 and abs(f * v[1] / v[0]) < 5 and abs(f * v[2] / v[0]) < 5  # pixels from the middle
    assert abs(np.linalg.norm(v) - b601.Pilot.LOOK_DIST) < 0.01
    with pytest.raises(ValueError, match="bolted to its station"):
        run.pilot.accept({"verb": "move_to_point", "x": 1.0, "y": 0.0})


def test_a_point_out_of_reach_stops_the_move_under_way_and_is_never_reported_arrived():
    """The pilot refuses a hand point the IK cannot solve, given while another move runs: the arm stops where that
    move's profile had it and holds there, never `arrived`, so an agent waiting on `arrived` never takes the move
    before for the one refused."""
    kit, model, data = bare()
    run = Run(kit, model, data, Script([]))
    pilot = run.pilot
    for cmd in pilot.accept({"verb": "move_hand_to", "x": 0.35, "y": -0.15, "z": TOP + 0.05}):
        run.send(cmd)
    run.run(0.4)
    assert isinstance(pilot.goal, b601.ArmMove)
    for cmd in pilot.accept({"verb": "move_hand_to", "x": 0.35, "y": -0.15, "z": TOP + 0.6}):  # 60 cm up: no reach
        run.send(cmd)
    stopped = kit.hand_pos().copy()
    arrived = []
    for _ in range(40):
        run.run(0.05)
        arrived.append(bool(pilot.inner_obs({"t": run.t})["arrived"]))
    assert isinstance(pilot.goal, b601.Refused) and not any(arrived)
    assert np.linalg.norm(kit.hand_pos() - stopped) < 0.03  # where the profile had it, give or take the motors' lag


@pytest.mark.parametrize("bad, what", [
    (lambda m, d: d.qpos.__setitem__(0, math.nan), "a position"),
    (lambda m, d: d.qvel.__setitem__(0, 1e12), "a speed"),
    (lambda m, d: d.xfrc_applied.__setitem__((1, 0), math.nan), "an acceleration"),
    (lambda m, d: d.ctrl.__setitem__(0, math.inf), "a control")])
def test_a_step_mujoco_cannot_take_is_refused_by_name_not_reset_or_zeroed(bad, what):
    """Each on an ordinary body 0.2 s in. `mj_step` alone takes all four and goes on, its clock back at its start for
    the first three."""
    m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep="0.002"/><worldbody><body><joint name="j" axis="0 1 0"/>
        <geom size=".1"/></body></worldbody><actuator><motor joint="j"/></actuator></mujoco>""")
    d = mujoco.MjData(m)
    for _ in range(100):
        diverged.step(m, d)
    bad(m, d)
    with pytest.raises(diverged.Diverged, match=f"at 0.2000 s of its clock: {what} was not a number.* never a solver's"):
        diverged.step(m, d)


@pytest.mark.parametrize("timestep", [0.0, -0.002])
def test_a_step_that_does_not_move_the_clock_forward_is_refused_though_mujoco_warns_of_nothing(timestep):
    """What lets a loop that runs until the clock reaches a time end, whatever put the clock back."""
    m = mujoco.MjModel.from_xml_string('<mujoco><option timestep="0.002"/><worldbody/></mujoco>')
    d = mujoco.MjData(m)
    diverged.step(m, d)
    m.opt.timestep = timestep
    with pytest.raises(diverged.Diverged, match=f"clock went from 0.0020 s to {0.002 + timestep:.4f} s in one step"):
        diverged.step(m, d)
    assert not d.warning.number.any()


def test_a_run_whose_physics_diverges_ends_by_name_and_does_not_start_over(held_b601, monkeypatch):
    """The whole plant at a station: a joint's inertia spoiled before the third tick ends that tick at its first step.
    A plant that steps on instead has its clock put back at each step and never reaches the tick's end, so the arm's
    control, once a step, stops this after two ticks' steps."""
    plant = MujocoPlant()
    try:
        plant.reset(load_case("cases/h1-find-b.yaml"), 0)
        for _ in range(2):
            plant.step(0.02)
        (arm,) = plant.adapters.values()
        control, left = arm.control, iter(range(2 * round(0.02 / plant.model.opt.timestep)))

        def counted(t):
            if next(left, None) is None:
                pytest.fail("the physics ran on past its tick")
            control(t)

        monkeypatch.setattr(arm, "control", counted)
        plant.model.dof_armature[:] = math.nan
        with pytest.raises(diverged.Diverged, match="at 0.0400 s"):
            plant.step(0.02)
    finally:
        plant.close()


@pytest.mark.parametrize("degrees", [(0, -67.39, -74.32, 76.93, 0, 0), (0, -120, -150, 0, 0, 0)])
def test_supply_follows_the_motor_through_disabled_modes_and_a_loaded_hold(degrees):
    """Check the coupled arm, including the exact setpoint seen *inside* the physics step."""
    from dataclasses import replace
    from pathlib import Path
    from unittest.mock import patch

    case = load_case(next(Path("suites/standard/cases").glob("task-04-*.yaml")))
    # Inject the full 18% voltage loss on a clear bench. The device boots disabled, with no relay to overwrite commands.
    case = case.model_copy(update={"limit_s": 1.0, "objects": [], "realism": case.realism.model_copy(update={"shocks": [], "battery_sag_pct": 18.0})})
    case.robot.options["camera"] = False
    plant = MujocoPlant(direct_dev=True)
    try:
        plant.build(case, 0)
        arm = plant.adapters["robot"]
        m, d = plant.model, plant.data
        plant.step(0.01)
        shoulder = arm.act[1]
        target = np.radians(degrees)
        for name, angle in zip(JOINTS, target, strict=True):
            cmd = dm.Command(dm.Following(dm.POS_VEL), pos_vel=(angle, math.radians(150)))
            arm.tables.registers(dev.motor_file(name))[:dm.COMMAND.size] = cmd.pack()
        step = diverged.step

        def check(model, data):
            expected = arm.motors[1][4].own.goal
            assert data.ctrl[shoulder] == expected, f"t={data.time:.4f} s, shoulder target {expected} rad"
            step(model, data)

        with patch.object(diverged, "step", check):
            plant.step(5)
            # Check the final transient as well as the sustained hold. At full extension under sag
            # the lens moves another ~7 mm in the sixth second while the joint errors decay.
            for k in range(150):
                if k == 50:
                    lens = d.site_xpos[arm.lens].copy()
                plant.step(0.02)
                assert np.max(abs(arm.joints() - target)) < math.radians(0.5), f"t={d.time} s"
                if k >= 50:
                    assert np.linalg.norm(d.site_xpos[arm.lens] - lens) < 0.005, f"t={d.time} s"
                assert m.actuator_forcerange[shoulder, 1] == pytest.approx(27 * 0.82)
        for epoch, (cmd, cap) in enumerate([
            (dm.Command(dm.Disabled()), 0),
            (dm.Command(dm.Following(dm.MIT), mit=(-1, 0, 10, 1, 0)), 27 * 0.82),
            (dm.Command(dm.Following(dm.VEL), vel=0.1), 27 * 0.82),
            (dm.Command(dm.Following(dm.FORCE_POS), force_pos=(-1, 0.1, 2)), 2),
            (dm.Command(dm.Disabled()), 0),
            (dm.Command(dm.Following(dm.POS_VEL), pos_vel=(-1, 0.5)), 27 * 0.82),
        ]):
            arm.tables.registers(dev.motor_file("shoulder_lift"))[:dm.COMMAND.size] = replace(cmd, epoch=epoch).pack()
            plant.step(m.opt.timestep)
            assert m.actuator_forcerange[shoulder] == pytest.approx([-cap, cap])
            assert abs(d.actuator_force[shoulder]) <= cap + 1e-6
        assert abs(d.ctrl[shoulder] - arm.joints()[1]) < 0.01
    finally:
        plant.close()
