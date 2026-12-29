"""The Unitree G1 on the real-time host (rtb/robots/unitree_g1/): Unitree's published whole-body controller on RTB's
body, commanded by RTB's own program on the robot. Nothing here is compared with a real G1."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
from robot_stack import driven, send, went
from test_kits import house_case

from rtb.core.case import load_case
from rtb.core.checks.reach import holds
from rtb.kits.motor_bus import HEAD
from rtb.render.optics import camera_pose
from rtb.robots.unitree_g1 import bus

YARD = "suites/standard/worlds/construction_yard.yaml"


@pytest.mark.parametrize("bad", [(0, math.nan), (2, math.inf), (3, -1.0), (4, -1.0)])  # an angle, a torque, the two gains
def test_a_motor_command_that_would_break_the_physics_goes_no_further(bad):
    asked = np.tile([0.5, 0.0, 1.0, 40.0, 3.0], (len(bus.MOTORS), 1)).astype("<f4")

    def frame():
        return HEAD.pack(bus.MAGIC, 1) + asked.tobytes()

    assert (bus.down(frame())[1] == asked).all()
    asked[7, bad[0]] = bad[1]
    assert bus.down(frame()) is None


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["unitree_g1"])
def test_unitrees_controller_stands_walks_turns_crouches_and_moves_the_arms_and_hands_of_rtbs_g1(robot):
    with driven(house_case(robot, yaw=0.0)) as ep:
        kit = ep.plant.adapters["robot"]
        pelvis, heights = kit.model.body("robot/pelvis").id, []

        def height():
            return float(kit.data.xpos[pelvis][2])

        def after(seconds, **command):
            return went(ep, seconds, tick=lambda: heights.append(height()), **command)

        def joints(*names):
            return [float(kit.data.joint(f"robot/{n}_joint").qpos[0]) for n in names]

        ahead, left, turned = after(3.0)
        assert math.hypot(ahead, left) < 0.05 and abs(turned) < 0.05 and height() > 0.7
        # Its camera is where Unitree's drawing has it: in the head, over the pelvis, looking 47.6 degrees down
        x, y, z, *axes = camera_pose(kit, kit.camera_mount)
        assert math.dist((x, y), kit.data.xpos[pelvis][:2]) < 0.12 and 1.2 < z < 1.32, (x, y, z)
        assert abs(math.degrees(math.asin(axes[8])) - 47.6) < 4, axes
        ahead, left, turned = after(5.0, verb="whole_body", vx=0.5)
        assert 1.5 < ahead < 2.7 and abs(left) < 0.4 and abs(turned) < 0.3
        assert after(4.0, verb="whole_body", wz=0.6)[2] > 1.4
        after(4.0, verb="whole_body", height=0.55, pitch=0.3)
        assert height() < 0.62
        assert -math.asin(kit.data.body("robot/torso_link").xmat[6]) == pytest.approx(0.3, abs=0.12)  # and it leans as asked
        after(3.0, verb="whole_body")
        assert height() > 0.68
        after(4.0, verb="arms", left_shoulder_pitch=-0.8, right_elbow=0.9)
        assert joints("left_shoulder_pitch", "right_elbow") == pytest.approx([-0.8, 0.9], abs=0.15)
        after(2.0, verb="hands", left_hand_index_0=-0.6, right_hand_middle_0=0.6)
        assert joints("left_hand_index_0", "right_hand_middle_0") == pytest.approx([-0.6, 0.6], abs=0.15)
        assert min(heights) > 0.45, min(heights)


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["unitree_g1"])
@pytest.mark.parametrize("spot, offset, until_x, climbs", [
    ("ramp_foot", (0.0, 0.0), 7.6, 0.38),  # 4.3 m of concrete, 5 degrees up, onto the loading deck
    ("berm_mid", (-4.9, 0.0), 13.6, 0.0),  # 8 m of uneven gravel, up to 12 cm high
], ids=["ramp", "gravel"])
def test_unitrees_controller_walks_it_up_a_ramp_and_over_gravel(robot, spot, offset, until_x, climbs):
    """East at 0.5 m/s, steered along its line by its position, as an operator would: it arrives on its feet, at the
    height of the ground there."""
    case = house_case(robot, spot, yaw=0.0, world=YARD)
    with driven(case.model_copy(update={"robot": case.robot.model_copy(update={"offset": offset})})) as ep:
        kit = ep.plant.adapters["robot"]
        pelvis = kit.model.body("robot/pelvis").id
        x0, line, z0 = (float(v) for v in kit.data.xpos[pelvis])
        said = -1.0
        while (x := float(kit.data.xpos[pelvis][0])) < until_x and ep.t < 45.0:
            if ep.t >= said + 0.2:
                said, off = ep.t, line - float(kit.data.xpos[pelvis][1])
                heading = 1.5 * (max(-0.4, min(0.4, off)) - ep.truth().robot("robot", "yaw"))
                send(ep, verb="whole_body", vx=0.5, wz=max(-0.5, min(0.5, heading)))
            ep.tick()
            assert kit.data.xmat[pelvis][8] > 0.7, f"it fell at {ep.t:.1f} s, {x - x0:.2f} m on"
        assert x >= until_x and float(kit.data.xpos[pelvis][2]) - z0 == pytest.approx(climbs, abs=0.08)


@pytest.mark.manual
@pytest.mark.parametrize("robot", ["unitree_g1"])
def test_it_picks_a_cup_up_off_the_floor(robot):
    """Mission 11's cup, by the messages a solver sends: it closes its hand on it from above, stands up and holds it 3
    s. It turns its chest to its left first, as bent straight forward its shoulder stays too high for its arm of 0.37 m.
    The simulator tells it only where the cup and its own wrist are, as a camera and its joints would."""
    case = load_case("suites/standard/cases/task-11-office-adaptive-mission.yaml")
    with driven(case.model_copy(update={"movers": []})) as ep:
        kit = ep.plant.adapters["robot"]
        m, d = kit.model, kit.data
        arm = [f"right_{j}" for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                                      "wrist_roll", "wrist_pitch", "wrist_yaw")]
        joints = [m.joint(f"robot/{j}_joint").id for j in arm]
        wrist = m.body("robot/right_wrist_yaw_link").id
        feet = [m.body(f"robot/{side}_ankle_roll_link").id for side in ("left", "right")]
        stand, crouch = np.array([0.0, 0.0, 0.0, 0.74]), np.array([2.2, 0.85, 0.4, 0.3])  # yaw, pitch, roll, height
        now = [stand, np.array([-0.98, -1.79, 2.04, -0.7, -1.18, 0.22, 0.07])]  # the arm out, to come down over the cup

        def say(verb, **args):
            send(ep, verb=verb, **{k: float(v) for k, v in args.items()})

        def go(seconds, body=None, right=None):
            """Take the body and the right arm there, smoothly."""
            start, end = list(now), [now[0] if body is None else body, now[1] if right is None else right]
            for u in np.linspace(0, 1, round(20 * seconds) + 1)[1:]:
                now[:] = [a + u * u * (3 - 2 * u) * (b - a) for a, b in zip(start, end)]
                say("whole_body", **dict(zip(("yaw", "pitch", "roll", "height"), now[0])))
                say("arms", **dict(zip(arm, now[1])))
                until = ep.t + 0.05
                while ep.t < until:
                    ep.tick()

        def reach(heights):
            """Bring the wrist over the cup, at each height in turn, 20 a second, through the arm's Jacobian."""
            for z in heights:
                jac = np.zeros((6, m.nv))
                mujoco.mj_jacBody(m, d, jac[:3], jac[3:], wrist)
                jac = jac[:, m.jnt_dofadr[joints]]
                turn = np.cross(d.xmat[wrist].reshape(3, 3).T, grip.T).sum(axis=0) / 2
                step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), [*(over + [0, 0, z] - d.xpos[wrist]), *turn])
                go(0.05, right=now[1] + np.clip(0.3 * step, -0.08, 0.08))

        def hand(near, far, thumb):
            say("hands", **{f"right_hand_{f}_{i}": q for f in ("index", "middle") for i, q in enumerate((near, far))},
                **{f"right_hand_thumb_{i}": q for i, q in enumerate(thumb)})

        hand(0.0, 0.8, (-0.13, 0.63, -0.66))
        say("arms", left_shoulder_pitch=1.0, left_shoulder_roll=0.2, left_elbow=1.2)  # back, against the lean
        go(2.0)
        go(3.0, crouch)  # its first crouch moves its feet 8 cm, and the next ones 1 cm
        go(4.0, stand)
        x, y = d.xmat[feet].reshape(2, 3, 3)[:, :2, 0].mean(axis=0)
        x, y = x / math.hypot(x, y), y / math.hypot(x, y)
        ahead = np.array([[x, -y, 0], [y, x, 0], [0, 0, 1]])  # the way its feet point
        q = int(m.jnt_qposadr[m.body("object/red_cup").jntadr[0]])
        d.qpos[q:q + 3] = d.xpos[feet].mean(axis=0) * [1, 1, 0] + ahead @ [0.18, -0.06, 0.045]
        grip = ahead @ [[-0.479, 0.311, -0.821], [0.407, -0.75, -0.521], [-0.777, -0.584, 0.233]]  # fingers down, aslant
        over = d.qpos[q:q + 3] * [1, 1, 0] + ahead @ [0.0315, 0.002, 0]
        go(3.0, crouch)
        reach([0.305] * 30)
        above = now[1]
        reach([*np.linspace(0.305, 0.185, 30), *[0.185] * 12])
        hand(1.44, 1.05, (0.07, -1.04, -1.21))
        go(1.2)
        go(1.5, right=above)
        go(3.0, stand, np.array([0, -0.3, 0, 0.1, 0, 0, 0]))
        for _ in range(30):
            go(0.1)
            assert holds(ep.truth(), "robot", "red_cup"), (ep.t, d.qpos[q:q + 3])
        assert d.qpos[q + 2] > 0.6 and d.xpos[m.body("robot/pelvis").id][2] > 0.7  # it stands, the cup at its side
