"""The Franka Research 3 without its stack: its body against Franka's own figures, its hand and its kinematics, and its
two missions in RTB's development mode. The controller, Franka's client and the cameras are in test_franka_fr3_stack.py
and test_drop_in.py."""

from __future__ import annotations

import base64
import hashlib
import io
import math
import re
from contextlib import closing

import fr3_tasks
import mujoco
import numpy as np
import pytest
from PIL import Image

from rtb.core.case import load_case
from rtb.core.root import REPO
from rtb.core.runner import run_episode
from rtb.kits.motor_bus import HEAD
from rtb.kits.wire import kit_link
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.franka_fr3 import body, bus, kit
from rtb.robots.franka_fr3.arm import Arm, hand_down

KITTING = REPO / "suites/standard/cases/task-05-workshop-ft-kitting.yaml"
PLUCK = REPO / "suites/standard/cases/task-39-pendulum-3d-pluck.yaml"


@pytest.fixture(scope="module")
def alone():
    model = body.fr3_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[:7], data.qpos[7:9] = body.START, body.FINGER_OPEN_M
    mujoco.mj_forward(model, data)
    return model, data


def test_the_body_is_the_one_franka_describes(alone):
    """Its description is Franka's file, its hand is where Franka's drawing puts it at the examples' first pose, its
    limits are the data sheet's, and it steps as often as the interface does."""
    readme = (body.FOLDER / "README.md").read_text(encoding="utf-8")
    assert hashlib.sha256(body.URDF.read_bytes()).hexdigest() in readme
    model, data = alone
    # link lengths by the data sheet's drawing: 333, 316, 384, 88 and 107 mm, elbow offset 82.5, and 103.4 to the fingertips
    a, b = math.pi / 4, 3 * math.pi / 4  # the shoulder's lean back, the elbow's bend: the forearm then lies ahead
    elbow = np.array([-0.316 * math.sin(a) + 0.0825 * math.cos(a), 0.333 + 0.316 * math.cos(a) + 0.0825 * math.sin(a)])
    fore = b - a  # how far the forearm is turned from straight up
    wrist = elbow + [-0.0825 * math.cos(fore) + 0.384 * math.sin(fore), 0.0825 * math.sin(fore) + 0.384 * math.cos(fore)]
    tip = wrist + [0.088, -(0.107 + 0.1034)]
    assert data.site("tcp").xpos == pytest.approx([tip[0], 0.0, tip[1]], abs=1e-4)
    assert data.site("tcp").xmat.reshape(3, 3) == pytest.approx(np.diag([1.0, -1.0, -1.0]), abs=1e-6)
    assert model.opt.timestep == bus.PERIOD_NS / 1e9
    degrees = np.degrees(model.jnt_range[:7])
    assert degrees[:, 1] == pytest.approx([166, 105, 166, -7, 165, 265, 175], abs=0.6), degrees  # FR3 v2.1's data sheet


def test_the_arms_inverse_finds_a_pose_and_refuses_one_out_of_reach():
    arm = Arm((1.0, 2.0, 0.8), math.radians(30))
    model = body.fr3_spec().compile()
    data, rng, q = mujoco.MjData(model), np.random.default_rng(4), body.START
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    for _ in range(40):
        way, far = rng.uniform(-1.2, 1.2), rng.uniform(0.35, 0.6)
        p = np.array([1.0, 2.0, 0.8]) + turn @ [far * math.cos(way), far * math.sin(way), rng.uniform(0.02, 0.35)]
        frame = hand_down(rng.uniform(-math.pi, math.pi))
        q = arm.solve(p, frame, q)
        assert q is not None and (q > model.jnt_range[:7, 0]).all() and (q < model.jnt_range[:7, 1]).all(), p
        data.qpos[:7] = q
        mujoco.mj_kinematics(model, data)
        assert turn @ data.site("tcp").xpos + [1.0, 2.0, 0.8] == pytest.approx(p, abs=5e-4)
        assert turn @ data.site("tcp").xmat.reshape(3, 3) == pytest.approx(frame, abs=5e-3)
    assert arm.solve(np.array([1.0, 3.2, 1.0]), hand_down(0.0), q) is None


def test_a_frame_that_is_not_the_controllers_moves_nothing():
    asked = np.arange(48, dtype="<f4")
    frame = (HEAD.pack(bus.MAGIC, 7) + asked.tobytes()).ljust(bus.FRAME, b"\0")
    count, rows = bus.down(frame)
    assert count == 7 and (rows == asked.reshape(8, 6)).all()
    assert bus.down(bytes(bus.FRAME)) is None  # an empty mailbox
    bad = asked.copy()
    bad[5] = np.nan
    assert bus.down((HEAD.pack(bus.MAGIC, 8) + bad.tobytes()).ljust(bus.FRAME, b"\0")) is None


def test_a_solver_is_told_of_the_depth_its_case_has_and_that_no_force_sensor_is_on_the_wrist():
    about = kit_link("franka_fr3").about
    said = about({"camera": {"depth": True}})
    assert "/camera/front/aligned_depth_to_color/image_raw" in said and "aligned_depth" not in about({})
    assert "force sensor" in said and "O_F_ext_hat_K" in said


def test_a_solver_is_told_of_the_joints_and_the_hand_as_franka_commands_them():
    """The arm's command had a `grip` from 0 to 1, which libfranka's has not. The hand has its own."""
    told = kit.SHEET.datasheet()
    arm, hand = told[told.index("- joints [joint]"):told.index("- hand [joint]")], told[told.index("- hand [joint]"):]
    assert re.findall(r"^  - (\w+)", arm, re.M) == list(body.JOINTS) and "force (N)" in hand


def _axes(ahead, right):
    """A picture's axes, right and down and ahead, for a lens looking along `ahead`, its right near `right`."""
    down = np.cross(ahead, right)
    down /= np.linalg.norm(down)
    return np.stack([np.cross(down, ahead), down, ahead])


def test_both_cameras_see_the_red_part_where_a_solver_works_out_that_it_is():
    """From what the solver is told alone: each lens's place and the way it looks, and the hand's pose, which the state
    has."""
    said = kit_link("franka_fr3").about({"camera": {"depth": True}})
    front, ahead, wrist, along = (np.array([float(v) for v in found.split(",")])
                                  for found in re.findall(r"\[([-\d., ]+)\]", said))
    with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
        plant.build(load_case(KITTING), 0)
        kit = plant.adapters["robot"]
        frame = plant.eyes["robot"].ready(float("inf"))
        x, y, z = plant.data.xpos[plant.object_bodies["red_part"]] - kit.base_pos
        c, s = math.cos(kit.base_yaw), math.sin(kit.base_yaw)
        part = np.array([c * x + s * y, c * y - s * x, z])  # from the arm's base
    hand = hand_down(-math.pi / 2)  # at power-on: straight down, its x the base's
    flange = np.array([0.3069, 0.0, 0.4869 + 0.1034])  # Franka's first pose, and its hand's length
    views = {
        "front": (frame, front, _axes(ahead, np.cross(ahead, [0.0, 0.0, 1.0]))),
        "wrist": (frame["views"]["wrist"], flange + hand @ wrist, _axes(hand @ along, hand @ [0.0, -1.0, 0.0])),
    }
    focal = 180 / math.tan(math.radians(42.5 / 2))
    for name, (seen, lens, axes) in views.items():
        x, y, z = axes @ (part - lens)
        u, v = round(320 + focal * x / z), round(180 + focal * y / z)
        at = np.s_[v - 1:v + 2, u - 1:u + 2]
        picture = np.asarray(Image.open(io.BytesIO(base64.b64decode(seen["data"]))).convert("RGB"))
        red, green, blue = (float(np.median(picture[at][..., i])) for i in range(3))
        assert red > 60 and red > 1.4 * max(green, blue), (name, (u, v), (red, green, blue))
        if name == "front":
            mm = np.asarray(Image.open(io.BytesIO(base64.b64decode(seen["depth"]["data"]))))
            assert abs(np.median(mm[at]) - 1000 * z) < 30


def test_the_hand_closes_on_nothing_and_opens_again():
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        case = load_case(KITTING)
        plant.build(case, 0)
        plant.reset(case, 0)
        fingers, width = plant.adapters["robot"].robot.fingers, []
        for close in (False, True, False):
            assert plant.command({"verb": "hand", "width": 0.0 if close else 0.08, "force": 40.0 if close else 0.0})["ok"]
            for _ in range(30):
                plant.step(0.05)
            width.append(1e3 * plant.data.qpos[fingers].sum())
    assert width == pytest.approx([80.0, 0.0, 80.0], abs=1.0), width


@pytest.mark.parametrize("path, seed", [(KITTING, 0), (KITTING, 1), (PLUCK, 0), (PLUCK, 1)],
                         ids=["kitting0", "kitting1", "pluck0", "pluck1"])
def test_its_missions_can_be_done(path, seed, tmp_path):
    """By a script that is told where everything is (fr3_tasks.py), with this arm's reach, speed and grip."""
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        result = run_episode(plant, load_case(path), seed, fr3_tasks.Script(plant), out_dir=tmp_path, clock="fast")
    assert result["success"] is True and result["score"]["progress"] == 1.0, result["score"]
