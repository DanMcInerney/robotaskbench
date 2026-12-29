"""A robot that is data: whether it stands, obeys and can do a first task (`rtb robots doctor`, rtb/author/doctor.py),
and what its solver is told of it."""

from __future__ import annotations

import json

import pytest
import yaml

from rtb.__main__ import main
from rtb.author.doctor import doctor
from rtb.box.task import first_task
from rtb.core.case import load_case
from rtb.core.proofs import hash_package
from rtb.exits import Exit
from rtb.hosts.realtime.asks import CameraAsk
from rtb.install import needs
from rtb.mujoco.plant import MujocoPlant
from rtb.robots.importer import import_robot

ROVER = """<robot name="ugv"><link name="base_link">
  <inertial><origin xyz="0 0 0.08"/><mass value="2.2"/>
    <inertia ixx="0.03" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.06"/></inertial>
  <collision><origin xyz="0 0 0.08"/><geometry><box size="0.34 0.24 0.08"/></geometry></collision></link></robot>"""


@pytest.mark.parametrize("kind", ["mobile_manipulator", "arm6dof", "quadrotor", "ackermann_car", "vtol", "boat"])
def test_a_robot_of_each_template_passes(tmp_path, kind):
    package = import_robot(f"template:{kind}", tmp_path / kind, name=kind)
    was = hash_package(package)
    record = doctor(package)
    assert record.passed, record.gates
    assert hash_package(package) == was == record.content_hash  # its proof is no part of what it proves
    assert set(record.gates) == {"body", "commands", "task"} and (package / "proof.json").is_file()


def test_a_robot_of_ones_own_urdf_passes_from_the_command_line(tmp_path, capsys):
    (tmp_path / "ugv.urdf").write_text(ROVER)
    package = str(tmp_path / "package")
    assert main(["robots", "import", str(tmp_path / "ugv.urdf"), "--out", package, "--locomotion", "diff",
                 "--json"]) == Exit.PASSED
    said = json.loads(capsys.readouterr().out)
    assert (said["ok"], said["robot"], said["locomotion"]) == (True, "ugv", "diff")
    assert main(["robots", "doctor", package, "--json"]) == Exit.PASSED
    said = json.loads(capsys.readouterr().out)
    assert said["passed"] and said["gates"]["task"]["passed"]


def test_an_imported_robots_solver_is_told_its_topics_and_setup_knows_it_has_a_camera(tmp_path):
    car = str(import_robot("template:microros_esp32_car", tmp_path / "car"))
    case = load_case("cases/h1-go.yaml").with_robot(car)
    told = first_task(case)
    assert all(topic in told for topic in ("/cmd_vel", "/scan", "/camera/image_raw/compressed"))
    assert needs.cameras([car]) and CameraAsk.of(case).hz > 0


@pytest.mark.parametrize("broken, gate", [("holds itself up", "body"), ("deaf", "commands"), ("slow", "task")])
def test_the_doctor_says_what_is_wrong(tmp_path, monkeypatch, broken, gate):
    package = import_robot("template:ackermann_car", tmp_path / "car", name="car")
    if broken == "holds itself up":
        step = MujocoPlant.step
        monkeypatch.setattr(MujocoPlant, "step", lambda self, dt: (step(self, dt), self.data.qpos.__setitem__(
            self.body("a").view.qadr + 2, 1.0)))
    elif broken == "deaf":
        monkeypatch.setattr(MujocoPlant, "command", lambda self, command, robot="robot": {"ok": True})
    else:
        traits = yaml.safe_load((package / "traits.yaml").read_text())
        traits["locomotion"]["max_speed_mps"] = 0.1
        (package / "traits.yaml").write_text(yaml.safe_dump(traits))
    record = doctor(package)
    assert not record.passed and not record.gates[gate].passed, record.gates
