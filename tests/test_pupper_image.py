"""The Pupper v3's robot image.

- The launch table its build makes from the maker's launch.py, evaluated with its defaults and nothing run
  (rtb/hosts/ros_launch.py), and the parameter files it names are the checked-in copies, docker/pupper/launch/, so a
  change of pin, of an argument or of a parameter shows; each file is named by its content's hash.
- ros_launch.py refuses a launch whose package is missing but not declared absent, and one whose package is declared
  absent but found, so an image cannot lose a program, or keep one it says it leaves out, unnoticed.

The build checks the rest of P1's gate itself (docker/pupper/check.sh): the checkouts and packages at their pins, no
deb of a package built from source, and the table's programs' libraries, plugins and imports.

Skipped where Docker is not running. The image is built from this checkout first; `RTB_SEAL_TAG` names it
apart from another checkout's. To take a new table after a change of pin, copy the image's /etc/rtb/pupper/launch/ over
docker/pupper/launch/ and read the difference.
"""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from rtb.hosts import docker_cli
from rtb.trial import trial as seal

REPO = Path(__file__).resolve().parents[1]
TABLE = "/etc/rtb/pupper/launch"  # the image's launch table and its parameter files
COPY = REPO / "docker" / "pupper" / "launch"


@pytest.fixture(scope="module")
def image() -> str:
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build("pupper")
    return seal.ROBOT_IMAGES["pupper"]


def in_image(image: str, script: str, *mounts: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "run", "--rm", "--network", "none", *(a for m in mounts for a in ("-v", m)),
                           "--entrypoint", "bash", image, "-c", script], capture_output=True, text=True, timeout=120)


def test_the_images_launch_table_and_its_parameter_files_are_the_checked_in_copies(image):
    run = in_image(image, f"cat {TABLE}/launch.json; cd {TABLE}/params && for f in *.yaml; do echo; echo \"$f\"; "
                          "base64 -w0 \"$f\"; done")
    assert run.returncode == 0, run.stderr[-3000:]
    table, _, files = run.stdout.partition("\n\n")
    assert json.loads(table) == json.loads((COPY / "launch.json").read_text(encoding="utf-8"))
    lines = files.splitlines()
    built = {name: base64.b64decode(data) for name, data in zip(lines[::2], lines[1::2], strict=True)}
    assert built == {f.name: f.read_bytes() for f in sorted((COPY / "params").glob("*.yaml"))}
    named = {Path(arg).name for p in json.loads(table)["processes"] for arg in p["cmd"]
             if arg.startswith(f"{TABLE}/params/")}
    assert named == set(built)
    assert all(name == f"{hashlib.sha256(data).hexdigest()[:16]}.yaml" for name, data in built.items())


def ros_launch(image: str, tmp_path: Path, node: str, *absent: str) -> subprocess.CompletedProcess:
    """rtb/hosts/ros_launch.py from this checkout, in the image's Jazzy, on a launch file of one Node."""
    (tmp_path / "one.launch.py").write_text(
        "from launch import LaunchDescription\nfrom launch_ros.actions import Node\n\n\n"
        f"def generate_launch_description():\n    return LaunchDescription([{node}])\n", encoding="utf-8")
    return in_image(image, ". /opt/ros/jazzy/setup.bash && python3 -P /hosts/ros_launch.py /t/one.launch.py /t/out "
                    + " ".join(f"--absent {a}" for a in absent), f"{REPO / 'rtb' / 'hosts'}:/hosts:ro", f"{tmp_path}:/t")


def test_ros_launch_refuses_a_missing_package_that_is_not_declared_absent(image, tmp_path):
    run = ros_launch(image, tmp_path, "Node(package='no_such_package', executable='node')", "camera_ros")
    assert run.returncode == 1, run.stdout + run.stderr
    assert "no_such_package" in run.stdout + run.stderr and "failed (code 1)" in run.stderr


def test_ros_launch_refuses_a_package_declared_absent_that_is_found(image, tmp_path):
    run = ros_launch(image, tmp_path, "Node(package='robot_state_publisher', executable='robot_state_publisher')",
                     "robot_state_publisher")
    assert run.returncode == 1, run.stdout + run.stderr
    assert "declared absent, but the launch found or never asked for: ['robot_state_publisher']" in run.stderr
    table = json.loads((tmp_path / "out" / "launch.json").read_text(encoding="utf-8"))
    assert table["processes"][0]["cmd"][0] == "/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher"
