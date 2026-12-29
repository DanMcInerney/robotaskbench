"""Robot packages (rtb/robots/__init__.py): a robot is a folder with its manifest, in rtb/robots/ or in a folder that
`RTB_ROBOTS` names. Every table of RTB's that names robots is read from the manifests."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from rtb import robots
from rtb.bench.suites import suite_info
from rtb.core.root import REPO
from rtb.install import images
from rtb.kits import wire


def test_every_folder_with_a_manifest_is_a_robot_and_every_file_its_computer_takes_is_rtbs():
    found = sorted(path.parent.name for path in (REPO / "rtb" / "robots").glob(f"*/{robots.MANIFEST}"))
    assert list(robots.names()) == found
    for name in images.ROBOTS:
        assert all((REPO / source).is_file() for _, source in images.robot_files(name)), name
        assert images.robot_files(name)[0] == images.LAUNCHER


def test_the_robots_page_names_every_robot_and_the_software_its_package_does():
    page = (REPO / "docs" / "robots.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| `(\w+)` \| ([^|]+) \|", page, re.M))
    for robot in robots.every():
        assert rows[robot.name].strip() == ", ".join(robot.software), robot.name
    assert set(rows) >= {*suite_info("standard")["robots"], *robots.names()}


@pytest.mark.parametrize("name", robots.KITS)
def test_a_package_copied_from_another_robots_keeps_none_of_its_facts(name):
    """Its sheet's id is its name and its devices are its own or shared. It has a stack exactly where its manifest has a
    computer, on that computer's image, and every program the stack starts is a file placed there or one the base's
    Dockerfile builds."""
    module, manifest = robots.kit_module(name), robots.robot(name)
    assert module.SHEET.id == name
    devices = getattr(module.Kit, "DEVICES", None)
    assert devices is None or devices.startswith(("rtb.kits.", f"rtb.robots.{name}.")), devices
    stack = wire.realtime(name)
    assert (stack is None) == (manifest.computer is None)
    if stack is None:
        return
    assert stack.image == manifest.computer.image
    placed = set(manifest.computer.files)
    folders = {place.rpartition("/")[0] for place in placed}
    built = (REPO / "docker" / f"{stack.image}.Dockerfile").read_text(encoding="utf-8")
    started = {path for unit in (*stack.units, *stack.reference_units) for arg in unit.argv
               for path in re.findall(r"/opt/rtb/[^\s'\"]+", arg)}
    unmade = [path for path in started - placed
              if path.rpartition("/")[0] in folders or "/".join(path.split("/")[:4]) not in built]
    places = any(place.startswith("/opt/rtb/") for place in placed)  # the B601's are a library, which nothing starts
    assert (started or not places) and not unmade, unmade


def run(code: str, setting: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=REPO,
                          env={**os.environ, robots.SETTING: setting})


def package(holder: Path, name: str, manifest: str, code: str = "", *, kit: bool = True,
            modules: tuple[str, ...] = ()) -> Path:
    """A robot's package in `holder`: its manifest, its kit.py holding `code` unless `kit` is false, and an empty module
    of each name in `modules`."""
    folder = holder / name
    folder.mkdir(parents=True)
    (folder / "robot.yaml").write_text(textwrap.dedent(manifest), encoding="utf-8")
    for module in ("kit",) * kit + modules:
        (folder / f"{module}.py").write_text(code if module == "kit" else "", encoding="utf-8")
    return folder


def test_a_robot_in_a_folder_the_setting_names_is_found_and_its_code_imported_by_its_name(tmp_path):
    package(tmp_path / "mine", "rover", """\
        name: rover
        link: {level: driver}
        """, code="WHERE = __file__\n")
    said = run("import json; from rtb import robots; from rtb.robots.rover import kit; "
               "print(json.dumps([robots.KITS, robots.robot('rover').link.level, kit.WHERE]))",
               str(tmp_path / "mine"))
    assert said.returncode == 0, said.stderr
    names, level, where = json.loads(said.stdout)
    assert "rover" in names and "turtlebot3" in names and level == "driver"
    assert Path(where) == tmp_path / "mine" / "rover" / "kit.py"


LINK = "name: rover\nlink: {level: driver}\n"


@pytest.mark.parametrize("manifest, why", [
    (LINK + "wheels: 4\n", "wheels: Extra inputs are not permitted"),
    ("name: rover\n", "link: Field required"),
    ("name: other\nlink: {level: driver}\n", "name: its folder's is rover, not other"),
    ("name: rover\nlink: {level: chip}\n", "link.level: Input should be 'driver', 'device' or 'firmware'"),
    (LINK + "drive: {topic: cmd_vel, message: Twist, max: [0.2, 1]}\n", "drive.topic: String should match pattern '^/'"),
    (LINK + "computer: {image: lekiwi, base: {inputs: [], build: {minutes: 2.7, gb: 1}}}\n",
     "computer.base.build.minutes: Input should be a valid integer"),
    (LINK + "firmware: build\n", "firmware: the package has no module 'build'"),
    (LINK + "firmware: build\n# build.py\n",
     "firmware: it is built into RTB's images from RTB's tree, which a package from RTB_ROBOTS is not in"),
    (LINK + "model: {pinned: build}\n# build.py\n", "model.pinned: it is built into"),
    (LINK + "# no kit.py\n", "a robot's package has kit.py"),
])
def test_a_manifest_rtb_cannot_take_is_refused_with_its_file_and_why(tmp_path, manifest, why):
    folder = package(tmp_path, "rover", manifest, kit="# no kit.py" not in manifest,
                     modules=("build",) if "# build.py" in manifest else ())
    said = run("from rtb import robots; robots.robot('rover')", str(tmp_path))
    assert said.returncode != 0 and f"{folder / 'robot.yaml'}: {why}" in said.stderr, said.stderr


def test_a_computer_rtbs_tree_has_not_is_refused_where_its_images_are_made_not_where_its_manifest_is_read(tmp_path):
    """A world's container reads every manifest, and its tree has no docker/, so a file that RTB's tree lacks refuses
    the computer only where its images are made."""
    folder = package(tmp_path, "rover", "name: rover\nlink: {level: driver}\ncomputer: {image: rover, base: {inputs: "
                                        "[docker/rover], build: {minutes: 1, gb: 1}}, files: {/opt/x: rover/feed.py}}\n")
    said = run("from rtb import robots; print(robots.robot('rover').computer.image)", str(tmp_path))
    assert said.returncode == 0 and said.stdout.strip() == "rover", said.stderr
    for made, named in (("base_key", "docker/rover.Dockerfile, docker/rover"), ("robot_layer", "rover/feed.py")):
        said = run(f"from rtb.install import images; images.{made}('rover')", str(tmp_path))
        why = f"{folder / 'robot.yaml'}: its computer names {named}, which RTB's tree"
        assert said.returncode != 0 and why in said.stderr, (made, said.stderr)


def test_a_packages_digest_is_its_files_wherever_it_is_and_changes_with_any_of_them(tmp_path):
    """The digest, by which a trial's record names its robot's package, counts nothing that Python compiled."""
    code = "from rtb import robots; print(robots.digest('rover'))"

    def digest(holder: Path) -> str:
        said = run(code, str(holder))
        assert said.returncode == 0, said.stderr
        return said.stdout.strip()

    folder = package(tmp_path / "here", "rover", "name: rover\nlink: {level: driver}\n", code="X = 1\n")
    first = digest(tmp_path / "here")
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "kit.cpython-312.pyc").write_bytes(b"compiled")
    package(tmp_path / "there", "rover", "name: rover\nlink: {level: driver}\n", code="X = 1\n")
    assert digest(tmp_path / "here") == digest(tmp_path / "there") == first
    (folder / "kit.py").write_text("X = 2\n", encoding="utf-8")
    changed = digest(tmp_path / "here")
    (folder / "notes.txt").write_text("", encoding="utf-8")
    assert len({first, changed, digest(tmp_path / "here")}) == 3


def test_two_robots_of_one_name_are_refused(tmp_path):
    package(tmp_path, "turtlebot3", "name: turtlebot3\nlink: {level: driver}\n")
    said = run("from rtb import robots; robots.names()", str(tmp_path))
    assert said.returncode != 0 and "two robots named 'turtlebot3'" in said.stderr, said.stderr


@pytest.mark.parametrize("image", ["lekiwi", "world"])
def test_a_computer_named_as_another_robots_or_the_seals_image_is_refused(tmp_path, image):
    """It would take the other's place in every table of images."""
    folder = package(tmp_path, "rover", f"name: rover\nlink: {{level: driver}}\ncomputer: {{image: {image}, base: "
                                        "{inputs: [], build: {minutes: 1, gb: 1}}}\n")
    said = run("from rtb.install import images", str(tmp_path))
    why = f"{folder / 'robot.yaml'}: computer's image '{image}' is another's"
    assert said.returncode != 0 and why in said.stderr, said.stderr
