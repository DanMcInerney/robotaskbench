"""Robot packages (rtb/robots/__init__.py): a robot is a folder with its manifest, found in rtb/robots/ or in a folder
`RTB_ROBOTS` names, its code imported as `rtb.robots.<name>`, and every table of RTB's that names robots read from the
manifests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from rtb import robots
from rtb.core.world import REPO
from rtb.install import images

pytestmark = pytest.mark.contract


def test_every_folder_with_a_manifest_is_a_robot_and_every_file_its_computer_takes_is_rtbs():
    """A robot is added by its folder alone: every table that names robots is read from the manifests, so none is
    pinned here (until 2 December 2026 this test listed the seven, their levels, their computers, their firmware and
    their drives as literals, and adding a robot failed it). What is held is what a manifest cannot say of itself:
    each of rtb/robots/'s folders with a manifest is a robot, of a level RTB has, and every file its computer's layer
    takes is in RTB's tree, the host's launcher first."""
    found = sorted(path.parent.name for path in (REPO / "rtb" / "robots").glob(f"*/{robots.MANIFEST}"))
    assert list(robots.names()) == found
    for r in robots.every():
        assert r.folder == REPO / "rtb" / "robots" / r.name and r.level in robots.LEVELS, r
    for name in images.ROBOTS:
        assert all((REPO / source).is_file() for _, source in images.robot_files(name)), name
        assert images.robot_files(name)[0] == images.LAUNCHER


def test_what_a_package_says_of_itself_in_its_code_is_what_its_folder_and_manifest_say():
    """A robot is added by copying the nearest package, and a copy that kept one of the other robot's literals would
    run on that robot's facts with no error (C4 and C8 of the review of 2 December 2026). So each package's code is
    held to its folder and manifest: its sheet's id is its name; its devices module is its own; it declares a stack
    on the real-time host exactly where its manifest has a computer, and on that computer's image; and every place
    under /opt/rtb/ that one of its programs starts from is a file its computer places there, or, in a folder none of
    those files is in, what its base's Dockerfile builds (the Pupper's ROS 2 control, the TurtleBot3's nodes)."""
    import re

    from rtb.kits import KITS, kit_module, wire

    for name in KITS:
        module, manifest = kit_module(name), robots.robot(name)
        assert module.SHEET.id == name, (name, module.SHEET.id)
        devices = getattr(module.Kit, "DEVICES", None)
        assert devices is None or devices.startswith(f"rtb.robots.{name}."), (name, devices)
        stack = wire.realtime(name)
        assert (stack is None) == (manifest.computer is None), name
        if stack is None:
            continue
        assert stack.image == manifest.computer.image, (name, stack.image)
        placed = {place for place, _ in manifest.computer.files}
        folders = {place.rpartition("/")[0] for place in placed}
        built = (REPO / "docker" / f"{stack.image}.Dockerfile").read_text(encoding="utf-8")
        started = {path for unit in (*stack.units, *stack.reference_units) for arg in unit.argv
                   for path in re.findall(r"/opt/rtb/[^\s'\"]+", arg)}
        unmade = [path for path in started - placed
                  if path.rpartition("/")[0] in folders or "/".join(path.split("/")[:4]) not in built]
        assert started and not unmade, (name, unmade)


def run(code: str, setting: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=REPO,
                          env={**os.environ, robots.SETTING: setting})


def package(holder: Path, name: str, manifest: str, code: str = "", *, kit: bool = True,
            modules: tuple[str, ...] = ()) -> Path:
    """A robot's package in `holder`: its manifest, and its kit.py holding `code` (none with `kit` false), and a
    module of each name in `modules`."""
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
    said = run("import json; from rtb import robots, kits; from rtb.robots.rover import kit; "
               "print(json.dumps([kits.KITS, robots.robot('rover').level, kit.WHERE]))",
               str(tmp_path / "mine"))
    assert said.returncode == 0, said.stderr
    names, level, where = json.loads(said.stdout)
    assert "rover" in names and "turtlebot3" in names and level == "driver"
    assert Path(where) == tmp_path / "mine" / "rover" / "kit.py"


@pytest.mark.parametrize("manifest, why", [
    ("name: rover\nlink: {level: driver}\nwheels: 4\n", "the manifest has no field wheels"),
    ("name: rover\n", "the manifest needs link"),
    ("name: other\nlink: {level: driver}\n", "its name is its folder's"),
    ("name: rover\nlink: {level: chip}\n", "link's level is one of driver, device, firmware"),
    ("name: rover\nlink: {level: driver}\nfirmware: build\n", "firmware names a module of the package's own"),
    ("name: rover\nlink: {level: driver}\ndrive: {topic: /cmd_vel, message: Twist, max: [0.2]}\n",
     "drive's max is its top speeds ahead and turning"),
    ("name: rover\nlink: {level: driver}\ndrive: {topic: cmd_vel, message: Twist, max: [0.2, 1]}\n",
     "drive's topic is a ROS 2 name from /"),
    ("name: rover\nlink: {level: driver}\ncomputer: {image: lekiwi, base: {inputs: [], build: {minutes: 1, gb: 1}},"
     " files: {opt/x: y}}\n", "computer's files map a place in the image (from /)"),
    ("name: rover\nlink: {level: driver}\ncomputer: {image: Rover, base: {inputs: [], build: {minutes: 1, gb: 1}}}\n",
     "computer's image is a name Docker takes, in lower case"),
    # what is built into RTB's images from RTB's tree: a package from elsewhere has none of it, or only RTB's own files
    ("name: rover\nlink: {level: driver}\nfirmware: build\n# build.py\n",
     "firmware is built into RTB's images from RTB's tree, which a package from RTB_ROBOTS is not in"),
    ("name: rover\nlink: {level: driver}\nmodel: {pinned: build}\n# build.py\n", "model's pinned is built into"),
    # what was read as something else: "no" as true, 2.7 minutes as 2, and nothing as a crash
    ("name: rover\nlink: {level: driver}\ncomputer: {image: lekiwi, base: {inputs: [], from_world: 'no',"
     " build: {minutes: 1, gb: 1}}}\n", "the base's from_world is true or false, not 'no'"),
    ("name: rover\nlink: {level: driver}\ncomputer: {image: lekiwi, base: {inputs: [], build: {minutes: 2.7, gb: 1}}}"
     "\n", "the base's build's minutes is a whole number over 0, not 2.7"),
    ("name: rover\nlink: {level: driver}\ncomputer: {image: lekiwi, base: {inputs: [], build: {minutes: 2, gb: x}}}"
     "\n", "the base's build's gb is a number over 0, not 'x'"),
    ("name: rover\nlink: {level: driver}\ncomputer: {image: lekiwi, base: {inputs: [], build: {minutes: 1, gb: 1}},"
     " files: }\n", "computer's files is a mapping"),
    ("name: rover\nlink: {level: driver}\n# no kit.py\n", "a robot's package has kit.py"),
])
def test_a_manifest_rtb_cannot_take_is_refused_with_its_file_and_why(tmp_path, manifest, why):
    """Each refused by its manifest's name and why, as RTB reads it, not when an image is built or a world runs."""
    folder = package(tmp_path, "rover", manifest, kit="# no kit.py" not in manifest,
                     modules=("build",) if "# build.py" in manifest else ())
    said = run("from rtb import robots; robots.robot('rover')", str(tmp_path))
    assert said.returncode != 0 and f"{folder / 'robot.yaml'}: {why}" in said.stderr, said.stderr


def test_a_computer_rtbs_tree_has_not_is_refused_where_its_images_are_made_not_where_its_manifest_is_read(tmp_path):
    """A world's container reads every manifest, and its tree holds no docker/: what a computer names of RTB's tree is
    no concern there. Where its base is named or its layer made, each file it names that RTB's tree has not (its
    Dockerfile, its base's inputs, its files) refuses it, by its manifest. Until 2 December 2026 the manifest's reading
    refused them, in a world's container too, and no TurtleBot3 trial started."""
    folder = package(tmp_path, "rover", "name: rover\nlink: {level: driver}\ncomputer: {image: rover, base: {inputs: "
                                        "[docker/rover], build: {minutes: 1, gb: 1}}, files: {/opt/x: rover/feed.py}}\n")
    said = run("from rtb import robots; print(robots.robot('rover').computer.image)", str(tmp_path))
    assert said.returncode == 0 and said.stdout.strip() == "rover", said.stderr
    for made, named in (("base_key", "docker/rover.Dockerfile, docker/rover"), ("robot_layer", "rover/feed.py")):
        said = run(f"from rtb.install import images; images.{made}('rover')", str(tmp_path))
        why = f"{folder / 'robot.yaml'}: its computer names {named}, which RTB's tree"
        assert said.returncode != 0 and why in said.stderr, (made, said.stderr)


def test_a_packages_digest_is_its_files_wherever_it_is_and_changes_with_any_of_them(tmp_path):
    """`digest`, by which a trial's record names its robot's package (rtb/record's `write_trial`): the same files give
    the same digest wherever their folder is, Python's compiled files count for nothing, and a changed file or a new
    one gives another. Until 2 December 2026 no test asked it anything."""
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
    """An image's base and layer are named for it: a second robot's computer of that name would take its place in
    every table, so the run refuses it, naming its manifest."""
    folder = package(tmp_path, "rover", f"name: rover\nlink: {{level: driver}}\ncomputer: {{image: {image}, base: "
                                        "{inputs: [], build: {minutes: 1, gb: 1}}}\n")
    said = run("from rtb.install import images", str(tmp_path))
    why = f"{folder / 'robot.yaml'}: computer's image '{image}' is another's"
    assert said.returncode != 0 and why in said.stderr, said.stderr
