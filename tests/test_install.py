"""The package as a user installs it (`uvx --from PATH rtb`, a wheel; rtb/core/root.py): the wheel built from this
checkout, put on a path of its own and run from a folder that is no checkout, finds its tree laid out under RTB_HOME
with everything the images are built from, each base's name as this checkout names it (a registry's is found by it),
reads its cases by their place in the repository, and reports its tree fingerprint. Its own Python can't be synced to a tree's
lock, so `rtb setup` has no client libraries to add to it and `rtb doctor` fails no machine for lacking one."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from rtb.install import images

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.contract


def test_an_installed_wheel_lays_out_its_tree_and_runs_from_any_folder(tmp_path):
    if shutil.which("uv") is None:
        pytest.skip("no uv to build the wheel with")
    built = subprocess.run(["uv", "build", "--wheel", "--out-dir", str(tmp_path / "wheel"), str(ROOT)],
                           capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr
    with zipfile.ZipFile(next((tmp_path / "wheel").glob("*.whl"))) as wheel:
        wheel.extractall(tmp_path / "site")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "b.yaml").write_text(  # a case by its id and one by its path, 3 dev seeds each
        "name: b\nrobots: [turtlebot3]\ntrials:\n  - {case: h1-go}\n  - {case: tests/fixtures/w01.yaml}\n", "utf-8")
    program = ("import rtb.core.root as r\nfrom rtb.__main__ import main\n"
               "print('TREE', r.INSTALLED, r.REPO)\nprint('CHECK', main(['check', 'b.yaml']))\n"
               "print('RUN', main(['run', 'b.yaml', '--solver', 'rtb-no-such-image']))\n"
               "from rtb.core.provenance import stamp\nprint('FINGERPRINT', stamp()['tree_fingerprint'])\n"
               "import json, sys\nfrom rtb.install import doctor, images, setup\n"
               "print('BASES', json.dumps({name: images.base_ref(name) for name in images.INPUTS}))\n"
               "sys.modules['cflib'] = None\n"  # as where nothing installed it
               "print('STEPS', json.dumps([step.name for step in setup.steps()]))\n"
               "print('SDKS', json.dumps([line.state for line in doctor.sdks()]))\n")
    ran = subprocess.run([sys.executable, "-c", program], cwd=tmp_path / "elsewhere", capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "RTB_HOME": str(tmp_path / "home"),
                              "PYTHONPATH": str(tmp_path / "site")}, timeout=120)
    said = dict(line.split(" ", 1) for line in ran.stdout.splitlines()
                if line.split(" ", 1)[0] in ("TREE", "CHECK", "RUN", "FINGERPRINT", "BASES", "STEPS", "SDKS"))
    assert ran.returncode == 0, ran.stdout + ran.stderr
    installed, tree = said["TREE"].split(" ", 1)
    tree = Path(tree)
    assert installed == "True" and tree.parent == tmp_path / "home", said
    assert said["CHECK"] == "0" and "b is sound: 6 lone trials (its hash" in ran.stdout, ran.stdout + ran.stderr
    assert said["RUN"] == "2" and "the solver's image rtb-no-such-image is not on this machine" in ran.stderr, ran.stderr
    layers = [(ROOT / "docker" / "tree.Dockerfile").read_text(), *map(images.robot_layer, images.COMPUTERS)]
    copied = [s for text in layers for s in re.findall(r"^COPY (?!--)(\S+) ", text, re.MULTILINE)]
    assert copied and all((tree / source).exists() for source in copied), [s for s in copied if not (tree / s).exists()]
    hashed = {path for name, paths in images.INPUTS.items() for path in (f"docker/{name}.Dockerfile", *paths)}
    assert [p for p in sorted(hashed - set(images.UNHASHED)) if not (tree / p).exists()] == []
    assert (tree / ".dockerignore").is_file()  # what a build from the tree leaves out
    assert json.loads(said["BASES"]) == {name: images.base_ref(name) for name in images.INPUTS}
    steps = json.loads(said["STEPS"])
    assert "the world image" in steps and not any("client libraries" in step for step in steps), steps
    assert json.loads(said["SDKS"]) == ["note"], said
    assert (tree / "rtb" / "__main__.py").is_file() and not (tree / "rtb" / "_tree").exists()
    assert re.fullmatch(r"[0-9a-f]{20}", said["FINGERPRINT"]) and tree.name == f"tree-{said['FINGERPRINT']}", said
