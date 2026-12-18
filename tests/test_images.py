"""The images in two parts (rtb/install/images.py), with Docker
recorded in its place: nothing here builds, pulls or runs anything.

- A base's name hashes every file its Dockerfile copies, and nothing of RTB's code but what it compiles; the tree's
  layer is one COPY and runs nothing.
- An image is made once for a tree, and asked for again costs one look at the names (a run's every trial
  asks, rtb/trial/play.py). A new tree builds its layers on the bases that are there, and this checkout's images
  of the tree before go.
- A base comes from the registry by its pinned digest; one no registry has is built only where none is configured
  or the caller asks, and otherwise refused with the command, once for the process.
- `rtb setup` leaves Blender and its sources out when it fetches, `rtb doctor` judges a machine by what the robots
  asked about need, and what only building a world needs is a note.

"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from rtb import kits
from rtb.hosts import docker_cli, gpus
from rtb.install import artifacts, doctor, images, needs, setup
from rtb.kits import KITS
from rtb.trial import trial as seal

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.contract


def copies(dockerfile: Path | str) -> list[tuple[str, list[str]]]:
    """Each COPY of a Dockerfile (a file, or its text) that takes from the build context: its stage, and its sources."""
    text = dockerfile.read_text(encoding="utf-8") if isinstance(dockerfile, Path) else dockerfile
    text = re.sub(r"\\\n", " ", text)
    found, stage = [], ""
    for line in text.splitlines():
        words = line.split()
        if words[:1] == ["FROM"]:
            stage = words[words.index("AS") + 1] if "AS" in words else ""
        elif words[:1] == ["COPY"] and not any(w.startswith("--from=") for w in words):
            found.append((stage, [w for w in words[1:-1] if not w.startswith("--")]))
    return found


@pytest.mark.parametrize("name", list(images.INPUTS))
def test_a_base_copies_only_what_its_name_hashes_and_the_trees_layer_only_what_no_base_holds(name):
    covered = [f"docker/{name}.Dockerfile", *images.INPUTS[name]]
    taken = [source.partition("$")[0] for _, sources in copies(REPO / "docker" / f"{name}.Dockerfile") for source in sources]
    assert taken or name == "proxy"
    stray = [s for s in taken if not any(s == c or s.startswith(c + "/") for c in covered)]
    assert stray == [], f"docker/{name}.Dockerfile copies {stray}, which images.INPUTS[{name!r}] doesn't hash"
    # a robot's computer's layer is written from its manifest (`robot_layer`), the others' are docker/tree.Dockerfile's
    text = images.robot_layer(name) if name in images.COMPUTERS else images.TREE_DOCKERFILE.read_text(encoding="utf-8")
    layer = [s for stage, sources in copies(text) if stage == f"{name}-files" for s in sources]
    assert layer, f"the tree's layer has no {name}-files stage"
    assert not set(layer) & set(taken), "a file is in the base and in the tree's layer"
    assert not re.search(r"^RUN\b", text, re.M), "the tree's layer runs nothing: a RUN would be a second layer"
    final = text.split(f"FROM ${{BASE}} AS {name}\n")[1].split("\nFROM ")[0]
    assert re.findall(r"^COPY .*$", final, re.M) == [f"COPY --from={name}-files / /"]


@pytest.fixture
def copy(tmp_path, monkeypatch):
    """A copy of what the bases' names hash, to change: `images` reads it in the repository's place."""
    for path in {f"docker/{n}.Dockerfile" for n in images.INPUTS} | {i for inputs in images.INPUTS.values() for i in inputs
                                                                      if i not in images.UNHASHED}:
        to = tmp_path / path
        to.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (REPO / path).is_dir() else shutil.copy)(
            REPO / path, to, **({"ignore": shutil.ignore_patterns(".venv", "__pycache__")} if (REPO / path).is_dir() else {}))
    monkeypatch.setattr(images, "REPO", tmp_path)
    monkeypatch.setattr(images, "_cache_pins", lambda: {"firmware": {"crazyflie-firmware": "k1"}})
    return tmp_path


def test_a_bases_name_changes_with_what_goes_into_it_and_with_nothing_else(copy, monkeypatch):
    def keys() -> dict[str, str]:
        return {name: images.base_key(name) for name in images.INPUTS}

    def changed(since: dict[str, str]) -> set[str]:
        return {name for name, key in keys().items() if key != since[name]}

    first = keys()
    assert len(set(first.values())) == len(first) and all(re.fullmatch(r"[0-9a-f]{16}", k) for k in first.values())
    assert images.base_ref("world") == f"rtb-world-base:{images.arch()}-{first['world']}"
    pins = copy / "docker" / "ros2" / "jazzy-pins.txt"
    pins.write_bytes(pins.read_bytes().replace(b"\n", b"\r\n"))  # a Windows checkout's line endings: the same bases
    assert changed(first) == set()
    pins.write_bytes(pins.read_bytes() + b"# one more pin\n")
    # the world's, the images built on it, and the two that install from the same snapshot
    assert changed(first) == {"world", "render", "microduck", "lekiwi", "b601", "so101", "pupper", "turtlebot3"}
    second = keys()
    (copy / "rtb" / "hosts" / "realtime" / "rtdev.c").write_text("/* the device layer, changed */\n", encoding="utf-8")
    assert changed(second) == set(images.ROBOTS)  # compiled in each robot's base; the world and the agent hold none of it
    third = keys()
    monkeypatch.setattr(images, "_cache_pins", lambda: {"firmware": {"crazyflie-firmware": "k2"}})  # a firmware's new key
    assert changed(third) == {"world", *images.FROM_WORLD}
    (copy / "uv.lock").unlink()  # a copy of RTB that isn't whole has no name for what it can't build
    for name in ("world", *images.FROM_WORLD):
        with pytest.raises(FileNotFoundError, match="uv.lock is not here"):
            images.base_key(name)
    assert images.base_key("agent")


class Docker:
    """Docker's image store, recorded: what `images` asks of it, and the names it would then hold."""

    def __init__(self, registry: dict[str, str] | None = None):
        self.have: dict[str, dict] = {}  # name: labels
        self.registry = registry or {}  # what a pull finds: the remote name, and the local image it brings
        self.said: list[tuple[str, ...]] = []

    def __call__(self, *args: str, check: bool = True, show: bool = False):
        self.said.append(args)
        out, code = "", 0
        if args[:2] == ("image", "inspect"):
            refs = [a for a in args[4:]]
            out = "\n".join(json.dumps([r]) for r in refs if r in self.have)
            code = int(any(r not in self.have for r in refs))
        elif args[0] == "build":
            labels = dict(a.split("=", 1) for a, flag in zip(args[1:], args) if flag == "--label")
            self.have[args[args.index("-t") + 1]] = labels
        elif args[0] == "pull":
            if args[-1] not in self.registry:
                return SimpleNamespace(returncode=1, stdout="", stderr=f"Error response from daemon: manifest unknown\n")
            self.have[args[-1]] = {}
        elif args[0] == "tag":
            self.have[args[2]] = self.have[args[1]]
        elif args[0] == "rmi":
            for r in args[1:]:
                self.have.pop(r, None)
        elif args[:2] == ("image", "ls"):
            label = next(a.split("=", 1)[1] for a, flag in zip(args[1:], args) if flag == "--filter" and a.startswith("label="))
            key, _, value = label.partition("=")
            out = "\n".join(r for r, labels in self.have.items() if labels.get(key) == value)
        if check and code:
            raise RuntimeError(f"docker {args}")
        return SimpleNamespace(returncode=code, stdout=out, stderr="")

    def count(self, *start: str) -> int:
        return sum(args[:len(start)] == start for args in self.said)

    def builds(self, dockerfile: str) -> list[str]:
        return [args[args.index("-t") + 1] for args in self.said if args[0] == "build" and args[args.index("-f") + 1].endswith(dockerfile)]


@pytest.fixture
def docker(monkeypatch, tmp_path):
    recorded = Docker()
    monkeypatch.setattr(images, "_docker", recorded)
    monkeypatch.setattr(images, "_models", lambda: contextlib.nullcontext(tmp_path))  # no model fetched, nothing staged
    monkeypatch.setattr(images, "_failed", {})
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))  # the build lock's
    monkeypatch.delenv("RTB_REGISTRY", raising=False)
    monkeypatch.delenv("RTB_BUILD", raising=False)
    return recorded


def on_tree(monkeypatch, tree: str, now: str | None = None) -> None:
    """This process started on `tree`, and the files are `now` (the same, unless said)."""
    monkeypatch.setattr(images, "stamp", lambda: {"tree_fingerprint": tree})
    monkeypatch.setattr(images, "current_tree", lambda: now or tree)


def test_images_are_made_once_for_a_tree_and_an_episode_after_the_first_only_looks(docker, monkeypatch):
    on_tree(monkeypatch, "a" * 20)
    seal.build(robot="turtlebot3")  # what every sealed episode of the Burger calls (rtb/trial/play.py)
    names = ("world", "render", "agent", "proxy", "turtlebot3")
    assert docker.builds("tree.Dockerfile") == [images.ref(n) for n in names]
    assert all(images.ref(n) == f"rtb-{n}{images.TAG}:{'a' * 20}" for n in names)  # the tree is in the name
    assert sorted(docker.builds(f"{n}.Dockerfile")[0] for n in names) == sorted(images.base_ref(n) for n in names)
    layer = next(args for args in docker.said if args[0] == "build" and ("--target", "world") in zip(args, args[1:]))
    assert f"BASE={images.base_ref('world')}" in layer and f"RTB_TREE={'a' * 20}" in layer
    docker.said.clear()
    for _ in range(5):  # a run's later trials
        seal.build(robot="turtlebot3")
    assert docker.count("build") == 0 and docker.count("image", "inspect") == len(docker.said) == 5

    first = {n: images.ref(n) for n in names}
    on_tree(monkeypatch, "b" * 20)  # a line of RTB's code changed, and the command was started again
    docker.said.clear()
    images.ensure(*names)
    assert docker.builds("tree.Dockerfile") == [f"rtb-{n}{images.TAG}:{'b' * 20}" for n in names]
    assert not any(docker.builds(f"{n}.Dockerfile") for n in names), "a changed tree rebuilds no base"
    assert not set(first.values()) & set(docker.have), "this checkout's images of the tree before are removed"
    assert {images.base_ref(n) for n in names} <= set(docker.have)


def test_another_checkouts_images_of_another_tree_stay(docker, monkeypatch):
    on_tree(monkeypatch, "a" * 20)
    images.ensure("proxy")
    theirs = f"rtb-proxy{images.TAG}:{'c' * 20}"
    docker.have[theirs] = {images.CHECKOUT: "/another/checkout", images.ON: images.base_ref("proxy")}
    on_tree(monkeypatch, "b" * 20)
    images.ensure("proxy")
    assert theirs in docker.have and f"rtb-proxy{images.TAG}:{'b' * 20}" in docker.have
    assert f"rtb-proxy{images.TAG}:{'a' * 20}" not in docker.have


def test_no_image_is_built_under_a_trees_name_once_the_files_are_anothers(docker, monkeypatch):
    on_tree(monkeypatch, "a" * 20, now="b" * 20)
    with pytest.raises(images.Changed, match="start the command again"):
        images.ensure("world")
    assert docker.count("build") == 0 and docker.have == {}


def test_a_base_is_pulled_by_its_pinned_digest_and_built_only_where_no_registry_is_set_or_when_asked(docker, monkeypatch):
    on_tree(monkeypatch, "a" * 20)
    monkeypatch.setenv("RTB_REGISTRY", "registry.test:5000/")
    world, agent = images.base_ref("world"), images.base_ref("agent")
    digest = "sha256:" + "d" * 64
    monkeypatch.setattr(images, "published", lambda: {"images": {world: {"digest": digest, "bytes": 1}}, "artifacts": {}})
    docker.registry = {f"registry.test:5000/rtb-world-base@{digest}": world}
    images.ensure("world")
    assert ("pull", "-q", f"registry.test:5000/rtb-world-base@{digest}") in docker.said and world in docker.have
    assert docker.builds("world.Dockerfile") == [] and docker.builds("tree.Dockerfile") == [images.ref("world")]

    with pytest.raises(images.ImageFailed, match=r"rtb-agent-base:\S+, is not on this machine.*`rtb setup --build`") as e:
        images.ensure("agent")  # the registry has none of that name, and nobody asked for an hour's build
    assert isinstance(e.value.__cause__, images.Missing)
    assert ("pull", "-q", f"registry.test:5000/{agent}") in docker.said, "with no digest pinned, it is asked for by name"
    assert docker.builds("agent.Dockerfile") == []
    pulls = docker.count("pull")
    with pytest.raises(images.ImageFailed, match="failed once in this process"):
        images.ensure("agent")  # the run's next trial: the pull that failed is not made again
    assert docker.count("pull") == pulls

    images.ensure("agent", build=True)  # `rtb setup --build` asks for more than the pull that failed, so it is tried
    assert docker.builds("agent.Dockerfile") == [agent]
    monkeypatch.delenv("RTB_REGISTRY")
    images.ensure("lekiwi")  # no registry configured: built here, as it always was, on the world's base
    lekiwi = next(args for args in docker.said if args[0] == "build" and args[args.index("-f") + 1].endswith("lekiwi.Dockerfile"))
    assert f"world=docker-image://{world}" in lekiwi


def test_a_build_that_failed_is_remembered_whatever_stopped_it(docker, monkeypatch):
    """The firmware's build under the world's base fails as `subprocess.run(check=True)` does. Its error can't be made
    again from a text alone, and remembering it did just that until 30 November 2026: the `TypeError` hid the
    failure, and each later episode of the process built again."""
    on_tree(monkeypatch, "a" * 20)
    tried = []

    def broken():
        tried.append(1)
        raise subprocess.CalledProcessError(1, ["docker", "buildx", "build"])

    monkeypatch.setattr(images, "_models", broken)
    for again in (None, None, True):  # a build that failed has had all it may ask for: `build=True` asks no more
        with pytest.raises(images.ImageFailed, match="docker.*buildx.*returned non-zero exit status 1") as e:
            images.ensure("world", build=again)
        assert isinstance(e.value.__cause__, subprocess.CalledProcessError)
    assert len(tried) == 1


@pytest.mark.host  # it reads the kits' tables: no robot of theirs need run (rtb/testing/world_lane.py)
@pytest.mark.parametrize("kit", KITS)
def test_the_needs_table_names_what_each_kit_declares(kit):
    from rtb.kits import kit_module, sheet_for
    from rtb.kits.wire import realtime

    declared = realtime(kit)
    assert needs.images([kit]) == (*images.SEAL, *([declared.image] if declared else []))
    assert needs.firmware_builds([kit]) == [b for b in [kit_module(kit).Kit.firmware_build] if b is not None]
    assert needs.cameras([kit]) == bool(sheet_for(kit).cameras)
    with pytest.raises(ValueError, match="no robot 'roomba'"):
        needs.robots(["roomba"])


def test_a_dark_robot_is_built_and_set_up_by_name_and_no_other_setup_has_it(monkeypatch):
    """A robot being added has its references recorded while no case names it, so the
    world's base holds its model and firmware, and its own image is made by name: each was left out, or refused, until
    the robot was in `KITS`. Its move there renames no base."""
    built = {r: needs.firmware_builds([r]) for r in KITS}
    pins, key = images._cache_pins(), images.base_key("world")
    for dark in ("b601", "crazyflie"):  # one with a model and an image of its own, and one with firmware
        with monkeypatch.context() as m:
            m.setattr(kits, "KITS", tuple(k for k in KITS if k != dark))
            m.setattr(kits, "DARK", (dark,))
            assert dark in needs.in_world() and images._cache_pins() == pins and images.base_key("world") == key
            assert needs.robots([dark]) == (dark,) and needs.firmware_builds([dark]) == built[dark]
            assert dark not in needs.robots()
            assert "b601" in needs.images(["b601"]) and ("b601" in needs.images()) == (dark != "b601")


def test_doctor_times_a_robot_without_an_onboard_gate_and_requires_real_clock_evidence(monkeypatch):
    from rtb.hosts.realtime import lane

    clock = {"mode": "realtime", "max_lag_s": 0.023, "lag_line_s": 0.15, "lag_flagged": False}
    calls = []

    def call(robot, fn, args):
        calls.append((robot, fn, args))
        return lane.Returned({"clock": clock})

    monkeypatch.setattr(lane, "call", call)
    line = doctor.robot_holds("crazyflie")
    assert line.state == "pass" and "23 ms" in line.text and "150 ms" in line.text
    assert len(calls) == 1 and calls[0][0] == "crazyflie" and "realtime" in calls[0][2]
    for clock in ({"mode": "fast"}, {"mode": "realtime", "lag_line_s": 0.15}):
        assert doctor.robot_holds("crazyflie").state == "fail"


def test_the_doctors_check_of_a_robot_with_no_shipped_case_says_so(monkeypatch):
    from rtb.core import pairs

    monkeypatch.setattr(pairs, "shipped", lambda: [])
    line = doctor.robot_holds("b601")
    assert line.state == "warn" and "no shipped case" in line.text and "rtb dev baseline" in line.fix


def fake(name: str, there: bool, arch: str | None = None) -> artifacts.Artifact:
    return artifacts.Artifact(name, Path("/nowhere") / name, lambda: there, "its build", lambda: None, arch)


def test_a_setup_that_fetches_has_no_blender_and_one_robots_setup_only_its_own_needs(monkeypatch, tmp_path):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.setattr(artifacts, "cameras", lambda worlds=None: [fake("visuals/house-1", False)])
    for var in ("RTB_REGISTRY", "RTB_ARTIFACTS", "RTB_BUILD"):
        monkeypatch.delenv(var, raising=False)

    def named(*args, **kwargs) -> list[str]:
        return [step.name for step in setup.steps(*args, **kwargs)]

    tools = {"Poly Haven's assets", "the people's source files (Rocketbox)", "Blender 5.2"}
    old = named()  # nothing to fetch from: the whole of the path there was before
    assert tools <= set(old) and [n for n in old if n.endswith(" image")] == [f"the {n} image" for n in (*images.SEAL, *images.ROBOTS)]
    monkeypatch.setenv("RTB_REGISTRY", "registry.test:5000")
    monkeypatch.setenv("RTB_ARTIFACTS", str(tmp_path / "artifacts"))
    one = named(["crazyflie"])
    assert not tools & set(one) and "the cameras' models" in one and "the firmware" in one
    assert [n for n in one if n.endswith(" image")] == ["the world image", "the render image", "the agent image", "the proxy image"]
    assert "the firmware" not in named(["lekiwi"]) and "the lekiwi image" in named(["lekiwi"])
    assert tools <= set(named(["crazyflie"], build=True))  # someone who changes worlds or firmware
    assert setup.setup_disk_gb(["crazyflie"]) < setup.setup_disk_gb()
    assert setup.setup_disk_gb(build=True) - setup.setup_disk_gb() > setup.BUILD_STAGES_GB  # a pull keeps no build stages


def test_the_doctor_judges_a_machine_by_what_its_robots_runs_need(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.delenv("RTB_REGISTRY", raising=False)
    monkeypatch.setattr(needs, "missing_models", lambda robots=None: [])
    monkeypatch.setattr(artifacts, "firmware", lambda robots=None: [fake("crazyflie-firmware/k", True)] if "crazyflie" in needs.robots(robots) else [fake("opencr-firmware/k", False)] if "turtlebot3" in needs.robots(robots) else [])
    monkeypatch.setattr(artifacts, "cameras", lambda worlds=None: [fake("visuals/house-1", True), fake("visuals/people-1", True)])
    built = {images.base_ref(n) for n in images.SEAL} | {images.ref("world")}  # one robot's setup, and one layer built

    assert [line.state for line in doctor.images(built, ["crazyflie"])] == ["pass"]
    assert "3 without this tree's layer yet" in doctor.images(built, ["crazyflie"])[0].text
    assert [line.state for line in doctor.files(["crazyflie"])] == ["pass", "pass", "pass"]
    lacking = doctor.ready(built, KITS)
    assert lacking["crazyflie"] == [] and lacking["pupper"] == ["the pupper image"]
    assert lacking["turtlebot3"] == ["the turtlebot3 image", "its firmware"]
    assert lacking["b601"] == ["the b601 image"]  # the arm's PC, where LeRobot runs
    assert lacking["so101"] == ["the so101 image"]
    said = doctor.verdict(lacking, 0)
    assert said.startswith("Ready to run: crazyflie. Not yet: ") and said.endswith(
        ": run `rtb setup --robot b601 --robot lekiwi --robot microduck --robot pupper --robot so101 "
        "--robot turtlebot3`.")
    assert doctor.verdict({"crazyflie": []}, 0) == "Ready to run: crazyflie."
    assert doctor.verdict(lacking, 2).startswith("Not ready to run: 2 failure(s) above are the machine's")

    every = doctor.images(built)  # asked about every robot: the robots' own computers are not here
    assert every[0].state == "fail"
    assert "6 of 10 images not here: b601, lekiwi, microduck, pupper, so101, turtlebot3" in every[0].text
    assert "run `rtb setup`, which builds them" in every[0].fix
    monkeypatch.setenv("RTB_REGISTRY", "registry.test:5000")
    assert "run `rtb setup --robot pupper`, which pulls them from registry.test:5000" in doctor.images(built, ["pupper"])[0].fix

    monkeypatch.setattr(artifacts, "cameras", lambda worlds=None: [fake("visuals/house-1", False)])
    models = doctor.files(["crazyflie"])[-1]
    assert models.state == "fail" and "house-1" in models.text and models.fix == "run `rtb setup --robot crazyflie`"
    assert doctor.ready(built, ["crazyflie"]) == {"crazyflie": ["the cameras' models (house)"]}  # by world

    small = {"NCPU": 4, "MemTotal": 8 * 2**30}  # too small for a robot's trial with a box, not for a solver's box
    assert [line.state for line in doctor.sized(small, ["crazyflie"])] == ["pass", "pass"]  # it has no stack
    for robots in (["lekiwi"], ["crazyflie", "lekiwi"], None):
        assert [line.state for line in doctor.sized(small, robots)] == ["fail", "fail"], robots
    assert [line.state for line in doctor.sized({"NCPU": 0.5, "MemTotal": 1 * 2**30}, ["crazyflie"])] == ["fail", "fail"]
    asked = []
    monkeypatch.setattr(setup, "setup_disk_gb", lambda robots=None: asked.append(robots) or 1.0)
    doctor.disk(None, images_built=False, robots=["crazyflie"])
    assert asked == [["crazyflie"]], "the disk is what setting up these robots takes"
    assert doctor.sdks(["lekiwi"]) == [], "no client library of LeKiwi's runs here: it isn't judged by the Crazyflie's"

    monkeypatch.setattr(doctor, "blender_exe", lambda: None)  # a machine that only runs has no Blender and no sources
    notes = [*doctor.blender(), *doctor.sources()]
    assert [line.state for line in notes] == ["note", "note", "note"] and all("rtb setup --build" in line.fix for line in notes)
    assert not (tmp_path / "assets").exists(), "the doctor looked through folders that weren't there, and made them"


def test_the_doctor_counts_each_robots_trials_as_the_keeper_does_and_says_from_how_many(keeper_here, monkeypatch,
                                                                                       capsys):
    """`rtb doctor`'s last section asks the machine's keeper how many trials of each robot's first shipped case it
    would take now, unsealed and sealed, and from how many measured trials of that kind each count is known. A kind
    never run here can put two cameras on the GPU. Without a camera, three LeKiwi boards of four CPUs fit on
    a machine of twenty. Once its trials are measured, as many as fit. A robot whose
    solver's box could never fit is said by name."""
    from rtb.box.share import Share
    from rtb.hosts.realtime.asks import ask_for
    from rtb.keeper.room import Use

    monkeypatch.setattr(gpus, "_FOUND", [gpus.Gpu(0, "nvidia", "a stand-in GPU", "nvidia", (), 16.0, smi=0)])
    rows = doctor.trials(["lekiwi", "crazyflie"])
    (kiwi,) = [row.split() for row in rows if row.split()[:1] == ["lekiwi"]]
    assert kiwi[1:] == ["2", "0", "trials", "2", "0", "trials"], rows
    assert any("the cameras would draw for 0.90 s" in row for row in rows), rows
    assert any("its starting value: no trial has ended here yet" in row for row in rows), rows
    path = doctor.first_pair("lekiwi")
    sealed, unsealed = (ask_for(path, "lekiwi", sealed=seal, share=Share()) for seal in (True, False))
    assert sealed.kind == unsealed.kind, "a kind is what the keeper measures: its world and its robots, not the box"
    from rtb.keeper import client

    assert client.holds(ask_for(path, "lekiwi", sealed=False, camera=False))["count"] == 3
    keeper_here.kinds.add(sealed.kind, Use(world_cpus=0.5, robot_cpus=0.2, memory_gb=2.0, draw_s=.02))
    rows = doctor.trials(["lekiwi"])
    (kiwi,) = [row.split() for row in rows if row.split()[:1] == ["lekiwi"]]
    assert int(kiwi[1]) > int(kiwi[4]) > 1 and kiwi[2:4] == ["1", "trials"], rows  # a box's guaranteed CPU holds fewer
    assert any(row.startswith("one more of lekiwi, sealed: ") for row in rows), rows  # why not one more, in words
    monkeypatch.setattr(doctor, "Share", lambda: Share(cpus=64.0))
    assert any("lekiwi, sealed, is refused here: its solvers are guaranteed 64 CPUs" in row
               for row in doctor.trials(["lekiwi"]))


def test_the_doctor_gives_its_verdict_where_the_keeper_cant_be_asked(monkeypatch, capsys):
    """On a fresh clone this tree's images aren't built, and the keeper, which runs in one, is not started for the
    asking: how many trials start now is not known, which the doctor says once, by why, and it goes on to its
    verdict. So does a keeper that gives no answer. Until 30 November 2026 it stopped there, with neither, and
    exited 2."""
    from rtb.hosts.room import NoAnswer
    from rtb.keeper import client

    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: "")
    for section in ("machine", "sized", "disk", "docker", "in_docker", "gpu", "gpu_in_container", "python", "sdks",
                    "files", "blender", "sources"):
        monkeypatch.setattr(doctor, section, lambda *a, **kw: [])
    monkeypatch.setattr(doctor, "docker_info", lambda: {"NCPU": 64, "MemTotal": 400 * 2**30})
    monkeypatch.setattr(doctor, "built_images", set)
    asked = []
    monkeypatch.setattr(client, "holds", lambda *a, **kw: asked.append(a) or pytest.fail("the keeper was asked"))
    assert doctor.run_doctor(robots=["lekiwi"]) == 1
    out = capsys.readouterr().out
    assert out.count("not known: this tree's images are not here yet") == 1 and not asked, out
    assert out.splitlines()[-1].startswith("Ready to run: no robot yet. Not yet: lekiwi lacks"), out

    def silent(*a, **kw):
        raise NoAnswer("this machine's keeper did not answer")

    monkeypatch.setattr(client, "holds", silent)
    monkeypatch.setattr(client, "status", silent)
    monkeypatch.setattr(doctor, "absent_images", lambda built, robots=None: [])
    timed = []
    monkeypatch.setattr(doctor, "robot_holds", lambda kit: timed.append(kit) or doctor.good(f"measured {kit}"))
    doctor.run_doctor(timing=True, robots=["lekiwi", "crazyflie"])
    assert sorted(timed) == ["crazyflie", "lekiwi"]
    out = capsys.readouterr().out
    assert out.count("not known: this machine's keeper did not answer") == 1, out
    (row,) = [line.split() for line in out.splitlines() if line.split()[:1] == ["lekiwi"]]
    assert row[1:] == ["not", "known", "not", "known"], out


def test_fleet_hosts_pull_images_by_digest_over_registry_and_loopback_tunnel(monkeypatch):
    """`hosts.ready` pushes missing solver images once to the registry (or local loopback fleet registry) and pulls
    them by content digest on each remote host, with SSH loopback tunneling when using `127.0.0.1:PORT`."""
    from rtb.bench import hosts

    assert images.loopback_port("127.0.0.1:5000") == 5000
    assert images.loopback_port("localhost:5050/rtb") == 5050
    assert images.loopback_port("ghcr.io/example") is None
    assert images._repo_path("my-solver:v1") == ("my-solver", "v1")
    assert images._repo_path("ghcr.io/org/my-solver:v2") == ("org/my-solver", "v2")

    digest = "sha256:" + "a" * 64
    pushed = []
    monkeypatch.delenv("RTB_REGISTRY", raising=False)
    monkeypatch.setattr(images, "ensure_local_registry", lambda: "127.0.0.1:5000")
    monkeypatch.setattr(images, "push_image",
                        lambda local, where: pushed.append((local, where)) or f"{where}/my-solver@{digest}")
    monkeypatch.setattr(hosts, "arch", lambda: "arm64")

    pulled = []

    class FakeSsh:
        def ask(self, host, imgs):
            return {"arch": "arm64", "images": {img: None for img in imgs}}

        def pull(self, host, image, remote_ref, *, tunnel_port=None):
            pulled.append((host.name, image, remote_ref, tunnel_port))
            return None

    said = []
    hosts.ready([hosts.Host("here"), hosts.Host("peer-a", "rtb"), hosts.Host("peer-b", "rtb")],
                {"my-solver:v1": "sha256:localid"}, said.append, FakeSsh())
    assert pushed == [("my-solver:v1", "127.0.0.1:5000")]  # pushed once for both remote hosts
    assert sorted(pulled) == [
        ("peer-a", "my-solver:v1", f"127.0.0.1:5000/my-solver@{digest}", 5000),
        ("peer-b", "my-solver:v1", f"127.0.0.1:5000/my-solver@{digest}", 5000),
    ]
    # Direct GHCR digest ref requires no push and no loopback tunnel
    pushed.clear()
    pulled.clear()
    ghcr = f"ghcr.io/org/solver@{digest}"
    hosts.ready([hosts.Host("peer-a", "rtb")], {ghcr: None}, said.append, FakeSsh())
    assert pushed == []
    assert pulled == [("peer-a", ghcr, ghcr, None)]


def test_ssh_loopback_registry_tunnels_use_distinct_remote_ports_per_run_and_pull(tmp_path, monkeypatch):
    """Concurrent `rtb run`s and stale tunnels from killed runs never collide on fixed remote port 5000:
    `Ssh.join` allocates a per-run remote loopback port and rewrites `RTB_REGISTRY`, and `Ssh.pull`
    forwards a fresh remote loopback port, pulls from it, and tags the local image name."""
    import re
    import subprocess
    from rtb.bench import hosts

    monkeypatch.delenv("RTB_REGISTRY", raising=False)
    monkeypatch.setattr(images, "local_registry", lambda: "127.0.0.1:5000")

    popens = []
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: popens.append(argv) or object())
    host = hosts.Host("peer-a", "robotics/rtb")
    hosts.Ssh().join(host, tmp_path / "run-a.sock", "run-aaaa1111", tmp_path / "a.log")
    hosts.Ssh().join(host, tmp_path / "run-b.sock", "run-bbbb2222", tmp_path / "b.log")

    rports = []
    for argv in popens:
        forwards = [argv[i + 1] for i, a in enumerate(argv) if a == "-R"]
        tcp = [f for f in forwards if f.startswith("127.0.0.1:")]
        assert len(tcp) == 1
        m = re.fullmatch(r"127\.0\.0\.1:(\d+):127\.0\.0\.1:5000", tcp[0])
        assert m, tcp
        rport = int(m.group(1))
        assert hosts.TUNNEL_PORT_BASE <= rport < hosts.TUNNEL_PORT_BASE + hosts.TUNNEL_PORT_SPAN
        assert f"RTB_REGISTRY=127.0.0.1:{rport}" in argv[-1]
        rports.append(rport)
    assert rports[0] != rports[1]

    runs = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: runs.append(argv) or subprocess.CompletedProcess(argv, 0, "", ""))
    digest = "sha256:" + "b" * 64
    err = hosts.Ssh().pull(host, "ctrl-solver:abc", f"127.0.0.1:5000/ctrl-solver@{digest}", tunnel_port=5000)
    assert err is None and len(runs) == 1
    pull_argv = runs[0]
    m = re.fullmatch(r"127\.0\.0\.1:(\d+):127\.0\.0\.1:5000", pull_argv[pull_argv.index("-R") + 1])
    assert m
    prport = int(m.group(1))
    assert hosts.TUNNEL_PORT_BASE <= prport < hosts.TUNNEL_PORT_BASE + hosts.TUNNEL_PORT_SPAN
    assert f"docker pull -q 127.0.0.1:{prport}/ctrl-solver@{digest}" in pull_argv[-1]
    assert f"docker tag 127.0.0.1:{prport}/ctrl-solver@{digest} ctrl-solver:abc" in pull_argv[-1]


def test_setup_materializes_verified_worktree_models_for_offline_workers(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    from rtb.core import cachefile
    from rtb.install import needs

    local, shared = tmp_path / "local", tmp_path / "main"
    shared.mkdir()
    blob = b"verified mesh"
    (shared / "mesh").write_bytes(blob)
    files = {"mesh": hashlib.sha256(blob).hexdigest()}
    monkeypatch.setattr(cachefile, "_worktree_shared_cache", lambda path: shared)
    model = SimpleNamespace(__name__="example.body", MODEL_CACHE=local, MODEL_FILES=files)
    monkeypatch.setattr(needs, "model_modules", lambda asked: [model])
    assert needs.missing_models(["b601"]) == ["body"]
    folder = cachefile.fetch_pinned(local, files, lambda _: pytest.fail("unexpected download"), "model", "pin", "get")
    assert folder == local and (local / "mesh").read_bytes() == blob and not needs.missing_models(["b601"])
    (local / "mesh").write_bytes(b"damaged")
    assert needs.missing_models(["b601"]) == ["body"] and (shared / "mesh").read_bytes() == blob


@pytest.mark.contract
def test_render_base_key_and_patch_key_isolate_from_world_and_ensure_builds_over_world(docker, monkeypatch):
    """`render` is a first-class base built over `world` (`FROM_WORLD`): editing `render.Dockerfile` or either
    Filament patch changes only `base_key("render")` while leaving all 9 other bases byte-identical, and
    `render_patch_key()` ignores `uv.lock` / `world.Dockerfile` edits so keeper draw keys stay stable."""
    on_tree(monkeypatch, "a" * 20)
    other_targets = [name for name in images.INPUTS if name != "render"]
    others_before = {name: images.base_key(name) for name in other_targets}
    rkey_before = images.base_key("render")
    pkey_before = images.render_patch_key()
    assert len(rkey_before) == 16 and len(pkey_before) == 8
    assert not any(p in images.INPUTS["world"] for p in images.INPUTS["render"])

    orig_read = Path.read_bytes

    def tweaked(path_name: str):
        def _read(self: Path) -> bytes:
            data = orig_read(self)
            return data + b"\n# tweak\n" if self.as_posix().endswith(path_name) else data
        return _read

    for target_file in ("docker/render.Dockerfile", *images.INPUTS["render"]):
        with monkeypatch.context() as mp:
            mp.setattr(Path, "read_bytes", tweaked(target_file))
            images.render_patch_key.cache_clear()
            assert images.base_key("render") != rkey_before, target_file
            assert {name: images.base_key(name) for name in other_targets} == others_before
            if target_file in images.INPUTS["render"]:
                assert images.render_patch_key() != pkey_before
            else:
                assert images.render_patch_key() == pkey_before
    images.render_patch_key.cache_clear()

    # Editing uv.lock changes base_key("world") and base_key("render"), but NOT render_patch_key()
    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_bytes", tweaked("uv.lock"))
        images.render_patch_key.cache_clear()
        assert images.base_key("render") != rkey_before
        assert images.render_patch_key() == pkey_before
    images.render_patch_key.cache_clear()

    # Generic images.ensure("render") builds rtb-render-base over world-base and layers tree.Dockerfile --target render
    docker.have[images.base_ref("world")] = {}
    images.ensure("render", build=True)
    assert images.base_ref("render") in docker.have and images.ref("render") in docker.have
    render_builds = [c for c in docker.said if any("render.Dockerfile" in a for a in c)]
    assert len(render_builds) == 1 and any(a.startswith("world=docker-image://") for a in render_builds[0])
    tree_builds = [c for c in docker.said if any("tree.Dockerfile" in a for a in c)
                   and f"BASE={images.base_ref('render')}" in c]
    assert len(tree_builds) == 1 and ("--target", "render") in zip(tree_builds[0], tree_builds[0][1:])
