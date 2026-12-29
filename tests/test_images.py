"""The images (rtb/install), with Docker recorded in its place: what a base's name hashes, when one is made, pulled or
removed, and what `rtb setup` and `rtb doctor` say a machine needs for the robots asked about."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from rtb import robots
from rtb.core import cachefile, pairs
from rtb.hosts import docker_cli, gpus
from rtb.hosts.room import NoAnswer
from rtb.install import artifacts, doctor, images, needs, setup
from rtb.keeper import client
from rtb.keeper.room import Use
from rtb.robots import KITS
from rtb.trial import lane
from rtb.trial import trial as seal

REPO = Path(__file__).resolve().parents[1]


def copies(dockerfile: Path | str) -> list[tuple[str, list[str]]]:
    """Each COPY of a Dockerfile that takes from the build context: its stage, and its sources."""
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
    """A base that held a file its name doesn't hash would be stale under a name that says it is not."""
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


# ---------------------------------------------------------------------------------------------------------- their names
@pytest.fixture
def copy(tmp_path, monkeypatch):
    """What the bases' names hash, to change."""
    for path in {f"docker/{n}.Dockerfile" for n in images.INPUTS} | {i for inputs in images.INPUTS.values() for i in inputs
                                                                      if i not in images.UNHASHED}:
        to = tmp_path / path
        to.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (REPO / path).is_dir() else shutil.copy)(
            REPO / path, to, **({"dirs_exist_ok": True} if (REPO / path).is_dir() else {}))
    monkeypatch.setattr(images, "REPO", tmp_path)
    monkeypatch.setattr(images, "_cache_pins", lambda: {"firmware": {"opencr-firmware": "k1"}})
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
    assert changed(first) == {"turtlebot3"}
    second = keys()
    (copy / "rtb" / "hosts" / "realtime" / "rtdev.c").write_text("/* the device layer, changed */\n", encoding="utf-8")
    assert changed(second) == {*images.ROBOTS, "agent"}  # compiled in each robot's base, and the agent has four robots' packages
    third = keys()
    monkeypatch.setattr(images, "_cache_pins", lambda: {"firmware": {"opencr-firmware": "k2"}})  # a firmware's new key
    assert changed(third) == {"world", "render"}
    fourth = keys()
    with (copy / "docker" / "render.Dockerfile").open("a") as f:
        f.write("# changed\n")
    assert changed(fourth) == {"render"}
    (copy / "uv.lock").unlink()  # a copy of RTB that isn't whole has no name for what it can't build
    for name in ("world", "render"):
        with pytest.raises(FileNotFoundError, match="uv.lock is not here"):
            images.base_key(name)
    assert images.base_key("agent")


# --------------------------------------------------------------------------------------------------- when they are made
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
    images.ensure("world")
    theirs = f"rtb-world{images.TAG}:{'c' * 20}"
    docker.have[theirs] = {images.CHECKOUT: "/another/checkout", images.ON: images.base_ref("world")}
    on_tree(monkeypatch, "b" * 20)
    images.ensure("world")
    assert theirs in docker.have and f"rtb-world{images.TAG}:{'b' * 20}" in docker.have
    assert f"rtb-world{images.TAG}:{'a' * 20}" not in docker.have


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
    images.ensure("render")  # no registry configured: built here, on the world's base
    render = next(args for args in docker.said if args[0] == "build" and args[args.index("-f") + 1].endswith("render.Dockerfile"))
    assert f"world=docker-image://{world}" in render


def test_a_build_that_failed_is_remembered_whatever_stopped_it(docker, monkeypatch):
    """Each later trial of the process is told why, and builds nothing."""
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


def test_a_dark_robot_is_built_and_set_up_by_name_and_no_other_setup_has_it(monkeypatch):
    """A robot being added is recorded before any case names it. Its move into `KITS` renames no base."""
    built = {r: needs.firmware_builds([r]) for r in KITS}
    pins, key = images._cache_pins(), images.base_key("world")
    for dark in ("b601", "turtlebot3"):  # one with a model and an image of its own, and one with firmware
        with monkeypatch.context() as m:
            m.setattr(robots, "KITS", tuple(k for k in KITS if k != dark))
            m.setattr(robots, "DARK", (dark,))
            assert dark in needs.in_world() and images._cache_pins() == pins and images.base_key("world") == key
            assert needs.robots([dark]) == (dark,) and needs.firmware_builds([dark]) == built[dark]
            assert dark not in needs.robots()
            assert "b601" in needs.images(["b601"]) and ("b601" in needs.images()) == (dark != "b601")


# ----------------------------------------------------------------------------------------------------- setup and doctor
def test_setup_materializes_verified_worktree_models_for_offline_workers(tmp_path, monkeypatch):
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


def test_a_worktree_finds_the_models_of_the_main_checkout(tmp_path):
    main, tree = tmp_path / "main", tmp_path / "tree"
    git, models = main / ".git/worktrees/tree", Path("assets/cache/arm/15a080e")
    for folder in (git, main / models, tree):
        folder.mkdir(parents=True)
    (git / "commondir").write_text("../..\n")
    (tree / ".git").write_text(f"gitdir: {git}\n")
    assert cachefile._worktree_shared_cache(tree / models).samefile(main / models)


def fake(name: str, there: bool, arch: str | None = None) -> artifacts.Artifact:
    return artifacts.Artifact(name, Path("/nowhere") / name, lambda: there, "its build", lambda: None, arch)


def test_one_robots_setup_gets_only_its_own_needs(monkeypatch, tmp_path):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    for var in ("RTB_REGISTRY", "RTB_ARTIFACTS", "RTB_BUILD"):
        monkeypatch.delenv(var, raising=False)

    def named(*args, **kwargs) -> list[str]:
        return [step.name for step in setup.steps(*args, **kwargs)]

    tools = {"the worlds' models and textures"}
    old = named()  # nothing to fetch from: the whole of the path there was before
    assert tools <= set(old) and [n for n in old if n.endswith(" image")] == [f"the {n} image" for n in (*images.SEAL, *images.ROBOTS)]
    monkeypatch.setenv("RTB_REGISTRY", "registry.test:5000")
    monkeypatch.setenv("RTB_ARTIFACTS", str(tmp_path / "artifacts"))
    one = named(["holybro_x500"])
    assert tools <= set(one) and "the firmware" not in one
    assert [n for n in one if n.endswith(" image")] == ["the world image", "the render image", "the agent image", "the proxy image"]
    assert "the firmware" in named(["turtlebot3"]) and "the lekiwi image" in named(["lekiwi"])
    assert setup.setup_disk_gb(["holybro_x500"]) < setup.setup_disk_gb()
    assert setup.setup_disk_gb(build=True) - setup.setup_disk_gb() >= setup.BUILD_STAGES_GB  # a pull keeps no build stages


@pytest.mark.host  # the run is a stand-in
@pytest.mark.parametrize("robot, says, asks", [
    ("holybro_x500", {"clock": {"mode": "realtime", "max_lag_s": 0.023, "lag_line_s": 0.15, "lag_flagged": False}},
     "realtime"),
    ("unitree_g1", {"plant": {"gate": {"worst": {"lag_ms": 23}}}}, "do-nothing")])
def test_the_doctor_times_a_robot_by_a_real_run_on_the_real_clock(monkeypatch, robot, says, asks):
    """One with no reference run is timed as it stands."""
    calls = []
    monkeypatch.setattr(lane, "call", lambda name, fn, args: calls.append((name, args)) or says)
    line = doctor.robot_holds(robot)
    assert line.state == "pass" and re.search(r"23(\.0)? ms", line.text), line
    ((name, args),) = calls
    assert name == robot and asks in args, args
    for says in ({"clock": {"mode": "fast"}}, {"clock": {"mode": "realtime", "lag_line_s": 0.15}}):
        assert doctor.robot_holds("holybro_x500").state == "fail"
    monkeypatch.setattr(pairs, "first_for", lambda name: None)
    assert doctor.robot_holds("unitree_g1").state == "warn"


def test_the_doctor_judges_a_machine_by_what_its_robots_runs_need(monkeypatch, tmp_path):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.delenv("RTB_REGISTRY", raising=False)
    monkeypatch.setattr(needs, "missing_models", lambda robots=None: [])
    monkeypatch.setattr(artifacts, "firmware", lambda robots=None: (
        [fake("opencr-firmware/k", False)] if "turtlebot3" in needs.robots(robots) else []))
    monkeypatch.setattr(doctor, "missing_assets", list)
    built = {images.base_ref(n) for n in images.SEAL} | {images.ref("world")}  # one robot's setup, and one layer built

    assert [line.state for line in doctor.images(built, ["holybro_x500"])] == ["pass"]
    assert "3 without this tree's layer yet" in doctor.images(built, ["holybro_x500"])[0].text
    assert [line.state for line in doctor.files(["holybro_x500"])] == ["pass", "pass"]
    lacking = doctor.ready(built, [*KITS, "holybro_x500"])
    assert lacking["holybro_x500"] == [] and lacking["lekiwi"] == ["the lekiwi image"]
    assert lacking["turtlebot3"] == ["the turtlebot3 image", "its firmware"]
    said = doctor.verdict({name: lacking[name] for name in ("holybro_x500", "lekiwi", "turtlebot3")}, 0)
    assert said.startswith("Ready to run: holybro_x500. Not yet: ")
    assert said.endswith(": run `rtb setup --robot lekiwi --robot turtlebot3`.")
    assert doctor.verdict({"holybro_x500": []}, 0) == "Ready to run: holybro_x500."
    assert doctor.verdict(lacking, 2).startswith("Not ready to run: 2 of the failures above stop every robot")

    (every, *_) = doctor.images(built)  # asked about every robot: the robots' own computers are not here
    assert every.state == "fail" and f"{len(images.ROBOTS)} of {len(images.ROBOTS) + 4} images not here" in every.text
    assert "run `rtb setup`, which builds them" in every.fix
    monkeypatch.setenv("RTB_REGISTRY", "registry.test:5000")
    assert "run `rtb setup --robot lekiwi`, which pulls them from registry.test:5000" in doctor.images(
        built, ["lekiwi"])[0].fix

    monkeypatch.setattr(doctor, "missing_assets", lambda: ["plaster_grey_04"])
    models = doctor.files(["holybro_x500"])[-1]
    assert models.state == "fail" and "plaster_grey_04" in models.text
    assert models.fix == "run `rtb setup --robot holybro_x500`"

    room = SimpleNamespace(free=setup.setup_disk_gb(["holybro_x500"]) * 2**30)  # enough for one robot, not for all
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda path: room)
    assert {line.state for line in doctor.disk(None, images_built=False, robots=["holybro_x500"])} == {"pass"}
    assert {line.state for line in doctor.disk(None, images_built=False)} == {"fail"}

    small = {"NCPU": 4, "MemTotal": 8 * 2**30}  # enough for the X500, which has no stack
    assert [line.state for line in doctor.sized(small, ["holybro_x500"])] == ["pass", "pass"]
    for asked in (["lekiwi"], ["holybro_x500", "lekiwi"], None):
        assert [line.state for line in doctor.sized(small, asked)] == ["fail", "fail"], asked
    assert doctor.sdks(["lekiwi"]) == []  # no client library of LeKiwi's runs here: the X500's is no lack
    assert not (tmp_path / "assets").exists()  # it only looked


def test_the_doctor_counts_each_robots_trials_as_the_keeper_does_and_says_from_how_many(keeper_here, monkeypatch, tmp_path):
    """How many of each robot's first case would start now, from how many measured trials that is known, and why not one
    more."""
    monkeypatch.setattr(gpus, "_FOUND", [gpus.Gpu(0, "nvidia", "a stand-in GPU", "nvidia", (), 16.0, smi=0)])

    def kiwi(robots: list[str]) -> list[str]:
        (row,) = [row for row in doctor.trials(robots) if row.startswith("lekiwi")]
        return row.split(maxsplit=3)

    assert kiwi(["lekiwi", "holybro_x500"])[1:3] == ["2", "0"]
    assert "measured use may fill 50% of the CPUs" in doctor.trials(["lekiwi"])[-1]
    ask = seal.Trial(pairs.first_for("lekiwi"), 0, tmp_path, robot="lekiwi").ask()
    keeper_here.kinds.add(ask.kind, Use(world_cpus=0.5, robot_cpus=0.2, memory_gb=2.0, draw_s=.02))
    _, now, measured, why = kiwi(["lekiwi"])
    assert int(now) > 2 and measured == "1" and "CPU" in why
    monkeypatch.setattr(client, "holds", lambda ask: {"count": 0, "trials": 1, "never": "it needs 64 CPUs", "why": "no room"})
    assert kiwi(["lekiwi"])[1:] == ["0", "1", "it needs 64 CPUs"]


def test_the_doctor_gives_its_verdict_where_the_keeper_cant_be_asked(monkeypatch, capsys):
    """On a fresh clone this tree's images aren't built, and the keeper, which runs in one, is not started for the
    asking. Nor does one that gives no answer stop the doctor."""
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: "")
    for section in ("machine", "sized", "disk", "docker", "in_docker", "gpu", "gpu_in_container", "python", "sdks",
                    "files"):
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
    doctor.run_doctor(timing=True, robots=["lekiwi", "holybro_x500"])
    assert sorted(timed) == ["holybro_x500", "lekiwi"]
    assert capsys.readouterr().out.count("not known: this machine's keeper did not answer") == 1


def test_every_robot_the_shipped_suites_play_is_set_up_without_being_named():
    from rtb.core.pairs import missions

    played = {robot for _, robots in missions() for robot in robots}
    assert played and played <= set(needs.robots())
