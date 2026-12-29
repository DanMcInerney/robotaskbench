"""What holds RTB's source together, read from its text: imports go down the layers, no file names one person's
machines, and every setting that the code reads is in the docs' table."""

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Low to high. A module imports from its own layer and those below, a function's imports among them. `core` is the
# module alone, `core/` everything in the folder that no other line names. What must be reached from below is reached by
# its name: a robot's code through rtb/robots, a plant through rtb/engines.py.
LAYERS = {
    "words and files": "exits moves core.root core.paths core.yamlfile core.cachefile core.angles core.rng core.png "
                       "core.ground core.materials core.world core.stations core.footprints render.pixels mujoco.assets record "
                       "kits.picture_ring kits.ros_camera_feed",  # these two run in a robot's own computer, alone
    "the machine": "hosts/",
    "places and things": "places/ objects/",
    "which robots there are": "robots robots.manifest robots.traits robots.importer kits.sheet",
    "a case, its rules and its run": "core/ actors/ engines kits.wire kits.pilot record.inputs record.poses "
                                     "record.senses record.capture",
    "images": "install.images install.needs install.artifacts",
    "room on the machine": "keeper/ box.share hosts.realtime.canary hosts.realtime.cgsample",
    "pictures": "render/",
    "physics": "mujoco/ fake/",
    "what robots are made of": "kits/ bridges/ hosts.realtime/",
    "robots": "robots/",
    "a trial": "box/ trial/",
    "setup": "install/",
    "many trials, and reading them": "bench/ share record/",
    "people": "author/ testing/ validate/ examples/ commands dev __main__",
}


def imports(path: Path):
    """(module, names) for every import in a source file, anywhere in it but under `if TYPE_CHECKING`, with relative
    imports made absolute."""
    parts = path.relative_to(ROOT).with_suffix("").parts
    package = list(parts[:-1])  # the package a relative import counts from (an __init__'s own is its folder)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hints = {id(n) for i in ast.walk(tree) if isinstance(i, ast.If) and ast.unparse(i.test) == "TYPE_CHECKING"
             for n in ast.walk(i)}
    for node in ast.walk(tree):
        if id(node) in hints:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, ()
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - (node.level - 1)] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            yield module, tuple(a.name for a in node.names)


def sources(*folders: str):
    return sorted(p for folder in folders for p in (ROOT / folder).rglob("*.py"))


def layer_of(module: str) -> int:
    """The number of the line of LAYERS that names `module` most closely."""
    named = {name: n for n, names in enumerate(LAYERS.values()) for name in names.split()}
    module = module.removeprefix("rtb").lstrip(".")
    folders = [".".join(module.split(".")[:k]) + "/" for k in range(module.count(".") + 1, 0, -1)]
    found = [named[name] for name in (module, *folders) if name in named]
    assert found or not module, f"rtb.{module} is in no layer: give it one in LAYERS"
    return found[0] if found else 0


def exists(module: str) -> bool:
    path = ROOT / Path(*module.split("."))
    return path.is_dir() or path.with_suffix(".py").is_file()


def test_imports_go_one_way():
    names, wrong = list(LAYERS), []
    for path in sources("rtb"):
        parts = path.relative_to(ROOT).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        here = layer_of(module)
        for base, imported in imports(path):
            if base.split(".")[0] != "rtb":
                continue
            for target in {f"{base}.{n}" if exists(f"{base}.{n}") else base for n in imported} or {base}:
                if layer_of(target) > here:
                    wrong.append(f"{module} ({names[here]}) imports {target} ({names[layer_of(target)]})")
    assert not wrong, "these imports point up:\n" + "\n".join(sorted(wrong))


# Home directories, private hostnames and private repositories. A measurement names a class of machine ("DGX Spark").
PRIVATE = re.compile(
    r"/(?:Users)/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+|\.ts\.net\b|"
    r"\brobotaskbench-dev\b|\bDan's (?:laptop|machines?|checkout)\b"
)
UPSTREAM = "third_party/"  # snapshots, kept as upstream has them


def test_nothing_a_person_reads_of_rtb_names_one_persons_machines():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode != 0:
        pytest.skip("no git here to list the tracked files")
    found = []
    for name in listed.stdout.split("\n"):
        if not name or name.startswith(UPSTREAM) or name == "tests/test_boundaries.py":
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found += [f"{name}:{n}: {line.strip()[:100]}" for n, line in enumerate(text.splitlines(), 1)
                  if PRIVATE.search(line)]
    assert not found, "these lines leak personal paths, private hosts, or dev repo URLs:\n" + "\n".join(found)


# What RTB tells its own processes and containers, and two C names of the firmware's.
NOT_SETTINGS = {
    "RTB_ASKING_FOR", "RTB_CAMERA_GPU", "RTB_CUT_IF", "RTB_HOLD", "RTB_MACHINE", "RTB_RENDER", "RTB_STACK", "RTB_TASKS",
    "RTB_TREE", "RTB_LENS_FOVY_DEG", "RTB_PICTURES", "RTB_TEST_REPORT",
    "RTB_TICK_NS", "RTB_TRANSPORT_STOP",
}


def test_every_setting_the_code_reads_is_in_the_settings_table():
    """docs/reference.md's "Settings": there a person finds every environment variable that changes what RTB does."""
    page = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    settings = page[page.index("## Settings"):]
    named = {name for path in sources("rtb") for name in re.findall(r"\bRTB_[A-Z0-9_]+\b", path.read_text("utf-8"))}
    unsaid = sorted(name for name in named - NOT_SETTINGS if f"`{name}" not in settings)
    assert not unsaid, f"docs/reference.md's Settings table lacks {unsaid}: add a row, or name it in NOT_SETTINGS"
    gone = sorted(NOT_SETTINGS - named)
    assert not gone, f"{gone} are in no source now: take them out of NOT_SETTINGS"

