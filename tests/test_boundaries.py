"""Two boundaries, read from the source (nothing imported, no episode):

- rtb/core, rtb/robots, rtb/actors and rtb/fake never import an engine (MuJoCo, Blender) or its package, so anything
  that imports them works without one.
- rtb/hosts, rtb/install and rtb/keeper never import rtb/bench, the run, the layer above them: what both
  layers use (Docker's commands, the sweep, the disk's watcher, a teardown's signals) is under rtb/hosts. Nor does a
  function in them, which would be the same cycle out of sight.

And one of words: nothing a person reads of RTB names one person's machines (`PRIVATE`).
"""

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_PACKAGES = ("mujoco", "bpy", "rtb.mujoco", "rtb.blender")
NEUTRAL = ("rtb/core", "rtb/actors", "rtb/fake")

pytestmark = pytest.mark.contract


def imports(path: Path):
    """(module, names) for every import in a source file, anywhere in it, with relative imports made absolute."""
    parts = path.relative_to(ROOT).with_suffix("").parts
    package = list(parts[:-1])  # the package a relative import counts from (an __init__'s own is its folder)
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, ()
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - (node.level - 1)] if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            yield module, tuple(a.name for a in node.names)


def sources(*folders: str):
    return sorted(p for folder in folders for p in (ROOT / folder).rglob("*.py"))


def test_the_engine_free_packages_import_no_engine():
    # a kit module that imports MuJoCo is an engine module too (the kits' pilot and sheet are not)
    kits = tuple(".".join(p.relative_to(ROOT).with_suffix("").parts) for p in sources("rtb/kits", "rtb/robots")
                 if any(m == "mujoco" for m, _ in imports(p)))
    assert kits
    for path in sources(*NEUTRAL):
        for module, names in imports(path):
            for target in (module, *(f"{module}.{n}" for n in names)):
                assert not any(target == e or target.startswith(e + ".") for e in ENGINE_PACKAGES + kits), (
                    f"{path.relative_to(ROOT)} imports {target}: the engine-free core must not reach an engine")


def test_the_hosts_the_install_and_the_keeper_import_nothing_from_the_run():
    """A run (rtb/bench) is built on them, never they on it: until 1 December 2026 the rule was of rtb/live, the run's
    package then."""
    found = [f"{path.relative_to(ROOT)} imports {target}" for path in sources("rtb/hosts", "rtb/install", "rtb/keeper")
             for module, names in imports(path) for target in (module, *(f"{module}.{n}" for n in names))
             if target == "rtb.bench" or target.startswith("rtb.bench.")]
    assert not found, found


# Guard against leaking personal machines, home directories, private hostnames, or dev-repo URLs into tracked files.
# Hardware benchmarks name generic hardware classes ("a 20-CPU ARM64 host", "DGX Spark") rather than personal hostnames.
PRIVATE = re.compile(
    r"/(?:Users)/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+|\.ts\.net\b|"
    r"/home/(?!(?:a|b|c|pi|agent|lerobot|rebot)\b)[A-Za-z0-9._-]+|"
    r"\brobotaskbench[-_]dev\b|\b(?!(?:Bitcraze|Docker)\b)[A-Z][a-z]+['’]s (?:laptop|machines?|checkout)\b"
)
# Third-party upstream snapshots are kept byte-identical to upstream.
RECORDS = ("research/", "spikes/", "third_party/")


def test_nothing_a_person_reads_of_rtb_names_one_persons_machines():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode != 0:
        pytest.skip("no git here to list the tracked files")
    found = []
    for name in listed.stdout.split("\n"):
        if not name or name.startswith(RECORDS) or name == "tests/test_boundaries.py":
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found += [f"{name}:{n}: {line.strip()[:100]}" for n, line in enumerate(text.splitlines(), 1)
                  if PRIVATE.search(line)]
    assert not found, "these lines leak personal paths, private hosts, or dev repo URLs:\n" + "\n".join(found)


# Names in the sources that are no setting of a person's: what RTB tells its own processes and containers, the
# suite's own, and C macros of the firmware's that a Python comment cites.
NOT_SETTINGS = {
    "RTB_ASKING_FOR", "RTB_CAMERA_GPU", "RTB_CUT_IF", "RTB_HOLD", "RTB_LINKS", "RTB_MACHINE", "RTB_RECORD_CRTP",
    "RTB_RENDER", "RTB_STACK", "RTB_TASKS", "RTB_TREE",  # parent to child
    "RTB_EPISODE_CACHE", "RTB_EPISODE_CACHE_MODE", "RTB_EPISODE_CACHE_STATS", "RTB_EPISODE_RUN", "RTB_TEST_REPORT",
    "RTB_TEST_SELECT",  # `rtb dev test`'s own, to its pytest
    "RTB_RESULT",  # a Blender script's mark in its output
    "RTB_EXIT_CODE", "RTB_EXIT_STOPPED", "RTB_GO_STOP", "RTB_TICK_NS", "RTB_TIM_", "RTB_TRANSPORT_STOP",
    "RTB_VL53_NO_TARGET", "RTB_VL53_VALID"}  # the firmware's C names


def test_every_setting_the_code_reads_is_in_the_readmes_table():
    """A person can find every environment variable that changes what RTB does: each `RTB_` name in the sources is
    in README's "Settings", or is one RTB sets for itself (`NOT_SETTINGS`). Until 30 November 2026 ten of them were
    named in a docstring alone, the memory margin and the busy line could not be set at all, and nothing listed
    them."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    settings = readme[readme.index("## Settings"):readme.index("## More")]
    named = {name for path in sources("rtb") for name in re.findall(r"\bRTB_[A-Z0-9_]+\b", path.read_text("utf-8"))}
    unsaid = sorted(name for name in named - NOT_SETTINGS if f"`{name}" not in settings)
    assert not unsaid, f"README's Settings table lacks {unsaid}: add a row, or name it in NOT_SETTINGS with why"
    gone = sorted(NOT_SETTINGS - named)
    assert not gone, f"{gone} are in no source now: take them out of NOT_SETTINGS"

