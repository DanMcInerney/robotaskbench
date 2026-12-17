"""Which stack tests a change can break: `rtb dev test --merge` runs only those beside the quick level (rtb/testing/suite.py),
and tests/conftest.py selects them.

A stack test boots a robot's stack on the real-time host or seals a run in Docker, as it declares itself
(rtb/testing/resources.py): the suite's slowest by far. The rest is the quick level. The
change is every file that differs from where the branch left main (their merge base), untracked files included, and
each file reaches, conservatively:
- no stack test if it is notes: Markdown, research/ and spikes/ (no code imports either), LICENSE, NOTICE, and the
  suite's committed timings (tests/durations.json, which orders the tests and deals the lanes, and decides no verdict);
- a test file reaches its own stack tests and those of every test file that imports it (no test is called into by
  name from elsewhere);
- the stack tests of the robots a file's path names (rtb/robots/turtlebot3/wire.py, docker/pupper/,
  firmware/opencr/, tests/baselines/h1-go__lekiwi.json);
- every stack test, for any other file: shared code (rtb/core, rtb/hosts, rtb/trial, a sensor's model such as
  rtb/kits/dynamixel.py, the world image, conftest.py, the lock file) can break any of them.
A stack test's robots are those it declares (rtb/testing/resources.py). With no merge base to read, every stack test
runs. A `manual` test is never reached: only `rtb dev test --manual`
runs it (rtb/testing/suite.py).
What this misses (a robot's file that only another robot's test reaches) is `rtb dev test --full`'s to catch, before a
release or a paid run.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass

from ..core.world import REPO
from .resources import Resources

BASES = ("origin/main", "main")  # where a branch left the trunk, the first git knows (a local main may lag)
NOTES = ("research/", "spikes/")
NOTE_FILES = {"LICENSE", "NOTICE", "tests/durations.json"}
# Words for a robot beside its kit's name: its board, its SDK and its link, which name no other
ALIASES = {"burger": "turtlebot3", "opencr": "turtlebot3", "cflib": "crazyflie", "crtp": "crazyflie"}


def robots_named(text: str) -> set[str]:
    """The robots a path names, by its words (an `s` after a name too: "crazyflies", "lekiwis")."""
    from ..kits import DARK, KITS

    out = set()
    for word in re.split(r"[^a-z0-9]+", text.lower()):
        for w in (word, word[:-1] if word.endswith("s") else ""):
            if w in KITS or w in DARK:
                out.add(w)
            elif w in ALIASES:
                out.add(ALIASES[w])
    return out


def _git(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=True).stdout
    return [n.decode("utf-8") for n in out.split(b"\0") if n]


def changed() -> tuple[str | None, list[str]]:
    """(the base, the files the working tree changes against its merge base with it, untracked ones included); the base
    is None when git knows none of BASES."""
    for base in BASES:
        try:
            since = _git("merge-base", "HEAD", base)[0].strip()
        except (subprocess.CalledProcessError, IndexError, OSError):
            continue
        files = _git("diff", "--name-only", "--no-renames", "-z", since) + _git("ls-files", "--others",
                                                                               "--exclude-standard", "-z")
        return base, sorted(set(files))
    return None, []


def _importers(test_file: str) -> set[str]:
    """The test files that import tests/`test_file` (a helper one test file keeps for another)."""
    stem = re.escape(test_file.removesuffix(".py"))
    pattern = re.compile(rf"^\s*(from\s+(tests\.)?{stem}\s+import|import\s+(tests\.)?{stem}\b)", re.M)
    return {p.name for p in (REPO / "tests").glob("test_*.py") if pattern.search(p.read_text(encoding="utf-8"))}


def reach(base: str | None, files: list[str]) -> dict:
    """What `files` reach (the module's text): `all` stack tests, or those of `robots` and of the test `files` named;
    `why` says it in a line."""
    if base is None:
        return {"all": True, "robots": [], "files": [], "why": f"no merge base with {' or '.join(BASES)}"}
    robots, tests, shared = set(), set(), []
    for path in files:
        name = path.rsplit("/", 1)[-1]
        if path.endswith(".md") or path.startswith(NOTES) or path in NOTE_FILES:
            continue
        if re.fullmatch(r"tests/test_\w+\.py", path):
            tests |= {name} | _importers(name)
        elif named := robots_named(path):
            robots |= named
        else:
            shared.append(path)
    if shared:
        more = f" and {len(shared) - 1} more files" if len(shared) > 1 else ""
        return {"all": True, "robots": [], "files": [], "why": f"{shared[0]}{more} reach every robot"}
    said = [f"the stack tests of {', '.join(sorted(robots))}"] if robots else []
    said += [f"the stack tests of {', '.join(sorted(tests))}"] if tests else []
    return {"all": False, "robots": sorted(robots), "files": sorted(tests),
            "why": "; ".join(said) or f"{len(files)} changed files reach no stack test"}


def none(reached: dict) -> bool:
    return not (reached["all"] or reached["robots"] or reached["files"])


@dataclass(frozen=True)
class Every:
    """RTB_TEST_SELECT unset: every test (plain pytest, or a test named by its node id)."""

    text = ""


@dataclass(frozen=True)
class Quick:
    """`quick`: every test that boots no stack."""

    text = "quick"


@dataclass(frozen=True)
class Stacks:
    """`stacks`: every stack test."""

    text = "stacks"


@dataclass(frozen=True)
class Reached:
    """`stacks:` and a `reach` record: the stack tests it reaches."""

    reached: dict

    @property
    def text(self) -> str:
        return "stacks:" + json.dumps(self.reached)


@dataclass(frozen=True)
class Manual:
    """`manual`: every manual test and nothing else."""

    text = "manual"


Select = Every | Quick | Stacks | Reached | Manual


def select(text: str | None) -> Select:
    """The part of the suite a pytest run holds, from RTB_TEST_SELECT's text (`Select`'s `text`, which `rtb dev test` sets for
    each pytest process: rtb/testing/suite.py), read once per run by tests/conftest.py."""
    match text:
        case None | "":
            return Every()
        case "quick":
            return Quick()
        case "stacks":
            return Stacks()
        case "manual":
            return Manual()
        case _ if text.startswith("stacks:"):
            return Reached(json.loads(text.removeprefix("stacks:")))
    raise ValueError(f"RTB_TEST_SELECT is unset, quick, stacks, stacks:<a reach record> or manual, not {text!r}")


def keeps(part: Select, needs: Resources, manual: bool, nodeid: str) -> bool:
    """Whether a pytest run of the suite's `part` holds a test, by what it declares it needs (rtb/testing/resources.py)
    and whether it is `manual` (tests/conftest.py's marker): a manual test only `Every` and `Manual` hold, and `Manual`
    nothing else."""
    match part:
        case Every():
            return True
        case Manual():
            return manual
        case _ if manual:
            return False
        case Quick():
            return not needs.stack
        case Stacks():
            return needs.stack
        case Reached(reached):
            file = nodeid.split("::")[0].rsplit("/", 1)[-1]
            return needs.stack and (reached["all"] or file in reached["files"]
                                    or not needs.robots.isdisjoint(reached["robots"]))
