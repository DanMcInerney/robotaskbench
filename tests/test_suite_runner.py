"""`rtb dev test` (rtb/testing/suite.py): which tests each part holds, and how many workers it has. And that the docs name
no test that is gone."""

import json
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest
from _pytest.mark.expression import Expression

from rtb.exits import Refused
from rtb.testing import suite

TESTS = Path(__file__).resolve().parent


def test_each_test_is_in_one_part_and_a_manual_one_in_no_level_but_its_own():
    marks = ("clock", "stack", "manual", "live")
    for has in product((False, True), repeat=len(marks)):
        its = {mark for mark, on in zip(marks, has) if on}
        parts = [name for name, text in suite.PARTS.items() if Expression.compile(text).evaluate(lambda m: m in its)]
        assert len(parts) == (0 if "live" in its else 1), (its, parts)
        assert ("manual" in its) == (parts == ["manual"]) or "live" in its, (its, parts)
    assert "manual" not in suite.LEVELS["quick"] + suite.LEVELS["full"] and suite.LEVELS["manual"] == ("manual",)


def test_the_suite_counts_the_cpus_it_may_use_not_the_machines(monkeypatch):
    """A machine of 20 CPUs whose process is held to 16 of them, as under `taskset` or a job scheduler."""
    from rtb.hosts import machine
    from rtb.hosts.machine import linux

    held = json.loads((TESTS / "fixtures" / "hosts" / "spark.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(machine, "host", lambda: linux.of(linux.Captured(held)))
    assert suite.usable_cpus() == 16 and suite.default_workers() <= 14


# A machine of the suite's: its tree and two places, then each test it is handed ends. Those with `bad` in the name fail,
# only beside others if it ends in "?". With "lost" there, the machine goes at its first test
MACHINE = """
import json, pathlib, sys
tree, bad, handed = sys.argv[1:]
print(json.dumps({"tree": tree, "places": 2}), flush=True)
for test in map(str.strip, sys.stdin):
    if bad == "lost":
        sys.exit()
    with open(handed, "a") as f:
        f.write(test + "\\n")
    again = pathlib.Path(handed).read_text().splitlines().count(test) > 1
    how = "FAILED" if bad.rstrip("?") in test and not (again and bad.endswith("?")) else "passed"
    print(json.dumps({"test": test, "how": how, "why": "its reason", "seconds": 1.0}), flush=True)
"""


def test_tests_that_boot_containers_are_dealt_over_the_machines_and_fail_the_level_by_what_they_do_alone(
        monkeypatch, tmp_path, capsys):
    """Every test once and to every machine, then each that failed again; and never on a machine with other code."""
    from rtb.core.provenance import tree_fingerprint

    trees = {}
    monkeypatch.setitem(suite.PARTS, "stacks", "not (stack or manual or live)")  # tests of this file, for some to deal
    monkeypatch.setitem(suite.LEVELS, "dealt", ("stacks",))
    monkeypatch.setattr(suite, "SECONDS", tmp_path / "seconds.json")
    monkeypatch.setattr(suite, "docker_cli", type("Docker", (), {"docker_ready": staticmethod(lambda: True)}))

    def dealt(bad="none", **more) -> tuple[int, dict[str, list[str]], str]:
        handed = tmp_path / "handed"
        handed.unlink(missing_ok=True)
        monkeypatch.setattr(suite, "_at", lambda host: subprocess.Popen(
            [sys.executable, "-c", MACHINE, trees.get(host.name, tree_fingerprint()), bad, str(handed)], text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE))
        code = suite.run("dealt", keyword="test_suite_runner", on=["here", "far:rtb"], **more)
        said = capsys.readouterr().out
        return code, {host: re.findall(rf"^\w+ +1 s  {host}  \S+::(\w+)", said, re.M) for host in ("here", "far")}, said

    mine = re.findall(r"^def (test_\w+)", Path(__file__).read_text(encoding="utf-8"), re.M)
    (cpus,) = [name for name in mine if "cpus" in name]
    code, ran, said = dealt("cpus")
    assert sorted(ran["here"] + ran["far"]) == sorted([*mine, cpus]) and all(ran.values()), said
    assert code == 1 and "1 failed" in said and "its reason" in said, said
    code, ran, said = dealt("cpus?")
    assert code == 0 and sorted(ran["here"] + ran["far"]) == sorted([*mine, cpus]) and "FAILED    1 s" in said, said
    code, ran, said = dealt("test_", workers=1)
    assert code == 1 and len(mine) < len(ran["here"] + ran["far"]) <= len(mine) + 2, said  # the first to fail alone settles it
    code, ran, said = dealt("test_", keep_going=True)
    assert code == 1 and len(ran["here"] + ran["far"]) == 2 * len(mine), said
    code, ran, said = dealt("lost")
    assert code == 1 and not any(ran.values()) and "0 failed" in said, said
    trees["far"] = "another"
    with pytest.raises(Refused, match="host far doesn't hold this code"):
        dealt()


def test_every_test_the_docs_name_is_there():
    there = {p.stem for p in TESTS.glob("*.py")}
    for path in TESTS.glob("test_*.py"):
        there |= set(re.findall(r"^\s*def (test_\w+)", path.read_text(encoding="utf-8"), re.M))
    for doc in ("README.md", "AGENTS.md", *(f"docs/{p.name}" for p in (TESTS.parent / "docs").glob("*.md"))):
        gone = set(re.findall(r"\b(test_\w+)", (TESTS.parent / doc).read_text(encoding="utf-8"))) - there
        assert not gone, (doc, gone)
