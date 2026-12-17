"""The suite's own machinery (rtb/testing/suite.py's levels, rtb/testing/resources.py, rtb/testing/reach.py,
rtb/testing/durations.py, episode_cache's per-run store): the workers leave a stack room, a test that
declares no stack is given none, `--merge` runs the stack tests its change reaches, an episode is simulated once per run
and never taken from an earlier one, the order comes from the previous run's durations, with a stable fallback, and the
lanes from the committed ones."""

import json
import os
import re
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco")

from rtb.core.agents import Reference  # noqa: E402
from rtb.core.runner import run_episode  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402
from rtb.testing import durations, reach, resources, suite  # noqa: E402
from rtb.core import episode_cache as ec  # noqa: E402
from rtb.hosts.realtime import lane  # noqa: E402
from rtb.testing.baselines import case_for  # noqa: E402

pytestmark = pytest.mark.contract
CASE = Path(__file__).resolve().parents[1] / "cases" / "h1-go.yaml"


@pytest.fixture
def refresh(tmp_path, monkeypatch):
    """The environment `rtb dev test --full` gives its workers: a cache, refresh mode, and this run's own store."""
    monkeypatch.setenv("RTB_EPISODE_CACHE", str(tmp_path / "episodes"))
    monkeypatch.setenv("RTB_EPISODE_CACHE_MODE", "refresh")
    monkeypatch.setenv("RTB_EPISODE_RUN", str(tmp_path / "run-1"))
    for k in ec._stats:
        monkeypatch.setitem(ec._stats, k, 0)
    return tmp_path


@pytest.mark.parametrize("free, vm_gb, cpus, workers, quick", [
    (31.4, 16.4, 24, 7, 14),  # 8 November by day, Docker's VM grown: 14 workers left the stacks no room, 6 passed
    (35.3, 12.4, 24, 7, 14),  # the same memory, the VM's 4 GB still to come back to it
    (47.0, 16.4, 24, 14, 14),  # a quiet night: the cap
    (47.0, None, 24, 7, 14),  # the VM unread: it may yet take all it took
    (47.0, 16.4, 8, 6, 6),  # a small machine: its CPUs
    (22.0, 16.4, 24, 2, 14),  # room for no worker beside the largest stack: the floor, so the run goes when room appears
    (13.0, 16.4, 24, 2, 9),  # the quick part: as many workers of 1.3 GB as fit
])
def test_the_suites_workers_leave_the_keeper_room_for_its_largest_stack(free, vm_gb, cpus, workers, quick):
    """Workers hold their memory to the run's end, and a stack with no room holds the queue behind it (rtb/testing/suite.py).
    The quick part boots no stack: its workers need only fit. These are Windows' machines, Docker's VM growing."""
    assert suite.workers_for(free, suite.vm_growth_gb(vm_gb), cpus, windows=True) == workers
    assert suite.workers_for(free, 0.0, cpus, stacks=False, windows=True) == quick


@pytest.mark.parametrize("free, cpus, workers, quick", [
    (60.0, 20, 18, 18),  # 22 November 2026: 18 workers took the quick part of a `--full` from 178 s to 122 s
    (60.0, 32, 29, 30),  # no cap of Windows': the CPUs, and beside the largest stack (21.2 GB) the memory
    (25.0, 20, 2, 18),  # room for no worker beside the largest stack: the floor
])
def test_on_linux_the_cpus_and_the_memory_alone_set_the_workers(free, cpus, workers, quick):
    assert suite.workers_for(free, 0.0, cpus, windows=False) == workers
    assert suite.workers_for(free, 0.0, cpus, stacks=False, windows=False) == quick


def test_qualification_requires_overlap_and_reaches_the_requested_load(monkeypatch):
    monkeypatch.delenv("RTB_QUALIFY_WORLDS", raising=False)
    assert suite.qualification_loads() == [2]
    monkeypatch.setenv("RTB_QUALIFY_WORLDS", "5")
    assert suite.qualification_loads() == [2, 4, 5]
    monkeypatch.setenv("RTB_QUALIFY_WORLDS", "1")
    with pytest.raises(ValueError, match="overlap"):
        suite.qualification_loads()


def test_the_suites_workers_can_be_set_and_dont_need_a_memory_reading(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("RTB_TEST_WORKERS", "9")
    assert suite.default_workers() == 9 and suite.default_workers(True, suite.STACK_LANES) == suite.STACK_LANES
    monkeypatch.setenv("RTB_TEST_WORKERS", "5")
    assert suite.default_workers() == 5
    monkeypatch.delenv("RTB_TEST_WORKERS")

    def unread():
        raise OSError("no reading here")

    monkeypatch.setattr(suite.machine, "host", lambda: SimpleNamespace(free_gb=unread))
    monkeypatch.setattr(suite, "usable_cpus", lambda: 8)
    assert suite.default_workers() == 6


def test_the_suite_counts_the_cpus_it_may_use_not_the_machines(monkeypatch):
    """A machine of 20 CPUs whose process is held to 16 of them (the captured host's own scheduler mask, as under
    `taskset` or a job scheduler) has workers for 16. Until 30 November 2026 it had them for 20, and a container given
    4 CPUs of 64 started 62."""
    from rtb.hosts import machine
    from rtb.hosts.machine import linux

    held = json.loads((Path(__file__).resolve().parent / "fixtures" / "hosts" / "spark.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(machine, "host", lambda: linux.of(linux.Captured(held)))
    monkeypatch.setattr(os, "cpu_count", lambda: 20)
    assert suite.usable_cpus() == 16 and suite.most_workers(suite.usable_cpus()) == 14


def test_realtime_workers_have_fast_cpus_apart_from_device_and_bulk_tests(monkeypatch):
    import conftest

    # A restricted mask with two speeds. The fastest CPUs need not have the highest indices.
    available = frozenset(range(3, 23))
    fast = frozenset(range(5, 15))
    monkeypatch.setattr(conftest, "_top_khz", lambda cpu: 3900000 if cpu in fast else 2808000)
    masks = conftest.cpus_apart(available)
    devices, timed, bulk = masks[resources.Lane.LINUX], masks[resources.Lane.REALTIME], masks[None]
    assert len(devices) == (3 if conftest.WIDE else 2) and len(timed) >= conftest.REALTIME_LANES
    assert devices | timed <= fast and devices.isdisjoint(timed)
    assert bulk == available - devices - timed
    assert all(masks[lane] == available for lane in resources.STACKS)

    small = conftest.cpus_apart(frozenset(range(8)))
    assert small[resources.Lane.REALTIME] == small[None] == frozenset(range(6))
    assert all(mask == frozenset(range(4)) for mask in conftest.cpus_apart(frozenset(range(4))).values())


def test_quick_workers_reclaim_cpus_only_after_their_groups_finish(monkeypatch, tmp_path):
    import conftest

    devices, timed, bulk = frozenset({1, 2}), frozenset({3, 4}), frozenset({5, 6})
    monkeypatch.setattr(conftest, "RELEASE", tmp_path)
    monkeypatch.setattr(conftest, "APART", {resources.Lane.LINUX: devices, resources.Lane.REALTIME: timed, None: bulk})
    assert conftest._available(None) == bulk
    assert conftest._available("render") == bulk | timed
    (tmp_path / "linux0").touch()
    for i in range(conftest.REALTIME_LANES):
        assert conftest._available(None) == bulk | devices
        (tmp_path / f"realtime{i}").touch()
    assert conftest._available(None) == bulk | devices | timed


def episode():
    case = case_for(CASE)
    robot = case.robot.model_copy(update={"name": "crazyflie", "options": {"camera": False}})  # on MuJoCo's clock: cached
    case = case.model_copy(update={"limit_s": 0.5, "robot": robot})  # what is cached, not how long it ran
    plant = MujocoPlant()
    try:
        return run_episode(plant, case, 0, Reference())
    finally:
        plant.close()


def test_use_serves_the_cache_and_refresh_simulates_an_episode_once_per_run_never_from_an_earlier_one(refresh,
                                                                                                      monkeypatch):
    """`rtb dev test` (use) stores what it simulates in the cache, serves it from there, and writes no run store. `rtb dev test
    --full` (refresh, a store for its run) simulates it again, though a record of it (planted stale here) is in the
    cache, and the next test that needs it reuses it; with no run store, every episode is simulated."""
    monkeypatch.setenv("RTB_EPISODE_CACHE_MODE", "use")
    first = episode()
    assert episode() == json.loads(json.dumps(first))
    assert ec._stats == {"hits": 1, "reused": 0, "stored": 1, "uncachable": 0} and not (refresh / "run-1").exists()
    for f in (refresh / "episodes").rglob("*.json"):  # an earlier run's record, which refresh never reads
        f.write_text(json.dumps({"result": {"success": "stale"}}), encoding="utf-8")
    monkeypatch.setenv("RTB_EPISODE_CACHE_MODE", "refresh")
    again = episode()
    assert again["success"] != "stale" and episode() == json.loads(json.dumps(again))
    assert ec._stats == {"hits": 1, "reused": 1, "stored": 2, "uncachable": 0}
    monkeypatch.delenv("RTB_EPISODE_RUN")
    episode()
    episode()
    assert ec._stats == {"hits": 1, "reused": 1, "stored": 4, "uncachable": 0}


# ---------------------------------------------------------------- the levels: what `--merge` runs


def test_each_level_runs_its_parts_with_its_episode_cache_and_writes_its_records(tmp_path, monkeypatch):
    """`rtb dev test`'s run (`suite.run`), its pytest runs stood in for: `--full` and `--manual` refresh the episode cache
    and the others use it, and `--full` writes `full.json` beside `last.json`, `--manual` only `manual.json`, the
    others only `last.json`, each its run's record."""
    ran: list[tuple] = []

    def pytest_runs(selects, workers, keyword, cache, keep_going):
        ran.append((tuple(selects), cache))
        return [{"name": name, "passed": True, "counts": {"passed": 1, "skipped": 0}, "seconds": 0.0, "clock": ""}
                for name, _ in selects]

    monkeypatch.setattr(suite, "REPO", tmp_path)
    monkeypatch.setattr(suite, "_pytest", pytest_runs)
    monkeypatch.setattr(suite, "_fingerprint", lambda: None)
    monkeypatch.setattr(suite, "git_commit", lambda: ("0" * 40, False))
    monkeypatch.setattr(suite, "parts_for", lambda level: ([(str(level), str(level))], None))
    for level, cache, records in (("quick", "use", {"last"}), ("full", "refresh", {"last", "full"}),
                                  ("manual", "refresh", {"manual"})):
        out = tmp_path / level
        monkeypatch.setattr(suite, "OUT", out)
        assert suite.run(level) == 0
        assert ran[-1] == (((level, level),), cache), level
        assert {f.stem for f in out.iterdir()} == records, level
        assert all(json.loads(f.read_text())["level"] == level for f in out.iterdir()), level


@pytest.mark.parametrize("part, keyword, passes", [
    (reach.Reached(reach.reach("main", ["rtb/robots/turtlebot3/kit.py"])), None, True),  # its stack tests are manual
    (reach.Reached(reach.reach("main", ["tests/test_placement.py"])), None, True),  # it has none
    (reach.Reached(reach.reach("main", ["rtb/core/runner.py"])), None, False),  # every stack test, and none was there
    (reach.Stacks(), None, False), (reach.Quick(), None, False), (reach.Manual(), None, False),
    (reach.Stacks(), "no_such_test", True),
])
def test_a_part_with_no_test_passes_only_where_the_change_reaches_none_or_k_left_none(tmp_path, monkeypatch,
                                                                                       part, keyword, passes):
    """`rtb dev test --merge` on a change to the TurtleBot3's own files, or to a test file with no stack test, ran its
    stacks part, whose collection held nothing, and failed. Here pytest collects a folder whose one test is `live`, so
    every part holds none and it exits 5. A reach of a robot or a file passes, and the summary says why. Any other
    part fails, since it should hold tests."""
    (tmp_path / "test_paid.py").write_text("import pytest\n\n@pytest.mark.live\ndef test_paid():\n    pass\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers = live: paid\n")
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(suite, "REPO", tmp_path)
    monkeypatch.setattr(suite, "OUT", tmp_path / "out")
    got, rows = suite._phase("stacks", part.text, 0, keyword, dict(os.environ), keep_going=False)
    assert (got["returncode"], got["passed"], rows) == (5, passes, [])
    reached_none = isinstance(part, reach.Reached) and passes
    assert ("note" in got) == reached_none
    assert not reached_none or "no automatic stack test" in got["note"]


def test_a_stack_part_whose_tests_skipped_with_docker_stopped_fails_and_says_why(tmp_path, monkeypatch):
    """A stack test skips where Docker doesn't answer (its fixture's own word), so a stack part could pass with none of
    its tests run: `rtb dev test --merge` did so with Docker stopped, until 2 December 2026. Such a part fails, and
    says why; the same skip with Docker answering stays the test's own word, and fails nothing. A part whose tests ran
    is judged by them, whatever Docker answers after (one that stopped as the part ended failed it until then)."""
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -p conftest\n", encoding="utf-8")
    (tmp_path / "test_kits.py").write_text("import pytest\n\ndef test_boots():\n"
                                           "    pytest.skip('Docker is not running')\n")
    (tmp_path / "out").mkdir()
    monkeypatch.setenv("PYTHONPATH", str(TESTS))  # the plugin that writes the part's rows: this suite's conftest
    monkeypatch.setattr(suite, "REPO", tmp_path)
    monkeypatch.setattr(suite, "OUT", tmp_path / "out")
    for up in (False, True):
        monkeypatch.setattr(suite.docker_cli, "docker_ready", lambda up=up: up)
        got, rows = suite._phase("stacks", "", 1, None, dict(os.environ), keep_going=False)
        assert (got["returncode"], got["passed"], got["counts"]["skipped"], len(rows)) == (0, up, 1, 1), got
        said = "Docker is not running: the stack tests need it, and none of them ran"
        assert got.get("note") == (None if up else said), got
    (tmp_path / "test_cases.py").write_text("def test_ran():\n    pass\n")
    monkeypatch.setattr(suite.docker_cli, "docker_ready", lambda: False)
    got, _ = suite._phase("stacks", "", 1, None, dict(os.environ), keep_going=False)
    counts = got["counts"]
    assert (got["passed"], counts["passed"], counts["skipped"], got.get("note")) == (True, 1, 1, None), got


# ---------------------------------------------------------------- a skipped test: which, and why


@pytest.fixture
def suite_of(tmp_path, monkeypatch, capsys):
    """`rtb dev test` (`suite.run`) of a folder of test files made here, given as {name: source}: its exit code and what it
    printed. The folder's tests run under this suite's own tests/conftest.py, loaded as a plugin, on one xdist worker,
    so a row is made as the suite's are and carried as xdist carries one. A file's name is one conftest's FILE_MARKERS
    classifies (`test_kits.py` and `test_cases.py` are `mujoco`'s, `test_render.py` is `blender`'s)."""
    (tmp_path / "pytest.ini").write_text("[pytest]\naddopts = -p conftest\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(TESTS))  # where the plugin is: this suite's conftest
    for name in ("REPO", "OUT", "EPISODE_CACHE", "PYCACHE"):
        monkeypatch.setattr(suite, name, tmp_path / ("" if name == "REPO" else name.lower()))
    monkeypatch.setattr(durations, "DURATIONS", tmp_path / "out" / "durations.json")  # the folder's times, not ours
    monkeypatch.setattr(durations, "REPORT", tmp_path / "out" / "pytest_report.json")
    monkeypatch.setattr(suite, "_fingerprint", lambda: None)
    monkeypatch.setattr(suite, "git_commit", lambda: ("0" * 40, False))
    monkeypatch.setattr(suite, "parts_for", lambda level: ([("quick", "")], None))

    def ran(files: dict[str, str]) -> tuple[int, str]:
        for name, source in files.items():
            (tmp_path / name).write_text(source, encoding="utf-8")
        return suite.run("quick", workers="1", keep_going=True), capsys.readouterr().out

    yield ran
    durations.previous.cache_clear()


PASSES = "def test_passes():\n    pass\n"


def test_rtb_test_lists_each_skipped_test_with_its_reason_and_a_tests_own_skip_fails_nothing(suite_of):
    """A `mujoco` file's test that skips for its platform, by a marker or in its body: the part passes, and the summary
    names each test and says why. Until 30 November 2026 any skip there failed `rtb dev test`, which named no test and gave
    no reason (so it failed on Windows, and on a Linux machine with no Mesa)."""
    code, said = suite_of({"test_kits.py": PASSES + textwrap.dedent("""
        import pytest

        @pytest.mark.skipif(True, reason="reads /proc")
        def test_reads_proc():
            pass

        def test_draws():
            pytest.skip("no EGL here: no display")
        """)})
    assert code == 0, said
    assert re.search(r"^  mujoco +pass +1 passed, 2 skipped", said, re.M), said
    assert "      skipped: test_kits.py::test_reads_proc: reads /proc\n" in said
    assert "      skipped: test_kits.py::test_draws: no EGL here: no display\n" in said
    assert "fails this part" not in said and said.rstrip().splitlines()[-1].startswith("PASSED")


def test_a_module_skipped_as_it_was_collected_and_a_test_with_no_qemu_fail_rtb_test_each_by_name(suite_of):
    """What says the install is broken still fails: a module whose `importorskip` found nothing, so none of its tests
    ran, and a test that met the firmware's refusal on a machine that can't run its 32-bit programs (made up here:
    conftest turns that failure into a skip, with its reason). Each is named with its reason, before the skips that
    fail nothing."""
    code, said = suite_of({
        "test_cases.py": "import pytest\n\npytest.importorskip('a_module_no_install_has')\n" + PASSES,
        "test_kits.py": PASSES + textwrap.dedent("""
        import pytest

        @pytest.mark.skipif(True, reason="reads /proc")
        def test_reads_proc():
            pass

        def test_flies(monkeypatch):
            from rtb.hosts import x86
            from rtb.kits import firmware_build

            monkeypatch.setattr(firmware_build, "runs_here", lambda: False)
            raise RuntimeError(f"the launcher said: {x86.NOT_HERE}")
        """)})
    assert code == 1, said
    assert re.search(r"^  mujoco +FAIL +1 passed, 3 skipped", said, re.M), said
    listed = [line.strip() for line in said.splitlines() if line.strip().startswith("skipped")]
    assert len(listed) == 3 and listed[2] == "skipped: test_kits.py::test_reads_proc: reads /proc", listed
    assert sorted(line.partition(": ")[0] for line in listed[:2]) == ["skipped, which fails this part"] * 2
    assert any(line.startswith("skipped, which fails this part: test_cases.py: could not import "
                               "'a_module_no_install_has'") for line in listed), listed
    assert any("test_kits.py::test_flies: the Crazyflie's and the Burger's firmware are 32-bit x86 programs" in line
               and "has no QEMU" in line for line in listed), listed


def test_a_test_with_no_qemu_fails_its_part_whatever_its_engine(suite_of):
    """A `fast` file's test that meets the firmware's refusal (the OpenCR's firmware runs in process there) fails its
    part too, as conftest specifies. Until 2 December 2026 only a `mujoco` or `blender` part failed for
    it, so on an ARM machine with no QEMU the fast part passed with it skipped."""
    code, said = suite_of({"test_turtlebot3_firmware.py": PASSES + textwrap.dedent("""
        def test_runs_the_opencr(monkeypatch):
            from rtb.hosts import x86
            from rtb.kits import firmware_build

            monkeypatch.setattr(firmware_build, "runs_here", lambda: False)
            raise RuntimeError(f"the launcher said: {x86.NOT_HERE}")
        """)})
    assert code == 1, said
    assert re.search(r"^  fast +FAIL +1 passed, 1 skipped", said, re.M), said
    assert "skipped, which fails this part: test_turtlebot3_firmware.py::test_runs_the_opencr: " in said, said


def test_only_the_full_level_holds_blender_to_what_fails_mujoco_and_a_part_with_no_pass_fails():
    """`by_kind` over rows as conftest writes them. A Blender module skipped as it was collected fails `--full` alone,
    as the quicker levels run without Blender; a Blender test's own skip (no GPU's OpenGL) fails neither. And where
    every test of such a part skipped for a reason of its own, nothing of it ran: it fails, each test listed."""
    def row(nodeid, marker, outcome="passed", when="call", skip=None):
        return {"nodeid": nodeid, "when": when, "outcome": outcome, "xfail": False, "duration": 0.5, "marker": marker,
                "contract": False, "void": None, "skip": skip, "not_here": False}

    drawn = [row("t/test_render.py::test_a", "blender"),
             row("t/test_render.py::test_b", "blender", "skipped", skip="no GPU OpenGL here: llvmpipe")]
    module = [*drawn, row("t/test_people.py", "blender", "skipped", "collect", "could not import 'bpy'")]
    for rows, every, passes in ((drawn, True, True), (drawn, False, True), (module, False, True), (module, True, False)):
        (part,) = suite.by_kind(rows, every_blender=every)
        assert part["passed"] is passes, (rows, every)
        assert [s["fails"] for s in part["skipped"]] == [False, *([every] if rows is module else [])]
    none_ran = [row("t/test_kits.py::test_a", "mujoco", "skipped", "setup", "Docker is not running")]
    (part,) = suite.by_kind(none_ran, every_blender=False)
    assert not part["passed"] and suite.skip_lines(part) == ["skipped: t/test_kits.py::test_a: Docker is not running"]
    (gap,) = suite.by_kind([row("t/test_kits.py::test_a", "mujoco"),
                            {**row("t/test_kits.py::test_b", "mujoco", "skipped"), "xfail": True}], every_blender=True)
    assert gap["passed"] and "skipped" not in gap and gap["counts"]["xfailed"] == 1  # a known gap is no skip


@pytest.mark.parametrize("files, robots, tests, every", [
    (["README.md", "research/example.md", "spikes/blender/a.py", "tests/durations.json"],
     [], [], False),
    (["rtb/robots/turtlebot3/wire.py", "docker/pupper/launch/x.yaml"], ["pupper", "turtlebot3"], [], False),
    (["firmware/opencr/main.cpp", "tests/baselines/h1-go__lekiwi.json"], ["lekiwi", "turtlebot3"], [], False),
    (["tests/test_cases.py"], [], ["test_cases.py"], False),
    # a helper another test file imports reaches that file's stack tests
    (["tests/test_realtime_pupper.py"], [], ["test_pupper_login.py", "test_realtime_pupper.py"], False),
    (["rtb/robots/turtlebot3/kit.py", "rtb/hosts/realtime/kit.py"], [], [], True),  # shared code reaches every robot
    (["rtb/kits/dynamixel.py"], [], [], True),  # a part's model names no robot: it may be any robot's
    (["tests/conftest.py"], [], [], True),
])
def test_a_change_reaches_the_stack_tests_of_what_it_touches(files, robots, tests, every):
    """rtb/testing/reach.py's rules, conservatively: notes reach no stack test, a robot's own files its own, a test file
    its own and its importers', and anything else every one."""
    reached = reach.reach("main", files)
    assert (reached["all"], reached["robots"], reached["files"]) == (every, robots, tests), reached


def test_with_no_merge_base_every_stack_test_runs():
    assert reach.reach(None, [])["all"] and reach.none(reach.reach("main", ["README.md"]))


def test_a_level_keeps_its_own_tests():
    """`quick` and `stacks` split the suite between them, and a part RTB_TEST_SELECT does not name is refused; a reach
    keeps the stack tests of its robots, as each declares them, and of its test files."""
    stack = {"tests/test_cases.py::test_reference[h1-go-turtlebot3-dev0]": ("burger", ("turtlebot3",)),
             "tests/test_seal.py::test_the_way_out": ("sealhost", ("crazyflie",)),
             "tests/test_pupper_login.py::test_a_login": ("seal", ("pupper",)),
             "tests/test_realtime_seal.py::test_the_agent": ("seal", ())}  # a stand-in's: no robot's change reaches it
    needs = {n: resources.declared(n, *mark) for n, mark in stack.items()}
    plain, (burger, *_) = resources.Resources(resources.Lane.LINUX), needs
    quick, stacks, unset = reach.select("quick"), reach.select("stacks"), reach.select(None)  # as RTB_TEST_SELECT says
    for unknown_text in ("quik", "stack", "full"):  # a part it doesn't name is refused, never read as every test
        with pytest.raises(ValueError, match=f"not '{unknown_text}'"):
            reach.select(unknown_text)
    assert reach.keeps(quick, plain, False, "t") and not reach.keeps(quick, needs[burger], False, burger)
    assert reach.keeps(stacks, needs[burger], False, burger) and not reach.keeps(stacks, plain, False, "t")
    assert reach.keeps(unset, needs[burger], False, burger) and reach.keeps(unset, plain, False, "t")  # plain pytest
    for files, kept in ((["rtb/robots/turtlebot3/wire.py"], [True, False, False, False]),
                        (["rtb/robots/crazyflie/radio.py"], [False, True, False, False]),
                        (["tests/test_pupper_login.py"], [False, False, True, False]),
                        (["tests/test_realtime_seal.py"], [False, False, False, True]),
                        (["rtb/trial/trial.py"], [True] * 4)):
        select = reach.select("stacks:" + json.dumps(reach.reach("main", files)))
        assert [reach.keeps(select, needs[n], False, n) for n in needs] == kept, files
        assert not reach.keeps(select, plain, False, "t"), files
    assert reach.robots_named("test_the_crazyflies_crtp_by_plain_datagrams[lekiwis]") == {"crazyflie", "lekiwi"}


def declaring(*marks, params=None, fixtures=()):
    """A collected item, as far as `resources.of` reads one."""
    callspec = {} if params is None else {"callspec": SimpleNamespace(params=params)}
    return SimpleNamespace(nodeid="t::x", fixturenames=fixtures, **callspec,
                           get_closest_marker=lambda name: next((m.mark for m in marks if m.name == name), None))


def test_a_test_needs_what_it_declares_and_a_wrong_declaration_is_refused():
    """A test's own marker, else its robot's where that robot runs only in a stack, unless the test needs no running
    robot (`host`), or holds LeKiwi's body still in this process, whatever was asked about LeKiwi before."""
    Lane, Resources = resources.Lane, resources.Resources
    mark = pytest.mark
    lekiwi, burger = {"robot": "lekiwi"}, {"robot": "turtlebot3"}
    assert lane.unavailable("lekiwi"), "LeKiwi runs in a stack alone, outside the world's container"
    for item, needs in (
            (declaring(mark.stack(lane="seal", robots=("pupper",))), Resources(Lane.SEAL, frozenset({"pupper"}))),
            (declaring(mark.stack(lane="seal", robots=()), params=burger), Resources(Lane.SEAL)),  # its own word first
            (declaring(params=lekiwi), Resources(Lane.STACK, frozenset({"lekiwi"}))),
            (declaring(params=burger), Resources(Lane.BURGER, frozenset({"turtlebot3"}))),
            (declaring(params=lekiwi, fixtures=("held_if_lekiwi",)), Resources()),
            (declaring(params=burger, fixtures=("held_if_lekiwi",)), Resources(Lane.BURGER, frozenset({"turtlebot3"}))),
            (declaring(mark.host, params=lekiwi), Resources()),
            (declaring(params={"robot": "crazyflie"}), Resources()),
            (declaring(mark.linux, params=burger), Resources(Lane.LINUX)),
            (declaring(mark.xdist_group("realtime")), Resources(Lane.REALTIME)),
            (declaring(mark.xdist_group("render")), Resources())):
        assert resources.of(item) == needs, (item.nodeid, needs)
    for wrong in (mark.stack(lane="seal"), mark.stack(robots=("pupper",)), mark.stack(lane="sael", robots=()),
                  mark.stack(lane="linux", robots=()), mark.stack(lane="seal", robots=("puper",))):
        with pytest.raises(ValueError, match="t::x: a stack test says its lane"):
            resources.of(declaring(wrong))


def test_a_test_that_boots_nothing_never_asks_the_machines_keeper(monkeypatch):
    """This test is a contract: it boots nothing, and declares no stack. What it asks a keeper is answered by one in
    its own process, of a machine made up for it (tests/keeper_standin.py), even after it has undone its own patches
    part way. A test that is neither `fast` nor `contract` and declares no stack is refused by name as it asks
    (tests/conftest.py's `_a_test_that_declares_no_stack_is_given_none`)."""
    from keeper_standin import KeeperHere

    from rtb.keeper import client, wire

    monkeypatch.undo()
    assert KeeperHere.active is not None and client.ensure() == KeeperHere.active.folder / wire.SOCKET
    assert client.status()["trials"] == [] and client.ident() == "rtb-keeper-test"


# ---------------------------------------------------------------- the manual tests: only `rtb dev test --manual` runs them

TESTS = Path(__file__).resolve().parent
# The files that hold a manual test, and with them the stack tests that stay automatic (the real-time reference pins in
# tests/test_cases.py, the command solver, the seal's runs on this host in tests/test_seal.py)
MANUAL_FILES = sorted({p.name for p in TESTS.glob("test_*.py") if "pytest.mark.manual" in p.read_text(encoding="utf-8")}
                      | {"test_cases.py", "test_command_solver.py"})
# What the stacks part holds beside the seal's runs on this host: chosen for the suite's five minutes, so one that joins them is added here on purpose
PINS = "tests/test_cases.py::test_reference_succeeds_and_matches_its_baseline"
AUTOMATIC_STACKS = {f"{PINS}[h1-go-pupper-dev0]", f"{PINS}[h1-go-microduck-dev0]", f"{PINS}[h1-push-lekiwi-dev12]",
                    f"{PINS}[h1-pickup-b-b601-dev0]",  # the reBot B601-DM's, since its wire (30 November 2026)
                    f"{PINS}[o1-pickup-b-so101-dev0]",  # the SO-101's, since its own (2 December 2026)
                    "tests/test_command_solver.py::test_a_command_solver_connects_walks_the_robot_sees_its_head_camera_"
                    "through_the_ring_closes_and_is_scored"}


def collected(runs: dict[str, tuple[str | None, str]], files: list[str] = MANUAL_FILES) -> dict[str, set[str]]:
    """The node ids each pytest collection of `files` holds, `runs` naming each one's RTB_TEST_SELECT (None: unset,
    as plain pytest) and `-m` expression; the collections run at once, as the suite's own parts do, each one apart."""
    import subprocess
    import sys

    procs = {}
    for name, (select, marks) in runs.items():
        env = {k: v for k, v in os.environ.items() if k not in ("RTB_TEST_SELECT", "RTB_TEST_REPORT")}
        env |= {"RTB_TEST_SELECT": select} if select is not None else {}
        procs[name] = subprocess.Popen([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                                        "-p", "no:xdist", "-m", marks, *files], cwd=TESTS, env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = {}
    for name, proc in procs.items():
        text = proc.communicate()[0]
        assert proc.returncode in (0, 5), (name, text[-2000:])  # 5: nothing selected
        out[name] = {line for line in text.splitlines() if "::" in line}
    return out


def test_every_test_file_is_classified_on_purpose_and_holds_a_test():
    """conftest refuses a file with tests that FILE_MARKERS lacks. But it passes over an entry whose file is gone, and
    a file that collects nothing, as one does whose tests are all renamed away or deleted: both look covered, and are
    not. Every test is collected, paid and manual ones too: about 6 s here, and only the whole suite shows this."""
    import conftest

    tests = collected({"all": (None, "")}, ["."])["all"]
    files = {p.name for p in TESTS.glob("test_*.py")}
    assert set(conftest.FILE_MARKERS) == files == {t.split("::")[0].rsplit("/", 1)[-1] for t in tests}


def test_every_test_the_docs_name_is_there():
    """Every documented test name must resolve. An ellipsis denotes a prefix."""
    there = {p.stem for p in TESTS.glob("*.py")}
    for path in TESTS.glob("test_*.py"):
        there |= set(re.findall(r"^\s*def (test_\w+)", path.read_text(encoding="utf-8"), re.M))
    for doc in ("README.md", "AGENTS.md", "docs/architecture.md", "docs/authoring.md", "docs/workflows.md"):
        named = re.findall(r"\b(test_\w+)(\.\.\.)?", (TESTS.parent / doc).read_text(encoding="utf-8"))
        gone = {name for name, cut in named if not (any(t.startswith(name) for t in there) if cut else name in there)}
        assert not gone, (doc, gone)


def test_no_level_selects_a_manual_test_and_rtb_test_manual_selects_exactly_them(monkeypatch):
    """Each level's parts (`parts_for`, a `--merge` reaching every robot and one reaching the files that hold manual
    tests), the quick part first, collected as `rtb dev test` collects them, against pytest's own reading of the `manual`
    marker."""
    reached = {}
    for files in (["rtb/trial/trial.py"], ["tests/test_turtlebot3.py", "tests/test_testbed.py", "tests/test_seal.py"]):
        monkeypatch.setattr(reach, "changed", lambda files=files: ("main", files))
        reached[files[0]] = suite.parts_for("merge")[0]
    levels = {"quick": suite.parts_for("quick")[0], "full": suite.parts_for("full")[0],
              "manual": suite.parts_for("manual")[0], **{f"merge {f}": parts for f, parts in reached.items()}}
    assert all([name for name, _ in parts] == (["manual"] if level == "manual" else ["quick", "stacks"][:len(parts)])
               for level, parts in levels.items()), levels
    selects = {select for parts in levels.values() for _, select in parts}
    got = collected({**{select: (select, suite.SELECT) for select in selects},
                     "marked": (None, f"manual and {suite.SELECT}"), "plain": (None, suite.SELECT)})
    marked = got["marked"]
    assert marked
    for level, parts in levels.items():
        held = set().union(*(got[select] for _, select in parts))
        if level == "manual":
            assert held == marked, (held ^ marked)
        else:
            assert not held & marked, (level, held & marked)
    sealhost = {n for n in got["plain"] - marked if n.startswith("tests/test_seal.py::")}
    assert got["stacks"] == AUTOMATIC_STACKS | sealhost and sealhost, got["stacks"] ^ (AUTOMATIC_STACKS | sealhost)
    full = set().union(*(got[select] for _, select in levels["full"]))
    assert full | marked == got["plain"] and full, got["plain"] - full - marked  # --full holds every other test
    assert set().union(*(got[select] for _, select in levels["merge rtb/trial/trial.py"])) == full  # shared code: all


# ---------------------------------------------------------------- durations: the order, and the committed record


def item(nodeid):
    return SimpleNamespace(nodeid=nodeid)


def test_the_slowest_tests_start_first_unknown_ones_before_all_and_groups_weigh_their_sum(monkeypatch):
    monkeypatch.setattr(durations, "previous", lambda: {"a": 5.0, "b": 50.0, "c": 1.0, "g1": 20.0, "g2": 20.0})
    items = [item(n) for n in ("a", "c", "g1", "b", "new", "g2")]
    group = lambda it: "lane" if it.nodeid.startswith("g") else None  # noqa: E731
    order = [it.nodeid for it in durations.longest_first(items, group)]
    # the unknown test first; b (50 s) before the lane (20 + 20 s), whose tests stay together
    assert order == ["new", "b", "g1", "g2", "a", "c"]


def test_a_part_starts_its_tests_in_the_order_they_are_collected_however_many_are_in_a_group(tmp_path, monkeypatch):
    """A part's own pytest run (`suite._phase`), of a folder whose first group, the longest, has one test and whose
    second has three: on one worker, which takes the groups in turn, the first group's test runs first."""
    (tmp_path / "test_groups.py").write_text("""
import pathlib
import pytest

def ran(name):
    with pathlib.Path(__file__).with_name("ran.txt").open("a") as f:
        f.write(name + " ")

@pytest.mark.xdist_group("long")
def test_long():
    ran("long")

@pytest.mark.xdist_group("many")
@pytest.mark.parametrize("i", range(3))
def test_many(i):
    ran(str(i))
""", encoding="utf-8")
    monkeypatch.setattr(suite, "REPO", tmp_path)
    monkeypatch.setattr(suite, "OUT", tmp_path / "out")
    suite.OUT.mkdir()
    part, _ = suite._phase("quick", "", 1, None, dict(os.environ), keep_going=True)
    assert part["passed"], part
    assert (tmp_path / "ran.txt").read_text().split() == ["long", "0", "1", "2"]


def test_with_no_record_the_order_is_the_collection_order(monkeypatch):
    monkeypatch.setattr(durations, "previous", lambda: {})
    names = ["x", "a", "m"]
    assert [i.nodeid for i in durations.longest_first([item(n) for n in names], lambda it: None)] == names


def test_a_damaged_or_missing_record_reads_as_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(durations, "DURATIONS", tmp_path / "d.json")
    monkeypatch.setattr(durations, "REPORT", tmp_path / "r.json")
    monkeypatch.setattr(durations, "COMMITTED", tmp_path / "c.json")
    durations.previous.cache_clear()
    try:
        assert durations.previous() == {}
        (tmp_path / "d.json").write_text("{not json", encoding="utf-8")
        (tmp_path / "c.json").write_text("[1, 2", encoding="utf-8")
        durations.previous.cache_clear()
        assert durations.previous() == {}
        (tmp_path / "r.json").write_text(json.dumps({"rows": [
            {"nodeid": "t::x", "when": "call", "outcome": "passed", "duration": 2.5},
            {"nodeid": "t::y", "when": "setup", "outcome": "skipped", "duration": 0.0}]}), encoding="utf-8")
        durations.previous.cache_clear()
        assert durations.previous() == {"t::x": 2.5}  # the last report stands in until durations.json exists
    finally:
        durations.previous.cache_clear()


@pytest.fixture
def records(tmp_path, monkeypatch):
    """The records of times in a folder of their own, empty; `report` writes a run's report of these tests' seconds."""
    monkeypatch.setattr(durations, "DURATIONS", tmp_path / "runs" / "durations.json")
    monkeypatch.setattr(durations, "REPORT", tmp_path / "runs" / "pytest_report.json")
    monkeypatch.setattr(durations, "COMMITTED", tmp_path / "durations.json")
    durations.previous.cache_clear()

    def report(seconds: dict[str, float], outcome="passed") -> Path:
        path = tmp_path / "report.json"
        path.write_text(json.dumps({"rows": [{"nodeid": n, "when": "call", "outcome": outcome, "duration": s}
                                             for n, s in seconds.items()]}), encoding="utf-8")
        return path

    yield report
    durations.previous.cache_clear()


def test_a_checkout_that_has_not_timed_a_test_goes_by_the_committed_record_and_keeps_its_own_times_apart(records):
    """A fresh worktree has no runs/: it starts the committed record's longest tests first (a test neither record has
    first of all). Once it has timed a test, its own time counts for the order, and never for the lanes (`committed`);
    `merge` stores its own times alone, so a refreshed record is never shadowed by an old copy."""
    durations.commit(records({"t::long": 60.0, "t::short": 0.3}), {"t::long", "t::short"})
    items = [item(n) for n in ("t::short", "t::long", "t::new")]
    assert [i.nodeid for i in durations.longest_first(items, lambda it: None)] == ["t::new", "t::long", "t::short"]

    durations.merge([{"nodeid": "t::short", "when": "call", "outcome": "passed", "duration": 90.0}])
    assert json.loads(durations.DURATIONS.read_text(encoding="utf-8")) == {"t::short": 90.0}
    assert [i.nodeid for i in durations.longest_first(items, lambda it: None)] == ["t::new", "t::short", "t::long"]
    assert durations.committed() == {"t::long": 60.0, "t::short": 0.3}


def test_cached_episodes_keep_their_simulated_duration_for_the_next_full_run(records):
    rows = [{"nodeid": name, "when": "call", "outcome": "passed", "duration": seconds}
            for name, seconds in (("flight", 60.0), ("other", 5.0))]
    durations.merge(rows)
    durations.merge([dict(rows[0], episode_cache_hit=True, duration=0.1), dict(rows[1], duration=7.0)])
    assert durations.previous()["flight"] == 60.0
    assert durations.previous()["other"] == 7.0


def test_a_full_runs_refresh_keeps_the_manual_tests_times_and_a_manual_runs_the_others(records):
    """`commit` takes a report's passed tests, each to a tenth of a second, without their lanes' names; keeps the time
    of every other test, which another level ran; and drops only a test that is no longer collected."""
    tests = {"t::quick", "t::stack", "t::manual", "t::failed"}
    assert durations.commit(records({"t::quick": 1.04, "t::stack@stack_stack0": 30.0, "t::gone": 5.0}), tests | {"t::gone"}) == 3
    assert durations.commit(records({"t::manual@seal0": 100.0}), tests) == 1
    assert durations.committed() == {"t::quick": 1.0, "t::stack": 30.0, "t::manual": 100.0}
    durations.commit(records({"t::quick": 2.0, "t::stack": 40.0}), tests)
    durations.commit(records({"t::quick": 99.0, "t::failed": 9.0}, outcome="failed"), tests)
    assert durations.committed() == {"t::quick": 2.0, "t::stack": 40.0, "t::manual": 100.0}
