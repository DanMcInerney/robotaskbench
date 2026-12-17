"""What the command line and `rtb`'s functions say of what they won't do, and how each command ends (rtb/exits.py's
table): one line that says what to do next, and exit 2 for whatever kept RTB from judging. Nothing here runs a
trial."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import rtb
from rtb import __main__ as cli
from rtb.bench import run as RUN

pytestmark = pytest.mark.contract
SOLVER = "{name: mine, internet: false, image: i, command: go"
BENCH = "name: b\nrobots: [lekiwi]\nsolver: %s\ntrials:\n  - %s\n"


@pytest.fixture(autouse=True)
def nothing_runs(monkeypatch):
    """A run that isn't refused begins nothing here."""
    monkeypatch.setattr(RUN.Run, "start", lambda self: pytest.fail("the run began"))


def line(capsys, *args) -> str:
    """The one line of a refusal of `rtb ARGS`, which ends 2."""
    capsys.readouterr()
    assert cli.main([*map(str, args)]) == 2
    out, err = capsys.readouterr()
    assert (out, err.count("\n"), err[:5]) == ("", 1, "rtb: ") and "http" not in err and "Traceback" not in err, err
    return err


@pytest.mark.parametrize("command", [("check",), ("run",), ("up",), ("dev", "play"), ("dev", "gates")])
def test_a_file_that_is_not_yaml_is_refused_in_one_line_with_its_place(tmp_path, capsys, command):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: w\nsay: [open\nrobots: [lekiwi]\n", encoding="utf-8")
    assert f"{bad}, line 3, column 7: not YAML: " in line(capsys, *command, bad)
    bad.write_bytes(b"name: \xff\n")
    assert f"{bad}: not YAML: " in line(capsys, *command, bad)
    with pytest.raises(rtb.Refused, match="not YAML"):
        rtb.check(bad)


@pytest.mark.parametrize("solver, entry, why", [
    (SOLVER + ", imag: mine}", "{case: h1-go}", "solver: no key imag; its keys are name, image, command, "),
    (SOLVER + ", internet: maybe}", "{case: h1-go}", "solver: internet: Input should be a valid boolean"),
    (SOLVER + ", secrets: KEY}", "{case: h1-go}", "solver: secrets: Input should be a valid list, not 'KEY'"),
    (SOLVER + ", reach: [example.com:80]}", "{case: h1-go}", "solver: reach 'example.com:80': its address is an IPv4"),
    (SOLVER.replace("go", "\"go 'home\"") + "}", "{case: h1-go}", "solver: command \"go 'home\": No closing quotation"),
    (SOLVER + ", env: {1X: a}}", "{case: h1-go}", "solver: '1X' is no environment variable's name"),
    (SOLVER + "}", "{case: h1-go, repeats: 0}", "trials.0.repeats: Input should be greater than or equal to 1, not 0"),
    (SOLVER + "}", "{case: h1-go, robot: lekiwi}", "trials.0.robot: there is no such key"),
    (SOLVER + "}", "{robots: [lekiwi]}", "trials.0: a trial entry gives `case:`"),
    (SOLVER + "}", "{chains: {count: 0}}", "trials.0.chains.count: Input should be greater than or equal to 1, not 0"),
    (SOLVER + "}", "{chains: {count: 1, tasks: 4-2}}", "tasks: how many tasks is one number or MIN-MAX (2, or 1-4), of "
                                                       "1 or more, the fewest no more than the most: not '4-2'"),
    (SOLVER + "}", "{case: h1-go, seeds: [1, 1]}", "`seeds` is `dev`, `test` or a list of different seeds, not [1, 1]"),
    (SOLVER + "}", "{case: h1-go, robots: [lekiwi, lekiwi]}",
     "`robots` names each robot once, not ['lekiwi', 'lekiwi']"),
    (SOLVER + "}", "{case: h1-go, sides: {a: solver, b: house}}", "`sides` are a match's: this entry is no `match:`"),
    (SOLVER + "}", "{match: hv-balloon, robots: [lekiwi]}", "match hv-balloon is played by two of the kit its file"),
    (SOLVER + "}", "{match: hv-balloon, sides: {a: solver, b: houses}}", "a player is `solver`, `house` or "),
    (SOLVER + "}", "{case: h1-go, robots: [lekiwii]}", "trial entry 1 (h1-go): no robot 'lekiwii': the robots are "),
    (SOLVER + "}", "{case: h1-goo}", "no case has that id: `rtb tasks` lists them"),
    (SOLVER + "}", "{case: h1-go}\npass_mark: 2", "pass_mark: Input should be less than or equal to 1, not 2"),
    (SOLVER + "}", "h1-go", "trials.0: Input should be a valid dictionary or instance of Entry, not 'h1-go'")])
def test_a_bench_file_is_refused_in_one_line_that_names_what_is_wrong(tmp_path, capsys, solver, entry, why):
    """By `rtb check` and `rtb run` alike, before anything runs: its solver's fields too, but for its secrets, which
    are the run's environment's."""
    path = tmp_path / "bench.yaml"
    path.write_text(BENCH % (solver, entry), encoding="utf-8")
    assert why in line(capsys, "check", path)
    assert why in line(capsys, "run", path)


def test_a_solver_in_the_files_place_that_would_leave_out_what_the_files_names_is_refused(tmp_path, capsys):
    """`--solver IMAGE` replaces the file's solver whole: where that one names secrets, logins or env, the run is
    refused before anything runs, naming what would be left out, and what `--secret` and `--login` give again is not.
    Until 2 December 2026 they were dropped in silence: an agent ran with no key and no login, and with its spend cap
    at its own default."""
    path = tmp_path / "bench.yaml"
    path.write_text(BENCH % (SOLVER + ", secrets: [KEY], logins: [codex], env: {MAX_USD: '0.5'}}", "{case: h1-go}"),
                    encoding="utf-8")
    said = line(capsys, "run", path, "--solver", "other")
    assert "would leave out its secrets ['KEY'] and logins ['codex'] and env ['MAX_USD']: " in said, said
    said = line(capsys, "run", path, "--solver", "other", "--secret", "KEY", "--login", "codex")
    assert "would leave out its env ['MAX_USD']: name the image in the file's `solver:` instead" in said, said


def test_a_robot_named_twice_in_the_files_robots_is_refused():
    """It would plan each of its trials twice under one id, to be played once and counted twice."""
    with pytest.raises(rtb.Refused) as refused:
        rtb.check({"name": "b", "robots": ["lekiwi", "lekiwi"], "trials": [{"case": "h1-go"}]})
    assert str(refused.value) == "the bench file: robots: `robots` names each robot once, not ['lekiwi', 'lekiwi']"


def test_rtb_check_lists_each_trial_by_the_place_and_the_id_rtb_up_takes():
    """`rtb up FILE --trial N|ID` names a trial "as `rtb check` lists them": the listing gives each trial's place from
    0 and its id, and each names that trial to `rtb up` (whose choice starts nothing)."""
    import re

    from rtb.bench import bench as B
    from rtb.bench.up import chosen

    file = {"name": "b", "robots": ["turtlebot3", "lekiwi"], "trials": [{"case": "h1-go", "seeds": [0, 1]}]}
    listed = re.findall(r"^    (\d+): (\S+)$", rtb.check(file).said(), re.M)
    assert [int(place) for place, _ in listed] == [0, 1, 2, 3]
    for place, ident in listed:
        assert chosen(B.of(file), int(place)).id == chosen(B.of(file), ident).id == ident


def test_a_refusal_of_many_faults_says_the_first_and_how_many_more():
    with pytest.raises(rtb.Refused) as refused:
        rtb.check({"name": "b", "trials": [{"case": "h1-go"}], **{f"key{i}": 1 for i in range(8)}})
    assert str(refused.value) == "the bench file: " + "; ".join(
        f"key{i}: there is no such key" for i in range(5)) + "; and 3 more"
    assert cli.said(KeyError()) == "KeyError"


@pytest.mark.parametrize("command, judges", [("play", "run_episode"), ("gates", "run_gates")])
def test_an_error_of_rtbs_own_ends_no_verdict_with_its_traceback(monkeypatch, capsys, command, judges):
    """Never Python's own exit 1, which says that the robot failed."""
    from rtb.core import runner

    def breaks(*args, **kw):
        raise KeyError("a bug of RTB's own")

    monkeypatch.setattr(runner, judges, breaks)
    assert cli.main(["dev", command, "tests/fixtures/f01.yaml", "--no-save"]) == rtb.Exit.NO_VERDICT == 2
    err = capsys.readouterr().err
    assert "Traceback" in err and "a bug of RTB's own" in err


def test_a_robot_or_world_that_is_not_there_and_a_case_given_for_a_bench_file_are_refused_in_one_line(capsys):
    """Every refusal is one line on stderr, `rtb: ...`, never argparse's usage. One that names a case where a bench
    file goes (a chain's text, a listed case's id) says where a case is given."""
    assert line(capsys, "robots", "nosuch").startswith("rtb: no robot nosuch; the robots: ")
    assert line(capsys, "robots", "--world", "nosuch").startswith("rtb: no world 'nosuch'")
    for case in ("house@hall/0: go:kitchen", "h1-go"):
        assert "that names a case, which a bench file gives as an entry's `case:`" in line(capsys, "check", case)
    assert "names a case" not in line(capsys, "check", "nosuch.yaml")


def test_a_refusals_traceback_is_shown_only_when_asked_for(monkeypatch, capsys):
    assert "no bench file nosuch.yaml" in line(capsys, "check", "nosuch.yaml")
    monkeypatch.setenv(cli.DEBUG, "1")
    assert cli.main(["check", "nosuch.yaml"]) == 2
    assert "Traceback" in capsys.readouterr().err


@pytest.mark.parametrize("code", [0, 1, 2])
def test_a_run_ends_by_its_verdict_whatever_the_terminal_can_show(monkeypatch, capsys, tmp_path, code):
    """Its report printed, a character the terminal can't show escaped, and its code the verdict's."""
    from rtb.bench import report

    class Ran:
        folder = tmp_path

        def __init__(self):
            self.code = code

        def report(self) -> dict:
            return {}

    monkeypatch.setattr(RUN, "run", lambda *args, **kw: Ran())
    monkeypatch.setattr(report, "markdown", lambda said: "it said ➡")
    cli.sys.stdout.reconfigure(encoding="ascii", errors="strict")
    assert cli.main(["run", "b.yaml"]) == code
    assert "it said \\u27a1" in capsys.readouterr().out


@pytest.mark.parametrize("command", [("watch",), ("dev", "export"), ("dev", "replay")])
def test_a_run_folder_that_is_not_there_is_named_and_is_no_verdict(capsys, tmp_path, command):
    assert str(tmp_path / "none") in line(capsys, *command, tmp_path / "none")
    bare = tmp_path / "bare"
    Path(bare).mkdir()
    assert "bare" in line(capsys, *command, bare)


def test_a_refusal_names_what_there_is_or_the_form_it_takes(monkeypatch, capsys, tmp_path):
    from rtb.install import doctor

    chain = tmp_path / "chain.yaml"
    chain.write_text("name: c\nrobots: [lekiwi]\ntrials:\n  - {case: \"house: go:kitchen\"}\n", encoding="utf-8")
    assert "a chain says where it starts: WORLD@SPOT" in line(capsys, "check", chain)
    for command in (("dev", "world"), ("dev", "render"), ("worlds",)):
        assert "no world 'hous'; the worlds are city, depot, house, " in line(capsys, *command, "hous")
    monkeypatch.setattr(doctor, "docker_info", lambda: pytest.fail("it began"))
    assert cli.main(["doctor", "--profile", "--robot", "lekiwii"]) == 2
    assert "no robot 'lekiwii': RTB's are b601, " in capsys.readouterr().err


def test_a_solvers_image_that_is_not_here_or_has_no_command_is_refused_before_anything_runs(monkeypatch, capsys,
                                                                                               tmp_path):
    """Until 1 December 2026 a run found an image with no command of its own only as each of its trials began, and
    each ended not judged."""
    from rtb.bench import hosts
    from rtb.box import solver

    asked = []

    def docker(cmd, **kw):
        asked.append(cmd)
        held = cmd[-1] != "nosuch"
        said = ("sha256:0a\n" if "{{.Id}}" in cmd else "null\n") if held else ""
        return subprocess.CompletedProcess(cmd, 0 if held else 1, said, "")

    for module in (hosts, solver):
        monkeypatch.setattr(module, "subprocess", type("", (), {"run": docker}))
    bench = tmp_path / "bench.yaml"
    bench.write_text("name: b\nrobots: [lekiwi]\ntrials:\n  - {case: h1-go}\n", encoding="utf-8")
    assert "the solver's image nosuch is not on this machine" in line(capsys, "run", bench, "--solver", "nosuch")
    assert "solver bare: it names no command, and its image bare has none" in line(
        capsys, "run", bench, "--solver", "bare")
    assert [cmd[-1] for cmd in asked] == ["nosuch", "bare", "bare"]


@pytest.mark.parametrize("command", [("dev", "play", "h1-go"), ("dev", "gates", "h1-go"),
                                     ("dev", "baseline", "h1-go")])
def test_an_option_that_takes_one_value_is_refused_by_name_when_given_twice(capsys, command):
    """`--robot` takes one robot in these commands. Given twice, argparse kept the last and said nothing: `rtb dev
    baseline --all --robot a --robot b` recorded b's alone and said every pair was recorded."""
    with pytest.raises(SystemExit) as ended:
        cli.main([*command, "--robot", "lekiwi", "--robot", "crazyflie"])
    err = capsys.readouterr().err
    assert ended.value.code == 2 and "--robot takes one value here and was given twice" in err


def test_worlds_lists_stations_robots_takes_flag_and_schema_and_refusals_emit_json(capsys, monkeypatch):
    """`rtb worlds` lists stations (text and JSON); `rtb robots --robot R` matches `rtb tasks --robot R`;
    `rtb schema [KIND]` emits valid JSON Schema; and refusals emit structured JSON with code & choices under
    `--json` or `RTB_JSON=1`."""
    import json

    capsys.readouterr()
    assert cli.main(["worlds", "house"]) == 0
    out = capsys.readouterr().out
    assert "stations:" in out and "dining_arm" in out and "so101" in out

    assert cli.main(["worlds", "house", "--json"]) == 0
    wjson = json.loads(capsys.readouterr().out)
    assert "dining_arm" in wjson[0]["stations"]
    assert "so101" in wjson[0]["stations"]["dining_arm"]["robots"]

    assert cli.main(["robots", "--robot", "so101", "--world", "house", "--json"]) == 0
    rjson = json.loads(capsys.readouterr().out)
    assert list(rjson["house"]) == ["so101"]
    assert cli.main(["robots", "--world", "house", "--json"]) == 0
    assert "dexi3" in json.loads(capsys.readouterr().out)["house"]
    assert cli.main(["robots", "dexi3", "--world", "house", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["house"]["dexi3"]["go"]["verdict"] == "unproven"

    assert cli.main(["schema", "--json"]) == 0
    kinds = json.loads(capsys.readouterr().out)["kinds"]
    assert {"bench", "case", "robot", "solver", "station"} <= set(kinds)
    for kind in kinds:
        assert cli.main(["schema", kind]) == 0
        schema = json.loads(capsys.readouterr().out)
        assert isinstance(schema, dict) and "properties" in schema

    # Structured JSON refusals via --json and via RTB_JSON=1
    assert cli.main(["schema", "bogus", "--json"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["ok"] is False and err["code"] == "unknown_schema" and "case" in err["choices"]

    assert cli.main(["robots", "--robot", "nosuch", "--json"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["ok"] is False and err["code"] == "unknown_robot" and "so101" in err["choices"]

    assert cli.main(["worlds", "nosuch", "--json"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["ok"] is False and err["code"] == "unknown_world" and "house" in err["choices"]

    monkeypatch.setenv("RTB_JSON", "1")
    assert cli.main(["check", "nosuch.yaml"]) == 2
    err = json.loads(capsys.readouterr().err)
    assert err["ok"] is False and "nosuch.yaml" in err["error"]


def test_solver_presets_cli_and_bench_checks(tmp_path, capsys, monkeypatch):
    """`rtb check` validates preset strings in `solver:`; `rtb run` refuses `--dev` without `--solver`, local paths
    without `--dev`, and `--dev` on remote hosts."""
    import json

    monkeypatch.delenv("RTB_JSON", raising=False)
    for ok_solver in ("claude-code", "codex", "policy://localhost:8000"):
        checked = rtb.check({"name": "p", "robots": ["turtlebot3"], "solver": ok_solver,
                             "trials": [{"case": "h1-go", "seeds": [0]}]})
        assert checked.code == 0

    with pytest.raises(rtb.Refused, match="pass `--dev`"):
        rtb.check({"name": "p", "robots": ["turtlebot3"], "solver": "./local-dir",
                   "trials": [{"case": "h1-go", "seeds": [0]}]})

    bench_path = tmp_path / "b.yaml"
    bench_path.write_text("name: p\nrobots: [turtlebot3]\ntrials:\n  - case: h1-go\n    seeds: [0]\n", encoding="utf-8")

    # `rtb check FILE --json` returns structured JSON with trials
    assert cli.main(["check", str(bench_path), "--json"]) == 0
    cjson = json.loads(capsys.readouterr().out)
    assert cjson["ok"] is True and cjson["name"] == "p" and len(cjson["trials"]) == 1

    assert cli.main(["check", str(bench_path), "--require-runnable", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert cli.main(["check", "standard", "--require-runnable", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["ok"] and len(plan["trials"]) == 72
    assert not any(t.get("worker_limitation") for t in plan["trials"])
    teams = [t for t in plan["trials"] if t.get("roster")]
    assert len(teams) == 8 and all(len(t["players"]) == 2 for t in teams)

    shared = tmp_path / "shared.yaml"
    source = Path("suites/standard/cases/task-33-team-dexi-home-retrieve.yaml")
    shared.write_text(source.read_text().replace("topology: per_robot", "topology: per_team"))
    bench_path.write_text(f"name: shared\ntrials: [{{case: '{shared}', seeds: [0]}}]\n")
    assert cli.main(["check", str(bench_path), "--require-runnable", "--json"]) == 2
    assert "per_team" in json.loads(capsys.readouterr().out)["trials"][0]["worker_limitation"]
    bench_path.write_text("name: p\nrobots: [turtlebot3]\ntrials: [{case: h1-go, seeds: [0]}]\n")

    # Local path without --dev refused
    assert "pass `--dev`" in line(capsys, "run", bench_path, "--solver", "./local-dir")

    # --dev without --solver -> argparse exit 2
    with pytest.raises(SystemExit) as exited:
        cli.main(["run", str(bench_path), "--dev"])
    assert exited.value.code == 2
    capsys.readouterr()

    # --dev on remote host refused before anything starts
    d = tmp_path / "devsolver"
    d.mkdir()
    (d / "solve.py").write_text("print('ok')\n", encoding="utf-8")
    said = line(capsys, "run", bench_path, "--solver", str(d), "--dev", "--on", "lab:rtb")
    assert "runs on `here` alone" in said, said
