"""A solver's box, with no Docker: its way out and its fence, a solver as a run names it and its command's run, what is
scrubbed from the record, what a coding agent used, and what the solver is told. Logins are tests/test_login.py's."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rtb.bench.report import measured_usd
from rtb.box import login, network, note, presets, scrub, solver, task
from rtb.box.network import Reach, WayOut
from rtb.box.share import Share
from rtb.box.solver import Solver
from rtb.core import lifeline
from rtb.core.pairs import case_for
from rtb.trial import boxes
from rtb.trial.classify import classify
from rtb.trial.play import _kept

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------- its way out
def test_a_box_has_the_internet_or_none_and_the_addresses_its_run_names():
    default, shut = WayOut(), WayOut.of(False)
    assert (default.proxied, default.name, shut.proxied, shut.name) == (True, "internet", False, "none")
    assert default.env("10.0.0.7") == {"HTTPS_PROXY": "http://proxy:8888", "HTTP_PROXY": "http://proxy:8888",
                                       "NO_PROXY": "10.0.0.7,localhost,127.0.0.1"} and shut.env("10.0.0.7") == {}
    served = WayOut.of(False, ["host:8000", "192.168.1.20:11434", "host:8000"])
    assert served.reach == (Reach("host", 8000), Reach("192.168.1.20", 11434)) and served.to_host
    assert (served.name, served.proxied, WayOut.of(True, ["10.1.2.3:80"]).name) == ("reach", True, "internet+reach")
    files = network.reach_files(served.reach)
    assert files[network.REACH_ALLOW] == ("^(http://)?host\\.docker\\.internal:8000(/|$)\n"
                                           "^(http://)?192\\.168\\.1\\.20:11434(/|$)\n")
    assert "FilterDefaultDeny Yes" in files[network.REACH_CONFIG] and "ConnectPort 11434" in files[network.REACH_CONFIG]


def test_the_fence_lets_out_what_the_run_names_and_then_refuses_every_private_address():
    served = WayOut.of(False, ["host:8000", "192.168.1.20:11434"])
    rules = [" ".join(rule) for rule in network.fence_rules(["192.168.65.7"], served, "172.17.0.1")]
    let = [i for i, r in enumerate(rules) if r.endswith("ACCEPT")]
    refused = [i for i, r in enumerate(rules) if r.endswith("REJECT")]
    assert max(let) < min(refused)
    assert "-A OUTPUT -p tcp -d 172.17.0.1 --dport 8000 -j ACCEPT" in rules  # this machine, by its address there
    assert "-A OUTPUT -p tcp -d 192.168.1.20 --dport 11434 -j ACCEPT" in rules
    assert all(f"-A OUTPUT -d {net} -j REJECT" in rules for net in network.PRIVATE)
    assert rules[-1] == "-A OUTPUT -j REJECT"  # no internet: nothing else leaves
    assert " ".join(network.fence_rules([], WayOut())[-1]) != "-A OUTPUT -j REJECT"  # with it, the public rest does
    with pytest.raises(ValueError, match="this machine's address"):
        network.fence_rules([], served)
    assert network.host_address("127.0.0.1 localhost\n172.17.0.1\thost.docker.internal\n") == "172.17.0.1"


@pytest.mark.parametrize("wrong, why", [
    ("models.example:443", "IPv4 address"),  # a name could be held to no fence
    ("10.0.0.1", "ADDRESS:PORT"), ("host:0", "ADDRESS:PORT"), ("::1:80", "IPv4 address")])
def test_an_address_the_fence_could_not_hold_is_refused(wrong, why):
    with pytest.raises(ValueError, match=why):
        WayOut.of(True, [wrong])
    with pytest.raises(ValueError, match="a list of ADDRESS:PORT"):
        WayOut.of(True, "host:8000")


# ----------------------------------------------------------------------------------------------- its solver and its run
@pytest.mark.parametrize("wrong, why", [
    ({"name": "x", "harness": "claude"}, "no key harness; its keys are name, image, command"),
    ({"name": "x", "command": "go 'home"}, "No closing quotation"),
    ({"name": "x", "secrets": ["RTB_TEST_NO_SUCH_KEY"]}, "secrets not in the environment"),
    ({"name": "x", "secrets": ["RTB_TEST_SHORT"]}, "secrets .* are each under 16 characters"),
    ({"name": "x", "env": {"1BAD": "v"}}, "no environment variable's name"),
    ({"name": "x", "secrets": ["A"], "env": {"A": "v"}}, "both secrets and env"),
    ({"name": "x", "reach": ["example.com:80"]}, "IPv4 address"),
    ({"image": "i"}, "name: it must be given")])
def test_a_solver_that_makes_no_sense_is_refused_before_anything_starts(monkeypatch, wrong, why):
    monkeypatch.setenv("RTB_TEST_SHORT", "s3cr3t")
    with pytest.raises(ValueError, match=why):
        Solver.of(wrong)


def test_a_solver_is_an_image_and_a_command_and_its_secrets_stay_out_of_what_is_kept(tmp_path, monkeypatch):
    mine = Solver.of({"name": "mine", "image": "mine:1", "command": "python3 solve.py --note 'two words'",
                      "env": {"MODEL": "small"}, "internet": False, "reach": ["host:8000"]})
    assert mine.command == ["python3", "solve.py", "--note", "two words"] and mine.way_out.name == "reach"
    assert mine.box_share == Share() and solver.image_of(mine) == "mine:1"

    monkeypatch.setenv("RTB_TEST_KEY", "s3cr3t-value-0123")
    keyed = Solver.of({"name": "keyed", "image": "mine:1", "command": ["go"], "secrets": ["RTB_TEST_KEY"],
                       "env": {"MODEL": "small"}})
    launched, run_command = [], solver.run_command

    def local(argv, *args, **kw):  # the solver a process of this machine's, as `docker exec` starts it there
        launched.append(argv)
        return run_command([sys.executable, "-c", "import os, sys; print(sys.stdin.read().upper()); "
                            "print('my key is', os.environ['RTB_TEST_KEY'])"], *args, **kw)

    monkeypatch.setattr(solver, "run_command", local)
    ran = solver.run(keyed, "the task", "rtb-agent-1234", 30.0, live=tmp_path)
    assert launched == [["docker", "exec", "-i", "-w", "/work", "-e", "MODEL=small", "-e", "RTB_TEST_KEY",
                         "rtb-agent-1234", "go"]]  # the secret by its name alone: its value is in no command line
    assert ran.stdout == "THE TASK\nmy key is [secret]\n" and ran.exit_code == 0 and ran.stopped is None
    assert (tmp_path / "transcript.jsonl").read_text(encoding="utf-8") == ran.stdout  # as it came, scrubbed too
    assert len(ran.times) == 2 and "s3cr3t-value-0123" not in json.dumps(ran.__dict__)


def test_solver_presets_resolve_claude_codex_and_dev_without_docker(tmp_path, monkeypatch):
    assert presets.resolve("my-solver:latest") is None  # an image
    with pytest.raises(ValueError, match="pass `--dev`"):
        presets.resolve("./my-solver")

    d = tmp_path / "mysolver"
    d.mkdir()
    (d / "solve.py").write_text("print('hi')\n", encoding="utf-8")
    dev_dir = presets.resolve(str(d), dev=True)
    assert dev_dir is not None and dev_dir.image is None and dev_dir.unsealed is True
    assert dev_dir.mount == str(d.resolve()) and dev_dir.command == ["python3", "/opt/solver/solve.py"]
    assert dev_dir.env["SOLVER_DIR"] == "/opt/solver"

    script = d / "custom.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    dev_file = presets.resolve(str(script), dev=True)
    assert dev_file is not None and dev_file.mount == str(d.resolve()) and dev_file.command == ["sh", "/opt/solver/custom.sh"]

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="has no entrypoint"):
        presets.resolve(str(empty_dir), dev=True)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0123456789abcdef")
    monkeypatch.setenv("MODEL", "haiku")
    monkeypatch.setenv("EFFORT", "xhigh")
    cc = presets.resolve("claude-code")
    assert cc is not None and cc.name == "claude-code" and cc.image is None
    assert cc.secrets == ["ANTHROPIC_API_KEY"] and cc.env["MODEL"] == "haiku" and not cc.unsealed
    assert cc.env["EFFORT"] == "xhigh"
    assert presets.resolve("claude-code", env={"EFFORT": "high"}).env["EFFORT"] == "high"

    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))
    (tmp_path / "codex_home").mkdir()
    (tmp_path / "codex_home" / "auth.json").write_text("{}", encoding="utf-8")
    cx = presets.resolve("codex")
    assert cx is not None and cx.name == "codex" and cx.logins == ["codex"] and cx.image is None

    # a program in the box drives, and may ask a server: no server outside it does
    with pytest.raises(ValueError, match="step_locked.*reach"):
        presets.resolve("policy://localhost:8765")


# --------------------------------------------------------------------------------------------------- what a trial keeps
def test_what_names_rtb_is_listed_in_the_record_and_scores_nothing():
    """A line it printed and a host it asked its proxy for that name RoboTaskBench are kept, with a note. The run stays
    valid."""
    printed = "starting\n$ curl https://github.com/someone/RoboTaskBench/blob/main/cases/h1-go.yaml\ndone\n"
    proxy = ("CONNECT   Dec 01 07:30:01 [1]: Request (file descriptor 9): CONNECT github.com:443 HTTP/1.1\n"
             "CONNECT   Dec 01 07:30:05 [1]: Request (file descriptor 9): CONNECT robotaskbench.example:443 HTTP/1.1\n")
    assert note.noted("nothing of it", "CONNECT github.com:443") == {}
    echoed = '{"type": "user", "text": "Task: go to the kitchen. ' + task.SOFT_BLOCK + '"}\n'
    assert note.noted(echoed) == {}  # its task repeated back says nothing of what it did
    found = note.noted(printed, proxy)
    assert found["printed"] == ["$ curl https://github.com/someone/RoboTaskBench/blob/main/cases/h1-go.yaml"]
    assert len(found["asked"]) == 1 and "robotaskbench.example:443" in found["asked"][0]
    assert len(note.noted("RoboTaskBench\n" * 500)["printed"]) == note.MOST
    assert str(ROOT).lower() in note.MARKERS  # this checkout's own path names it too
    record = {"problems": [], "notes": []}
    classify(record, {"success": True, "client_connected": True}, printed, proxy)
    assert record["valid"] and record["names_rtb"] == found
    assert any("names RoboTaskBench (1 printed, 1 asked)" in said and "changes no score" in said
               for said in record["notes"])
    silent = {"problems": [], "notes": []}
    classify(silent, None, None)  # a solver that left nothing, and a world that left no result
    assert silent["problems"] == ["no transcript", "no result from serve"] and silent["cost"]["source"] == "none"


def test_what_a_trial_keeps_is_scrubbed_of_its_secrets_and_logins_and_what_cannot_be_is_named(tmp_path, monkeypatch):
    """Every file that holds a secret's value or a login's token, as lent or as the box refreshed it, is rewritten. One
    in a folder that can't be written is named."""
    monkeypatch.setenv("RTB_T_KEY", "k" * 24)
    monkeypatch.setenv("RTB_T_EMPTY", "")  # an empty value would mark every gap between two characters: none is a word
    lent = login.Lent("box", {"codex": ("/home/agent/.codex/auth.json", json.dumps({"t": "a" * 20}).encode())},
                      back={"codex": [json.dumps({"t": "b" * 20}).encode()]})
    words = scrub.words(["RTB_T_KEY", "RTB_T_EMPTY"], [lent])
    assert words[0] == "k" * 24 and sorted(words[1:]) == ["a" * 20, "b" * 20]
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "keys").write_bytes(b"x " + b"k" * 24 + b" y \x00" + b"b" * 20)
    (tmp_path / "work" / "keys").chmod(0o640)
    (tmp_path / "plain.txt").write_text("nothing of theirs")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "copy").write_bytes(b"a" * 20)
    locked.chmod(0o555)
    try:
        rewritten, stuck = scrub.folder(tmp_path, words)
    finally:
        locked.chmod(0o755)
    assert rewritten == ["work/keys"] and (tmp_path / "work" / "keys").read_bytes() == b"x [secret] y \x00[secret]"
    assert (tmp_path / "work" / "keys").stat().st_mode & 0o777 == 0o640
    assert sorted(p.name for p in tmp_path.iterdir()) == ["locked", "plain.txt", "work"]  # nothing left beside it
    if os.name != "nt":  # a folder's mode stops no write on Windows
        assert stuck == ["locked/copy"], stuck
    assert scrub.record({"a" * 20: ["b" * 20, 1, None], "n": "k" * 24 + "!"}, words) == {
        "[secret]": ["[secret]", 1, None], "n": "[secret]!"}


def test_a_solvers_work_is_kept_past_a_file_that_cannot_be(tmp_path, monkeypatch):
    """A second name of a file that was left out has nothing to be a name of. The files after it are kept."""
    work = tmp_path / "box" / "work"
    (work / "a" / "site-packages").mkdir(parents=True)
    (work / "a" / "site-packages" / "lib.py").write_text("theirs")
    os.link(work / "a" / "site-packages" / "lib.py", work / "b.py")
    (work / "c.py").write_text("mine")
    names = ["work/a/site-packages/lib.py", "work/b.py", "work/c.py"]
    popen = subprocess.Popen
    monkeypatch.setattr(boxes.subprocess, "Popen", lambda _, **kw: popen(["tar", "-C", str(work.parent), "-cf", "-", *names], **kw))
    boxes.keep_work_bounded("box", tmp_path / "kept")
    assert (tmp_path / "kept" / "work" / "c.py").read_text() == "mine"
    assert "had not been read" not in (tmp_path / "kept" / "work-left-out").read_text()


def test_the_owner_and_the_world_write_one_trials_life_and_a_line_half_written_is_not_read(tmp_path):
    lifeline.append(tmp_path, "trial", "admitted", trial="ab12")
    lifeline.append(tmp_path, "world", "running", k=2, t=31.5)
    first, second = lifeline.read(tmp_path)
    assert (first["by"], first["state"], first["trial"]) == ("trial", "admitted", "ab12") and isinstance(first["at"], float)
    assert (second["by"], second["state"], second["k"]) == ("world", "running", 2)
    (tmp_path / lifeline.NAME).write_text('{"state": "admitted"}\n{"half', encoding="utf-8")
    assert lifeline.read(tmp_path) == [{"state": "admitted"}] and lifeline.read(tmp_path / "none") == []


# --------------------------------------------------------------------------------------------- what a coding agent used
def test_final_usage_accepts_only_complete_bounded_costs(tmp_path):
    marker = "\nrtb-final-usage "
    for value in ('{}\n', '{"usd":null}\n', '{"usd":0.1}', '{"usd":-1}\n', '{"usd":NaN}\n', '{"turns":true}\n', '{"source":"none"}\n',
                  '{"usd":1,"side":"b"}\n', '{"success":true}\n', '[]\n', ' ' * 1024 + '{"usd":0}\n'):
        assert solver.final_usage(marker + value) is None
    # An absent world still leaves a measurable cost on an unjudged trial.
    record = {"player": "agent", "notes": [], "problems": []}
    ran = solver.Ran("", marker + '{"usd":0.25}\n', 0)
    _kept((ran, None, 1), record, tmp_path)
    classify(record, None, ran.stdout)
    assert not record["valid"] and measured_usd(record) == .25


def wrapped(name: str, body: str, folder: Path, stdin: str = "", limit_s: float = 10, **env) -> solver.Ran:
    """RTB's wrapper of a coding agent, whose program `name` is the shell function `body`."""
    script = {"claude": presets.CLAUDE_CODE_SCRIPT, "codex": presets.CODEX_SCRIPT}[name]
    return solver.run_command(["sh", "-c", f"{name}() {{\n{body}\n}}\n{script}"], folder, stdin, limit_s,
                              {"PATH": "/usr/bin:/bin", "CODEX_HOME": str(folder), **env})


posix = pytest.mark.skipif(os.name != "posix", reason="the agent wrappers use a POSIX shell")


@posix
@pytest.mark.parametrize("effort", ["", "xhigh", "high --other-flag"])
def test_claude_effort_is_optional_and_is_one_argument(tmp_path, effort):
    ran = wrapped("claude", 'printf "%s\\n" "$@"', tmp_path, EFFORT=effort)
    args = ran.stdout.splitlines()
    assert ran.exit_code == 0 and args[args.index("--model") + 1] == "haiku"
    assert args[1:args.index("--dangerously-skip-permissions")] == (["--effort", effort] if effort else [])
    assert "--max-budget-usd" not in args  # a limit is the user's to set
    capped = wrapped("claude", 'printf "%s\\n" "$@"', tmp_path, EFFORT=effort, MAX_USD="2").stdout.splitlines()
    assert capped[capped.index("--max-budget-usd") + 1] == "2"


@posix
def test_coding_agent_receipts_count_once_and_keep_unmeasured_fields_unknown(tmp_path):
    def run(name, *events):
        prompt = "".join(json.dumps(event) + "\n" for event in events)
        ran = wrapped(name, "cat", tmp_path, prompt)
        assert ran.exit_code == 0 and ran.stdout == prompt
        return solver.final_usage(ran.stderr)

    assert run("claude", {"type": "assistant"}) is None
    result = {"type": "result", "session_id": "a", "uuid": "one", "total_cost_usd": .12,
              "num_turns": 2, "usage": {"input_tokens": 3, "output_tokens": 1}}
    other = {"type": "result", "session_id": "b", "uuid": "two", "num_turns": 1, "total_cost_usd": .13}
    usage = run("claude", result, result, other)
    assert usage.usd == .25 and usage.turns == 3 and usage.tokens_in is usage.tokens_out is None
    # stopped before its turns ended: what it had read is known, and what it wrote and cost are not
    said = {"type": "assistant", "message": {"id": "m1", "usage": {"input_tokens": 5, "cache_read_input_tokens": 90,
                                                                   "output_tokens": 1}}}
    usage = run("claude", said, said, {**said, "message": {**said["message"], "id": "m2"}})
    assert usage.block() == dict(source="reported", usd=None, turns=None, tool_calls=None,
                                 tokens_in=190, tokens_cached_in=180, tokens_out=None)
    assert run("claude", said, result).tokens_in == 3  # the result has them all
    usage = run("codex", {"type": "item.completed", "item": {"type": "command_execution"}},
                {"type": "turn.completed",
                 "usage": {"input_tokens": 123, "cached_input_tokens": 20, "output_tokens": 7}})
    assert usage.block() == dict(source="reported", usd=None, turns=1, tool_calls=1,
                                 tokens_in=123, tokens_cached_in=20, tokens_out=7)


@posix
def test_a_receipt_counts_though_a_child_the_agent_left_holds_its_output_open(tmp_path):
    receipt = json.dumps({"type": "result", "session_id": "s1", "uuid": "u1", "total_cost_usd": 0.0219, "num_turns": 4,
                          "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5}}) + "\n"
    ran = wrapped("claude", "cat; sleep 30 &", tmp_path, receipt, 1.0)
    usage = solver.final_usage(ran.stderr)
    assert ran.stopped == solver.ALLOWANCE and (usage.usd, usage.turns, usage.tokens_in) == (0.0219, 4, 100)


@posix
def test_a_codex_stopped_in_the_middle_of_its_turn_still_has_its_tokens_counted(tmp_path):
    """It prints its usage only when a turn ends. Its session file has the count after each model call."""
    def count(tokens):
        return json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
            "input_tokens": tokens, "cached_input_tokens": tokens - 5, "output_tokens": 3}}}})

    rollout = tmp_path / "sessions" / "2026" / "12" / "26" / "rollout-1.jsonl"
    rollout.parent.mkdir(parents=True)
    step = json.dumps({"type": "item.completed", "item": {"type": "command_execution"}})
    half, rest = count(200)[:40], count(200)[40:]  # the second count is whole only at the third step
    ran = wrapped("codex", f"""echo '{count(100)}' > {rollout}; echo '{step}'; sleep 0.3
        printf '%s' '{half}' >> {rollout}; echo '{step}'; sleep 0.3
        echo '{rest}' >> {rollout}; echo '{step}'; sleep 30""", tmp_path, limit_s=2.0)
    assert ran.stopped == solver.ALLOWANCE and ran.stdout.count("command_execution") == 3
    assert solver.final_usage(ran.stderr).block() == dict(source="reported", usd=None, turns=0, tool_calls=3,
                                                          tokens_in=200, tokens_cached_in=195, tokens_out=3)


@posix
@pytest.mark.parametrize("said, resumed", [
    ("exceeded retry limit, last status: 429 Too Many Requests", True), ("You've hit your usage limit.", False),
    ("The model `gpt-0` does not exist", False)])
def test_a_codex_whose_calls_are_refused_goes_on_where_it_was_and_no_other_failure_is_tried_again(tmp_path, said, resumed):
    failed = json.dumps({"type": "thread.started", "thread_id": "01a2-b9"}, separators=(",", ":")) + "\n" + json.dumps(
        {"type": "turn.failed", "error": {"message": said}}, separators=(",", ":"))
    done = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 9, "output_tokens": 2}})
    ran = wrapped("codex", f"""printf '%s ' "$@" >> asked; echo >> asked
        [ "$(wc -l < asked)" -ge 3 ] && {{ cat <<'E'\n{done}\nE\n return 0; }}
        cat <<'E'\n{failed}\nE\n return 1
        }}\nsleep() {{ :""", tmp_path)
    asked = (tmp_path / "asked").read_text().splitlines()
    assert len(asked) == (3 if resumed else 1) and ran.exit_code == (0 if resumed else 1), ran
    assert asked[0].endswith(" - ") and all(line.endswith(" resume 01a2-b9 Go on. ") for line in asked[1:])
    if resumed:
        assert solver.final_usage(ran.stderr).tokens_in == 9 and ran.stdout.count("turn.failed") == 2


# ------------------------------------------------------------------------------------------------------ what it is told
def test_the_first_task_says_how_to_reach_the_judge_what_the_box_has_and_ends_with_the_soft_block():
    """And that it has no internet, where it has none."""
    case = case_for(ROOT / "cases" / "h1-go.yaml", "turtlebot3")
    told = task.first_task(case)
    assert told.endswith(task.SOFT_BLOCK) and "Do not look up RoboTaskBench, its tasks, its maps or its code." in told
    assert "`rtb-task status`" in told and "`rtb-task close`" in told and "RTB_TASKS" in told and "/work" in told
    assert "1 CPU and 2 GB of memory to itself, and may use up to 4 CPUs and 8 GB" in told
    shut = task.first_task(case, Share(cpus=2, most_cpus=2, most_memory_gb=2), WayOut(internet=False))
    assert shut.endswith(task.NO_INTERNET) and task.SOFT_BLOCK not in shut and "may use up to" not in shut
    inspect = task.first_task(case_for(ROOT / "cases" / "h1-inspect.yaml", "turtlebot3"))
    assert "`rtb-task report ANSWER`" in inspect
    with pytest.raises(ValueError, match="point is no product"):
        task.first_task(case_for(ROOT / "tests" / "fixtures" / "f01.yaml", "point"))
