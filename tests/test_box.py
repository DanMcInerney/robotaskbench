"""The solver's box (rtb/box/) and the trial's life (rtb/trial/life.py), with no Docker: a box's way out and its
fence, what names RTB in a record, a solver as a run names it and its command's run, its logins as named and
checked, the first task's text, and the one table a trial's life moves by."""

import json
import os
import sys
from pathlib import Path

import pytest

from rtb.box import login, network, note, solver, task
from rtb.box.network import Reach, WayOut
from rtb.box.share import Share
from rtb.box.solver import Solver
from rtb.core import lifeline
from rtb.core.pairs import case_for
from rtb.trial.classify import classify
from rtb.trial import life as L

ROOT = Path(__file__).resolve().parents[1]


def test_a_box_has_the_internet_by_default_behind_a_fence_and_the_addresses_its_run_names():
    """The way out (rtb/box/network.py): the internet through the proxy unless a run says none; `reach` entries, each
    an exception to the fence, let out before every private address is refused; with no internet, nothing else at all;
    and a name where an address must be is refused, since nothing could hold it to the fence."""
    default, shut = WayOut(), WayOut.of(False)
    assert (default.proxied, default.name, shut.proxied, shut.name) == (True, "internet", False, "none")
    assert default.env("10.0.0.7") == {"HTTPS_PROXY": "http://proxy:8888", "HTTP_PROXY": "http://proxy:8888",
                                       "NO_PROXY": "10.0.0.7,localhost,127.0.0.1"} and shut.env("10.0.0.7") == {}
    served = WayOut.of(False, ["host:8000", "192.168.1.20:11434", "host:8000"])
    assert served.reach == (Reach("host", 8000), Reach("192.168.1.20", 11434)) and served.to_host
    assert (served.name, served.proxied, WayOut.of(True, ["10.1.2.3:80"]).name) == ("reach", True, "internet+reach")
    rules = [" ".join(rule) for rule in network.fence_rules(["192.168.65.7"], served, "172.17.0.1")]
    let = [i for i, r in enumerate(rules) if r.endswith("ACCEPT")]
    refused = [i for i, r in enumerate(rules) if r.endswith("REJECT")]
    assert max(let) < min(refused)  # what is let out is let out first
    assert "-A OUTPUT -p tcp -d 172.17.0.1 --dport 8000 -j ACCEPT" in rules  # this machine, by its address there
    assert "-A OUTPUT -p tcp -d 192.168.1.20 --dport 11434 -j ACCEPT" in rules
    assert all(f"-A OUTPUT -d {net} -j REJECT" in rules for net in network.PRIVATE)
    assert rules[-1] == "-A OUTPUT -j REJECT"  # no internet: nothing else leaves
    assert " ".join(network.fence_rules([], WayOut())[-1]) != "-A OUTPUT -j REJECT"  # with it, the public rest does
    with pytest.raises(ValueError, match="this machine's address"):
        network.fence_rules([], served)
    files = network.reach_files(served.reach)
    assert files[network.REACH_ALLOW] == ("^(http://)?host\\.docker\\.internal:8000(/|$)\n"
                                           "^(http://)?192\\.168\\.1\\.20:11434(/|$)\n")
    assert "FilterDefaultDeny Yes" in files[network.REACH_CONFIG] and "ConnectPort 11434" in files[network.REACH_CONFIG]
    assert network.host_address("127.0.0.1 localhost\n172.17.0.1\thost.docker.internal\n") == "172.17.0.1"
    for wrong, why in (("models.example:443", "IPv4 address"), ("10.0.0.1", "ADDRESS:PORT"), ("host:0", "ADDRESS:PORT"),
                       ("::1:80", "IPv4 address")):
        with pytest.raises(ValueError, match=why):
            Reach.of(wrong)
    with pytest.raises(ValueError, match="a list of ADDRESS:PORT"):
        WayOut.of(True, "host:8000")


def test_what_names_rtb_is_listed_in_the_record_and_scores_nothing():
    """The soft block's third part (rtb/box/note.py): a line a solver printed and a host it asked its proxy for that
    name RoboTaskBench are kept as they were, with a note; the run stays valid, and no fault is scored."""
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
    assert record["valid"] and record["solver_faults"] == [] and record["names_rtb"] == found
    assert any("names RoboTaskBench (1 printed, 1 asked)" in said and "changes no score" in said
               for said in record["notes"])
    clean = {"problems": [], "notes": []}
    classify(clean, {"success": True, "client_connected": True}, "all done\n", "")
    assert clean == {"problems": [], "notes": [], "solver_faults": [], "metrics": {}, "valid": True,
                     "result": {"success": True, "client_connected": True}}
    silent = {"problems": [], "notes": []}
    classify(silent, None, None)  # a solver that left nothing, and a world that left no result
    assert silent["problems"] == ["no transcript", "no result from serve"] and silent["cost"]["source"] == "none"


def test_a_solver_is_an_image_and_a_command_and_its_secrets_stay_out_of_what_is_kept(tmp_path, monkeypatch):
    """A solver as a run names it (rtb/box/solver.py): its command split as a shell would, its keys checked, a secret
    that isn't set refused before anything starts. Its run is one `docker exec` in its box's `/work`, each variable by
    value and each secret by name alone; a secret's value is replaced in the transcript, as it comes and as kept."""
    mine = Solver.of({"name": "mine", "image": "mine:1", "command": "python3 solve.py --note 'two words'",
                      "env": {"MODEL": "small"}, "internet": False, "reach": ["host:8000"]})
    assert mine.command == ["python3", "solve.py", "--note", "two words"] and mine.way_out.name == "reach"
    assert mine.box_share == Share() and solver.image_of(mine) == "mine:1"
    for wrong, why in (({"name": "x", "harness": "claude"}, "no key harness; its keys are name, image, command"),
                       ({"name": "x", "command": "go 'home"}, "No closing quotation"),
                       ({"name": "x", "secrets": ["RTB_TEST_NO_SUCH_KEY"]}, "secrets not in the environment"),
                       ({"name": "x", "env": {"1BAD": "v"}}, "no environment variable's name"),
                       ({"name": "x", "secrets": ["A"], "env": {"A": "v"}}, "both secrets and env"),
                       ({"name": "x", "share": {"cpus": 0}}, "positive number"),
                       ({"name": "x", "reach": ["example.com:80"]}, "IPv4 address"),
                       ({"image": "i"}, "name: it must be given")):
        with pytest.raises(ValueError, match=why):
            Solver.of(wrong)

    monkeypatch.setenv("RTB_TEST_SHORT", "s3cr3t")  # it would be replaced inside other text too: refused
    with pytest.raises(ValueError, match=r"solver x: secrets \['RTB_TEST_SHORT'\] are each under 16 characters"):
        Solver.of({"name": "x", "secrets": ["RTB_TEST_SHORT"]})
    monkeypatch.setenv("RTB_TEST_KEY", "s3cr3t-value-0123")
    keyed = Solver.of({"name": "keyed", "image": "mine:1", "command": ["go"], "secrets": ["RTB_TEST_KEY"],
                       "env": {"MODEL": "small"}})
    launched, run_command = [], solver.run_command

    def local(argv, work, prompt, timeout_s, env, most, ended):  # the solver a process of this machine's, as
        # `docker exec` starts it there
        launched.append(argv)
        return run_command([sys.executable, "-c", "import os, sys; print(sys.stdin.read().upper()); "
                            "print('my key is', os.environ['RTB_TEST_KEY'])"], work, prompt, timeout_s, env, most,
                           ended)

    monkeypatch.setattr(solver, "run_command", local)
    with solver.live_transcript(tmp_path):
        ran = solver.run(keyed, "the task", "rtb-agent-1234", 30.0)
    assert launched == [["docker", "exec", "-i", "-w", "/work", "-e", "MODEL=small", "-e", "RTB_TEST_KEY",
                         "rtb-agent-1234", "go"]]  # the secret by its name alone: its value is in no command line
    assert ran.stdout == "THE TASK\nmy key is [secret]\n" and ran.exit_code == 0 and ran.stopped is None
    assert (tmp_path / "transcript.jsonl").read_text(encoding="utf-8") == ran.stdout  # as it came, scrubbed too
    assert len(ran.times) == 2 and "s3cr3t-value-0123" not in json.dumps(ran.__dict__)


def test_a_login_is_named_checked_on_the_machine_that_lends_it_and_its_tokens_are_what_is_scrubbed(tmp_path,
                                                                                                    monkeypatch):
    """A solver's logins (rtb/box/login.py): a name RTB knows, each once; a file's check takes any it knows, and the
    machine that runs it refuses one it hasn't signed in with, naming the file it looked for. What a lent login's
    strings scrub from a transcript is each of its JSON's strings long enough to be a token, at any depth, the longest
    first, and none of its short words; of a copy read back, each that took the place of one of those (a refreshed
    token), and none of the rest the box wrote there."""
    for wrong, why in (({"name": "x", "logins": ["gemini"]}, "no login 'gemini': the logins are codex, claude-code"),
                       ({"name": "x", "logins": ["codex", "codex"]}, "each once")):
        with pytest.raises(ValueError, match=why):
            Solver.of(wrong, here=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    assert Solver.of({"name": "x", "logins": ["codex"]}, here=False).logins == ["codex"]  # a file's check
    with pytest.raises(ValueError, match="solver x: not signed in on this machine: codex .no .*codex/auth.json"):
        Solver.of({"name": "x", "logins": ["codex"]})
    (tmp_path / "codex").mkdir()
    (tmp_path / "codex" / "auth.json").write_text("{}", encoding="utf-8")
    assert Solver.of({"name": "x", "logins": ["codex"]}).logins == ["codex"]

    access, refresh, account = "a" * 40, "r" * 64, "acct-0123456789abcdef"
    given = json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": access, "refresh_token": refresh,
                                                           "ids": [account, "short"]}, "last_refresh": "2026-12-01"})
    lent = login.Lent("box", {"codex": ("/home/agent/.codex/auth.json", given.encode())})
    assert lent.words() == [refresh, access, account]
    refreshed = "n" * 50  # the box's refresh, and text of the solver's own beside it, which is no token of the login
    lent.back["codex"] = [json.dumps({"tokens": {"access_token": refreshed, "refresh_token": refresh,
                                                 "ids": [account, "short"], "mine": "the report of my run, kept"},
                                      "notes": ["the first line of my report"]}).encode()]
    assert lent.words() == [refresh, refreshed, access, account]


def test_a_login_the_box_refreshed_is_given_back_each_time_it_changed_and_kept_where_this_machine_signed_in_again(
        tmp_path, monkeypatch):
    """rtb/box/login.py's `give_back`, as a trial calls it as its solver's run ends and again once nothing runs in its
    box: the box's copy takes this machine's place where it changed since it was last read and this machine's is as
    that left it; one read again as it was gives nothing back; and where this machine signed in again meanwhile, its
    own is kept and the note says so."""
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(login, "lock_path", lambda: tmp_path / "logins.lock")
    here = tmp_path / "codex" / "auth.json"
    here.parent.mkdir()
    given, first, second = (json.dumps({"t": c * 20}).encode() for c in "abc")
    here.write_bytes(given)
    copies = []
    monkeypatch.setattr(login, "_read_back", lambda box, inside: copies.pop(0))  # the box's copy, as each read finds it
    lent = login.Lent("box", {"codex": ("/home/agent/.codex/auth.json", given)})
    back = "the box refreshed its codex login: given back to this machine"
    copies[:] = [given, first, first, second]
    assert [login.give_back(lent) for _ in range(4)] == [[], [back], [], [back]]  # as lent; refreshed; read again
    assert here.read_bytes() == second and here.stat().st_mode & 0o777 == 0o600
    assert sorted(lent.words()) == ["a" * 20, "b" * 20, "c" * 20]  # each token it held, scrubbed
    here.write_bytes(b'{"signed": "in again"}')
    copies[:] = [json.dumps({"t": "d" * 20}).encode()]
    assert login.give_back(lent) == ["the box refreshed its codex login while this machine's changed too: this "
                                     "machine's is kept"]
    assert here.read_bytes() == b'{"signed": "in again"}'


def test_what_a_trial_keeps_is_scrubbed_of_its_secrets_and_logins_and_what_cannot_be_is_named(tmp_path, monkeypatch):
    """rtb/box/scrub.py: the words are each secret's value and each login's strings, as lent and as read back (one the
    box refreshed); every file of a trial's folder that holds one is rewritten with `[secret]` in its place, its mode
    kept, and the record with it; a file in a folder this process may not write in is named instead."""
    from rtb.box import scrub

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


def test_the_first_task_says_how_to_reach_the_judge_what_the_box_has_and_ends_with_the_soft_block():
    """What a solver is told (rtb/box/task.py): its task, the task channel's command, `/work`, its share of the
    machine, and last the soft block, or that it has no internet. Nothing of the bridge's own verbs, and nothing of a
    robot that is no product."""
    case = case_for(ROOT / "cases" / "h1-go.yaml", "turtlebot3")
    told = task.first_task(case)
    assert told.endswith(task.SOFT_BLOCK) and "Do not look up RoboTaskBench, its tasks, its maps or its code." in told
    assert "`rtb-task status`" in told and "`rtb-task close`" in told and "RTB_TASKS" in told and "/work" in told
    assert "1 CPU and 2 GB of memory to itself, and may use up to 4 CPUs and 8 GB" in told
    assert "RTB_ENDPOINT" not in told and "ZeroMQ" not in told and "`observe`" not in told
    shut = task.first_task(case, Share(cpus=2, most_cpus=2, most_memory_gb=2), WayOut(internet=False))
    assert shut.endswith(task.NO_INTERNET) and task.SOFT_BLOCK not in shut and "may use up to" not in shut
    inspect = task.first_task(case_for(ROOT / "cases" / "h1-inspect.yaml", "turtlebot3"))
    assert "`rtb-task report ANSWER`" in inspect
    with pytest.raises(ValueError, match="point is no product"):
        task.first_task(case_for(ROOT / "tests" / "fixtures" / "f01.yaml", "point"))


def test_a_trials_life_moves_by_its_one_table_and_every_move_is_a_line_of_its_events(tmp_path):
    """rtb/trial/life.py: `Admitted`, `Booting(n)`, `Held`, `Running(k)`, `Settling`, `Judged`, `Gone`, moved by `to`
    alone and written, with what goes with a move, into `events.jsonl`; a boot is tried once more and no more, a task
    follows the one before it, a call out of its turn is refused by name, and nothing moves a trial that is gone."""
    life = L.Life(tmp_path, "the trial of t")
    life.require("__enter__", L.Made)
    with pytest.raises(RuntimeError, match="the trial of t.box: refused while Made"):
        life.require("box", *L.OPEN)
    for state, said in ((L.Admitted(), {"trial": "ab12"}), (L.Booting(1), {}), (L.Booting(2), {}), (L.Running(1), {}),
                        (L.Running(2), {}), (L.Settling(), {}), (L.Judged({"success": True}), {"void": "cut_missed"}),
                        (L.Gone(), {})):
        life.to(state, **said)
    assert life.gone and not life.open
    events = lifeline.read(tmp_path)
    assert [(e["state"], e.get("n"), e.get("k")) for e in events] == [
        ("admitted", None, None), ("booting", 1, None), ("booting", 2, None), ("running", None, 1),
        ("running", None, 2), ("settling", None, None), ("judged", None, None), ("gone", None, None)]
    assert all(e["by"] == "trial" and isinstance(e["at"], float) for e in events)
    assert events[0]["trial"] == "ab12" and events[6]["void"] == "cut_missed" and "result" not in events[6]
    for old, new in ((L.Booting(2), L.Booting(3)), (L.Booting(1), L.Booting(1)), (L.Running(1), L.Running(3)),
                     (L.Admitted(), L.Running(1)), (L.Judged({}), L.Running(1)), (L.Gone(), L.Admitted()),
                     (L.Made(), L.Booting(1))):
        life.state = old
        with pytest.raises(RuntimeError, match="no move from"):
            life.to(new)
    stepped = L.Life(tmp_path / "stepped")  # a world whose clock waits for a first word is held until it is given
    (tmp_path / "stepped").mkdir()
    for state in (L.Admitted(), L.Booting(1), L.Held(), L.Running(1), L.Judged({}), L.Gone()):
        stepped.to(state)
    lifeline.append(tmp_path / "stepped", "world", "running", k=2, t=31.5)  # the world's own line, in the same file
    assert lifeline.read(tmp_path / "stepped")[-1] == {**lifeline.read(tmp_path / "stepped")[-1], "by": "world", "k": 2}
    (tmp_path / "stepped" / lifeline.NAME).write_text('{"state": "admitted"}\n{"half', encoding="utf-8")
    assert lifeline.read(tmp_path / "stepped") == [{"state": "admitted"}] and lifeline.read(tmp_path / "none") == []


def test_solver_presets_resolve_claude_codex_dev_and_policy_without_docker(tmp_path, monkeypatch):
    """Built-in solver presets (rtb/box/presets.py): `claude-code`, `codex`, `./dir --dev`, and `policy://HOST:PORT`
    compile to standard `Solver` instances using RTB's own agent image (`image=None`)."""
    from rtb.box import presets

    # Regular Docker image names return None so callers treat them as images
    assert presets.resolve("my-solver:latest") is None

    # Local path without --dev is refused clearly
    with pytest.raises(ValueError, match="pass `--dev`"):
        presets.resolve("./my-solver")

    # --dev directory with solve.py or direct script file mounts RO and marks unsealed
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

    # claude-code picks up ANTHROPIC_API_KEY or login
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-0123456789abcdef")
    monkeypatch.setenv("MODEL", "haiku")
    monkeypatch.setenv("EFFORT", "xhigh")
    cc = presets.resolve("claude-code")
    assert cc is not None and cc.name == "claude-code" and cc.image is None
    assert cc.secrets == ["ANTHROPIC_API_KEY"] and cc.env["MODEL"] == "haiku" and not cc.unsealed

    assert cc.env["EFFORT"] == "xhigh"
    assert presets.resolve("claude-code", env={"EFFORT": "high"}).env["EFFORT"] == "high"

    # codex picks up login or OPENAI_API_KEY
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))
    (tmp_path / "codex_home").mkdir()
    (tmp_path / "codex_home" / "auth.json").write_text("{}", encoding="utf-8")
    cx = presets.resolve("codex")
    assert cx is not None and cx.name == "codex" and cx.logins == ["codex"] and cx.image is None

    # policy://HOST:PORT builds a no-internet box reaching ONLY that single endpoint
    pol = presets.resolve("policy://localhost:8765/step")
    assert pol is not None and pol.image is None and pol.internet is False
    assert pol.reach == ["host:8765"] and pol.way_out.name == "reach"
    assert pol.env["POLICY_URL"] == "http://host.docker.internal:8765/step"
    assert pol.command == ["python3", "-c", presets.POLICY_SCRIPT]

    pol_ip = presets.resolve("policy://192.168.0.50:9000")
    assert pol_ip is not None and pol_ip.reach == ["192.168.0.50:9000"]
    assert pol_ip.env["POLICY_URL"] == "http://192.168.0.50:9000/act"

    with pytest.raises(ValueError, match="IPv4 address"):
        presets.resolve("policy://example.com:8000")
    with pytest.raises(ValueError, match="port"):
        presets.resolve("policy://localhost")


def test_final_usage_accepts_only_complete_bounded_costs(tmp_path):
    from rtb.bench.report import measured_usd
    from rtb.trial.play import _kept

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


@pytest.mark.skipif(os.name != "posix", reason="the agent wrappers use a POSIX shell")
@pytest.mark.parametrize("effort", ["", "xhigh", "high --other-flag"])
def test_claude_effort_is_optional_and_is_one_argument(tmp_path, effort):
    from rtb.box.presets import CLAUDE_CODE_SCRIPT

    cmd = ["sh", "-c", 'claude() { printf "%s\\n" "$@"; }\n' + CLAUDE_CODE_SCRIPT]
    ran = solver.run_command(cmd, tmp_path, "", 10, {"PATH": "/usr/bin:/bin", "EFFORT": effort})
    args = ran.stdout.splitlines()
    assert ran.exit_code == 0 and args[args.index("--model") + 1] == "haiku"
    assert args[1:args.index("--dangerously-skip-permissions")] == (["--effort", effort] if effort else [])


@pytest.mark.skipif(os.name != "posix", reason="the agent wrappers use a POSIX shell")
def test_coding_agent_receipts_count_once_and_keep_unmeasured_fields_unknown(tmp_path):
    from rtb.box import presets

    def run(name, script, *events):
        prompt = "".join(json.dumps(event) + "\n" for event in events)
        cmd = ["sh", "-c", name + "() { cat; }\n" + script]
        ran = solver.run_command(cmd, tmp_path, prompt, 10, {"PATH": "/usr/bin:/bin"})
        assert ran.exit_code == 0 and ran.stdout == prompt
        return solver.final_usage(ran.stderr)

    assert run("claude", presets.CLAUDE_CODE_SCRIPT, {"type": "assistant"}) is None
    result = {"type": "result", "session_id": "a", "uuid": "one", "total_cost_usd": .12,
              "num_turns": 2, "usage": {"input_tokens": 3, "output_tokens": 1}}
    other = {"type": "result", "session_id": "b", "uuid": "two", "num_turns": 1, "total_cost_usd": .13}
    usage = run("claude", presets.CLAUDE_CODE_SCRIPT, result, result, other)
    assert usage.usd == .25 and usage.turns == 3 and usage.tokens_in is usage.tokens_out is None
    usage = run("codex", presets.CODEX_SCRIPT, {"type": "item.completed", "item": {"type": "command_execution"}},
                {"type": "turn.completed", "usage": {"input_tokens": 123, "cached_input_tokens": 20, "output_tokens": 7}})
    assert usage.block() == dict(source="reported", usd=None, turns=1, tool_calls=1,
                                 tokens_in=123, tokens_cached_in=20, tokens_out=7)


@pytest.mark.skipif(os.name != "posix", reason="the agent wrappers use a POSIX shell")
def test_coding_agent_wrappers_emit_receipts_live_when_background_child_holds_stdout_open(tmp_path):
    """If the coding agent leaves a background child holding stdout open or is stopped mid-run after a receipt arrives,
    streaming rtb-final-usage preserves measured usage instead of waiting for pipe EOF."""
    from rtb.box import presets

    claude_event = json.dumps({
        "type": "result", "session_id": "s1", "uuid": "u1", "total_cost_usd": 0.0219,
        "num_turns": 4, "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5},
    }) + "\n"
    cmd_claude = ["sh", "-c", "claude() { cat; sleep 30 & }\n" + presets.CLAUDE_CODE_SCRIPT]
    ran_claude = solver.run_command(cmd_claude, tmp_path, claude_event, 1.0, {"PATH": "/usr/bin:/bin"})
    assert ran_claude.stopped == solver.ALLOWANCE
    usage_claude = solver.final_usage(ran_claude.stderr)
    assert usage_claude is not None and usage_claude.usd == pytest.approx(0.0219)
    assert usage_claude.turns == 4 and usage_claude.tokens_in == 100 and usage_claude.tokens_out == 5

    codex_events = (
        json.dumps({"type": "item.completed", "item": {"type": "command_execution"}}) + "\n"
        + json.dumps({"type": "turn.completed",
                      "usage": {"input_tokens": 50, "cached_input_tokens": 10, "output_tokens": 8}}) + "\n"
    )
    cmd_codex = ["sh", "-c", "codex() { cat; sleep 30 & }\n" + presets.CODEX_SCRIPT]
    ran_codex = solver.run_command(cmd_codex, tmp_path, codex_events, 1.0, {"PATH": "/usr/bin:/bin"})
    assert ran_codex.stopped == solver.ALLOWANCE
    usage_codex = solver.final_usage(ran_codex.stderr)
    assert usage_codex is not None
    assert usage_codex.block() == dict(source="reported", usd=None, turns=1, tool_calls=1,
                                       tokens_in=50, tokens_cached_in=10, tokens_out=8)
