"""A solver's program as a trial runs it (rtb/box/solver.py's `run_command`, rtb/hosts/child.py): what it printed is
kept, and nothing of it outlives its run, however that ends. Real processes, all of them Python's own."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rtb.box import solver
from rtb.box.solver import ALLOWANCE, ENDED, LINE_CHARS, run_command
from rtb.core import provenance, stopping
from rtb.hosts import child, gpus
from rtb.render.health import gpu_state  # itself: the tests that draw nothing are given one that fails

REPO = Path(__file__).resolve().parents[1]
WAIT_S = 20.0  # for what happens at once: only how long a failure takes

posix = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX's")
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="pidfd_open and PDEATHSIG are Linux's")


def ended(pid: int) -> bool:
    """Whether the process ends (one that has ended and been reaped has)."""
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        return True
    try:
        return bool(select.select([fd], [], [], WAIT_S)[0])
    finally:
        os.close(fd)


def kill(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def spoken(path: Path) -> str:
    """The file's text, once it has a whole line."""
    pause = threading.Event()
    for _ in range(int(WAIT_S / 0.02)):
        if path.exists() and (text := path.read_text(encoding="utf-8")).endswith("\n"):
            return text
        pause.wait(0.02)
    raise AssertionError(f"nothing in {path}")


# ------------------------------------------------------------------------------------------------------ what it printed
PRINTS = """
import sys, time
sys.stderr.write("e" * 1_000_000)  # more than a pipe holds, before the prompt is read
sys.stderr.flush()
prompt = sys.stdin.read()
for n in range(3):
    print('{"n": %d, "prompt": %d}' % (n, len(prompt)), flush=True)
    time.sleep(0.3)
sys.stdout.buffer.write('{"crlf": 1}\\r\\n{"last": "no newline \\u00e9"}'.encode())
sys.stdout.flush()
if "stall" in prompt:
    time.sleep(60)
"""


def printed(prompt: str) -> list[str]:
    return [f'{{"n": {n}, "prompt": {len(prompt)}}}\n' for n in range(3)] + ['{"crlf": 1}\n',
                                                                               '{"last": "no newline é"}']


@pytest.mark.parametrize("ends", ["by itself", "at its allowance", "with its trial"])
def test_what_an_agent_printed_is_kept_as_it_came_however_it_ends(tmp_path, monkeypatch, ends):
    """With when each line came, and in its `live` folder as it comes, scrubbed there. Its trial's end stops an agent
    that thinks on, a grace later."""
    monkeypatch.setattr(solver, "ENDED_GRACE_S", 0.5)
    prompt, over = "p" * 300_000 + ("" if ends == "by itself" else "stall"), threading.Event()
    if ends == "with its trial":
        said = tmp_path / "transcript.jsonl"

        def close() -> None:  # once it has printed all, while it thinks on
            while not (said.exists() and "crlf" in said.read_text(encoding="utf-8")):
                time.sleep(0.02)
            over.set()

        threading.Thread(target=close, daemon=True).start()
    began = time.time()
    run = run_command([sys.executable, "-c", PRINTS], tmp_path, prompt, timeout_s=3 if "allowance" in ends else 30,
                      live=tmp_path, ended=over, scrub=lambda text: text.replace('"n"', '"N"').replace("eee", "EEE"))
    assert began <= run.started_at < began + 1.0 and time.time() - began < 10
    assert run.stdout == "".join(printed(prompt)) and run.stderr == "e" * 1_000_000
    assert (run.stopped, run.exit_code) == {"by itself": (None, 0), "at its allowance": (ALLOWANCE, None),
                                            "with its trial": (ENDED, None)}[ends]
    assert len(run.times) == 5 and run.times == sorted(run.times)
    assert run.times[2] - run.times[0] >= 0.5  # two 0.3 s sleeps apart: stamped as they came, not at the exit
    assert (tmp_path / "transcript.jsonl").read_text(encoding="utf-8") == run.stdout.replace('"n"', '"N"')
    assert (tmp_path / "agent_stderr.txt").read_text(encoding="utf-8").startswith("EEE")
    assert len((tmp_path / "transcript.times").read_text(encoding="utf-8").splitlines()) == 5


def test_an_agent_that_ends_within_the_grace_after_its_trial_is_not_stopped(tmp_path):
    over = threading.Event()
    over.set()
    run = run_command([sys.executable, "-c", PRINTS], tmp_path, "", timeout_s=30, ended=over)
    assert run.stopped is None and run.stdout == "".join(printed(""))


FLOODS = """
import sys
for stream in (sys.stdout, sys.stderr):
    stream.write("short\\n" + "x" * 3_000_000 + "\\n" + "more\\n" * 200_000)
"""


def test_of_each_stream_an_agent_floods_the_first_is_kept_and_the_rest_read_and_dropped(tmp_path):
    """The rest is in neither RTB's memory nor the run's folder, and the agent isn't stalled. A long line is cut, and
    many short ones stop sooner, as each takes memory beside its text."""
    each = len("short\n") + 3_000_001 + 5 * 200_000
    run = run_command([sys.executable, "-c", FLOODS], tmp_path, "", timeout_s=30, most=1_000_000, live=tmp_path)
    assert run.exit_code == 0 and run.stdout == "short\n" + "x" * (1_000_000 - len("short\n") - LINE_CHARS)
    assert len(run.stderr) == 1_000_000 and len(run.times) == 2
    assert run.dropped == 2 * each - len(run.stdout) - len(run.stderr)
    assert (tmp_path / "transcript.jsonl").read_text() == run.stdout
    run = run_command([sys.executable, "-c", "print('y\\n' * 100_000)"], tmp_path, "", timeout_s=30, most=1_000_000)
    assert len(run.times) == -(-1_000_000 // (2 + LINE_CHARS))


# -------------------------------------------------------------------------------------------------- nothing outlives it
# An agent that starts a program of its own, says its number, and waits, or ends and leaves it running
LEAVES = """
import subprocess, sys
left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(left.pid, flush=True)
if sys.argv[1] == "wait":
    left.wait()
"""


@linux
@pytest.mark.parametrize("how, exit_code", [("wait", None), ("leave", 0)])
def test_what_an_agent_started_ends_with_it(tmp_path, how, exit_code):
    """Stopped at its allowance, or ended by itself with a program left running."""
    run = run_command([sys.executable, "-c", LEAVES, how], tmp_path, "", timeout_s=2 if how == "wait" else WAIT_S)
    assert run.exit_code == exit_code and (run.stopped == ALLOWANCE) == (how == "wait")
    pid = int(run.stdout)
    try:
        assert ended(pid)
    finally:
        kill(pid)


@linux
def test_an_agent_ends_with_an_rtb_that_is_killed(tmp_path):
    """Killed outright (SIGKILL), when nothing of RTB runs to stop it."""
    said = tmp_path / "agent.pid"
    agent = f"import os, time; print(os.getpid(), file=open({str(said)!r}, 'w'), flush=True); time.sleep(600)"
    rtb = subprocess.Popen([sys.executable, "-c", "import sys; from rtb.box.solver import run_command; "
                            "run_command([sys.executable, '-c', sys.argv[1]], '.', '', 600)", agent], cwd=REPO)
    try:
        pid = int(spoken(said))
    finally:
        rtb.kill()
        rtb.wait()
    try:
        assert ended(pid)
    finally:
        kill(pid)


# RTB, its own group's leader, goes on after a Ctrl-C, as a run does after its first. Its agent sends the whole group
# one, as a terminal does, and ends well unless it got it too.
CTRL_C = r"""
import os, signal, sys, tempfile
from rtb.box.solver import run_command
assert os.getpgrp() == os.getpid()
signal.signal(signal.SIGINT, lambda *_: print("RTB had the Ctrl-C", flush=True))
agent = "import os, signal, time; os.killpg(%d, signal.SIGINT); time.sleep(0.3); print('it went on')" % os.getpid()
run = run_command([sys.executable, "-c", agent], tempfile.gettempdir(), "", timeout_s=20)
print(run.stdout.strip() or "the agent was cut short", run.exit_code, flush=True)
"""


@posix
def test_a_terminals_ctrl_c_does_not_reach_an_agent():
    """The first Ctrl-C of a run lets what runs finish."""
    done = subprocess.run([sys.executable, "-c", CTRL_C], cwd=REPO, start_new_session=True, capture_output=True,
                          text=True, timeout=60)
    assert done.stdout.splitlines() == ["RTB had the Ctrl-C", "it went on 0"], done.stderr


@posix
def test_a_signal_that_ends_a_run_ends_its_agent_wherever_it_comes(tmp_path, monkeypatch):
    """At each point of the agent's start where Python would hear it, while the thread that starts it still does, and
    while the run waits for the agent. None is left, not even unreaped."""
    waits_on = [sys.executable, "-S", "-c", "import time; time.sleep(600)"]
    made, real, runner = [], subprocess.Popen, threading.get_ident()
    during = False  # the signal is sent from the start itself

    def popen(*args, **kw):
        made.append(real(*args, **kw))
        if during:
            signal.pthread_kill(runner, signal.SIGINT)
            time.sleep(0.3)  # the start held open, so the signal finds the runner still waiting for it
        return made[-1]

    def outlived() -> list[int]:
        """The agents made that are still in the process table, running or not reaped; none is left there."""
        left = []
        while made:
            agent = made.pop()
            try:
                os.kill(agent.pid, 0)
            except ProcessLookupError:
                continue
            left.append(agent.pid)
            agent.kill()
            agent.wait()
        return left

    def signalled_at(nth: int) -> str | None:
        """The run signalled at the `nth` point it comes to: where that was, or None where it was waiting by then.
        Python hears a signal as a function begins and as a call returns, which are a profiler's events."""
        seen, where = 0, None

        def profile(frame, event, _arg):
            nonlocal seen, where
            if frame.f_code.co_filename not in (solver.__file__, child.__file__) or event not in ("call", "c_return"):
                return
            seen += 1
            waits = frame.f_code is solver._waited.__code__
            if waits or seen == nth:
                where = None if waits else f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}"
                sys.setprofile(None)
                signal.raise_signal(signal.SIGINT)

        sys.setprofile(profile)
        try:
            with pytest.raises(KeyboardInterrupt):
                run_command(waits_on, tmp_path, "", timeout_s=WAIT_S)
        finally:
            sys.setprofile(profiling)
        return where

    monkeypatch.setattr(subprocess, "Popen", popen)
    profiling, was = sys.getprofile(), signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        signalled_at(0)  # the thread that starts agents is made once in a process: each run from here has the same points
        assert not outlived()
        left, nth = [], 1
        while (where := signalled_at(nth)) is not None:
            left += [where] if outlived() else []
            nth += 1
        assert not left and not outlived(), f"signalled at these points, the run left its agent: {left}"
        assert nth > 10  # it did come to points
        during = True
        with pytest.raises(KeyboardInterrupt):
            run_command(waits_on, tmp_path, "", timeout_s=WAIT_S)
        assert not outlived(), "signalled while its agent was being started, the run left it"
        during = False
        threading.Timer(1.0, signal.pthread_kill, (runner, signal.SIGINT)).start()  # the agent long up by then
        with pytest.raises(KeyboardInterrupt):
            run_command(waits_on, tmp_path, "", timeout_s=WAIT_S)
        assert not outlived(), "signalled as it waited for its agent, the run left it"
    finally:
        signal.signal(signal.SIGINT, was)
        outlived()


def test_an_operators_stop_ends_an_agent_and_keeps_what_it_printed(tmp_path):
    """At once, with what it printed in the run's folder, where its cost is read. A stop before the launch starts
    nothing."""
    stop, live = stopping.Stop(), tmp_path / "live"
    live.mkdir()
    agent = [sys.executable, "-c", "import time; print('{\"cost\": 1}', flush=True); time.sleep(600)"]

    def once_it_spoke() -> None:
        try:
            spoken(live / "transcript.jsonl")
        finally:
            stop.ask()

    threading.Thread(target=once_it_spoke, daemon=True).start()
    with stopping.under(stop), pytest.raises(stopping.Stopped):
        run_command(agent, tmp_path, "", timeout_s=30, live=live)
    assert (live / "transcript.jsonl").read_text(encoding="utf-8") == '{"cost": 1}\n'

    began = tmp_path / "began"
    with stopping.under(stop), pytest.raises(stopping.Stopped):
        run_command([sys.executable, "-c", "import sys; open(sys.argv[1], 'w')", str(began)], tmp_path, "", 20)
    assert not began.exists()

    later = stopping.Stop()
    with stopping.under(later):
        run = run_command([sys.executable, "-c", "print('done')"], tmp_path, "", timeout_s=20)
    later.ask()
    assert run.stdout == "done\n" and run.exit_code == 0


# --------------------------------------------------------------------------------------------------- RTB's own commands
# Writes down the session it runs in, and prints what `nvidia-smi` would say of a GPU's state
SAYS_ITS_SESSION = """#!{python}
import os, sys
with open({said!r}, "a") as f:
    f.write(f"{{os.path.basename(sys.argv[0])}} {{os.getsid(0)}}\\n")
print("40, 1000, 500, 3")
"""


@posix
def test_no_terminals_ctrl_c_reaches_the_commands_whose_failure_reads_as_the_machines(tmp_path, monkeypatch):
    """An `nvidia-smi` that a Ctrl-C ended would say that the GPU is gone, and a git, that the code has changed."""
    said = tmp_path / "said"
    for name in ("nvidia-smi", "git"):
        program = tmp_path / name
        program.write_text(SAYS_ITS_SESSION.format(python=sys.executable, said=str(said)), encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    assert gpu_state()["temp_c"] == 40
    gpus._nvidia_smi()
    provenance._git(REPO, "status")
    names, sessions = zip(*(line.split() for line in said.read_text().splitlines()))
    assert names == ("nvidia-smi", "nvidia-smi", "git")
    assert len({str(os.getsid(0)), *sessions}) == 4  # each one's own, and none of them this process's
