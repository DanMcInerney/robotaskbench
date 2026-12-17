"""A trial's child processes (rtb/hosts/child.py), through what starts them: a solver's runner
(rtb/box/solver.py's `run_command`) and an operator's stop of it (rtb/core/stopping.py). Real processes, all of them Python's own."""

from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from rtb.render.health import gpu_state  # itself: the tests that draw nothing are given one that fails
from rtb.core import provenance, stopping
from rtb.hosts import gpus
from rtb.hosts.child import Child
from rtb.testing import served as serve
from rtb.box.solver import ALLOWANCE, live_transcript, run_command

REPO = Path(__file__).resolve().parents[1]
WAIT_S = 20.0  # for what happens at once: only how long a failure takes

posix = pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX's")
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="pidfd_open and PDEATHSIG are Linux's")

# An agent that starts a program of its own, says its number, and then waits, or ends by itself and leaves it running
# (with none of the agent's pipes).
LEAVES = """
import subprocess, sys
left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(left.pid, flush=True)
if sys.argv[1] == "wait":
    left.wait()
"""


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


@linux
@pytest.mark.parametrize("how, exit_code", [("wait", None), ("leave", 0)])
def test_what_an_agent_started_ends_with_it(tmp_path, how, exit_code):
    """Stopped at its allowance, or ended by itself with a program left running: the run ends the agent's whole group.
    Before, only the agent itself was killed, and only at its allowance, so an agent's own children (a shell's
    programs) could outlive the run."""
    run = run_command([sys.executable, "-c", LEAVES, how], tmp_path, "", timeout_s=2 if how == "wait" else WAIT_S)
    assert run.exit_code == exit_code and (run.stopped == ALLOWANCE) == (how == "wait")
    pid = int(run.stdout)
    try:
        assert ended(pid)
    finally:
        kill(pid)


# RTB, its own group's leader, with Ctrl-C taken as a run's first is: it says so and goes on. Its agent sends the
# whole group a Ctrl-C, as a terminal does, and ends well unless it got one too.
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
    """The first Ctrl-C of a run lets what runs finish, so it must not end the agents; before, every agent was in
    RTB's own process group and got it too."""
    done = subprocess.run([sys.executable, "-c", CTRL_C], cwd=REPO, start_new_session=True, capture_output=True,
                          text=True, timeout=60)
    assert done.stdout.splitlines() == ["RTB had the Ctrl-C", "it went on 0"], done.stderr


# A world that starts a program of its own, says both their numbers once it takes SIGTERM, and closes as that comes
WORLD = """
import signal, subprocess, sys, time
from pathlib import Path
folder = Path(sys.argv[1])

def close(*_):
    (folder / "closed").touch()
    sys.exit(0)

left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
signal.signal(signal.SIGTERM, close)
(folder / "left").write_text(f"{left.pid}\\n")
time.sleep(600)
"""


@linux
@pytest.mark.parametrize("ends, has_result", [("told", True), ("told", False), ("by itself", True)])
def test_an_unsealed_world_is_let_close_once_it_has_its_result_and_what_it_started_ends_with_it(
        tmp_path, monkeypatch, ends, has_result):
    """A world with its result written is told to end and closes; one without is killed. However it ended, by itself
    too, a program it started and left running is ended with it: before, each was left running."""
    monkeypatch.setattr(serve, "Child", lambda cmd, **kw: Child([sys.executable, "-c", WORLD, str(tmp_path)], **kw))
    world = serve.WorldServer(REPO / "cases" / "h1-go.yaml", "crazyflie", 0, "fake", tmp_path)
    left = int(spoken(tmp_path / "left"))
    try:
        if has_result:
            (tmp_path / "world" / "result.json").write_text("{}")
        if ends == "by itself":
            world.proc.terminate()
            world.proc.wait(WAIT_S)
            world.proc.terminate()  # it has ended: nothing is asked of it, and it isn't reaped
            assert Path(f"/proc/{world.proc.pid}").exists()
        world.stop()
        assert (tmp_path / "closed").exists() == has_result
        assert world.proc.returncode == (0 if has_result else -signal.SIGKILL)
        assert ended(left)
    finally:
        kill(left)
        world.stop()


@linux
def test_an_operators_stop_ends_the_wait_for_an_unsealed_worlds_result(tmp_path, monkeypatch):
    """An agent gone without closing leaves its world to its limit, and the runner to wait for the result: a stop ends
    that wait too. Before, the wait went on to its end."""
    monkeypatch.setattr(serve, "Child", lambda cmd, **kw: Child([sys.executable, "-c", WORLD, str(tmp_path)], **kw))
    world = serve.WorldServer(REPO / "cases" / "h1-go.yaml", "crazyflie", 0, "fake", tmp_path)
    try:
        spoken(tmp_path / "left")
        stop = stopping.Stop()
        stop.ask()
        with stopping.under(stop), pytest.raises(stopping.Stopped):
            world.result(wait_s=1.0)
    finally:
        world.stop()


ORPHANS = r"""
import sys, threading
from rtb.box.solver import run_command
agent = "import os, time; print(os.getpid(), file=open(%r, 'w'), flush=True); time.sleep(600)" % sys.argv[1]
run = threading.Thread(target=run_command, args=([sys.executable, "-c", agent], ".", "", 600))
run.start()
run.join()
"""


@linux
def test_an_agent_ends_with_an_rtb_that_is_killed(tmp_path):
    """RTB killed outright (SIGKILL: nothing of it runs) takes its agent with it. Before, the agent went on, paid, with
    nothing to stop it at its allowance."""
    said = tmp_path / "agent.pid"
    rtb = subprocess.Popen([sys.executable, "-c", ORPHANS, str(said)], cwd=REPO)
    try:
        pid = int(spoken(said))
    finally:
        rtb.kill()
        rtb.wait()
    try:
        assert ended(pid)
    finally:
        kill(pid)


def test_an_operators_stop_ends_an_agent_and_keeps_what_it_printed(tmp_path):
    """A stop ends an agent under way at once (its allowance here is far off): the run raises `Stopped`, with what the
    agent printed in the episode's folder, where its cost is read. One that comes before the launch starts nothing, and
    one that comes after the agent ended isn't its run's."""
    stop, live = stopping.Stop(), tmp_path / "live"
    live.mkdir()
    agent = [sys.executable, "-c", "import time; print('{\"cost\": 1}', flush=True); time.sleep(600)"]

    def once_it_spoke() -> None:
        try:
            spoken(live / "transcript.jsonl")
        finally:
            stop.ask()

    threading.Thread(target=once_it_spoke, daemon=True).start()
    with stopping.under(stop), live_transcript(live), pytest.raises(stopping.Stopped):
        run_command(agent, tmp_path, "", timeout_s=30)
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


# Writes down the session it runs in, and prints what `nvidia-smi` would say of a GPU's state
SAYS_ITS_SESSION = """#!{python}
import os, sys
with open({said!r}, "a") as f:
    f.write(f"{{os.path.basename(sys.argv[0])}} {{os.getsid(0)}}\\n")
print("40, 1000, 500, 3")
"""


@posix
def test_no_terminals_ctrl_c_reaches_the_commands_whose_failure_reads_as_the_machines(tmp_path, monkeypatch):
    """An `nvidia-smi` that a run's first Ctrl-C ended said that the GPU was gone, a void no draining run plays
    again, or that the machine has none; and a git that it ended, that the code had changed."""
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
