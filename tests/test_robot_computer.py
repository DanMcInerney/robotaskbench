"""Whose files a robot's computer holds: a trial's solver finds a computer that no one has used, and inside a chain the
next assignment finds it as the last one left it. A solver has a login with `sudo` there, so each one here leaves a file
in its home, one of root's, a program running and a changed volume, and looks for them as its trial or its assignment
starts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rtb.box import presets
from rtb.kits.wire import realtime
from rtb.trial.play import play

STATION, CHAIN = "cases/h1-pickup-b.yaml", "cases/h3-find-place-place.yaml"
KITCHEN = "suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml"
LOGINS = {"so101": ("lerobot", STATION), "b601": ("rebot", STATION), "aloha": ("aloha", KITCHEN)}
LIMIT_S = 60.0

SOLVER = r"""
import json, os, subprocess, time

def tasks(op):
    return json.loads(subprocess.run(["rtb-task", op], capture_output=True, text=True).stdout)

def login(script):
    done = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "@USER@@" + os.environ["ROBOT_HOST"],
                           "bash -s"], input=script, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout.split()

LOOK = '''
test -e ~/left-behind && echo home
sudo test -e /etc/left-behind && echo sudo
pgrep -f "^left-behind" > /dev/null && echo program
test -w /run/rtb && echo volume
true
'''
LEAVE = '''
echo mine > ~/left-behind
echo mine | sudo tee /etc/left-behind > /dev/null
setsid nohup bash -c "exec -a left-behind sleep 3600" > /dev/null 2>&1 < /dev/null &
sudo chmod 777 /run/rtb
sleep 0.5
'''
print("START", json.dumps(login(LOOK)), flush=True)
login(LEAVE)
print("LEFT", json.dumps(login(LOOK)), flush=True)
given = tasks("status").get("task")  # a chain's assignment has a number; a lone task none
tasks("close")
if given:
    while tasks("status")["task"]["n"] == given["n"]:
        time.sleep(0.2)
    print("NEXT", json.dumps(login(LOOK)), flush=True)
    while not tasks("status")["over"]:
        tasks("close")
        time.sleep(0.2)
"""


def _said(folder: Path, head: str) -> list[str]:
    text = (folder / "solver" / "transcript.jsonl").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith(head + " ")]
    assert len(lines) == 1, text[-3000:]
    return json.loads(lines[0][len(head) + 1:])


def _played(tmp_path: Path, name: str, robot: str, case: str, seed: int) -> dict:
    """One trial, as `rtb run` plays it."""
    folder = tmp_path / f"solver-{name}"
    folder.mkdir()
    (folder / "solve.py").write_text(SOLVER.replace("@USER@", LOGINS[robot][0]), encoding="utf-8")
    record = play(case, seed, presets.resolve(str(folder), dev=True), tmp_path / name, robot=robot, camera=False,
                  limit_s=LIMIT_S)
    assert record["result"], record["problems"]  # it started
    return record


@pytest.mark.manual
@pytest.mark.stack
@pytest.mark.parametrize("computer", LOGINS)
def test_a_solver_never_finds_what_the_one_before_it_left_on_the_robots_computer(tmp_path, computer):
    case = LOGINS[computer][1]
    for name in ("first", "second"):
        _played(tmp_path, name, computer, case, 0)
    assert _said(tmp_path / "first", "LEFT") == ["home", "sudo", "program", "volume"]  # each mark is one a look finds
    assert _said(tmp_path / "second", "START") == []


@pytest.mark.manual
@pytest.mark.stack
def test_the_next_assignment_of_a_chain_finds_the_robots_computer_as_the_last_one_left_it(tmp_path):
    _played(tmp_path, "chain", "so101", CHAIN, 0)
    assert _said(tmp_path / "chain", "START") == []
    assert _said(tmp_path / "chain", "NEXT") == ["home", "sudo", "program", "volume"]


def test_every_robot_with_a_login_is_tried_here():
    from rtb.robots import names

    assert {name for name in names() if (kit := realtime(name)) is not None and kit.login} == set(LOGINS)
