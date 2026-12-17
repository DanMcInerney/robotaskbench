"""A chain's text reaches a real-time world (rtb/core/case_arg.py): `rtb up` of a bench file whose trial is
`case: "house@hall/0: go:kitchen, dock"` on LeKiwi boots its stack as the test bed (rtb/trial/bed.py), the world's
container has the chain's text on its command line as it was typed, and the world there expands it from the image's
own world files: on the task channel, `status` names the chain's first task, and after its close the second. The run's
folder has the chain's id and the case as it ran. The stack-free side is tests/test_chain_plumbing.py."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from rtb.core.compose import chain_id
from rtb.hosts import docker_cli

REPO = Path(__file__).resolve().parents[1]
CHAIN = "house@hall/0: go:kitchen, dock"
CHAIN_ID = chain_id(CHAIN)  # the composer's to make (tests/test_compose.py holds its rule); it begins with the shape
assert CHAIN_ID.startswith("h2-go-dock~"), CHAIN_ID
ROBOT = "lekiwi"
READY_S = 900.0  # the stack's wait for room on the machine and for a renderer, and its boot
ENDS_S = 240.0  # from the client's last close to the process's end

# In RTB's box image, on the episode's task channel: what the world says its task is, before and after the first's close.
CLIENT = r'''
import json, os, time, subprocess
def ask(op):
    return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)
first, closed = ask("status"), ask("close")
while ask("status")["task"]["n"] == 1:  # the next is given once the claim has been judged, by the world's clock
    time.sleep(0.2)
second, last = ask("status"), ask("close")
print(json.dumps({"first": first, "closed": closed, "second": second, "last": last}), flush=True)
'''


@pytest.mark.manual  # a slow real-time stack: `rtb dev test --manual` alone runs it (rtb/testing/suite.py)
@pytest.mark.stack(lane="seal", robots=("lekiwi",))
@pytest.mark.parametrize("flag, value, budgets", [("--limit-s", "73", [73, 73]), ("--time-scale", "0.5", [120, 60])])
def test_rtb_up_boots_lekiwis_stack_on_a_chains_text_and_the_world_gives_its_tasks(tmp_path, flag, value, budgets):
    if not docker_cli.docker_ready():
        pytest.skip("no Docker")
    out = tmp_path / "run"
    bench = tmp_path / "chain.yaml"
    bench.write_text(json.dumps({"name": "chain", "robots": [ROBOT], "trials": [{"case": CHAIN, "seeds": [0]}]}),
                     encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "rtb", "up", str(bench), flag, value, "--out", str(out)], cwd=REPO,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"})
    lines: list[str] = []
    threading.Thread(target=lambda: lines.extend(proc.stdout), daemon=True).start()
    try:
        deadline = time.monotonic() + READY_S
        while not (ready := [ln for ln in lines if ln.startswith('{"ready"')]) and proc.poll() is None:
            assert time.monotonic() < deadline, "no ready line:\n" + "".join(lines)[-3000:]
            time.sleep(0.5)
        assert ready, "rtb up ended with no ready line:\n" + "".join(lines)[-3000:]
        ready = json.loads(ready[0])
        world = subprocess.run(["docker", "inspect", "-f", "{{json .Config.Cmd}}", ready["containers"]["world"]],
                               capture_output=True, text=True, check=True)
        argv = shlex.split(ready["attach"])
        argv[argv.index("-it")] = "-i"  # no terminal: a pipe
        tool = subprocess.run([*argv, "python3", "-"], input=CLIENT.encode(), capture_output=True, timeout=300)
        assert tool.returncode == 0, tool.stdout[-2000:].decode() + tool.stderr[-3000:].decode()
        said = json.loads(tool.stdout.decode().strip().splitlines()[-1])
        code = proc.wait(ENDS_S)
    finally:
        if proc.poll() is None:  # interrupted, so that it removes what it made, and only then killed
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(ENDS_S)
            except subprocess.TimeoutExpired:
                proc.kill()
    # the world's command line: the chain's text, one argument, as typed
    cmd = json.loads(world.stdout)
    assert cmd[cmd.index("rtb.trial") + 1] == CHAIN and cmd[cmd.index("--robot") + 1] == ROBOT, cmd
    assert float(cmd[cmd.index(flag) + 1]) == float(value)
    for task, budget in zip((said["first"], said["second"]), budgets, strict=True):
        assert task["limit_s"] - task["task"]["given_t"] == pytest.approx(budget)
    # the world expanded it there: the tasks it gives are the chain's, in order
    assert (said["first"]["task"]["n"], said["first"]["task"]["say"]) == (1, "Go to the kitchen."), said
    assert said["closed"]["ok"] and said["closed"]["more"], said
    assert (said["second"]["task"]["n"], said["second"]["task"]["say"]) == (
        2, "Go to the orange mat and stop on it; if you fly, land on it."), said
    assert said["last"] == {"ok": True}, said
    assert code == 0, "".join(lines)[-3000:]
    # the run's folder: the chain's id, and the case as it ran, which a replay reads
    result = json.loads((out / "world" / "result.json").read_text(encoding="utf-8"))
    assert result["case"] == CHAIN_ID and len(result["tasks"]) == 2, result
    assert [t["limit_s"] for t in result["tasks"]] == budgets
    assert json.loads((out / "result.json").read_text(encoding="utf-8"))["testbed"] is True  # the trial's own record
    assert json.loads((out / "trial.json").read_text(encoding="utf-8"))["case"]["id"] == CHAIN_ID
    names = {ready["containers"]["world"], ready["containers"]["robot"]}
    left = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True).stdout.split()
    assert not names & set(left), names & set(left)
