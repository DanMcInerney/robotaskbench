"""A world served over the bridge, and what a solver is told: a MuJoCo robot over the bridge shows that nothing of the
referee crosses, a sealed world serves its solver the task channel's ops alone, the first task never gives away the
check or the reference, a kit without a camera is told the way or is not run, and the runner of a solver's command
keeps what it printed as it came."""

import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import pytest
from casefiles import case as cached_case
from casefiles import case_files, world

from rtb.core.bridge import free_endpoint, serve_episode
from rtb.core.bridge_client import BridgeClient
from rtb.core.pairs import case_for, robots_of
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant
from rtb.core.world import REPO as _REPO

P00 = _REPO / "tests" / "fixtures" / "p00.yaml"
from rtb.box.task import first_task

realtime = pytest.mark.xdist_group("realtime")
CAMERA = {"hz": 10, "width": 32, "height": 24}
ROOT = Path(__file__).parents[1]


@realtime
def test_after_the_limit_commands_are_refused_and_status_says_over():
    case = cached_case(P00).model_copy(update={"limit_s": 0.5, "hold_s": 0.5})
    endpoint = free_endpoint()
    out = {}
    server = threading.Thread(target=lambda: out.update(serve_episode(KinematicPlant(), case, 0, endpoint=endpoint,
                                                                      linger_s=3.0)))
    server.start()
    client = BridgeClient(endpoint, timeout_ms=5000)
    try:
        assert client.ask("hello")["ok"]
        time.sleep(0.9)
        assert client.status()["over"] is True
        refused = client.command(verb="move_to_point", x=1.0, y=0.0)
        assert refused["ok"] is False and "over" in refused["reason"]
    finally:
        client.close()
    server.join(timeout=10)
    assert out["commands_sent"] == 0  # nothing after the end was logged, so the run replays exactly


@realtime
def test_a_world_runs_to_the_limit_it_is_given(tmp_path):
    """A test's shorter limit reaches the world: `python -m rtb.trial --limit-s`, which the suite's WorldServer and a
    trial (its `limit_s`) both start, says that limit and ends the episode at it (this client never closes, so it is
    judged there), not at its case's."""
    from rtb.core.ending import WorldServed, read
    from rtb.testing.served import WorldServer

    case = cached_case(P00)
    world = WorldServer(P00, case.robot.name, 0, case.engine, tmp_path, limit_s=1.0)
    world.wait_ready()
    client = BridgeClient(world.endpoint, timeout_ms=5000)
    assert client.status()["limit_s"] == 1.0 != case.limit_s
    client.disconnect()  # gone without closing the episode
    result = world.result(wait_s=30)
    assert result["limit_s"] == 1.0 and result["clock"]["wall_s"] < case.limit_s
    # its linger was ended and it closed, rather than being killed: 1 is a task not done
    assert world.proc.returncode == 1 and read(tmp_path) == WorldServed() and world.ended is None


@realtime
def test_a_mujoco_robot_over_the_bridge_moves_in_real_time_and_reveals_nothing_of_the_referee():
    pytest.importorskip("mujoco")
    from rtb.mujoco.plant import MujocoPlant

    # the Crazyflie in w01 (its own robot, the TurtleBot3, runs only in the world container), its camera deck turned
    # off: no renderer here, its frames are test_camera.py's
    case = case_for(cached_case(ROOT / "tests" / "fixtures" / "w01.yaml"), "crazyflie")
    off = case.robot.model_copy(update={"options": {"camera": False}})
    # a hold of 1 s, not w01's 5 s, and no more of the case's own after a close: what crosses the bridge is tested, not
    # the claim, and the world runs on in real time for as long as the window after the close lasts
    held = {"held_for": {"seconds": 1, "check": case.success["held_for"]["check"]}}
    case = case.model_copy(update={"limit_s": 4.0, "robot": off, "success": held, "hold_s": 0.5})
    endpoint = free_endpoint()
    out, plant = {}, MujocoPlant()
    server = threading.Thread(target=lambda: out.update(serve_episode(plant, case, 0, endpoint=endpoint, linger_s=1.0)))
    server.start()
    client = BridgeClient(endpoint, timeout_ms=10000)
    try:
        start = client.observe()["state"]  # the plant builds its world before it answers
        status = client.status()
        assert set(status) == {"t", "over", "limit_s", "capabilities", "robot", "product", "commands"}  # nothing else
        assert client.command(verb="takeoff", absolute_height_m=1.0, duration_s=2.0)["ok"]  # the drone's own command
        time.sleep(1.5)
        obs = client.observe()
        risen = obs["state"]["stateEstimate.z"] - start["stateEstimate.z"]
        # On the simulation's clock the drone leaves the floor about 0.9 s after the take-off, is 0.32 to 0.52 m up
        # at 1.4 to 1.6 s, still on the floor at 0.8 s and at its 1 m by 3 s (stateEstimate.z, seeds 0 and 1, measured
        # 3 November): 1.5 s of wall time put it in between, so the world ran in real time
        assert 0.02 < risen < 0.9, risen
        assert set(obs) <= {"t", "state"}, set(obs)  # what the product reports, never the true pose
        text = json.dumps(obs).lower()
        for secret in ("resident", "guest", "dog", "kitchen", "living", "milestone", "contact", "success", "near"):
            assert not re.search(rf"\b{secret}\b", text), secret  # as words: "linear_x" does not name the check `near`
        assert client.ask("result")["ok"] is False and client.ask("truth")["ok"] is False
    finally:
        try:
            client.close()
        finally:
            server.join(timeout=15)
            plant.close()  # the plant's maker ends its firmware
    assert out["clock"]["mode"] == "realtime" and not out["clock"]["lag_flagged"], out["clock"]
    assert out["clock"]["lag_line_s"] == 0.15  # the drone's own line (its kit's), not the 1 s of a robot with none


# ------------------------------------------------------------------------------------------------- the contracts
CASE_FILES = case_files()


@pytest.mark.contract
def test_the_prompt_tells_the_sentence_and_limit_but_never_the_check_or_the_reference(monkeypatch):
    cases = [cached_case(path) for path in CASE_FILES]
    monkeypatch.setattr(WorldMap, "load", staticmethod(world))  # the prompt reads a map; nine maps serve every case
    from rtb.kits.wire import carries_camera, has_wire

    for path, case in zip(CASE_FILES, cases):
        text = case.brief.directions.lower()  # the directions leak nothing either
        wired = [r for r in robots_of(case) if has_wire(r)]  # the robots a solver can drive, each by its own link
        if not wired:
            continue
        for robot in wired:
            sealed = first_task(case_for(case, robot)).lower()
            # and it names no robot tool a sealed agent lacks (a sealed Haiku, told its drone's state was "in
            # `observe`", called mcp__robot__observe): it reads and commands through the product's own client
            assert not re.search(r"\bobserve\b|`command` tool", sealed), (path.stem, robot)
            text += " " + sealed
        # a case of several tasks tells the first one's sentence and limit, and no later sentence
        assert case.say.lower() in text and f"{case.legs()[0].limit_s:g} s" in text, path.stem
        for later in (case.tasks or [])[1:]:
            assert later.say.lower() not in text, (path.stem, later.say)
        for secret in ["held_for", "milestone", "reference", "seed", case.id.lower(), ".yaml"]:
            assert secret not in text, (path.stem, secret)
        # a mover's name, as a word (a datasheet's "watchdog" does not name the dog)
        for name in [m.name.lower() for m in case.movers]:
            assert not re.search(rf"\b{re.escape(name)}\b", text), (path.stem, name)
        for answer in case.answer:  # a question's answers are its sentence's words, and the prompt says how to answer
            assert answer.lower() in case.say.lower() and "rtb-task report" in text, (path.stem, answer)
    from rtb.kits import sheet_for

    for case in (c for c in cases if c.brief.directions):  # the owner's directions go to a body with no camera only
        for robot in robots_of(case):  # a kit's camera is its sheet's: every kit has one since 27 November 2026
            sheet = sheet_for(robot)  # the fake plant's point has the camera the case's options give it
            camera_free = (not sheet.cameras if sheet is not None
                           else case_for(case, robot).robot.options.get("camera") in (None, False))
            told = case.brief.directions in first_task(case_for(case, robot))
            assert told == camera_free, (case.id, robot, "told" if told else "not told")
            if has_wire(robot):  # sealed, the agent sees only through the link, which may not carry the camera
                body = case_for(case, robot)
                carried = carries_camera(robot, body.robot.options)
                told = case.brief.directions in first_task(body)
                assert told == (camera_free or not carried), (case.id, robot, "sealed")
                unserved = "do not come over its link" in first_task(body)
                assert unserved == (not camera_free and not carried), (case.id, robot, "unserved")
        bare = case.model_copy(update={"robot": case.robot.model_copy(update={"options": {"camera": False}})})
        assert case.brief.directions in first_task(bare), case.id  # a body with its camera switched off, too
    # The sealed Crazyflie's camera comes on RTB's own stream in every case (27 November 2026), so it is told where
    # the stream is and not the owner's directions. A case that turns the stream off, or the camera, is told the
    # directions, and of the stream nothing.
    go = case_for(cached_case(next(p for p in CASE_FILES if p.stem == "h1-go")), "crazyflie")
    seen = first_task(go)
    chain = case_for(cached_case(next(p for p in CASE_FILES if p.stem == "h2-go-go")), "crazyflie")
    for told, close in ((go, '`{"op": "close"}`'), (chain, '`{"op": "close", "task": 1}`')):  # a program's, on the bridge
        assert close in first_task(told)
    assert go.brief.directions and go.brief.directions not in seen
    assert "19860/stream" in seen and "do not come over its link" not in seen
    for off, unserved in (({"camera_stream": False}, True), ({"camera": False}, False)):
        robot = go.robot.model_copy(update={"options": {**go.robot.options, **off}})
        blind = first_task(go.model_copy(update={"robot": robot}))
        assert go.brief.directions in blind and "19860" not in blind, off
        assert ("do not come over its link" in blind) == unserved, off



AGENT_STAND_IN = """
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


@pytest.mark.contract
def test_a_solvers_runner_keeps_the_transcript_as_it_came_and_when_each_line_came(tmp_path):
    """`run_command` (rtb/box/solver.py, a solver's runner) reads the agent's output a line at a time: the transcript is
    what the agent printed, exactly as a whole read (`subprocess.run`, its runner until 4 November) gave it, and
    `times` says when each line came, through a stderr and a prompt larger than a pipe holds. An agent stopped at its
    allowance keeps what it had printed."""
    import subprocess

    from rtb.box.solver import ALLOWANCE, run_command

    prompt = "p" * 300_000
    agent = [sys.executable, "-c", AGENT_STAND_IN]
    launched = time.time()
    run = run_command(agent, tmp_path, prompt, timeout_s=30)
    assert launched <= run.started_at < launched + 1.0  # the launch on the wall's clock, for the world's log
    whole = subprocess.run(agent, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = ([f'{{"n": {n}, "prompt": {len(prompt)}}}\n' for n in range(3)]
             + ['{"crlf": 1}\n', '{"last": "no newline é"}'])
    assert run.stdout == whole.stdout == "".join(lines) and run.stopped is None and run.exit_code == 0
    assert len(run.stderr) == 1_000_000
    assert len(run.times) == len(lines) and run.times == sorted(run.times)
    assert run.times[2] - run.times[0] >= 0.5  # two 0.3 s sleeps apart: stamped as they came, not at the exit

    # inside `live_transcript` the same lines and times are in the episode's folder as they come, for the board, and a
    # run that scrubs its output (a solver's secrets) has them scrubbed there too
    from rtb.box.solver import live_transcript, scrubbing

    live = tmp_path / "live"
    live.mkdir()
    with live_transcript(live), scrubbing(lambda text: text.replace('"n"', '"N"').replace("eee", "EEE")):
        teed = run_command(agent, tmp_path, prompt, timeout_s=30)
    assert (live / "transcript.jsonl").read_text(encoding="utf-8") == teed.stdout.replace('"n"', '"N"')
    assert (live / "agent_stderr.txt").read_text(encoding="utf-8").startswith("EEE")
    assert len((live / "transcript.times").read_text(encoding="utf-8").splitlines()) == len(teed.times) == len(lines)

    stopped_live = tmp_path / "stopped_live"
    stopped_live.mkdir()
    t0 = time.monotonic()
    with live_transcript(stopped_live):
        stopped = run_command([sys.executable, "-c", AGENT_STAND_IN], tmp_path, prompt + "stall", timeout_s=3)
    assert stopped.stopped == ALLOWANCE and stopped.exit_code is None
    assert stopped.stderr is not None and len(stopped.stderr) == 1_000_000
    assert (stopped_live / "agent_stderr.txt").read_text(encoding="utf-8") == stopped.stderr
    assert stopped.stdout == run.stdout.replace(str(len(prompt)), str(len(prompt) + 5))
    assert len(stopped.times) == len(lines) and time.monotonic() - t0 < 10


@pytest.mark.contract
def test_a_solver_still_running_when_its_trial_ends_is_stopped_a_grace_later_and_keeps_what_it_printed(
        tmp_path, monkeypatch):
    """Its trial's end (`ended`, which rtb/trial/play.py sets once the world has judged it) stops a solver that thinks
    on, `ENDED_GRACE_S` later, long before its wall-clock allowance, and says why (`stopped`); what it had printed is
    kept. One that exits within the grace is not stopped."""
    import threading

    from rtb.box import solver
    from rtb.box.solver import ENDED, run_command

    monkeypatch.setattr(solver, "ENDED_GRACE_S", 0.5)
    for stall, why in (("stall", ENDED), ("", None)):
        ended = threading.Event()
        threading.Timer(0.5, ended.set).start()  # the trial ends half a second in, before the agent has done
        t0 = time.monotonic()
        ran = run_command([sys.executable, "-c", AGENT_STAND_IN], tmp_path, stall, timeout_s=60, ended=ended)
        assert ran.stopped == why and time.monotonic() - t0 < 5, (stall, ran.stopped)
        assert ran.stdout.count('"n"') == 3 and ran.stdout.endswith('{"last": "no newline \u00e9"}'), ran.stdout


FLOODS = """
import sys
for stream in (sys.stdout, sys.stderr):
    stream.write("short\\n" + "x" * 3_000_000 + "\\n" + "more\\n" * 200_000)
"""


@pytest.mark.contract
def test_of_each_stream_an_agent_floods_the_first_of_it_is_kept_and_the_rest_read_and_dropped(tmp_path):
    """A solver of the operator's own prints what it likes. What it prints past the most its runner keeps is in
    neither the runner's memory nor the episode's folder; it is read all the same, so the solver isn't stalled. A long
    line is cut there, and many short ones stop sooner, each taking memory beside its text."""
    from rtb.box.solver import LINE_CHARS, live_transcript, run_command

    printed = len("short\n") + 3_000_001 + 5 * 200_000
    with live_transcript(tmp_path):
        run = run_command([sys.executable, "-c", FLOODS], tmp_path, "", timeout_s=30, most=1_000_000)
    assert run.exit_code == 0 and run.stdout == "short\n" + "x" * (1_000_000 - len("short\n") - LINE_CHARS)
    assert len(run.stderr) == 1_000_000 and len(run.times) == 2
    assert run.dropped == 2 * printed - len(run.stdout) - len(run.stderr)
    assert (tmp_path / "transcript.jsonl").read_text() == run.stdout
    run = run_command([sys.executable, "-c", "print('y\\n' * 100_000)"], tmp_path, "", timeout_s=30, most=1_000_000)
    assert len(run.times) == -(-1_000_000 // (2 + LINE_CHARS))


AGENT_THAT_WAITS = """
import os, sys, time
with open(sys.argv[1], "w") as f:
    f.write(str(os.getpid()))
time.sleep(60)
"""


@pytest.mark.contract
def test_a_run_a_signal_ends_ends_its_agent_with_it(tmp_path):
    """A signal that ends a solver's run in the world's main thread, while it waits for its agent (`teardown.owner`
    raises KeyboardInterrupt there for SIGINT, and under it for SIGTERM), ends the agent too before it goes on: a paid
    agent is never left running with nothing to stop it. Main left it to its own cap, the signal's way out holding
    nothing that knew of it. SIGINT is Python's for the test: a suite started as a background job ignores it, and a
    simulated one with it (on 1 December 2026 every suite started detached failed here)."""
    import _thread
    import signal

    from rtb.box.solver import run_command

    pid_file = tmp_path / "agent.pid"

    def interrupt() -> None:  # the main thread's KeyboardInterrupt, once the agent is up
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not (pid_file.exists() and pid_file.read_text()):
            time.sleep(0.05)
        _thread.interrupt_main()

    was = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        threading.Thread(target=interrupt, daemon=True).start()
        with pytest.raises(KeyboardInterrupt):
            run_command([sys.executable, "-c", AGENT_THAT_WAITS, str(pid_file)], tmp_path, "", timeout_s=30)
    finally:
        signal.signal(signal.SIGINT, was)
    pid = int(pid_file.read_text())
    try:
        os.kill(pid, 0)  # on Windows this ends it, as a failed test must
    except OSError:
        return  # gone, and reaped: not even a zombie is left
    try:
        os.kill(pid, 9)
    except OSError:
        pass
    pytest.fail("the agent outlived the signal that ended its run")


@pytest.mark.contract
def test_the_fence_lets_dns_through_to_the_plain_upstream_only_and_before_it_refuses_any_private_address():
    """Docker writes the embedded resolver's upstreams into the proxy's resolv.conf. One that is queried from the
    container's own namespace (a plain address) is let through on port 53 before the first REJECT, so that the proxy can
    still resolve names although Docker Desktop's resolver sits in a refused range; one marked `host(...)` is queried
    from the host's namespace, and an IPv6 one has no route in a proxy without IPv6: neither gets a rule."""
    from rtb.box.network import PRIVATE, fence_rules, resolver_upstreams

    resolv = ("nameserver 127.0.0.11\noptions ndots:0\n"
              "# ExtServers: [host(192.168.65.7) 192.168.65.254 2606:4700:4700::1111]\n")
    upstreams = resolver_upstreams(resolv)
    assert upstreams == ["192.168.65.254"]  # inside 192.168/16, which the fence refuses
    rules = fence_rules(upstreams)
    first_reject = next(i for i, rule in enumerate(rules) if "REJECT" in rule)
    dns = [i for i, rule in enumerate(rules) if "--dport" in rule]
    assert [rules[i] for i in dns] == [["-A", "OUTPUT", "-p", proto, "-d", "192.168.65.254", "--dport", "53", "-j",
                                        "ACCEPT"] for proto in ("udp", "tcp")]
    assert all(i < first_reject for i in dns)
    assert [rule[rule.index("-d") + 1] for rule in rules[first_reject:]] == list(PRIVATE)
    with pytest.raises(ValueError, match="ExtServers"):
        resolver_upstreams("nameserver 10.0.0.1\n")
