"""LeKiwis in one world on the real-time host (rtb/trial/trial.py): the named robots of a roster, and a sealed match
(cases/versus/sv-race.yaml), booted once. The match counts for most of a DGX Spark's CPUs, so the keeper starts it on a
machine that is otherwise idle."""

from __future__ import annotations

import itertools
import json
import os
import textwrap
from pathlib import Path

import pytest
import yaml
from sides import ACROSS, at_once, moved, nothing_crosses, sh

from rtb.box.solver import Solver
from rtb.core.case import SIDES
from rtb.core.runner import refuse_void, until_counted
from rtb.hosts import docker_cli
from rtb.trial import boxes, wiring
from rtb.trial import trial as seal
from rtb.trial.play import play
from rtb.trial.trial import Trial

pytestmark = [pytest.mark.manual, pytest.mark.stack]

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "cases" / "versus" / "sv-race.yaml"
LIMIT_S, DRIVE_S = 55, 15.0  # side a closes at about 37 s of the world's clock (the probes take about 20); b at 55
PORTS = (5555, 5556)  # LeKiwi's host, in each robot's own container

# What the task channel at each path says to `status`, or why it is out of reach; and the box's own volume's device
CHANNELS = textwrap.dedent("""
    import json, os, socket, sys
    said = {"dev": os.stat("/run/rtb").st_dev}
    for path in sys.argv[1:]:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(3.0)
                s.connect(path)
                s.sendall(b'{"op": "status"}\\n')
                said[path] = "t" in json.loads(s.makefile().readline())
        except OSError as e:
            said[path] = type(e).__name__
    print(json.dumps(said))
""")
# Side a's agent: its own robot over LeRobot's own LeKiwiClient, LeRobot's loop at 30 Hz, for DRIVE_S of the world's
# clock, turning and shuttling where it stands; then still, its close, and on until the world stops answering
DRIVE = textwrap.dedent("""
    import json, os, sys, time
    import subprocess
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig


    def ask(op):
        return json.loads(subprocess.run(["rtb-task", json.dumps({"op": op})], capture_output=True, text=True).stdout)

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()
    arm = {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}
    still = {**arm, "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}
    moves = [{**still, "theta.vel": 30.0}, {**still, "x.vel": 0.1}, {**still, "x.vel": -0.1}]
    began, fastest = ask("status")["t"], 0.0
    while (t := ask("status")["t"]) < began + float(sys.argv[1]):
        step = time.time()
        seen = robot.get_observation()
        fastest = max(fastest, abs(seen.get("theta.vel", 0.0)))
        robot.send_action(moves[int((t - began) // 5) % len(moves)])
        time.sleep(max(0.0, 1 / 30 - (time.time() - step)))
    robot.send_action(still)
    robot.disconnect()
    closed_t = ask("status")["t"]
    driven = closed_t - began
    closed = ask("close")
    end = time.monotonic() + float(sys.argv[2])
    while time.monotonic() < end:  # until the world stops answering its closed side, at the match's end
        try:
            ask("status")
        except ValueError:  # no answer: `rtb-task` printed none
            break
        time.sleep(0.2)
    print(json.dumps({"driven_s": round(driven, 2), "turned_dps": round(fastest, 1), "closed": closed,
                      "closed_t": closed_t}), flush=True)
""")


# Side b's agent: connected to its own robot with the same client, reading what it sees, commanding nothing and never
# closing, until the match is over (its limit) or the world stops answering
STILL = textwrap.dedent("""
    import json, os, time
    import subprocess
    from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig

    robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=os.environ["ROBOT_HOST"]))
    robot.connect()
    fastest, seen_n, over = 0.0, 0, False
    while True:
        try:
            if json.loads(subprocess.run(["rtb-task", "status"], capture_output=True, text=True).stdout).get("over"):
                over = True
                break
        except ValueError:  # no answer: `rtb-task` printed none
            break
        try:
            seen = robot.get_observation()
            seen_n += 1
            fastest = max(fastest, *(abs(seen.get(k, 0.0)) for k in ("x.vel", "y.vel", "theta.vel")))
        except Exception:
            pass
        time.sleep(0.2)
    print(json.dumps({"fastest": round(fastest, 3), "seen": seen_n, "over": over}), flush=True)
""")


@pytest.fixture(scope="module")
def images():
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build(robot="lekiwi")


@pytest.mark.parametrize("scripted", [False, True])
def test_named_robots_use_independent_task_channels_or_a_world_script(images, tmp_path, scripted):
    """Two solvers each report a usage of their own, of robots whose physics step at different rates (5 ms and 2 ms).
    A scripted peer drives along a real route instead."""
    robots = [
        dict(id="lead", robot="lekiwi", spawn="bakery_door", offset=[-0.32, 0.0], yaw=-1.5708),
        dict(id="courier", robot="lekiwi" if scripted else "turtlebot3", spawn="bakery_door",
             offset=[0.32, 0.0], yaw=-1.5708),
    ]
    if scripted:
        robots[1].update(role="scripted", script={"kind": "route", "goal": "s_bakery"})
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump({
        "id": "named-robots", "engine": "mujoco", "world": "street", "say": "Go to the cafe.",
        "category": ["go"], "limit_s": 12, "seeds": {"dev": [0]}, "roster": robots, "topology": "per_robot",
        "success": {"inside": {"entity": "lead", "region": "cafe_door"}},
    }))
    usage = {"lead": 11} if scripted else {"lead": 11, "courier": 12}
    solvers = {e: Solver(name=e, internet=False, command=[
        "sh", "-ec", f"rtb-task status && rtb-task usage tokens_in={tokens} && sleep 5 && rtb-task close"
    ]) for e, tokens in usage.items()}
    outs = (tmp_path / f"trial{n}" for n in itertools.count(1))

    def once():
        record = play(path, 0, solvers, out := next(outs), camera=False)
        return out, record, refuse_void(record["result"] or {})

    out, record, result = until_counted(once)
    assert record["valid"], record["problems"]
    assert result["clock"]["mode"] == "realtime" and result["success"] is False
    assert {e: r["cost"]["tokens_in"] for e, r in result["sides"].items()} == usage
    assert set(result["cut_delay_s"]) == set(usage)
    assert {p.lstat().st_uid for p in out.rglob("*")} == {os.getuid()}  # theirs to delete: a match's was root's
    ready = json.loads((out / "world" / "ready.json").read_text())
    assert set(ready["wire"]) == set(ready["tasks"]) == set(usage)
    if scripted:
        assert not (out / "courier" / "solver").exists()
        assert set(result["scripted"]) == {"courier"}
        positions = [json.loads(line)["pos"] for line in (out / "world" / "trace.jsonl").read_text().splitlines()]
        assert positions[-1]["courier"][1] - positions[0]["courier"][1] > 0.8
        assert result["sides"]["lead"]["path_m"] < 0.1
    else:
        assert ready["wire"]["lead"] != ready["wire"]["courier"]
        assert "lekiwi" in (out / "lead" / "solver" / "prompt.txt").read_text().lower()
        assert "turtlebot3" in (out / "courier" / "solver" / "prompt.txt").read_text().lower()


def test_a_sealed_lekiwi_match_keeps_each_side_to_its_own_robot_and_endpoint_and_plays_valid(images, tmp_path):
    """a drives its robot and closes; b keeps still and never closes, so that the match ends at its limit: whatever
    crossed between them would show."""
    out = tmp_path / "match"
    with Trial(CASE, 0, out, linger_s=2.0, limit_s=LIMIT_S) as m:
        agents, robots = {side: m.box(side) for side in SIDES}, dict(m.stack.robot_names)
        nothing_crosses(m, agents, robots, [("tcp", port) for port in PORTS])
        for name, nets in ((m.world, "none"), *((box[side], m.sides[side].network) for box in (robots, agents)
                                                for side in SIDES)):
            on = sh("inspect", "-f", "{{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}", name)
            assert on.split() == [nets], (name, on)
        volumes = {}
        for side, other in ACROSS:  # each agent's channel is its own side's, and the other's is nowhere in its box
            theirs = f"{seal.WORLD_BOX}-{other}/{seal.TASKS}"
            said = json.loads(sh("exec", agents[side], "python3", "-c", CHANNELS, boxes.BOX_TASKS, theirs))
            volumes[side] = said["dev"]
            assert said[boxes.BOX_TASKS] is True and said[theirs] == "FileNotFoundError", (side, said)
            assert said["dev"] == int(sh("exec", m.world, "stat", "-c", "%d", f"{seal.WORLD_BOX}-{side}")), (side, said)
        assert volumes["a"] != volumes["b"], volumes

        said = at_once(agents, {"a": [DRIVE, str(DRIVE_S), str(LIMIT_S + 30)], "b": [STILL]})
        record = m.result(wait_s=LIMIT_S + 60)
    assert said["a"]["driven_s"] >= DRIVE_S and said["a"]["turned_dps"] > 10, said  # a saw its own robot move
    assert said["b"]["seen"] > 10 and said["b"]["fastest"] < 1.0 and said["b"]["over"], said  # and b its own stand
    assert record is not None and "void" not in record, record

    # a's box is cut after a's close, at once, and b's as the match ends, each by its own mark
    mark = {side: wiring.boot_time(out / f"cut-{side}") for side in SIDES}
    done = {side: wiring.cut_done(out / f"{seal.CUT_DONE}-{side}") for side in SIDES}
    assert all(mark.values()) and all(done.values()), (mark, done)
    assert all(0 <= done[side][0] - mark[side] < wiring.CUT_WAIT_S for side in SIDES), (mark, done)
    assert done["a"][0] < mark["b"] - 5, (mark, done)
    assert set(record["cut_delay_s"]) == set(SIDES), record["cut_delay_s"]
    assert all(0 <= delay < wiring.CUT_WAIT_S for delay in record["cut_delay_s"].values()), record["cut_delay_s"]
    a, b, ended_t = record["sides"]["a"], record["sides"]["b"], record["ended_t"]
    a_closed = a["client_closed_t"]
    assert a_closed is not None and abs(a_closed - said["a"]["closed_t"]) < 1.0, (a_closed, said["a"])
    assert ended_t - a_closed - 12 < mark["b"] - mark["a"] < ended_t - a_closed + 2, (mark, a_closed, ended_t)
    assert record["ended_by"] == "limit" and abs(ended_t - LIMIT_S) < 1, (record["ended_by"], ended_t)
    assert b["client_closed_t"] is None and b["client_connected"], b

    assert a["path_m"] > 0.6 and b["path_m"] < 0.1, (a["path_m"], b["path_m"])
    away = {side: metres for side, (metres, _) in moved(out).items()}
    assert away["a"] > 0.2 and away["b"] < 0.05, away
    for side in SIDES:
        gate = record["sides"][side]["plant"]["gate"]
        assert gate["void"] is None and gate["scored"] == [], (side, gate)
