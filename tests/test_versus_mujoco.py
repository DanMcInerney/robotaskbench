"""Versus in MuJoCo: two Crazyflies racing in one world, unsealed.

The first listed versus case, cases/versus/sv-race-air.yaml, shortened: the same two drones side by side at s1-go's
start, racing to rise and hold 1 s over the bakery's door (`SHORT`), a few seconds instead of s1-go's 27, since no claim
here depends on the race's length. One seed per claim; the sweep over every dev seed from both sides, and the baselines,
are the benchmark's upkeep (`rtb dev gates`, `rtb dev baseline`), not tests. What is shown, each through the runner, the replay
and the files a run leaves:
- the reference beats idle (one match, made once, on which the files and the replay are checked too), the reference at
  its `paced` share of its pace beats idle from the other side and later, and a random agent does not beat idle;
- each side's drone is its own: its firmware's drone number, its files (fw.log, fw-report.json) in its side's folder
  and its rows of the command log; and the match replays to the bit;
- each drone on a radio link of its own, flown by a cflib of its own over a port of its own, moves on its own client's
  commands alone, each step taken at what is seen, not at a time.
The camera and the launcher in a match are tests/test_versus_launcher.py's.
"""

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from rtb.core.agents import Agent, DoNothing, Reference  # noqa: E402
from rtb.core.case import SIDES, Case, load_case  # noqa: E402
from rtb.core.pairs import versus  # noqa: E402
from rtb.core.runner import gate_holds, gate_match, run_episode, run_match, run_roster  # noqa: E402
from rtb.core.world import WorldMap  # noqa: E402
from rtb.engines import plant_factory  # noqa: E402
from rtb.record import watch  # noqa: E402
from rtb.robots.crazyflie import wire as crazyflie_wire  # noqa: E402
from rtb.testing.replay import differences, first_trace_difference, replay  # noqa: E402

PATH, KIT = versus()[0]
HOST = "127.0.0.63"  # a loopback address of this file's own, clear of tests/test_wire.py's 127.0.0.1:19850
SEED = 0


def _variant(*swaps: tuple[str, str]):
    """The case's file with each (old, new) swapped, every time old occurs, loaded."""
    text = PATH.read_text(encoding="utf-8")
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / PATH.name
        path.write_text(text, encoding="utf-8")
        return load_case(path)


# The race, shortened: rise from the start to 0.45-0.75 m over the bakery's door and hold 1 s, each side's reference
# flying its route to its own start's spot at 0.6 m; 6 s to do it in
SHORT = _variant(("region: cafe_door, with_offset: true}", "region: bakery_door, z: [0.45, 0.75]}"),
                 ("goal: cafe_door", "goal: bakery_door"), ("held_for: {seconds: 2", "held_for: {seconds: 1"),
                 ("limit_s: 120", "limit_s: 6"))


def _match(a, b, case=SHORT, out: Path | None = None, plant=None, **kw) -> dict:
    plant = plant or plant_factory(case)()
    try:
        return run_match(plant, case, SEED, a, b, out_dir=out, **kw)
    finally:
        plant.close()


@pytest.fixture(scope="module")
def raced(tmp_path_factory):
    """The reference on side a against idle on side b, made once: its record and its run folder."""
    run = tmp_path_factory.mktemp("raced") / "run"
    return _match(Reference(), DoNothing(), out=run), run


@pytest.mark.parametrize("named", [False, True])
def test_a_scripted_drone_flies_its_route_beside_an_idle_solver(tmp_path, named):
    """The scripted peer boots its own firmware. It gets no external link or solver slot, even when listed first."""
    entity = "lead" if named else "robot"
    scripted = {"spawn": "bakery_door", "offset": [0.3, 0.0], "role": "scripted", "options": {"camera": False},
                "script": {"kind": "route", "goal": "bakery_door", "z": 0.6}}
    idle = {"spawn": "bakery_door", "offset": [-0.3, 0.0], "options": {"camera": False}}
    if named:
        robots = {"roster": [{"id": "escort", "robot": "crazyflie", **scripted},
                             {"id": entity, "robot": "crazyflie", **idle}]}
    else:
        robots = {"robots": [{"entity": "escort", "name": "crazyflie", **scripted}, {"name": "crazyflie", **idle}]}
    case = Case.model_validate({"id": "scripted-flight", "engine": "mujoco", "world": "street",
                                "say": "Go to the cafe.", "category": ["go"], "seeds": {"dev": [0]},
                                "success": {"inside": {"entity": entity, "region": "cafe_door"}}, "limit_s": 3,
                                **robots})
    plant = plant_factory(case)()
    run = tmp_path / "run"
    try:
        if not named:
            plant.build(case.model_copy(update={"robots": [case.robot]}), SEED)  # cache the same scene without its peer
        plant.build(case, SEED)  # the reset must also construct both adapters from a cached scene
        assert tuple(plant.adapters) == (entity, "escort")
        if named:
            result = run_roster(plant, case, SEED, {entity: DoNothing()}, out_dir=run)
            assert set(result["sides"]) == {entity}
            result = result["sides"][entity]
        else:
            result = run_episode(plant, case, SEED, DoNothing(), out_dir=run)
        assert not result["success"] and result["commands_sent"] == 0
    finally:
        plant.close()
    trace = [json.loads(line)["pos"] for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    assert max(p[entity][2] for p in trace) < 0.05
    assert max(p["escort"][2] for p in trace) > 0.4
    assert (run / "escort" / "robot" / "fw.log").stat().st_size > 0
    trial = json.loads((run / "trial.json").read_text())
    assert set(trial["robots"]) == {entity, "escort"} and set(trial["players"]) == {entity}
    data = watch.build(run)
    assert [s["entity"] for s in data["sides"]] == [entity, "escort"]
    lead, escort = data["sides"]
    assert lead["colour"] != escort["colour"]
    assert escort["scripted"] and escort["goals"] == [] and escort["score"] is None
    frames = data["frames"]
    assert set(frames["sides"]) == {entity}
    assert max(p[2] for p in frames["robots"][entity]) < 0.05
    assert max(p[2] for p in frames["robots"]["escort"]) > 0.4
    assert watch.write_watch(run).is_file()
    plant = plant_factory(case)()
    try:
        plant.add_link("escort", object())
        with pytest.raises(ValueError, match="scripted robot escort"):
            plant.build(case, SEED)
    finally:
        plant.close()


@pytest.mark.parametrize("reverse", [False, True])
def test_the_host_advances_each_physics_tick_and_each_controller_at_its_own_rate(monkeypatch, reverse):
    from unittest.mock import Mock
    from rtb.hosts.realtime.kit import JointBoot
    case = Case.model_validate({
        "id": "mixed-clocks", "world": "house", "engine": "mujoco", "say": "Meet in the kitchen.",
        "category": ["go"], "seeds": {"dev": [0]}, "limit_s": 3,
        "success": {"inside": {"entity": "scout", "region": "kitchen"}},
        "roster": [{"id": "scout", "robot": "crazyflie", "spawn": "hall", "options": {"camera": False}},
                   {"id": "carrier", "robot": "lekiwi", "spawn": "dining", "options": {"camera": False}}],
    })
    if reverse:
        case = case.model_copy(update={"robots": list(reversed(case.robots))})
    plant = plant_factory(case)()
    try:
        plant.build(case, SEED)
        peer, board = plant.body("scout"), plant.body("carrier")
        assert isinstance(plant.stepping.boot, JointBoot)
        assert plant.stepping.local == (peer,)
        assert board.control_dt == pytest.approx(.005)
        assert peer.control_dt == pytest.approx(.001)
        advance, servo, firmware = Mock(), Mock(), Mock()
        with monkeypatch.context() as patch:
            patch.setattr(board, "advance", advance)
            patch.setattr(board, "control", servo)
            patch.setattr(board, "moment_at", Mock())
            patch.setattr(board, "phase", Mock())
            patch.setattr(peer, "control", firmware)
            plant.step(.05)
        assert firmware.call_count == advance.call_count == 50
        assert [call.args[0] for call in servo.call_args_list] == pytest.approx([n / 200 for n in range(10)])
    finally:
        plant.close()


def test_the_reference_beats_idle_and_each_side_s_drone_and_files_are_its_own(raced):
    """a wins, and the match ends at the decision. Two drones, two firmwares: each its own drone number (its unique
    ID), its fw.log and fw-report.json in its side's `robot/` and neither in the trial's, each side's result naming
    its own log, and every command row naming its side's robot: reference a's count its own rows, idle b's none."""
    r, run = raced
    assert gate_holds(("reference", "idle"), r["outcome"]) and r["ended_by"] == "decision", r["outcome"]
    assert not (run / "robot").exists() and not list(run.glob("fw*")), sorted(p.name for p in run.iterdir())
    logs = {}
    for i, side in enumerate(SIDES):
        report = json.loads((run / side / "robot" / "fw-report.json").read_text())
        host = r["sides"][side]["plant"]["host"]
        assert report["drone"] == i and host["log_sha16"] == report["log_sha16"] and host["faults"] == []
        logs[side] = (run / side / "robot" / "fw.log").read_bytes()
    assert logs["a"] != logs["b"]
    rows = [json.loads(line) for line in (run / "world" / "commands.jsonl").read_text().splitlines()]
    assert {row["robot"] for row in rows} == {"a"} and r["sides"]["a"]["commands_sent"] == len(rows) > 0
    assert r["sides"]["b"]["commands_sent"] == 0


def test_each_drone_starts_and_flies_in_its_own_lane_the_case_s_offset_off_the_spot(raced):
    """The case sets each drone off the spawn spot by its `offset` (0.3 m either side, 0.6 m apart), and the reference
    flies its route moved by as much: b, idle, stands where its offset puts it, and a, which flew its route to the
    spot, holds over the spot moved by its own offset, not over the spot itself."""
    _, run = raced
    trace = [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    spots = WorldMap.load(SHORT.world).spots
    lane = {r.entity: spots[r.spawn][:2] + r.offset for r in SHORT.robots}
    assert abs(lane["b"][0] - lane["a"][0]) == pytest.approx(0.6)  # the case's two lanes, 0.6 m apart
    for side in SIDES:  # each starts in its lane
        assert sum((trace[0]["pos"][side][k] - lane[side][k]) ** 2 for k in (0, 1)) ** 0.5 < 0.05, (side, trace[0])
    held = trace[-1]["pos"]["a"]  # a holds in its own lane at the decision, 0.3 m from the spot
    assert sum((held[k] - lane["a"][k]) ** 2 for k in (0, 1)) ** 0.5 < 0.1, (held, lane["a"])


def test_the_match_replays_to_the_bit_side_by_side(raced):
    """The replay sends each side's rows to its own robot and gives the same record, side by side, and the same trace,
    both drones' poses in it."""
    _, run = raced
    got, trace, expected = replay(run)
    assert differences(got, expected) == []
    recorded = [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    assert first_trace_difference(trace, recorded) is None and set(SIDES) <= set(recorded[-1]["pos"])


def test_a_link_or_replay_given_between_the_build_and_its_reset_raises_and_a_plant_runs_episode_after_episode():
    """What the build and the boot read is in place before them (rtb/mujoco/plant.py, "Setup"): between the build and
    its reset a wire attached to a side or a log to replay is refused where it is given, not left out silently; a
    spectator given then is told at that reset, and one given once reset at the next, which runs as the first did (each
    build closes the robots before it, and the setup is open again). The frames' folder is the one the plant was made
    with."""
    from rtb.mujoco.plant import Setup

    plant = plant_factory(SHORT, record_dir=None)()
    told: list[int] = []
    try:
        plant.build(SHORT, SEED)
        assert plant.setup is Setup.BUILT
        with pytest.raises(RuntimeError, match="MujocoPlant.add_link: refused while BUILT"):
            plant.add_link("a", object())
        with pytest.raises(RuntimeError, match="MujocoPlant.add_replay: refused while BUILT"):
            plant.add_replay("b", Path("fw.log"))
        plant.add_spectator(lambda case, seed: told.append(1))
        plant.reset(SHORT, SEED)
        assert told == [1] and plant.setup is Setup.RESET
        plant.add_spectator(lambda case, seed: told.append(2))
        plant.reset(SHORT, SEED)
        assert told == [1, 2], "the second reset tells the spectator given after the first, and only it"
        plant.add_replay("b", Path("fw.log"))  # the next build's
        with pytest.raises(AttributeError):
            plant.record_dir = Path("frames")
    finally:
        plant.close()
    assert plant.setup is Setup.OPEN


def test_one_plant_runs_two_recorded_episodes_and_takes_a_replay_after_them(tmp_path):
    """Main's contract, which the setup's names keep (rtb/mujoco/plant.py, "Setup"): one plant, two episodes one after
    the other, each with a run folder (each adds its record's spectators before its reset), both run to their limit and
    write their record; a replay given after them is the next build's."""
    from rtb.core.pairs import case_for
    from rtb.core.references.route import RouteReference
    from rtb.core.runner import run_episode
    from rtb.core.world import REPO

    case = case_for(REPO / "cases" / "h1-go.yaml", "crazyflie").model_copy(update={"limit_s": 1.0})
    plant = plant_factory(case)()
    try:
        for i in range(2):
            out = tmp_path / f"run{i}"
            r = run_episode(plant, case, 0, RouteReference(), out_dir=out, stop_on_success=False)
            assert r["sim_time_s"] == pytest.approx(1.0) and (out / "world" / "senses" / "index.json").exists(), i
        plant.add_replay("robot", tmp_path / "fw.log")
    finally:
        plant.close()


def test_both_firmwares_run_at_once_in_every_step_and_are_read_in_the_drones_order(monkeypatch):
    """Each physics step of a match sends both drones' GO before it waits for either's DONE, so both firmwares run at
    once (two after each other would not hold real time: rtb/hosts/firmware.py, "Two at once"), and it reads the two
    DONEs a first, then b, whichever finished first. Seen in what the firmwares were sent and when they were read, over
    50 steps, not timed."""
    from rtb.hosts.firmware import Firmware

    events = []  # (firmware, "go" | "done") in the order they happened
    publish, collect = Firmware.publish, Firmware.collect
    monkeypatch.setattr(Firmware, "publish", lambda fw: (events.append((fw, "go")), publish(fw))[1])
    monkeypatch.setattr(Firmware, "collect", lambda fw, *a: (events.append((fw, "done")), collect(fw, *a))[1])
    plant = plant_factory(SHORT)()
    try:
        plant.reset(SHORT, SEED)
        events.clear()  # the boots, each drone's alone, are before the episode's 0
        for _ in range(50):
            plant.step(0.001)
        side = {plant.body(s).drone.board.fw: s for s in SIDES}
    finally:
        plant.close()
    seen = [(side[fw], what) for fw, what in events]
    assert seen == [("a", "go"), ("b", "go"), ("a", "done"), ("b", "done")] * 50, seen[:8]


def test_a_plant_closes_side_bs_drone_when_side_as_close_fails():
    """The plant closes each robot whatever the one before it raised (rtb/mujoco/plant.py, `_close_robots`): side a's
    drone closing with an error still leaves side b's firmware ended, and the error is the plant's close's."""
    plant = plant_factory(SHORT)()
    with pytest.raises(RuntimeError, match="side a's drone closed with an error"):
        try:
            plant.reset(SHORT, SEED)
            programs = [plant.body(s).drone.board.fw.proc for s in SIDES]
            first = plant.body("a")
            close = first.close

            def close_and_fail() -> None:
                close()
                raise RuntimeError("side a's drone closed with an error")

            first.close = close_and_fail
        finally:
            plant.close()
    assert [p.poll() is not None for p in programs] == [True, True], "each side's firmware has ended"


def test_the_paced_reference_beats_idle_from_side_b_later_than_the_reference(raced):
    """`paced`, the reference at a share of its pace through the kit's pilot, still beats idle, from the other side,
    and decides the race later than the reference did."""
    row = gate_match(plant_factory(SHORT), SHORT, SEED, ("idle", "paced"), save=False)
    assert row["outcome"] == "b" and row["decided_t"] > raced[0]["decided_t"] + 0.2, (row, raced[0]["decided_t"])


def test_a_random_agent_does_not_beat_idle():
    """A random agent, seeded by the seed, on side a against idle on side b: a draw, neither drone holding over the
    door over 4.5 s, about the time the reference takes."""
    case = SHORT.model_copy(update={"limit_s": 4.5})
    row = gate_match(plant_factory(case), case, SEED, ("random", "idle"), save=False)
    assert gate_holds(("random", "idle"), row["outcome"]) and row["outcome"] == "draw", row


CLIENT = textwrap.dedent("""
    import select, sys, time
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.syncLogger import SyncLogger

    uri, cache, dx, dy, told = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5] == "told"
    GIVE_UP_S = 30.0  # a failure's bound, not a wait: each step goes on at what the drone's estimate shows
    cflib.crtp.init_drivers()
    est = LogConfig("est", period_in_ms=50)
    for v in "xyz":
        est.add_variable(f"stateEstimate.{v}", "float")
    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=cache)) as scf:
        scf.wait_for_params()
        if told:  # goes when the test, which watches the world, says so on stdin
            if not select.select([sys.stdin], [], [], GIVE_UP_S)[0] or sys.stdin.readline().strip() != "go":
                sys.exit("never told to go")
        hl = scf.cf.high_level_commander
        with SyncLogger(scf, est) as log:
            def until(ok, what):
                give_up = time.monotonic() + GIVE_UP_S
                for _, row, _ in log:
                    p = [row[f"stateEstimate.{v}"] for v in "xyz"]
                    if ok(p):
                        return p
                    if time.monotonic() > give_up:
                        sys.exit(f"never {what}: {p}")
            x0, y0, _ = until(lambda p: True, "estimated")
            hl.takeoff(0.6, 1.2)
            until(lambda p: p[2] > 0.55, "up")
            hl.go_to(dx, dy, 0.0, 0.0, 1.2, relative=True)
            until(lambda p: abs(p[0] - x0 - dx) < 0.05 and abs(p[1] - y0 - dy) < 0.05, "there")
            hl.land(0.0, 1.2)
            until(lambda p: p[2] < 0.05, "down")
            hl.stop()
    print("flown", flush=True)
""")

# The race with no winner: its success band over the door 1.5-2 m up, where neither drone flies, so no decision ends the
# match while a drone is still flying its move; it ends once both clients are done (`_Watched`), well inside its limit
UNWON = _variant(("region: cafe_door, with_offset: true}", "region: bakery_door, z: [1.5, 2.0]}"),
                 ("goal: cafe_door", "goal: bakery_door"),
                 ("held_for: {seconds: 2", "held_for: {seconds: 1"), ("limit_s: 120", "limit_s: 60"))


class _Watched(Agent):
    """A side whose drone a client flies on its wire, sending nothing itself, while the test watches the world: once
    a's drone is seen up (over 0.4 m) and moving (0.1 m off its start), b's client is told to go, and where b stood
    then is kept (`seen["go"]`); each side closes once both clients are done."""
    name, speaks, privileged, closes = "watched", "raw", True, True

    def __init__(self, clients: dict, seen: dict):
        self.clients, self.seen = clients, seen

    def act(self, obs, truth=None):
        start = self.seen.setdefault("start", {s: truth.pos[s].copy() for s in SIDES})
        a = truth.pos["a"]
        if "go" not in self.seen and a[2] > 0.4 and float(np.hypot(*(a[:2] - start["a"][:2]))) > 0.1:
            self.seen["go"] = {"t": truth.t, "a": a.copy(), "b": truth.pos["b"].copy()}
            self.clients["b"].stdin.write("go\n")
            self.clients["b"].stdin.flush()
        self.done = all(c.poll() is not None for c in self.clients.values())
        return []


def test_each_drone_has_a_radio_link_of_its_own_and_moves_on_its_own_client_alone(tmp_path):
    """Each drone on a wire of its own (`crazyflie_wire.port_of`: a on 19850, b on 19851), each flown by a cflib of its
    own in a process of its own, the world paced to the wall clock: a takes off, flies 0.6 m back towards the road and
    lands; b is told to go once a is seen up and moving, and does the same, flying 0.6 m to its left. Each step of each
    client goes on at what its drone's estimate shows, and b's start at what the world shows, so no step waits on the
    wall clock. Each moved on its own client's commands alone: b was still on the ground when a was in the air, and
    each ended where its own move took it."""
    plant = plant_factory(UNWON)()
    wires = {side: crazyflie_wire.Wire(HOST, crazyflie_wire.port_of(side)) for side in SIDES}
    assert [w.port for w in wires.values()] == [19850, 19851]
    for side, wire in wires.items():
        wire.attach(plant, side)
    cache = Path(tempfile.mkdtemp(prefix="rtb-vs-cf-cache-"))
    moves = {"a": (-0.6, 0.0, "first"), "b": (0.0, 0.6, "told")}  # back and left, in each drone's own frame
    clients = {side: subprocess.Popen([sys.executable, "-c", CLIENT, f"udp://{HOST}:{wires[side].port}",
                                       str(cache / side), *map(str, moves[side])], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for side in SIDES}
    run, seen = tmp_path / "run", {}
    try:
        r = _match(_Watched(clients, seen), _Watched(clients, seen), case=UNWON, out=run, plant=plant,
                   clock="realtime")
    finally:
        for wire in wires.values():
            wire.close()
        outs = {}
        for side, c in clients.items():
            try:
                outs[side] = c.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                c.kill()
                outs[side] = c.communicate()
    assert all("flown" in out for out, _ in outs.values()), {s: err[-2000:] for s, (_, err) in outs.items()}
    assert r["ended_by"] == "parts_over", r  # both clients done, nothing cut short
    trace = [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    start, end = trace[0]["pos"], trace[-1]["pos"]
    z = {side: [row["pos"][side][2] for row in trace] for side in SIDES}
    assert max(z["a"]) > 0.4 and max(z["b"]) > 0.4, (max(z["a"]), max(z["b"]))
    a_up = next(i for i, v in enumerate(z["a"]) if v > 0.4)
    assert z["b"][a_up] < 0.05 and seen["go"]["b"][2] < 0.05, seen  # b had not moved when a was in the air
    # a flew back towards the road (+y, facing the door), b to its left (+x): each its own client's move, and no other
    assert end["a"][1] - start["a"][1] > 0.35 and abs(end["a"][0] - start["a"][0]) < 0.2, (start["a"], end["a"])
    assert end["b"][0] - start["b"][0] > 0.35 and abs(end["b"][1] - start["b"][1]) < 0.2, (start["b"], end["b"])
    for side in SIDES:
        assert r["sides"][side]["plant"]["host"]["link"] == "wire" and r["sides"][side]["commands_sent"] is None
        # a match of two drones keeps the line of a robot with none: its world keeps time less well than a lone one's
        assert r["sides"][side]["clock"]["lag_line_s"] == 1.0, r["sides"][side]["clock"]