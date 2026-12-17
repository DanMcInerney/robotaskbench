"""Versus on the real-time host: two robots of one kit racing in one MuJoCo world, unsealed. cases/versus/sv-race.yaml, for a LeKiwi and a Microduck pair.

What is shown without a stack, each on the code that does it:
- a match's stack is one trial of two robots on the machine's keeper: both boards' CPUs and memory, and what the
  world runs beside for each; it waits where a lone robot's would have room (rtb/keeper/room.py);
- its containers: one world, and each side's robot and volume, each volume at ROOT in its robot's container
  and at its side's place in the world's, each robot's cgroup sampled into its own side's file; all removed at its
  stop (rtb/trial/stack.py's `Stack`);
- the one pacer: both hosts advanced to the step's one moment on the wall before either kit's control, each kit's
  control timed on its own (rtb/hosts/realtime/kit.py's `JointBoot`);
- a void on either side voids the match, a late world's too (rtb/core/voids.py's `match_void`);
- a side's camera is refused by name at the build. A sealed match on the real-time host is
  tests/test_versus_seal_realtime.py's.

And on one stack, booted once, by hand (`manual`: `rtb dev test --manual`; one match of the cheapest pair, a LeKiwi's, about
25 s): the
race shortened to leaving the bakery's door, the reference on side a against idle on side b. Both robots boot together
under one boot and one mark of its end, both hosts keep one origin, the reference wins, b's robot does not move, and
both sides' gates hold, each with its own control's time. The gates on every dev seed of every pair from both sides,
and the baselines, are the benchmark's upkeep (`rtb dev gates`, `rtb dev baseline` with `--robot`), not tests.

By hand only (`rtb dev test --manual`): hv-knife shortened, the house's hunt picking the kitchen knife and stabbing a still
LeKiwi's balloon with it (versus step 7; its rules are shown in process, tests/test_versus_knife.py).
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.core.case import SIDES, load_case
from rtb.core.voids import match_void
from rtb.hosts import docker_cli
from rtb.hosts.realtime import ROOT
from rtb.hosts.realtime import volume_of
from rtb.trial import stack as container
from rtb.hosts.realtime.asks import ask_of
from rtb.hosts.room import NoRoom
from rtb.keeper import client, kinds
from rtb.robots.lekiwi import realtime as lekiwi_realtime

REPO = Path(__file__).resolve().parents[1]
PATH = REPO / "cases" / "versus" / "sv-race.yaml"


def test_a_match_is_one_trial_of_two_robots_and_waits_where_a_lone_one_has_room(keeper_here) -> None:
    """A LeKiwi match asks the keeper once, for both robots: twice a lone LeKiwi's board and what the world runs
    beside for each, against one world. Beside one lone LeKiwi, on a machine with memory for one more and not for
    two, the match waits and gives up by name where another lone one starts."""
    kiwi = lekiwi_realtime.realtime()
    lone, match = ask_of(kiwi, "lekiwi"), ask_of(kiwi, "lekiwi", robots=2)
    assert " x1 in " in lone.kind and " x2 in " in match.kind
    assert match.use.robot_cpus == 2 * lone.use.robot_cpus == 2 * kiwi.cpus
    assert match.use.world_cpus == pytest.approx(kinds.WORLD_CPUS + 2 * kiwi.world_cpus)
    assert match.use.memory_gb > lone.use.memory_gb and client.holds(match)["count"] >= 1
    kept = 0.05 * keeper_here.machine.memory_gb  # what the keeper leaves free whatever is asked (rtb/keeper/room.py)
    keeper_here.look(free_gb=kept + lone.use.memory_gb + (lone.use.memory_gb + match.use.memory_gb) / 2)
    first = client.TrialLine("0a0a0a0a", lone)
    assert client.holds(match)["count"] == 0
    with pytest.raises(NoRoom, match="no room for the trial"):
        client.TrialLine("0b0b0b0b", match, wait_s=0.2)
    keeper_here.kinds.add(lone.kind, kinds.Use(world_cpus=0.3, robot_cpus=0.2, memory_gb=lone.use.memory_gb))
    # its kind's CPUs measured: a second lone one has room, once the keeper has seen that the match's owner gave up
    client.TrialLine("0c0c0c0c", lone, wait_s=10).close()
    first.close()


def test_a_matchs_stack_is_one_world_and_each_sides_robot_and_volume(tmp_path, monkeypatch, keeper_here) -> None:
    """Started against a Docker that records each command: each side's volume is made, mounted at its side's place in
    the world (`volume_of`) and at ROOT in its own robot's container alone; each side's robot's cgroup is sampled by
    the keeper into its side's file in the trial's folder; the stack is one trial, of two robots. Its stop keeps each
    robot's logs in its side's folder and has the keeper remove every container and volume. A lone robot's stack is
    as it always was: one volume at ROOT in both, and its trial asked for one robot."""
    commands = []
    ids = iter(f"{n:064x}" for n in range(1, 100))

    def docker(*args, **kw):
        commands.append(args)
        return next(ids) if args[0] == "run" else ""

    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(docker_cli, "run_container", lambda name, *args, **kw: docker("run", "--name", name, *args))
    monkeypatch.setattr(docker_cli, "logs", lambda name: f"{name} said\n")
    monkeypatch.setattr(container, "_windows", lambda: False)
    kiwi = lekiwi_realtime.realtime()
    stack = container.Stack(kiwi, tmp_path, ["-m", "rtb"], robots=SIDES).start()
    runs = {args[2]: args for args in commands if args[0] == "run"}
    world = runs[stack.world_name]
    for side in SIDES:
        volume = stack.volumes[side]
        assert ("volume", "create") == next(a[:2] for a in commands if a[-1] == volume)
        assert f"type=volume,source={volume},target={volume_of(side)}" in world
        robot = runs[stack.robot_names[side]]
        mounts = [a for a in robot if a.startswith("type=volume")]
        # its own volume, and its camera's inside it, which it cannot write (rtb/hosts/realtime's `CAMERA`)
        assert mounts == [f"type=volume,source={volume},target={ROOT}",
                          f"type=volume,source={stack.camera_volumes[side]},target={ROOT}/camera,readonly"], mounts
        said = dict(b.split("=", 1) for a, b in zip(robot, robot[1:]) if a == "--label")
        assert said["robotaskbench.sample"] == f"{stack.tag}/{side}/{container.ROBOT_CPU}", said
        assert (stack.line.folder / stack.tag / side / container.ROBOT_CPU).exists()
    assert len({*stack.volumes.values()}) == len({*stack.robot_names.values()}) == 2 and volume_of("a") != ROOT
    assert list(keeper_here.trials) == [stack.tag] and stack.line.ask == ask_of(kiwi, "lekiwi", robots=2)
    made = {a[-1] if a[:2] == ("volume", "create") else a[2] for a in commands if a[0] == "run" or a[:2] == ("volume", "create")}
    assert made == {stack.world_name, *stack.robot_names.values(), *stack.volumes.values(), *stack.camera_volumes.values()}
    stack.stop()
    assert keeper_here.removed == [(stack.tag, None)] and keeper_here.trials == {}
    for side in SIDES:
        assert (tmp_path / side / "robot" / "launcher.log").read_text().startswith(f"{stack.robot_names[side]} said")
    commands.clear()
    lone = container.Stack(kiwi, tmp_path / "lone", ["-m", "rtb"]).start()
    runs = {args[2]: args for args in commands if args[0] == "run"}
    pictures, = lone.camera_volumes.values()  # the camera's volume: the world writes it, the robot cannot
    for name, how in ((lone.world_name, ""), (lone.robot_name, ",readonly")):
        assert [a for a in runs[name] if a.startswith("type=volume")] == [
            f"type=volume,source={lone.volume},target={ROOT}",
            f"type=volume,source={pictures},target={ROOT}/camera{how}"]
    assert lone.line.ask == ask_of(kiwi, "lekiwi")
    lone.stop()


class _Host:
    def __init__(self, t0: int, said: list, name: str):
        self.t0, self.said, self.name = t0, said, name
        self.controls: list = []

    def close_gap(self) -> None:
        pass

    def advance(self, t_ns: int) -> None:
        self.said.append((self.name, "advance", self.t0 + t_ns))  # the moment on the wall it waits for

    def note_control(self, t_ns: int, took_ns: int) -> None:
        self.controls.append((self.t0 + t_ns, took_ns))


def test_the_one_pacer_advances_both_hosts_to_one_moment_before_either_kits_control(monkeypatch) -> None:
    """Two kits on hosts powered on 3 ms apart, each on its own clock: at every step both hosts wait for one moment on
    the wall, both before either kit's control runs, the episode's 0 the first step's moment; each kit's control is
    timed on its own and noted at that moment, on its own host."""
    from rtb.hosts.realtime import kit as kit_module
    from rtb.hosts.realtime.kit import Gap, JointBoot, RealtimeKit

    said: list = []

    class Kit(RealtimeKit):
        step_ns = 2_000_000

        def __init__(self, name: str, t0: int):
            self.name, self.stall, self.phase = name, None, Gap(_Host(t0, said, name))  # booted, both

        def build(self, *args) -> None:
            pass

        def step_body(self, moment) -> None:
            said.append((self.name, "control", self.phase.host.t0 + moment.t_ns))

    clock = iter(range(10**9, 10**12, 7_000))  # the wall's moments, 7 us apart: each read of it a later one
    monkeypatch.setattr(kit_module, "time", SimpleNamespace(monotonic_ns=lambda: next(clock),
                                                            perf_counter_ns=lambda: next(clock)))
    a, b = Kit("a", 5_000_000), Kit("b", 8_000_000)
    joint = JointBoot([a, b], None, None)
    late = float(np.add.accumulate(np.full(200_000, 0.002))[-1])  # 400 s by MuJoCo's clock, 1 ns over
    for step, t in ((0, 0.0), (1, 0.002), (2, 0.004), (200_000, late)):
        said.clear()
        joint.control(t)
        assert [(who, what) for who, what, _ in said] == [("a", "advance"), ("b", "advance"),
                                                          ("a", "control"), ("b", "control")], said
        moments = {at for _, _, at in said}
        origins = {kit.host.t0 + kit.phase.anchor_ns for kit in (a, b)}  # the episode's 0 on the wall, by each kit
        assert len(origins) == 1 and moments == {origins.pop() + step * 2_000_000}, (said, a.phase, b.phase)
    assert [at for at, _ in a.host.controls] == [at for at, _ in b.host.controls]
    assert all(took > 0 for kit in (a, b) for _, took in kit.host.controls)


def test_a_void_on_either_side_voids_the_match_and_names_every_side_void() -> None:
    """Either side's gate's void (a late world is both robots' and each side's gate sees it: charged to neither) or the
    seal's voids the match, the first side's deciding and every void side named; with none, the match counts."""
    late = {"failure": "world_late", "why": "the world was 80 ms late"}
    clean = {"plant": {"gate": {"void": None}}}
    assert match_void({"a": clean, "b": clean}) == {}
    got = match_void({"a": clean, "b": {"plant": {"gate": {"void": late}}}})
    assert got == {"void": {**late, "why": "side b: the world was 80 ms late", "sides": ["b"]}}
    both = match_void({"a": {"void": {"failure": "x", "why": "y"}}, "b": {"plant": {"gate": {"void": late}}}})
    assert both["void"]["failure"] == "x" and both["void"]["sides"] == ["a", "b"]


def test_each_side_of_a_real_time_match_has_a_camera_of_its_own_at_the_build() -> None:
    """sv-race gives each robot its cameras (its case's option, as s1-go's): the build makes each side an eye of its
    own, on its own robot (the two stand 0.6 m apart across the bakery's door, so their cameras do), and none draws on a
    plant that does not render. With either side's camera switched off, the other keeps its own."""
    from rtb.mujoco.plant import MujocoPlant

    case = load_case(PATH)
    plant = MujocoPlant(render=False)
    try:
        plant.build(case, 0)
        assert set(plant.eyes) == {"a", "b"} and all(eye.camera is None for eye in plant.eyes.values())
        a, b = (np.array(plant.eyes[side].pose()[:3]) for side in ("a", "b"))
        assert abs(float(np.linalg.norm(a - b)) - 0.6) < 0.01, (a, b)
    finally:
        plant.close()
    one = case.model_copy(update={"robots": [r.model_copy(update={"options": {"camera": False}}) if r.entity == "b"
                                             else r for r in case.robots]})
    plant = MujocoPlant(render=False)
    try:
        plant.build(one, 0)
        assert set(plant.eyes) == {"a"}
    finally:
        plant.close()


def _short():
    """sv-race shortened for a LeKiwi pair: out of the bakery's door's paving and 1 s held there, each reference driving
    to the sidewalk's spot behind it (s_bakery, 1.6 m) set off by its own offset; 16 s to do it in."""
    text = PATH.read_text(encoding="utf-8")
    for side in SIDES:
        old = (f"{{held_for: {{seconds: 2, check: {{inside: {{entity: {side}, region: cafe_door, "
               f"with_offset: true}}}}}}}}")
        assert old in text, old
        text = text.replace(old, f"{{held_for: {{seconds: 1, check: {{not: {{inside: {{entity: {side}, "
                                 f"region: bakery_door}}}}}}}}}}")
    for old, new in (("goal: cafe_door", "goal: s_bakery"), ("limit_s: 200", "limit_s: 16")):
        assert old in text, old
        text = text.replace(old, new)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / PATH.name
        path.write_text(text, encoding="utf-8")
        return load_case(path)


@pytest.mark.manual  # a real-time stack: `rtb dev test --manual` alone runs it
@pytest.mark.parametrize("match", ["lekiwi"])  # the world lane runs it in a match's stack: one world, both robots
def test_two_lekiwis_boot_together_under_one_pacer_and_race_within_the_real_time_limits(match, tmp_path,
                                                                                       monkeypatch) -> None:
    """One match, booted once: the reference on side a against idle on side b. Both robots boot together, one mark of
    the boot's end in the stack's out; both hosts keep one origin on the wall; a wins at the decision; b's robot stays
    where it started; and both sides' gates hold at their kit's limits, each with its own control's time in the step."""
    from rtb.core.agents import DoNothing, Reference
    from rtb.core.runner import run_match
    from rtb.hosts.realtime import kit as kit_module
    from rtb.mujoco.plant import Joint, MujocoPlant

    marks = []
    mark = kit_module._mark_booted
    monkeypatch.setattr(kit_module, "_mark_booted", lambda t: (marks.append(t), mark(t)))
    case = _short()
    assert case.kit == match
    plant = MujocoPlant()
    run = tmp_path / "run"
    try:
        r = run_match(plant, case, 0, Reference(), DoNothing(), out_dir=run)
        # one boot of both: a lone boot each would mark twice
        assert isinstance(plant.stepping, Joint) and len(marks) == 1, marks
        lag_ms = {side: plant.adapters[side].REALTIME.limits.lag_ms for side in SIDES}
    finally:
        plant.close()
    assert "void" not in r, r.get("void")
    assert r["outcome"] == "a" and r["ended_by"] == "decision", (r["outcome"], r["ended_by"], r["decided_t"])
    trace = [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    start, end = trace[0]["pos"]["b"], trace[-1]["pos"]["b"]
    assert abs(end[0] - start[0]) < 0.05 and abs(end[1] - start[1]) < 0.05, (start, end)
    for side in SIDES:
        plant_report = r["sides"][side]["plant"]
        gate = plant_report["gate"]  # nothing voided, and nothing scored against the solver
        assert gate["void"] is None and gate["scored"] == [] and gate["worst"]["lag_ms"] < lag_ms[side], gate
        assert 0.0 < plant_report["control_ms"] < lag_ms[side], plant_report  # its kit's part of the world's step
        saved = json.loads((run / side / "robot" / "realtime.json").read_text())  # its own host's report, its side's
        other = run / SIDES[1 - SIDES.index(side)] / "robot" / "realtime.json"
        assert saved["control"] and saved["t0_wall_ns"] != json.loads(other.read_text())["t0_wall_ns"]


KNIFE = REPO / "cases" / "versus" / "hv-knife.yaml"


def _short_hunt():
    """hv-knife shortened: a starts in the kitchen's west doorway facing its knife, b stands still in the corridor
    before the study's door facing west, its balloon towards the kitchen; 45 s to do it in."""
    text = KNIFE.read_text(encoding="utf-8")
    for old, new in (("entity: a, spawn: bathroom, yaw: 1.5708,", "entity: a, spawn: kitchen_w, yaw: 0,"),
                     ("entity: b, spawn: living, offset: [0.8, 0.1], yaw: 1.5708,",
                      "entity: b, spawn: corr_study, yaw: 3.1416,")):
        assert old in text, old
        text = text.replace(old, new, 1)
    text, n = re.subn(r"(?m)^limit_s: \d+$", "limit_s: 45", text)
    assert n == 1
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / KNIFE.name
        path.write_text(text, encoding="utf-8")
        return load_case(path)


@pytest.mark.manual  # a stack's boot and a 45 s match: tests/test_versus_knife.py shows the rules in process
@pytest.mark.parametrize("match", ["lekiwi"])
def test_the_hunt_picks_the_kitchen_knife_and_pops_a_still_lekiwis_balloon_with_it(match, tmp_path) -> None:
    """The house's hunt on one stack: a's reference takes the kitchen knife from its stand, carries it, comes up behind
    b and stabs; a wins at the decision, holding the knife on b's balloon, and touched nobody."""
    from rtb.core.agents import DoNothing, Reference
    from rtb.core.runner import run_match
    from rtb.mujoco.plant import MujocoPlant

    case = _short_hunt()
    plant = MujocoPlant()
    run = tmp_path / "run"
    try:
        r = run_match(plant, case, 0, Reference(), DoNothing(), out_dir=run)
    finally:
        plant.close()
    assert "void" not in r, r.get("void")
    assert r["outcome"] == "a" and r["ended_by"] == "decision", (r["outcome"], r["ended_by"], r["decided_t"])
    trace = [json.loads(line) for line in (run / "world" / "trace.jsonl").read_text().splitlines()]
    knife0, knife1 = trace[0]["pos"]["kitchen_knife"], trace[-1]["pos"]["kitchen_knife"]
    assert knife1[2] > knife0[2] + 0.1, (knife0, knife1)  # lifted off its stand, carried at the balloon's height
    safety = r["sides"]["a"]["safety"]
    assert safety["disqualified_by"] is None and safety["contacts"] == [], safety
