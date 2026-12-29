"""A match or a team on the real-time host, with Docker a stand-in: each side's containers, networks and cuts are its
own, and both robots are let go at one moment. The real match, probed from inside its containers, is
tests/test_versus_seal_realtime_stack.py's."""

from __future__ import annotations

import itertools
import json
import os
import time
from functools import partial
from pathlib import Path

import mujoco
import pytest
import yaml
from daemon import Daemon, after
from keeper_standin import KeeperHere

from rtb.box.network import WayOut
from rtb.box.share import CPUS, DISK_GB, MEMORY_GB
from rtb.core.case import SIDES, load_case
from rtb.fake.plant import KinematicPlant
from rtb.hosts.realtime import AGENT_SET, HOLD, ROOT, BootFailed, volume_of
from rtb.hosts.realtime import kit as kit_module
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.hosts.room import NoRoom
from rtb.install.images import ref
from rtb.keeper import client
from rtb.kits.wire import Wire
from rtb.mujoco.plant import MujocoPlant
from rtb.robots import KITS
from rtb.robots.lekiwi import realtime as lekiwi_realtime
from rtb.trial import boxes, wiring
from rtb.trial import trial as seal
from rtb.trial.live import play
from rtb.trial.trial import Trial
from tests.live import Ask, living

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "cases" / "versus" / "sv-race.yaml"  # two LeKiwis
LONE = REPO / "tests" / "fixtures" / "w01.yaml"  # one
OFFLINE = WayOut(internet=False)


def shaped(docker: Daemon, container: str) -> list[tuple]:
    """The links laid on a container's interface from one beside it."""
    return [args[args.index("--network") + 2:] for args in docker.calls
            if args[:2] == ("run", "--rm") and f"container:{container}" in args and args[-1].startswith("tc ")]


def test_a_sealed_match_puts_each_side_on_its_own_network_with_its_own_volumes_and_cutter(tmp_path, monkeypatch):
    docker = Daemon(monkeypatch, tmp_path / "lone")
    lone = Trial(LONE, 0, tmp_path / "lone", robot="lekiwi", way_out=OFFLINE)
    lone.line = client.TrialLine(lone.tag, lone.ask())
    lone._shape("X", lone.sides["robot"])
    lone.line.close()
    (link,) = shaped(docker, "X")  # each side's link is a lone LeKiwi's

    out = tmp_path / "match"
    docker = Daemon(monkeypatch, out)
    with Trial(CASE, 0, out, way_out=OFFLINE) as m:
        runs, stack = docker.runs(), m.stack
        world = runs[stack.world_name]
        assert after(world, "--network") == "none" and world.count("--network") == 1 and f"{HOLD}=1" in world
        for side, other in (SIDES, reversed(SIDES)):
            mine, theirs = m.sides[side], m.sides[other]
            robot, agent, cutter = runs[stack.robot_names[side]], runs[mine.box], runs[mine.cutter]
            assert f"type=volume,source={mine.volume},target={seal.WORLD_BOX}-{side}" in world
            assert f"{side}={seal.WORLD_BOX}-{side}/{seal.TASKS}" in world  # its task channel, on its box's volume
            # the robot: its own devices, which the world drives, and its camera's folder, which it can't write to
            assert robot.count("--network") == 1 and after(robot, "--network") == mine.network
            assert [a for a in robot if a.startswith("type=volume")] == [
                f"type=volume,source={stack.volumes[side]},target={ROOT}",
                f"type=volume,source={stack.camera_volumes[side]},target={ROOT}/camera,readonly"], robot
            assert f"type=volume,source={stack.volumes[side]},target={volume_of(side)}" in world
            assert f"type=volume,source={stack.camera_volumes[side]},target={volume_of(side)}/camera" in world
            # its solver: its own network and task channel, no capability, and its robot's address
            assert agent.count("--network") == 1 and after(agent, "--network") == mine.network != theirs.network
            assert [a for a in agent if a.startswith("type=volume")] == [
                f"type=volume,source={mine.volume},target={boxes.BOX_RUN}"], agent
            assert after(agent, "--cap-drop") == "ALL"
            env = dict(b.split("=", 1) for a, b in zip(agent, agent[1:]) if a == "-e")
            assert env == {"ROBOT_HOST": mine.address, "RTB_TASKS": boxes.BOX_TASKS} and mine.address != theirs.address
            # its cutter waits for its own cut
            assert after(cutter, "--network") == f"container:{mine.box}"
            script = cutter[-1]
            assert f"[ -e /out/cut-{side} ]" in script and f"/out/{seal.CUT_DONE}-{side};" in script, script
            assert f"/out/cut-{other}" not in script and f"{seal.CUT_DONE}-{other}" not in script, script
            assert shaped(docker, stack.robot_names[side]) == [link], script
            assert script.startswith("{ " + link[-1] + "; } || exit 1; "), script
        assert len({*stack.volumes.values(), *stack.camera_volumes.values(), *(m.sides[s].volume for s in SIDES)}) == 6
        ask = KeeperHere.active.asked(m.tag)  # one trial: both robots, and a box for each side's solver
        assert " x2 in " in ask.kind and ask.use.robot_cpus == 2 * lekiwi_realtime.realtime().cpus, ask
        assert [(box.cpus, box.memory_gb, box.disk_gb) for box in ask.boxes] == [(CPUS, MEMORY_GB, DISK_GB)] * 2, ask
        assert m.box("a") == m.sides["a"].box

        # side a's cut in time, and side b's cutter never heard from
        monkeypatch.setattr(wiring, "CUT_GONE_S", 0.2)
        (out / "world" / "result.json").write_text(json.dumps({"outcome": "a", "sides": {"a": {}, "b": {}}}))
        for side in SIDES:
            (out / f"cut-{side}").write_text("1000.000\n")
        (out / f"{seal.CUT_DONE}-a").write_text("1000.04 down\n")
        result = m.result(wait_s=1)
    assert result["cut_delay_s"] == {"a": 0.05, "b": None}, result
    assert result["void"]["failure"] == "cut_missed" and result["void"]["why"].startswith("side b: "), result["void"]
    assert result["void"]["name"] == m.sides["b"].cutter
    assert docker.kinds == {} and KeeperHere.active.trials == {}


@pytest.mark.parametrize("boot_fails", [False, True])
def test_a_sides_box_that_was_made_but_not_started_is_removed(tmp_path, monkeypatch, boot_fails):
    """With the trial, or before the robots' failed boot is tried again: its name is then free."""
    m = Trial(CASE, 0, tmp_path / "match", way_out=OFFLINE)
    box = m.sides["b"].box
    ran = []

    def fails(args: tuple) -> bool:
        if args[:2] == ("run", "-d") and after(args, "--name") == box:
            ran.append(box)
            return len(ran) == 1
        return False

    docker = Daemon(monkeypatch, tmp_path / "match", fails=fails, boots_failing=int(boot_fails))
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.3)
    if boot_fails:
        with m:
            assert len(ran) == 2 and docker.removed.count(box) == 1
    else:
        with pytest.raises(RuntimeError, match="the trial's setup in the robot's boot failed"):
            m.__enter__()
    assert m.sides["a"].box in docker.runs() and docker.kinds == {}


class _Host:
    """A kit's host as the joint boot sees it: booted at once, and each call it gets kept, in order, in `said`."""

    def __init__(self, name: str, said: list):
        self.name, self.said, self.t0, self.exits, self.launcher_gone = name, said, 0, {}, False

    def power_on(self) -> None:
        self.t0 = time.monotonic_ns()

    def open_gap(self) -> None:
        self.said.append((self.name, "gap", Path(self.out, AGENT_SET).exists()))

    def check(self) -> None:
        pass

    def advance(self, t_ns: int) -> None:
        pass

    def note_control(self, t_ns: int, took_ns: int) -> None:
        pass


def test_the_joint_boot_holds_both_robots_under_the_seal_and_releases_both_at_its_one_mark(tmp_path, monkeypatch):
    """Held, both run on past the boot until the trial has set its agents. Only then do both gaps open."""
    monkeypatch.setattr(kit_module, "WORLD_OUT", str(tmp_path))
    said: list = []

    class Kit(RealtimeKit):
        REALTIME = lekiwi_realtime.realtime()
        boot_limit_s = 5.0
        step_ns = 2_000_000  # the model's, MuJoCo's own default

        def __init__(self, name: str):
            self.entity = name

        def meet(self, case, seed: int) -> None:
            self.host = _Host(self.entity, said)
            self.host.out = tmp_path

        def build(self, *args) -> None:
            pass

        def booted(self, host) -> bool:
            return True

        def step(self, t: float) -> None:
            self.steps += 1
            if self.entity == "a" and self.steps == 200 and os.environ.get(HOLD):  # the seal's mark, mid-hold
                (tmp_path / AGENT_SET).write_text("")

    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    data = mujoco.MjData(model)
    for held in (False, True):
        said.clear()
        (tmp_path / AGENT_SET).unlink(missing_ok=True)
        if held:
            monkeypatch.setenv(HOLD, "1")
        a, b = Kit("a"), Kit("b")
        data.time = 0.0
        RealtimeKit.boot_together([a, b], model, data, None, 0, partial(RealtimeKit.control_together, [a, b]))
        assert (tmp_path / kit_module.BOOTED).exists()
        assert [(who, what) for who, what, _ in said] == [("a", "gap"), ("b", "gap")], said
        assert all(set_ is held for _, _, set_ in said), said  # held: the gaps opened only once the mark was there
        if held:
            assert a.boot_steps == b.boot_steps >= 200, (a.boot_steps, b.boot_steps)


def test_a_sealed_worlds_look_at_the_gap_before_its_ready_line_is_each_robots(tmp_path):
    """Side b's failed boot stops the world before it says it is ready, so no agent is started on it."""
    looked = []

    class Robot:
        def __init__(self, side: str):
            self.side = side

        def before_ready(self) -> None:
            looked.append(self.side)
            if self.side == "b":
                raise BootFailed("gap_missed: side b's robot answered late in the gap")

    class Plant(KinematicPlant):
        adapters = {"a": Robot("a"), "b": Robot("b")}
        before_ready = MujocoPlant.before_ready

    ready = []
    case = load_case(REPO / "tests" / "fixtures" / "v01.yaml")
    with pytest.raises(BootFailed, match="side b's robot"):
        play(Plant(), case, 0, tasks={s: str(tmp_path / s) for s in SIDES}, on_ready=lambda: ready.append(True))
    assert looked == ["a", "b"] and ready == []


@pytest.mark.clock
def test_a_match_that_ends_with_a_side_still_on_its_wire_cuts_it_as_the_world_stops(tmp_path):
    """A match has no window after it, so a side that never closed is cut at the limit, once, as the other was when its
    part ended."""
    class Cuttable(Wire):
        logs_commands = True

        def __init__(self):
            super().__init__("127.0.0.1")
            self.cuts = 0

        def cut(self) -> None:
            super().cut()
            self.cuts += 1

        def waiting(self) -> bool:
            return False

        def receive(self, ep, plant) -> None:
            pass

        def send(self, ep, plant) -> None:
            pass

        def address(self) -> dict:
            return {}

    case = load_case(REPO / "tests" / "fixtures" / "v01.yaml").model_copy(update={"limit_s": 1.0})
    wires = {s: Cuttable() for s in SIDES}
    with living(KinematicPlant(), case, sides=SIDES, wires=wires) as (at, out):
        with Ask(at["a"]) as a, Ask(at["b"]) as b:
            assert a("close")["ok"] and b("status")["over"] is False  # side b never closes
    assert out["ended_by"] == "limit" and out["sides"]["a"]["client_closed_t"] is not None, out
    assert out["sides"]["b"]["client_closed_t"] is None, out
    assert {s: w.cuts for s, w in wires.items()} == {"a": 1, "b": 1}


def test_a_match_never_measured_starts_alone_and_another_waits_for_it(tmp_path, monkeypatch):
    Daemon(monkeypatch, tmp_path)
    first, second = (Trial(CASE, 0, tmp_path / n, way_out=OFFLINE) for n in "12")
    held = client.holds(first.ask())
    assert held["count"] == 1 and held["never"] is None, held
    line = client.TrialLine(first.tag, first.ask())
    with pytest.raises(NoRoom, match="no room for the trial"):
        client.TrialLine(second.tag, second.ask(), wait_s=0.2)
    line.close()


def test_any_two_robots_with_computers_of_their_own_may_meet(tmp_path):
    case = load_case(CASE)
    assert seal.refusal(case) is None and Trial(CASE, 0, tmp_path / "both").cameras == ("a", "b")
    for first, second in itertools.combinations_with_replacement(sorted(KITS), 2):
        a, b = (r.model_copy(update={"name": kit, "options": {}}) for r, kit in zip(case.robots, (first, second)))
        assert seal.refusal(case.model_copy(update={"robots": [a, b]})) is None, (first, second)


# --------------------------------------------------------------------------------------------------------------- a team
def team(path: Path, roster: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({
        "id": "named-team", "engine": "mujoco", "world": "street", "say": "Go to the cafe.", "category": ["go"],
        "limit_s": 30, "seeds": {"dev": [0]}, "success": {"inside": {"entity": "lead", "region": "cafe_door"}},
        "roster": [{"id": "lead", "robot": "lekiwi", "spawn": "bakery_door"}, *roster]}))
    return path


@pytest.mark.parametrize("peer", ["box-lead", "lead-camera", "done-lead", "world"])
def test_roster_cannot_alias_another_robots_volume_cut_marker_or_the_world(tmp_path, peer):
    path = team(tmp_path / "team.yaml", [{"id": peer, "robot": "lekiwi", "spawn": "s_e"}])
    assert "roster entity" in seal.refusal(load_case(path))


def test_a_team_has_a_box_for_each_solver_and_none_for_a_scripted_robot(tmp_path, monkeypatch):
    out = tmp_path / "trial"
    path = team(tmp_path / "team.yaml", [
        {"id": "walker", "robot": "microduck", "spawn": "s_bakery"}, {"id": "scout", "robot": "lekiwi", "spawn": "s_w"},
        {"id": "courier", "robot": "lekiwi", "spawn": "s_e", "role": "scripted",
         "script": {"kind": "route", "goal": "s_bakery"}}])
    out.mkdir()
    for mark in ("cut-lead", "cut-done-scout", "cut-walker"):  # another run's
        (out / mark).touch()
    docker = Daemon(monkeypatch, out)
    with Trial(path, 0, out, camera=False, way_out=OFFLINE) as trial:
        runs, stack = docker.runs(), trial.stack
        assert not list(out.glob("cut-*"))
        players = {"lead", "walker", "scout"}
        assert {side.name for side in trial.boxed} == set(trial.sides) == players
        assert set(stack.robot_names) == players | {"courier"} and len(set(stack.volumes.values())) == 4
        assert len({side.network for side in trial.boxed}) == len({side.box for side in trial.boxed}) == 3
        for entity, name in stack.robot_names.items():
            assert ref("microduck" if entity == "walker" else "lekiwi") in runs[name]
            network = after(runs[name], "--network")
            if entity == "courier":
                assert network == "none"
                continue
            assert after(runs[trial.sides[entity].box], "--network") == network == trial.sides[entity].network
            assert f"{entity}={trial.world_tasks(entity)}" in runs[trial.world]
        ask = trial.ask()
        assert len(ask.boxes) == 3 and ask.devices == ()
        assert ask.use.robot_cpus == sum(kit.cpus for kit in stack.computers.values())
        with pytest.raises(ValueError, match="has no box"):
            trial.box("courier")
