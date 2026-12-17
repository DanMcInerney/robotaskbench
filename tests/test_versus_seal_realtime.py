"""A match of two solvers on the real-time host (rtb/trial/trial.py, "On the real-time host"): two LeKiwis of cases/versus/sv-race.yaml, each robot's container and its agent's on a network of its own, the
world on none, each side's endpoint a socket on a bridge volume of its own.

What is shown without a stack, each on the code that does it, with Docker a recorder and a stand-in world that holds its
ready line until the seal's mark, as the world's process (`python -m rtb.trial`) under `HOLD` does
(rtb/hosts/realtime/kit.py):
- the seal's and the stack's Docker commands for a sealed match: each robot's container on its own side's network, the
  world on none and mounting both bridge volumes, each agent on its own network with its own volume alone, its robot's
  address and no capability, each side's link laid as a lone sealed LeKiwi's is, each cutter in its own agent's network
  namespace waiting for its own side's cut; both agents started before the one mark, the world ready only after it; and
  every container, volume and network removed at the end;
- each side's cut judged on its own, either's miss voiding the match by name;
- the joint boot holds both robots under the seal's hold and opens both gaps only at its one mark, and a sealed
  world's look at the gap before its ready line is each robot's;
- the sealed match is one trial, which asks the machine's keeper once, with both robots and both agents' boxes,
  their memory and disk; never measured, it starts only with no other trial on the machine, and says what it waits
  for; and a lone sealed stack asks as it always did;
- what stays refused, by name: a camera stream on one side alone, a kit not shown sealed in a match, a way out (a
  camera on either side is taken: the last test seals two LeKiwis with theirs).

The real match, its isolation probed from inside each container with its breaks, is by hand
(tests/test_versus_seal_realtime_stack.py, `rtb dev test --manual`), and needs the machine alone.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from keeper_standin import KeeperHere
from test_seal_verdict import world_fails_to_boot

from rtb.core.case import SIDES, load_case
from rtb.box.network import WayOut
from rtb.core.ending import Telling
from rtb.hosts import docker_cli, gpus
from rtb.hosts.realtime import AGENT_SET, HOLD, ROOT
from rtb.hosts.realtime import volume_of
from rtb.trial import stack as container
from rtb.box.share import CPUS, DISK_GB, MEMORY_GB
from rtb.keeper import client
from rtb.robots.lekiwi import realtime as lekiwi_realtime
from rtb.trial import trial as seal
from rtb.trial.trial import Trial

REPO = Path(__file__).resolve().parents[1]
CASE = REPO / "cases" / "versus" / "sv-race.yaml"
LONE = REPO / "tests" / "fixtures" / "w01.yaml"  # a lone LeKiwi's case, for the link it is sealed with
# every test here has a keeper in its own process, in the machine's place (tests/keeper_standin.py)
pytestmark = [pytest.mark.contract, pytest.mark.usefixtures("keeper_here")]


class _Docker:
    """Docker as a recorder: every call kept; each container's address on a network its own, made up from its name;
    the interface with the network's hardware address eth0; the watch's look and `df` answered; and the world, once run,
    a stand-in that holds its ready line until the seal's `AGENT_SET` and then writes it with the endpoints it was
    given, as the world's process under `HOLD` does."""

    def __init__(self, out: Path):
        self.out, self.calls, self.ready_after_set = out, [], None

    def __call__(self, *args, check=True, stderr=False, timeout=None):
        self.calls.append(args)
        if args[0] == "run" and "-d" in args:
            if any(a.startswith("rtb-world-") for a in args[:4]):
                threading.Thread(target=self._world, args=(args,), daemon=True).start()
            return "f" * 64
        if args[0] == "inspect" and "IPAddress" in args[2]:
            net = args[2].split('"')[1]
            return f"10.{1 + net.endswith('-b')}.0.{7 if 'robot' in args[3] else 9}"
        if args[:3] == ("inspect", "-f", docker_cli.STATE):
            return "true 0 false"
        if args[0] == "inspect" and "MacAddress" in args[2]:
            return "02:42:0a:00:00:07"
        if args[0] == "exec" and "grep" in " ".join(args):
            return f"{seal.NET_DEVICES}/eth0/address"
        if args[:3] == ("container", "inspect", "--size"):
            return "\n".join(f"/{name} 10" for name in args[5:])
        if args[0] == "exec" and args[2:] == ("df", "-Pk", "/"):
            return "Filesystem 1024-blocks Used Available Capacity Mounted on\noverlay 1 1 524288000 5% /"
        return ""

    def _world(self, args: tuple) -> None:
        deadline = time.monotonic() + 20
        while not (self.out / AGENT_SET).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.ready_after_set = (self.out / AGENT_SET).exists()
        sides = [args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--endpoint"]
        tasks = [args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--tasks"]
        Telling(self.out).ready({"ready": dict(sides), "tasks": dict(tasks)})

    def runs(self) -> dict[str, tuple]:
        return {args[args.index("--name") + 1]: args for args in self.calls if args[0] == "run" and "--name" in args}


def _named(args: tuple) -> str:
    """The name of what a recorded `docker run` or `create` made."""
    return args[args.index("--name") + 1] if args[0] == "run" else args[-1]


def _recorded(monkeypatch, out: Path) -> tuple[_Docker, list]:
    """Docker a recorder, and the names of everything the test's keeper was asked to remove: those given it, or
    everything that carries the trial's label."""
    docker, removed = _Docker(out), []
    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(seal.Trial, "_equip", lambda self, box: None)  # nothing here has a Docker to put `rtb-task` in a box with
    monkeypatch.setattr(docker_cli, "run_container", lambda name, *args: docker("run", "-d", "--name", name, *args))
    monkeypatch.setattr(docker_cli, "logs", lambda name: "")
    # The render scene a camera reads is not built here: Docker is a recorder and nothing is drawn, and no GPU's
    # state is asked for (the machine has none)
    monkeypatch.setattr(seal, "prepare_camera", lambda case_path, seed: None)
    monkeypatch.setattr(gpus, "_FOUND", [])
    monkeypatch.setattr(container, "_windows", lambda: False)

    def keeper_removes(trial: str, only: list[str] | None) -> tuple[list[str], list[str]]:
        made = [_named(args) for args in docker.calls if f"robotaskbench.trial={trial}" in args and (
            (args[0] == "run" and "--name" in args) or args[:2] in (("volume", "create"), ("network", "create")))]
        gone = [name for name in made if only is None or name in only]
        removed.extend(gone)
        return gone, []

    KeeperHere.active.docker = SimpleNamespace(keeper_removes=keeper_removes)
    return docker, removed


def _link(args: tuple) -> tuple:
    """What a recorded link-laying command does, past whose container's network it joins."""
    return args[args.index("--network") + 2:]


def _shaped(docker: _Docker, name: str) -> list[tuple]:
    return [a for a in docker.calls if a[:2] == ("run", "--rm") and f"container:{name}" in a and "tc" in a]


def test_a_sealed_lekiwi_match_puts_each_side_on_its_own_network_with_its_own_bridge_and_cutter(tmp_path, monkeypatch):
    """The seal's and the stack's Docker commands for one sealed LeKiwi match (the module's text), and each side's cut
    judged on its own."""
    out = tmp_path / "match"
    docker, removed = _recorded(monkeypatch, out)
    lone_link = []  # the link a lone sealed LeKiwi's containers get: the same command on each of the match's four
    monkeypatch.setattr(docker_cli, "docker", lambda *a, **k: lone_link.append(a) or "")
    lone = seal.Trial(LONE, 0, tmp_path / "lone", robot="lekiwi", way_out=WayOut(internet=False))
    lone.line = client.TrialLine(lone.tag, lone.ask())
    lone._shape("X")
    lone.line.close()
    assert lone_link and "netem" in lone_link[0]
    monkeypatch.setattr(docker_cli, "docker", docker)

    with Trial(CASE, 0, out, way_out=WayOut(internet=False)) as m:
        runs = docker.runs()
        stack = m.stack
        world = runs[stack.world_name]
        assert world[world.index("--network") + 1] == "none" and world.count("--network") == 1
        assert f"{HOLD}=1" in world
        for side in SIDES:
            assert f"type=volume,source={m.box_volumes[side]},target={seal.WORLD_BOX}-{side}" in world
            assert f"{side}={seal.REALTIME_ENDPOINT}-{side}" in world  # its endpoint on the bridge: the world's own
            assert f"{side}={seal.WORLD_BOX}-{side}/{seal.TASKS}" in world  # its task channel, on its box's volume
        assert ("--wire", "a=0.0.0.0") == world[world.index("--wire"):world.index("--wire") + 2]
        made = [a[-1] for a in docker.calls if a[:2] == ("network", "create")]
        assert made == [m.networks[s] for s in SIDES], made
        for side, other in (("a", "b"), ("b", "a")):
            robot, agent = runs[stack.robot_names[side]], runs[m.boxes[side]]
            assert robot.count("--network") == 1 and robot[robot.index("--network") + 1] == m.networks[side]
            # its own device volume, the one the world drives as this side's robot (`volume_of`), and not the other's
            # its own volume, and its camera's inside it, which it cannot write and the world can
            assert [a for a in robot if a.startswith("type=volume")] == [
                f"type=volume,source={stack.volumes[side]},target={ROOT}",
                f"type=volume,source={stack.camera_volumes[side]},target={ROOT}/camera,readonly"], robot
            assert f"type=volume,source={stack.volumes[side]},target={volume_of(side)}" in world
            assert f"type=volume,source={stack.camera_volumes[side]},target={volume_of(side)}/camera" in world
            assert stack.volumes[side] != stack.volumes[other]
            assert agent.count("--network") == 1 and agent[agent.index("--network") + 1] == m.networks[side]
            mounts = [a for a in agent if a.startswith("type=volume")]
            assert mounts == [f"type=volume,source={m.box_volumes[side]},target={seal.BOX_RUN}"], mounts
            assert not any(m.box_volumes[other] in a or m.networks[other] in a for a in agent), agent
            assert "--cap-drop" in agent and agent[agent.index("--cap-drop") + 1] == "ALL"
            env = dict(agent[i + 1].split("=", 1) for i, a in enumerate(agent) if a == "-e")
            assert env == {"ROBOT_HOST": m.robot_ips[side], "RTB_TASKS": seal.BOX_TASKS}, env
            assert m.robot_ips[side] == f"10.{1 + (side == 'b')}.0.7"
            cutter = runs[m.cutters[side]]
            assert cutter[cutter.index("--network") + 1] == f"container:{m.boxes[side]}"
            script = cutter[-1]
            assert f"[ -e /out/cut-{side} ]" in script and f"/out/{seal.CUT_DONE}-{side};" in script, script
            assert f"/out/cut-{other}" not in script and f"{seal.CUT_DONE}-{other}" not in script, script
            for name in (stack.robot_names[side], m.boxes[side]):  # each side's link: a lone LeKiwi's
                assert [_link(a) for a in _shaped(docker, name)] == [_link(a) for a in lone_link], (name, _shaped(docker, name))
        everyone = [a for a in runs.values()]
        assert not any(sum(a.count(net) for net in m.networks.values()) > 1 for a in everyone)  # none on both
        started = [args[args.index("--name") + 1] for args in docker.calls if args[0] == "run" and "--name" in args]
        assert started.index(m.boxes["b"]) < started.index(m.cutters["b"])
        assert docker.ready_after_set is True  # the world was ready only once the seal had set both agents
        kiwi = lekiwi_realtime.realtime()
        ask = KeeperHere.active.asked(m.tag)  # the match is one trial: both robots, and a box for each side's solver
        assert " x2 in " in ask.kind and ask.use.robot_cpus == 2 * kiwi.cpus, ask
        assert [(box.cpus, box.memory_gb, box.disk_gb) for box in ask.boxes] == [
            (CPUS, MEMORY_GB, DISK_GB)] * 2, ask  # each box's guarantee
        boxes = [dict(b.split("=", 1) for a, b in zip(runs[name], runs[name][1:]) if a == "--label")
                 for name in m.boxes.values()]
        assert [(said["robotaskbench.part"], said["robotaskbench.sample"]) for said in boxes] == [
            ("box", f"{stack.tag}/{side}/agent_cpu.jsonl") for side in SIDES], boxes
        assert (m.box("a"), m.world_endpoint("b")) == (m.boxes["a"], f"{seal.REALTIME_ENDPOINT}-b")

        # the verdict: side a's cut in time, side b's cutter never heard from, which voids the match by name
        monkeypatch.setattr(seal, "CUT_GONE_S", 0.2)
        (out / "world").mkdir(exist_ok=True)
        (out / "world" / "result.json").write_text(json.dumps({"outcome": "a", "sides": {"a": {}, "b": {}}}),
                                                   encoding="utf-8")
        for side in SIDES:
            (out / f"cut-{side}").write_text("1000.000\n", encoding="ascii")
        (out / f"{seal.CUT_DONE}-a").write_text("1000.04 down\n", encoding="ascii")
        result = m.result(wait_s=1)
    assert result["cut_delay_s"] == {"a": 0.05, "b": None}, result
    assert json.loads((out / "machine" / "cut-a.json").read_text()) == {"delay_s": 0.05, "how": "down"}
    assert result["void"]["failure"] == "cut_missed" and result["void"]["why"].startswith("side b: "), result["void"]
    assert result["void"]["name"] == m.cutters["b"]
    assert {*m.boxes.values(), *m.cutters.values(), stack.world_name, *stack.robot_names.values(),
            *stack.volumes.values(), *m.box_volumes.values(), *m.networks.values()} <= set(removed), removed
    assert KeeperHere.active.trials == {}


@pytest.mark.parametrize("boot_fails", [False, True])
def test_an_agent_whose_docker_run_failed_after_making_its_container_is_removed_by_name(tmp_path, monkeypatch,
                                                                                         boot_fails):
    """Side b's agent's `docker run` makes its container and then fails, after side a's agent is up: Docker keeps the
    name, unlisted among the agents that ran. The match's teardown removes both agents by name; and when the robots'
    boot failed too and is tried again, the retry removes it before it starts side b's agent again, so the name is free
    (here Docker refuses a name already in use, as it does)."""
    import subprocess

    out = tmp_path / "match"
    docker, removed = _recorded(monkeypatch, out)
    existing, events, worlds = set(), [], []
    recorded = docker.__call__

    def run(*args, **kw):
        if args[0] == "run" and "--name" in args:
            name = args[args.index("--name") + 1]
            if name.startswith("rtb-world-"):
                worlds.append(name)
            if name in existing:
                raise subprocess.CalledProcessError(125, ["docker", *args], stderr=f'Conflict. "{name}" is already in use')
            existing.add(name)
            events.append(("run", name))
            if name.startswith("rtb-agent-") and name.endswith("-b") and sum(e == ("run", name) for e in events) == 1:
                docker.calls.append(args)  # made, with its labels, though its start then failed
                raise subprocess.CalledProcessError(125, ["docker", *args], stderr="failed to set up the container")
        if boot_fails and len(worlds) == 1 and args[:3] == ("inspect", "-f", docker_cli.STATE):
            world_fails_to_boot(out)  # the first boot's world, gone with its robot's BootFailed
            return "false 2 false"
        return recorded(*args, **kw)

    recorded_removal = KeeperHere.active.docker.keeper_removes

    def remove(trial, only):
        names, left = recorded_removal(trial, only)
        existing.difference_update(names)
        events.extend(("rm", n) for n in names)
        return names, left

    monkeypatch.setattr(docker_cli, "docker", run)
    monkeypatch.setattr(docker_cli, "run_container", lambda name, *args: run("run", "-d", "--name", name, *args))
    KeeperHere.active.docker = SimpleNamespace(keeper_removes=remove)  # the match's teardown is the seal's
    monkeypatch.setattr(seal, "BOOT_GONE_S", 0.3)

    m = Trial(CASE, 0, out, way_out=WayOut(internet=False))
    agent_b = m.boxes["b"]
    if boot_fails:
        with m:
            assert [e for e in events if e[1] == agent_b][:3] == [("run", agent_b), ("rm", agent_b), ("run", agent_b)]
    else:
        with pytest.raises(RuntimeError, match="the trial's setup in the robot's boot failed"):
            m.__enter__()
    assert ("run", m.boxes["a"]) in events and not {*m.boxes.values()} & existing, (events, existing)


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

    def note_control(self, t_ns: int, took_ns: int) -> None:
        pass


def test_the_joint_boot_holds_both_robots_under_the_seal_and_releases_both_at_its_one_mark(tmp_path, monkeypatch):
    """Under the seal's hold both robots run on, each step both kits', past the boot's mark until the seal's one
    `AGENT_SET`; only then do both gaps open, so both are released at one moment. Unheld, the gaps open at the boot."""
    import mujoco

    from rtb.hosts.realtime import kit as kit_module
    from rtb.hosts.realtime.kit import JointBoot, Met, RealtimeKit

    monkeypatch.setattr(kit_module, "WORLD_OUT", str(tmp_path))
    said: list = []

    class Kit(RealtimeKit):
        REALTIME = lekiwi_realtime.realtime()
        boot_limit_s = 5.0
        step_ns = 2_000_000  # the model's, MuJoCo's own default

        def __init__(self, name: str):
            self.entity, self.stall, self.joint = name, None, None
            self.steps = 0

        def _meet(self, seed: int) -> None:
            host = _Host(self.entity, said)
            host.out = tmp_path
            self._to(Met(host))

        def build(self, *args) -> None:
            pass

        def booted(self, host) -> bool:
            return True

        def advance(self, t: float) -> None:
            pass

        def control(self, t: float) -> None:
            self.steps += 1
            if self.entity == "a" and self.steps == 200 and os.environ.get(HOLD):  # the seal's mark, mid-hold
                (tmp_path / AGENT_SET).write_text("")

    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    data = mujoco.MjData(model)
    pool = SimpleNamespace(submit=lambda fn, *a: SimpleNamespace(done=lambda: False, result=lambda: None,
                                                                 _=threading.Thread(target=fn, args=a).start()))
    for held in (False, True):
        said.clear()
        (tmp_path / AGENT_SET).unlink(missing_ok=True)
        if held:
            monkeypatch.setenv(HOLD, "1")
        a, b = Kit("a"), Kit("b")
        joint = JointBoot([a, b], model, data)
        joint.boot(None, 0, pool)
        assert (tmp_path / kit_module.BOOTED).exists()
        assert [(who, what) for who, what, _ in said] == [("a", "gap"), ("b", "gap")], said
        assert all(set_ is held for _, _, set_ in said), said  # held: the gaps opened only once the mark was there
        if held:
            assert a.steps == b.steps >= 200, (a.steps, b.steps)  # both stepped through the hold, every step both


def test_a_sealed_worlds_look_at_the_gap_before_its_ready_line_is_each_robots(tmp_path):
    """`before_ready` (kit.py) runs for each robot of a sealed match, so side b's failed boot stops the world before its
    ready line and no agent is started on it."""
    from rtb.core.bridge import serve_episode
    from rtb.fake.plant import KinematicPlant
    from rtb.hosts.realtime import BootFailed

    looked = []

    class Robot:
        def __init__(self, side: str):
            self.side = side

        def before_ready(self) -> None:
            looked.append(self.side)
            if self.side == "b":
                raise BootFailed("gap_missed: side b's robot answered late in the gap")

    plant = KinematicPlant()
    plant.adapters = {"a": Robot("a"), "b": Robot("b")}
    ready = []
    case = load_case(REPO / "tests" / "fixtures" / "v01.yaml")
    with pytest.raises(BootFailed, match="side b's robot"):
        serve_episode(plant, case, 0, endpoint={s: f"ipc://{tmp_path}/{s}" for s in SIDES}, sealed=True,
                      on_ready=lambda: ready.append(True), first_request_timeout_s=5.0)
    assert looked == ["a", "b"] and ready == []


@pytest.mark.xdist_group("realtime")  # a match paced on the wall clock, as tests/test_versus_bridge.py's
def test_a_match_that_ends_with_a_side_still_on_its_wire_cuts_it_as_the_world_stops(tmp_path):
    """A match ends with no window after it, so a side that never closed is still on its wire at the limit: the bridge
    cuts it then, once, as it cut the side that closed when that side's part ended. Without it the seal finds no cut
    marked for that side (the first paid smoke on claude, side b at the limit) and the match is invalid."""
    from rtb.core.bridge import serve_episode
    from rtb.core.bridge_client import BridgeClient
    from rtb.fake.plant import KinematicPlant
    from rtb.kits.wire import Wire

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
    wires, out, ready = {s: Cuttable() for s in SIDES}, {}, threading.Event()
    endpoints = {s: f"ipc://{tmp_path}/{s}" for s in SIDES}
    server = threading.Thread(target=lambda: out.update(serve_episode(
        KinematicPlant(), case, 0, endpoint=endpoints, wire=wires, on_ready=ready.set, linger_s=0.0)))
    server.start()
    assert ready.wait(30)
    a, b = BridgeClient(endpoints["a"]), BridgeClient(endpoints["b"])
    try:
        assert a.close()["ok"]  # side a's close is the first request, so the clock starts at it; side b never closes
        assert b.status()["over"] is False
        server.join(timeout=15)
    finally:
        a.disconnect()
        b.disconnect()
    assert not server.is_alive()
    assert out["ended_by"] == "limit" and out["sides"]["a"]["client_closed_t"] is not None, out
    assert out["sides"]["b"]["client_closed_t"] is None, out
    assert {s: w.cuts for s, w in wires.items()} == {"a": 1, "b": 1}


def test_a_sealed_match_is_one_trial_which_starts_alone_and_waits_beside_another(tmp_path, monkeypatch):
    """A sealed LeKiwi match asks the keeper once: two robots of four CPUs, two solvers' boxes of four, one world.
    Before any has run here that is counted at seventeen of a DGX Spark's twenty CPUs: it starts where it is alone
    on the machine, and a second waits for it."""
    from rtb.hosts.room import NoRoom

    _recorded(monkeypatch, tmp_path)
    monkeypatch.setattr(gpus, "_FOUND", [gpus.Gpu(0, "nvidia", "a stand-in GPU", "nvidia", (), 16.0, smi=0)])
    first = Trial(CASE, 0, tmp_path / "1", way_out=WayOut(internet=False))
    ask = first.ask()
    assert sum(box.cpus for box in ask.boxes) + ask.use.robot_cpus + ask.use.world_cpus == pytest.approx(11.2), ask
    held = client.holds(ask)
    assert held["count"] == 1 and held["never"] is None, held
    line = client.TrialLine(first.tag, ask)
    with pytest.raises(NoRoom, match="no room for the trial"):
        client.TrialLine("0b0b0b0b", Trial(CASE, 0, tmp_path / "2", way_out=WayOut(internet=False)).ask(), wait_s=0.2)
    line.close()


def test_what_stays_refused_on_the_real_time_host_is_refused_by_name(tmp_path):
    """A kit whose match with a solver in a box is not shown (the TurtleBot3's) is refused by name before anything
    starts; with the house on both sides it is taken, since nothing of it is boxed. sv-race's LeKiwi pair is taken with
    each side's cameras, the case's own, and with either side's switched off: the trial counts a renderer for each
    side that has one. Its Microduck pair is taken too."""
    from rtb.box.solver import Solver
    from rtb.trial.play import check_match

    case = load_case(CASE)
    assert seal.refusal(case) is None and Trial(CASE, 0, tmp_path / "both").cameras == ("a", "b")
    of = {kit: case.model_copy(update={"robots": [r.model_copy(update={"name": kit}) for r in case.robots]})
          for kit in ("microduck", "turtlebot3")}
    assert seal.refusal(of["microduck"]) is None
    assert seal.refusal(of["turtlebot3"]) == ("a match of turtlebot3 with a solver in a box is not shown on the "
                                              "real-time host: only lekiwi and microduck's are (BOXED_REALTIME)")
    assert seal.refusal(of["turtlebot3"], {"a": "reference", "b": "idle"}) is None
    with pytest.raises(ValueError, match="a match of turtlebot3 with a solver in a box is not shown"):
        check_match(of["turtlebot3"], Solver(name="t"))


@pytest.mark.parametrize("peer", ["box-lead", "lead-camera", "done-lead", "world"])
def test_roster_cannot_alias_another_robots_volume_cut_marker_or_the_world(tmp_path, peer):
    path = tmp_path / "team.yaml"
    path.write_text(yaml.safe_dump({
        "id": "alias", "engine": "mujoco", "world": "street", "say": "Go to the cafe.",
        "category": ["go"], "limit_s": 30, "seeds": {"dev": [0]},
        "success": {"inside": {"entity": "lead", "region": "cafe_door"}},
        "roster": [{"id": "lead", "robot": "lekiwi", "spawn": "bakery_door"},
                   {"id": peer, "robot": "lekiwi", "spawn": "s_e"}],
    }))
    assert "roster entity" in seal.refusal(load_case(path))


def test_named_roster_provisions_only_the_requested_boxes_and_clears_each_cut(tmp_path, monkeypatch):
    from rtb.hosts.realtime.asks import ask_for
    from rtb.install.images import ref

    path, out = tmp_path / "team.yaml", tmp_path / "trial"
    path.write_text(yaml.safe_dump({
        "id": "named-team", "engine": "mujoco", "world": "street", "say": "Go to the cafe.",
        "category": ["go"], "limit_s": 30, "seeds": {"dev": [0]},
        "success": {"inside": {"entity": "lead", "region": "cafe_door"}},
        "roster": [
            {"id": "lead", "robot": "lekiwi", "spawn": "bakery_door"},
            {"id": "walker", "robot": "microduck", "spawn": "s_bakery"},
            {"id": "scout", "robot": "lekiwi", "spawn": "s_w"},
            {"id": "courier", "robot": "lekiwi", "spawn": "s_e", "role": "scripted",
             "script": {"kind": "route", "goal": "s_bakery"}},
        ],
    }))
    out.mkdir()
    for mark in ("cut-lead", "cut-done-scout", "cut-walker"):
        (out / mark).touch()
    docker, _ = _recorded(monkeypatch, out)
    with Trial(path, 0, out, camera=False, way_out=WayOut(internet=False)) as trial:
        runs, stack = docker.runs(), trial.stack
        assert not list(out.glob("cut-*"))
        players = {"lead", "walker", "scout"}
        assert set(trial.boxes) == set(trial.box_volumes) == set(trial.networks) == set(trial.cutters) == players
        assert set(stack.robot_names) == players | {"courier"}
        assert len(set(stack.volumes.values())) == 4
        assert len(set(trial.networks.values())) == len(set(trial.boxes.values())) == 3
        for entity, name in stack.robot_names.items():
            args = runs[name]
            assert ref("microduck" if entity == "walker" else "lekiwi") in args
            network = args[args.index("--network") + 1]
            if entity == "courier":
                assert network == "none"
                continue
            agent = runs[trial.boxes[entity]]
            assert agent[agent.index("--network") + 1] == network == trial.networks[entity]
            assert f"{entity}={trial.world_tasks(entity)}" in runs[trial.world]
        ask = trial.ask()
        assert ask == ask_for(load_case(path), "lekiwi", sealed=True, camera=False)
        assert len(ask.boxes) == 3
        assert ask.use.robot_cpus == sum(kit.cpus for kit in stack.computers.values())
        with pytest.raises(ValueError, match="has no box"):
            trial.box("courier")
