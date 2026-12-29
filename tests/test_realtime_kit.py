"""A real-time robot's boot, gap and end, as its kit's base runs them (rtb/hosts/realtime/kit.py), with the robot's host
(client.py) made up for the test."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rtb.core.ending import WorldBootFailed, read
from rtb.hosts.realtime import AGENT_SET, BOOTED, HOLD, BootFailed, Unit
from rtb.hosts.realtime import kit as kits
from rtb.kits.wire import realtime
from rtb.robots import KITS
from test_realtime_gate import GAP, READY_NS, ROBOT, report


class Host:
    """A robot up after three steps, whose seal is done `seal_steps` steps in, when `dies` exit too."""

    launcher_gone, t0, gap, seal_steps, dies = False, 0, GAP, 60, {}

    def __init__(self, *args, **kwargs):
        self.exits, self.did = {}, []

    def meet(self) -> None:
        pass

    power_on = check = meet

    def advance(self, t_ns: int) -> None:
        self.did.append("step")
        if self.did.count("step") == self.seal_steps:
            (self.out / AGENT_SET).write_text("")
            self.exits.update(self.dies)

    def log(self, name: str) -> bytes:
        return f"{name}'s last words".encode()

    def open_gap(self) -> None:
        self.did.append("gap")

    def close_gap(self) -> None:
        self.did.append("end")

    def gap_so_far(self) -> dict:
        return self.gap


class Kit(kits.RealtimeKit):
    DEVICES = "none"
    unavailable = staticmethod(lambda: None)  # as in a stack's world

    def build(self, *args, **kwargs):
        raise NotImplementedError

    def booted(self, host) -> bool:
        return host.did.count("step") >= 3


@pytest.fixture
def made(monkeypatch, tmp_path):
    """Makes a kit whose host is `Host` with `host`'s attributes."""
    monkeypatch.setattr(kits, "WORLD_OUT", str(tmp_path))
    monkeypatch.setattr(kits, "diverged", SimpleNamespace(step=lambda m, d: setattr(d, "time", d.time + 0.002)))
    monkeypatch.delenv(HOLD, raising=False)

    def make(robot=ROBOT, **host):
        its = type("Host", (Host,), {"out": tmp_path, **host})
        monkeypatch.setitem(sys.modules, "rtb.hosts.realtime.client", SimpleNamespace(HostClient=its))
        kit = object.__new__(Kit)
        kit.REALTIME, kit.step_ns, kit.options, kit.model, kit.tables = robot, 2_000_000, {}, None, None
        kit.data, kit.relay, kit.out = SimpleNamespace(time=0.0), kits.Relay(str(tmp_path / "relay")), str(tmp_path)
        return kit

    return make


@pytest.mark.parametrize("gone, exits, why", [
    (True, {}, "^the robot's launcher has gone, in the boot$"),
    (False, {"spawner": 0, "loop": 0}, "(?s)^units exited in the boot: {'loop': 0}\nloop: loop's last words$"),
    (False, {"spawner": 1}, "(?s)^units exited in the boot: {'spawner': 1}\nspawner: spawner's last words$"),
    (False, {"spawner": 0, "relay": 0}, "(?s)^units exited in the boot: {'relay': 0}\nrelay: relay's last words$"),
    (False, {"spawner": 0}, None)], ids=["launcher", "program", "spawner fails", "relay", "spawner done"])
def test_what_ends_in_a_boot_that_should_not_fails_it_by_name_and_its_seal_is_told(made, tmp_path, gone, exits, why) -> None:
    robot = replace(ROBOT, reference_units=(Unit("relay", ("relay",), "pi", ends=True),))
    kit = made(robot, launcher_gone=gone, meet=lambda host: host.exits.update(exits))
    with pytest.raises(BootFailed, match=why) if why else nullcontext() as failed:
        kit.start(None, 0)
    assert read(tmp_path) == (WorldBootFailed(str(failed.value)) if why else None)


@pytest.mark.parametrize("host, why", [({"gap": {**GAP, "late_run": 4}}, "answer_missed"), ({"launcher_gone": True}, "robot_gone"), ({}, None)])
def test_a_gap_the_gate_would_void_fails_the_boot_so_no_solver_is_started_on_it(made, tmp_path, host, why) -> None:
    kit = made(**host)
    kit.host = sys.modules["rtb.hosts.realtime.client"].HostClient()
    with pytest.raises(BootFailed, match=why) if why else nullcontext():
        kit.before_ready()
    told = read(tmp_path)
    assert (isinstance(told, WorldBootFailed) and why in told.why) if why else told is None, told


@pytest.mark.parametrize("sealed", [True, False])
def test_the_gap_opens_once_the_seal_is_done_and_ends_at_the_episodes_first_step(made, monkeypatch, tmp_path, sealed) -> None:
    if sealed:
        monkeypatch.setenv(HOLD, "1")
    kit = made()
    kit.start(None, 0)
    did = kit.host.did
    assert did[-1] == "gap" and did.count("gap") == 1 and (tmp_path / BOOTED).exists(), did
    assert did.count("step") > Host.seal_steps if sealed else did.count("step") == 3, did
    kit.control(0.0)
    assert did[-2:] == ["end", "step"] and kit.in_episode, did


def test_a_program_that_dies_as_the_seal_is_done_fails_the_boot_and_leaves_no_episode_to_judge(made, monkeypatch) -> None:
    monkeypatch.setenv(HOLD, "1")
    kit = made(dies={"loop": -6})
    with pytest.raises(BootFailed, match="units exited in the seal's setup"):
        kit.start(None, 0)
    assert kit.report() == {}


@pytest.mark.parametrize("login, ends", [(None, True), ("login", False)])
def test_a_run_ends_once_it_is_void_and_never_for_what_its_solver_did(made, monkeypatch, login, ends) -> None:
    now, said = [100_000_000_000], [report(exits={"loop": (-11, 15.0)})]
    monkeypatch.setattr(kits.time, "monotonic_ns", lambda: now[0])
    kit = made(replace(ROBOT, login=login))
    kit.host = SimpleNamespace(failed=None, doubt_ns=None, t0=0, report=lambda: said[0])
    kit.clock = kits.Clock(READY_NS, episode=True)
    assert not kit.failed()
    kit.host.doubt_ns = now[0]
    assert not kit.failed(), "ended before the machine's samples were in"
    now[0] += kits.DOUBT_NS
    assert kit.failed() is ends
    if ends:
        said[0] = report()  # a later look that finds nothing scores no run that was cut short
        assert kit.own_report()["gate"]["void"]["failure"] == "died"


@pytest.mark.host
@pytest.mark.parametrize("robot", [kit for kit in KITS if realtime(kit) is not None])
def test_a_real_time_robot_outside_its_stack_is_refused_by_name(monkeypatch, robot) -> None:
    import mujoco
    import numpy as np

    from rtb.hosts.realtime.client import HostClient
    from rtb.robots import kit_module

    monkeypatch.setattr(kits, "in_a_stack", lambda: False)
    monkeypatch.setattr(HostClient, "__init__", lambda *a, **k: pytest.fail("it would wait for a launcher that can't be there"))
    spec = mujoco.MjSpec()
    kit = kit_module(robot).Kit({})
    kit.build(spec, "", (0.0, 0.0, 0.0), 0.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    kit.bind(model, data, "", np.random.default_rng(0))
    mujoco.mj_forward(model, data)
    try:
        with pytest.raises(RuntimeError, match=f"^{robot}: its programs run in a robot's container"):
            kit.start(None, 0)
    finally:
        kit.close()
