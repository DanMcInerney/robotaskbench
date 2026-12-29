"""What every kit's wire declares (rtb/kits/wire.py), so that no robot can leave any of it out unnoticed. What a wire
carries is each robot's own stack test."""

import dataclasses
from types import SimpleNamespace

import pytest

from rtb import robots
from rtb.hosts.realtime.kit import RealtimeKit
from rtb.kits import wire


def test_every_robots_wire_is_found_cuts_its_own_link_and_boots_the_stack_it_names():
    """An agent is told that its link carries nothing once the episode has ended, and a result's `commands_sent` is null
    where the log does not have the agent's commands. A wire under a name no kit has would never be read."""
    names = {*robots.KITS, *robots.DARK}
    assert {p.parent.name for p in robots.HERE.glob("*/wire.py")} <= names
    for robot in sorted(names):
        kit = robots.kit_module(robot).Kit
        assert wire.realtime(robot) is (kit.REALTIME if issubclass(kit, RealtimeKit) else None), robot
        if (link := wire.kit_link(robot)) is not None:
            assert link.wire.cut is not wire.Wire.cut, f"{robot}'s wire does not cut its link"
            assert isinstance(getattr(link.wire, "logs_commands", None), bool), f"{robot}'s wire: no logs_commands"


def test_a_robots_link_is_declared_whole_and_its_wire_and_its_stack_agree():
    """Or the world would serve a robot that no solver could reach."""
    link, lekiwi = wire.kit_link("holybro_x500"), wire.kit_link("lekiwi")
    said = {f.name: getattr(link, f.name) for f in dataclasses.fields(link)}
    for name in ("wire", "about", "realtime", "radio"):
        with pytest.raises(TypeError, match=name):
            wire.KitLink(**{n: v for n, v in said.items() if n != name})
    with pytest.raises(ValueError, match="rtb.robots.lekiwi.wire: its wire binds no port, .* and `realtime` is None"):
        dataclasses.replace(lekiwi, realtime=None)
    with pytest.raises(ValueError, match="`realtime` puts it on the real-time host"):
        dataclasses.replace(link, realtime=lekiwi.realtime)


def test_a_broken_wire_module_is_never_read_as_a_robot_with_no_wire(monkeypatch):
    """It would run on Wi-Fi's assumptions, with no stack."""
    readers = (wire.kit_link, wire.realtime, wire.has_wire, wire.world_ros)

    def missing(module: str | None):
        def load(name: str):
            raise ModuleNotFoundError(f"No module named {module or name!r}", name=module or name)
        return load

    misspelt = SimpleNamespace(KITLINK=None)
    for loads, error in ((missing("zmq"), ModuleNotFoundError), (lambda name: misspelt, AttributeError)):
        monkeypatch.setattr(wire, "import_module", loads)
        for read in readers:
            with pytest.raises(error, match="zmq|KIT_LINK"):
                read("lekiwi")
    monkeypatch.setattr(wire, "import_module", missing(None))
    assert [read("lekiwi") for read in readers] == [None, None, False, False]
