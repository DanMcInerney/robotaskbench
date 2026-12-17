"""What a trial asks of its machine's keeper is built in one place (rtb/hosts/realtime/asks.py): what a case asks
before there is an episode of it (a run's plan) is what its seal's own trial asks, whatever draws its camera.
Nothing starts: the keeper's line is a stand-in that keeps what it was asked and ends the start there, with Docker a
recorder."""

from __future__ import annotations

from pathlib import Path

import pytest

from rtb.core.categories import has_camera
from rtb.core.pairs import case_for
from rtb.hosts import docker_cli, gpus
from rtb.hosts.realtime import asks
from rtb.box.share import Share
from rtb.hosts.realtime.asks import DISK_CAP
from rtb.keeper import client, kinds
from rtb.kits.wire import realtime
from rtb.trial import trial as seal

REPO = Path(__file__).resolve().parents[1]
LIMITS = Share(cpus=2.0, memory_gb=4.0, disk_gb=3.0)


class Asked(Exception):
    """What a trial asked, as its start ends."""


@pytest.fixture
def nothing_starts(monkeypatch):
    def line(trial, ask, **kw):
        raise Asked(ask)

    monkeypatch.setattr(client, "TrialLine", line)
    monkeypatch.setattr(docker_cli, "docker", lambda *args, **kw: "")
    monkeypatch.setattr(seal, "prepare_camera", lambda case_path, seed: None)
    monkeypatch.setattr(seal, "prepare_camera", lambda case_path, seed: None)
    monkeypatch.setattr(gpus, "_FOUND", [])  # a machine with no GPU: its cameras draw on the CPU


@pytest.mark.host  # it names a robot, and starts nothing (rtb/testing/world_lane.py)
@pytest.mark.parametrize("case, kit, sides, cameras", (("tests/fixtures/c01.yaml", "turtlebot3", 1, 0),
                                                         ("cases/h1-find.yaml", "lekiwi", 1, 1),
                                                         ("cases/h1-find.yaml", "pupper", 1, 1),
                                                         ("cases/versus/sv-race.yaml", "lekiwi", 2, 2)))
def test_what_a_case_asks_before_its_episode_is_what_its_seals_trial_asks(
        nothing_starts, tmp_path, case, kit, sides, cameras) -> None:
    played = case_for(REPO / case, kit)
    if played.match is not None:
        sealed = seal.Trial(REPO / case, 0, tmp_path / "out", share=LIMITS)
    else:
        sealed = seal.Trial(REPO / case, 0, tmp_path / "out", robot=kit, camera=has_camera(played, True), share=LIMITS)
    with pytest.raises(Asked) as start:
        sealed.__enter__()
    asked = start.value.args[0]
    assert asked == asks.ask_for(played, kit, sealed=True, share=LIMITS)
    declared = realtime(kit)
    assert asked.kind.startswith(f"{declared.image} x{sides} in {played.sides()[0].world}, ")
    assert ("no camera" in asked.kind) == (cameras == 0) and asked.devices == (("cpu",) if cameras else ())
    # a kind never measured: its robots' whole boards, a CPU for its world and what it runs beside for each robot;
    # a camera's drawing is its renderer's, which is the machine's and no trial's (rtb/render/start.py)
    assert asked.use.robot_cpus == sides * declared.cpus
    assert asked.use.world_cpus == pytest.approx(kinds.WORLD_CPUS + sides * declared.world_cpus)
    # each side's solver's box at its limits, a login's writes on its robot with its own
    login_gb = DISK_CAP / 2**30 if declared.login else 0.0
    assert [(box.cpus, box.memory_gb, box.disk_gb) for box in asked.boxes] == [(2.0, 4.0, 3.0 + login_gb)] * sides
    bare = asks.ask_for(played, kit, sealed=False)  # a baseline's or a test's trial: no box
    assert bare.boxes == () and bare.use.robot_cpus == asked.use.robot_cpus


def test_a_robot_with_no_computer_of_its_own_asks_for_its_world_alone() -> None:
    """The Crazyflie's firmware is stepped in its world's process: its trial has no robot's container, and its world
    is counted a CPU more for it until its trials are measured."""
    asked = asks.ask_for(case_for(REPO / "cases/h1-go.yaml", "crazyflie"), "crazyflie", sealed=True)
    assert asked.kind.startswith("crazyflie x1 in ") and asked.use.robot_cpus == 0.0
    assert asked.use.world_cpus >= kinds.WORLD_CPUS + 1.0 and len(asked.boxes) == 1


def test_a_camera_takes_any_gpu_the_setting_allows_unless_its_first_boot_drew_on_one(monkeypatch) -> None:
    monkeypatch.setattr(gpus, "_FOUND", [gpus.Gpu(k, "nvidia", "a stand-in GPU", "nvidia", (f"/dev/dri/renderD{128 + k}",),
                                                  16.0, smi=k) for k in range(2)])
    monkeypatch.delenv(gpus.SETTING, raising=False)
    kit = realtime("lekiwi")
    assert asks.ask_of(kit, "lekiwi", renderers=1).devices == ("gpu:0", "gpu:1")
    assert asks.ask_of(kit, "lekiwi", renderers=1, device="gpu:1").devices == ("gpu:1",)
    assert asks.ask_of(kit, "lekiwi").devices == ()
    # what draws is part of what the kind is: a GPU's pictures cost what the CPU's do not
    assert "a GPU" in asks.ask_of(kit, "lekiwi", renderers=1).kind
