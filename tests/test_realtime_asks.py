"""What a trial asks of its machine's keeper (rtb/hosts/realtime/asks.py): a run's plan, `rtb doctor` and the trial's own
start all ask by `Trial.ask`."""

from pathlib import Path

import pytest

from rtb.box.share import Share
from rtb.hosts import gpus
from rtb.hosts.realtime.asks import DISK_CAP, ask_of
from rtb.hosts.room import NoRoom
from rtb.install import images
from rtb.keeper import client, kinds
from rtb.kits.wire import realtime
from rtb.trial.trial import Trial

REPO = Path(__file__).resolve().parents[1]
LIMITS = Share(cpus=2.0, memory_gb=4.0, disk_gb=3.0)
TWO = [gpus.Gpu(k, "nvidia", "a stand-in GPU", "nvidia", (f"/dev/dri/renderD{128 + k}",), 16.0, smi=k) for k in range(2)]


@pytest.mark.host
@pytest.mark.parametrize("case, kit, sides, camera", [
    ("tests/fixtures/c01.yaml", "turtlebot3", 1, None), ("cases/h1-find.yaml", "lekiwi", 1, None),
    ("cases/h1-find.yaml", "lekiwi", 1, False), ("cases/h1-pickup-b.yaml", "b601", 1, None),
    ("cases/versus/sv-race.yaml", "lekiwi", 2, None)])
@pytest.mark.parametrize("found, draws", [([], ("cpu",)), (TWO, ("gpu:0", "gpu:1"))])
def test_a_trial_asks_for_its_robots_boards_its_solvers_boxes_and_a_device_for_its_cameras(
        monkeypatch, tmp_path, case, kit, sides, camera, found, draws):
    monkeypatch.setattr(gpus, "_FOUND", found)
    monkeypatch.delenv(gpus.SETTING, raising=False)
    trial = Trial(REPO / case, 0, tmp_path, robot=kit if sides == 1 else None, camera=camera, share=LIMITS)
    ask, robot = trial.ask(), realtime(kit)
    assert ask.kind.startswith(f"{robot.image} x{sides} in {trial.played.sides()[0].world}, ")
    # what draws is part of the kind: a GPU's pictures cost what the CPU's do not
    assert ask.devices == (draws if trial.cameras else ())
    assert ("no camera" in ask.kind, "the CPU" in ask.kind, "a GPU" in ask.kind) == (
        not trial.cameras, bool(trial.cameras) and not found, bool(trial.cameras) and bool(found))
    # never measured: its robots' whole boards, a CPU for its world and what runs beside it for each robot
    assert ask.use.robot_cpus == sides * robot.cpus
    assert ask.use.world_cpus == pytest.approx(kinds.WORLD_CPUS + sides * robot.world_cpus)
    # each solver's box at its limits, with what a login may write on its robot
    login_gb = DISK_CAP / 2**30 if robot.login else 0.0
    assert [(box.cpus, box.memory_gb, box.disk_gb) for box in ask.boxes] == [(2.0, 4.0, 3.0 + login_gb)] * sides


def test_a_robot_with_no_computer_of_its_own_asks_for_its_world_alone(tmp_path):
    ask = Trial(REPO / "cases/h1-go.yaml", 0, tmp_path, robot="holybro_x500").ask()
    assert ask.kind.startswith("holybro_x500 x1 in ") and ask.use.robot_cpus == 0.0
    assert ask.use.world_cpus > kinds.WORLD_CPUS and len(ask.boxes) == 1


def test_a_match_waits_where_a_lone_robot_has_room(keeper_here):
    lekiwi = realtime("lekiwi")
    lone, match = ask_of(lekiwi, "lekiwi"), ask_of(lekiwi, "lekiwi", robots=2)
    assert match.use.memory_gb > lone.use.memory_gb and client.holds(match)["count"] >= 1
    kept = 0.05 * keeper_here.machine.memory_gb  # what the keeper leaves free whatever is asked (rtb/keeper/room.py)
    keeper_here.look(free_gb=kept + lone.use.memory_gb + (lone.use.memory_gb + match.use.memory_gb) / 2)
    first = client.TrialLine("0a0a0a0a", lone)
    assert client.holds(match)["count"] == 0
    with pytest.raises(NoRoom, match="no room for the trial"):
        client.TrialLine("0b0b0b0b", match, wait_s=0.2)
    keeper_here.kinds.add(lone.kind, kinds.Use(world_cpus=0.3, robot_cpus=0.2, memory_gb=lone.use.memory_gb))  # measured
    client.TrialLine("0c0c0c0c", lone, wait_s=10).close()
    first.close()


def test_a_team_asks_for_each_robots_board_and_the_pictures_of_those_that_have_a_solver(tmp_path, monkeypatch):
    monkeypatch.setattr(gpus, "_FOUND", [])
    trial = Trial(REPO / "suites/standard/cases/task-35-team-city-intercept.yaml", 0, tmp_path, share=LIMITS)
    ask, boards = trial.ask(), [realtime(robot.name) for robot in trial.played.robots]
    assert ask.kind.startswith("roster holybro_x500+hunter_se x2 in city, ") and ask.devices == ("cpu",)
    assert all(f"{robot.name}: " in ask.kind for robot in trial.played.robots if robot.entity in trial.cameras)
    assert ask.use.robot_cpus == sum(board.cpus for board in boards if board is not None) and len(ask.boxes) == 2


def test_a_new_renderer_is_measured_afresh(tmp_path, monkeypatch):
    """One late picture of an older renderer once held this one's trials to a few at a time."""
    seen = Trial(REPO / "cases/h1-find.yaml", 0, tmp_path, robot="lekiwi")
    blind = Trial(REPO / "cases/h1-find.yaml", 0, tmp_path, robot="lekiwi", camera=False)
    before = seen.ask().kind, blind.ask().kind
    monkeypatch.setattr(images, "base_key", lambda name: f"{name}-of-another-version")
    assert seen.ask().kind != before[0] and blind.ask().kind == before[1]
