"""The result's `events` (rtb/core/events.py): what the world did and when, from the truth alone, for whoever measures
how a body answered it. On truths made here with known walks, sightings and gaps, through the referee that feeds it:
each time is the one the test planted, no verdict or score is changed by it, and a task that names no mover has none.
(A loose object's release, the one event the engine makes, is tests/test_contracts.py's, in MuJoCo.)
"""

import math
from pathlib import Path

import numpy as np
import pytest

from rtb.core.case import load_case
from rtb.core.checks import State
from rtb.core.events import CHORD_M, LOST_S, VIEW_M
from rtb.core.referee import Referee
from rtb.core.world import WorldMap

FIX = Path(__file__).parent / "fixtures"
TICK = 0.05
FOLLOWS = {"follows": {"a": "robot", "b": "resident", "band": [0.3, 2.5], "share": 0.8, "min_s": 3, "lost_s": 8}}
# a camera at the origin, 0.3 m up, looking along +x: the pose's rotation has the columns right, up and backward
CAMERA = {"front": {"pose": [0.0, 0.0, 0.3, 0, 0, -1, -1, 0, 0, 0, 1, 0], "fovy": 60.0, "aspect": 4 / 3}}


@pytest.fixture
def world():
    return WorldMap.load(FIX / "flat.yaml")


@pytest.fixture
def case():
    return load_case(FIX / "f01.yaml")


def run(case, world, success, resident, robot=lambda t: (0.0, 0.0), end_s=20.0, clear=lambda t: True) -> dict:
    """The referee's result after truths every TICK: the resident at `resident(t)`, the robot at `robot(t)`, its one
    camera at the origin looking along +x, its line to the resident clear while `clear(t)`."""
    ref = Referee(case.model_copy(update={"success": success}), world)
    for i in range(int(round(end_s / TICK)) + 1):
        t = round(i * TICK, 9)
        pos = {"robot": np.array([*robot(t), 0.0]), "resident": np.array([*resident(t), 0.0])}
        sight = {"resident": {"span": (0.0, 1.7), "clear": {"front": [clear(t)] * 3}}}
        ref.update(State(t=t, pos=pos, radius={"robot": 0.2, "resident": 0.25}, extra={"cameras": CAMERA, "sight": sight}))
    return ref.result()


def events(result: dict, *kinds: str) -> list[tuple[str, float]]:
    return [(e["event"], e["t"]) for e in result.get("events", []) if not kinds or e["event"] in kinds]


def test_the_one_followed_sets_off_turns_and_stops_at_the_times_they_did(case, world):
    """The resident stands 1.5 m ahead until 4 s, walks east at 0.5 m/s, turns north at 8 s and stops at 12 s. A turn is
    read over stretches of CHORD_M, so it is timed at the start of the first stretch on the new way: up to one stretch's
    walking late (0.3 s here), never early."""
    def resident(t):
        if t <= 4.0:
            return (1.5, 0.0)
        return (1.5 + 0.5 * (min(t, 8.0) - 4.0), 0.5 * max(0.0, min(t, 12.0) - 8.0))

    got = run(case, world, FOLLOWS, resident)
    moves = [e for e in got["events"] if e["event"] in ("set_off", "turned", "stopped")]
    assert [e["event"] for e in moves] == ["set_off", "turned", "stopped"]
    assert moves[0]["t"] == pytest.approx(4.0, abs=TICK) and moves[2]["t"] == pytest.approx(12.0, abs=TICK)
    assert 8.0 - TICK <= moves[1]["t"] <= 8.0 + CHORD_M / 0.5 + TICK
    assert moves[1]["by_deg"] == pytest.approx(90.0, abs=20.0) and moves[1]["heading_deg"] == pytest.approx(90.0, abs=20.0)
    assert all(e["entity"] == "resident" for e in got["events"])


def test_a_wobble_is_no_turn_and_a_task_that_names_no_mover_has_no_events(case, world):
    """Walking east, the resident wobbles a centimetre to either side from tick to tick: read over stretches of
    CHORD_M, their way has not turned (tick by tick it swings 40 degrees). And f01's own task, a Go, names no mover:
    its result has no `events` at all, as every result had before there were any."""
    wobble = lambda t: (1.5 + 0.5 * t, 0.01 * math.sin(40.0 * t))  # noqa: E731
    assert "turned" not in [k for k, _ in events(run(case, world, FOLLOWS, wobble, end_s=10.0))]
    assert "events" not in run(case, world, case.success, lambda t: (1.5 + 0.5 * t, 0.0), end_s=5.0)


def test_whoever_is_followed_is_looked_for_and_leaves_view_when_last_seen_once_unseen_for_half_a_second(case, world):
    """A `follows` check has the referee ask the cameras for the one followed, as far as VIEW_M. The resident stands
    2 m ahead in view; the line to them is blocked from 5 s to 5.2 s (a blink: no event) and from 8 s to 11 s. They
    left view at the last tick they were seen before 8 s, logged once LOST_S had passed, and are seen again at 11 s."""
    ref = Referee(case.model_copy(update={"success": FOLLOWS}), world)
    assert ref.sighted == {"resident": VIEW_M}
    clear = lambda t: not (5.0 <= t < 5.2 or 8.0 <= t < 11.0)  # noqa: E731
    got = events(run(case, world, FOLLOWS, lambda t: (2.0, 0.0), clear=clear), "seen", "left_view")
    assert [k for k, _ in got] == ["seen", "left_view", "seen"]
    assert got[0][1] == 0.0 and got[1][1] == pytest.approx(8.0 - TICK, abs=1e-6) and got[2][1] == pytest.approx(11.0, abs=1e-6)
    assert LOST_S > 0.2


def test_the_band_is_entered_and_left_at_the_ticks_the_gap_says(case, world):
    """Band 0.3 to 2.5 m of surface gap, the radii 0.2 and 0.25. The robot stands; the resident starts 4 m off (out),
    walks in to 2 m by 4 s (in the band from a centre distance of 2.95 m, at 2.1 s), stands, and from 10 s walks
    away at 0.5 m/s (out past 2.95 m, at 11.9 s)."""
    def resident(t):
        return (4.0 - 0.5 * min(t, 4.0) + 0.5 * max(0.0, t - 10.0), 0.0)

    got = events(run(case, world, FOLLOWS, resident), "in_band", "left_band")
    assert [k for k, _ in got] == ["in_band", "left_band"]
    assert got[0][1] == pytest.approx(2.1, abs=TICK) and got[1][1] == pytest.approx(11.9, abs=TICK)


def test_the_events_move_no_verdict_and_no_score(case, world):
    """The same truths through a referee with its events switched off give the same result but for `events`."""
    resident = lambda t: (1.5 + 0.5 * max(0.0, t - 4.0), 0.0)  # noqa: E731
    robot = lambda t: (0.5 * max(0.0, t - 4.5), 0.0)  # noqa: E731
    with_events = run(case, world, FOLLOWS, resident, robot)
    assert with_events["success"] and with_events["events"]

    class Off:
        rows = []

        def update(self, s):
            pass

    ref = Referee(case.model_copy(update={"success": FOLLOWS}), world)
    ref.events = Off()
    for i in range(int(round(20.0 / TICK)) + 1):
        t = round(i * TICK, 9)
        ref.update(State(t=t, pos={"robot": np.array([*robot(t), 0.0]), "resident": np.array([*resident(t), 0.0])},
                         radius={"robot": 0.2, "resident": 0.25}))
    without = ref.result()
    assert "events" not in without
    assert {k: v for k, v in with_events.items() if k != "events"} == without


def test_a_case_of_several_tasks_keeps_each_tasks_events_in_its_own_row(tmp_path):
    """f02, two Go tasks on the fake plant, each with the yield cases' rule that the resident is never touched, which
    names them: each task's row of `tasks` has the events its own referee logged, on the episode's one clock, the
    second's all after it was given (the resident sets off at 0 s and again at 6 s)."""
    import yaml

    from rtb.core.agents import Reference
    from rtb.core.runner import run_episode
    from rtb.fake.plant import KinematicPlant

    data = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))
    for task in data["tasks"]:
        task["success"] = {"all": [task["success"], {"never": {"contact": {"a": "robot", "b": "resident"}}}]}
    path = tmp_path / "f02.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    case = load_case(path)
    plant = KinematicPlant()
    try:
        result = run_episode(plant, case, case.seeds.dev[0], Reference())
    finally:
        plant.close()
    first, second = result["tasks"]
    assert first["success"] and second["success"], result["score"]
    assert first["events"] and second["events"]
    assert all(e["entity"] == "resident" for row in (first, second) for e in row["events"])
    assert all(e["t"] <= second["given_t"] + 1e-9 for e in first["events"])
    assert all(e["t"] >= second["given_t"] - 1e-9 for e in second["events"])
    assert [e["event"] for e in first["events"]][0] == "set_off"
